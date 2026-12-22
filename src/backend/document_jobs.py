"""Durable per-document parsing (including OCR) and candidate extraction."""

from contextlib import contextmanager
from threading import Event, Thread

from fastapi import HTTPException
from psycopg.types.json import Jsonb

from . import ingest, models
from .errors import ValidationFailure
from .store import digest, heartbeat_job, library, uid


def enqueue(db, row, actor, kind, manifest):
    identity = manifest['source_id'] if kind == 'parse' else digest(manifest)
    key = f'document:{kind}:{identity}'
    job = db.execute(
        '''insert into jobs(kb,id,actor,kind,manifest,epoch,request_key)
           values(%s,%s,%s,%s,%s,%s,%s) on conflict(kb,request_key) do nothing returning *''',
        (row['id'], uid(), actor, kind, Jsonb(manifest), row['epoch'], key),
    ).fetchone()
    if job:
        return job
    existing = db.execute('select * from jobs where kb=%s and request_key=%s', (row['id'], key)).fetchone()
    if existing['kind'] != kind:
        raise HTTPException(409, '任务键冲突')
    return existing


def extraction_manifest(draft, doc):
    return {
        'source_id': doc['source_id'], 'filename': doc['filename'], 'sha256': doc['sha256'],
        'ontology_digest': digest(draft['ontology']), 'model': models.model_name('CHAT'),
    }


def queue_extraction(db, row, actor, doc):
    return enqueue(db, row, actor, 'extract', extraction_manifest(row['draft'], doc))


def check_input(draft, manifest):
    doc = draft['documents'].get(manifest['source_id'])
    if not doc or extraction_manifest(draft, doc) != manifest:
        raise ValidationFailure('资料、本体或模型已变更，请重新发起抽取', stage='ingest')
    return doc


@contextmanager
def renewing(store, job, seconds):
    # Native OCR and model calls may block for longer than a lease.
    stop = Event()

    def beat():
        while not stop.wait(seconds / 3):
            try:
                with store.connect() as db:
                    heartbeat_job(db, job['kb'], job['id'], job['lease'], seconds)
            except HTTPException:
                return  # Cancelled or reclaimed. The final write is also fenced.

    thread = Thread(target=beat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def progress(db, job, percent):
    changed = db.execute(
        '''update jobs set progress=%s where kb=%s and id=%s and lease=%s and expires>clock_timestamp()''',
        (percent, job['kb'], job['id'], job['lease']),
    )
    if not changed.rowcount:
        raise HTTPException(409, '任务已取消或租约无效')


def process_document(store, job, seconds):
    kb, actor, manifest = job['kb'], job['actor'], job['manifest']
    with renewing(store, job, seconds):
        with store.connect() as db:
            draft = library(db, kb, actor, ingest.EDIT)['draft']
            progress(db, job, 20)
        if job['kind'] == 'parse':
            data = store.read(kb, manifest['object_key'])
            parsed = ingest.parse_staged(manifest, data)
        else:
            doc = check_input(draft, manifest)
            proposals = ingest.propose_candidates(kb, draft, [doc])
        with store.connect() as db:
            progress(db, job, 85)
        with store.connect() as db:
            row = library(db, kb, actor, ingest.EDIT, lock=True)
            draft = row['draft']
            if job['kind'] == 'parse':
                saved = ingest.attach_document(db, row, actor, parsed)
                result = {'revision': saved['revision'], 'parse_status': parsed['parse_status'],
                          'ocr_status': parsed['ocr_status'], 'extraction_job': None}
                if draft.get('ontology'):
                    result['extraction_job'] = queue_extraction(db, row, actor, saved['document'])['id']
            else:
                check_input(draft, manifest)
                saved = ingest.append_candidates(db, row, actor, proposals)
                result = {'revision': saved['revision'], 'count': saved['count']}
            # Roll back the draft and any child job if we lost ownership mid-flight.
            updated = db.execute(
                '''update jobs set state='completed', progress=100, result=%s, lease=null, expires=null
                   where kb=%s and id=%s and state='building' and lease=%s and expires>clock_timestamp()
                   returning *''', (Jsonb(result), kb, job['id'], job['lease']),
            ).fetchone()
            if not updated:
                raise HTTPException(409, '任务已取消或租约无效')
            return updated
