import hashlib
import json
import os
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4
import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from fastapi import HTTPException

LEASE_SECONDS = 600



def uid():
    return uuid4().hex


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()


def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def conflict(current):
    raise HTTPException(
        409,
        detail={
            'message': '修订已变更，请刷新并合并后重试',
            'revision': current,
            'current_revision': current,
        },
        headers={'X-Current-Revision': str(current)},
    )


class Store:
    def __init__(self, url, root=Path('.runtime/objects'), schema='wiki'):
        self.url = url
        self.root = root
        self.schema = schema
        self.bucket = os.getenv('WIKI_BUCKET')
        if self.bucket:
            import boto3
            self.s3 = boto3.client('s3')
        with self.connect() as db:
            db.execute('select pg_advisory_xact_lock(23987141)')
            db.execute(sql.SQL('create schema if not exists {}').format(sql.Identifier(schema)))
            db.execute(Path(__file__).with_name('schema.sql').read_text(encoding='utf8'))

    def connect(self):
        db = psycopg.connect(self.url, row_factory=dict_row)
        db.execute(sql.SQL('SET search_path TO {}, public').format(sql.Identifier(self.schema)))
        return db

    def put(self, kb, data):
        key = hashlib.sha256(data).hexdigest()
        if self.bucket:
            self.s3.put_object(Bucket=self.bucket, Key=f'{kb}/{key}', Body=data)
        else:
            path = self.root / kb / key
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(uid())
            tmp.write_bytes(data)
            tmp.replace(path)
        return key

    def read(self, kb, key):
        if self.bucket:
            data = self.s3.get_object(Bucket=self.bucket, Key=f'{kb}/{key}')['Body'].read()
        else:
            data = (self.root / kb / key).read_bytes()
        if hashlib.sha256(data).hexdigest() != key:
            raise ValueError('对象摘要不一致')
        return data

    def delete_object(self, kb, key):
        if self.bucket:
            self.s3.delete_object(Bucket=self.bucket, Key=f'{kb}/{key}')
        else:
            (self.root / kb / key).unlink(missing_ok=True)

    def delete_library_objects(self, kb):
        if self.bucket:
            paginator = self.s3.get_paginator('list_objects_v2')
            for page in paginator.paginate(Bucket=self.bucket, Prefix=f'{kb}/'):
                objects = [{'Key': item['Key']} for item in page.get('Contents', [])]
                for offset in range(0, len(objects), 1000):
                    result = self.s3.delete_objects(
                        Bucket=self.bucket,
                        Delete={'Objects': objects[offset:offset + 1000]},
                    )
                    if result.get('Errors'):
                        raise RuntimeError('对象存储未能完整清理知识库文件')
        else:
            shutil.rmtree(self.root / kb, ignore_errors=True)


def library(db, kb, actor, roles=None, revision=None, *, lock=False):
    query = '''select l.*,m.role from libraries l join members m on m.kb=l.id
               where l.id=%s and m.actor=%s'''
    if revision is not None or lock:
        query += ' for update of l'
    if lock:
        query += ' for share of m'
    row = db.execute(query, (kb, actor)).fetchone()
    if not row:
        raise HTTPException(404, '知识库不存在或无访问权限')
    if roles and row['role'] not in roles:
        raise HTTPException(403, '需要对应的成员权限')
    if revision is not None and row['revision'] != revision:
        conflict(row['revision'])
    if row['role'] == 'reader':
        # All content helpers share this gate. A reader never receives draft content.
        published = release(db, kb, row['active'])['manifest'] if row['active'] else {}
        row['draft'] = published
        row['revision'] = published.get('revision', 0)
    return row


def save(db, row, actor, action):
    old = row['revision']
    rev = old + 1
    cur = db.execute(
        'update libraries set draft=%s, revision=%s where id=%s and revision=%s',
        (Jsonb(row['draft']), rev, row['id'], old),
    )
    if cur.rowcount != 1:
        fresh = db.execute('select revision from libraries where id=%s', (row['id'],)).fetchone()
        conflict(fresh['revision'] if fresh else old)
    db.execute(
        'insert into revisions(kb,revision,actor,action,draft) values (%s,%s,%s,%s,%s)',
        (row['id'], rev, actor, action, Jsonb(row['draft'])),
    )
    row['revision'] = rev
    return {'revision': rev}


def release(db, kb, version):
    result = db.execute('select * from releases where kb=%s and version=%s', (kb, version)).fetchone()
    if not result:
        raise HTTPException(404, '未找到发布版本')
    return result


def job_digest(job):
    return digest(job['manifest'])


def job_view(job, detail=False):
    data = {
        'id': job['id'],
        'job': job['id'],
        'kind': job['kind'],
        'progress': 100 if job['state'] == 'published' else job['progress'],
        'result': job['result'],
        'kb': job['kb'],
        'actor': job['actor'],
        'state': job['state'],
        'attempts': job['attempts'],
        'error': job.get('error'),
        'request_key': job.get('request_key'),
        'epoch': job.get('epoch'),
        'created': job.get('created'),
        'expires': job.get('expires'),
        'digest': job_digest(job),
        'manifest_digest': job_digest(job),
    }
    if detail:
        data['manifest'] = job['manifest']
    return data


def claim_job(db, kb, job_id, lease_seconds=LEASE_SECONDS):
    job = db.execute('select * from jobs where kb=%s and id=%s for update', (kb, job_id)).fetchone()
    if not job:
        raise HTTPException(404, '未找到任务')
    if job['state'] in ('completed', 'published', 'cancelled'):
        raise HTTPException(409, '任务已结束')
    if job['state'] == 'failed':
        raise HTTPException(409, '任务已失败，请先重试')
    now = datetime.now(timezone.utc)
    if job['state'] == 'building' and job.get('expires') and job['expires'] > now:
        raise HTTPException(409, '任务租约仍有效')
    lease = uid()
    expires = now + timedelta(seconds=lease_seconds)
    updated = db.execute(
        '''update jobs set state='building', progress=5, attempts=attempts+1, lease=%s, expires=%s, error=null
           where kb=%s and id=%s returning *''',
        (lease, expires, kb, job_id),
    ).fetchone()
    if job['kind'] == 'publish':
        db.execute("update libraries set state='building' where id=%s and epoch=%s", (kb, job['epoch']))
    return updated, lease


def heartbeat_job(db, kb, job_id, lease, lease_seconds=LEASE_SECONDS):
    job = db.execute('select * from jobs where kb=%s and id=%s for update', (kb, job_id)).fetchone()
    if not job:
        raise HTTPException(404, '未找到任务')
    if job['state'] != 'building' or job.get('lease') != lease:
        raise HTTPException(409, '任务租约无效')
    now = datetime.now(timezone.utc)
    if job.get('expires') and job['expires'] <= now:
        raise HTTPException(409, '任务租约已过期')
    expires = now + timedelta(seconds=lease_seconds)
    updated = db.execute(
        'update jobs set expires=%s where kb=%s and id=%s returning *',
        (expires, kb, job_id),
    ).fetchone()
    return updated


def build_release(store, db, kb, job, lease):
    current = db.execute('select * from jobs where kb=%s and id=%s for update', (kb, job['id'])).fetchone()
    if not current:
        raise HTTPException(404, '未找到任务')
    if current['state'] != 'building' or current.get('lease') != lease:
        raise HTTPException(409, '任务租约无效')
    now = datetime.now(timezone.utc)
    if current.get('expires') and current['expires'] <= now:
        raise HTTPException(409, '任务租约已过期')
    manifest = current['manifest']
    from . import knowledge, retrieval
    if manifest.get('kb') != kb:
        raise ValueError('清单知识库不一致')
    checked = knowledge.validate_release_manifest(manifest)
    for doc in checked['documents'].values():
        store.read(kb, doc['object_key'])
    entities = checked['graph']['entities']
    relations = checked['graph']['relations']
    digest_value = job_digest(current)
    db.execute(
        'insert into releases(kb,version,manifest,digest) values(%s,%s,%s,%s)',
        (kb, current['id'], Jsonb(manifest), digest_value),
    )
    for entity in entities:
        db.execute(
            'insert into entities(kb,version,id,data) values(%s,%s,%s,%s)',
            (kb, current['id'], entity['id'], Jsonb(entity)),
        )
    for rel in relations:
        db.execute(
            'insert into relations(kb,version,source,target,kind,data) values(%s,%s,%s,%s,%s,%s)',
            (kb, current['id'], rel['source'], rel['target'], rel['kind'], Jsonb(rel)),
        )
    # All entry points build the index before the activity pointer can be committed.
    heartbeat_job(db, kb, current['id'], lease, LEASE_SECONDS)
    index = retrieval.index_release(
        db, kb, current['id'], manifest,
        heartbeat=lambda: heartbeat_job(db, kb, current['id'], lease, LEASE_SECONDS),
    )
    if index['chunks'] != len(checked['pages']) + sum(len(doc['chunks']) for doc in checked['documents'].values()):
        raise ValueError('发布索引分块不完整')
    artifact = {'manifest_digest': digest_value, 'index': index}
    artifact_key = store.put(kb, canonical(artifact))
    store.read(kb, artifact_key)
    db.execute('insert into artifacts(kb,version,digest) values(%s,%s,%s)', (kb, current['id'], artifact_key))
    switched = db.execute(
        "update libraries set active=%s, state='published' where id=%s and epoch=%s",
        (current['id'], kb, current['epoch']),
    ).rowcount == 1
    updated = db.execute(
        "update jobs set state='published', progress=100, error=null, lease=null, expires=null where kb=%s and id=%s returning *",
        (kb, current['id']),
    ).fetchone()
    return updated, switched


def fail_job(db, kb, job_id, lease, error, result=None):
    job = db.execute('select * from jobs where kb=%s and id=%s for update', (kb, job_id)).fetchone()
    if not job:
        raise HTTPException(404, '未找到任务')
    if job['state'] in ('completed', 'published', 'cancelled'):
        raise HTTPException(409, '任务已结束')
    if job['state'] != 'building' or not lease or job.get('lease') != lease or job['expires'] <= datetime.now(timezone.utc):
        raise HTTPException(409, '任务租约无效')
    updated = db.execute(
        "update jobs set state='failed', error=%s, result=%s, lease=null, expires=null where kb=%s and id=%s returning *",
        (error, Jsonb(result) if result else None, kb, job_id),
    ).fetchone()
    if job['kind'] == 'publish':
        db.execute("update libraries set state='failed' where id=%s and epoch=%s", (kb, job['epoch']))
    return updated


def retry_job(db, kb, job_id, actor):
    job = db.execute('select * from jobs where kb=%s and id=%s for update', (kb, job_id)).fetchone()
    if not job:
        raise HTTPException(404, '未找到任务')
    if job['state'] in ('completed', 'published'):
        raise HTTPException(409, '任务已完成，无需重试')
    if job['state'] == 'building':
        raise HTTPException(409, '任务正在构建中')
    if job['state'] in ('failed', 'cancelled'):
        updated = db.execute(
            "update jobs set state='queued', progress=0, result=null, actor=%s, error=null, lease=null, expires=null where kb=%s and id=%s returning *",
            (job['actor'] if job['kind'] == 'publish' else actor, kb, job_id),
        ).fetchone()
        if job['kind'] == 'publish':
            db.execute("update libraries set state='building' where id=%s and epoch=%s", (kb, job['epoch']))
        return updated
    return job


def cancel_job(db, kb, job_id):
    job = db.execute(
        '''update jobs set state='cancelled', lease=null, expires=null
           where kb=%s and id=%s and kind in ('parse','extract') and state in ('queued','building')
           returning *''', (kb, job_id),
    ).fetchone()
    if not job:
        raise HTTPException(409, '只能取消排队中或执行中的资料任务')
    return job


def process_job(store, kb, job_id, lease_seconds=LEASE_SECONDS):
    with store.connect() as db:
        job, lease = claim_job(db, kb, job_id, lease_seconds)
    try:
        if job['kind'] in ('parse', 'extract'):
            from .document_jobs import process_document
            return process_document(store, {**job, 'lease': lease}, lease_seconds), False
        with store.connect() as db:
            return build_release(store, db, kb, job, lease)
    except Exception as exc:
        message = str(exc.detail) if isinstance(exc, HTTPException) else str(exc)
        with store.connect() as db:
            failed = fail_job(db, kb, job_id, lease, message)
        return failed, False


def run_job(store, kb, job_id, lease_seconds=LEASE_SECONDS):
    return process_job(store, kb, job_id, lease_seconds)


def complete_job(store, kb, job_id, lease):
    with store.connect() as db:
        job = db.execute('select * from jobs where kb=%s and id=%s', (kb, job_id)).fetchone()
        if not job:
            raise HTTPException(404, '未找到任务')
        if job['kind'] != 'publish':
            raise HTTPException(409, '资料任务由后台 Worker 完成')
    try:
        with store.connect() as db:
            return build_release(store, db, kb, job, lease)
    except Exception as exc:
        message = str(exc.detail) if isinstance(exc, HTTPException) else str(exc)
        with store.connect() as db:
            failed = fail_job(db, kb, job_id, lease, message)
        return failed, False
