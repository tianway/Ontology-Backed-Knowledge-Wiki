from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from psycopg.types.json import Jsonb

TOKEN_OWNER = 'a'
TOKEN_EDITOR = 'b'
TOKEN_READER = 'c'
TOKEN_REVIEWER = 'd'
TOKEN_OUTSIDER = 'e'


@contextmanager
def as_user(app, token):
    with TestClient(app, headers={'Authorization': f'Bearer {token}'}) as client:
        yield client


def create_kb(client, name='A'):
    response = client.post('/api/kb', json={'name': name})
    assert response.status_code == 200, response.text
    return response.json()['id']


def ontology(prefix='x'):
    return {
        'name': f'{prefix}-schema',
        'types': [
            {
                'id': f'{prefix}_node',
                'name': f'{prefix} Node',
                'properties': [
                    {'id': 'label', 'name': 'Label', 'kind': 'string', 'required': True},
                    {'id': 'score', 'name': 'Score', 'kind': 'number', 'minimum': 0, 'maximum': 10, 'default': 5},
                    {'id': 'status', 'name': 'Status', 'kind': 'enum', 'values': ['new', 'done'], 'default': 'new'},
                ],
            },
            {'id': f'{prefix}_tag', 'name': f'{prefix} Tag'},
        ],
        'relations': [
            {
                'id': f'{prefix}_rel',
                'name': f'{prefix} Rel',
                'source': f'{prefix}_node',
                'target': f'{prefix}_tag',
                'cardinality': 'one-many',
            }
        ],
    }


def draft_patch(app, kb, mutate, bump=False):
    with app.state.store.connect() as db:
        row = db.execute('select draft,revision from libraries where id=%s for update', (kb,)).fetchone()
        draft = row['draft']
        mutate(draft)
        revision = row['revision'] + (1 if bump else 0)
        db.execute('update libraries set draft=%s, revision=%s where id=%s', (Jsonb(draft), revision, kb))
        return revision


def setup_approved(app, client, prefix='x'):
    kb = create_kb(client, prefix)
    schema = ontology(prefix)
    response = client.put(f'/api/kb/{kb}/ontology', json={'revision': 0, 'ontology': schema})
    assert response.status_code == 200, response.text
    response = client.post(f'/api/kb/{kb}/ontology/approve', json={'revision': 1})
    assert response.status_code == 200, response.text
    return kb, schema, response.json()['ontology_version'], response.json()['revision']


def add_valid_graph(draft, prefix='x'):
    doc = next(iter(draft['documents'].values()))
    refs = [{'source_id': doc['source_id'], 'quote': 'One', 'char_start': 0, 'char_end': 3}]

    draft['pages'] = {'home': {'title': 'Home', 'body': 'hello world'}}
    draft['graph'] = {
        'entities': [
            {'name': 'e1', 'provenance': refs, 'id': 'e1', 'type': f'{prefix}_node', 'properties': {'label': 'One', 'score': 3, 'status': 'new'}},
            {'name': 'e2', 'provenance': refs, 'id': 'e2', 'type': f'{prefix}_tag', 'properties': {}},
        ],
        'relations': [
            {'name': 'rel1', 'provenance': refs, 'id': 'rel1', 'kind': f'{prefix}_rel', 'source': 'e1', 'target': 'e2'},
        ],
        'claims': [],
    }


def publish(client, kb, revision, key):
    response = client.post(
        f'/api/kb/{kb}/publish',
        json={'revision': revision, 'idempotency_key': key},
    )
    assert response.status_code == 200, response.text
    return response.json()


def process(client, kb, job_id):
    response = client.post(f'/api/kb/{kb}/jobs/{job_id}/process', json={})
    assert response.status_code == 200, response.text
    return response.json()


def test_two_kb_isolation_and_custom_ontology(app):
    with as_user(app, TOKEN_OWNER) as owner, as_user(app, TOKEN_EDITOR) as other:
        kb1 = create_kb(owner, 'Alpha')
        kb2 = create_kb(other, 'Beta')
        schema1 = ontology('alpha')
        schema2 = ontology('beta')
        assert owner.post(f'/api/kb/{kb1}/ontology/validate', json=schema1).status_code == 200
        assert other.post(f'/api/kb/{kb2}/ontology/validate', json=schema2).status_code == 200
        invalid = ontology('alpha')
        invalid['relations'][0]['target'] = 'beta_tag'
        response = owner.post(f'/api/kb/{kb1}/ontology/validate', json=invalid)
        assert response.status_code == 422 and response.json()['detail']['issues']
        assert owner.put(f'/api/kb/{kb1}/ontology', json={'revision': 0, 'ontology': schema1}).status_code == 200
        v1 = owner.post(f'/api/kb/{kb1}/ontology/approve', json={'revision': 1}).json()['ontology_version']
        assert other.put(f'/api/kb/{kb2}/ontology', json={'revision': 0, 'ontology': schema2}).status_code == 200
        v2 = other.post(f'/api/kb/{kb2}/ontology/approve', json={'revision': 1}).json()['ontology_version']
        assert v1 != v2
        assert other.get(f'/api/kb/{kb1}').status_code == 404
        assert owner.get(f'/api/kb/{kb2}').status_code == 404
        assert other.put(f'/api/kb/{kb1}/ontology', json={'revision': 0, 'ontology': schema2}).status_code == 404
        assert owner.put(f'/api/kb/{kb2}/ontology', json={'revision': 0, 'ontology': schema1}).status_code == 404
        assert [x['id'] for x in owner.get('/api/status').json()['libraries']] == [kb1]
        assert [x['id'] for x in other.get('/api/status').json()['libraries']] == [kb2]
        detail1 = owner.get(f'/api/kb/{kb1}').json()
        detail2 = other.get(f'/api/kb/{kb2}').json()
        assert detail1['draft']['ontology'] == schema1
        assert detail2['draft']['ontology'] == schema2
        job1 = publish(owner, kb1, 2, 'shared-key')
        job2 = publish(other, kb2, 2, 'shared-key')
        assert job1['id'] != job2['id']
        assert process(owner, kb1, job1['id'])['state'] == 'published'
        assert process(other, kb2, job2['id'])['state'] == 'published'
        releases1 = owner.get(f'/api/kb/{kb1}/releases').json()
        releases2 = other.get(f'/api/kb/{kb2}/releases').json()
        assert [r['version'] for r in releases1] == [job1['id']]
        assert [r['version'] for r in releases2] == [job2['id']]
        assert other.get(f'/api/kb/{kb1}/releases').status_code == 404
        assert owner.get(f'/api/kb/{kb1}/jobs/{job2["id"]}').status_code == 404


def test_membership_and_role_permissions(app):
    with as_user(app, TOKEN_OWNER) as owner, as_user(app, TOKEN_EDITOR) as editor, \
            as_user(app, TOKEN_READER) as reader, as_user(app, TOKEN_REVIEWER) as reviewer:
        kb = create_kb(owner, 'Perm')
        assert owner.put(f'/api/kb/{kb}/members', json={'actor': 'two', 'role': 'editor'}).status_code == 200
        assert owner.put(f'/api/kb/{kb}/members', json={'actor': 'three', 'role': 'reader'}).status_code == 200
        assert owner.put(f'/api/kb/{kb}/members', json={'actor': 'four', 'role': 'reviewer'}).status_code == 200
        assert owner.put(f'/api/kb/{kb}/members', json={'actor': 'ghost', 'role': 'reader'}).status_code == 422
        assert owner.put(f'/api/kb/{kb}/members', json={'actor': 'one', 'role': 'remove'}).status_code == 422
        assert editor.put(f'/api/kb/{kb}/members', json={'actor': 'four', 'role': 'remove'}).status_code == 403
        assert reader.put(f'/api/kb/{kb}/members', json={'actor': 'four', 'role': 'remove'}).status_code == 403
        with TestClient(app) as anonymous:
            assert anonymous.get('/api/status').status_code == 401
            assert anonymous.get('/api/status', headers={'Authorization': 'Bearer nope'}).status_code == 401
        schema = ontology('perm')
        assert reader.get(f'/api/kb/{kb}').json().get('draft') is None
        assert reader.put(f'/api/kb/{kb}/ontology', json={'revision': 0, 'ontology': schema}).status_code == 403
        assert reader.post(f'/api/kb/{kb}/ontology/approve', json={'revision': 0}).status_code == 403
        assert reader.post(f'/api/kb/{kb}/publish', json={'revision': 0, 'idempotency_key': 'x'}).status_code == 403
        assert reader.get(f'/api/kb/{kb}/ontology/versions').status_code == 403
        assert editor.put(f'/api/kb/{kb}/ontology', json={'revision': 0, 'ontology': schema}).status_code == 200
        assert editor.get(f'/api/kb/{kb}').json()['draft']['ontology'] == schema
        assert editor.post(f'/api/kb/{kb}/ontology/approve', json={'revision': 1}).status_code == 403
        assert editor.post(f'/api/kb/{kb}/publish', json={'revision': 1, 'idempotency_key': 'x'}).status_code == 403
        assert reviewer.put(f'/api/kb/{kb}/ontology', json={'revision': 1, 'ontology': schema}).status_code == 403
        approved = reviewer.post(f'/api/kb/{kb}/ontology/approve', json={'revision': 1})
        assert approved.status_code == 200, approved.text
        assert approved.json()['revision'] == 2
        job = publish(reviewer, kb, 2, 'perm-key')
        assert editor.post(f'/api/kb/{kb}/jobs/{job["id"]}/retry').status_code == 403
        assert process(reviewer, kb, job['id'])['state'] == 'published'
        releases = reader.get(f'/api/kb/{kb}/releases')
        assert releases.status_code == 200
        assert [r['version'] for r in releases.json()] == [job['id']]
        assert reader.post(f'/api/kb/{kb}/rollback', json={'version': job['id']}).status_code == 403
        assert editor.post(f'/api/kb/{kb}/rollback', json={'version': job['id']}).status_code == 403
        assert reader.post(f'/api/kb/{kb}/query', json={'question': 'x'}).json()['version'] == job['id']
        assert owner.post(f'/api/kb/{kb}/rollback', json={'version': 'missing'}).status_code == 404


def test_reader_job_manifest_redaction_and_outsider_access_denial(app):
    with as_user(app, TOKEN_OWNER) as owner, as_user(app, TOKEN_READER) as reader, \
            as_user(app, TOKEN_OUTSIDER) as outsider:
        kb, _, _, revision = setup_approved(app, owner, 'job-visibility')
        assert owner.put(f'/api/kb/{kb}/members', json={'actor': 'three', 'role': 'reader'}).status_code == 200
        job = publish(owner, kb, revision, 'job-visibility-key')
        job_id = job['id']
        job_path = f'/api/kb/{kb}/jobs/{job_id}'

        detail = reader.get(f'/api/kb/{kb}').json()
        assert 'draft' not in detail and 'jobs' not in detail
        assert 'manifest' not in reader.get(job_path).json()
        assert all('manifest' not in item for item in reader.get(f'/api/kb/{kb}/jobs').json())
        assert reader.post(f'{job_path}/claim', json={}).status_code == 403
        assert outsider.get(job_path).status_code == 404
        assert outsider.post(f'{job_path}/claim', json={}).status_code == 404


def test_optimistic_revision_conflicts(app):
    with as_user(app, TOKEN_OWNER) as owner:
        kb = create_kb(owner, 'Rev')
        schema = ontology('rev')
        path = f'/api/kb/{kb}/ontology'
        assert owner.put(path, json={'revision': 0, 'ontology': schema}).status_code == 200
        stale = owner.put(path, json={'revision': 0, 'ontology': schema})
        assert stale.status_code == 409
        assert stale.json()['detail']['revision'] == 1
        assert stale.json()['detail']['current_revision'] == 1
        assert stale.headers['X-Current-Revision'] == '1'
        stale_approve = owner.post(path + '/approve', json={'revision': 0})
        assert stale_approve.status_code == 409
        assert stale_approve.json()['detail']['revision'] == 1
        assert owner.post(path + '/approve', json={'revision': 1}).status_code == 200
        stale_publish = owner.post(
            f'/api/kb/{kb}/publish',
            json={'revision': 1, 'idempotency_key': 'rev-key'},
        )
        assert stale_publish.status_code == 409
        assert stale_publish.json()['detail']['revision'] == 2
        assert owner.put(path, json={'revision': 2, 'ontology': schema}).status_code == 200
        stale_approve2 = owner.post(path + '/approve', json={'revision': 2})
        assert stale_approve2.status_code == 409
        assert stale_approve2.json()['detail']['revision'] == 3


def test_publish_freeze_idempotency_atomic_switch_and_rollback(app):
    with as_user(app, TOKEN_OWNER) as owner:
        kb, _, ontology_version, revision = setup_approved(app, owner, 'flow')
        uploaded = owner.post(f'/api/kb/{kb}/documents', files={'file': ('proof.txt', b'One', 'text/plain')})
        assert uploaded.status_code == 200
        from backend import worker
        worker.run_once(app.state.store)
        revision = draft_patch(app, kb, lambda draft: add_valid_graph(draft, 'flow'), bump=True)
        job = publish(owner, kb, revision, 'freeze-key')
        assert job['state'] == 'queued'
        assert job['revision'] == revision
        assert job['ontology_version'] == ontology_version
        assert job['digest'] == job['manifest_digest']
        assert job['manifest']['pages'] == {'home': {'title': 'Home', 'body': 'hello world'}}
        replay = publish(owner, kb, revision, 'freeze-key')
        assert replay['id'] == job['id'] and replay['digest'] == job['digest']
        assert sum(job['kind'] == 'publish' for job in owner.get(f'/api/kb/{kb}').json()['jobs']) == 1
        revision2 = draft_patch(app, kb, lambda draft: draft['pages'].update({'home': {'title': 'Changed', 'body': 'updated'}}), bump=True)
        replay_after_edit = publish(owner, kb, revision, 'freeze-key')
        assert replay_after_edit['id'] == job['id'] and replay_after_edit['digest'] == job['digest']
        frozen = owner.get(f'/api/kb/{kb}/jobs/{job["id"]}').json()
        assert frozen['manifest']['pages'] == {'home': {'title': 'Home', 'body': 'hello world'}}
        assert frozen['state'] == 'queued'
        reused = owner.post(
            f'/api/kb/{kb}/publish',
            json={'revision': revision2, 'idempotency_key': 'freeze-key'},
        )
        assert reused.status_code == 409
        done = process(owner, kb, job['id'])
        assert done['state'] == 'published' and done['switched'] is True
        detail = owner.get(f'/api/kb/{kb}').json()
        assert detail['active'] == job['id'] and detail['state'] == 'published'
        releases = owner.get(f'/api/kb/{kb}/releases').json()
        assert len(releases) == 1
        assert releases[0]['version'] == job['id']
        assert releases[0]['digest'] == job['digest']
        assert releases[0]['ontology_version'] == ontology_version
        assert releases[0]['revision'] == revision
        assert releases[0]['active'] is True and releases[0]['status'] == 'active'
        assert owner.post(f'/api/kb/{kb}/query', json={'question': 'q'}).json()['version'] == job['id']
        with app.state.store.connect() as db:
            assert db.execute('select count(*) as n from entities where kb=%s and version=%s', (kb, job['id'])).fetchone()['n'] == 2
            assert db.execute('select count(*) as n from relations where kb=%s and version=%s', (kb, job['id'])).fetchone()['n'] == 1
        with pytest.raises(Exception):
            with app.state.store.connect() as db:
                db.execute("update releases set digest='x' where kb=%s and version=%s", (kb, job['id']))
        job2 = publish(owner, kb, revision2, 'freeze-key-2')
        assert job2['digest'] != job['digest']
        assert process(owner, kb, job2['id'])['state'] == 'published'
        detail = owner.get(f'/api/kb/{kb}').json()
        assert detail['active'] == job2['id']
        rolled = owner.post(f'/api/kb/{kb}/rollback', json={'version': job['id']})
        assert rolled.status_code == 200, rolled.text
        assert rolled.json()['active'] == job['id']
        detail = owner.get(f'/api/kb/{kb}').json()
        assert detail['active'] == job['id'] and detail['state'] == 'published'
        releases = owner.get(f'/api/kb/{kb}/releases').json()
        by_version = {r['version']: r for r in releases}
        assert len(by_version) == 2
        assert by_version[job['id']]['active'] is True
        assert by_version[job2['id']]['active'] is False
        assert by_version[job2['id']]['digest'] == job2['digest']
        assert owner.post(f'/api/kb/{kb}/rollback', json={'version': 'missing'}).status_code == 404


def test_lease_heartbeat_and_retry_semantics(app):
    with as_user(app, TOKEN_OWNER) as owner:
        kb, _, _, revision = setup_approved(app, owner, 'lease')
        job = publish(owner, kb, revision, 'lease-key')
        job_id = job['id']
        claimed = owner.post(f'/api/kb/{kb}/jobs/{job_id}/claim', json={'lease_seconds': 60})
        assert claimed.status_code == 200, claimed.text
        lease1 = claimed.json()['lease']
        assert claimed.json()['state'] == 'building' and claimed.json()['attempts'] == 1
        assert owner.post(f'/api/kb/{kb}/jobs/{job_id}/claim', json={}).status_code == 409
        assert owner.post(f'/api/kb/{kb}/jobs/{job_id}/heartbeat', json={'lease': 'wrong'}).status_code == 409
        beat = owner.post(f'/api/kb/{kb}/jobs/{job_id}/heartbeat', json={'lease': lease1, 'lease_seconds': 120})
        assert beat.status_code == 200 and beat.json()['attempts'] == 1
        with app.state.store.connect() as db:
            db.execute(
                'update jobs set expires=%s where kb=%s and id=%s',
                (datetime.now(timezone.utc) - timedelta(minutes=1), kb, job_id),
            )
        reclaimed = owner.post(f'/api/kb/{kb}/jobs/{job_id}/claim', json={'lease_seconds': 60})
        assert reclaimed.status_code == 200, reclaimed.text
        lease2 = reclaimed.json()['lease']
        assert lease2 != lease1 and reclaimed.json()['attempts'] == 2
        assert owner.post(f'/api/kb/{kb}/jobs/{job_id}/heartbeat', json={'lease': lease1}).status_code == 409
        assert owner.post(f'/api/kb/{kb}/jobs/{job_id}/complete', json={'lease': lease1}).status_code == 409
        finished = owner.post(f'/api/kb/{kb}/jobs/{job_id}/complete', json={'lease': lease2})
        assert finished.status_code == 200, finished.text
        assert finished.json()['state'] == 'published' and finished.json()['switched'] is True
        assert owner.get(f'/api/kb/{kb}').json()['active'] == job_id
        assert owner.post(f'/api/kb/{kb}/jobs/{job_id}/retry').status_code == 409
        assert owner.get(f'/api/status/job/{job_id}').json()['state'] == 'published'


def test_failed_build_preserves_old_active_version_and_rollback(app):
    with as_user(app, TOKEN_OWNER) as owner:
        kb, _, _, _ = setup_approved(app, owner, 'fail')
        uploaded = owner.post(f'/api/kb/{kb}/documents', files={'file': ('proof.txt', b'One', 'text/plain')})
        assert uploaded.status_code == 200
        from backend import worker
        worker.run_once(app.state.store)
        revision = draft_patch(app, kb, lambda draft: add_valid_graph(draft, 'fail'), bump=True)
        good = publish(owner, kb, revision, 'good-key')
        assert process(owner, kb, good['id'])['state'] == 'published'
        assert owner.get(f'/api/kb/{kb}').json()['active'] == good['id']

        def break_graph(draft):
            draft['graph']['relations'].append(
                {'id': 'bad', 'kind': 'fail_rel', 'source': 'e1', 'target': 'missing'}
            )
        revision_bad = draft_patch(app, kb, break_graph, bump=True)
        bad = publish(owner, kb, revision_bad, 'bad-key')
        failed = process(owner, kb, bad['id'])
        assert failed['state'] == 'failed'
        assert failed['error'] and failed['switched'] is False
        detail = owner.get(f'/api/kb/{kb}').json()
        assert detail['active'] == good['id']
        assert detail['state'] == 'failed'
        assert owner.post(f'/api/kb/{kb}/query', json={'question': 'q'}).json()['version'] == good['id']
        releases = owner.get(f'/api/kb/{kb}/releases').json()
        assert [r['version'] for r in releases] == [good['id']]
        with app.state.store.connect() as db:
            assert db.execute('select count(*) as n from releases where kb=%s and version=%s', (kb, bad['id'])).fetchone()['n'] == 0
            assert db.execute('select count(*) as n from entities where kb=%s and version=%s', (kb, bad['id'])).fetchone()['n'] == 0
        retried = owner.post(f'/api/kb/{kb}/jobs/{bad["id"]}/retry')
        assert retried.status_code == 200, retried.text
        assert retried.json()['state'] == 'queued'
        assert retried.json()['id'] == bad['id']
        assert retried.json()['digest'] == bad['digest']
        assert retried.json()['request_key'] == 'bad-key'
        assert process(owner, kb, bad['id'])['state'] == 'failed'
        assert owner.get(f'/api/kb/{kb}').json()['active'] == good['id']
        rolled = owner.post(f'/api/kb/{kb}/rollback', json={'version': good['id']})
        assert rolled.status_code == 200 and rolled.json()['active'] == good['id']
        assert owner.get(f'/api/kb/{kb}').json()['state'] == 'published'


def test_rollback_fences_queued_publish_from_switching_active_version(app):
    with as_user(app, TOKEN_OWNER) as owner:
        kb, _, _, revision = setup_approved(app, owner, 'rollback-fence')
        first = publish(owner, kb, revision, 'rollback-fence-v1')
        assert process(owner, kb, first['id'])['switched'] is True

        revision2 = draft_patch(
            app,
            kb,
            lambda draft: draft.setdefault('pages', {}).update(
                {'home': {'title': 'v2', 'body': 'second release'}}
            ),
            bump=True,
        )
        second = publish(owner, kb, revision2, 'rollback-fence-v2')
        rolled = owner.post(f'/api/kb/{kb}/rollback', json={'version': first['id']})
        assert rolled.status_code == 200 and rolled.json()['active'] == first['id']

        completed = process(owner, kb, second['id'])
        assert completed['state'] == 'published'
        assert completed['switched'] is False
        detail = owner.get(f'/api/kb/{kb}').json()
        assert detail['active'] == first['id']
        assert detail['state'] == 'published'
        releases = {item['version']: item for item in owner.get(f'/api/kb/{kb}/releases').json()}
        assert releases[first['id']]['active'] is True
        assert releases[second['id']]['active'] is False


def test_concurrent_publish_reuses_the_same_idempotency_key(app):
    with as_user(app, TOKEN_OWNER) as owner:
        kb, _, _, revision = setup_approved(app, owner, 'idempotency')

        def submit():
            with as_user(app, TOKEN_OWNER) as client:
                return publish(client, kb, revision, 'same-request')

        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(submit)
            second = pool.submit(submit)
            assert first.result(timeout=5)['id'] == second.result(timeout=5)['id']
        assert len(owner.get(f'/api/kb/{kb}/jobs').json()) == 1


def test_document_delete_checks_draft_references_and_preserves_published_object(app):
    with as_user(app, TOKEN_OWNER) as owner, as_user(app, TOKEN_REVIEWER) as reviewer:
        kb, _, _, revision = setup_approved(app, owner, 'document-delete')
        assert owner.put(f'/api/kb/{kb}/members', json={'actor': 'four', 'role': 'reviewer'}).status_code == 200
        uploaded = owner.post(f'/api/kb/{kb}/documents', files={'file': ('proof.txt', b'One', 'text/plain')})
        assert uploaded.status_code == 200, uploaded.text
        from backend import worker
        worker.run_once(app.state.store)
        document = uploaded.json()['document']
        path = app.state.store.root / kb / document['object_key']
        assert path.exists()

        denied = reviewer.delete(f'/api/kb/{kb}/documents/{document["id"]}')
        assert denied.status_code == 403
        draft_patch(
            app,
            kb,
            lambda draft: draft.setdefault('pages', {}).update({
                'cited': {'title': 'Cited', 'body': 'text', 'evidence': [{'source_id': document['id']}]}
            }),
            bump=True,
        )
        blocked = owner.delete(f'/api/kb/{kb}/documents/{document["id"]}')
        assert blocked.status_code == 409
        assert 'Wiki' in blocked.json()['detail']

        draft_patch(app, kb, lambda draft: draft['pages'].clear(), bump=True)
        revision = owner.get(f'/api/kb/{kb}').json()['revision']
        job = publish(owner, kb, revision, 'keep-published-document')
        assert process(owner, kb, job['id'])['state'] == 'published'
        current_revision = owner.get(f'/api/kb/{kb}').json()['revision']
        deleted = owner.delete(
            f'/api/kb/{kb}/documents/{document["id"]}?revision={current_revision}'
        )
        assert deleted.status_code == 200, deleted.text
        assert owner.get(f'/api/kb/{kb}/documents').json() == []
        assert path.exists()
        with app.state.store.connect() as db:
            published = db.execute(
                "select manifest->'documents' ? %s as retained from releases where kb=%s and version=%s",
                (document['id'], kb, job['id']),
            ).fetchone()
        assert published['retained'] is True

        draft_upload = owner.post(
            f'/api/kb/{kb}/documents', files={'file': ('draft-only.txt', b'Draft source', 'text/plain')}
        )
        assert draft_upload.status_code == 200, draft_upload.text
        worker.run_once(app.state.store)
        draft_document = draft_upload.json()['document']
        draft_path = app.state.store.root / kb / draft_document['object_key']
        assert draft_path.exists()
        removed = owner.delete(f'/api/kb/{kb}/documents/{draft_document["id"]}')
        assert removed.status_code == 200, removed.text
        assert not draft_path.exists()


def test_library_delete_is_owner_only_and_cleans_rows_and_objects(app):
    with as_user(app, TOKEN_OWNER) as owner, as_user(app, TOKEN_EDITOR) as editor:
        kb = create_kb(owner, 'delete-library')
        assert owner.put(f'/api/kb/{kb}/members', json={'actor': 'two', 'role': 'editor'}).status_code == 200
        uploaded = owner.post(f'/api/kb/{kb}/documents', files={'file': ('proof.txt', b'One', 'text/plain')})
        assert uploaded.status_code == 200, uploaded.text
        path = app.state.store.root / kb / uploaded.json()['document']['object_key']
        assert path.exists()
        denied = editor.delete(f'/api/kb/{kb}')
        assert denied.status_code == 403
        deleted = owner.delete(f'/api/kb/{kb}?revision=0')
        assert deleted.status_code == 200, deleted.text
        assert not path.parent.exists()
        assert owner.get(f'/api/kb/{kb}').status_code == 404
        with app.state.store.connect() as db:
            for table in ('members', 'revisions', 'ontology_versions', 'ontology_candidates', 'jobs', 'releases', 'artifacts', 'entities', 'relations', 'chunks'):
                assert db.execute(f'select count(*) as n from {table} where kb=%s', (kb,)).fetchone()['n'] == 0
            assert db.execute('select count(*) as n from libraries where id=%s', (kb,)).fetchone()['n'] == 0


def test_library_delete_scope_does_not_disable_release_immutability(app):
    with as_user(app, TOKEN_OWNER) as owner:
        retained_kb, _, _, revision = setup_approved(app, owner, 'retained-release')
        published = publish(owner, retained_kb, revision, 'retained-release-key')
        assert process(owner, retained_kb, published['id'])['state'] == 'published'
        disposable_kb = create_kb(owner, 'disposable')
        assert owner.delete(f'/api/kb/{disposable_kb}').status_code == 200
        with pytest.raises(Exception, match='published versions are immutable'):
            with app.state.store.connect() as db:
                db.execute(
                    'delete from releases where kb=%s and version=%s',
                    (retained_kb, published['id']),
                )
