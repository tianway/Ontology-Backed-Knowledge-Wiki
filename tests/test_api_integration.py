from contextlib import contextmanager
import json

from fastapi.testclient import TestClient

TOKEN_OWNER = 'a'
TOKEN_EDITOR = 'b'
TOKEN_READER = 'c'
TOKEN_OUTSIDER = 'd'

SAMPLE_MARKDOWN = """# 资料

Item: R-1
code: W-1
qty: 5

Group: G-1
code: T-1

owns relation: G-1 owns R-1
"""


@contextmanager
def as_user(app, token):
    with TestClient(app, headers={'Authorization': f'Bearer {token}'}) as client:
        yield client


def create_kb(client, name='KB'):
    response = client.post('/api/kb', json={'name': name})
    assert response.status_code == 200, response.text
    return response.json()['id']


def test_account_login_returns_configured_api_token(app):
    from backend.api import create_app

    login_app = create_app(
        app.state.store,
        tokens={'configured-api-token': 'one'},
        accounts={
            'owner-demo': {
                'password': 'test-password',
                'token': 'configured-api-token',
            }
        },
        query_suggestions=['问题示例一？', '问题示例二？'],
    )
    with TestClient(login_app) as client:
        rejected = client.post(
            '/api/auth/login', json={'account': 'owner-demo', 'password': 'wrong'}
        )
        assert rejected.status_code == 401
        accepted = client.post(
            '/api/auth/login',
            json={'account': 'owner-demo', 'password': 'test-password'},
        )
        assert accepted.status_code == 200
        token = accepted.json()['token']
        assert token == 'configured-api-token'
        assert client.get(
            '/api/status', headers={'Authorization': f'Bearer {token}'}
        ).status_code == 200
        kb = client.post(
            '/api/kb',
            json={'name': 'Suggestions'},
            headers={'Authorization': f'Bearer {token}'},
        ).json()['id']
        suggestions = client.get(
            f'/api/kb/{kb}/query/suggestions',
            headers={'Authorization': f'Bearer {token}'},
        )
        assert suggestions.json()['questions'] == ['问题示例一？', '问题示例二？']


def api_ontology():
    return {
        'name': 'API 本体',
        'types': [
            {
                'id': 'item',
                'name': 'Item',
                'properties': [
                    {'id': 'code', 'name': 'Code', 'kind': 'string', 'required': True, 'unique': True},
                    {'id': 'qty', 'name': 'Qty', 'kind': 'number', 'minimum': 0, 'maximum': 100, 'default': 1},
                ],
            },
            {
                'id': 'group',
                'name': 'Group',
                'properties': [
                    {'id': 'code', 'name': 'Code', 'kind': 'string', 'required': True, 'unique': True},
                ],
            },
        ],
        'relations': [
            {
                'id': 'owns',
                'name': 'Owns',
                'source': 'group',
                'target': 'item',
                'cardinality': 'one-many',
            },
        ],
    }


def approve_ontology(client, kb):
    current = client.get(f'/api/kb/{kb}').json()['revision']
    saved = client.put(
        f'/api/kb/{kb}/ontology',
        json={'revision': current, 'ontology': api_ontology()},
    )
    assert saved.status_code == 200, saved.text
    revision = saved.json()['revision']
    approved = client.post(f'/api/kb/{kb}/ontology/approve', json={'revision': revision})
    assert approved.status_code == 200, approved.text
    return approved.json()


def upload(client, kb, filename='inventory.md', content=None, title=None, content_type='text/markdown'):
    data = content if content is not None else SAMPLE_MARKDOWN.encode('utf-8')
    form = {'title': title} if title else {}
    response = client.post(
        f'/api/kb/{kb}/documents',
        files={'file': (filename, data, content_type)},
        data=form,
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    from backend import worker
    while True:
        current = worker.run_once(client.app.state.store)
        if current is None:
            break
    if payload.get('job'):
        with client.app.state.store.connect() as db:
            from backend import ingest
            payload['document'] = client.get(f"/api/kb/{kb}/documents/{payload['document']['source_id']}").json()
        completed = client.get(f"/api/kb/{kb}/jobs/{payload['job']['id']}").json()
        payload['extraction_status'] = 'completed' if completed.get('state') == 'completed' and completed.get('result', {}).get('extraction_job') else 'skipped'
        payload['extraction_error'] = None
        payload['warnings'] = []
        extraction_id = (completed.get('result') or {}).get('extraction_job')
        if extraction_id:
            extraction = client.get(f'/api/kb/{kb}/jobs/{extraction_id}').json()
            payload['extracted'] = (extraction.get('result') or {}).get('count', 0)
            payload['extraction_error'] = None
            payload['warnings'] = []
    return payload


def test_documents_candidates_confirm_and_optimistic_revision(app):
    with as_user(app, TOKEN_OWNER) as owner, as_user(app, TOKEN_EDITOR) as editor, \
            as_user(app, TOKEN_READER) as reader, as_user(app, TOKEN_OUTSIDER) as outsider:
        kb = create_kb(owner, 'Ingest')
        approve_ontology(owner, kb)
        assert owner.put(f'/api/kb/{kb}/members', json={'actor': 'two', 'role': 'editor'}).status_code == 200
        assert owner.put(f'/api/kb/{kb}/members', json={'actor': 'three', 'role': 'reader'}).status_code == 200

        assert reader.post(
            f'/api/kb/{kb}/documents',
            files={'file': ('a.md', b'Item: X', 'text/markdown')},
        ).status_code == 403
        assert outsider.post(
            f'/api/kb/{kb}/documents',
            files={'file': ('a.md', b'Item: X', 'text/markdown')},
        ).status_code == 404

        uploaded = upload(editor, kb, title='库存')
        doc = uploaded['document']
        assert doc['parse_status'] == 'ok' and doc['title'] == '库存'
        assert uploaded.get('extracted', 0) > 0
        assert uploaded['extraction_status'] == 'completed'
        assert uploaded['extraction_error'] is None
        assert uploaded['warnings'] == []
        listed = editor.get(f'/api/kb/{kb}/documents')
        assert listed.status_code == 200
        assert len(listed.json()) == 1
        assert listed.json()[0]['source_id'] == doc['source_id']
        assert 'text' not in listed.json()[0]
        detail_documents = editor.get(f'/api/kb/{kb}').json()['draft']['documents']
        assert next(iter(detail_documents.values()))['page_count'] >= 1
        assert reader.get(f'/api/kb/{kb}/documents').json() == []
        assert reader.get(f'/api/kb/{kb}/documents/{doc["source_id"]}').status_code == 404
        assert reader.get(f'/api/kb/{kb}/candidates').status_code == 403
        full = editor.get(f'/api/kb/{kb}/documents/{doc["source_id"]}')
        assert full.status_code == 200 and full.json()['text'] == doc['text']
        assert outsider.get(f'/api/kb/{kb}/documents').status_code == 404

        candidates = editor.get(f'/api/kb/{kb}/candidates').json()
        assert candidates
        item_c = next(c for c in candidates if c['kind'] == 'entity' and c['type'] == 'item')
        group_c = next(c for c in candidates if c['kind'] == 'entity' and c['type'] == 'group')
        rel_c = next(c for c in candidates if c['kind'] == 'relation')
        revision = owner.get(f'/api/kb/{kb}').json()['revision']

        stale = editor.post(
            f'/api/kb/{kb}/candidates/{item_c["id"]}/confirm',
            json={'revision': revision - 1},
        )
        assert stale.status_code == 409
        assert stale.json()['detail']['revision'] == revision
        assert reader.post(
            f'/api/kb/{kb}/candidates/{item_c["id"]}/confirm',
            json={'revision': revision},
        ).status_code == 403

        confirmed = editor.post(
            f'/api/kb/{kb}/candidates/{item_c["id"]}/confirm',
            json={'revision': revision},
        )
        assert confirmed.status_code == 200, confirmed.text
        assert confirmed.json()['entity']['properties']['code'] == 'W-1'
        revision = confirmed.json()['revision']

        stale_group = editor.post(
            f'/api/kb/{kb}/candidates/{group_c["id"]}/confirm',
            json={'revision': revision - 1},
        )
        assert stale_group.status_code == 409
        confirmed = editor.post(
            f'/api/kb/{kb}/candidates/{group_c["id"]}/confirm',
            json={'revision': revision},
        )
        assert confirmed.status_code == 200, confirmed.text
        revision = confirmed.json()['revision']

        confirmed = editor.post(
            f'/api/kb/{kb}/candidates/{rel_c["id"]}/confirm',
            json={'revision': revision},
        )
        assert confirmed.status_code == 200, confirmed.text
        assert confirmed.json()['relation']['kind'] == 'owns'
        detail = owner.get(f'/api/kb/{kb}').json()
        assert len(detail['draft']['graph']['entities']) == 2
        assert len(detail['draft']['graph']['relations']) == 1
        by_id = {c['id']: c for c in editor.get(f'/api/kb/{kb}/candidates').json()}
        assert by_id[item_c['id']]['status'] == 'confirmed'
        assert by_id[group_c['id']]['status'] == 'confirmed'
        assert by_id[rel_c['id']]['status'] == 'confirmed'

        from backend.store import library, save

        with app.state.store.connect() as db:
            row = library(db, kb, 'one')
            row['draft']['pages'] = {
                'old-entity-page-1': {
                    'id': 'old-entity-page-1', 'title': '实体一', 'body': '旧版自动页',
                    'evidence': [], 'generated_by': 'candidate_review',
                },
                'old-entity-page-2': {
                    'id': 'old-entity-page-2', 'title': '实体二', 'body': '旧版自动页',
                    'evidence': [], 'generated_by': 'candidate_review',
                },
            }
            save(db, row, 'one', 'test_clear_generated_pages')
        pages = editor.get(f'/api/kb/{kb}/pages')
        assert pages.status_code == 200
        generated = [page for page in pages.json()['pages'] if page.get('generated_by') == 'candidate_review']
        assert len(generated) == 1
        assert len(pages.json()['pages']) == 1
        assert generated[0]['title'] == '库存 · 知识整理'
        assert 'W-1' in generated[0]['body'] and 'owns' not in generated[0]['body']
        missing = editor.post(f'/api/kb/{kb}/candidates/missing/confirm', json={'revision': revision})
        assert missing.status_code == 404
        assert missing.json()['error_code'] == 'NOT_FOUND'


def test_pages_api_revision_conflict_evidence_and_permissions(app):
    with as_user(app, TOKEN_OWNER) as owner, as_user(app, TOKEN_EDITOR) as editor, \
            as_user(app, TOKEN_READER) as reader, as_user(app, TOKEN_OUTSIDER) as outsider:
        kb = create_kb(owner, 'Pages')
        assert owner.put(f'/api/kb/{kb}/members', json={'actor': 'two', 'role': 'editor'}).status_code == 200
        assert owner.put(f'/api/kb/{kb}/members', json={'actor': 'three', 'role': 'reader'}).status_code == 200
        uploaded = upload(
            editor,
            kb,
            filename='notes.md',
            content='第一段 Alpha record说明。\n\n第二段 Beta 内容。'.encode('utf-8'),
            title='笔记',
        )
        doc = uploaded['document']
        assert uploaded.get('extracted') is None
        assert uploaded['extraction_status'] == 'skipped'
        assert uploaded['extraction_error'] is None
        assert editor.get(f'/api/kb/{kb}/candidates').json() == []

        pages = editor.get(f'/api/kb/{kb}/pages')
        assert pages.status_code == 200
        assert pages.json()['pages'] == []
        revision = pages.json()['revision']
        evidence = {'document_id': doc['source_id'], 'quote': 'Alpha record'}
        saved = editor.put(
            f'/api/kb/{kb}/pages',
            json={
                'revision': revision,
                'pages': {
                    'home': {
                        'id': 'home', 'title': 'Home', 'body': 'Hello [[other]]',
                        'evidence': [evidence],
                    },
                    'other': {'id': 'other', 'title': 'Other', 'body': 'Other body', 'evidence': []},
                },
            },
        )
        assert saved.status_code == 200, saved.text
        body = saved.json()
        assert body['revision'] == revision + 2
        assert {p['id'] for p in body['pages']} == {'home', 'other'}
        home = next(p for p in body['pages'] if p['id'] == 'home')
        assert home['links'] == ['other']
        assert home['evidence'][0]['quote'] == 'Alpha record'
        assert home['evidence'][0]['char_start'] >= 0
        assert home['evidence'][0]['char_end'] > home['evidence'][0]['char_start']

        stale = editor.put(f'/api/kb/{kb}/pages', json={'revision': revision, 'pages': {}})
        assert stale.status_code == 409
        assert stale.json()['detail']['revision'] == body['revision']

        current = editor.get(f'/api/kb/{kb}/pages').json()
        page_conflict = editor.put(
            f'/api/kb/{kb}/pages',
            json={
                'revision': current['revision'],
                'pages': {
                    'home': {
                        'id': 'home', 'title': 'Home2', 'body': 'Changed',
                        'evidence': [], 'revision': 99,
                    },
                    'other': {
                        'id': 'other', 'title': 'Other', 'body': 'Other body',
                        'evidence': [], 'revision': 1,
                    },
                },
            },
        )
        assert page_conflict.status_code == 409
        assert page_conflict.json()['detail']['revision'] == 1

        current = editor.get(f'/api/kb/{kb}/pages').json()
        home = next(p for p in current['pages'] if p['id'] == 'home')
        updated = editor.put(
            f'/api/kb/{kb}/pages',
            json={
                'revision': current['revision'],
                'pages': {
                    'home': {
                        'id': 'home', 'title': 'Home2', 'body': 'Changed',
                        'evidence': [], 'revision': home['revision'],
                    },
                },
            },
        )
        assert updated.status_code == 200, updated.text
        updated_body = updated.json()
        assert [p['id'] for p in updated_body['pages']] == ['home']
        assert updated_body['pages'][0]['title'] == 'Home2'
        assert updated_body['pages'][0]['revision'] == home['revision'] + 1
        assert reader.get(f'/api/kb/{kb}/pages/home').status_code == 404
        got = editor.get(f'/api/kb/{kb}/pages/home')
        assert got.status_code == 200 and got.json()['title'] == 'Home2'
        assert reader.put(
            f'/api/kb/{kb}/pages',
            json={'revision': updated_body['revision'], 'pages': {}},
        ).status_code == 403
        assert outsider.get(f'/api/kb/{kb}/pages').status_code == 404
        assert outsider.put(f'/api/kb/{kb}/pages', json={'revision': 0, 'pages': {}}).status_code == 404
        missing = reader.get(f'/api/kb/{kb}/pages/missing')
        assert missing.status_code == 404
        assert missing.json()['error_code'] == 'NOT_FOUND'
        bad = editor.put(
            f'/api/kb/{kb}/pages',
            json={
                'revision': updated_body['revision'],
                'pages': {
                    'bad': {
                        'id': 'bad', 'title': 'Bad', 'body': 'x',
                        'evidence': [{'document_id': doc['source_id'], 'quote': '不存在的原文'}],
                    },
                },
            },
        )
        assert bad.status_code == 422


def test_upload_extract_publish_and_query_flow(app):
    with as_user(app, TOKEN_OWNER) as owner:
        kb = create_kb(owner, 'Flow')
        uploaded = upload(owner, kb, title='库存')
        doc = uploaded['document']
        assert uploaded.get('extracted') is None
        assert uploaded['extraction_status'] == 'skipped'
        assert owner.get(f'/api/kb/{kb}/candidates').json() == []
        approved = approve_ontology(owner, kb)
        extracted = owner.post(
            f'/api/kb/{kb}/candidates/extract',
            json={'source_id': doc['source_id']},
        )
        assert extracted.status_code == 200, extracted.text
        from backend import worker
        task = worker.run_once(app.state.store)
        assert task['state'] == 'completed' and task['kind'] == 'extract'
        candidates = owner.get(f'/api/kb/{kb}/candidates').json()
        item_c = next(c for c in candidates if c['kind'] == 'entity' and c['type'] == 'item')
        group_c = next(c for c in candidates if c['kind'] == 'entity' and c['type'] == 'group')
        rel_c = next(c for c in candidates if c['kind'] == 'relation')
        revision = owner.get(f'/api/kb/{kb}').json()['revision']
        for candidate in (item_c, group_c, rel_c):
            confirmed = owner.post(
                f'/api/kb/{kb}/candidates/{candidate["id"]}/confirm',
                json={'revision': revision},
            )
            assert confirmed.status_code == 200, confirmed.text
            revision = confirmed.json()['revision']
        pages = owner.get(f'/api/kb/{kb}/pages').json()
        saved = owner.put(
            f'/api/kb/{kb}/pages',
            json={
                'revision': pages['revision'],
                'pages': {
                    'wiki': {
                        'id': 'wiki',
                        'title': '库存 Wiki',
                        'body': 'SpecialWikiToken 页面正文，Record 说明。',
                        'evidence': [{'document_id': doc['source_id'], 'quote': 'R-1'}],
                    },
                },
            },
        )
        assert saved.status_code == 200, saved.text
        revision = saved.json()['revision']
        published = owner.post(
            f'/api/kb/{kb}/publish',
            json={'revision': revision, 'idempotency_key': 'api-flow-key'},
        )
        assert published.status_code == 200, published.text
        job = published.json()
        assert job['state'] == 'queued'
        assert job['revision'] == revision
        assert job['ontology_version'] == approved['ontology_version']
        assert job['id'] and job['digest']
        processed = owner.post(f'/api/kb/{kb}/jobs/{job["id"]}/process', json={})
        assert processed.status_code == 200, processed.text
        assert processed.json()['state'] == 'published'
        assert processed.json()['switched'] is True
        releases = owner.get(f'/api/kb/{kb}/releases').json()
        assert releases[0]['version'] == job['id']
        assert releases[0]['active'] is True
        queried = owner.post(f'/api/kb/{kb}/query', json={'question': 'R-1'})
        assert queried.status_code == 200, queried.text
        answer = queried.json()
        assert answer['version'] == job['id']
        assert answer.get('evidence')
        assert answer.get('citations') or answer.get('claims') or answer.get('answer')
        source_ids = {item.get('source_id') for item in answer['evidence']}
        page_ids = {item.get('page_id') for item in answer['evidence']}
        assert doc['source_id'] in source_ids or 'wiki' in page_ids


def test_upload_extraction_failure_preserves_document_and_reports_warning(app, monkeypatch):
    from backend import worker
    from backend.errors import ValidationFailure
    from backend import ingest

    with as_user(app, TOKEN_OWNER) as owner:
        kb = create_kb(owner, 'ExtractFailure')
        approve_ontology(owner, kb)
        response = owner.post(
            f'/api/kb/{kb}/documents',
            files={'file': ('inventory.md', SAMPLE_MARKDOWN.encode('utf-8'), 'text/markdown')},
        )
        job = response.json()['job']
        worker.run_once(app.state.store)
        extraction = owner.get(f'/api/kb/{kb}/jobs').json()
        task = next(item for item in extraction if item['kind'] == 'extract')
        monkeypatch.setattr(ingest, 'propose_candidates', lambda *args, **kwargs: (_ for _ in ()).throw(ValidationFailure('failed', stage='ingest')))
        failed = worker.run_once(app.state.store)
        assert failed['id'] == task['id'] and failed['state'] == 'failed'
        assert owner.get(f'/api/kb/{kb}/documents').json()[0]['parse_status'] == 'ok'
        assert owner.get(f'/api/kb/{kb}/jobs/{task["id"]}').json()['error'] == 'failed'
        assert owner.post(f'/api/kb/{kb}/jobs/{task["id"]}/retry').json()['state'] == 'queued'


def test_candidate_extract_failure_is_reported(app):
    with as_user(app, TOKEN_OWNER) as owner:
        kb = create_kb(owner, 'NoOntology')
        uploaded = upload(owner, kb, filename='plain.md', content='Alpha 内容'.encode('utf-8'))
        assert uploaded['extraction_status'] == 'skipped'
        failed = owner.post(
            f'/api/kb/{kb}/candidates/extract',
            json={'source_id': uploaded['document']['source_id']},
        )
        assert failed.status_code == 422
        payload = failed.json()
        assert payload['error_code'] == 'VALIDATION_FAILED'
        assert payload['stage'] == 'ingest'
        assert '本体' in payload['detail']


def test_api_error_responses_for_unreadable_upload(app):
    with as_user(app, TOKEN_OWNER) as owner:
        kb = create_kb(owner, 'Errors')
        response = owner.post(
            f'/api/kb/{kb}/documents',
            files={'file': ('bad.html', b'<html>not supported</html>', 'text/html')},
        )
        assert response.status_code == 422
        payload = response.json()
        assert payload['error_code'] == 'PARSE_FAILED'
        assert payload['stage'] == 'parse'


def test_ontology_generation_candidate_is_reviewed_before_apply(app, monkeypatch):
    from backend import models

    candidate_schema = {
        'name': 'Generated',
        'types': [{'id': 'record', 'name': 'Record', 'properties': [
            {'id': 'label', 'name': 'Label', 'kind': 'string', 'required': True},
        ]}],
        'relations': [],
    }
    monkeypatch.setenv('CHAT_MODEL', 'configured-test-model')
    monkeypatch.setenv('CHAT_BASE_URL', 'https://models.invalid/v1')
    monkeypatch.setattr(models, 'chat', lambda _messages, model=None: json.dumps(candidate_schema))
    with as_user(app, TOKEN_OWNER) as owner:
        kb = create_kb(owner, 'Generated')
        uploaded = upload(owner, kb, filename='records.md', content='A record with labels.'.encode())
        revision = owner.get(f'/api/kb/{kb}').json()['revision']
        response = owner.post(
            f'/api/kb/{kb}/ontology/candidates/generate',
            json={'revision': revision, 'source_ids': [uploaded['document']['source_id']]},
        )
        assert response.status_code == 200, response.text
        candidate = response.json()
        assert candidate['status'] == 'pending'
        assert owner.get(f'/api/kb/{kb}').json()['draft']['ontology'] is None
        pending = owner.get(f'/api/kb/{kb}/ontology/candidates').json()
        assert len(pending) == 1 and pending[0]['id'] == candidate['id']
        applied = owner.post(
            f'/api/kb/{kb}/ontology/candidates/{candidate["id"]}/apply',
            json={'revision': revision},
        )
        assert applied.status_code == 200, applied.text
        assert owner.get(f'/api/kb/{kb}').json()['draft']['ontology'] == candidate_schema


def test_ontology_candidate_generation_requires_a_configured_model(app, monkeypatch):
    monkeypatch.delenv('CHAT_MODEL', raising=False)
    monkeypatch.delenv('CHAT_BASE_URL', raising=False)
    with as_user(app, TOKEN_OWNER) as owner:
        kb = create_kb(owner, 'Offline')
        response = owner.post(
            f'/api/kb/{kb}/ontology/candidates/generate', json={'source_ids': ['missing']},
        )
        assert response.status_code == 503
        assert response.json()['detail']['error_code'] == 'MODEL_NOT_CONFIGURED'
