from contextlib import contextmanager

from fastapi.testclient import TestClient


@contextmanager
def as_user(app, token):
    with TestClient(app, headers={'Authorization': f'Bearer {token}'}) as client:
        yield client


def ontology():
    return {
        'name': 'worker-ontology',
        'types': [
            {'id': 'item', 'name': 'Item', 'properties': [{'id': 'code', 'name': 'Code', 'kind': 'string'}]},
        ],
        'relations': [],
    }


def test_api_entrypoint_main_runs_uvicorn(monkeypatch):
    from backend import __main__ as entry

    sentinel = object()
    captured = {}
    monkeypatch.setenv('API_HOST', '127.0.0.1')
    monkeypatch.setenv('API_PORT', '9090')
    monkeypatch.setattr(entry, 'create_app', lambda: sentinel)
    monkeypatch.setattr(entry.uvicorn, 'run', lambda app, **kwargs: captured.update(app=app, **kwargs))
    entry.main()
    assert captured == {'app': sentinel, 'host': '127.0.0.1', 'port': 9090}


def test_worker_entrypoint_main_wires_store_and_options(monkeypatch):
    from backend import worker

    sentinel = object()
    captured = {}
    monkeypatch.setenv('DATABASE_URL', 'postgresql://unused')
    monkeypatch.setenv('WORKER_POLL_SECONDS', '0.25')
    monkeypatch.setenv('WORKER_LEASE_SECONDS', '45')
    monkeypatch.setattr(worker, 'Store', lambda url: sentinel)
    monkeypatch.setattr(
        worker,
        'run_forever',
        lambda store, **kwargs: captured.update(store=store, **kwargs),
    )
    worker.main()
    assert captured == {'store': sentinel, 'poll_interval': 0.25, 'lease_seconds': 45}


def test_worker_processes_queued_job_and_indexes_release(app):
    from backend import worker

    with as_user(app, 'a') as owner:
        kb = owner.post('/api/kb', json={'name': 'Worker KB'}).json()['id']
        saved = owner.put(f'/api/kb/{kb}/ontology', json={'revision': 0, 'ontology': ontology()})
        assert saved.status_code == 200, saved.text
        approved = owner.post(
            f'/api/kb/{kb}/ontology/approve',
            json={'revision': saved.json()['revision']},
        )
        assert approved.status_code == 200, approved.text
        revision = approved.json()['revision']
        pages = owner.put(
            f'/api/kb/{kb}/pages',
            json={
                'revision': revision,
                'pages': {
                    'home': {'id': 'home', 'title': 'Home', 'body': 'WorkerPageToken', 'evidence': []},
                },
            },
        )
        assert pages.status_code == 200, pages.text
        revision = pages.json()['revision']
        published = owner.post(
            f'/api/kb/{kb}/publish',
            json={'revision': revision, 'idempotency_key': 'worker-key'},
        )
        assert published.status_code == 200, published.text
        job_id = published.json()['id']
        done = worker.run_once(app.state.store)
        assert done is not None and done['id'] == job_id and done['state'] == 'published'
        detail = owner.get(f'/api/kb/{kb}').json()
        assert detail['active'] == job_id and detail['state'] == 'published'
        releases = owner.get(f'/api/kb/{kb}/releases').json()
        assert [item['version'] for item in releases] == [job_id]
        with app.state.store.connect() as db:
            chunks = db.execute(
                'select count(*) as n from chunks where kb=%s and version=%s', (kb, job_id)
            ).fetchone()['n']
        assert chunks == 1
        assert worker.run_once(app.state.store) is None
