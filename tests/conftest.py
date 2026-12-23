from uuid import uuid4
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

@pytest.fixture(scope='session')
def postgres():
    import pgserver
    # Windows initdb requires a location accessible to its restricted subprocess.
    root=Path.cwd()/'.runtime'/uuid4().hex
    root.parent.mkdir(exist_ok=True)
    server=pgserver.get_server(root,cleanup_mode='delete')
    try:
        yield server.get_uri()
    finally:
        server.cleanup()

@pytest.fixture
def app(postgres,tmp_path,monkeypatch):
    from backend.api import create_app
    from backend.store import Store
    for key in ('CHAT_MODEL','EMBED_MODEL','RERANK_MODEL','WIKI_BUCKET'):
        monkeypatch.delenv(key,raising=False)
    store=Store(postgres,tmp_path,schema='t_'+uuid4().hex)
    return create_app(store,{'a':'one','b':'two','c':'three','d':'four','e':'outsider'})

@pytest.fixture
def client(app):
    with TestClient(app,headers={'Authorization':'Bearer a'}) as c:
        yield c
