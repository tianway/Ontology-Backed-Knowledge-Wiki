from datetime import UTC, datetime, timedelta
from threading import Event, Thread
from time import sleep

import pytest
from fastapi.testclient import TestClient

from backend import worker


def test_upload_parse_and_extraction_are_durable_worker_jobs(app):
    with TestClient(app, headers={"Authorization": "Bearer a"}) as client:
        kb = client.post("/api/kb", json={"name": "Independent workspace"}).json()["id"]
        queued = client.post(
            f"/api/kb/{kb}/documents",
            files={"file": ("notes.md", b"Record: A-1\ncode: C-1\n", "text/markdown")},
        ).json()
        assert queued["job"]["kind"] == "parse"
        assert queued["job"]["state"] == "queued"
        assert client.get(f"/api/kb/{kb}/documents").json() == []

        parsed = worker.run_once(app.state.store)
        assert parsed["state"] == "completed"
        assert parsed["progress"] == 100
        documents = client.get(f"/api/kb/{kb}/documents").json()
        assert len(documents) == 1
        assert documents[0]["parse_status"] == "ok"
        source_id = documents[0]["source_id"]

        extracted = client.post(
            f"/api/kb/{kb}/candidates/extract", json={"source_id": source_id}
        )
        assert extracted.status_code == 422


def test_queued_parse_job_survives_api_restart(app):
    with TestClient(app, headers={"Authorization": "Bearer a"}) as client:
        kb = client.post("/api/kb", json={"name": "API restart"}).json()["id"]
        uploaded = client.post(
            f"/api/kb/{kb}/documents",
            files={"file": ("notes.md", b"Persistent task", "text/markdown")},
        )
        assert uploaded.status_code == 200, uploaded.text
        job_id = uploaded.json()["job"]["id"]

    from backend.api import create_app
    from backend.store import Store

    restarted_store = Store(
        app.state.store.url, app.state.store.root, schema=app.state.store.schema
    )
    restarted_app = create_app(restarted_store, {"a": "one"})
    with TestClient(restarted_app, headers={"Authorization": "Bearer a"}) as client:
        persisted = client.get(f"/api/kb/{kb}/jobs/{job_id}")
        assert persisted.status_code == 200, persisted.text
        assert persisted.json()["state"] == "queued"

        processed = worker.run_once(restarted_store)
        assert processed["id"] == job_id and processed["state"] == "completed"
        assert client.get(f"/api/kb/{kb}/jobs/{job_id}").json()["state"] == "completed"
        assert len(client.get(f"/api/kb/{kb}/documents").json()) == 1


def test_parse_job_failure_retry_and_cancel_are_scoped(app, monkeypatch):
    from backend import ingest

    with TestClient(app, headers={"Authorization": "Bearer a"}) as client:
        kb = client.post("/api/kb", json={"name": "Retries"}).json()["id"]
        queued = client.post(
            f"/api/kb/{kb}/documents",
            files={"file": ("notes.md", b"readable source", "text/markdown")},
        ).json()["job"]
        original = ingest.parse_staged
        monkeypatch.setattr(ingest, "parse_staged", lambda *args: (_ for _ in ()).throw(RuntimeError("temporary parse failure")))
        failed = worker.run_once(app.state.store)
        assert failed["state"] == "failed"
        retried = client.post(f"/api/kb/{kb}/jobs/{queued['id']}/retry").json()
        assert retried["state"] == "queued"
        cancelled = client.post(f"/api/kb/{queued['kb']}/jobs/{queued['id']}/cancel").json()
        assert cancelled["state"] == "cancelled"
        monkeypatch.setattr(ingest, "parse_staged", original)
        assert worker.run_once(app.state.store) is None


def test_document_retry_uses_editor_permission_and_reviewer_cannot_retry(app, monkeypatch):
    from backend import ingest

    with TestClient(app, headers={"Authorization": "Bearer a"}) as owner, \
            TestClient(app, headers={"Authorization": "Bearer b"}) as editor, \
            TestClient(app, headers={"Authorization": "Bearer d"}) as reviewer:
        kb = owner.post("/api/kb", json={"name": "Retry permissions"}).json()["id"]
        assert owner.put(
            f"/api/kb/{kb}/members", json={"actor": "two", "role": "editor"}
        ).status_code == 200
        assert owner.put(
            f"/api/kb/{kb}/members", json={"actor": "four", "role": "reviewer"}
        ).status_code == 200
        queued = editor.post(
            f"/api/kb/{kb}/documents",
            files={"file": ("notes.md", b"retryable source", "text/markdown")},
        ).json()["job"]
        monkeypatch.setattr(
            ingest,
            "parse_staged",
            lambda *args: (_ for _ in ()).throw(RuntimeError("temporary parse failure")),
        )
        failed = worker.run_once(app.state.store)
        assert failed["id"] == queued["id"] and failed["state"] == "failed"

        denied = reviewer.post(f"/api/kb/{kb}/jobs/{queued['id']}/retry")
        assert denied.status_code == 403
        retried = editor.post(f"/api/kb/{kb}/jobs/{queued['id']}/retry")
        assert retried.status_code == 200, retried.text
        assert retried.json()["state"] == "queued"


def test_duplicate_upload_reuses_parse_job_within_knowledge_base(app):
    with TestClient(app, headers={"Authorization": "Bearer a"}) as client:
        kb = client.post("/api/kb", json={"name": "Duplicate uploads"}).json()["id"]
        first = client.post(
            f"/api/kb/{kb}/documents",
            files={"file": ("notes.txt", b"same content", "text/plain")},
        ).json()
        repeated = client.post(
            f"/api/kb/{kb}/documents",
            files={"file": ("notes.txt", b"same content", "text/plain")},
        ).json()

        assert first["job"]["id"] == repeated["job"]["id"]
        with app.state.store.connect() as db:
            count = db.execute(
                "select count(*) as n from jobs where kb=%s and request_key=%s",
                (kb, first["job"]["request_key"]),
            ).fetchone()["n"]
        assert count == 1


def test_long_parse_renews_lease_until_result_commits(app, monkeypatch):
    from backend import ingest

    with TestClient(app, headers={"Authorization": "Bearer a"}) as client:
        kb = client.post("/api/kb", json={"name": "Long parse"}).json()["id"]
        uploaded = client.post(
            f"/api/kb/{kb}/documents",
            files={"file": ("notes.txt", b"slow parse", "text/plain")},
        ).json()
        started = Event()
        finish = Event()

        def slow_parse(*_args):
            started.set()
            assert finish.wait(timeout=5)
            return {
                "id": "parsed-document", "source_id": uploaded["document"]["source_id"],
                "kb": kb, "title": "notes.txt", "filename": "notes.txt",
                "format": "txt", "content_type": "text/plain",
                "sha256": uploaded["document"]["sha256"],
                "object_key": uploaded["document"]["object_key"], "size": 10,
                "metadata": {}, "text": "slow parse", "chunks": [], "sections": [],
                "parse_status": "ok", "ocr_status": "skipped",
            }

        monkeypatch.setattr(ingest, "parse_staged", slow_parse)
        result = []
        thread = Thread(target=lambda: result.append(worker.run_once(app.state.store, lease_seconds=1)))
        thread.start()
        assert started.wait(timeout=5)
        with app.state.store.connect() as db:
            initial = db.execute(
                "select expires from jobs where kb=%s and id=%s",
                (kb, uploaded["job"]["id"]),
            ).fetchone()["expires"]
        sleep(0.45)
        with app.state.store.connect() as db:
            renewed = db.execute(
                "select expires from jobs where kb=%s and id=%s",
                (kb, uploaded["job"]["id"]),
            ).fetchone()["expires"]
        finish.set()
        thread.join(timeout=5)

        assert not thread.is_alive()
        assert renewed > initial
        assert result[0]["state"] == "completed"


def test_expired_worker_cannot_commit_after_lease_is_reclaimed(app, monkeypatch):
    from backend import document_jobs, ingest
    from backend.store import claim_job

    with TestClient(app, headers={"Authorization": "Bearer a"}) as client:
        kb = client.post("/api/kb", json={"name": "Fenced parse"}).json()["id"]
        uploaded = client.post(
            f"/api/kb/{kb}/documents",
            files={"file": ("notes.txt", b"fenced parse", "text/plain")},
        ).json()
        job_id = uploaded["job"]["id"]
        with app.state.store.connect() as db:
            old_job, old_lease = claim_job(db, kb, job_id, 1)
            db.execute(
                "update jobs set expires=%s where kb=%s and id=%s",
                (datetime.now(UTC) - timedelta(seconds=1), kb, job_id),
            )
            _new_job, new_lease = claim_job(db, kb, job_id, 60)

        monkeypatch.setattr(ingest, "parse_staged", lambda *_args: {"text": "late"})
        with pytest.raises(Exception, match="租约无效"):
            document_jobs.process_document(
                app.state.store, {**old_job, "lease": old_lease}, 1
            )

        with app.state.store.connect() as db:
            stored = db.execute(
                "select state,lease from jobs where kb=%s and id=%s", (kb, job_id)
            ).fetchone()
            draft = db.execute("select draft from libraries where id=%s", (kb,)).fetchone()["draft"]
        assert stored["state"] == "building" and stored["lease"] == new_lease
        assert draft["documents"] == {}


def test_cancel_winning_during_parse_prevents_late_document_write(app, monkeypatch):
    from backend import ingest

    with TestClient(app, headers={"Authorization": "Bearer a"}) as client:
        kb = client.post("/api/kb", json={"name": "Cancel parse"}).json()["id"]
        uploaded = client.post(
            f"/api/kb/{kb}/documents",
            files={"file": ("notes.txt", b"cancel parse", "text/plain")},
        ).json()
        started = Event()
        finish = Event()

        def slow_parse(*_args):
            started.set()
            assert finish.wait(timeout=5)
            return {"source_id": uploaded["document"]["source_id"], "text": "late"}

        monkeypatch.setattr(ingest, "parse_staged", slow_parse)
        result = []
        thread = Thread(target=lambda: result.append(worker.run_once(app.state.store)))
        thread.start()
        assert started.wait(timeout=5)
        cancelled = client.post(f"/api/kb/{kb}/jobs/{uploaded['job']['id']}/cancel")
        assert cancelled.status_code == 200
        finish.set()
        thread.join(timeout=5)

        assert not thread.is_alive()
        assert client.get(f"/api/kb/{kb}/jobs/{uploaded['job']['id']}").json()["state"] == "cancelled"
        assert client.get(f"/api/kb/{kb}/documents").json() == []


def test_extraction_job_fails_if_ontology_changes_after_queueing(app):
    with TestClient(app, headers={"Authorization": "Bearer a"}) as client:
        kb = client.post("/api/kb", json={"name": "Changed extraction input"}).json()["id"]
        ontology = {"name": "Original", "types": [{"id": "item", "name": "Item"}], "relations": []}
        saved = client.put(
            f"/api/kb/{kb}/ontology", json={"revision": 0, "ontology": ontology}
        )
        assert saved.status_code == 200
        approved = client.post(f"/api/kb/{kb}/ontology/approve", json={"revision": 1})
        assert approved.status_code == 200
        client.post(
            f"/api/kb/{kb}/documents",
            files={"file": ("notes.txt", b"Item: example", "text/plain")},
        ).json()

        parsed = worker.run_once(app.state.store)
        assert parsed["state"] == "completed"
        extraction_id = parsed["result"]["extraction_job"]
        ontology["name"] = "Updated"
        changed = client.put(
            f"/api/kb/{kb}/ontology", json={"revision": 3, "ontology": ontology}
        )
        assert changed.status_code == 200

        failed = worker.run_once(app.state.store)
        assert failed["id"] == extraction_id
        assert failed["state"] == "failed"
        assert "已变更" in failed["error"]
        assert client.get(f"/api/kb/{kb}/candidates").json() == []
