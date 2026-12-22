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
