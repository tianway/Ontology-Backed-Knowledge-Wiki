"""Real-storage integration tests for LocalBackend, QA integration, API and CLI.

The LLM used by query tests is ``integration_helpers.ScriptedLLM``: an explicit
deterministic offline test double that echoes retrieved evidence and cites the
supplied evidence IDs.  It is not a real language model and does not fabricate
legal content; production answers require configured LLM credentials.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from okw_backend_test_helpers import init_git_repo, make_settings, run_git
from integration_helpers import (
    SOURCE2_TEXT,
    SOURCE_TEXT,
    ScriptedLLM,
    edit_concept_claim,
    prepare_synced_repo,
    source_id_for,
    write_catalog,
)
from backend import cli as backend_cli
from backend import sync as sync_module
import backend.backend as backend_module
from backend.backend import LocalBackend, PinnedBackend
from backend.api import create_app
from backend.sync import (
    SyncManager,
    active_index_dir,
    active_index_metadata,
)
from backend.vector_store import VectorStore


def _make_upload_repo(tmp_path: Path, **setting_overrides):
    root = tmp_path / "repo"
    root.mkdir()
    init_git_repo(root)
    sid = source_id_for(SOURCE_TEXT)
    sid2 = source_id_for(SOURCE2_TEXT)
    # The catalog references the first imported source; the second source is
    # still compiled into its own source page by the normal import pipeline.
    write_catalog(root, sid)
    run_git(root, "add", ".gitignore", "data/catalog/entities.yaml")
    run_git(root, "commit", "-m", "base catalog")
    overrides = {
        "auto_commit": True,
        "auto_sync": True,
        "embedding_provider": "local_hash",
        "ocr_enabled": False,
        "git_main_branch": "main",
    }
    overrides.update(setting_overrides)
    settings = make_settings(root, **overrides)
    return root, settings, sid, sid2


def _upload(client: TestClient, filename: str, data: bytes, title: str):
    return client.post(
        "/api/import/upload",
        files={"file": (filename, data, "text/plain")},
        data={
            "title": title,
            "validity_status": "effective",
            "jurisdiction": "national",
        },
    )


def _pointer_snapshot(settings) -> tuple[str | None, bytes | None]:
    meta = active_index_metadata(settings)
    pointer = settings.active_pointer_path
    return (
        meta.get("index_version"),
        pointer.read_bytes() if pointer.exists() else None,
    )


def test_api_repeat_uploads_query_and_publish_while_reader_pinned(tmp_path):
    root, settings, sid, sid2 = _make_upload_repo(tmp_path)
    llm = ScriptedLLM()
    app = create_app(settings, llm_client=llm)
    client = TestClient(app)

    # First upload compiles, commits only generated content and publishes.
    first = _upload(client, "reg1.txt", SOURCE_TEXT, "First Regulation")
    assert first.status_code == 200, first.text
    job1 = first.json()
    assert job1["status"] == "indexed"
    assert job1["index_status"] == "succeeded"
    head1 = run_git(root, "rev-parse", "HEAD").strip()
    assert job1["metadata"]["wiki_revision"] == head1
    version1 = active_index_metadata(settings)
    assert version1["wiki_revision"] == head1
    assert version1["index_version"] == job1["metadata"]["index_version"]

    # Query compare (Wiki + vector baseline over the same snapshot).
    query = {
        "question": "Article 2 Applicants shall submit Form A within 15 working days",
        "mode": "compare",
    }
    answer1 = client.post("/api/query", json=query)
    assert answer1.status_code == 200, answer1.text
    body1 = answer1.json()
    assert body1["mode"] == "compare"
    assert body1["wiki"]["index_metadata"]["approach"] == "wiki_ssot"
    assert body1["baseline"]["mode"] == "vector_baseline"
    assert body1["baseline"]["index_metadata"]["approach"] == "vector_rag"
    assert body1["index_metadata"]["wiki_revision"] == head1
    assert body1["baseline"]["index_metadata"]["wiki_revision"] == head1

    # Pin the old snapshot (as an in-flight reader) while a second upload
    # commits and syncs.  On Windows the open graph.lbug cannot be copied, so
    # sync must fall back to an isolated full rebuild; publication still works
    # and the pinned reader continues serving the old version.
    backend_obj = app.state.backend
    assert isinstance(backend_obj, LocalBackend)
    with backend_obj.pin() as pinned:
        assert isinstance(pinned, PinnedBackend)
        old_meta = pinned.index_metadata()
        assert old_meta["wiki_revision"] == head1

        second = _upload(client, "reg2.txt", SOURCE2_TEXT, "Second Regulation")
        assert second.status_code == 200, second.text
        job2 = second.json()
        assert job2["status"] == "indexed"
        assert job2["index_status"] == "succeeded"
        head2 = run_git(root, "rev-parse", "HEAD").strip()
        assert head2 != head1
        assert job2["metadata"]["wiki_revision"] == head2
        version2 = active_index_metadata(settings)
        assert version2["wiki_revision"] == head2
        assert version2["index_version"] != version1["index_version"]
        # Old version directory remains intact for in-flight/old readers.
        assert (settings.versions_path / version1["index_version"]).is_dir()
        # Pinned reader still sees the old active snapshot revision.
        assert pinned.index_metadata()["wiki_revision"] == head1
        old_chunks = pinned.search_source_chunks_vector("Article 2 Form A", top_k=4)
        assert old_chunks
        assert all(
            c["metadata"]["retrieval_channel"] == "source_vector" for c in old_chunks
        )

    sync2 = client.get("/api/sync/status").json()["sync"]
    assert sync2["status"] == "succeeded"
    assert sync2["target_revision"] == head2
    assert sync2["active_revision"] == head2
    assert sync2["requested_mode"] == "incremental"
    if os.name == "nt":
        assert sync2["fallback_from"] == "incremental"
        assert sync2["mode"] == "rebuild"
        assert sync2["rebuild"] is True
        assert sync2["recovery"] == "isolated_full_rebuild"
        assert sync2["fallback_reason"]
        assert version2["sync_mode"] == "rebuild"
        assert version2["requested_mode"] == "incremental"
        assert version2["recovery"] == "isolated_full_rebuild"

    # New queries reopen the newly published version.
    answer2 = client.post("/api/query", json=query)
    assert answer2.status_code == 200, answer2.text
    body2 = answer2.json()
    assert body2["index_metadata"]["wiki_revision"] == head2
    assert body2["baseline"]["index_metadata"]["wiki_revision"] == head2

    # Repeated upload of the exact same source remains publishable/idempotent.
    repeat = _upload(client, "reg1.txt", SOURCE_TEXT, "First Regulation")
    assert repeat.status_code == 200, repeat.text
    repeat_job = repeat.json()
    assert repeat_job["status"] == "indexed"
    assert repeat_job["index_status"] == "succeeded"
    head_after_repeat = run_git(root, "rev-parse", "HEAD").strip()
    active_after_repeat = active_index_metadata(settings)
    assert active_after_repeat["wiki_revision"] == head_after_repeat
    assert (settings.versions_path / active_after_repeat["index_version"]).is_dir()

    # Querying once more after the repeat upload still works.
    answer3 = client.post("/api/query", json=query)
    assert answer3.status_code == 200, answer3.text
    assert answer3.json()["index_metadata"]["wiki_revision"] == head_after_repeat

    # The catalog/imported sources remain the only committed content; no user
    # edits were invented or committed by uploads.
    tracked = run_git(root, "ls-files", "data/sources").splitlines()
    assert any(sid in p for p in tracked)
    assert any(sid2 in p for p in tracked)


def test_local_backend_snapshot_selection_reads_pointer_once(tmp_path, monkeypatch):
    """A switch between two published versions must never mix meta and files."""
    root = tmp_path / "repo"
    root.mkdir()
    env = prepare_synced_repo(root)
    settings = env["settings"]
    manager: SyncManager = env["manager"]
    old_sha = env["commit"]
    old_pointer = json.loads(settings.active_pointer_path.read_text(encoding="utf-8"))
    old_version = old_pointer["index_version"]

    run_git(root, "checkout", "-b", "feature/pointer-switch")
    edit_concept_claim(root)
    run_git(root, "add", "data/wiki/concepts/licensing-application.md")
    run_git(root, "commit", "-m", "pointer switch claim edit")
    run_git(root, "checkout", "main")
    run_git(root, "merge", "--no-ff", "feature/pointer-switch", "-m", "merge pointer switch")
    new_sha = run_git(root, "rev-parse", "HEAD").strip()
    assert manager.sync(revision=new_sha).sync["status"] == "succeeded"
    new_pointer = json.loads(settings.active_pointer_path.read_text(encoding="utf-8"))
    new_version = new_pointer["index_version"]
    assert old_version != new_version

    # Simulate a concurrent publisher replacing active.json: each pointer read
    # alternates between the two valid publication snapshots.  A correct
    # selection reads the pointer exactly once per snapshot and therefore sees
    # metadata and directory from the same version.
    pointers = [old_pointer, new_pointer]
    state = {"start": 0, "calls": 0}

    def alternating_pointer(_settings):
        pointer = pointers[(state["start"] + state["calls"]) % 2]
        state["calls"] += 1
        return dict(pointer)

    monkeypatch.setattr(sync_module, "_active_pointer", alternating_pointer)
    backend = LocalBackend(settings)
    try:
        for start, version, revision, expected_claim in (
            (0, old_version, old_sha, "15 working days"),
            (1, new_version, new_sha, "30 working days"),
        ):
            state["start"] = start
            state["calls"] = 0
            with backend._use_snapshot() as snapshot:
                meta = snapshot.index_metadata()
                assert meta["index_version"] == version
                assert meta["wiki_revision"] == revision
                assert snapshot.index_dir.name == version
                pages = snapshot.search_wiki_pages("Licensing Application", top_k=3)
                concept = next(
                    p for p in pages if p["page_id"] == "concepts/licensing-application"
                )
                assert expected_claim in concept["claims"][0]["text"]
            assert state["calls"] == 1

            state["calls"] = 0
            active_meta = backend.active_metadata()
            assert state["calls"] == 1
            assert active_meta["index_version"] == version
            assert active_meta["wiki_revision"] == revision
            assert Path(active_meta["index_dir"]).name == version

            state["calls"] = 0
            with backend.pin() as pinned:
                pinned_meta = pinned.index_metadata()
                assert pinned_meta["index_version"] == version
                assert pinned_meta["wiki_revision"] == revision
                pinned_pages = pinned.search_wiki_pages(
                    "Licensing Application", top_k=3
                )
                pinned_concept = next(
                    p
                    for p in pinned_pages
                    if p["page_id"] == "concepts/licensing-application"
                )
                assert expected_claim in pinned_concept["claims"][0]["text"]
            assert state["calls"] == 1
    finally:
        backend.close()


def test_branch_override_api_and_cli_cannot_publish_unmerged(tmp_path, capsys):
    root = tmp_path / "repo"
    root.mkdir()
    env = prepare_synced_repo(root)
    settings = env["settings"]
    manager: SyncManager = env["manager"]
    initial_sha = env["commit"]

    run_git(root, "checkout", "-b", "review-draft")
    edit_concept_claim(root)
    run_git(root, "add", "data/wiki/concepts/licensing-application.md")
    run_git(root, "commit", "-m", "unmerged review draft claim edit")
    unmerged_sha = run_git(root, "rev-parse", "HEAD").strip()
    pointer_before = _pointer_snapshot(settings)
    branch_before = run_git(root, "branch", "--show-current").strip()
    assert branch_before == "review-draft"

    app = create_app(settings, llm_client=ScriptedLLM())
    client = TestClient(app)

    # API override to review-draft must be rejected with a clear 422 and no
    # publication or pointer change.
    blocked_override = client.post(
        "/api/sync/run",
        json={"revision": unmerged_sha, "main_branch": "review-draft", "rebuild": True},
    )
    assert blocked_override.status_code == 422, blocked_override.text
    assert blocked_override.json()["error_code"] == "MAIN_BRANCH_OVERRIDE_NOT_ALLOWED"
    assert _pointer_snapshot(settings) == pointer_before
    assert active_index_metadata(settings)["wiki_revision"] == initial_sha

    # Without the override the unmerged revision is rejected as 409.
    blocked_unmerged = client.post(
        "/api/sync/run", json={"revision": unmerged_sha, "rebuild": True}
    )
    assert blocked_unmerged.status_code == 409, blocked_unmerged.text
    assert blocked_unmerged.json()["error_code"] == "REVISION_NOT_MERGED"
    assert _pointer_snapshot(settings) == pointer_before
    st = manager.status()
    assert st["sync"]["status"] == "failed"
    assert st["active_index"]["wiki_revision"] == initial_sha

    blocked_rebuild = client.post("/api/rebuild", json={"revision": unmerged_sha})
    assert blocked_rebuild.status_code == 409, blocked_rebuild.text
    assert blocked_rebuild.json()["error_code"] == "REVISION_NOT_MERGED"
    assert _pointer_snapshot(settings) == pointer_before

    # allow_unmerged=True is never a publication bypass, via any entry point.
    app_allow = create_app(
        settings.model_copy(update={"allow_unmerged": True}),
        llm_client=ScriptedLLM(),
    )
    client_allow = TestClient(app_allow)
    blocked_allow = client_allow.post(
        "/api/sync/run", json={"revision": unmerged_sha, "rebuild": True}
    )
    assert blocked_allow.status_code == 409, blocked_allow.text
    assert blocked_allow.json()["error_code"] == "REVISION_NOT_MERGED"
    assert _pointer_snapshot(settings) == pointer_before

    # CLI --main-branch override on sync and rebuild is blocked as well.
    cli_env = {
        "OKW_EMBEDDING_PROVIDER": "local_hash",
        "OKW_GIT_MAIN_BRANCH": "main",
    }
    for command in ("sync", "rebuild"):
        code = backend_cli.main(
            [
                command,
                "--repo-root",
                str(root),
                "--revision",
                unmerged_sha,
                "--main-branch",
                "review-draft",
            ],
            env=cli_env,
        )
        captured = capsys.readouterr()
        assert code == 1
        error = json.loads(captured.err)
        assert error["error_code"] == "MAIN_BRANCH_OVERRIDE_NOT_ALLOWED"
        assert _pointer_snapshot(settings) == pointer_before

    # CLI without override rejects unmerged revision.
    code = backend_cli.main(
        ["sync", "--repo-root", str(root), "--revision", unmerged_sha],
        env=cli_env,
    )
    error = json.loads(capsys.readouterr().err)
    assert code == 1
    assert error["error_code"] == "REVISION_NOT_MERGED"
    assert _pointer_snapshot(settings) == pointer_before

    # CLI with OKW_ALLOW_UNMERGED=true still cannot publish unmerged content.
    code = backend_cli.main(
        ["sync", "--repo-root", str(root), "--revision", unmerged_sha],
        env={**cli_env, "OKW_ALLOW_UNMERGED": "true"},
    )
    error = json.loads(capsys.readouterr().err)
    assert code == 1
    assert error["error_code"] == "REVISION_NOT_MERGED"
    assert _pointer_snapshot(settings) == pointer_before
    assert active_index_metadata(settings)["wiki_revision"] == initial_sha

    # Branch was not changed by blocked attempts.
    assert run_git(root, "branch", "--show-current").strip() == "review-draft"

    # After a real merge the same revision publishes normally.
    run_git(root, "checkout", "main")
    run_git(root, "merge", "--no-ff", "review-draft", "-m", "merge review draft")
    merged_sha = run_git(root, "rev-parse", "HEAD").strip()
    ok = manager.sync(revision=merged_sha)
    assert ok.sync["status"] == "succeeded"
    assert active_index_metadata(settings)["wiki_revision"] == merged_sha


def test_local_backend_and_pinned_pure_vector_source_retrieval(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    env = prepare_synced_repo(root)
    settings = env["settings"]
    meta = active_index_metadata(settings)
    active_dir = active_index_dir(settings)
    assert active_dir is not None

    backend_obj = LocalBackend(settings)
    query = "Licensing Application Form A 15 working days Article 2"

    # Pure raw-source vector retrieval must not touch lexical scoring or Wiki
    # chunks.  _lexical_score is sabotaged to prove it is never called.
    calls = {"lexical": 0}

    def fail_lexical(*args, **kwargs):
        calls["lexical"] += 1
        raise AssertionError("lexical scoring must not be used by vector baseline")

    monkeypatch.setattr(backend_module, "_lexical_score", fail_lexical)

    results = backend_obj.search_source_chunks_vector(query, top_k=5)
    assert results
    assert calls["lexical"] == 0
    assert all(r.get("page_id") is None for r in results)
    assert all(r["metadata"]["retrieval_channel"] == "source_vector" for r in results)
    assert all("lexical_score" not in r["metadata"] for r in results)
    for idx, row in enumerate(results):
        assert row["metadata"]["vector_rank"] == idx
        assert row["score"] == round(1.0 / (idx + 1), 6)
        assert row["source_id"] == env["source_id"]
        assert row["text"]

    # Pinned view exposes the same method and returns identical ordering.
    with backend_obj.pin() as pinned:
        assert isinstance(pinned, PinnedBackend)
        pinned_results = pinned.search_source_chunks_vector(query, top_k=5)
        assert calls["lexical"] == 0
    assert [r["chunk_id"] for r in pinned_results] == [r["chunk_id"] for r in results]

    # LocalBackend serves the raw source corpus from the same snapshot too.
    assert backend_obj.get_source_text(env["source_id"])
    assert "15 working days" in (backend_obj.get_source_text(env["source_id"]) or "")
    assert any(s.get("source_id") == env["source_id"] for s in backend_obj.list_sources())

    # Ordering equals raw LanceDB source_chunks cosine search ordering for the
    # same active snapshot and query embedding (no keyword re-ranking).
    from backend.embeddings import LocalHashEmbedder

    dimension = int(meta.get("embedding_dimension") or settings.embedding_dim)
    embedder = LocalHashEmbedder(
        dimension=dimension,
        model=str(meta.get("embedding_model") or "local-hash-v1"),
    )
    vector = embedder.embed([query])[0]
    vectors = VectorStore(active_dir / "vectors", dimension=dimension)
    raw = vectors.search("source_chunks", vector, limit=5)
    assert [r["chunk_id"] for r in results] == [r["chunk_id"] for r in raw]

    # With lexical disabled, the wiki query API remains callable and source
    # vector retrieval never mixes in wiki chunk IDs.
    backend_obj.close()
    monkeypatch.undo()

    # QA integration resolves the same configured active snapshot via env.
    from qa.integration import load_configured_backend

    qa_env = {
        "OKW_REPO_ROOT": str(root),
        "OKW_DATA_DIR": "data",
        "OKW_EMBEDDING_PROVIDER": "local_hash",
        "OKW_GIT_MAIN_BRANCH": "main",
    }
    qa_backend = load_configured_backend(env=qa_env)
    qa_meta = qa_backend.index_metadata()
    assert qa_meta.get("wiki_revision") == meta["wiki_revision"]
    assert qa_meta.get("index_version") == meta["index_version"]
    assert qa_backend.supports_source_chunks_vector() is True
    qa_records = qa_backend.search_source_chunks_vector(query, top_k=5)
    assert [c.chunk_id for c in qa_records] == [r["chunk_id"] for r in results]
    assert all(
        c.metadata.get("retrieval_channel") == "source_vector" for c in qa_records
    )
    raw_backend = getattr(qa_backend, "backend", None)
    if hasattr(raw_backend, "search_source_chunks_vector"):
        qa_vec = raw_backend.search_source_chunks_vector(query, top_k=5)
        assert [r["chunk_id"] for r in qa_vec] == [r["chunk_id"] for r in results]
        close = getattr(raw_backend, "close", None)
        if callable(close):
            close()


def test_api_compare_query_updates_wiki_answer_after_merged_claim_edit(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    env = prepare_synced_repo(root)
    settings = env["settings"]
    manager: SyncManager = env["manager"]
    llm = ScriptedLLM()
    app = create_app(settings, llm_client=llm)
    client = TestClient(app)
    question = {"question": "What is a Licensing Application?", "mode": "compare"}

    before = client.post("/api/query", json=question)
    assert before.status_code == 200, before.text
    before_body = before.json()
    assert before_body["retrieval_trace"]["strategy"] == "concept_pages"
    assert "15 working days" in before_body["answer"]
    assert "15 working days" in before_body["baseline"]["answer"]

    # Edit the compiled claim on a branch, merge into main, and sync the
    # merged revision.  Raw source text still says 15 days; the compiled Wiki
    # claim says 30 days.  Wiki answer and vector baseline read the same pinned
    # snapshot but differ because only the Wiki projection carries the edit.
    run_git(root, "checkout", "-b", "feature/claim-deadline")
    edit_concept_claim(root)
    run_git(root, "add", "data/wiki/concepts/licensing-application.md")
    run_git(root, "commit", "-m", "update compiled claim deadline")
    run_git(root, "checkout", "main")
    run_git(root, "merge", "--no-ff", "feature/claim-deadline", "-m", "merge claim update")
    merged_sha = run_git(root, "rev-parse", "HEAD").strip()

    sync_result = manager.sync(revision=merged_sha)
    assert sync_result.sync["status"] == "succeeded"
    assert active_index_metadata(settings)["wiki_revision"] == merged_sha

    after = client.post("/api/query", json=question)
    assert after.status_code == 200, after.text
    after_body = after.json()
    assert after_body["index_metadata"]["wiki_revision"] == merged_sha
    assert after_body["baseline"]["index_metadata"]["wiki_revision"] == merged_sha
    assert "30 working days" in after_body["answer"]
    assert "15 working days" not in after_body["answer"]
    assert "15 working days" in after_body["baseline"]["answer"]
    assert "30 working days" not in after_body["baseline"]["answer"]


def test_api_upload_preserves_user_edits_and_reports_retryable_failures(tmp_path):
    root, settings, sid, _sid2 = _make_upload_repo(tmp_path)
    notes = root / "user-notes.txt"
    notes.write_text("uncommitted user edit\n", encoding="utf-8")
    app = create_app(settings, llm_client=ScriptedLLM())
    client = TestClient(app)

    uploaded = _upload(client, "reg.txt", SOURCE_TEXT, "Test Regulation")
    assert uploaded.status_code == 200, uploaded.text
    assert uploaded.json()["status"] == "indexed"
    # User edit remains uncommitted and was never included in the import commit.
    assert notes.read_text(encoding="utf-8") == "uncommitted user edit\n"
    assert "user-notes.txt" in run_git(root, "status", "--porcelain")
    assert run_git(root, "ls-files", "user-notes.txt") == ""

    # Pre-existing dirty content under a generated path skips auto-commit/sync
    # and leaves the active pointer untouched.
    pointer_before = _pointer_snapshot(settings)
    head_before = run_git(root, "rev-parse", "HEAD").strip()
    manifest_summary = root / "data" / "manifests" / "compile_summary.json"
    manifest_summary.parent.mkdir(parents=True, exist_ok=True)
    manifest_summary.write_text('{"userEdit": true}\n', encoding="utf-8")
    blocked = _upload(client, "reg2.txt", SOURCE2_TEXT, "Second Regulation")
    assert blocked.status_code == 200, blocked.text
    blocked_job = blocked.json()
    assert blocked_job["status"] == "parsed"
    assert blocked_job["index_status"] == "pending"
    assert any("skipped" in w.lower() for w in blocked_job.get("warnings", []))
    assert _pointer_snapshot(settings) == pointer_before
    assert run_git(root, "rev-parse", "HEAD").strip() == head_before

    # Invalid uploads and malformed query bodies return the structured envelope.
    bad_ext = client.post(
        "/api/import/upload",
        files={"file": ("malware.exe", b"nope", "application/octet-stream")},
    )
    assert bad_ext.status_code == 422
    assert bad_ext.json()["error_code"] == "VALIDATION_FAILED"
    empty = client.post(
        "/api/import/upload", files={"file": ("empty.txt", b"", "text/plain")}
    )
    assert empty.status_code == 422
    blank_q = client.post("/api/query", json={"question": "   ", "mode": "wiki"})
    assert blank_q.status_code == 422
    assert blank_q.json()["error_code"] == "VALIDATION_FAILED"

    # A parse failure is recorded, does not publish, and retry increments
    # attempts while keeping the failure visible/retryable.
    broken = client.post(
        "/api/import/upload",
        files={"file": ("broken.pdf", b"%PDF-1.4 not actually a pdf", "application/pdf")},
        data={"title": "Broken PDF"},
    )
    assert broken.status_code == 200, broken.text
    broken_job = broken.json()
    assert broken_job["status"] == "failed"
    assert broken_job["index_status"] == "failed"
    assert broken_job["can_retry"] is True
    assert broken_job["error_stage"] == "parse"
    retried = client.post(f"/api/imports/{broken_job['job_id']}/retry")
    assert retried.status_code == 200, retried.text
    retried_job = retried.json()
    assert retried_job["status"] == "failed"
    assert retried_job["attempts"] >= 2
    assert retried_job["can_retry"] is True
    assert _pointer_snapshot(settings) == pointer_before


def test_api_errors_when_no_active_index(tmp_path):
    root, settings, _sid, _sid2 = _make_upload_repo(tmp_path)
    app = create_app(settings, llm_client=ScriptedLLM())
    client = TestClient(app)
    response = client.post(
        "/api/query",
        json={"question": "What is a Licensing Application?", "mode": "wiki"},
    )
    assert response.status_code == 404
    assert response.json()["error_code"] == "NO_ACTIVE_INDEX"
    status = client.get("/api/status")
    assert status.status_code == 200
    assert status.json()["active_index"] == {}


def test_api_status_includes_sync_history_after_sync_run(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    env = prepare_synced_repo(root)
    settings = env["settings"]
    initial_sha = env["commit"]

    run_git(root, "checkout", "-b", "feature/history")
    edit_concept_claim(root)
    run_git(root, "add", "data/wiki/concepts/licensing-application.md")
    run_git(root, "commit", "-m", "history claim edit")
    run_git(root, "checkout", "main")
    run_git(root, "merge", "--no-ff", "feature/history", "-m", "merge history edit")
    next_sha = run_git(root, "rev-parse", "HEAD").strip()
    assert next_sha != initial_sha

    app = create_app(settings, llm_client=ScriptedLLM())
    client = TestClient(app)

    run_response = client.post("/api/sync/run", json={"revision": next_sha})
    assert run_response.status_code == 200, run_response.text
    run_body = run_response.json()
    assert run_body["sync"]["status"] == "succeeded"
    assert run_body["history"]
    latest_run = run_body["history"][-1]
    assert latest_run["target_revision"] == next_sha

    status = client.get("/api/status")
    assert status.status_code == 200
    status_body = status.json()
    assert isinstance(status_body["history"], list)
    assert status_body["history"]
    assert status_body["history"] == client.get("/api/sync/status").json()["history"]
    assert status_body["history"][-1]["run_id"] == latest_run["run_id"]
    assert status_body["history"][-1]["target_revision"] == next_sha


def test_git_fallback_on_copy_error_preserves_old_version_and_records_mode(
    tmp_path, monkeypatch
):
    root = tmp_path / "repo"
    root.mkdir()
    env = prepare_synced_repo(root)
    settings = env["settings"]
    manager = env["manager"]
    initial_sha = env["commit"]

    run_git(root, "checkout", "-b", "feature/next")
    edit_concept_claim(root)
    run_git(root, "add", "data/wiki/concepts/licensing-application.md")
    run_git(root, "commit", "-m", "next claim version")
    run_git(root, "checkout", "main")
    run_git(root, "merge", "--no-ff", "feature/next", "-m", "merge next")
    next_sha = run_git(root, "rev-parse", "HEAD").strip()

    old_version = active_index_metadata(settings)["index_version"]
    old_dir = active_index_dir(settings)
    assert old_dir is not None

    moved: list[str] = []
    original_copytree = shutil.copytree

    def deny_active_copy(src, dst, *args, **kwargs):
        # Simulate Windows WinError 32/33 from a live LocalBackend reader.
        if Path(src).resolve() == old_dir.resolve():
            raise PermissionError(
                13, "simulated locked active graph.lbug (WinError 33)", str(src)
            )
        return original_copytree(src, dst, *args, **kwargs)

    monkeypatch.setattr(shutil, "copytree", deny_active_copy)

    backend_obj = LocalBackend(settings)
    with backend_obj.pin() as old_pinned:
        assert old_pinned.index_metadata()["wiki_revision"] == initial_sha
        result = manager.sync(revision=next_sha)
        assert result.sync["status"] == "succeeded"
        assert result.sync["requested_mode"] == "incremental"
        assert result.sync["mode"] == "rebuild"
        assert result.sync["rebuild"] is True
        assert result.sync["fallback_from"] == "incremental"
        assert result.sync["recovery"] == "isolated_full_rebuild"
        assert "PermissionError" in (result.sync["fallback_reason"] or "")
        assert result.active_index["wiki_revision"] == next_sha
        assert result.active_index["sync_mode"] == "rebuild"
        assert result.active_index["requested_mode"] == "incremental"
        assert result.active_index["recovery"] == "isolated_full_rebuild"
        # The old pinned reader still works against the old version.
        assert old_pinned.index_metadata()["wiki_revision"] == initial_sha
        old_hits = old_pinned.search_wiki_pages("Licensing Application", top_k=3)
        assert old_hits
        # Old version directory remains on disk untouched.
        assert (settings.versions_path / old_version).is_dir()

    monkeypatch.setattr(shutil, "copytree", original_copytree)
    moved.append(next_sha)
    # New queries open the rebuilt version with the updated claim.
    backend_obj.close()
    with LocalBackend(settings) as fresh:
        assert fresh.index_metadata()["wiki_revision"] == next_sha
        pages = fresh.search_wiki_pages("Licensing Application", top_k=3)
        concept = next(
            p for p in pages if p["page_id"] == "concepts/licensing-application"
        )
        assert "30 working days" in concept["claims"][0]["text"]
