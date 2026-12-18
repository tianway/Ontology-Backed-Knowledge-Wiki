"""Real Git + real LadybugDB/LanceDB tests for revision-pinned atomic sync."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from okw_backend_test_helpers import make_settings, run_git
from integration_helpers import (
    edit_concept_claim,
    prepare_synced_repo,
)
from backend.backend import LocalBackend
from backend.errors import NoActiveIndexError, ProjectionFailure, SyncFailure
from backend.sync import (
    RevisionNotMergedError,
    RevisionResolutionError,
    SyncManager,
    active_index_dir,
    active_index_metadata,
)


def _tree_state(root: Path) -> dict:
    """Capture index files + active pointer to prove failure leaves them intact."""
    settings = make_settings(root)
    active_dir = active_index_dir(settings)
    meta = active_index_metadata(settings)
    files: dict[str, bytes] = {}
    if active_dir is not None:
        for path in sorted(active_dir.rglob("*")):
            if path.is_file():
                files[path.relative_to(active_dir).as_posix()] = path.read_bytes()
    pointer = settings.active_pointer_path.read_bytes() if settings.active_pointer_path.exists() else b""
    return {"meta": meta, "files": files, "pointer": pointer}


def test_unmerged_rejected_and_merged_claim_edit_uses_committed_snapshot(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    env = prepare_synced_repo(root)
    settings = env["settings"]
    manager = env["manager"]
    initial_sha = env["commit"]
    active_before = _tree_state(root)

    assert active_index_metadata(settings)["wiki_revision"] == initial_sha
    backend = LocalBackend(settings)
    before_pages = backend.search_wiki_pages("Licensing Application", top_k=3)
    concept_before = next(p for p in before_pages if p["page_id"] == "concepts/licensing-application")
    assert concept_before["claims"][0]["text"].startswith("Article 2 Applicants shall submit Form A within 15 working days")
    backend.close()
    # Opening a LadybugDB store may checkpoint graph.lbug bytes, so capture
    # the active tree after that read and before the rejected sync starts.
    active_before = _tree_state(root)

    # Uncommitted working tree edit must never influence a revision snapshot.
    dirty_source = root / "data" / "sources" / env["source_id"] / "extracted.txt"
    original_source_text = dirty_source.read_text(encoding="utf-8")
    dirty_source.write_text(
        original_source_text.replace("15 working days", "77 working days"), encoding="utf-8"
    )

    # Feature branch: edit the compiled claim statement only (keep source excerpt valid).
    run_git(root, "checkout", "-b", "feature/claim-edit")
    edit_concept_claim(root)
    run_git(root, "add", "data/wiki/concepts/licensing-application.md")
    run_git(root, "commit", "-m", "edit concept claim deadline")
    feature_sha = run_git(root, "rev-parse", "HEAD").strip()

    with pytest.raises(RevisionNotMergedError) as exc_info:
        manager.sync(revision=feature_sha)
    assert exc_info.value.http_status == 409
    assert exc_info.value.code == "REVISION_NOT_MERGED"
    failed_status = manager.status()
    failed_sync = failed_status["sync"]
    assert failed_sync["status"] == "failed"
    assert failed_sync["target_revision"] == feature_sha
    assert failed_sync["active_revision"] == initial_sha
    assert failed_sync["error_summary"]
    assert failed_sync["can_retry"] is True
    assert failed_sync["previous_index_preserved"] is True
    assert failed_sync["started_at"] and failed_sync["finished_at"]
    # Active pointer + active files unchanged.
    assert _tree_state(root) == active_before
    assert failed_status["active_index"]["wiki_revision"] == initial_sha

    # Query after rejection still reflects the old published snapshot.
    backend = LocalBackend(settings)
    still_old = next(
        p for p in backend.search_wiki_pages("Licensing Application", top_k=3)
        if p["page_id"] == "concepts/licensing-application"
    )
    assert "15 working days" in still_old["claims"][0]["text"]
    backend.close()

    # Invalid revision is rejected clearly as a request error and recorded as failed.
    # Reading via LadybugDB may checkpoint graph.lbug bytes, so take the
    # baseline immediately adjacent to the rejected sync; pointer and metadata
    # must still be byte-identical to the original published state.
    active_before_invalid = _tree_state(root)
    assert active_before_invalid["pointer"] == active_before["pointer"]
    assert active_before_invalid["meta"] == active_before["meta"]
    with pytest.raises(RevisionResolutionError) as bad_rev:
        manager.sync(revision="deadbeefdeadbeefdeadbeefdeadbeefdeadbeef")
    assert bad_rev.value.http_status == 422
    assert manager.status()["sync"]["status"] == "failed"
    assert _tree_state(root) == active_before_invalid

    # Merge feature into main while the working tree still has unrelated
    # uncommitted edits (source text + dirty concept claim).
    run_git(root, "checkout", "main")
    run_git(root, "merge", "--no-ff", "feature/claim-edit", "-m", "merge claim edit")
    merged_sha = run_git(root, "rev-parse", "HEAD").strip()
    concept_path = root / "data" / "wiki" / "concepts" / "licensing-application.md"
    concept_path.write_text(
        concept_path.read_text(encoding="utf-8").replace(
            "30 working days under this claim", "99 working days uncommitted dirty"
        ),
        encoding="utf-8",
    )
    assert run_git(root, "status", "--porcelain").strip()  # working tree is dirty

    result = manager.sync(revision=merged_sha)
    assert result.sync["status"] == "succeeded"
    assert result.sync["target_revision"] == merged_sha
    assert result.active_index["wiki_revision"] == merged_sha
    assert result.sync["can_retry"] is False
    assert result.sync["error_summary"] is None
    assert result.sync["started_at"] and result.sync["finished_at"]
    assert result.active_index["index_version"] != active_before["meta"]["index_version"]
    assert active_index_dir(settings) is not None
    # History keeps the failure and the success entries.
    kinds = [entry["status"] for entry in manager.status()["history"]]
    assert "failed" in kinds and kinds[-1] == "succeeded"

    backend = LocalBackend(settings)
    meta = backend.index_metadata()
    assert meta["wiki_revision"] == merged_sha
    pages = backend.search_wiki_pages("Licensing Application deadline", top_k=3)
    concept = next(p for p in pages if p["page_id"] == "concepts/licensing-application")
    assert "30 working days" in concept["claims"][0]["text"]
    assert "99 working days" not in concept["claims"][0]["text"]
    # Raw source chunks still come from the committed snapshot, not the dirty
    # working-tree edit of extracted.txt.
    chunks = backend.search_source_chunks("Form A 15 working days", top_k=5)
    assert chunks
    joined = "\n".join(c["text"] for c in chunks)
    assert "15 working days" in joined
    assert "77 working days" not in joined
    backend.close()

    # Working tree edits and HEAD remain untouched by sync.
    assert run_git(root, "rev-parse", "HEAD").strip() == merged_sha
    assert "99 working days uncommitted dirty" in concept_path.read_text(encoding="utf-8")
    assert "77 working days" in dirty_source.read_text(encoding="utf-8")


def test_graph_and_vector_failures_preserve_old_index_and_retry(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    env = prepare_synced_repo(root)
    settings = env["settings"]
    manager = env["manager"]
    initial_sha = env["commit"]
    active_before = _tree_state(root)

    # New merged revision changing the compiled claim text.
    run_git(root, "checkout", "-b", "feature/next")
    edit_concept_claim(root)
    run_git(root, "add", "data/wiki/concepts/licensing-application.md")
    run_git(root, "commit", "-m", "next claim version")
    run_git(root, "checkout", "main")
    run_git(root, "merge", "--no-ff", "feature/next", "-m", "merge next")
    next_sha = run_git(root, "rev-parse", "HEAD").strip()
    assert next_sha != initial_sha

    # --- graph projection failure -----------------------------------------
    from backend.projections import GraphStore, VectorStore

    original_replace = GraphStore.replace_page

    def fail_graph(self, page_id, nodes, edges):
        raise RuntimeError("simulated graph write failure")

    monkeypatch.setattr(GraphStore, "replace_page", fail_graph)
    with pytest.raises(ProjectionFailure) as graph_exc:
        manager.sync(revision=next_sha)
    assert "simulated graph write failure" in graph_exc.value.message
    assert _tree_state(root) == active_before
    st = manager.status()["sync"]
    assert st["status"] == "failed"
    assert st["target_revision"] == next_sha
    assert st["active_revision"] == initial_sha
    assert "simulated graph write failure" in (st["error_summary"] or "")
    assert st["can_retry"] is True
    assert st["previous_index_preserved"] is True
    monkeypatch.setattr(GraphStore, "replace_page", original_replace)

    # Old active index still answers with the previous claim.
    backend = LocalBackend(settings)
    concept = next(
        p for p in backend.search_wiki_pages("Licensing Application", top_k=3)
        if p["page_id"] == "concepts/licensing-application"
    )
    assert "15 working days" in concept["claims"][0]["text"]
    backend.close()
    # Re-baseline after the read (LadybugDB may checkpoint graph.lbug on open).
    active_before_vector = _tree_state(root)

    # --- vector projection failure ----------------------------------------
    original_add = VectorStore.add_wiki_pages

    def fail_vectors(self, rows):
        raise RuntimeError("simulated vector write failure")

    monkeypatch.setattr(VectorStore, "add_wiki_pages", fail_vectors)
    with pytest.raises(ProjectionFailure) as vec_exc:
        manager.sync(revision=next_sha)
    assert "simulated vector write failure" in vec_exc.value.message
    assert _tree_state(root) == active_before_vector
    st = manager.status()["sync"]
    assert st["status"] == "failed"
    assert st["active_revision"] == initial_sha
    assert "simulated vector write failure" in (st["error_summary"] or "")
    assert st["attempts"] >= 2
    assert st["can_retry"] is True
    monkeypatch.setattr(VectorStore, "add_wiki_pages", original_add)

    # --- retry succeeds and publishes the merged revision ------------------
    # No index directory was lost by failures; retry rebuilds from last target.
    retry_result = manager.retry()
    assert retry_result.sync["status"] == "succeeded"
    assert retry_result.sync["target_revision"] == next_sha
    assert retry_result.active_index["wiki_revision"] == next_sha
    assert retry_result.sync["can_retry"] is False
    assert retry_result.sync["attempts"] >= 3

    backend = LocalBackend(settings)
    concept = next(
        p for p in backend.search_wiki_pages("Licensing Application", top_k=3)
        if p["page_id"] == "concepts/licensing-application"
    )
    assert "30 working days" in concept["claims"][0]["text"]
    backend.close()


def test_first_time_failure_state_and_deleted_indexes_rebuild(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    env = prepare_synced_repo(root)
    settings = env["settings"]
    manager = env["manager"]
    sha = env["commit"]

    # Simulate losing the whole index directory.
    shutil.rmtree(settings.indexes_path)
    assert not settings.active_pointer_path.exists()
    backend = LocalBackend(settings)
    with pytest.raises(NoActiveIndexError) as no_index:
        backend.index_metadata()
    assert no_index.value.http_status == 404
    assert "sync" in no_index.value.message.lower() or "rebuild" in no_index.value.message.lower()
    backend.close()

    # With no active index, a failed request records previous_index_preserved false
    # and an empty active_index (first-time failure).
    with pytest.raises(RevisionNotMergedError):
        run_git(root, "checkout", "-b", "feature/unmerged")
        edit_concept_claim(root)
        run_git(root, "add", "data/wiki/concepts/licensing-application.md")
        run_git(root, "commit", "-m", "unmerged")
        unmerged_sha = run_git(root, "rev-parse", "HEAD").strip()
        manager.sync(revision=unmerged_sha)
    st = manager.status()
    assert st["active_index"] == {}
    assert st["sync"]["status"] == "failed"
    assert st["sync"]["previous_index_preserved"] is False
    assert st["sync"]["can_retry"] is True
    assert st["sync"]["active_revision"] is None

    # Rebuild from the explicit merged revision restores an active index.
    run_git(root, "checkout", "main")
    rebuilt = manager.rebuild(revision=sha)
    assert rebuilt.sync["status"] == "succeeded"
    assert rebuilt.sync["mode"] == "rebuild"
    assert rebuilt.active_index["wiki_revision"] == sha
    assert settings.active_pointer_path.exists()

    backend = LocalBackend(settings)
    assert backend.index_metadata()["wiki_revision"] == sha
    pages = backend.search_wiki_pages("Licensing Application", top_k=3)
    assert pages
    chunks = backend.search_source_chunks("Form A", top_k=3)
    assert chunks
    backend.close()

    # Incremental update still works after rebuild.
    run_git(root, "checkout", "feature/unmerged")
    run_git(root, "checkout", "main")
    run_git(root, "merge", "--no-ff", "feature/unmerged", "-m", "merge unmerged feature")
    merged2 = run_git(root, "rev-parse", "HEAD").strip()
    inc = manager.sync(revision=merged2)
    assert inc.sync["status"] == "succeeded"
    assert inc.sync["mode"] == "incremental"
    assert inc.active_index["wiki_revision"] == merged2
    assert inc.active_index["index_version"] != rebuilt.active_index["index_version"]
    assert inc.sync["previous_index_preserved"] is True


def test_sync_failure_with_no_previous_index_after_delete(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    env = prepare_synced_repo(root)
    settings = env["settings"]
    manager = env["manager"]
    sha = env["commit"]
    shutil.rmtree(settings.indexes_path)

    from backend.projections import GraphStore

    def fail_graph(self, page_id, nodes, edges):
        raise RuntimeError("simulated first build failure")

    monkeypatch.setattr(GraphStore, "replace_page", fail_graph)
    with pytest.raises(ProjectionFailure):
        manager.rebuild(revision=sha)
    st = manager.status()
    assert st["active_index"] == {}
    assert st["sync"]["status"] == "failed"
    assert st["sync"]["previous_index_preserved"] is False
    assert st["sync"]["can_retry"] is True
    assert st["sync"]["target_revision"] == sha
