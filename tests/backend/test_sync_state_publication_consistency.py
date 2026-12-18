"""Regression tests: sync state write failure must stay consistent with active.json.

Uses the real Git + real LadybugDB/LanceDB stack with synthetic fixtures only.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from okw_backend_test_helpers import make_settings
from integration_helpers import edit_concept_claim, git_commit_all, prepare_synced_repo
from backend.backend import LocalBackend
from backend.errors import SyncFailure
from backend.sync import active_index_dir, active_index_metadata


def _tree_state(root: Path) -> dict:
    settings = make_settings(root)
    active = active_index_dir(settings)
    files: dict[str, bytes] = {}
    if active is not None:
        for path in sorted(active.rglob("*")):
            if path.is_file():
                files[path.relative_to(active).as_posix()] = path.read_bytes()
    pointer = (
        settings.active_pointer_path.read_bytes()
        if settings.active_pointer_path.exists()
        else b""
    )
    return {
        "meta": active_index_metadata(settings),
        "files": files,
        "pointer": pointer,
    }


def test_success_state_save_failure_rolls_back_pointer_and_allows_retry(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    env = prepare_synced_repo(root)
    settings = env["settings"]
    manager = env["manager"]
    initial_sha = env["commit"]

    # Publish a merged edit as the next target revision.
    edit_concept_claim(root)
    next_sha = git_commit_all(root, "updated claim before state failure")
    assert next_sha != initial_sha

    active_before = _tree_state(root)
    assert active_before["meta"]["wiki_revision"] == initial_sha
    versions_before = sorted(p.name for p in settings.versions_path.iterdir())

    saved = manager.state_store.save

    def interrupted(state):
        if state["sync"]["status"] == "succeeded":
            raise OSError("simulated state write error")
        return saved(state)

    manager.state_store.save = interrupted  # type: ignore[method-assign]
    with pytest.raises(SyncFailure) as exc_info:
        manager.sync(revision=next_sha)
    assert "simulated state write error" in str(exc_info.value)

    # Active pointer + active files are restored to the previous complete index.
    active_after = _tree_state(root)
    assert active_after["pointer"] == active_before["pointer"]
    assert active_after["meta"]["wiki_revision"] == initial_sha
    assert active_after["files"] == active_before["files"]
    assert sorted(p.name for p in settings.versions_path.iterdir()) == versions_before

    status = manager.status()
    sync = status["sync"]
    assert sync["status"] == "failed"
    assert sync["target_revision"] == next_sha
    assert sync["active_revision"] == initial_sha
    assert sync["index_version"] == active_before["meta"]["index_version"]
    assert sync["previous_index_preserved"] is True
    assert sync["can_retry"] is True
    assert sync["last_failed_target_revision"] == next_sha
    assert status["active_index"]["wiki_revision"] == initial_sha
    last_history = status["history"][-1]
    assert last_history["status"] == "failed"
    assert last_history["active_revision"] == initial_sha
    assert last_history["previous_index_preserved"] is True

    # Old published index still answers with the previous claim.
    backend = LocalBackend(settings)
    try:
        concept = next(
            p
            for p in backend.search_wiki_pages("Licensing Application", top_k=3)
            if p["page_id"] == "concepts/licensing-application"
        )
        assert "15 working days" in concept["claims"][0]["text"]
    finally:
        backend.close()

    # Restore normal persistence and retry: target revision is published.
    manager.state_store.save = saved  # type: ignore[method-assign]
    retried = manager.retry()
    assert retried.sync["status"] == "succeeded"
    assert retried.sync["target_revision"] == next_sha
    assert retried.sync["can_retry"] is False
    assert retried.active_index["wiki_revision"] == next_sha
    assert active_index_metadata(settings)["wiki_revision"] == next_sha
    status_after = manager.status()["sync"]
    assert status_after["status"] == "succeeded"
    assert status_after["active_revision"] == next_sha
    assert status_after["previous_index_preserved"] is True


def test_first_time_success_state_save_failure_leaves_no_active_pointer(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    env = prepare_synced_repo(root)
    settings = env["settings"]
    manager = env["manager"]
    initial_sha = env["commit"]
    # Clear published state to simulate a first-time publish.
    active_dir = active_index_dir(settings)
    if active_dir is not None:
        import shutil

        shutil.rmtree(active_dir)
    settings.active_pointer_path.unlink()
    assert active_index_metadata(settings) == {}

    saved = manager.state_store.save

    def interrupted(state):
        if state["sync"]["status"] == "succeeded":
            raise OSError("simulated first state write error")
        return saved(state)

    manager.state_store.save = interrupted  # type: ignore[method-assign]
    with pytest.raises(SyncFailure):
        manager.rebuild(revision=initial_sha)

    assert not settings.active_pointer_path.exists()
    assert active_index_metadata(settings) == {}
    status = manager.status()
    assert status["active_index"] == {}
    assert status["sync"]["status"] == "failed"
    assert status["sync"]["previous_index_preserved"] is False
    assert status["sync"]["can_retry"] is True
    assert status["sync"]["target_revision"] == initial_sha

    manager.state_store.save = saved  # type: ignore[method-assign]
    retried = manager.retry(rebuild=True)
    assert retried.sync["status"] == "succeeded"
    assert retried.active_index["wiki_revision"] == initial_sha
    assert settings.active_pointer_path.exists()
