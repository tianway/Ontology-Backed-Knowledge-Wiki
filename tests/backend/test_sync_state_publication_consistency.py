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


def _persisted_state(root: Path) -> dict:
    settings = make_settings(root)
    return json.loads(settings.sync_state_path.read_text(encoding="utf-8"))


def _persisted_pointer(root: Path) -> dict:
    settings = make_settings(root)
    return json.loads(settings.active_pointer_path.read_text(encoding="utf-8"))


def _concept_claim_text(settings, fragment: str) -> str:
    backend = LocalBackend(settings)
    try:
        concept = next(
            p
            for p in backend.search_wiki_pages("Licensing Application", top_k=3)
            if p["page_id"] == "concepts/licensing-application"
        )
        assert fragment in concept["claims"][0]["text"]
        return concept["claims"][0]["text"]
    finally:
        backend.close()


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


@pytest.mark.parametrize("rebuild", [False, True], ids=["incremental", "rebuild"])
def test_success_state_save_failure_rolls_back_pointer_and_allows_retry(tmp_path, rebuild):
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
    old_version = active_before["meta"]["index_version"]
    versions_before = sorted(p.name for p in settings.versions_path.iterdir())

    saved = manager.state_store.save

    def interrupted(state):
        if state["sync"]["status"] == "succeeded":
            raise OSError("simulated state write error")
        return saved(state)

    manager.state_store.save = interrupted  # type: ignore[method-assign]
    with pytest.raises(SyncFailure) as exc_info:
        manager.sync(revision=next_sha, rebuild=rebuild)
    assert "simulated state write error" in str(exc_info.value)

    # Active pointer + active files are restored to the previous complete index.
    active_after = _tree_state(root)
    assert active_after["pointer"] == active_before["pointer"]
    assert active_after["meta"]["wiki_revision"] == initial_sha
    assert active_after["files"] == active_before["files"]
    assert sorted(p.name for p in settings.versions_path.iterdir()) == versions_before
    pointer_on_disk = _persisted_pointer(root)
    assert pointer_on_disk["wiki_revision"] == initial_sha
    assert pointer_on_disk["index_version"] == old_version
    assert pointer_on_disk["relative_path"] == f"versions/{old_version}"

    # Persisted state agrees with active.json: failed target, preserved old index.
    raw_state = _persisted_state(root)
    assert raw_state["sync"]["status"] == "failed"
    assert raw_state["sync"]["target_revision"] == next_sha
    assert raw_state["sync"]["active_revision"] == initial_sha
    assert raw_state["sync"]["index_version"] == old_version
    assert raw_state["sync"]["previous_index_preserved"] is True
    assert raw_state["sync"]["can_retry"] is True
    assert raw_state["sync"]["last_failed_target_revision"] == next_sha
    assert raw_state["sync"]["error_summary"]
    assert raw_state["history"][-1]["status"] == "failed"
    assert not any(
        entry.get("status") == "succeeded" and entry.get("target_revision") == next_sha
        for entry in raw_state["history"]
    )

    status = manager.status()
    sync = status["sync"]
    assert sync["status"] == "failed"
    assert sync["target_revision"] == next_sha
    assert sync["active_revision"] == initial_sha
    assert sync["index_version"] == old_version
    assert sync["previous_index_preserved"] is True
    assert sync["can_retry"] is True
    assert sync["last_failed_target_revision"] == next_sha
    assert status["active_index"]["wiki_revision"] == initial_sha
    last_history = status["history"][-1]
    assert last_history["status"] == "failed"
    assert last_history["active_revision"] == initial_sha
    assert last_history["previous_index_preserved"] is True
    failed_attempts = sync["attempts"]

    # Old published index still answers with the previous claim.
    _concept_claim_text(settings, "15 working days")

    # Restore normal persistence and retry: target revision is published.
    manager.state_store.save = saved  # type: ignore[method-assign]
    retried = manager.retry()
    assert retried.sync["status"] == "succeeded"
    assert retried.sync["target_revision"] == next_sha
    assert retried.sync["can_retry"] is False
    assert retried.sync["attempts"] == failed_attempts + 1
    assert retried.sync["mode"] == ("rebuild" if rebuild else "incremental")
    assert retried.active_index["wiki_revision"] == next_sha
    assert active_index_metadata(settings)["wiki_revision"] == next_sha
    pointer_after = _persisted_pointer(root)
    assert pointer_after["wiki_revision"] == next_sha
    assert pointer_after["index_version"] != old_version
    assert (settings.versions_path / pointer_after["index_version"]).is_dir()
    # Old version directory remains intact alongside the new one.
    assert (settings.versions_path / old_version).is_dir()
    state_after = _persisted_state(root)["sync"]
    assert state_after["status"] == "succeeded"
    assert state_after["active_revision"] == next_sha
    assert state_after["last_failed_target_revision"] is None
    assert state_after["can_retry"] is False
    status_after = manager.status()["sync"]
    assert status_after["status"] == "succeeded"
    assert status_after["active_revision"] == next_sha
    assert status_after["previous_index_preserved"] is True
    # Query after retry serves the new claim from the newly active index.
    _concept_claim_text(settings, "30 working days")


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
    versions_before = sorted(p.name for p in settings.versions_path.iterdir())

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
    assert sorted(p.name for p in settings.versions_path.iterdir()) == versions_before
    raw_state = _persisted_state(root)
    assert raw_state["sync"]["status"] == "failed"
    assert raw_state["sync"]["previous_index_preserved"] is False
    assert raw_state["sync"]["active_revision"] is None
    assert raw_state["sync"]["can_retry"] is True
    assert raw_state["sync"]["target_revision"] == initial_sha
    assert raw_state["history"][-1]["status"] == "failed"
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
    assert _persisted_pointer(root)["wiki_revision"] == initial_sha
    assert _persisted_state(root)["sync"]["status"] == "succeeded"
    _concept_claim_text(settings, "15 working days")


def test_active_pointer_write_failure_preserves_old_index_and_allows_retry(tmp_path, monkeypatch):
    import backend.sync as sync_module

    root = tmp_path / "repo"
    root.mkdir()
    env = prepare_synced_repo(root)
    settings = env["settings"]
    manager = env["manager"]
    initial_sha = env["commit"]

    edit_concept_claim(root)
    next_sha = git_commit_all(root, "updated claim before pointer failure")
    active_before = _tree_state(root)
    old_version = active_before["meta"]["index_version"]
    versions_before = sorted(p.name for p in settings.versions_path.iterdir())

    original_write_json = sync_module._write_json
    pointer_path = settings.active_pointer_path.resolve()

    def failing_write_json(path, data):
        if Path(path).resolve() == pointer_path:
            raise OSError("simulated active pointer write error")
        return original_write_json(path, data)

    monkeypatch.setattr(sync_module, "_write_json", failing_write_json)
    with pytest.raises(SyncFailure) as exc_info:
        manager.sync(revision=next_sha)
    assert "simulated active pointer write error" in str(exc_info.value)

    # Old pointer, index files and version directories are untouched.
    active_after = _tree_state(root)
    assert active_after["pointer"] == active_before["pointer"]
    assert active_after["meta"]["wiki_revision"] == initial_sha
    assert active_after["files"] == active_before["files"]
    assert sorted(p.name for p in settings.versions_path.iterdir()) == versions_before
    raw_state = _persisted_state(root)
    assert raw_state["sync"]["status"] == "failed"
    assert raw_state["sync"]["target_revision"] == next_sha
    assert raw_state["sync"]["active_revision"] == initial_sha
    assert raw_state["sync"]["index_version"] == old_version
    assert raw_state["sync"]["previous_index_preserved"] is True
    assert raw_state["sync"]["can_retry"] is True
    _concept_claim_text(settings, "15 working days")

    monkeypatch.setattr(sync_module, "_write_json", original_write_json)
    retried = manager.retry()
    assert retried.sync["status"] == "succeeded"
    assert retried.active_index["wiki_revision"] == next_sha
    assert _persisted_pointer(root)["wiki_revision"] == next_sha
    assert _persisted_state(root)["sync"]["status"] == "succeeded"
    _concept_claim_text(settings, "30 working days")


def test_persistent_state_save_failure_rolls_back_pointer_and_retry_recovers(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    env = prepare_synced_repo(root)
    settings = env["settings"]
    manager = env["manager"]
    initial_sha = env["commit"]

    edit_concept_claim(root)
    next_sha = git_commit_all(root, "updated claim before persistent state failure")
    active_before = _tree_state(root)
    old_version = active_before["meta"]["index_version"]
    versions_before = sorted(p.name for p in settings.versions_path.iterdir())

    saved = manager.state_store.save

    def interrupted(state):
        if state["sync"]["status"] in {"succeeded", "failed"}:
            raise OSError("simulated persistent state write error")
        return saved(state)

    manager.state_store.save = interrupted  # type: ignore[method-assign]
    with pytest.raises(SyncFailure) as exc_info:
        manager.sync(revision=next_sha)
    assert "simulated persistent state write error" in str(exc_info.value)

    # Even when the failed state itself cannot be persisted, the pointer must
    # roll back and the old complete index must stay active and queryable.
    active_after = _tree_state(root)
    assert active_after["pointer"] == active_before["pointer"]
    assert active_after["meta"]["wiki_revision"] == initial_sha
    assert active_after["files"] == active_before["files"]
    assert sorted(p.name for p in settings.versions_path.iterdir()) == versions_before
    raw_state = _persisted_state(root)
    assert raw_state["sync"]["active_revision"] == initial_sha
    assert raw_state["sync"]["index_version"] == old_version
    assert _persisted_pointer(root)["wiki_revision"] == initial_sha
    _concept_claim_text(settings, "15 working days")

    manager.state_store.save = saved  # type: ignore[method-assign]
    retried = manager.retry()
    assert retried.sync["status"] == "succeeded"
    assert retried.sync["target_revision"] == next_sha
    assert retried.active_index["wiki_revision"] == next_sha
    assert _persisted_pointer(root)["wiki_revision"] == next_sha
    assert _persisted_state(root)["sync"]["status"] == "succeeded"
    _concept_claim_text(settings, "30 working days")
