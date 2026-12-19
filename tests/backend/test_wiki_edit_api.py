"""Regression tests for Wiki page editing + targeted commit/sync APIs.

Every test uses a temporary Git repository, temporary LadybugDB/LanceDB
indexes and synthetic fixture data; the real active index and Wiki tree are
never touched.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from okw_backend_test_helpers import init_git_repo, make_settings, run_git
from integration_helpers import (
    ScriptedLLM,
    prepare_synced_repo,
)
from backend.api import create_app
from backend.backend import LocalBackend
from backend.compiler import WikiCompiler
from backend.sources import SourceService
from backend.sync import (
    SyncManager,
    active_index_metadata,
)
from backend.wiki import (
    parse_markdown_text,
    validate_wiki,
)
from backend.wiki_edit import (
    parse_generated_blocks_strict,
    sanitize_commit_message,
)

CONCEPT_ID = "concepts/licensing-application"
NOTE_MARKER = (
    "<!-- Human notes go here; text outside okw:generated blocks is preserved on recompile. -->"
)


def _make_env(tmp_path: Path, *, sync_enabled: bool = False, extra=None):
    root = tmp_path / "repo"
    root.mkdir(parents=True, exist_ok=True)
    overrides = {
        "auto_commit": sync_enabled,
        "auto_sync": sync_enabled,
    }
    if extra:
        overrides.update(extra)
    env = prepare_synced_repo(root, settings_overrides=overrides)
    backend = LocalBackend(env["settings"])
    app = create_app(
        env["settings"],
        backend=backend,
        sync_manager=env["manager"],
        llm_client=ScriptedLLM(),
    )
    return env, backend, app, TestClient(app)


def _get_detail(client: TestClient, page_id: str) -> dict:
    response = client.get("/api/wiki/page", params={"page_id": page_id})
    assert response.status_code == 200, response.text
    return response.json()


def _body_with_note(detail: dict, note: str) -> str:
    body = detail["body"]
    if NOTE_MARKER in body:
        return body.replace(NOTE_MARKER, note, 1)
    return body.rstrip() + "\n\n" + note


def _page_file(env: dict, rel: str) -> Path:
    return env["settings"].wiki_path / rel


def _put(client: TestClient, payload: dict):
    return client.put("/api/wiki/page", json=payload)


def test_put_saves_source_page_without_publishing_and_preserves_frontmatter(tmp_path):
    env, backend, app, client = _make_env(tmp_path, sync_enabled=True)
    settings = env["settings"]
    root = env["root"]
    sid = env["source_id"]
    page_id = f"sources/{sid}"
    try:
        detail = _get_detail(client, page_id)
        original_pointer = settings.active_pointer_path.read_bytes()
        original_file = _page_file(env, f"sources/{sid}.md")
        original_text = original_file.read_text(encoding="utf-8")
        original_fm_block = original_text.split("---", 2)[1]

        note = "人工复核备注：许可申请须提交 Form A（测试备注）。"
        body = _body_with_note(detail, note)
        response = _put(
            client,
            {
                "page_id": page_id,
                "body": body,
                "sync": False,
                "commit_message": "should not be committed",
            },
        )
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["ok"] is True
        assert payload["status"] == "saved"
        assert payload["published"] is False
        assert payload["changed"] is True
        assert payload["page_id"] == page_id
        assert payload["updated_path"] == f"data/wiki/sources/{sid}.md"
        assert payload["page_path"] == f"sources/{sid}.md"
        assert payload["wiki_revision"] == env["commit"]
        assert payload["working_tree_revision"] == env["commit"]
        assert payload["compile"]["ok"] is True
        assert payload["compile"]["status"] == "validated"
        assert payload["compile"]["validation"]["ok"] is True
        assert payload["compile"]["protected_generated_blocks"] == [
            "metadata",
            "provisions",
            "claims",
            "related",
        ]
        assert payload["editable_region"]["generated_page"] is True
        assert any("not committed or published" in w for w in payload["warnings"])
        assert payload["commit"] is None
        assert payload["sync"] is None

        # File content: original frontmatter block untouched, human note in
        # body, generated blocks preserved verbatim, claims intact.
        written_text = original_file.read_text(encoding="utf-8")
        assert written_text.split("---", 2)[1] == original_fm_block
        assert note in written_text
        parsed = parse_markdown_text(written_text, f"sources/{sid}.md")
        old_blocks, _ = parse_generated_blocks_strict(detail["body"])
        new_blocks, _ = parse_generated_blocks_strict(parsed.body)
        assert new_blocks == old_blocks
        assert parsed.frontmatter == detail["frontmatter"]
        assert (
            payload["content_sha256"]
            == hashlib.sha256(written_text.encode("utf-8")).hexdigest()
        )

        # Not committed and active index/pointer untouched; active GET still old.
        assert run_git(root, "rev-parse", "HEAD").strip() == env["commit"]
        assert settings.active_pointer_path.read_bytes() == original_pointer
        assert active_index_metadata(settings)["wiki_revision"] == env["commit"]
        still_old = _get_detail(client, page_id)
        assert still_old["body"] == detail["body"]
        assert note not in still_old["body"]
        assert still_old["wiki_revision"] == env["commit"]
        status = run_git(root, "status", "--porcelain")
        assert f"data/wiki/sources/{sid}.md" in status
    finally:
        backend.close()


def test_put_sync_true_commits_to_edit_branch_and_requires_merge_before_publish(tmp_path):
    env, backend, app, client = _make_env(tmp_path, sync_enabled=True)
    settings = env["settings"]
    root = env["root"]
    try:
        detail = _get_detail(client, CONCEPT_ID)
        original_claims = list(detail["claims"])
        note = "Reviewer note: commit this human note on an edit branch."
        body = _body_with_note(detail, note)
        response = _put(
            client,
            {
                "page_id": CONCEPT_ID,
                "body": body,
                "sync": True,
                "commit_message": "Edit licensing concept notes",
            },
        )
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["status"] == "committed"
        assert payload["published"] is False
        assert payload["changed"] is True
        assert payload["updated_path"] == "data/wiki/concepts/licensing-application.md"
        assert payload["commit"]["committed"] is True
        new_rev = payload["commit"]["revision"]
        branch = payload["branch"]
        assert branch and branch.startswith("wiki-edit/")
        assert payload["commit"]["branch"] == branch
        assert payload["pull_request_required"] is True
        assert payload["sync"] is None
        assert new_rev and new_rev != env["commit"]
        assert payload["commit"]["message"] == "Edit licensing concept notes"
        assert any("pull request" in w.lower() for w in payload["warnings"])
        assert run_git(root, "rev-parse", "HEAD").strip() == new_rev
        assert run_git(root, "rev-parse", "--abbrev-ref", "HEAD").strip() == branch
        # Main branch is untouched; only the edit branch carries the commit.
        assert run_git(root, "rev-parse", "main").strip() == env["commit"]
        assert run_git(root, "log", "-1", "--format=%s").strip() == "Edit licensing concept notes"
        assert "data/wiki/concepts/licensing-application.md" not in run_git(
            root, "status", "--porcelain"
        )

        # Active index is unchanged until the branch is merged into main.
        active = active_index_metadata(settings)
        assert active["wiki_revision"] == env["commit"]
        assert _get_detail(client, CONCEPT_ID)["wiki_revision"] == env["commit"]
        assert note not in _get_detail(client, CONCEPT_ID)["body"]

        # Publishing from the unmerged branch is refused.
        unmerged = client.post(
            "/api/wiki/page/sync",
            json={"page_id": CONCEPT_ID, "commit_message": "Publish unmerged"},
        )
        assert unmerged.status_code == 409, unmerged.text
        assert unmerged.json()["error_code"] == "WIKI_EDIT_MERGE_REQUIRED"
        assert active_index_metadata(settings)["wiki_revision"] == env["commit"]

        # Merge the branch into main (the PR step), then publish from main.
        run_git(root, "checkout", "main")
        run_git(root, "merge", "--no-ff", branch, "-m", "Merge wiki edit branch")
        merged_rev = run_git(root, "rev-parse", "HEAD").strip()
        assert merged_rev != env["commit"]

        publish = client.post("/api/wiki/page/sync", json={"page_id": CONCEPT_ID})
        assert publish.status_code == 200, publish.text
        published = publish.json()
        assert published["status"] == "published"
        assert published["published"] is True
        assert published["commit"]["committed"] is False
        assert published["commit"]["skipped_reason"] == "already_merged"
        assert published["sync"]["status"] == "succeeded"
        assert published["sync"]["target_revision"] == merged_rev
        assert published["wiki_revision"] == merged_rev
        assert published["working_tree_revision"] == merged_rev
        assert published["index_version"] == published["active_index_version"]
        active = active_index_metadata(settings)
        assert active["wiki_revision"] == merged_rev
        assert active["index_version"] == published["index_version"]
        published_detail = _get_detail(client, CONCEPT_ID)
        assert published_detail["wiki_revision"] == merged_rev
        assert note in published_detail["body"]
        assert published_detail["claims"] == original_claims
        committed = run_git(
            root, "show", "HEAD:data/wiki/concepts/licensing-application.md"
        )
        assert note in committed
    finally:
        backend.close()


def test_save_then_explicit_page_sync_commits_to_branch_and_publishes_after_merge(tmp_path):
    env, backend, app, client = _make_env(tmp_path, sync_enabled=True)
    settings = env["settings"]
    root = env["root"]
    sid = env["source_id"]
    page_id = f"sources/{sid}"
    try:
        detail = _get_detail(client, page_id)
        note = "Saved first, committed to a branch later via dedicated sync endpoint."
        saved = _put(
            client,
            {"page_id": page_id, "body": _body_with_note(detail, note)},
        )
        assert saved.status_code == 200, saved.text
        assert saved.json()["status"] == "saved"
        assert saved.json()["published"] is False
        assert active_index_metadata(settings)["wiki_revision"] == env["commit"]

        # Explicit page sync on main commits to a new edit branch, never to main.
        commit = client.post(
            "/api/wiki/page/sync",
            json={"page_id": page_id, "commit_message": "Commit saved source notes"},
        )
        assert commit.status_code == 200, commit.text
        payload = commit.json()
        assert payload["status"] == "committed"
        assert payload["published"] is False
        assert payload["changed"] is True
        assert payload["commit"]["committed"] is True
        branch1 = payload["branch"]
        assert branch1.startswith("wiki-edit/")
        new_rev = payload["commit"]["revision"]
        assert new_rev != env["commit"]
        assert run_git(root, "rev-parse", "main").strip() == env["commit"]
        assert active_index_metadata(settings)["wiki_revision"] == env["commit"]
        assert note not in _get_detail(client, page_id)["body"]

        # Merge via the PR step, then publish from main.
        run_git(root, "checkout", "main")
        run_git(root, "merge", "--no-ff", branch1, "-m", "Merge source notes")
        merged1 = run_git(root, "rev-parse", "HEAD").strip()
        publish = client.post("/api/wiki/page/sync", json={"page_id": page_id})
        assert publish.status_code == 200, publish.text
        payload = publish.json()
        assert payload["status"] == "published"
        assert payload["published"] is True
        assert payload["commit"]["committed"] is False
        assert payload["commit"]["skipped_reason"] == "already_merged"
        assert payload["sync"]["status"] == "succeeded"
        assert payload["wiki_revision"] == merged1
        assert payload["working_tree_revision"] == merged1
        assert active_index_metadata(settings)["wiki_revision"] == merged1
        assert note in _get_detail(client, page_id)["body"]

        # Second save + path-style sync route commits to another edit branch.
        detail2 = _get_detail(client, CONCEPT_ID)
        note2 = "Second human note committed via path-style sync route."
        saved2 = _put(
            client,
            {"page_id": CONCEPT_ID, "body": _body_with_note(detail2, note2)},
        )
        assert saved2.status_code == 200, saved2.text
        commit2 = client.post(
            f"/api/wiki/page/{CONCEPT_ID}/sync",
            json={"commit_message": "Commit saved concept notes"},
        )
        assert commit2.status_code == 200, commit2.text
        payload2 = commit2.json()
        assert payload2["status"] == "committed"
        assert payload2["published"] is False
        branch2 = payload2["branch"]
        assert branch2.startswith("wiki-edit/") and branch2 != branch1
        run_git(root, "checkout", "main")
        run_git(root, "merge", "--no-ff", branch2, "-m", "Merge concept notes")
        merged2 = run_git(root, "rev-parse", "HEAD").strip()
        assert merged2 != merged1
        publish2 = client.post(f"/api/wiki/page/{CONCEPT_ID}/sync", json={})
        assert publish2.status_code == 200, publish2.text
        payload2b = publish2.json()
        assert payload2b["status"] == "published"
        assert active_index_metadata(settings)["wiki_revision"] == merged2
        assert note2 in _get_detail(client, CONCEPT_ID)["body"]
    finally:
        backend.close()


def test_edit_rejects_unknown_traversal_empty_body_and_broken_markdown(tmp_path):
    env, backend, app, client = _make_env(tmp_path, sync_enabled=False)
    settings = env["settings"]
    root = env["root"]
    sid = env["source_id"]
    page_id = f"sources/{sid}"
    try:
        detail = _get_detail(client, page_id)
        page_file = _page_file(env, f"sources/{sid}.md")
        original_text = page_file.read_text(encoding="utf-8")
        original_pointer = settings.active_pointer_path.read_bytes()

        # Unknown active page / non-wiki repo files -> 404.
        for unknown in (
            "sources/src_doesnotexist",
            "data/manifests/import_manifest.md",
        ):
            response = _put(client, {"page_id": unknown, "body": "# nope"})
            assert response.status_code == 404, (unknown, response.text)
            assert response.json()["error_code"] == "NOT_FOUND"

        # Path traversal / absolute paths / blank ids -> 422 validation.
        for bad in (
            "",
            "   ",
            "../README.md",
            "sources/../../README.md",
            "..\\README.md",
            "/etc/passwd",
            "C:\\Windows\\win.ini",
            str(page_file),
            None,
            123,
        ):
            response = _put(client, {"page_id": bad, "body": "# nope"})
            assert response.status_code == 422, (bad, response.text)
            error = response.json()
            assert error["error_code"] == "VALIDATION_FAILED"
            assert error["field"] == "page_id"

        # Empty / non-string / frontmatter-smuggling bodies -> 422 body.
        for bad_body in (
            "",
            "   \n\t\n",
            None,
            42,
            "---\nid: evil\ntype: source\ntitle: Evil\n---\n# Evil\n",
            "# Title\n\x00bad",
        ):
            response = _put(client, {"page_id": page_id, "body": bad_body})
            assert response.status_code == 422, (bad_body, response.text)
            error = response.json()
            assert error["error_code"] == "VALIDATION_FAILED"
            assert error["field"] == "body"

        missing_body = client.put("/api/wiki/page", json={"page_id": page_id})
        assert missing_body.status_code == 422
        assert missing_body.json()["field"] == "body"

        # Frontmatter edits are rejected instead of silently ignored.
        tampered_fm = dict(detail["frontmatter"])
        tampered_fm["title"] = "Tampered title"
        response = _put(
            client,
            {
                "page_id": page_id,
                "body": detail["body"],
                "frontmatter": tampered_fm,
            },
        )
        assert response.status_code == 422
        assert response.json()["field"] == "frontmatter"

        # Editing inside a compiler-generated block is rejected.
        tampered_block_body = detail["body"].replace(
            "## Provisions",
            "## Provisions\n\nManual injection into generated block.",
            1,
        )
        response = _put(client, {"page_id": page_id, "body": tampered_block_body})
        assert response.status_code == 422, response.text
        error = response.json()
        assert error["error_code"] == "VALIDATION_FAILED"
        assert error["field"] == "body"
        assert "protected_blocks" in error["details"]

        # Removing an end marker is malformed Markdown / generated markers.
        missing_marker = detail["body"].replace(
            "<!-- okw:generated:end:related -->", "", 1
        )
        response = _put(client, {"page_id": page_id, "body": missing_marker})
        assert response.status_code == 422, response.text
        assert response.json()["field"] == "body"

        # Adding an unknown generated block is rejected too.
        injected_block = detail["body"].replace(
            "## Notes",
            "<!-- okw:generated:start:notes -->\nX\n<!-- okw:generated:end:notes -->\n\n## Notes",
            1,
        )
        response = _put(client, {"page_id": page_id, "body": injected_block})
        assert response.status_code == 422, response.text

        # Broken Wikilinks fail the same validate_wiki contract used by compile.
        broken_link = _body_with_note(detail, "See [[does/not/exist]] for details.")
        response = _put(client, {"page_id": page_id, "body": broken_link})
        assert response.status_code == 422, response.text
        error = response.json()
        assert error["error_code"] == "WIKI_VALIDATION_FAILED"
        assert any(
            "Wikilink" in str(issue.get("message"))
            for issue in error["details"]["issues"]
        )

        # expected_sha256 mismatch is a 409 conflict.
        response = _put(
            client,
            {
                "page_id": page_id,
                "body": _body_with_note(detail, "Valid note but stale hash."),
                "expected_sha256": "0" * 64,
            },
        )
        assert response.status_code == 409, response.text
        assert response.json()["error_code"] == "WIKI_EDIT_CONFLICT"

        # Nothing above modified the file, HEAD, or active pointer.
        assert page_file.read_text(encoding="utf-8") == original_text
        assert run_git(root, "rev-parse", "HEAD").strip() == env["commit"]
        assert settings.active_pointer_path.read_bytes() == original_pointer
    finally:
        backend.close()


def test_put_requires_active_index(tmp_path):
    root = tmp_path / "empty-repo"
    root.mkdir()
    init_git_repo(root)
    settings = make_settings(root)
    backend = LocalBackend(settings)
    app = create_app(settings, backend=backend, llm_client=ScriptedLLM())
    client = TestClient(app)
    try:
        response = _put(client, {"page_id": CONCEPT_ID, "body": "# Notes"})
        assert response.status_code == 404
        assert response.json()["error_code"] == "NO_ACTIVE_INDEX"
        sync_response = client.post("/api/wiki/page/sync", json={"page_id": CONCEPT_ID})
        assert sync_response.status_code == 404
        assert sync_response.json()["error_code"] == "NO_ACTIVE_INDEX"
    finally:
        backend.close()


def test_compiler_preserves_human_notes_and_generated_blocks_after_edit(tmp_path):
    env, backend, app, client = _make_env(tmp_path, sync_enabled=False)
    settings = env["settings"]
    try:
        detail = _get_detail(client, CONCEPT_ID)
        note = "Human note that must survive a later recompile."
        response = _put(
            client,
            {"page_id": CONCEPT_ID, "body": _body_with_note(detail, note)},
        )
        assert response.status_code == 200, response.text
        page_file = _page_file(env, "concepts/licensing-application.md")
        assert note in page_file.read_text(encoding="utf-8")

        # Incremental compile with unchanged inputs leaves the edited page as-is.
        result = WikiCompiler(settings).compile()
        assert f"{CONCEPT_ID}.md" in result.unchanged
        assert note in page_file.read_text(encoding="utf-8")

        # A forced compile regenerates compiler-owned blocks but keeps human text.
        forced = WikiCompiler(settings).compile(force=True)
        assert f"{CONCEPT_ID}.md" in forced.updated
        text = page_file.read_text(encoding="utf-8")
        assert note in text
        parsed = parse_markdown_text(text, "concepts/licensing-application.md")
        blocks, issues = parse_generated_blocks_strict(parsed.body)
        assert issues == []
        assert [name for name, _ in blocks] == ["summary", "claims", "related"]
        assert parsed.frontmatter["claims"] == detail["claims"]
        validation = validate_wiki(
            settings.wiki_path,
            sources_manifest=__import__("backend.sources", fromlist=["SourceStore"])
            .SourceStore(settings)
            .load_manifest(),
        )
        assert validation.ok, validation.to_dict()
    finally:
        backend.close()


def test_concurrent_edits_are_serialized_and_never_corrupt_pages(tmp_path):
    env, backend, app, client = _make_env(tmp_path, sync_enabled=False)
    settings = env["settings"]
    sid = env["source_id"]
    source_page = f"sources/{sid}"
    try:
        source_detail = _get_detail(client, source_page)
        concept_detail = _get_detail(client, CONCEPT_ID)
        notes = [f"Concurrent note {i}" for i in range(4)]

        def put_body(page_id: str, body: str):
            with TestClient(app) as local_client:
                return local_client.put(
                    "/api/wiki/page", json={"page_id": page_id, "body": body}
                )

        jobs = []
        for index, note in enumerate(notes):
            page_id = source_page if index % 2 == 0 else CONCEPT_ID
            detail = source_detail if page_id == source_page else concept_detail
            jobs.append((page_id, _body_with_note(detail, note)))

        with ThreadPoolExecutor(max_workers=4) as pool:
            responses = list(
                pool.map(lambda job: put_body(job[0], job[1]), jobs)
            )
        for response in responses:
            assert response.status_code == 200, response.text
            assert response.json()["status"] == "saved"
            assert response.json()["changed"] is True

        # Both pages contain complete, valid edits from one of their writers.
        for page_id, rel, allowed_notes in (
            (source_page, f"sources/{sid}.md", {notes[0], notes[2]}),
            (CONCEPT_ID, "concepts/licensing-application.md", {notes[1], notes[3]}),
        ):
            text = _page_file(env, rel).read_text(encoding="utf-8")
            parsed = parse_markdown_text(text, rel)
            _blocks, issues = parse_generated_blocks_strict(parsed.body)
            assert issues == []
            matching = [note for note in allowed_notes if note in text]
            assert len(matching) == 1, (page_id, matching)
            assert [c["id"] for c in parsed.frontmatter["claims"]] == [
                c["id"] for c in _get_detail(client, page_id)["claims"]
            ]
        assert list(settings.wiki_path.rglob("*.tmp")) == []
        validation = validate_wiki(settings.wiki_path)
        assert validation.ok, validation.to_dict()
    finally:
        backend.close()


def test_sync_failure_keeps_old_active_index_queryable_and_retry_recovers(
    tmp_path, monkeypatch
):
    env, backend, app, client = _make_env(tmp_path, sync_enabled=True)
    settings = env["settings"]
    root = env["root"]
    old_rev = env["commit"]
    old_pointer = settings.active_pointer_path.read_bytes()
    old_detail = _get_detail(client, CONCEPT_ID)
    note = "Note whose sync fails once and then recovers."

    from backend.projections import GraphStore

    original_replace = GraphStore.replace_page

    def fail_graph(self, page_id, nodes, edges):
        raise RuntimeError("simulated graph write failure during wiki edit sync")

    monkeypatch.setattr(GraphStore, "replace_page", fail_graph)
    try:
        response = _put(
            client,
            {
                "page_id": CONCEPT_ID,
                "body": _body_with_note(old_detail, note),
                "sync": True,
                "commit_message": "Edit notes with failing sync",
            },
        )
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["status"] == "committed"
        assert payload["published"] is False
        branch = payload["branch"]
        committed_rev = payload["commit"]["revision"]
        assert committed_rev != old_rev
        assert run_git(root, "rev-parse", "HEAD").strip() == committed_rev

        # Merge the edit branch into main, then publish from main.
        run_git(root, "checkout", "main")
        run_git(root, "merge", "--no-ff", branch, "-m", "Merge failing-sync notes")
        merged_rev = run_git(root, "rev-parse", "HEAD").strip()

        publish = client.post("/api/wiki/page/sync", json={"page_id": CONCEPT_ID})
        assert publish.status_code == 500, publish.text
        error = publish.json()
        assert error["error_code"] == "PROJECTION_FAILED"
        details = error["details"]
        assert details["sync"]["status"] == "failed"
        assert details["active_index"]["wiki_revision"] == old_rev
        assert any("simulated graph write failure" in str(w) for w in details["warnings"])

        # Active pointer/index untouched, previous index still serves old content.
        assert settings.active_pointer_path.read_bytes() == old_pointer
        active = active_index_metadata(settings)
        assert active["wiki_revision"] == old_rev
        still_old = _get_detail(client, CONCEPT_ID)
        assert still_old["wiki_revision"] == old_rev
        assert still_old["body"] == old_detail["body"]
        assert note not in still_old["body"]
        manager_status = env["manager"].status()
        assert manager_status["sync"]["status"] == "failed"
        assert manager_status["sync"]["active_revision"] == old_rev
        assert manager_status["sync"]["previous_index_preserved"] is True
    finally:
        monkeypatch.setattr(GraphStore, "replace_page", original_replace)

    # The merged revision can be published by the normal sync route / retry.
    retry = client.post("/api/sync/run", json={"revision": merged_rev})
    assert retry.status_code == 200, retry.text
    assert retry.json()["sync"]["status"] == "succeeded"
    assert active_index_metadata(settings)["wiki_revision"] == merged_rev
    updated = _get_detail(client, CONCEPT_ID)
    assert updated["wiki_revision"] == merged_rev
    assert note in updated["body"]
    backend.close()


def test_commit_message_sanitized_and_secrets_never_returned(tmp_path):
    secret_llm = "sk-test-llm-secret-123456"
    secret_embed = "sk-test-embed-secret-abcdef"
    secret_rerank = "sk-test-rerank-secret-987654"
    env, backend, app, client = _make_env(
        tmp_path,
        sync_enabled=True,
        extra={
            "llm_api_key": secret_llm,
            "embedding_api_key": secret_embed,
            "rerank_api_key": secret_rerank,
        },
    )
    root = env["root"]
    try:
        detail = _get_detail(client, CONCEPT_ID)
        dirty_message = (
            f"Update notes\n--author=evil\x07 {secret_llm} {secret_embed}"
        )
        response = _put(
            client,
            {
                "page_id": CONCEPT_ID,
                "body": _body_with_note(detail, "Secret-safe commit note."),
                "sync": True,
                "commit_message": dirty_message,
            },
        )
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["status"] == "committed"
        assert payload["published"] is False
        used = payload["commit"]["message"]
        assert "\n" not in used and "\x07" not in used
        assert secret_llm not in used and secret_embed not in used
        assert "***" in used
        raw_response = response.text
        for secret in (secret_llm, secret_embed, secret_rerank):
            assert secret not in raw_response
        log_message = run_git(root, "log", "-1", "--format=%B").strip()
        assert log_message == used
        for secret in (secret_llm, secret_embed, secret_rerank):
            assert secret not in log_message

        # Option-looking messages are passed as -m values, never as options.
        previous_head = payload["commit"]["revision"]
        detail2 = _get_detail(client, CONCEPT_ID)
        second = _put(
            client,
            {
                "page_id": CONCEPT_ID,
                "body": _body_with_note(detail2, "Option-looking commit message."),
                "sync": True,
                "commit_message": "  -n\n--amend  ",
            },
        )
        assert second.status_code == 200, second.text
        second_payload = second.json()
        assert second_payload["commit"]["message"] == "-n --amend"
        new_head = run_git(root, "rev-parse", "HEAD").strip()
        assert new_head == second_payload["commit"]["revision"]
        assert run_git(root, "rev-parse", "HEAD^").strip() == previous_head
        assert run_git(root, "log", "-1", "--format=%s").strip() == "-n --amend"

        # Validation errors never echo body content containing a secret.
        secret_body = _body_with_note(detail2, f"broken [[x]] {secret_rerank}")
        bad = _put(client, {"page_id": CONCEPT_ID, "body": secret_body})
        assert bad.status_code == 422
        assert secret_rerank not in bad.text
    finally:
        backend.close()

    # Unit-level sanitizer checks.
    settings = env["settings"]
    long_message = "x" * 500
    sanitized = sanitize_commit_message(
        long_message, settings=settings, default="fallback"
    )
    assert len(sanitized) <= 200 and sanitized.endswith("...")
    assert (
        sanitize_commit_message(
            "   \n\t  ", settings=settings, default="fallback"
        )
        == "fallback"
    )
    with pytest.raises(Exception):
        sanitize_commit_message(
            {"bad": "type"}, settings=settings, default="fallback"
        )


def test_settings_switches_dirty_path_protection_and_branch_gate(tmp_path):
    # auto_commit disabled: saved but never committed/published.
    env, backend, app, client = _make_env(tmp_path / "a", sync_enabled=False)
    try:
        detail = _get_detail(client, CONCEPT_ID)
        response = _put(
            client,
            {
                "page_id": CONCEPT_ID,
                "body": _body_with_note(detail, "auto_commit disabled note"),
                "sync": True,
            },
        )
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["status"] == "saved"
        assert payload["published"] is False
        assert payload["commit"]["committed"] is False
        assert payload["commit"]["skipped_reason"] == "auto_commit_disabled"
        assert any("auto_commit disabled" in w for w in payload["warnings"])
        assert run_git(env["root"], "rev-parse", "HEAD").strip() == env["commit"]
    finally:
        backend.close()

    # auto_sync disabled: still commits to an edit branch (never directly to
    # main) and is not published until merged.
    env2, backend2, app2, client2 = _make_env(
        tmp_path / "b",
        sync_enabled=False,
        extra={"auto_commit": True, "auto_sync": False},
    )
    try:
        detail = _get_detail(client2, CONCEPT_ID)
        response = _put(
            client2,
            {
                "page_id": CONCEPT_ID,
                "body": _body_with_note(detail, "auto_sync disabled note"),
                "sync": True,
            },
        )
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["status"] == "committed"
        assert payload["published"] is False
        assert payload["commit"]["committed"] is True
        branch2 = payload["branch"]
        assert branch2.startswith("wiki-edit/")
        assert any("pull request" in w.lower() for w in payload["warnings"])
        new_rev = payload["commit"]["revision"]
        assert new_rev != env2["commit"]
        assert run_git(env2["root"], "rev-parse", "main").strip() == env2["commit"]
        assert active_index_metadata(env2["settings"])["wiki_revision"] == env2["commit"]
    finally:
        backend2.close()

    # Feature branch: commit happens on the branch, publishing is refused
    # until the branch is merged into main; after merge the normal sync route
    # publishes.
    env3, backend3, app3, client3 = _make_env(tmp_path / "c", sync_enabled=True)
    root3 = env3["root"]
    try:
        run_git(root3, "checkout", "-b", "feature/wiki-notes")
        detail = _get_detail(client3, CONCEPT_ID)
        note3 = "Feature branch note awaiting merge."
        response = _put(
            client3,
            {
                "page_id": CONCEPT_ID,
                "body": _body_with_note(detail, note3),
                "sync": True,
                "commit_message": "Feature branch wiki note",
            },
        )
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["status"] == "committed"
        assert payload["published"] is False
        assert payload["branch"] == "feature/wiki-notes"
        assert payload["pull_request_required"] is True
        feature_rev = payload["commit"]["revision"]
        assert feature_rev != env3["commit"]
        assert any("pull request" in w.lower() for w in payload["warnings"])
        assert active_index_metadata(env3["settings"])["wiki_revision"] == env3["commit"]
        assert run_git(root3, "rev-parse", "HEAD").strip() == feature_rev
        assert note3 not in _get_detail(client3, CONCEPT_ID)["body"]

        # Clean feature branch is not merged: publishing is refused with 409.
        refused = client3.post("/api/wiki/page/sync", json={"page_id": CONCEPT_ID})
        assert refused.status_code == 409, refused.text
        assert refused.json()["error_code"] == "WIKI_EDIT_MERGE_REQUIRED"

        run_git(root3, "checkout", "main")
        run_git(root3, "merge", "--no-ff", "feature/wiki-notes", "-m", "merge wiki notes")
        merged_rev = run_git(root3, "rev-parse", "HEAD").strip()
        synced = client3.post("/api/sync/run", json={"revision": merged_rev})
        assert synced.status_code == 200, synced.text
        assert synced.json()["sync"]["status"] == "succeeded"
        assert active_index_metadata(env3["settings"])["wiki_revision"] == merged_rev
        assert note3 in _get_detail(client3, CONCEPT_ID)["body"]
    finally:
        backend3.close()

    # Unrelated dirty files are never swept into the page commit; pre-existing
    # edits on the edited page are protected; edits on main go to a branch.
    env4, backend4, app4, client4 = _make_env(tmp_path / "d", sync_enabled=True)
    root4 = env4["root"]
    settings4 = env4["settings"]
    try:
        user_notes = root4 / "user-notes.txt"
        user_notes.write_text("uncommitted user edit\n", encoding="utf-8")
        detail = _get_detail(client4, CONCEPT_ID)
        note4 = "Committed on an edit branch while an unrelated file stays dirty."
        response = _put(
            client4,
            {
                "page_id": CONCEPT_ID,
                "body": _body_with_note(detail, note4),
                "sync": True,
            },
        )
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["status"] == "committed"
        assert payload["published"] is False
        branch4 = payload["branch"]
        assert branch4.startswith("wiki-edit/")
        committed_files = run_git(
            root4, "show", "--name-only", "--format=", "HEAD"
        ).splitlines()
        assert committed_files == ["data/wiki/concepts/licensing-application.md"]
        assert user_notes.read_text(encoding="utf-8") == "uncommitted user edit\n"
        assert "user-notes.txt" in run_git(root4, "status", "--porcelain")

        # Pre-existing edit on the edited page itself blocks auto-commit.
        source_page_id = f"sources/{env4['source_id']}"
        source_detail = _get_detail(client4, source_page_id)
        source_file = _page_file(env4, f"sources/{env4['source_id']}.md")
        source_file.write_text(
            source_file.read_text(encoding="utf-8").replace(
                NOTE_MARKER, "manual pending edit in working tree"
            ),
            encoding="utf-8",
        )
        head_before = run_git(root4, "rev-parse", "HEAD").strip()
        active_before = active_index_metadata(settings4)["wiki_revision"]
        note5 = "API note after a pre-existing dirty edit on the same page."
        dirty_put = _put(
            client4,
            {
                "page_id": source_page_id,
                "body": _body_with_note(source_detail, note5),
                "sync": True,
            },
        )
        assert dirty_put.status_code == 200, dirty_put.text
        dirty_payload = dirty_put.json()
        assert dirty_payload["status"] == "saved"
        assert dirty_payload["published"] is False
        assert dirty_payload["commit"]["committed"] is False
        assert (
            dirty_payload["commit"]["skipped_reason"]
            == "preexisting_dirty_paths"
        )
        assert any(
            "pre-existing uncommitted edits" in w
            for w in dirty_payload["warnings"]
        )
        assert run_git(root4, "rev-parse", "HEAD").strip() == head_before
        assert active_index_metadata(settings4)["wiki_revision"] == active_before

        # Explicit page sync commits only that page to the edit branch.
        explicit = client4.post(
            "/api/wiki/page/sync",
            json={"page_id": source_page_id, "commit_message": "Commit source notes"},
        )
        assert explicit.status_code == 200, explicit.text
        explicit_payload = explicit.json()
        assert explicit_payload["status"] == "committed"
        assert explicit_payload["published"] is False
        assert explicit_payload["branch"] == branch4
        committed_files = run_git(
            root4, "show", "--name-only", "--format=", "HEAD"
        ).splitlines()
        assert committed_files == [f"data/wiki/sources/{env4['source_id']}.md"]

        # Merge the edit branch and publish from main.
        run_git(root4, "checkout", "main")
        run_git(root4, "merge", "--no-ff", branch4, "-m", "Merge wiki edits")
        merged4 = run_git(root4, "rev-parse", "HEAD").strip()
        published4 = client4.post(
            "/api/wiki/page/sync", json={"page_id": source_page_id}
        )
        assert published4.status_code == 200, published4.text
        assert published4.json()["status"] == "published"
        assert active_index_metadata(settings4)["wiki_revision"] == merged4
        assert note5 in _get_detail(client4, source_page_id)["body"]
    finally:
        backend4.close()


