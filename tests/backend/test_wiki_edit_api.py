"""Wiki 页面编辑与定向提交/同步 API 的回归测试。

每个测试都使用临时 Git 仓库、临时 LadybugDB/LanceDB 索引和合成夹具数据；
真实的活动索引与 Wiki 目录树绝不会被触碰。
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
    "<!-- 在此填写人工备注；okw:generated 块之外的文本会在重新编译时保留。 -->"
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


def _add_remote(root: Path) -> None:
    """为临时仓库配置远端，以启用分支/PR 编辑流程。"""
    run_git(root, "remote", "add", "origin", "https://example.invalid/okw.git")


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
        assert any("尚未提交或发布" in w for w in payload["warnings"])
        assert payload["commit"] is None
        assert payload["sync"] is None

        # 文件内容：原始 frontmatter 块保持不变，人工备注位于正文中，
        # 生成块按原样保留，断言完好无损。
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

        # 未提交，活动索引/指针未被触碰；活动 GET 仍返回旧内容。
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
    _add_remote(root)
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
        # main 分支未被改动；只有编辑分支携带该提交。
        assert run_git(root, "rev-parse", "main").strip() == env["commit"]
        assert run_git(root, "log", "-1", "--format=%s").strip() == "Edit licensing concept notes"
        assert "data/wiki/concepts/licensing-application.md" not in run_git(
            root, "status", "--porcelain"
        )

        # 在分支合并到 main 之前，活动索引保持不变。
        active = active_index_metadata(settings)
        assert active["wiki_revision"] == env["commit"]
        assert _get_detail(client, CONCEPT_ID)["wiki_revision"] == env["commit"]
        assert note not in _get_detail(client, CONCEPT_ID)["body"]

        # 从未合并的分支发布会被拒绝。
        unmerged = client.post(
            "/api/wiki/page/sync",
            json={"page_id": CONCEPT_ID, "commit_message": "Publish unmerged"},
        )
        assert unmerged.status_code == 409, unmerged.text
        assert unmerged.json()["error_code"] == "WIKI_EDIT_MERGE_REQUIRED"
        assert active_index_metadata(settings)["wiki_revision"] == env["commit"]

        # 将该分支合并到 main（即 PR 步骤），然后从 main 发布。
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
    _add_remote(root)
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

        # 在 main 上显式同步页面会提交到一个新的编辑分支，绝不会直接提交到 main。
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

        # 通过 PR 步骤合并，然后从 main 发布。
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

        # 第二次保存 + 路径风格的同步路由会提交到另一个编辑分支。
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

        # 未知的活动页面 / 非 Wiki 仓库文件 -> 404。
        for unknown in (
            "sources/src_doesnotexist",
            "data/manifests/import_manifest.md",
        ):
            response = _put(client, {"page_id": unknown, "body": "# nope"})
            assert response.status_code == 404, (unknown, response.text)
            assert response.json()["error_code"] == "NOT_FOUND"

        # 路径遍历 / 绝对路径 / 空白 ID -> 422 校验失败。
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

        # 空正文 / 非字符串 / 夹带 frontmatter 的正文 -> 422 body 字段错误。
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

        # 对 frontmatter 的编辑会被拒绝，而不是被静默忽略。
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

        # 在编译器生成块内部进行编辑会被拒绝。
        tampered_block_body = detail["body"].replace(
            "## 条款",
            "## 条款\n\nManual injection into generated block.",
            1,
        )
        response = _put(client, {"page_id": page_id, "body": tampered_block_body})
        assert response.status_code == 422, response.text
        error = response.json()
        assert error["error_code"] == "VALIDATION_FAILED"
        assert error["field"] == "body"
        assert "protected_blocks" in error["details"]

        # 删除结束标记会构成格式错误的 Markdown / 生成标记。
        missing_marker = detail["body"].replace(
            "<!-- okw:generated:end:related -->", "", 1
        )
        response = _put(client, {"page_id": page_id, "body": missing_marker})
        assert response.status_code == 422, response.text
        assert response.json()["field"] == "body"

        # 添加未知的生成块同样会被拒绝。
        injected_block = detail["body"].replace(
            "## 备注",
            "<!-- okw:generated:start:notes -->\nX\n<!-- okw:generated:end:notes -->\n\n## 备注",
            1,
        )
        response = _put(client, {"page_id": page_id, "body": injected_block})
        assert response.status_code == 422, response.text

        # 失效的 Wikilink 会违反与编译时相同的 validate_wiki 约定。
        broken_link = _body_with_note(detail, "See [[does/not/exist]] for details.")
        response = _put(client, {"page_id": page_id, "body": broken_link})
        assert response.status_code == 422, response.text
        error = response.json()
        assert error["error_code"] == "WIKI_VALIDATION_FAILED"
        assert any(
            "Wikilink" in str(issue.get("message"))
            for issue in error["details"]["issues"]
        )

        # expected_sha256 不匹配会返回 409 冲突。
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

        # 以上操作均未修改文件、HEAD 或活动指针。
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

        # 输入未变的增量编译会保持已编辑页面原样。
        result = WikiCompiler(settings).compile()
        assert f"{CONCEPT_ID}.md" in result.unchanged
        assert note in page_file.read_text(encoding="utf-8")

        # 强制编译会重新生成编译器拥有的块，但保留人工文本。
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

        # 两个页面都包含来自各自某个写入者的完整、有效编辑。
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
    _add_remote(root)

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

        # 将编辑分支合并到 main，然后从 main 发布。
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

        # 活动指针/索引未被触碰，旧索引仍提供旧内容。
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

    # 合并后的修订版本可通过常规同步路由 / 重试发布。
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
    _add_remote(root)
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

        # 形似选项的提交消息会作为 -m 的值传入，绝不会被当作选项。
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

        # 校验错误绝不会回显包含密钥的正文内容。
        secret_body = _body_with_note(detail2, f"broken [[x]] {secret_rerank}")
        bad = _put(client, {"page_id": CONCEPT_ID, "body": secret_body})
        assert bad.status_code == 422
        assert secret_rerank not in bad.text
    finally:
        backend.close()

    # 单元级的清理函数检查。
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
    # auto_commit 禁用：仅保存，从不提交/发布。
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
        assert any("auto_commit 已禁用" in w for w in payload["warnings"])
        assert run_git(env["root"], "rev-parse", "HEAD").strip() == env["commit"]
    finally:
        backend.close()

    # auto_sync 禁用：仍会提交到编辑分支（绝不直接提交到
    # main），并且在合并之前不会发布。
    env2, backend2, app2, client2 = _make_env(
        tmp_path / "b",
        sync_enabled=False,
        extra={"auto_commit": True, "auto_sync": False},
    )
    _add_remote(env2["root"])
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

    # 特性分支：提交发生在该分支上，在分支合并到 main 之前
    # 发布会被拒绝；合并后由常规同步路由
    # 完成发布。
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
        assert payload["pull_request_required"] is False
        feature_rev = payload["commit"]["revision"]
        assert feature_rev != env3["commit"]
        assert any("合并到主分支" in w for w in payload["warnings"])
        assert active_index_metadata(env3["settings"])["wiki_revision"] == env3["commit"]
        assert run_git(root3, "rev-parse", "HEAD").strip() == feature_rev
        assert note3 not in _get_detail(client3, CONCEPT_ID)["body"]

        # 干净的特性分支尚未合并：发布会以 409 被拒绝。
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

    # 无关的脏文件绝不会被卷入页面提交；被编辑页面上已有的
    # 编辑会受到保护；在 main 上的编辑会转到分支。
    env4, backend4, app4, client4 = _make_env(tmp_path / "d", sync_enabled=True)
    root4 = env4["root"]
    settings4 = env4["settings"]
    _add_remote(root4)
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

        # 被编辑页面本身已有的修改会阻止自动提交。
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
            "已存在的未提交编辑" in w
            for w in dirty_payload["warnings"]
        )
        assert run_git(root4, "rev-parse", "HEAD").strip() == head_before
        assert active_index_metadata(settings4)["wiki_revision"] == active_before

        # 显式页面同步只会将该页面提交到编辑分支。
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

        # 合并编辑分支并从 main 发布。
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




def test_put_sync_true_without_remote_commits_directly_to_main_and_publishes(tmp_path):
    env, backend, app, client = _make_env(tmp_path, sync_enabled=True)
    settings = env["settings"]
    root = env["root"]
    try:
        detail = _get_detail(client, CONCEPT_ID)
        note = "No remote: commit directly to main and publish."
        response = _put(
            client,
            {
                "page_id": CONCEPT_ID,
                "body": _body_with_note(detail, note),
                "sync": True,
                "commit_message": "Direct main note",
            },
        )
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["status"] == "published"
        assert payload["published"] is True
        assert payload["changed"] is True
        assert payload["branch"] == "main"
        assert payload["pull_request_required"] is False
        assert payload["commit"]["committed"] is True
        assert payload["commit"]["branch"] == "main"
        revision = payload["commit"]["revision"]
        assert revision != env["commit"]
        assert payload["sync"]["status"] == "succeeded"
        assert payload["sync"]["target_revision"] == revision
        assert payload["wiki_revision"] == revision
        assert payload["working_tree_revision"] == revision
        assert any("未检测到 Git 远端" in w for w in payload["warnings"])
        assert not any("pull request" in w.lower() for w in payload["warnings"])
        assert run_git(root, "rev-parse", "--abbrev-ref", "HEAD").strip() == "main"
        assert run_git(root, "rev-parse", "HEAD").strip() == revision
        assert run_git(root, "log", "-1", "--format=%s").strip() == "Direct main note"
        assert run_git(root, "branch", "--list", "wiki-edit/*").strip() == ""
        active = active_index_metadata(settings)
        assert active["wiki_revision"] == revision
        updated = _get_detail(client, CONCEPT_ID)
        assert updated["wiki_revision"] == revision
        assert note in updated["body"]
    finally:
        backend.close()


def test_save_then_publish_without_remote_commits_directly_to_main(tmp_path):
    env, backend, app, client = _make_env(tmp_path, sync_enabled=True)
    settings = env["settings"]
    try:
        detail = _get_detail(client, CONCEPT_ID)
        note = "No remote two-step: save then publish."
        saved = _put(
            client,
            {"page_id": CONCEPT_ID, "body": _body_with_note(detail, note)},
        )
        assert saved.status_code == 200, saved.text
        assert saved.json()["status"] == "saved"
        assert saved.json()["published"] is False
        assert active_index_metadata(settings)["wiki_revision"] == env["commit"]

        published = client.post(
            "/api/wiki/page/sync",
            json={"page_id": CONCEPT_ID, "commit_message": "Publish direct main note"},
        )
        assert published.status_code == 200, published.text
        payload = published.json()
        assert payload["status"] == "published"
        assert payload["published"] is True
        assert payload["branch"] == "main"
        assert payload["pull_request_required"] is False
        assert payload["commit"]["committed"] is True
        revision = payload["commit"]["revision"]
        assert payload["wiki_revision"] == revision
        assert payload["sync"]["status"] == "succeeded"
        assert active_index_metadata(settings)["wiki_revision"] == revision
        assert note in _get_detail(client, CONCEPT_ID)["body"]
    finally:
        backend.close()


def test_auto_sync_disabled_without_remote_commits_to_main_without_publishing(tmp_path):
    env, backend, app, client = _make_env(
        tmp_path,
        sync_enabled=False,
        extra={"auto_commit": True, "auto_sync": False},
    )
    settings = env["settings"]
    root = env["root"]
    try:
        detail = _get_detail(client, CONCEPT_ID)
        response = _put(
            client,
            {
                "page_id": CONCEPT_ID,
                "body": _body_with_note(detail, "auto_sync disabled direct main note"),
                "sync": True,
            },
        )
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["status"] == "committed"
        assert payload["published"] is False
        assert payload["branch"] == "main"
        assert payload["pull_request_required"] is False
        assert payload["commit"]["committed"] is True
        assert any("auto_sync 已禁用" in w for w in payload["warnings"])
        revision = payload["commit"]["revision"]
        assert revision != env["commit"]
        assert run_git(root, "rev-parse", "--abbrev-ref", "HEAD").strip() == "main"
        assert run_git(root, "rev-parse", "HEAD").strip() == revision
        assert active_index_metadata(settings)["wiki_revision"] == env["commit"]
    finally:
        backend.close()
