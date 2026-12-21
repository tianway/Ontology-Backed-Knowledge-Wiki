"""LocalBackend、QA 集成、API 与 CLI 的真实存储集成测试。

查询测试使用的 LLM 是 ``integration_helpers.ScriptedLLM``：一个显式、
确定性的离线测试替身，会回显检索到的证据并引用所提供的证据 ID。
它不是真实语言模型，也不编造法律内容；生产环境中的回答需要配置 LLM 凭据。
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
    # 目录引用第一个导入的来源；第二个来源仍会由常规导入流水线
    # 编译为其独立的来源页面。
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

    # 首次上传会编译、仅提交生成内容并发布。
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

    # 对比查询（在同一快照上比较 Wiki 与向量基线）。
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

    # 在第二次上传提交并同步期间固定旧快照（模拟进行中的读取方）。
    # 在 Windows 上无法复制已打开的 graph.lbug，因此同步必须回退到
    # 隔离的完整重建；发布仍可完成，且被固定的读取方继续服务旧版本。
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
        # 旧版本目录保持完整，供进行中的/旧读取方使用。
        assert (settings.versions_path / version1["index_version"]).is_dir()
        # 被固定的读取方仍看到旧的活动的快照修订版本。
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

    # 新的查询会重新打开新发布的版本。
    answer2 = client.post("/api/query", json=query)
    assert answer2.status_code == 200, answer2.text
    body2 = answer2.json()
    assert body2["index_metadata"]["wiki_revision"] == head2
    assert body2["baseline"]["index_metadata"]["wiki_revision"] == head2

    # 重复上传完全相同的来源仍可发布且保持幂等。
    repeat = _upload(client, "reg1.txt", SOURCE_TEXT, "First Regulation")
    assert repeat.status_code == 200, repeat.text
    repeat_job = repeat.json()
    assert repeat_job["status"] == "indexed"
    assert repeat_job["index_status"] == "succeeded"
    head_after_repeat = run_git(root, "rev-parse", "HEAD").strip()
    active_after_repeat = active_index_metadata(settings)
    assert active_after_repeat["wiki_revision"] == head_after_repeat
    assert (settings.versions_path / active_after_repeat["index_version"]).is_dir()

    # 重复上传后再次查询仍然正常。
    answer3 = client.post("/api/query", json=query)
    assert answer3.status_code == 200, answer3.text
    assert answer3.json()["index_metadata"]["wiki_revision"] == head_after_repeat

    # 目录与已导入的来源仍是唯一被提交的内容；上传不会虚构或提交
    # 任何用户编辑。
    tracked = run_git(root, "ls-files", "data/sources").splitlines()
    assert any(sid in p for p in tracked)
    assert any(sid2 in p for p in tracked)


def test_local_backend_snapshot_selection_reads_pointer_once(tmp_path, monkeypatch):
    """在两个已发布版本之间切换时，绝不能混用元数据与文件。"""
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

    # 模拟并发发布者替换 active.json：每次读取指针都会在两个合法的
    # 发布快照之间交替。正确的选择逻辑对每个快照只读取一次指针，
    # 因此看到的元数据与目录来自同一版本。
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

    # 通过 API 将主分支覆盖为 review-draft 必须被拒绝，返回明确的 422，
    # 且不发布、不更改指针。
    blocked_override = client.post(
        "/api/sync/run",
        json={"revision": unmerged_sha, "main_branch": "review-draft", "rebuild": True},
    )
    assert blocked_override.status_code == 422, blocked_override.text
    assert blocked_override.json()["error_code"] == "MAIN_BRANCH_OVERRIDE_NOT_ALLOWED"
    assert _pointer_snapshot(settings) == pointer_before
    assert active_index_metadata(settings)["wiki_revision"] == initial_sha

    # 未指定覆盖时，未合并的修订版本会被以 409 拒绝。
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

    # 无论通过哪个入口，allow_unmerged=True 都不能绕过发布限制。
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

    # CLI 在 sync 与 rebuild 上的 --main-branch 覆盖同样会被阻止。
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

    # 不带覆盖参数的 CLI 会拒绝未合并的修订版本。
    code = backend_cli.main(
        ["sync", "--repo-root", str(root), "--revision", unmerged_sha],
        env=cli_env,
    )
    error = json.loads(capsys.readouterr().err)
    assert code == 1
    assert error["error_code"] == "REVISION_NOT_MERGED"
    assert _pointer_snapshot(settings) == pointer_before

    # 设置 OKW_ALLOW_UNMERGED=true 的 CLI 仍无法发布未合并的内容。
    code = backend_cli.main(
        ["sync", "--repo-root", str(root), "--revision", unmerged_sha],
        env={**cli_env, "OKW_ALLOW_UNMERGED": "true"},
    )
    error = json.loads(capsys.readouterr().err)
    assert code == 1
    assert error["error_code"] == "REVISION_NOT_MERGED"
    assert _pointer_snapshot(settings) == pointer_before
    assert active_index_metadata(settings)["wiki_revision"] == initial_sha

    # 被阻止的尝试不会更改分支。
    assert run_git(root, "branch", "--show-current").strip() == "review-draft"

    # 真正合并后，同一修订版本可以正常发布。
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

    # 纯原始来源向量检索不得触及词法评分或 Wiki 分块。
    # 故意破坏 _lexical_score 以证明它从未被调用。
    calls = {"lexical": 0}

    def fail_lexical(*args, **kwargs):
        calls["lexical"] += 1
        raise AssertionError("向量基线不得使用词法评分")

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

    # 固定视图暴露同一方法并返回完全相同的排序。
    with backend_obj.pin() as pinned:
        assert isinstance(pinned, PinnedBackend)
        pinned_results = pinned.search_source_chunks_vector(query, top_k=5)
        assert calls["lexical"] == 0
    assert [r["chunk_id"] for r in pinned_results] == [r["chunk_id"] for r in results]

    # LocalBackend 也从同一快照提供原始来源语料。
    assert backend_obj.get_source_text(env["source_id"])
    assert "15 working days" in (backend_obj.get_source_text(env["source_id"]) or "")
    assert any(s.get("source_id") == env["source_id"] for s in backend_obj.list_sources())

    # 对于同一活动快照和查询嵌入，排序结果与原始 LanceDB source_chunks
    # 余弦搜索的排序一致（不进行关键词重排）。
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

    # 禁用词法评分后，Wiki 查询 API 仍可调用，且来源向量检索
    # 绝不会混入 Wiki 分块 ID。
    backend_obj.close()
    monkeypatch.undo()

    # QA 集成通过环境变量解析同一个已配置的活动快照。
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

    # 在分支上编辑已编译的断言，合并到 main，并同步合并后的修订版本。
    # 原始来源文本仍写 15 天；已编译的 Wiki 断言写 30 天。Wiki 回答与
    # 向量基线读取同一固定快照，但结果不同，因为只有 Wiki 投影携带了该编辑。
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
    # 用户编辑保持未提交状态，从未被包含在导入提交中。
    assert notes.read_text(encoding="utf-8") == "uncommitted user edit\n"
    assert "user-notes.txt" in run_git(root, "status", "--porcelain")
    assert run_git(root, "ls-files", "user-notes.txt") == ""

    # 生成路径下预先存在的未提交内容会跳过自动提交/同步，
    # 并保持活动指针不变。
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
    assert any("跳过" in w for w in blocked_job.get("warnings", []))
    assert _pointer_snapshot(settings) == pointer_before
    assert run_git(root, "rev-parse", "HEAD").strip() == head_before

    # 无效上传与格式错误的查询请求体返回结构化信封。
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

    # 解析失败会被记录且不发布；重试会增加尝试次数，同时保持
    # 失败状态可见且可重试。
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
        # 模拟来自活跃 LocalBackend 读取方的 Windows WinError 32/33。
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
        # 旧的被固定读取方仍可针对旧版本正常工作。
        assert old_pinned.index_metadata()["wiki_revision"] == initial_sha
        old_hits = old_pinned.search_wiki_pages("Licensing Application", top_k=3)
        assert old_hits
        # 旧版本目录仍原样保留在磁盘上。
        assert (settings.versions_path / old_version).is_dir()

    monkeypatch.setattr(shutil, "copytree", original_copytree)
    moved.append(next_sha)
    # 新的查询会打开带有更新断言的重新构建版本。
    backend_obj.close()
    with LocalBackend(settings) as fresh:
        assert fresh.index_metadata()["wiki_revision"] == next_sha
        pages = fresh.search_wiki_pages("Licensing Application", top_k=3)
        concept = next(
            p for p in pages if p["page_id"] == "concepts/licensing-application"
        )
        assert "30 working days" in concept["claims"][0]["text"]
