"""Wiki 页面列表/详情 REST API 的回归测试。

仅使用临时 Git 仓库和合成夹具，搭配真实的 LocalBackend / 活动快照栈；
不会读取或修改任何生产索引。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from okw_backend_test_helpers import init_git_repo, make_settings
from integration_helpers import (
    SOURCE2_TEXT,
    ScriptedLLM,
    git_commit_all,
    prepare_synced_repo,
)
from backend import sync as sync_module
from backend.api import create_app
from backend.backend import (
    LocalBackend,
    WIKI_PAGE_LIST_MAX_LIMIT,
    normalize_wiki_page_type_filter,
    wiki_page_detail_from_record,
    wiki_page_summary_from_record,
)
from backend.compiler import WikiCompiler
from backend.errors import ValidationFailure
from backend.sources import SourceService
from backend.sync import SyncManager, active_index_metadata

ZH_SOURCE_TEXT = (
    "测试行政许可条例\n\n"
    "第一条 申请人申请行政许可，应当提交申请书和身份证明材料。\n\n"
    "第二条 许可机关应当自受理之日起二十日内作出行政许可决定。\n\n"
    "第三条 被许可人应当按照许可范围从事活动。\n"
).encode("utf-8")

LIST_ITEM_KEYS = {"page_id", "title", "page_type", "path", "summary"}
DETAIL_KEYS = {
    "page_id",
    "title",
    "page_type",
    "path",
    "frontmatter",
    "body",
    "wikilinks",
    "claims",
    "index_version",
    "wiki_revision",
}


def _injected_client(settings):
    backend = LocalBackend(settings)
    app = create_app(settings, backend=backend, llm_client=ScriptedLLM())
    assert app.state.backend is backend
    return backend, TestClient(app)


def _prepare_chinese_repo(tmp_path: Path):
    root = tmp_path / "zh-repo"
    root.mkdir()
    init_git_repo(root)
    settings = make_settings(
        root, auto_commit=False, auto_sync=False, embedding_provider="local_hash"
    )
    service = SourceService(settings)
    job = service.import_upload(
        "zh-reg.txt",
        ZH_SOURCE_TEXT,
        {
            "title": "测试行政许可条例",
            "validity_status": "effective",
            "jurisdiction": "national",
        },
    )
    WikiCompiler(settings).compile()
    sha = git_commit_all(root, "chinese source")
    sync_result = SyncManager(settings).sync(revision=sha)
    assert sync_result.sync["status"] == "succeeded"
    return root, settings, job


def test_wiki_pages_default_listing_pagination_and_validation(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    env = prepare_synced_repo(root)
    settings = env["settings"]
    active = active_index_metadata(settings)
    backend, client = _injected_client(settings)
    try:
        direct = backend.list_wiki_pages(limit=WIKI_PAGE_LIST_MAX_LIMIT)
        expected_ids = [item["page_id"] for item in direct["items"]]
        assert len(expected_ids) == 3
        assert expected_ids == sorted(expected_ids)
        assert direct["total"] == 3
        assert direct["index_version"] == active["index_version"]
        assert direct["wiki_revision"] == env["commit"]

        # 默认列表：按 page_id 排序、精简摘要、快照元数据。
        default = client.get("/api/wiki/pages")
        assert default.status_code == 200, default.text
        body = default.json()
        assert set(body) == {"items", "total", "index_version", "wiki_revision"}
        assert body["total"] == 3
        assert body["index_version"] == active["index_version"]
        assert body["wiki_revision"] == env["commit"]
        assert [item["page_id"] for item in body["items"]] == expected_ids
        assert body["items"] == direct["items"]
        for item in body["items"]:
            assert LIST_ITEM_KEYS.issubset(item)
            assert not {"body", "frontmatter", "claims", "wikilinks"} & set(item)
            assert item["page_type"] in {"source", "concept", "procedure", "scenario"}
            assert len(item["summary"]) <= 300
        source_item = next(i for i in body["items"] if i["page_type"] == "source")
        assert source_item["source_id"] == env["source_id"]

        # 稳定的 limit/offset 分页会保留未过滤的总数。
        page1 = client.get("/api/wiki/pages", params={"limit": 1}).json()
        assert page1["total"] == 3
        assert [i["page_id"] for i in page1["items"]] == expected_ids[:1]
        page2 = client.get(
            "/api/wiki/pages", params={"limit": 1, "offset": 1}
        ).json()
        assert page2["total"] == 3
        assert [i["page_id"] for i in page2["items"]] == expected_ids[1:2]
        page3 = client.get(
            "/api/wiki/pages", params={"limit": 1, "offset": 2}
        ).json()
        assert page3["total"] == 3
        assert [i["page_id"] for i in page3["items"]] == expected_ids[2:3]
        beyond = client.get(
            "/api/wiki/pages", params={"limit": 50, "offset": 99}
        ).json()
        assert beyond["total"] == 3
        assert beyond["items"] == []

        # 仅含空白的查询视为空查询，绝不会伪造搜索结果。
        blank = client.get("/api/wiki/pages", params={"query": "   "}).json()
        assert [i["page_id"] for i in blank["items"]] == expected_ids
        assert blank["total"] == 3

        # limit/offset 校验使用标准的校验错误信封。
        for bad_limit in (0, -1, WIKI_PAGE_LIST_MAX_LIMIT + 1, "not-an-int"):
            response = client.get("/api/wiki/pages", params={"limit": bad_limit})
            assert response.status_code == 422, (bad_limit, response.text)
            payload = response.json()
            assert payload["error_code"] == "VALIDATION_FAILED"
            assert payload["field"] == "query.limit"
        bad_offset = client.get("/api/wiki/pages", params={"offset": -1})
        assert bad_offset.status_code == 422
        assert bad_offset.json()["error_code"] == "VALIDATION_FAILED"
        assert bad_offset.json()["field"] == "query.offset"

        # 快照层的 limit 校验与 API 约定保持一致。
        with pytest.raises(ValidationFailure):
            backend.list_wiki_pages(limit=0)
        with pytest.raises(ValidationFailure):
            backend.list_wiki_pages(limit=WIKI_PAGE_LIST_MAX_LIMIT + 1)
    finally:
        backend.close()


def test_wiki_pages_page_type_filter_and_search(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    env = prepare_synced_repo(root)
    settings = env["settings"]
    backend, client = _injected_client(settings)
    try:
        concept = client.get("/api/wiki/pages", params={"page_type": "concept"})
        assert concept.status_code == 200, concept.text
        concept_body = concept.json()
        assert concept_body["total"] == 1
        assert [i["page_id"] for i in concept_body["items"]] == [
            "concepts/licensing-application"
        ]
        assert concept_body["items"][0]["page_type"] == "concept"
        assert concept_body["items"][0]["summary"]
        assert concept_body["items"][0]["source_id"] == env["source_id"]

        # page_type 过滤不区分大小写且容忍空白。
        source = client.get("/api/wiki/pages", params={"page_type": " SOURCE "})
        assert source.status_code == 200, source.text
        assert source.json()["total"] == 1
        assert source.json()["items"][0]["source_id"] == env["source_id"]

        procedure = client.get("/api/wiki/pages", params={"page_type": "procedure"})
        assert procedure.json()["total"] == 1
        assert [i["page_id"] for i in procedure.json()["items"]] == [
            "procedures/licensing-procedure"
        ]

        # 未知/无效的 page_type 会被校验拒绝。
        bad_type = client.get("/api/wiki/pages", params={"page_type": "bogus"})
        assert bad_type.status_code == 422
        assert bad_type.json()["error_code"] == "VALIDATION_FAILED"
        assert bad_type.json()["field"] == "page_type"

        # 非空查询会在活动快照中搜索（按相关度排序、精简条目）。
        searched = client.get(
            "/api/wiki/pages",
            params={"query": "Licensing Application", "limit": WIKI_PAGE_LIST_MAX_LIMIT},
        )
        assert searched.status_code == 200, searched.text
        searched_body = searched.json()
        assert searched_body["total"] >= 1
        assert searched_body["index_version"] == active_index_metadata(settings)["index_version"]
        assert searched_body["items"][0]["page_id"] == "concepts/licensing-application"
        assert len(searched_body["items"]) == searched_body["total"]
        for item in searched_body["items"]:
            assert LIST_ITEM_KEYS.issubset(item)
            assert "body" not in item

        # 搜索 + 严格的 page_type 过滤。
        filtered = client.get(
            "/api/wiki/pages",
            params={
                "query": "Licensing Application",
                "page_type": "procedure",
                "limit": WIKI_PAGE_LIST_MAX_LIMIT,
            },
        )
        assert filtered.status_code == 200, filtered.text
        filtered_body = filtered.json()
        assert filtered_body["total"] == 1
        assert [i["page_id"] for i in filtered_body["items"]] == [
            "procedures/licensing-procedure"
        ]
        assert all(i["page_type"] == "procedure" for i in filtered_body["items"])

        # 搜索结果分页：total 是完整匹配数。
        limited = client.get(
            "/api/wiki/pages", params={"query": "Licensing Application", "limit": 1}
        ).json()
        assert limited["total"] == searched_body["total"]
        assert [i["page_id"] for i in limited["items"]] == [
            searched_body["items"][0]["page_id"]
        ]
        if searched_body["total"] > 1:
            offset = client.get(
                "/api/wiki/pages",
                params={"query": "Licensing Application", "limit": 1, "offset": 1},
            ).json()
            assert [i["page_id"] for i in offset["items"]] == [
                searched_body["items"][1]["page_id"]
            ]

        # LocalBackend 暴露相同的稳定列表/搜索结果。
        direct = backend.list_wiki_pages(
            "Licensing Application", page_type="procedure", limit=50
        )
        assert direct["items"] == filtered_body["items"]
        assert direct["total"] == filtered_body["total"]
        assert direct["index_version"] == filtered_body["index_version"]
        assert direct["wiki_revision"] == filtered_body["wiki_revision"]
    finally:
        backend.close()


def test_wiki_page_detail_chinese_body_and_page_identities(tmp_path):
    root, settings, job = _prepare_chinese_repo(tmp_path)
    active = active_index_metadata(settings)
    sid = job.source_id
    page_id = f"sources/{sid}"
    backend, client = _injected_client(settings)
    try:
        response = client.get("/api/wiki/page", params={"page_id": page_id})
        assert response.status_code == 200, response.text
        detail = response.json()
        assert set(detail) == DETAIL_KEYS
        assert detail["page_id"] == page_id
        assert detail["title"] == "测试行政许可条例"
        assert detail["page_type"] == "source"
        assert detail["path"] == f"{page_id}.md"
        assert detail["frontmatter"]["source_id"] == sid
        assert detail["frontmatter"]["title"] == "测试行政许可条例"
        assert "申请人申请行政许可，应当提交申请书和身份证明材料" in detail["body"]
        assert "许可机关应当自受理之日起二十日内作出行政许可决定" in detail["body"]
        assert isinstance(detail["wikilinks"], list)
        assert isinstance(detail["claims"], list) and detail["claims"]
        assert any(
            "申请人申请行政许可" in str(claim.get("text") or "")
            for claim in detail["claims"]
            if isinstance(claim, dict)
        )
        assert detail["index_version"] == active["index_version"]
        assert detail["wiki_revision"] == active["wiki_revision"]

        # 规范的 page_id、路径、来源 ID、标题以及带 wiki 前缀的路径
        # 都会解析到同一个快照页面。
        for identity in (
            f"sources/{sid}.md",
            sid,
            "测试行政许可条例",
            f"wiki/sources/{sid}.md",
            f"data/wiki/sources/{sid}",
        ):
            resolved = client.get("/api/wiki/page", params={"page_id": identity})
            assert resolved.status_code == 200, (identity, resolved.text)
            assert resolved.json()["page_id"] == page_id
            assert resolved.json()["body"] == detail["body"]
            assert resolved.json()["wiki_revision"] == detail["wiki_revision"]

        # LocalBackend 详情与 API 响应载荷一致。
        assert backend.get_wiki_page_detail(page_id) == detail
        legacy = backend.get_wiki_page("测试行政许可条例")
        assert legacy is not None and legacy["page_id"] == page_id
        listed = backend.list_wiki_pages()
        assert listed["total"] == 1
        assert listed["items"][0]["page_id"] == page_id
        assert listed["items"][0]["title"] == "测试行政许可条例"
        assert listed["items"][0]["source_id"] == sid
        assert "body" not in listed["items"][0]

        # 未知页面和任意文件系统路径会返回标准的 404。
        repo_file = root / "data" / "manifests" / "import_manifest.md"
        assert repo_file.is_file()
        for unknown in (
            "sources/src_doesnotexist",
            "../README.md",
            "../../etc/passwd",
            str(repo_file),
            "data/manifests/import_manifest.md",
        ):
            missing = client.get("/api/wiki/page", params={"page_id": unknown})
            assert missing.status_code == 404, (unknown, missing.text)
            error = missing.json()
            assert error["error_code"] == "NOT_FOUND"
            assert error["stage"] == "wiki"
            assert error["field"] == "page_id"
            assert error["detail"]
            assert set(error) <= {"detail", "error_code", "stage", "field", "file", "details"}

        # 缺失/空白的 page_id 属于校验失败，而不是读取文件系统。
        for params in ({}, {"page_id": ""}, {"page_id": "   "}):
            invalid = client.get("/api/wiki/page", params=params)
            assert invalid.status_code == 422
            assert invalid.json()["error_code"] == "VALIDATION_FAILED"
            assert invalid.json()["field"] == "page_id"
    finally:
        backend.close()


def test_wiki_routes_return_no_active_index_error_without_pointer(tmp_path):
    root = tmp_path / "empty"
    root.mkdir()
    settings = make_settings(root)
    backend, client = _injected_client(settings)
    try:
        for response in (
            client.get("/api/wiki/pages"),
            client.get("/api/wiki/page", params={"page_id": "sources/src_missing"}),
        ):
            assert response.status_code == 404
            payload = response.json()
            assert payload["error_code"] == "NO_ACTIVE_INDEX"
            assert payload["detail"]
        # 参数校验仍会在访问索引之前进行。
        invalid = client.get("/api/wiki/pages", params={"limit": 0})
        assert invalid.status_code == 422
    finally:
        backend.close()


def test_wiki_page_summary_and_filter_helpers_are_defensive():
    assert normalize_wiki_page_type_filter(None) is None
    assert normalize_wiki_page_type_filter("  ") is None
    assert normalize_wiki_page_type_filter(" CONCEPT ") == "concept"
    with pytest.raises(ValidationFailure):
        normalize_wiki_page_type_filter(["concept"])  # 非字符串类型

    malformed = {
        "page_id": "sources/src_bad",
        "title": None,
        "page_type": ["source"],
        "path": None,
        "summary": None,
        "frontmatter": "not-a-dict",
        "body": 42,
        "wikilinks": "not-a-list",
        "claims": "not-a-list",
        "validity": {"status": ["effective"]},
        "id": None,
    }
    item = wiki_page_summary_from_record(malformed, fallback_page_id="sources/src_bad")
    assert item["page_id"] == "sources/src_bad"
    assert item["page_type"] == ""
    assert item["path"] == ""
    assert item["summary"] == ""
    assert "source_id" not in item
    assert "body" not in item

    detail = wiki_page_detail_from_record(malformed, {"index_version": 7}, fallback_page_id="x")
    assert detail["frontmatter"] == {}
    assert detail["body"] == ""
    assert detail["wikilinks"] == []
    assert detail["claims"] == []
    assert detail["index_version"] == "7"
    assert detail["wiki_revision"] is None


def test_wiki_pages_and_detail_consistent_across_concurrent_index_switch(
    tmp_path, monkeypatch
):
    root = tmp_path / "repo"
    root.mkdir()
    env = prepare_synced_repo(root)
    settings = env["settings"]
    manager: SyncManager = env["manager"]
    old_sha = env["commit"]
    old_pointer = json.loads(
        settings.active_pointer_path.read_text(encoding="utf-8")
    )
    old_version = old_pointer["index_version"]

    # 发布第二个版本，额外增加一个来源页面。
    service = SourceService(settings)
    job2 = service.import_upload(
        "reg2.txt",
        SOURCE2_TEXT,
        {
            "title": "Second Test Procedure Regulation",
            "validity_status": "effective",
            "jurisdiction": "national",
        },
    )
    WikiCompiler(settings).compile()
    new_sha = git_commit_all(root, "second source")
    result = manager.sync(revision=new_sha)
    assert result.sync["status"] == "succeeded"
    new_pointer = json.loads(
        settings.active_pointer_path.read_text(encoding="utf-8")
    )
    new_version = new_pointer["index_version"]
    assert new_version != old_version
    assert new_pointer["wiki_revision"] == new_sha

    sid2_page = f"sources/{job2.source_id}"
    pointers = [old_pointer, new_pointer]
    state = {"start": 0, "calls": 0}

    def alternating_pointer(_settings):
        pointer = pointers[(state["start"] + state["calls"]) % 2]
        state["calls"] += 1
        return dict(pointer)

    monkeypatch.setattr(sync_module, "_active_pointer", alternating_pointer)
    backend, client = _injected_client(settings)
    try:
        expected_totals = {old_version: 3, new_version: 4}
        expected_revs = {old_version: old_sha, new_version: new_sha}
        for start in (0, 1):
            state["start"] = start
            state["calls"] = 0
            listing = client.get("/api/wiki/pages", params={"limit": 500})
            assert listing.status_code == 200, listing.text
            # 每个请求只读取一次指针：元数据与页面来自
            # 同一个固定快照，绝不会混合两个版本。
            assert state["calls"] == 1
            body = listing.json()
            version = body["index_version"]
            assert version in expected_totals
            assert body["wiki_revision"] == expected_revs[version]
            assert body["total"] == expected_totals[version]
            page_ids = [item["page_id"] for item in body["items"]]
            assert len(page_ids) == expected_totals[version]
            assert page_ids == sorted(page_ids)
            if version == old_version:
                assert sid2_page not in page_ids
            else:
                assert sid2_page in page_ids

            # 详情端点遵循同样的单次读取活动修订版本原则：
            # 第二个来源页面要么存在并带有新元数据，要么
            # 不存在并返回 404，绝不会与不匹配的元数据一起返回。
            state["calls"] = 0
            detail = client.get("/api/wiki/page", params={"page_id": sid2_page})
            assert state["calls"] == 1
            if version == new_version:
                assert detail.status_code == 200, detail.text
                detail_body = detail.json()
                assert detail_body["page_id"] == sid2_page
                assert detail_body["index_version"] == new_version
                assert detail_body["wiki_revision"] == new_sha
                assert "Second Test Procedure Regulation" in detail_body["body"]
            else:
                assert detail.status_code == 404
                assert detail.json()["error_code"] == "NOT_FOUND"

        # 固定快照会让列表与详情保持在同一个修订版本上。
        state["start"] = 0
        with backend.pin() as pinned:
            pinned_list = pinned.list_wiki_pages(limit=500)
            pinned_detail = pinned.get_wiki_page_detail(sid2_page)
            assert pinned_list["index_version"] == pinned_detail["index_version"]
            assert pinned_list["wiki_revision"] == pinned_detail["wiki_revision"]
            assert pinned_detail["wiki_revision"] in {old_sha, new_sha}
    finally:
        backend.close()
