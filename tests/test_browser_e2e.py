"""真实浏览器到 API 的端到端验收测试。

使用临时 pgserver 数据库、独立对象目录、实际 uvicorn API + publication worker
和 Vite dev server，通过 Chromium 驱动完整工作台流程。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from uuid import uuid4

import pytest
from playwright.sync_api import expect, sync_playwright

pytestmark = pytest.mark.e2e

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = PROJECT_ROOT / "frontend"
SRC_DIR = PROJECT_ROOT / "src"

TOKEN = "e2e-owner-token"
ACCOUNT = "e2e-owner"
PASSWORD = "e2e-password"
KB1_NAME = "研发知识库"
KB2_NAME = "隔离验证库"
DOC_TITLE = "通用资料"
DOC_FILENAME = "guide.md"
DOC_QUOTE = "Alpha record contains value Q7"
QUESTION = "Alpha 项目使用什么记录？"

MARKDOWN = f"""# 资料

Item: R-1
code: W-1
qty: 5

Group: G-1
code: T-1

owns relation: G-1 owns R-1

补充说明：{DOC_QUOTE}，编号 A-100。
"""

ONTOLOGY = {
    "name": "通用资料本体",
    "types": [
        {
            "id": "item",
            "name": "Item",
            "properties": [
                {"id": "code", "name": "Code", "kind": "string", "required": True, "unique": True},
                {"id": "qty", "name": "Qty", "kind": "number", "minimum": 0, "maximum": 100, "default": 1},
            ],
        },
        {
            "id": "group",
            "name": "Group",
            "properties": [
                {"id": "code", "name": "Code", "kind": "string", "required": True, "unique": True},
            ],
        },
    ],
    "relations": [
        {
            "id": "owns",
            "name": "Owns",
            "source": "group",
            "target": "item",
            "cardinality": "one-many",
        }
    ],
}

AUTH_HEADERS = {"Authorization": f"Bearer {TOKEN}"}


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_http(url: str, timeout: float, label: str) -> None:
    deadline = time.time() + timeout
    last_error: Exception | None = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except Exception as exc:  # noqa: BLE001 - 启动轮询需要记录最后一次错误
            last_error = exc
        time.sleep(0.2)
    raise AssertionError(f"{label} 未在 {timeout}s 内就绪: {url}; last={last_error}")


class ManagedService:
    def __init__(
        self,
        name: str,
        command: list[str],
        cwd: Path,
        env: dict[str, str],
        log_path: Path,
    ) -> None:
        self.name = name
        self.command = command
        self.cwd = cwd
        self.env = env
        self.log_path = log_path
        self.proc: subprocess.Popen[bytes] | None = None
        self._log_handle = None

    def start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_handle = open(self.log_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            self.command,
            cwd=str(self.cwd),
            env=self.env,
            stdin=subprocess.DEVNULL,
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
        )

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None

    def read_log(self, limit: int = 4000) -> str:
        try:
            content = self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return "<log unavailable>"
        return content[-limit:]


class E2EStack:
    def __init__(self, base_url: str, api_base: str, services: list[ManagedService]) -> None:
        self.base_url = base_url
        self.api_base = api_base
        self.services = services

    def logs(self) -> str:
        return "\n".join(
            f"--- {service.name} ({service.log_path}) ---\n{service.read_log()}"
            for service in self.services
        )


@pytest.fixture
def e2e_stack(tmp_path):
    import pgserver

    pg_root = PROJECT_ROOT / ".runtime" / f"e2e_{uuid4().hex}"
    pg_root.parent.mkdir(parents=True, exist_ok=True)
    server = pgserver.get_server(pg_root, cleanup_mode="delete")
    database_url = server.get_uri()

    api_port = _free_port()
    web_port = _free_port()
    service_cwd = tmp_path / "service_cwd"
    service_cwd.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    for key in (
        "CHAT_MODEL",
        "CHAT_BASE_URL",
        "CHAT_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_API_KEY",
        "EMBED_MODEL",
        "EMBED_URL",
        "RERANK_MODEL",
        "RERANK_URL",
        "WIKI_BUCKET",
        "MODEL_URL",
        "MODEL_TOKEN",
    ):
        env.pop(key, None)
    existing_pythonpath = env.get("PYTHONPATH")
    env.update(
        {
            "PYTHONPATH": str(SRC_DIR) + (os.pathsep + existing_pythonpath if existing_pythonpath else ""),
            "DATABASE_URL": database_url,
            "WIKI_TOKENS": json.dumps({TOKEN: "e2e-owner"}),
            "WIKI_ACCOUNTS": json.dumps({ACCOUNT: {"password": PASSWORD, "token": TOKEN}}),
            "WIKI_QUERY_SUGGESTIONS": json.dumps([QUESTION, "还有哪些记录？"]),
            "API_HOST": "127.0.0.1",
            "API_PORT": str(api_port),
            "WORKER_POLL_SECONDS": "0.2",
            "WORKER_LEASE_SECONDS": "30",
            "PYTHONUNBUFFERED": "1",
        }
    )

    node = shutil.which("node") or "node"
    vite_bin = FRONTEND_DIR / "node_modules" / "vite" / "bin" / "vite.js"
    if not vite_bin.exists():
        server.cleanup()
        pytest.fail(f"缺少 Vite 可执行文件: {vite_bin}；请先执行 npm --prefix frontend ci")

    api = ManagedService(
        "api",
        [sys.executable, "-m", "backend"],
        service_cwd,
        env,
        tmp_path / "api.log",
    )
    worker = ManagedService(
        "worker",
        [sys.executable, "-m", "backend.worker"],
        service_cwd,
        env,
        tmp_path / "worker.log",
    )
    vite_env = env.copy()
    vite_env.pop("VITE_WIKI_TOKEN", None)
    vite_env["VITE_API_PROXY_TARGET"] = f"http://127.0.0.1:{api_port}"
    vite = ManagedService(
        "vite",
        [
            node,
            str(vite_bin),
            "--host",
            "127.0.0.1",
            "--port",
            str(web_port),
            "--strictPort",
        ],
        FRONTEND_DIR,
        vite_env,
        tmp_path / "vite.log",
    )

    services = [api, worker, vite]
    stack = E2EStack(f"http://127.0.0.1:{web_port}", f"http://127.0.0.1:{api_port}", services)
    try:
        api.start()
        _wait_http(f"{stack.api_base}/health", 30, "API")
        worker.start()
        vite.start()
        _wait_http(f"{stack.base_url}/", 30, "Vite")
        time.sleep(0.3)
        if not worker.alive():
            raise AssertionError("worker 进程提前退出:\n" + worker.read_log())
        yield stack
    except Exception as exc:  # noqa: BLE001 - 启动失败时附带服务日志
        if isinstance(exc, AssertionError):
            raise
        raise AssertionError(f"服务启动失败: {exc}\n{stack.logs()}") from exc
    finally:
        for service in reversed(services):
            service.stop()
        server.cleanup()


def _api_get(page, stack: E2EStack, path: str):
    response = page.request.get(stack.api_base + path, headers=AUTH_HEADERS)
    assert response.ok, f"GET {path} -> {response.status}: {response.text()}"
    return response.json()


def _api_post(page, stack: E2EStack, path: str, body: dict):
    response = page.request.post(stack.api_base + path, headers=AUTH_HEADERS, data=body)
    assert response.ok, f"POST {path} -> {response.status}: {response.text()}"
    return response.json()


def _poll(predicate, timeout: float = 30.0, interval: float = 0.2, message: str = "条件"):
    deadline = time.time() + timeout
    last_exc: Exception | None = None
    while time.time() < deadline:
        try:
            value = predicate()
            if value:
                return value
        except Exception as exc:  # noqa: BLE001 - 轮询期间保留最后一次异常
            last_exc = exc
        time.sleep(interval)
    raise AssertionError(f"等待超时: {message}; last={last_exc}")


def _wait_kb_id(page, stack: E2EStack, name: str) -> str:
    def lookup():
        status = _api_get(page, stack, "/api/status")
        for library in status.get("libraries", []):
            if library.get("name") == name:
                return library["id"]
        return None

    return _poll(lookup, message=f"知识库 {name} 出现在状态接口")


def _wait_revision(page, stack: E2EStack, kb_id: str, min_revision: int):
    def check():
        detail = _api_get(page, stack, f"/api/kb/{kb_id}")
        if detail["revision"] >= min_revision:
            return detail
        return None

    return _poll(check, message=f"知识库 {kb_id} 修订达到 {min_revision}")


def _wait_release(page, stack: E2EStack, kb_id: str, expected_count: int, exclude: str | None = None):
    def check():
        detail = _api_get(page, stack, f"/api/kb/{kb_id}")
        for job in detail.get("jobs", []):
            if job.get("state") == "failed":
                raise AssertionError(f"发布任务失败: {job.get('id')} {job.get('error')}")
        releases = _api_get(page, stack, f"/api/kb/{kb_id}/releases")
        active = detail.get("active")
        if (
            detail.get("state") == "published"
            and active
            and active != exclude
            and len(releases) >= expected_count
            and any(item.get("version") == active and item.get("active") for item in releases)
        ):
            return detail, releases
        return None

    return _poll(check, timeout=45, message=f"发布版本达到 {expected_count} 个且活动版本已切换")


def _ensure_authed(page) -> None:
    page.get_by_label("账户", exact=True).fill(ACCOUNT)
    page.get_by_label("密码", exact=True).fill(PASSWORD)
    page.get_by_role("button", name="登录工作台").click()
    expect(page.get_by_role("heading", name="还没有知识库")).to_be_visible()


def _open_kb(page, name: str) -> None:
    sidebar = page.get_by_label("知识库列表")
    sidebar.locator("button.nav-item").filter(has_text=name).click()
    expect(page.get_by_role("heading", name=name, exact=True)).to_be_visible()


def _release_card(page, version: str, status_label: str):
    return (
        page.locator("li.item-card")
        .filter(has=page.locator("strong.mono", has_text=re.compile(f"^{re.escape(version)}$")))
        .filter(has_text=status_label)
    )


def _confirm_candidate(page, stack: E2EStack, kb_id: str, name: str) -> None:
    card = page.locator("li.item-card").filter(
        has=page.locator("strong", has_text=re.compile(f"^{re.escape(name)}$"))
    )
    expect(card).to_have_count(1)
    button = card.get_by_role("button", name="确认加入草稿")
    expect(button).to_be_enabled()
    before = _api_get(page, stack, f"/api/kb/{kb_id}")["revision"]
    button.click()
    expect(card.get_by_role("button", name="已确认")).to_be_disabled()
    detail = _wait_revision(page, stack, kb_id, before + 1)
    expect(page.get_by_text(f"草稿修订：{detail['revision']}", exact=False)).to_be_visible()


def _run_flow(page, stack: E2EStack) -> None:
    page.goto(stack.base_url, wait_until="load")
    _ensure_authed(page)

    # 1. 空安装只显示创建知识库入口
    expect(page.get_by_text("还没有知识库")).to_be_visible()
    page.get_by_label("知识库名称").fill(KB1_NAME)
    page.get_by_role("button", name="创建知识库").click()
    expect(page.get_by_role("heading", name=KB1_NAME, exact=True)).to_be_visible()
    kb1 = _wait_kb_id(page, stack, KB1_NAME)

    # 2. 上传一般 Markdown（先于本体定义）
    page.get_by_role("link", name="资料", exact=True).click()
    page.get_by_label("选择资料文件").set_input_files(
        {"name": DOC_FILENAME, "mimeType": "text/markdown", "buffer": MARKDOWN.encode("utf-8")}
    )
    page.get_by_label("资料标题").fill(DOC_TITLE)
    page.get_by_role("button", name="上传资料").click()
    expect(page.get_by_text(f"已接收资料：{DOC_FILENAME}，解析任务已排队。")).to_be_visible()
    detail = _poll(
        lambda: _api_get(page, stack, f"/api/kb/{kb1}")
        if _api_get(page, stack, f"/api/kb/{kb1}")["draft"]["documents"]
        else None,
        message="资料写入知识库",
    )
    doc_id = next(iter(detail["draft"]["documents"]))
    doc = _api_get(page, stack, f"/api/kb/{kb1}/documents/{doc_id}")
    assert doc["parse_status"] == "ok"
    assert DOC_QUOTE in doc["text"]
    expect(page.get_by_text(DOC_TITLE, exact=True)).to_be_visible()
    expect(page.get_by_text(doc_id, exact=True)).to_be_visible()

    # 3. 创建并审核本体
    page.get_by_role("link", name="本体", exact=True).click()
    page.get_by_label("本体 JSON").fill(json.dumps(ONTOLOGY, ensure_ascii=False, indent=2))
    page.get_by_role("button", name="校验本体").click()
    expect(page.get_by_text("校验通过", exact=True)).to_be_visible()
    before = _api_get(page, stack, f"/api/kb/{kb1}")["revision"]
    page.get_by_role("button", name="保存草稿").click()
    expect(page.get_by_text(re.compile(r"本体草稿已保存（修订 \d+）。"))).to_be_visible()
    detail = _wait_revision(page, stack, kb1, before + 1)
    expect(page.get_by_text(f"草稿修订：{detail['revision']}", exact=False)).to_be_visible()
    page.get_by_role("button", name="审核通过并生成版本").click()
    expect(page.get_by_text(re.compile(r"本体版本已审核："))).to_be_visible()
    detail = _poll(
        lambda: _api_get(page, stack, f"/api/kb/{kb1}")
        if _api_get(page, stack, f"/api/kb/{kb1}")["draft"]["ontology_version"]
        else None,
        message="本体审核版本生成",
    )
    expect(page.get_by_text(f"草稿修订：{detail['revision']}", exact=False)).to_be_visible()
    expect(page.get_by_text(re.compile(r"已审核版本："))).to_be_visible()

    # 4. 本体审核后显式为现有资料生成候选（不重复上传），并确认带原文引文的候选
    page.get_by_role("link", name="候选审核", exact=True).click()
    before = detail["revision"]
    page.get_by_role("button", name="为现有资料生成候选").click()
    expect(page.get_by_text(re.compile(r"已为现有资料生成候选：新增 \d+ 条。"))).to_be_visible()
    detail = _wait_revision(page, stack, kb1, before + 1)
    expect(page.get_by_text(f"草稿修订：{detail['revision']}", exact=False)).to_be_visible()

    candidates = _poll(
        lambda: _api_get(page, stack, f"/api/kb/{kb1}/candidates")
        if len(_api_get(page, stack, f"/api/kb/{kb1}/candidates")) >= 3
        else None,
        message="候选抽取完成",
    )
    assert any(
        c["kind"] == "entity" and c["type"] == "item" and c["name"] == "R-1"
        for c in candidates
    )
    assert any(
        c["kind"] == "entity" and c["type"] == "group" and c["name"] == "G-1"
        for c in candidates
    )
    assert any(c["kind"] == "relation" for c in candidates)
    quotes = [c["provenance"][0]["quote"] for c in candidates if c.get("provenance")]
    assert any("Item: R-1" in quote for quote in quotes)
    assert any("Group: G-1" in quote for quote in quotes)
    assert any("owns" in quote.lower() for quote in quotes)

    record_card = page.locator("li.item-card").filter(
        has=page.locator("strong", has_text=re.compile(r"^R-1$"))
    )
    expect(record_card).to_be_visible()
    expect(record_card.locator("blockquote").first).to_contain_text("Item: R-1")
    expect(record_card.locator(".evidence-item-head")).to_contain_text(doc_id)
    record_card.get_by_role("button", name="定位原文").first.click()
    candidate_locator = record_card.get_by_label("候选证据定位")
    expect(candidate_locator).to_be_visible()
    expect(candidate_locator).to_contain_text(doc_id)
    expect(candidate_locator).to_contain_text("Item: R-1")
    record_card.get_by_role("button", name="收起定位").click()

    expect(page.get_by_text("G-1", exact=True)).to_be_visible()
    _confirm_candidate(page, stack, kb1, "R-1")
    _confirm_candidate(page, stack, kb1, "G-1")
    _confirm_candidate(page, stack, kb1, "Owns")

    confirmed_record = page.locator("li.item-card").filter(
        has=page.locator("strong", has_text=re.compile(r"^R-1$"))
    )
    expect(confirmed_record.locator("blockquote").first).to_contain_text("Item: R-1")
    expect(confirmed_record.get_by_role("button", name="已确认")).to_be_disabled()

    detail = _api_get(page, stack, f"/api/kb/{kb1}")
    entities = detail["draft"]["graph"]["entities"]
    assert {entity["name"] for entity in entities} == {"R-1", "G-1"}
    record = next(entity for entity in entities if entity["name"] == "R-1")
    assert "Item: R-1" in record["provenance"][0]["quote"]
    assert any(
        (relation.get("kind") or relation.get("relation")) == "owns"
        for relation in detail["draft"]["graph"]["relations"]
    )

    # 5. 创建带来源引用的 Wiki 页面
    page.get_by_role("link", name="Wiki", exact=True).click()
    expect(page.get_by_text(re.compile("尚无 Wiki 页面"))).to_be_visible()
    page.get_by_role("button", name="新建页面").click()
    page.get_by_label("页面标题").fill("R-1 页面")
    page.get_by_label("页面正文").fill("本页整理 Record 与 Group 的持有关系。")
    page.get_by_label("证据文档标识").fill(doc_id)
    page.get_by_label("证据位置").fill("第1段")
    page.get_by_label("证据摘录").fill(DOC_QUOTE)
    page.get_by_role("button", name="添加证据引用").click()
    expect(page.locator("blockquote").filter(has_text=DOC_QUOTE)).to_be_visible()
    before = detail["revision"]
    page.get_by_role("button", name="保存页面草稿").click()
    expect(page.get_by_text("页面草稿已保存。", exact=True)).to_be_visible()
    detail = _wait_revision(page, stack, kb1, before + 1)
    expect(page.get_by_text(f"草稿修订：{detail['revision']}", exact=False)).to_be_visible()
    pages = detail["draft"]["pages"]
    page_obj = next((item for item in pages.values() if item["title"] == "R-1 页面"), None)
    assert page_obj is not None
    assert page_obj["evidence"][0]["quote"] == DOC_QUOTE
    assert 0 <= page_obj["evidence"][0]["char_start"] < page_obj["evidence"][0]["char_end"]

    # 6. 发布第一版（worker 处理异步发布任务，前端轮询并自动刷新版本）
    page.get_by_role("link", name="发布与回滚", exact=True).click()
    page.get_by_role("button", name="发布当前草稿").click()
    expect(page.get_by_text(re.compile("已创建发布任务"))).to_be_visible()
    detail, _ = _wait_release(page, stack, kb1, expected_count=1)
    v1 = detail["active"]
    assert v1

    expect(page.get_by_text(f"发布完成，活动版本：{v1}。", exact=True)).to_be_visible()
    expect(page.locator(".publish-bar")).to_contain_text(f"当前活动版本：{v1}")
    expect(_release_card(page, v1, "活动版本")).to_be_visible()

    # 7. 在浏览器问答并点击引用定位原文
    page.get_by_role("link", name="问答", exact=True).click()
    suggestions = page.locator(".query-suggestion")
    expect(suggestions).to_have_count(2)
    suggestions.first.click()
    expect(page.get_by_label("问题", exact=True)).to_have_value(QUESTION)
    page.get_by_role("button", name="提问").click()
    expect(page.get_by_text(f"绑定版本：{v1}", exact=True)).to_be_visible()
    expect(page.get_by_label("回答")).to_contain_text("Alpha record")
    evidence_buttons = page.locator(".evidence-card")
    expect(evidence_buttons.first).to_be_visible()
    evidence_buttons.first.click()
    locator_card = page.get_by_label("证据定位")
    expect(locator_card).to_be_visible()

    raw_query = _api_post(page, stack, f"/api/kb/{kb1}/query", {"question": QUESTION})
    assert raw_query["version"] == v1
    assert raw_query["evidence"]
    evidence = raw_query["evidence"][0]
    assert evidence["version"] == v1
    assert evidence["source_id"] == doc_id
    start, end = evidence["char_start"], evidence["char_end"]
    assert doc["text"][start:end] == evidence["quote"]
    assert DOC_QUOTE in evidence["quote"]
    expect(locator_card).to_contain_text(doc_id)
    expect(locator_card).to_contain_text(DOC_QUOTE)
    expect(locator_card).to_contain_text(f"{start} - {end}")

    # 8. 修改 Wiki 并发布第二版，用于后续回滚
    page.get_by_role("link", name="Wiki", exact=True).click()
    expect(page.get_by_label("页面标题")).to_have_value("R-1 页面")
    page.get_by_label("页面正文").fill("本页整理 Record 与 Group 的持有关系。更新版本。")
    before = _api_get(page, stack, f"/api/kb/{kb1}")["revision"]
    page.get_by_role("button", name="保存页面草稿").click()
    expect(page.get_by_text("页面草稿已保存。", exact=True)).to_be_visible()
    detail = _wait_revision(page, stack, kb1, before + 1)
    expect(page.get_by_text(f"草稿修订：{detail['revision']}", exact=False)).to_be_visible()
    page.get_by_role("link", name="发布与回滚", exact=True).click()
    page.get_by_role("button", name="发布当前草稿").click()
    expect(page.get_by_text(re.compile("已创建发布任务"))).to_be_visible()
    detail, _ = _wait_release(page, stack, kb1, expected_count=2, exclude=v1)
    v2 = detail["active"]
    assert v2 and v2 != v1

    expect(page.get_by_text(f"发布完成，活动版本：{v2}。", exact=True)).to_be_visible()
    expect(page.locator(".publish-bar")).to_contain_text(f"当前活动版本：{v2}")
    expect(_release_card(page, v2, "活动版本")).to_be_visible()
    expect(_release_card(page, v1, "历史版本")).to_be_visible()

    # 9. 启动第二个知识库并确认数据与发布隔离
    page.get_by_role("button", name="新建", exact=True).click()
    page.get_by_label("新知识库名称").fill(KB2_NAME)
    page.get_by_role("button", name="创建", exact=True).click()
    expect(page.get_by_role("heading", name=KB2_NAME, exact=True)).to_be_visible()
    kb2 = _wait_kb_id(page, stack, KB2_NAME)
    assert kb2 != kb1

    kb2_detail = _api_get(page, stack, f"/api/kb/{kb2}")
    assert kb2_detail["active"] is None
    assert kb2_detail["draft"]["ontology"] is None
    assert kb2_detail["draft"]["documents"] == {}
    assert kb2_detail["draft"]["pages"] == {}
    assert kb2_detail["draft"]["graph"]["entities"] == []
    assert kb2_detail["draft"]["graph"]["relations"] == []
    assert kb2_detail["jobs"] == []
    assert _api_get(page, stack, f"/api/kb/{kb2}/releases") == []
    assert _api_get(page, stack, f"/api/kb/{kb2}/documents") == []
    assert _api_get(page, stack, f"/api/kb/{kb2}/candidates") == []
    assert _api_get(page, stack, f"/api/kb/{kb2}/pages")["pages"] == []
    assert len(_api_get(page, stack, "/api/status")["libraries"]) == 2

    kb1_detail = _api_get(page, stack, f"/api/kb/{kb1}")
    assert kb1_detail["active"] == v2
    assert len(kb1_detail["draft"]["documents"]) == 1
    assert any(item["title"] == "R-1 页面" for item in kb1_detail["draft"]["pages"].values())

    page.get_by_role("link", name="资料", exact=True).click()
    expect(page.get_by_text("尚未导入资料")).to_be_visible()
    page.get_by_role("link", name="候选审核", exact=True).click()
    expect(page.get_by_text("暂无待审核候选")).to_be_visible()
    page.get_by_role("link", name="Wiki", exact=True).click()
    expect(page.get_by_text(re.compile("尚无 Wiki 页面"))).to_be_visible()
    page.get_by_role("link", name="问答", exact=True).click()
    page.get_by_label("问题", exact=True).fill(QUESTION)
    page.get_by_role("button", name="提问").click()
    expect(page.get_by_text("未绑定发布版本", exact=True)).to_be_visible()
    expect(page.get_by_text("请先导入资料，审核并发布知识版本。", exact=True)).to_be_visible()

    # 10. 切回第一个知识库并回滚到第一版
    _open_kb(page, KB1_NAME)
    page.get_by_role("link", name="发布与回滚", exact=True).click()
    expect(_release_card(page, v2, "活动版本")).to_be_visible()
    v1_card = _release_card(page, v1, "历史版本")
    expect(v1_card).to_be_visible()
    v1_card.get_by_role("button", name="回滚到此版本").click()
    expect(page.get_by_role("heading", name=f"回滚到版本 {v1}")).to_be_visible()
    page.get_by_role("button", name="确认回滚").click()
    expect(page.get_by_text(f"已回滚到版本 {v1}。", exact=True)).to_be_visible()
    detail = _poll(
        lambda: _api_get(page, stack, f"/api/kb/{kb1}")
        if _api_get(page, stack, f"/api/kb/{kb1}")["active"] == v1
        else None,
        message="活动版本回滚到第一版",
    )
    assert detail["active"] == v1
    expect(page.get_by_text(f"活动版本：{v1}", exact=True)).to_be_visible()
    expect(_release_card(page, v1, "活动版本")).to_be_visible()
    expect(_release_card(page, v2, "历史版本")).to_be_visible()

    page.get_by_role("link", name="问答", exact=True).click()
    page.get_by_label("问题", exact=True).fill(QUESTION)
    page.get_by_role("button", name="提问").click()
    expect(page.get_by_text(f"绑定版本：{v1}", exact=True)).to_be_visible()


def test_browser_to_api_full_workbench_flow(e2e_stack: E2EStack) -> None:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        try:
            context = browser.new_context(viewport={"width": 1366, "height": 900}, locale="zh-CN")
            page = context.new_page()
            page.set_default_timeout(15000)
            try:
                _run_flow(page, e2e_stack)
            except Exception as exc:  # noqa: BLE001 - 失败时附带服务日志便于定位
                raise AssertionError(f"E2E 流程失败: {exc}\n{e2e_stack.logs()}") from exc
        finally:
            browser.close()


def test_browser_to_api_parse_failure_retry_and_cancel(e2e_stack: E2EStack) -> None:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        try:
            page = browser.new_page(locale="zh-CN")
            page.goto(e2e_stack.base_url, wait_until="load")
            _ensure_authed(page)
            page.get_by_label("知识库名称").fill("解析任务验证")
            page.get_by_role("button", name="创建知识库").click()
            kb = _wait_kb_id(page, e2e_stack, "解析任务验证")
            page.get_by_role("link", name="资料", exact=True).click()
            page.get_by_label("选择资料文件").set_input_files(
                {"name": "blank.txt", "mimeType": "text/plain", "buffer": b" \n "},
            )
            page.get_by_role("button", name="上传资料").click()
            job_card = page.locator("li.item-card").filter(has_text="blank.txt")
            expect(job_card.get_by_text("文档中未找到可提取的文本")).to_be_visible()
            jobs = _api_get(page, e2e_stack, f"/api/kb/{kb}/jobs")
            assert len(jobs) == 1 and jobs[0]["state"] == "failed"
            path = f"/api/kb/{kb}/jobs/{jobs[0]['id']}"

            worker_service = next(service for service in e2e_stack.services if service.name == "worker")
            worker_service.stop()
            job_card.get_by_role("button", name="重试解析").click()
            expect(job_card.get_by_text("排队中", exact=True)).to_be_visible()
            assert _api_get(page, e2e_stack, path)["state"] == "queued"
            claimed = _api_post(page, e2e_stack, path + "/claim", {"lease_seconds": 60})
            assert claimed["attempts"] == 2
            expect(job_card.get_by_text("处理中 · 5%", exact=True)).to_be_visible()

            job_card.get_by_role("button", name="取消任务").click()
            expect(job_card.get_by_text("已取消", exact=True)).to_be_visible()
            assert _api_get(page, e2e_stack, path)["state"] == "cancelled"
            assert _api_get(page, e2e_stack, f"/api/kb/{kb}/documents") == []
        finally:
            browser.close()
