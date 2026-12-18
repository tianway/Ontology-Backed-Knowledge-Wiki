"""Regression tests for source grounding and pure-vector baseline retrieval.

All legal-looking text here is an invented synthetic fixture used only to test
plumbing; it is NOT real legal source material.
"""

from __future__ import annotations

import subprocess
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from helpers import FakeLLM, make_backend
from qa.answer import VectorRAGEngine, WikiQAEngine
from qa.config import QAConfig, RetrievalConfig
from qa.models import QueryOptions, QueryRequest
from qa.retrieval import WikiRetriever


def _run_git(cwd: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr}\n{result.stdout}")
    return result.stdout.strip()


def _make_settings(workspace: Path, **overrides: Any):
    from backend.config import Settings

    params: dict[str, Any] = {
        "_env_file": None,
        "repo_root": workspace,
        "data_dir": Path("data"),
        "llm_base_url": None,
        "llm_model": None,
        "llm_api_key": None,
        "embedding_provider": "local_hash",
        "auto_commit": True,
        "auto_sync": True,
        "ocr_enabled": True,
    }
    params.update(overrides)
    return Settings(**params)


def _init_workspace(tmp_path: Path) -> Path:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _run_git(workspace, "init", "-b", "main")
    _run_git(workspace, "config", "user.name", "Test User")
    _run_git(workspace, "config", "user.email", "test@example.invalid")
    (workspace / ".gitignore").write_text(
        "data/indexes/\ndata/sync/\n__pycache__/\n.pytest_cache/\n",
        encoding="utf-8",
    )
    _run_git(workspace, "add", ".gitignore")
    _run_git(workspace, "commit", "-m", "init")
    return workspace


def _upload_txt(
    client: TestClient,
    filename: str,
    text: str,
    *,
    title: str,
    effective_from: str = "2020-01-01",
) -> dict[str, Any]:
    response = client.post(
        "/api/import/upload",
        files={"file": (filename, text.encode("utf-8"), "text/plain")},
        data={
            "title": title,
            "document_type": "regulation",
            "validity_status": "effective",
            "effective_from": effective_from,
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["status"] == "indexed", payload
    return payload


def _prepare_two_measure_workspace(tmp_path: Path, *, second_effective_from: str = "2020-01-01"):
    from backend.api import create_app
    from backend.backend import LocalBackend

    workspace = _init_workspace(tmp_path)
    settings = _make_settings(workspace)
    app = create_app(settings, llm_client=FakeLLM())
    client = TestClient(app)
    text1 = "Article 1 Applicants must submit test form 1."
    text2 = "Article 2 Test review takes five days."
    job1 = _upload_txt(client, "measure1.txt", text1, title="Synthetic measure 1")
    job2 = _upload_txt(
        client,
        "measure2.txt",
        text2,
        title="Synthetic measure 2",
        effective_from=second_effective_from,
    )
    return {
        "workspace": workspace,
        "settings": settings,
        "backend": LocalBackend(settings),
        "client": client,
        "texts": {
            str(job1["source_id"]): text1,
            str(job2["source_id"]): text2,
        },
        "titles": {
            str(job1["source_id"]): "Synthetic measure 1",
            str(job2["source_id"]): "Synthetic measure 2",
        },
    }


def _assert_original_citations(claims: list[dict[str, Any]], texts: dict[str, str]) -> list[dict[str, Any]]:
    evidence_items = [
        ev
        for claim in claims
        for ev in (claim.get("evidence") or [])
        if ev.get("excerpt") is not None
    ]
    assert evidence_items, "expected substantive evidence citations"
    forbidden_markers = (
        "# Synthetic measure",
        "Issuing authority",
        "Local snapshot",
        "SHA-256",
        "Parse / OCR",
        "Compiled concept",
    )
    for ev in evidence_items:
        excerpt = str(ev.get("excerpt") or "").strip()
        assert excerpt, ev
        source_id = str(ev.get("source_id") or "")
        assert source_id in texts, ev
        assert excerpt in texts[source_id], (excerpt, texts[source_id])
        assert not any(marker in excerpt for marker in forbidden_markers), excerpt
        assert ev.get("location"), ev
    return evidence_items


def test_real_backend_compare_cites_raw_source_text_not_wiki_metadata(tmp_path: Path):
    env = _prepare_two_measure_workspace(tmp_path)
    response = env["client"].post(
        "/api/query",
        json={
            "question": "What test form must applicants submit?",
            "mode": "compare",
            "as_of_date": "2021-03-01",
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()

    wiki_items = _assert_original_citations(payload["claims"], env["texts"])
    baseline_payload = payload["baseline"]
    baseline_items = _assert_original_citations(
        baseline_payload["claims"], env["texts"]
    )

    # Cross-document retrieval keeps both synthetic sources distinguishable.
    source_ids = set(env["texts"])
    assert {str(ev["source_id"]) for ev in wiki_items} == source_ids
    assert {str(ev["source_id"]) for ev in baseline_items} == source_ids
    by_source_wiki = {str(ev["source_id"]): ev for ev in wiki_items}
    by_source_baseline = {str(ev["source_id"]): ev for ev in baseline_items}
    for sid, text in env["texts"].items():
        assert by_source_wiki[sid]["excerpt"] == text
        assert by_source_wiki[sid]["regulation_name"] == env["titles"][sid]
        assert by_source_baseline[sid]["excerpt"] == text
        assert by_source_baseline[sid]["regulation_name"] == env["titles"][sid]
        assert by_source_wiki[sid]["provision_number"] in {"Article 1", "Article 2"}
        assert by_source_baseline[sid]["provision_number"] in {"Article 1", "Article 2"}


def test_real_backend_historical_queries_exclude_inapplicable_sources(tmp_path: Path):
    env = _prepare_two_measure_workspace(
        tmp_path, second_effective_from="2022-01-01"
    )
    backend = env["backend"]
    source_ids = list(env["texts"])
    applicable_id = next(sid for sid, text in env["texts"].items() if "Article 1" in text)
    inapplicable_id = next(sid for sid, text in env["texts"].items() if "Article 2" in text)

    with backend.pin() as pinned:
        wiki_llm = FakeLLM()
        vector_llm = FakeLLM()
        wiki_answer = WikiQAEngine(pinned, wiki_llm, QAConfig()).answer(
            QueryRequest(
                question="What test form must applicants submit?",
                options=QueryOptions(query_date=date(2021, 3, 1)),
            ),
            today=date(2026, 12, 17),
        )
        vector_answer = VectorRAGEngine(pinned, vector_llm, QAConfig()).answer(
            QueryRequest(
                question="What test form must applicants submit?",
                options=QueryOptions(query_date=date(2021, 3, 1)),
            ),
            today=date(2026, 12, 17),
        )

    for answer, llm in ((wiki_answer, wiki_llm), (vector_answer, vector_llm)):
        assert answer.status in {"answered", "answered_with_caveats"}
        assert answer.citations
        assert {ev.source_id for ev in answer.citations} == {applicable_id}
        assert all(inapplicable_id not in (ev.source_id or "") for ev in answer.citations)
        assert all("Test review takes five days." not in (ev.excerpt or "") for ev in answer.citations)
        prompt = llm.calls[0][-1]["content"]
        assert "Applicants must submit test form 1." in prompt or applicable_id in prompt
        assert "Test review takes five days." not in prompt
        assert inapplicable_id not in prompt

    # Date before either source came into force: no applicable evidence at all.
    with backend.pin() as pinned:
        for engine_cls in (WikiQAEngine, VectorRAGEngine):
            llm = FakeLLM()
            answer = engine_cls(pinned, llm, QAConfig()).answer(
                QueryRequest(
                    question="What test form must applicants submit?",
                    options=QueryOptions(query_date=date(2019, 6, 1)),
                ),
                today=date(2026, 12, 17),
            )
            assert answer.status == "insufficient_evidence"
            assert answer.citations == []
            assert llm.calls == []


class _RecordingLocalBackend:
    """Wraps the real LocalBackend to prove which retrieval API QA calls."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.vector_calls: list[tuple[str, int]] = []
        self.hybrid_calls: list[tuple[str, int]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def search_source_chunks_vector(self, query: str, *, top_k: int = 8, filters=None):
        self.vector_calls.append((query, top_k))
        return self.inner.search_source_chunks_vector(query, top_k=top_k, filters=filters)

    def search_source_chunks(self, query: str, *, top_k: int = 8, filters=None):
        self.hybrid_calls.append((query, top_k))
        return self.inner.search_source_chunks(query, top_k=top_k, filters=filters)


def test_real_backend_vector_baseline_uses_pure_vector_method_and_records_settings(
    tmp_path: Path,
):
    env = _prepare_two_measure_workspace(tmp_path)
    recording = _RecordingLocalBackend(env["backend"])
    index_meta = env["backend"].index_metadata()
    config = QAConfig(retrieval=RetrievalConfig(baseline_top_k=3, top_k=3))

    llm = FakeLLM()
    answer = VectorRAGEngine(recording, llm, config).answer(
        QueryRequest(
            question="What test form must applicants submit?",
            options=QueryOptions(top_k=3),
        ),
        today=date(2026, 12, 17),
    )
    assert answer.status in {"answered", "answered_with_caveats"}
    assert len(recording.vector_calls) == 1
    assert recording.vector_calls[0][1] == 3
    assert recording.hybrid_calls == []

    params = answer.retrieval.retrieval_params
    assert params["retrieval_mode"] == "shared_source_vector_search"
    assert params["source_search_api"] == "search_source_chunks_vector"
    assert params["vector_search"] == "pure_vector"
    assert params["keyword_mixing"] is False
    assert params["embedding_provider"] == index_meta["embedding_provider"] == "local_hash"
    assert params["embedding_model"] == index_meta["embedding_model"]
    assert params["embedding_dimension"] == index_meta["embedding_dimension"]
    assert params["vector_backend"] == index_meta["vector_backend"] == "lancedb"
    assert params["chunking"]["mode"] == "shared_backend_source_chunks_vector"
    assert params["chunking"]["source_search_api"] == "search_source_chunks_vector"
    assert params["chunking"]["keyword_mixing"] is False
    assert params["chunking"]["embedding"]["model"] == index_meta["embedding_model"]
    assert params["chunking"]["embedding_provider"] == "local_hash"
    assert params["chunking"]["vector_store_engine"] == index_meta["vector_store_engine"]

    assert answer.citations
    assert all(ev.retrieval_channel == "vector_baseline" for ev in answer.citations)
    assert all(ev.excerpt in env["texts"].values() for ev in answer.citations)
    assert {ev.source_id for ev in answer.citations} == set(env["texts"])

    # pin() exposes the same dedicated pure-vector method.
    with env["backend"].pin() as pinned:
        pinned_llm = FakeLLM()
        pinned_answer = VectorRAGEngine(pinned, pinned_llm, config).answer(
            QueryRequest(
                question="What test form must applicants submit?",
                options=QueryOptions(top_k=3),
            ),
            today=date(2026, 12, 17),
        )
    assert pinned_answer.status in {"answered", "answered_with_caveats"}
    assert pinned_answer.retrieval.retrieval_params["source_search_api"] == "search_source_chunks_vector"
    assert pinned_answer.retrieval.retrieval_params["keyword_mixing"] is False
    assert all(ev.excerpt in env["texts"].values() for ev in pinned_answer.citations)


class _PureVectorFakeBackend:
    def __init__(self, vector_results: list[dict[str, Any]], hybrid_results: list[dict[str, Any]]):
        self.vector_results = vector_results
        self.hybrid_results = hybrid_results
        self.vector_calls: list[tuple[str, int]] = []
        self.hybrid_calls: list[tuple[str, int]] = []
        self.sources = [
            {
                "id": "src-vec",
                "title": "Synthetic vector source",
                "official_url": "https://example.invalid/sources/src-vec",
                "validity": {"status": "effective", "effective_from": "2020-01-01"},
            }
        ]

    def index_metadata(self) -> dict[str, Any]:
        return {
            "embedding_provider": "fake-embed",
            "embedding_model": "fake-vector-model",
            "embedding_dimension": 3,
            "vector_backend": "fake-vector-store",
            "wiki_revision": "rev-vec",
        }

    def search_source_chunks_vector(
        self, query: str, *, top_k: int = 8, filters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        self.vector_calls.append((query, top_k))
        return list(self.vector_results)

    def search_source_chunks(
        self, query: str, *, top_k: int = 8, filters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        self.hybrid_calls.append((query, top_k))
        return list(self.hybrid_results)

    def list_sources(self) -> list[dict[str, Any]]:
        return list(self.sources)

    def get_source(self, source_id: str) -> dict[str, Any] | None:
        return next((item for item in self.sources if item["id"] == source_id), None)


def test_vector_baseline_never_falls_back_to_keyword_hybrid_when_vector_empty():
    vector_chunk = {
        "chunk_id": "chk-vec-1",
        "source_id": "src-vec",
        "source_title": "Synthetic vector source",
        "regulation_name": "Synthetic vector source",
        "official_url": "https://example.invalid/sources/src-vec",
        "provision_number": "Article 1",
        "text": "Article 1 Vector retrieved original sentence.",
        "location": {"paragraph": 1},
        "validity": {"status": "effective", "effective_from": "2020-01-01"},
    }
    hybrid_chunk = {
        "chunk_id": "chk-hybrid-1",
        "source_id": "src-vec",
        "source_title": "Synthetic vector source",
        "regulation_name": "Synthetic vector source",
        "provision_number": "Article 2",
        "text": "Article 2 Keyword hybrid sentence should not be used.",
        "location": {"paragraph": 1},
        "validity": {"status": "effective", "effective_from": "2020-01-01"},
    }
    config = QAConfig(retrieval=RetrievalConfig(baseline_top_k=2, top_k=2))

    backend = _PureVectorFakeBackend([vector_chunk], [hybrid_chunk])
    llm = FakeLLM()
    answer = VectorRAGEngine(backend, llm, config).answer(
        QueryRequest(
            question="vector question",
            options=QueryOptions(top_k=2),
        ),
        today=date(2026, 12, 17),
    )
    assert backend.vector_calls == [("vector question", 2)]
    assert backend.hybrid_calls == []
    assert answer.status in {"answered", "answered_with_caveats"}
    assert [ev.chunk_id for ev in answer.citations] == ["chk-vec-1"]
    assert answer.citations[0].excerpt == vector_chunk["text"]
    params = answer.retrieval.retrieval_params
    assert params["source_search_api"] == "search_source_chunks_vector"
    assert params["keyword_mixing"] is False
    assert params["embedding_provider"] == "fake-embed"
    assert params["embedding_model"] == "fake-vector-model"
    assert params["embedding_dimension"] == 3
    assert params["vector_backend"] == "fake-vector-store"

    empty_backend = _PureVectorFakeBackend([], [hybrid_chunk])
    empty_llm = FakeLLM()
    empty_answer = VectorRAGEngine(empty_backend, empty_llm, config).answer(
        QueryRequest(
            question="vector question",
            options=QueryOptions(top_k=2),
        ),
        today=date(2026, 12, 17),
    )
    assert empty_backend.vector_calls == [("vector question", 2)]
    assert empty_backend.hybrid_calls == []
    assert empty_answer.status == "insufficient_evidence"
    assert empty_answer.citations == []
    assert empty_llm.calls == []


def test_hybrid_wiki_chunk_is_context_only_and_keeps_edited_claim_with_source_excerpt():
    backend = make_backend()
    page = next(p for p in backend.pages if p.page_id == "concept-demo-application")
    edited_claim = "经 Git 合并编辑：示例申请应当在七个工作日内提出。"
    page.claims[0].text = edited_claim
    request = QueryRequest(question="示例申请期限是多久？")
    bundle = WikiRetriever(backend).retrieve(request, today=date(2026, 12, 17))

    # Wiki chunk text never appears as an original-source excerpt.
    source_docs = {doc["source_id"]: doc["text"] for doc in backend.source_documents}
    substantive = [ev for ev in bundle.evidence if ev.is_substantive()]
    assert substantive
    for ev in substantive:
        assert ev.excerpt
        assert ev.excerpt in source_docs[ev.source_id]
        assert ev.metadata.get("wiki_claim_text") != ev.excerpt or ev.metadata.get("wiki_claim_text") is None

    context_items = [ev for ev in bundle.evidence if ev.metadata.get("wiki_context_only")]
    assert context_items
    for ctx in context_items:
        assert ctx.excerpt is None
        assert not ctx.is_substantive()
        assert ctx.retrieval_channel == "wiki_hybrid"
        assert ctx.metadata.get("wiki_context_text")  # kept as explicit context only

    edited_ev = [
        ev
        for ev in bundle.evidence
        if ev.metadata.get("wiki_claim_text") == edited_claim and ev.is_substantive()
    ]
    assert edited_ev
    assert edited_ev[0].retrieval_channel == "wiki_hybrid"
    assert edited_ev[0].excerpt == "示例申请应当在十个工作日内提出。"
    assert edited_claim not in edited_ev[0].excerpt

    llm = FakeLLM()
    answer = WikiQAEngine(backend, llm, QAConfig()).answer(
        request, today=date(2026, 12, 17)
    )
    prompt = llm.calls[0][-1]["content"]
    assert edited_claim in prompt
    assert "wiki context (compiled/derived retrieval context, NOT an original source excerpt)" in prompt
    assert all(edited_claim not in (ev.excerpt or "") for ev in answer.citations)
    assert any("十个工作日" in (ev.excerpt or "") for ev in answer.citations)


def test_graph_evidence_falls_back_to_raw_source_chunk_instead_of_wiki_text():
    backend = make_backend()
    wiki_derived = "示例办理流程概要（Wiki 生成说明，不是原文）。"
    raw_excerpt = "第二条 申请材料包括示例申请表和身份证明，送交示例受理机关。"
    for fact in backend.graph_facts:
        for ev in fact.evidence:
            if ev.source_id == "src-new" and ev.provision_number == "第二条":
                ev.excerpt = wiki_derived
                ev.location = {"description": "concept page"}
            elif ev.source_id == "src-new":
                ev.excerpt = "示例申请应当在十个工作日内提出。"
    bundle = WikiRetriever(backend).retrieve(
        QueryRequest(question="示例办理流程与示例受理机关有什么关系？"),
        today=date(2026, 12, 17),
    )
    graph_evidence = [ev for ev in bundle.evidence if ev.retrieval_channel == "graph"]
    assert graph_evidence
    for ev in graph_evidence:
        assert wiki_derived not in (ev.excerpt or "")
        assert "#" not in (ev.excerpt or "")
    assert any(ev.excerpt == raw_excerpt for ev in graph_evidence)
    resolved = next(ev for ev in graph_evidence if ev.excerpt == raw_excerpt)
    assert resolved.metadata.get("excerpt_source") == "source_chunk"
    assert resolved.chunk_id == "src-new-chunk-2"
    assert resolved.location.get("heading") == "第二条"
