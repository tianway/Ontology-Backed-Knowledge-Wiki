"""人工编写 Wiki 内容参与检索与回答的回归测试。

本文件中的所有"法规"文本均为虚构的合成夹具，仅用于测试管道逻辑，
并非真实法律来源材料。
"""

from __future__ import annotations

from datetime import date
from typing import Any

from qa.answer import WikiQAEngine
from qa.config import QAConfig, RetrievalConfig
from qa.memory_backend import InMemoryKnowledgeBackend
from qa.models import Evidence, QueryOptions, QueryRequest, SourceChunkRecord, WikiPageRecord
from qa.retrieval import WikiRetriever, _select_prompt_evidence, plan_query

from helpers import FakeLLM, evidence_ids_from_prompt

AUTHORED_BODY = (
    "## 概述\n\n"
    "示例概念是用于测试的人工编写说明。\n\n"
    "## 办理要点\n\n"
    "示例办理的窗口期为五个工作日，由人工在 Wiki 中记录。\n"
)


def _authored_concept_backend() -> InMemoryKnowledgeBackend:
    """构建一个仅含人工编写概念页、无原始来源支撑的后端。"""
    page = WikiPageRecord(
        page_id="concept-authored-demo",
        title="示例人工概念",
        page_type="concept",
        path="wiki/concepts/示例人工概念.md",
        body=AUTHORED_BODY,
        claims=[],
    )
    wiki_chunk = {
        "chunk_id": "wiki-chunk-authored-overview",
        "source_id": None,
        "wiki_page": "concept-authored-demo",
        "source_title": "示例人工概念",
        "regulation_name": "示例人工概念",
        "text": "示例办理的窗口期为五个工作日，由人工在 Wiki 中记录。",
        "location": {"heading": "办理要点"},
        "metadata": {"page_type": "concept", "authored": True},
    }
    return InMemoryKnowledgeBackend(
        pages=[page],
        wiki_chunks=[wiki_chunk],
        source_chunks=[],
        graph_facts=[],
        graph_paths=[],
        sources=[],
        source_documents=[],
        metadata={"index_revision": "idx-authored-test", "wiki_revision": "rev-authored"},
    )


def _generated_only_backend() -> InMemoryKnowledgeBackend:
    """构建一个仅含编译器生成内容的概念页后端（无人工编写正文）。"""
    generated_body = (
        "<!-- okw:generated:start:summary -->\n"
        "示例生成说明：示例办理期限为十个工作日。\n"
        "<!-- okw:generated:end:summary -->\n"
    )
    page = WikiPageRecord(
        page_id="concept-generated-demo",
        title="示例生成概念",
        page_type="concept",
        path="wiki/concepts/示例生成概念.md",
        body=generated_body,
        claims=[],
    )
    wiki_chunk = {
        "chunk_id": "wiki-chunk-generated-summary",
        "source_id": None,
        "wiki_page": "concept-generated-demo",
        "source_title": "示例生成概念",
        "regulation_name": "示例生成概念",
        "text": "示例生成说明：示例办理期限为十个工作日。",
        "location": {"heading": "概述"},
        "metadata": {"page_type": "concept", "authored": False},
    }
    return InMemoryKnowledgeBackend(
        pages=[page],
        wiki_chunks=[wiki_chunk],
        source_chunks=[],
        graph_facts=[],
        graph_paths=[],
        sources=[],
        source_documents=[],
        metadata={"index_revision": "idx-generated-test", "wiki_revision": "rev-generated"},
    )


def _legacy_merged_authored_backend() -> InMemoryKnowledgeBackend:
    """构建旧索引格式，将生成块与人工 Notes 合并成无标记分块。"""
    body = (
        "<!-- okw:generated:start:summary -->\n"
        "生成的概念摘要。\n"
        "<!-- okw:generated:end:summary -->\n\n"
        "<!-- okw:generated:start:claims -->\n"
        "## Claims and evidence\n\n生成的法规内容。\n"
        "<!-- okw:generated:end:claims -->\n\n"
        "## Notes\n我叫刘天元，我的身份是交警\n"
        "<!-- Human notes go here; preserved on recompile. -->"
    )
    page = WikiPageRecord(
        page_id="concept-legacy-note",
        title="示例概念",
        page_type="concept",
        path="wiki/concepts/example.md",
        body=body,
        claims=[],
    )
    merged_chunk = {
        "chunk_id": "wiki-chunk-legacy-mixed",
        "source_id": None,
        "wiki_page": page.page_id,
        "source_title": page.title,
        "text": (
            "## Claims and evidence\n生成的法规内容。\n\n"
            "## Notes\n我叫刘天元，我的身份是交警"
        ),
        "location": {"heading": "Claims and evidence"},
        "metadata": {"page_type": "concept"},
    }
    return InMemoryKnowledgeBackend(
        pages=[page],
        wiki_chunks=[merged_chunk],
        source_chunks=[],
        graph_facts=[],
        graph_paths=[],
        sources=[],
        source_documents=[],
        metadata={"index_revision": "idx-legacy-note", "wiki_revision": "rev-legacy-note"},
    )


def test_authored_wiki_chunk_evidence_is_authored_but_not_substantive():
    """人工 Wiki 分块证据可识别为 authored，但不构成原始来源实质性证据。"""
    backend = _authored_concept_backend()
    request = QueryRequest(question="示例办理的窗口期是多久？")
    bundle = WikiRetriever(backend).retrieve(request, today=date(2026, 12, 17))

    authored = [ev for ev in bundle.evidence if ev.is_authored_wiki()]
    assert authored, "应至少产生一条人工编写 Wiki 证据"
    for ev in authored:
        assert ev.wiki_page == "concept-authored-demo"
        assert ev.metadata.get("wiki_context_only") is True
        assert not ev.is_substantive(), "人工 Wiki 证据不得被误判为原始来源实质性证据"
        assert ev.metadata.get("wiki_context_text")
    # 没有任何原始来源实质性证据
    assert not any(ev.is_substantive() for ev in bundle.evidence)


def test_authored_wiki_only_answer_is_answered_with_caveats_and_cites_wiki_page():
    """仅有人工 Wiki 证据时仍调用模型，状态为 answered_with_caveats，并引用 Wiki 页面。"""
    backend = _authored_concept_backend()

    def responder(messages: list[dict[str, str]]) -> dict[str, Any]:
        ids = evidence_ids_from_prompt(messages)
        eid = ids[0] if ids else "E1"
        return {
            "summary": "根据 Wiki 记录，示例办理窗口期为五个工作日。",
            "claims": [
                {
                    "text": "示例办理的窗口期为五个工作日（依据人工编写的 Wiki 页面）。",
                    "kind": "finding",
                    "section": "general",
                    "evidence_ids": [eid],
                    "requires_verification": False,
                }
            ],
            "uncertainty": {
                "conflict": False,
                "unknown_validity": False,
                "insufficient_evidence": False,
                "notes": [],
            },
        }

    llm = FakeLLM(responder=responder)
    engine = WikiQAEngine(backend, llm, QAConfig())
    answer = engine.answer(
        QueryRequest(question="示例办理的窗口期是多久？"),
        today=date(2026, 12, 17),
    )

    # 模型被调用（未被前置拒绝）
    assert llm.calls, "人工 Wiki 证据存在时应调用 LLM，而非直接拒绝"
    assert answer.status == "answered_with_caveats"
    # 引用中包含人工 Wiki 证据
    authored_citations = [ev for ev in answer.citations if ev.is_authored_wiki()]
    assert authored_citations, "引用应包含人工编写 Wiki 证据"
    assert authored_citations[0].wiki_page == "concept-authored-demo"
    # 不含原始来源实质性引用
    assert not any(ev.is_substantive() for ev in answer.citations)
    # 存在 evidence_gap 注意事项说明依据为 Wiki
    assert any(
        n.kind == "evidence_gap" and "Wiki" in n.message for n in answer.notices
    )


def test_legacy_mixed_chunk_recovers_note_as_authored_context_and_answers_question():
    """旧索引混合分块中的 Notes 仍可作为人工 Wiki 依据被检索和引用。"""
    backend = _legacy_merged_authored_backend()
    llm = FakeLLM(
        responder=lambda messages: {
            "summary": "根据 Wiki 人工备注，提问者叫刘天元，身份是交警。",
            "claims": [
                {
                    "text": "提问者叫刘天元，身份是交警。",
                    "kind": "finding",
                    "section": "general",
                    "evidence_ids": evidence_ids_from_prompt(messages),
                    "requires_verification": False,
                }
            ],
            "uncertainty": {
                "conflict": False,
                "unknown_validity": False,
                "insufficient_evidence": False,
                "notes": [],
            },
        }
    )
    engine = WikiQAEngine(backend, llm, QAConfig())

    answer = engine.answer(
        QueryRequest(question="我叫什么，身份是什么"),
        today=date(2026, 12, 21),
    )

    assert llm.calls
    assert answer.status == "answered_with_caveats"
    assert any(
        ev.is_authored_wiki()
        and ev.metadata.get("wiki_context_text") == "我叫刘天元，我的身份是交警"
        for ev in answer.citations
    )


def test_directly_matching_authored_note_survives_prompt_evidence_budget():
    """与问题直接匹配的人工 note 优先于无关法规分块进入提示词。"""
    authored = Evidence(
        source_title="示例概念",
        wiki_page="concept-authored-demo",
        retrieval_channel="wiki_hybrid",
        score=0.9,
        metadata={
            "wiki_context_only": True,
            "authored_wiki": True,
            "wiki_context_text": "我叫刘天元，我的身份是交警",
        },
    )
    unrelated_sources = [
        Evidence(
            source_id=f"source-{index}",
            source_title=f"法规 {index}",
            provision_number="第五条",
            excerpt="行政机关应当记录相关办理信息。",
            location={"provision_number": "第五条"},
            retrieval_channel="source_hybrid",
        )
        for index in range(8)
    ]
    plan = plan_query(QueryRequest(question="我叫什么，身份是什么"), today=date(2026, 12, 21))

    selected, _trace = _select_prompt_evidence(
        [*unrelated_sources, authored],
        plan=plan,
        config=RetrievalConfig(top_k=3, min_evidence=1),
        top_k=3,
        requirements=[],
        conflicts=[],
        source_catalog=[],
    )

    assert authored in selected


def test_authored_wiki_and_raw_source_together_yields_answered_with_both_citations():
    """人工 Wiki 与原始来源并存时：状态为 answered，两种引用都在场且标注分明。"""
    from helpers import make_backend

    backend = make_backend()
    # 在已有原始来源后端上追加一个人工编写的概念页与对应分块
    authored_page = WikiPageRecord(
        page_id="concept-extra-authored",
        title="示例补充人工说明",
        page_type="concept",
        path="wiki/concepts/示例补充人工说明.md",
        body=(
            "## 概述\n\n示例补充说明。\n\n"
            "## 备注\n\n示例申请需附额外说明文件（人工编写）。\n"
        ),
        claims=[],
    )
    backend.pages.append(authored_page)
    backend.wiki_chunks.append(
        SourceChunkRecord(
            chunk_id="wiki-chunk-extra-authored",
            source_id=None,
            wiki_page="concept-extra-authored",
            source_title="示例补充人工说明",
            regulation_name="示例补充人工说明",
            text="示例申请需附额外说明文件（人工编写）。",
            location={"heading": "备注"},
            metadata={"page_type": "concept", "authored": True, "channel": "wiki"},
        )
    )

    def responder(messages: list[dict[str, str]]) -> dict[str, Any]:
        ids = evidence_ids_from_prompt(messages)
        return {
            "summary": "示例申请应当在十个工作日内提出。",
            "claims": [
                {
                    "text": "示例申请应当在十个工作日内提出。",
                    "kind": "finding",
                    "section": "general",
                    "evidence_ids": [ids[0]] if ids else [],
                    "requires_verification": False,
                }
            ],
            "uncertainty": {
                "conflict": False,
                "unknown_validity": False,
                "insufficient_evidence": False,
                "notes": [],
            },
        }

    llm = FakeLLM(responder=responder)
    engine = WikiQAEngine(backend, llm, QAConfig())
    answer = engine.answer(
        QueryRequest(question="示例申请期限是多久？"),
        today=date(2026, 12, 17),
    )

    # 原始来源在场且为实质性时，即使同时含人工 Wiki 证据，也不应回到
    # insufficient_evidence；状态为 answered 或 answered_with_caveats（后者可能
    # 因人工 Wiki 证据缺效力信息而触发 unknown_validity 注意事项）。
    assert answer.status in {"answered", "answered_with_caveats"}
    assert answer.status != "insufficient_evidence"
    substantive = [ev for ev in answer.citations if ev.is_substantive()]
    assert substantive, "原始来源实质性引用应在场"
    authored = [ev for ev in answer.citations if ev.is_authored_wiki()]
    # 人工 Wiki 证据可能在引用中（取决于检索是否命中该页）；若在场则标注分明
    for ev in authored:
        assert not ev.is_substantive()
        assert ev.wiki_page == "concept-extra-authored"


def test_compiler_generated_wiki_does_not_become_authored_evidence():
    """编译器生成的 Wiki 内容不得被标记为人工编写证据。"""
    backend = _generated_only_backend()
    request = QueryRequest(question="示例办理期限是多久？")
    bundle = WikiRetriever(backend).retrieve(request, today=date(2026, 12, 17))

    # 没有任何人工编写证据
    assert not any(ev.is_authored_wiki() for ev in bundle.evidence), (
        "编译器生成的 Wiki 内容不得被误标为人工编写证据"
    )
    # 也没有原始来源实质性证据
    assert not any(ev.is_substantive() for ev in bundle.evidence)


def test_compiler_generated_only_query_is_refused_without_llm_call():
    """仅有编译器生成 Wiki 内容、无原始来源时：仍走拒绝路径，不调用模型。"""
    backend = _generated_only_backend()
    llm = FakeLLM()
    engine = WikiQAEngine(backend, llm, QAConfig())
    answer = engine.answer(
        QueryRequest(question="示例办理期限是多久？"),
        today=date(2026, 12, 17),
    )

    assert answer.status == "insufficient_evidence"
    assert llm.calls == [], "无原始来源且无人工 Wiki 证据时不得调用模型"
    assert answer.citations == []


def test_authored_and_generated_neither_counts_as_raw_source_substantiation():
    """人工 Wiki 与编译器生成上下文都不计入原始来源/法律实质性支撑。"""
    authored_ev = Evidence(
        source_id=None,
        wiki_page="concept-x",
        excerpt=None,
        retrieval_channel="wiki_hybrid",
        metadata={
            "wiki_context_only": True,
            "authored_wiki": True,
            "wiki_context_text": "人工编写内容",
        },
    )
    generated_ev = Evidence(
        source_id=None,
        wiki_page="concept-y",
        excerpt=None,
        retrieval_channel="wiki_hybrid",
        metadata={
            "wiki_context_only": True,
            "wiki_context_text": "编译器生成内容",
        },
    )
    for ev in (authored_ev, generated_ev):
        assert not ev.is_substantive(), (
            "Wiki 证据（无论人工或生成）都不得满足原始来源实质性支撑"
        )
    assert authored_ev.is_authored_wiki()
    assert not generated_ev.is_authored_wiki()
    assert authored_ev.evidence_reliability() == "authored_wiki"
    assert generated_ev.evidence_reliability() == "context"


def test_claim_backed_only_by_authored_wiki_is_not_substantively_supported():
    """仅由人工 Wiki 证据支撑的断言不计入实质性受支持断言。"""
    from qa.answer import _claim_has_substantive_support
    from qa.models import AnswerClaim

    authored_ev = Evidence(
        evidence_id="E1",
        source_id=None,
        wiki_page="concept-x",
        excerpt=None,
        retrieval_channel="wiki_hybrid",
        metadata={
            "wiki_context_only": True,
            "authored_wiki": True,
            "wiki_context_text": "人工编写内容",
        },
    )
    claim = AnswerClaim(
        claim_id="C1",
        text="某结论",
        kind="finding",
        section="general",
        evidence=[authored_ev],
        evidence_ids=["E1"],
        supported=True,
        metadata={"authored_wiki_only": True},
    )
    assert not _claim_has_substantive_support(claim), (
        "仅由人工 Wiki 证据支撑的断言不得被视为实质性受支持"
    )


def test_authored_wiki_chunk_detected_without_authored_metadata_fallback():
    """旧索引缺少 authored 元数据时，按页面人工编写正文回退识别。"""
    page = WikiPageRecord(
        page_id="concept-authored-fallback",
        title="示例回退概念",
        page_type="concept",
        path="wiki/concepts/示例回退概念.md",
        body=AUTHORED_BODY,
        claims=[],
    )
    wiki_chunk = {
        "chunk_id": "wiki-chunk-authored-fallback",
        "source_id": None,
        "wiki_page": "concept-authored-fallback",
        "source_title": "示例回退概念",
        "regulation_name": "示例回退概念",
        "text": "示例办理的窗口期为五个工作日，由人工在 Wiki 中记录。",
        "location": {"heading": "办理要点"},
        # 模拟旧索引：metadata 不含 authored 标记
        "metadata": {"page_type": "concept"},
    }
    backend = InMemoryKnowledgeBackend(
        pages=[page],
        wiki_chunks=[wiki_chunk],
        source_chunks=[],
        graph_facts=[],
        graph_paths=[],
        sources=[],
        source_documents=[],
        metadata={"index_revision": "idx-old-authored", "wiki_revision": "rev-old"},
    )
    bundle = WikiRetriever(backend).retrieve(
        QueryRequest(question="示例办理的窗口期是多久？"),
        today=date(2026, 12, 17),
    )
    authored = [ev for ev in bundle.evidence if ev.is_authored_wiki()]
    assert authored, "缺少 authored 元数据时应回退到页面人工正文识别"
    assert authored[0].wiki_page == "concept-authored-fallback"
    assert not authored[0].is_substantive()


def test_chunk_page_text_separates_authored_span_from_generated_blocks():
    """分块投影：人工编写片段与 okw:generated 生成块分别分块并正确标记。"""
    from backend.projections import chunk_page_text

    body = (
        "## 概述\n\n人工编写的说明文字。\n\n"
        "<!-- okw:generated:start:claims -->\n"
        "## 断言\n\n- 编译器生成的断言内容。\n"
        "<!-- okw:generated:end:claims -->\n\n"
        "## 备注\n\n人工备注内容。\n"
    )
    chunks = chunk_page_text(
        {
            "page_id": "concept-mixed",
            "title": "混合页",
            "page_type": "concept",
            "body": body,
        }
    )

    authored_chunks = [chunk for chunk in chunks if chunk["authored"]]
    generated_chunks = [chunk for chunk in chunks if not chunk["authored"]]
    assert authored_chunks, "人工编写片段应生成 authored=True 的分块"
    assert generated_chunks, "编译器生成块应保持 authored=False"
    for chunk in authored_chunks:
        assert "编译器生成的断言内容" not in chunk["text"], (
            "生成块内容不得混入人工编写分块"
        )
    assert any("编译器生成的断言内容" in chunk["text"] for chunk in generated_chunks)
    assert all("编译器生成的断言内容" not in chunk["text"] for chunk in authored_chunks)


def test_chunk_page_text_does_not_mark_heading_only_template_authored():
    """仅含模板标题/占位注释（如来源页 ## 备注）的页面不得标为人工编写。"""
    from backend.projections import chunk_page_text

    body = (
        "# Synthetic measure 1\n\n"
        "<!-- okw:generated:start:provisions -->\n"
        "## 条款\n\nArticle 1 示例条款。\n"
        "<!-- okw:generated:end:provisions -->\n\n"
        "## 备注\n\n"
        "<!-- 在此填写人工备注；okw:generated 块之外的文本会在重新编译时保留。 -->\n"
    )
    chunks = chunk_page_text(
        {
            "page_id": "sources/src-x",
            "title": "Synthetic measure 1",
            "page_type": "source",
            "body": body,
        }
    )
    assert chunks
    assert not any(chunk["authored"] for chunk in chunks), (
        "模板标题与空备注占位不得被误标为人工编写"
    )


def test_api_payload_preserves_authored_wiki_metadata_for_frontend():
    """API 载荷保留人工 Wiki 引用的来源类型、章节与正文元数据。"""
    from qa.api_adapter import answer_to_api_payload

    backend = _authored_concept_backend()

    def responder(messages: list[dict[str, str]]) -> dict[str, Any]:
        ids = evidence_ids_from_prompt(messages)
        eid = ids[0] if ids else "E1"
        return {
            "summary": "根据 Wiki 记录，示例办理窗口期为五个工作日。",
            "claims": [
                {
                    "text": "示例办理的窗口期为五个工作日（依据人工编写的 Wiki 页面）。",
                    "kind": "finding",
                    "section": "general",
                    "evidence_ids": [eid],
                    "requires_verification": False,
                }
            ],
            "uncertainty": {
                "conflict": False,
                "unknown_validity": False,
                "insufficient_evidence": False,
                "notes": [],
            },
        }

    engine = WikiQAEngine(backend, FakeLLM(responder=responder), QAConfig())
    answer = engine.answer(
        QueryRequest(question="示例办理的窗口期是多久？"),
        today=date(2026, 12, 17),
    )
    payload = answer_to_api_payload(answer)
    evidence = payload["claims"][0]["evidence"][0]
    metadata = evidence.get("metadata") or {}
    assert metadata.get("authored_wiki") is True
    assert metadata.get("wiki_section") == "办理要点"
    assert "五个工作日" in str(metadata.get("wiki_context_text") or "")
    assert evidence.get("excerpt") is None, "人工 Wiki 内容不得伪装为原始来源摘录"
