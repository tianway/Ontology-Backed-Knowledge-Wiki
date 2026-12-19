from __future__ import annotations

from datetime import date

from helpers import (
    FakeLLM,
    HashingEmbedder,
    case_responder,
    evidence_ids_from_prompt,
    make_backend,
)
from qa.answer import CASE_SECTIONS, VectorRAGEngine, WikiQAEngine
from qa.config import QAConfig, RetrievalConfig
from qa.models import QueryOptions, QueryRequest
from qa.retrieval import BaselineVectorIndex, chunk_text
from qa.prompts import SYSTEM_PROMPT


def test_fictional_case_returns_required_sections_and_verification_flags():
    backend = make_backend()
    llm = FakeLLM(case_responder)
    engine = WikiQAEngine(backend, llm, QAConfig())
    answer = engine.answer(
        QueryRequest(question="如果示例申请逾期了，应当如何办理？"),
        today=date(2026, 12, 17),
    )
    assert answer.status == "answered"
    assert answer.case_analysis is not None
    for section in CASE_SECTIONS:
        assert getattr(answer.case_analysis, section), f"missing case section {section}"
    assert all(
        claim.requires_verification for claim in answer.case_analysis.facts_to_verify
    )
    # Unverified scenario facts in key_facts must be marked for verification.
    unverified_key_facts = [
        claim for claim in answer.case_analysis.key_facts if not claim.evidence
    ]
    assert unverified_key_facts
    assert all(claim.requires_verification for claim in unverified_key_facts)
    # Legal conclusions carry evidence.
    for section in (
        "applicable_basis",
        "procedure_requirements",
        "available_courses_of_action",
        "concrete_steps",
    ):
        for claim in getattr(answer.case_analysis, section):
            assert claim.supported
            assert claim.evidence
            assert claim.evidence[0].official_url
    prompt = llm.calls[0][-1]["content"]
    assert "fictional case scenario" in prompt
    for section in CASE_SECTIONS:
        assert section in prompt


def test_case_analysis_missing_sections_are_reported_not_fabricated():
    backend = make_backend()

    def partial_case_responder(messages):
        ids = evidence_ids_from_prompt(messages)
        return {
            "summary": "Partial case analysis.",
            "claims": [
                {
                    "text": "The synthetic provision is the basis.",
                    "section": "applicable_basis",
                    "evidence_ids": [ids[0]],
                }
            ],
            "uncertainty": {"insufficient_evidence": False},
        }

    engine = WikiQAEngine(backend, FakeLLM(partial_case_responder), QAConfig())
    answer = engine.answer(
        QueryRequest(question="如果示例申请逾期了，应当如何办理？"),
        today=date(2026, 12, 17),
    )
    assert answer.case_analysis is not None
    for section in CASE_SECTIONS:
        assert hasattr(answer.case_analysis, section)
    assert answer.case_analysis.procedure_requirements == []
    assert answer.case_analysis.available_courses_of_action == []
    assert answer.case_analysis.facts_to_verify
    assert answer.case_analysis.facts_to_verify[0].requires_verification
    assert any(
        n.kind == "evidence_gap" and "procedure_requirements" in n.message
        for n in answer.notices
    )
    assert answer.status == "answered_with_caveats"


def test_case_analysis_accepts_explicit_case_analysis_object():
    backend = make_backend()

    def nested_responder(messages):
        ids = evidence_ids_from_prompt(messages)
        return {
            "summary": "Nested case output.",
            "claims": [],
            "case_analysis": {
                "applicable_basis": [
                    {"text": "Basis claim.", "evidence_ids": [ids[0]]}
                ],
                "key_facts": [
                    {
                        "text": "User-supplied fact.",
                        "evidence_ids": [],
                        "requires_verification": True,
                    }
                ],
                "facts_to_verify": [
                    {"text": "Verify the date.", "evidence_ids": []}
                ],
                "procedure_requirements": [
                    {"text": "Submit the example form.", "evidence_ids": [ids[0]]}
                ],
                "available_courses_of_action": [
                    {"text": "Correct the filing.", "evidence_ids": [ids[0]]}
                ],
                "concrete_steps": [
                    {"text": "Step one.", "evidence_ids": [ids[0]]}
                ],
            },
            "uncertainty": {"insufficient_evidence": False},
        }

    engine = WikiQAEngine(backend, FakeLLM(nested_responder), QAConfig())
    answer = engine.answer(
        QueryRequest(question="如果示例申请逾期了，应当如何办理？"),
        today=date(2026, 12, 17),
    )
    assert answer.case_analysis is not None
    assert answer.case_analysis.applicable_basis
    assert answer.case_analysis.procedure_requirements
    assert answer.case_analysis.facts_to_verify[0].requires_verification
    assert answer.case_analysis.key_facts[0].requires_verification
    assert answer.status == "answered"


def test_case_with_no_evidence_returns_insufficient_evidence_without_model_call():
    backend = make_backend()
    backend.pages = []
    backend.wiki_chunks = []
    backend.source_chunks = []
    backend.graph_facts = []
    backend.graph_paths = []
    llm = FakeLLM(case_responder)
    engine = WikiQAEngine(backend, llm, QAConfig())
    answer = engine.answer(
        QueryRequest(question="如果示例申请逾期了，应当如何办理？"),
        today=date(2026, 12, 17),
    )
    assert answer.status == "insufficient_evidence"
    assert llm.calls == []
    assert answer.case_analysis is not None
    assert answer.case_analysis.facts_to_verify


def test_chunk_text_produces_overlapping_chunks():
    text = "第一条 " + "示例内容。" * 80
    chunks = chunk_text(text, chunk_size=100, overlap=20)
    assert len(chunks) > 1
    assert chunks[0]["char_start"] == 0
    assert chunks[-1]["char_end"] == len(text.strip())
    for previous, current in zip(chunks, chunks[1:]):
        assert current["char_start"] < previous["char_end"]
        assert current["char_start"] > previous["char_start"]
    assert chunk_text("", 100, 10) == []


def test_baseline_vector_index_chunks_and_retrieves_source_documents():
    backend = make_backend()
    embedder = HashingEmbedder()
    index = BaselineVectorIndex(embedder, chunk_size=40, chunk_overlap=10).build(
        backend.source_documents
    )
    description = index.config_description
    assert description["chunk_size"] == 40
    assert description["chunk_overlap"] == 10
    assert description["document_count"] == 2
    assert description["chunk_count"] >= 2
    results = index.search("示例申请十个工作日", top_k=3)
    assert results
    assert any(chunk.source_id == "src-new" for chunk in results)
    top = results[0]
    assert top.location.get("char_start") is not None
    assert top.location.get("char_end") is not None
    assert top.chunk_id.startswith("src-new:baseline:") or top.chunk_id.startswith("src-old:baseline:")
    assert top.validity is not None


def test_vector_baseline_uses_same_prompt_format_and_records_chunking():
    backend = make_backend()
    embedder = HashingEmbedder()
    config = QAConfig(retrieval=RetrievalConfig(baseline_chunk_size=60, baseline_chunk_overlap=10, baseline_top_k=5))
    index = BaselineVectorIndex(
        embedder,
        chunk_size=config.retrieval.baseline_chunk_size,
        chunk_overlap=config.retrieval.baseline_chunk_overlap,
    ).build(backend.source_documents)
    llm = FakeLLM()
    engine = VectorRAGEngine(backend, llm, config, index=index)
    answer = engine.answer(
        QueryRequest(question="示例申请期限是多久？"),
        today=date(2026, 12, 17),
    )
    assert answer.approach == "vector_rag"
    assert answer.status in {"answered", "answered_with_caveats"}
    assert answer.retrieval.retrieval_params["retrieval_mode"] == "baseline_chunk_index"
    assert answer.retrieval.retrieval_params["chunking"]["chunk_size"] == 60
    assert answer.retrieval.retrieval_params["chunking"]["embedding"]["model"] == "test-hash-embedding"
    assert answer.citations
    assert all(ev.retrieval_channel == "vector_baseline" for ev in answer.citations)
    assert all(ev.location.get("char_start") is not None for ev in answer.citations)
    assert answer.prompt_version == "qa-vector-v1"
    assert llm.calls[0][0]["content"] == SYSTEM_PROMPT
    assert "Return valid JSON only" in llm.calls[0][0]["content"]
    assert "Approach: vector_rag" in llm.calls[0][-1]["content"]


def test_vector_baseline_auto_builds_index_from_shared_source_documents():
    backend = make_backend()
    embedder = HashingEmbedder()
    engine = VectorRAGEngine(backend, FakeLLM(), QAConfig(), embedder=embedder)
    answer = engine.answer(
        QueryRequest(question="示例申请期限是多久？"),
        today=date(2026, 12, 17),
    )
    assert answer.retrieval.retrieval_params["retrieval_mode"] == "baseline_chunk_index"
    assert answer.retrieval.retrieval_params["chunking"]["document_count"] == 2
    assert answer.citations


def test_vector_baseline_falls_back_to_shared_source_chunk_search():
    backend = make_backend()
    engine = VectorRAGEngine(backend, FakeLLM(), QAConfig())
    answer = engine.answer(
        QueryRequest(question="示例申请期限是多久？"),
        today=date(2026, 12, 17),
    )
    assert answer.retrieval.retrieval_params["retrieval_mode"] == "shared_source_vector_search"
    assert answer.citations
    assert all(ev.retrieval_channel == "vector_baseline" for ev in answer.citations)


def test_vector_baseline_historical_query_filters_invalid_version():
    backend = make_backend()
    embedder = HashingEmbedder()
    engine = VectorRAGEngine(backend, FakeLLM(), QAConfig(), embedder=embedder)
    answer = engine.answer(
        QueryRequest(
            question="示例申请期限是多久？",
            options=QueryOptions(query_date=date(2020, 6, 1)),
        ),
        today=date(2026, 12, 17),
    )
    assert answer.historical_query is True
    assert answer.legal_version_mode == "historical"
    assert {ev.source_id for ev in answer.citations} == {"src-old"}
    assert any(n.kind == "historical_query" for n in answer.notices)


def test_wiki_and_vector_prompts_share_system_prompt_and_answer_format():
    backend = make_backend()
    wiki_llm = FakeLLM()
    vector_llm = FakeLLM()
    wiki = WikiQAEngine(backend, wiki_llm, QAConfig())
    vector = VectorRAGEngine(backend, vector_llm, QAConfig(), embedder=HashingEmbedder())
    request = QueryRequest(question="示例申请期限是多久？")
    wiki.answer(request, today=date(2026, 12, 17))
    vector.answer(request, today=date(2026, 12, 17))
    assert wiki_llm.calls[0][0] == vector_llm.calls[0][0] == {"role": "system", "content": SYSTEM_PROMPT}
    for call in (wiki_llm.calls[0], vector_llm.calls[0]):
        user = call[-1]["content"]
        assert "Query date: 2026-12-17" in user
        assert "Evidence (cite these IDs only)" in user
        assert "Produce the JSON answer now." in user
    assert wiki_llm.calls[0][-1]["content"] != vector_llm.calls[0][-1]["content"]


def test_baseline_chunks_split_on_provision_boundaries_and_expose_provision_numbers():
    from qa.retrieval import _provision_aware_chunks

    backend = make_backend()
    index = BaselineVectorIndex(HashingEmbedder(), chunk_size=800, chunk_overlap=100).build(
        backend.source_documents
    )
    new_chunks = [chunk for chunk in index.all_chunks() if chunk.source_id == "src-new"]
    assert {chunk.provision_number for chunk in new_chunks} == {"第一条", "第二条"}
    for chunk in new_chunks:
        assert chunk.provision_number in (chunk.metadata.get("provision_numbers") or [])

    pieces = _provision_aware_chunks("第一条 " + "内容。" * 100 + "第二条 另一规定。", 40, 10)
    assert pieces[0]["provision_number"] == "第一条"
    assert pieces[-1]["provision_number"] == "第二条"
    assert all(piece["provision_number"] for piece in pieces)
