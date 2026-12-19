from __future__ import annotations

from datetime import date

import pytest

from helpers import FakeLLM, default_responder, evidence_ids_from_prompt, make_backend
from qa.answer import VectorRAGEngine, WikiQAEngine, parse_model_json
from qa.config import QAConfig
from qa.llm import ModelCallError, ModelOutputError
from qa.models import GraphFact, QueryOptions, QueryRequest
from qa.retrieval import detect_case_query, extract_provision_numbers, plan_query


def test_plan_query_intents_and_date_modes():
    today = date(2026, 12, 17)
    assert plan_query(QueryRequest(question="什么是示例申请程序？"), today=today).intent == "concept"
    assert plan_query(QueryRequest(question="示例办理流程与示例受理机关有什么关系？"), today=today).intent == "relation_multi_hop"
    provision_plan = plan_query(QueryRequest(question="《示例现行条例》第一条规定了什么？"), today=today)
    assert provision_plan.intent == "provision_lookup"
    assert provision_plan.provision_numbers == ["第一条"]
    assert provision_plan.regulation_titles == ["示例现行条例"]
    version_plan = plan_query(QueryRequest(question="新旧版本对示例申请期限的规定有什么变化？"), today=today)
    assert version_plan.intent == "version_comparison"
    assert version_plan.include_superseded is True
    historical = plan_query(
        QueryRequest(question="示例申请期限是多久？", options=QueryOptions(query_date=date(2020, 6, 1))),
        today=today,
    )
    assert historical.historical is True
    assert historical.query_date == date(2020, 6, 1)
    forced = plan_query(
        QueryRequest(
            question="第一条规定了什么？",
            options=QueryOptions(force_version_comparison=True),
        ),
        today=today,
    )
    assert forced.intent == "version_comparison"
    assert forced.include_superseded is True
    assert extract_provision_numbers("第1条和第12条") == ["第1条", "第12条"]
    assert detect_case_query("如果示例申请逾期了该怎么办？") is True
    assert detect_case_query("什么是示例申请程序？") is False
    assert detect_case_query("普通问题", explicit=True) is True


def test_concept_question_prefers_compiled_concept_pages():
    backend = make_backend()
    llm = FakeLLM()
    engine = WikiQAEngine(backend, llm, QAConfig())
    answer = engine.answer(
        QueryRequest(question="什么是示例申请程序？"),
        today=date(2026, 12, 17),
    )
    assert answer.status == "answered"
    assert answer.retrieval.channels_used == ["concept_pages"]
    assert "hybrid" not in answer.retrieval.channels_used
    assert answer.retrieval.concept_hits >= 1
    assert answer.claims
    assert all(claim.evidence for claim in answer.claims)
    first = answer.claims[0].evidence[0]
    assert first.source_id == "src-new"
    assert first.regulation_name == "示例现行条例"
    assert first.provision_number == "第一条"
    assert first.official_url == "https://example.invalid/sources/src-new"
    assert first.excerpt
    assert answer.citations
    assert answer.index_metadata["wiki_revision"] == "rev-test-abc"
    # Prompt included evidence fields and source link.
    user_prompt = llm.calls[0][-1]["content"]
    assert "official_url: https://example.invalid/sources/src-new" in user_prompt
    assert "excerpt:" in user_prompt
    assert "[E1]" in user_prompt


def test_relation_question_uses_controlled_graph_query():
    backend = make_backend()
    llm = FakeLLM()
    engine = WikiQAEngine(backend, llm, QAConfig())
    answer = engine.answer(
        QueryRequest(question="示例办理流程与示例受理机关有什么关系？"),
        today=date(2026, 12, 17),
    )
    assert answer.status == "answered"
    assert "graph" in answer.retrieval.channels_used
    # Hybrid retrieval always supplements graph results so wrong graph seeds
    # cannot crowd out relevant hybrid evidence.
    assert "hybrid" in answer.retrieval.channels_used
    assert answer.retrieval.graph_hits >= 1
    assert any(ev.retrieval_channel == "graph" for ev in answer.citations)
    graph_evidence = [ev for ev in answer.citations if ev.retrieval_channel == "graph"]
    assert graph_evidence[0].official_url == "https://example.invalid/sources/src-new"
    assert graph_evidence[0].provision_number == "第二条"


def test_fictional_case_keeps_hybrid_supplement_after_concept_pages():
    backend = make_backend()
    llm = FakeLLM()
    engine = WikiQAEngine(backend, llm, QAConfig())
    question = "如果示例申请逾期了该怎么办？"
    assert plan_query(QueryRequest(question=question)).intent == "fictional_case"
    answer = engine.answer(
        QueryRequest(question=question),
        today=date(2026, 12, 17),
    )
    assert "concept_pages" in answer.retrieval.channels_used
    # Concept/procedure pages rarely cover every expected provision on their
    # own; hybrid always supplements so case questions keep source-level hits.
    assert "hybrid" in answer.retrieval.channels_used
    assert answer.retrieval.concept_hits >= 1
    assert answer.retrieval.hybrid_hits >= 1


def test_graph_miss_falls_back_to_hybrid_retrieval():
    backend = make_backend()
    backend.graph_facts = []
    backend.graph_paths = []
    llm = FakeLLM()
    engine = WikiQAEngine(backend, llm, QAConfig())
    answer = engine.answer(
        QueryRequest(question="示例办理流程与示例受理机关有什么关系？"),
        today=date(2026, 12, 17),
    )
    assert "graph" in answer.retrieval.channels_attempted
    assert "hybrid" in answer.retrieval.channels_used
    assert answer.retrieval.hybrid_hits > 0
    assert any("graph returned no matching facts" in str(item.get("reason")) for item in answer.retrieval.filtered_out)
    assert answer.status == "answered"


def test_long_tail_question_uses_hybrid_wiki_and_source_chunks():
    backend = make_backend()
    llm = FakeLLM()
    engine = WikiQAEngine(backend, llm, QAConfig())
    answer = engine.answer(
        QueryRequest(question="示例受理机关在哪里？"),
        today=date(2026, 12, 17),
    )
    assert answer.status == "answered"
    assert answer.retrieval.channels_used == ["hybrid"]
    channels = {ev.retrieval_channel for ev in answer.citations}
    assert "source_hybrid" in channels
    assert "wiki_hybrid" in channels
    source_evidence = [ev for ev in answer.citations if ev.retrieval_channel == "source_hybrid"]
    assert source_evidence[0].provision_number
    assert source_evidence[0].location


def test_provision_lookup_uses_shared_lookup_api():
    backend = make_backend()
    llm = FakeLLM()
    engine = WikiQAEngine(backend, llm, QAConfig())
    answer = engine.answer(
        QueryRequest(question="《示例现行条例》第一条规定了什么？"),
        today=date(2026, 12, 17),
    )
    assert answer.status == "answered"
    assert "provision_lookup" in answer.retrieval.channels_used
    assert answer.retrieval.channels_used.count("provision_lookup") == 1
    first = answer.claims[0].evidence[0]
    assert first.provision_number == "第一条"
    assert first.retrieval_channel == "provision_lookup"
    assert "十个工作日" in (first.excerpt or "")


def test_insufficient_evidence_skips_model_call():
    backend = make_backend()
    backend.pages = []
    backend.wiki_chunks = []
    backend.source_chunks = []
    backend.graph_facts = []
    backend.graph_paths = []
    llm = FakeLLM()
    engine = WikiQAEngine(backend, llm, QAConfig())
    answer = engine.answer(
        QueryRequest(question="完全不相关的问题 xyzzy"),
        today=date(2026, 12, 17),
    )
    assert answer.status == "insufficient_evidence"
    assert llm.calls == []
    assert any(n.kind == "insufficient_evidence" for n in answer.notices)
    assert answer.claims == []


def test_unsupported_model_claims_are_flagged_and_not_certain():
    backend = make_backend()

    def bad_responder(messages):
        return {
            "summary": "A confident legal conclusion without evidence.",
            "claims": [
                {
                    "text": "Unsupported conclusion.",
                    "section": "general",
                    "evidence_ids": ["E999"],
                }
            ],
            "uncertainty": {"insufficient_evidence": False},
        }

    engine = WikiQAEngine(backend, FakeLLM(bad_responder), QAConfig())
    answer = engine.answer(
        QueryRequest(question="《示例现行条例》第一条规定了什么？"),
        today=date(2026, 12, 17),
    )
    assert answer.status == "insufficient_evidence"
    assert answer.claims[0].supported is False
    assert answer.claims[0].evidence == []
    assert any(n.kind == "unsupported_claim" for n in answer.notices)
    assert any(n.kind == "insufficient_evidence" for n in answer.notices)


def test_partial_unsupported_claim_produces_caveated_answer():
    backend = make_backend()

    def mixed_responder(messages):
        ids = evidence_ids_from_prompt(messages)
        return {
            "summary": "Grounded summary with one unsupported addition.",
            "claims": [
                {"text": "Grounded claim.", "section": "general", "evidence_ids": [ids[0]]},
                {"text": "Unsupported claim.", "section": "general", "evidence_ids": []},
            ],
            "uncertainty": {"insufficient_evidence": False},
        }

    engine = WikiQAEngine(backend, FakeLLM(mixed_responder), QAConfig())
    answer = engine.answer(
        QueryRequest(question="《示例现行条例》第一条规定了什么？"),
        today=date(2026, 12, 17),
    )
    assert answer.status == "answered_with_caveats"
    assert [c.supported for c in answer.claims] == [True, False]
    assert any(n.kind == "unsupported_claim" for n in answer.notices)


def test_model_failure_and_invalid_json_return_error_answer():
    backend = make_backend()
    failing = WikiQAEngine(backend, FakeLLM(lambda messages: ModelCallError("endpoint down")), QAConfig())
    answer = failing.answer(
        QueryRequest(question="《示例现行条例》第一条规定了什么？"),
        today=date(2026, 12, 17),
    )
    assert answer.status == "error"
    assert "endpoint down" in (answer.error or "")

    invalid = WikiQAEngine(backend, FakeLLM(lambda messages: "not json at all"), QAConfig())
    answer = invalid.answer(
        QueryRequest(question="《示例现行条例》第一条规定了什么？"),
        today=date(2026, 12, 17),
    )
    assert answer.status == "error"
    assert "JSON" in (answer.error or "")


def test_parse_model_json_handles_code_fences():
    data = parse_model_json('```json\n{"summary": "ok", "claims": []}\n```')
    assert data["summary"] == "ok"
    with pytest.raises(ModelOutputError):
        parse_model_json("no object here")


def test_colloquial_question_without_article_number_routes_to_hybrid():
    today = date(2026, 12, 17)
    question = "窗口收到申请材料不齐，补正告知的期限怎么算？"
    plan = plan_query(QueryRequest(question=question), today=today)
    assert plan.intent == "general"
    assert plan.channels == ["hybrid"]
    backend = make_backend()
    engine = WikiQAEngine(backend, FakeLLM(), QAConfig())
    answer = engine.answer(QueryRequest(question=question), today=today)
    assert "hybrid" in answer.retrieval.channels_used
    assert answer.status in {"answered", "answered_with_caveats"}


def test_graph_evidence_unrelated_to_question_is_filtered_before_prompt():
    backend = make_backend()
    backend.graph_facts = [
        GraphFact.model_validate(
            {
                "subject": "示例办理流程",
                "subject_type": "Procedure",
                "relation": "related_to",
                "object": "示例受理机关",
                "object_type": "Concept",
                "evidence": [
                    {
                        "source_id": "src-unrelated",
                        "source_title": "无关条例",
                        "regulation_name": "无关条例",
                        "provision_number": "第九十九条",
                        "official_url": "https://example.invalid/sources/src-unrelated",
                        "excerpt": "第九十九条 与问题毫不相干的其他领域管理事项。",
                        "location": {"page": 1, "heading": "第九十九条"},
                        "validity": {"status": "effective", "effective_from": "2020-01-01"},
                    }
                ],
            }
        )
    ]
    backend.graph_paths = []
    llm = FakeLLM()
    engine = WikiQAEngine(backend, llm, QAConfig())
    answer = engine.answer(
        QueryRequest(question="示例办理流程与示例受理机关有什么关系？"),
        today=date(2026, 12, 17),
    )
    assert "hybrid" in answer.retrieval.channels_used
    assert all(ev.source_id != "src-unrelated" for ev in answer.citations)
    assert "src-unrelated" not in llm.calls[0][-1]["content"]
