from __future__ import annotations

from datetime import date

from helpers import FakeLLM, evidence_ids_from_prompt, make_backend
from qa.answer import WikiQAEngine
from qa.config import QAConfig
from qa.models import QueryOptions, QueryRequest, ValidityInfo


def test_validity_determination_rules():
    current = ValidityInfo(status="effective", effective_from=date(2023, 1, 1)).determine(
        date(2026, 12, 17), historical=False
    )
    assert current.determination == "in_force"
    before = ValidityInfo(status="effective", effective_from=date(2023, 1, 1)).determine(
        date(2020, 6, 1), historical=True
    )
    assert before.determination == "not_in_force"
    ended = ValidityInfo(
        status="amended", effective_from=date(2018, 1, 1), effective_to=date(2023, 1, 1)
    ).determine(date(2026, 12, 17), historical=False)
    assert ended.determination == "not_in_force"
    no_dates_current = ValidityInfo(status="effective").determine(date(2026, 12, 17), historical=False)
    assert no_dates_current.determination == "in_force"
    assert "dates are not recorded" in (no_dates_current.note or "")
    no_dates_historical = ValidityInfo(status="effective").determine(date(2020, 6, 1), historical=True)
    assert no_dates_historical.determination == "unknown"
    unknown = ValidityInfo().determine(date(2026, 12, 17), historical=False)
    assert unknown.determination == "unknown"
    repealed = ValidityInfo(status="repealed").determine(date(2026, 12, 17), historical=False)
    assert repealed.determination == "not_in_force"


def test_current_query_uses_current_version_and_filters_superseded():
    backend = make_backend()
    llm = FakeLLM()
    engine = WikiQAEngine(backend, llm, QAConfig())
    answer = engine.answer(
        QueryRequest(question="示例申请期限是多久？"),
        today=date(2026, 12, 17),
    )
    assert answer.legal_version_mode == "current"
    assert answer.historical_query is False
    cited_sources = {ev.source_id for ev in answer.citations if ev.source_id}
    assert "src-new" in cited_sources
    assert "src-old" not in cited_sources
    assert any(
        item.get("source_id") == "src-old" and "not in force" in str(item.get("reason"))
        for item in answer.retrieval.filtered_out
    )
    user_prompt = llm.calls[0][-1]["content"]
    assert "十五个工作日" not in user_prompt
    assert "十个工作日" in user_prompt


def test_historical_query_uses_version_in_force_on_requested_date():
    backend = make_backend()
    llm = FakeLLM()
    engine = WikiQAEngine(backend, llm, QAConfig())
    answer = engine.answer(
        QueryRequest(
            question="示例申请期限是多久？",
            options=QueryOptions(query_date=date(2020, 6, 1)),
        ),
        today=date(2026, 12, 17),
    )
    assert answer.historical_query is True
    assert answer.legal_version_mode == "historical"
    assert answer.query_date == date(2020, 6, 1)
    cited_sources = {ev.source_id for ev in answer.citations if ev.source_id}
    assert "src-old" in cited_sources
    assert "src-new" not in cited_sources
    assert any(n.kind == "historical_query" for n in answer.notices)
    user_prompt = llm.calls[0][-1]["content"]
    assert "2020-06-01" in user_prompt
    assert "十五个工作日" in user_prompt
    assert "十个工作日" not in user_prompt


def test_unknown_validity_is_reported_and_marks_answer_caveated():
    backend = make_backend(include_unknown_page=True)
    llm = FakeLLM()
    engine = WikiQAEngine(backend, llm, QAConfig())
    answer = engine.answer(
        QueryRequest(question="什么是示例未知效力概念？"),
        today=date(2026, 12, 17),
    )
    assert answer.status == "answered_with_caveats"
    assert any(n.kind == "unknown_validity" for n in answer.notices)
    assert answer.citations
    assert any(
        ev.validity and ev.validity.determination == "unknown" for ev in answer.citations
    )
    unknown_evidence = [
        ev for ev in answer.citations if ev.validity and ev.validity.determination == "unknown"
    ]
    assert all(ev.source_id == "src-unknown" for ev in unknown_evidence)
    user_prompt = llm.calls[0][-1]["content"]
    assert "[unknown_validity]" in user_prompt
    assert "validity: unknown" in user_prompt


def test_conflicting_claims_are_preserved_and_flagged():
    backend = make_backend(include_conflict_page=True)
    seen_messages: list[list[dict[str, str]]] = []

    def responder(messages):
        seen_messages.append(messages)
        ids = evidence_ids_from_prompt(messages)
        return {
            "summary": "Sources conflict on the deadline; both positions are shown.",
            "claims": [
                {
                    "text": "One source states ten working days.",
                    "section": "general",
                    "evidence_ids": [ids[0]],
                },
                {
                    "text": "Another source states twenty working days.",
                    "section": "general",
                    "evidence_ids": [ids[1]],
                },
            ],
            "uncertainty": {
                "conflict": True,
                "unknown_validity": False,
                "insufficient_evidence": False,
                "notes": ["sources conflict"],
            },
        }

    engine = WikiQAEngine(backend, FakeLLM(responder), QAConfig())
    answer = engine.answer(
        QueryRequest(question="什么是示例冲突期限？"),
        today=date(2026, 12, 17),
    )
    assert answer.status == "conflict"
    conflict_notices = [n for n in answer.notices if n.kind == "conflict"]
    assert conflict_notices
    assert set(conflict_notices[0].claim_ids) == {"conflict-a", "conflict-b"}
    assert len(answer.claims) == 2
    cited_sources = {ev.source_id for claim in answer.claims for ev in claim.evidence}
    assert {"src-new", "src-alt"} <= cited_sources
    prompt = seen_messages[0][-1]["content"]
    assert "Conflicts detected in retrieved evidence" in prompt
    assert "must be shown" in prompt


def test_conflict_evidence_excerpts_survive_prompt_and_answer():
    backend = make_backend(include_conflict_page=True)
    engine = WikiQAEngine(backend, FakeLLM(), QAConfig())
    answer = engine.answer(
        QueryRequest(question="什么是示例冲突期限？"),
        today=date(2026, 12, 17),
    )
    assert answer.status == "conflict"
    excerpts = [ev.excerpt for ev in answer.citations]
    assert any("十个工作日" in (e or "") for e in excerpts)
    assert any("二十个工作日" in (e or "") for e in excerpts)


def test_historical_provision_lookup_falls_back_to_hybrid_when_current_only():
    backend = make_backend()
    llm = FakeLLM()
    engine = WikiQAEngine(backend, llm, QAConfig())
    answer = engine.answer(
        QueryRequest(
            question="《示例现行条例》第一条规定了什么？",
            options=QueryOptions(query_date=date(2020, 6, 1)),
        ),
        today=date(2026, 12, 17),
    )
    assert "hybrid" in answer.retrieval.channels_used
    assert {ev.source_id for ev in answer.citations} == {"src-old"}
    assert answer.historical_query is True
    user_prompt = llm.calls[0][-1]["content"]
    assert "十五个工作日" in user_prompt
    assert "十个工作日" not in user_prompt


def test_missing_citation_fields_are_enriched_from_shared_source_registry():
    backend = make_backend()
    chunk = backend.source_chunks[0]
    chunk.source_title = None
    chunk.regulation_name = None
    chunk.official_url = None
    chunk.validity = None
    engine = WikiQAEngine(backend, FakeLLM(), QAConfig())
    answer = engine.answer(
        QueryRequest(question="《示例现行条例》第一条规定了什么？"),
        today=date(2026, 12, 17),
    )
    ev = answer.claims[0].evidence[0]
    assert ev.source_title == "示例现行条例"
    assert ev.regulation_name == "示例现行条例"
    assert ev.official_url == "https://example.invalid/sources/src-new"
    assert ev.validity is not None and ev.validity.determination == "in_force"


def test_every_supported_claim_has_traceable_citation_fields():
    backend = make_backend()
    engine = WikiQAEngine(backend, FakeLLM(), QAConfig())
    answer = engine.answer(
        QueryRequest(question="《示例现行条例》第一条规定了什么？"),
        today=date(2026, 12, 17),
    )
    for claim in answer.claims:
        if not claim.supported:
            continue
        assert claim.evidence
        for ev in claim.evidence:
            assert ev.regulation_name or ev.source_title
            assert ev.provision_number
            assert ev.official_url
            assert ev.excerpt
            assert ev.location
            assert ev.evidence_id
