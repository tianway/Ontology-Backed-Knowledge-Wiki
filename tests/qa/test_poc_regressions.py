from __future__ import annotations

import re
from datetime import date

import pytest

from helpers import (
    FakeLLM,
    HashingEmbedder,
    approved_question_dict,
    evidence_ids_from_prompt,
    make_answer,
    make_backend,
    make_question,
)
from qa.answer import INSUFFICIENT_SUMMARY, VectorRAGEngine, WikiQAEngine
from qa.api_adapter import answer_to_api_payload
from qa.config import QAConfig
from qa.eval_data import EvaluationDataError, validate_questions
from qa.evaluate import EvaluationRunner
from qa.models import (
    AnswerClaim,
    EvaluationEvidenceSpec,
    EvaluationQuestion,
    Evidence,
    QueryOptions,
    QueryRequest,
    ValidityInfo,
)
from qa.memory_backend import InMemoryKnowledgeBackend
from qa.scoring import match_expected_evidence, score_answer


# ---------------------------------------------------------------------------
# 1. Validity determination and Wiki/baseline consistency
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("status", ["repealed", "已废止", "draft"])
def test_current_query_with_repealed_or_draft_start_date_is_not_in_force(status):
    validity = ValidityInfo(status=status, effective_from=date(2020, 1, 1))
    current = validity.determine(date(2026, 12, 17), historical=False)
    assert current.determination == "not_in_force"


@pytest.mark.parametrize(
    ("status", "expected"),
    [("repealed", "unknown"), ("已废止", "unknown"), ("draft", "not_in_force")],
)
def test_historical_query_with_incomplete_end_date_is_unknown_or_not_in_force(status, expected):
    validity = ValidityInfo(status=status, effective_from=date(2020, 1, 1))
    historical = validity.determine(date(2021, 6, 1), historical=True)
    assert historical.determination == expected


def test_validity_complete_and_incomplete_intervals():
    complete = ValidityInfo(
        status="amended",
        effective_from=date(2018, 1, 1),
        effective_to=date(2023, 1, 1),
    )
    assert complete.determine(date(2020, 6, 1), historical=True).determination == "in_force"
    assert complete.determine(date(2026, 12, 17), historical=False).determination == "not_in_force"

    # Active status, incomplete start/end dates.
    active_from_only = ValidityInfo(status="effective", effective_from=date(2020, 1, 1))
    assert active_from_only.determine(date(2026, 12, 17), historical=False).determination == "in_force"
    assert active_from_only.determine(date(2020, 6, 1), historical=True).determination == "in_force"
    assert active_from_only.determine(date(2019, 1, 1), historical=True).determination == "not_in_force"

    active_to_only = ValidityInfo(status="effective", effective_to=date(2027, 1, 1))
    assert active_to_only.determine(date(2026, 12, 17), historical=False).determination == "in_force"
    assert active_to_only.determine(date(2020, 6, 1), historical=True).determination == "unknown"
    assert active_to_only.determine(date(2028, 1, 1), historical=False).determination == "not_in_force"

    # Inactive status, incomplete start/end dates.
    inactive_from_only = ValidityInfo(status="repealed", effective_from=date(2020, 1, 1))
    assert inactive_from_only.determine(date(2026, 12, 17), historical=False).determination == "not_in_force"
    assert inactive_from_only.determine(date(2021, 6, 1), historical=True).determination == "unknown"
    assert inactive_from_only.determine(date(2019, 1, 1), historical=True).determination == "not_in_force"

    inactive_to_only = ValidityInfo(status="repealed", effective_to=date(2023, 1, 1))
    assert inactive_to_only.determine(date(2026, 12, 17), historical=False).determination == "not_in_force"
    assert inactive_to_only.determine(date(2021, 6, 1), historical=True).determination == "unknown"

    unknown_status = ValidityInfo(effective_from=date(2020, 1, 1))
    assert unknown_status.determine(date(2026, 12, 17), historical=False).determination == "unknown"
    assert unknown_status.determine(date(2021, 6, 1), historical=True).determination == "unknown"


def _validity_backend(status: str) -> InMemoryKnowledgeBackend:
    validity = {"status": status, "effective_from": "2020-01-01"}
    evidence = {
        "source_id": "src-valid",
        "source_title": "示例效力条例",
        "regulation_name": "示例效力条例",
        "provision_number": "第一条",
        "official_url": "https://example.invalid/sources/src-valid",
        "excerpt": "示例申请应当在十个工作日内提出。",
        "location": {"heading": "第一条", "page": 1},
        "validity": validity,
    }
    return InMemoryKnowledgeBackend(
        pages=[
            {
                "page_id": "concept-validity",
                "title": "示例效力程序",
                "page_type": "concept",
                "body": "示例效力程序用于说明示例申请期限。",
                "claims": [
                    {
                        "claim_id": "c-valid",
                        "text": "示例申请应当在十个工作日内提出。",
                        "evidence": [evidence],
                        "validity": validity,
                    }
                ],
                "validity": validity,
            }
        ],
        source_chunks=[
            {
                "chunk_id": "src-valid-chunk-1",
                "source_id": "src-valid",
                "source_title": "示例效力条例",
                "regulation_name": "示例效力条例",
                "provision_number": "第一条",
                "official_url": "https://example.invalid/sources/src-valid",
                "text": "第一条 示例申请应当在十个工作日内提出。",
                "location": {"page": 1, "heading": "第一条"},
                "validity": validity,
            }
        ],
        sources=[
            {
                "id": "src-valid",
                "title": "示例效力条例",
                "official_url": "https://example.invalid/sources/src-valid",
                "validity": validity,
            }
        ],
        source_documents=[
            {
                "source_id": "src-valid",
                "title": "示例效力条例",
                "regulation_name": "示例效力条例",
                "official_url": "https://example.invalid/sources/src-valid",
                "validity": validity,
                "text": "第一条 示例申请应当在十个工作日内提出。",
            }
        ],
        metadata={"index_revision": "idx-validity-001", "wiki_revision": "rev-validity-001"},
    )


def _validity_answers(status: str, query_date: date | None = None):
    backend = _validity_backend(status)
    wiki_llm = FakeLLM()
    vector_llm = FakeLLM()
    wiki_engine = WikiQAEngine(backend, wiki_llm, QAConfig())
    vector_engine = VectorRAGEngine(
        backend, vector_llm, QAConfig(), embedder=HashingEmbedder()
    )
    if query_date is None:
        request = QueryRequest(question="示例申请期限是多久？")
    else:
        request = QueryRequest(
            question="示例申请期限是多久？",
            options=QueryOptions(query_date=query_date),
        )
    wiki_answer = wiki_engine.answer(request, today=date(2026, 12, 17))
    vector_answer = vector_engine.answer(request, today=date(2026, 12, 17))
    return (wiki_answer, wiki_llm), (vector_answer, vector_llm)


@pytest.mark.parametrize("status", ["repealed", "已废止", "draft"])
def test_wiki_and_baseline_agree_current_invalid_status_is_insufficient(status):
    for answer, llm in _validity_answers(status):
        assert answer.status == "insufficient_evidence"
        assert answer.summary == INSUFFICIENT_SUMMARY
        assert answer.citations == []
        assert llm.calls == []
        payload = answer_to_api_payload(answer)
        assert payload["validity_notice"] == "insufficient_evidence"
        assert payload["validity_notice"] != "current_effective"


@pytest.mark.parametrize("status", ["repealed", "已废止"])
def test_wiki_and_baseline_agree_historical_incomplete_status_is_unknown(status):
    for answer, llm in _validity_answers(status, query_date=date(2021, 6, 1)):
        assert answer.status == "answered_with_caveats"
        assert any(n.kind == "unknown_validity" for n in answer.notices)
        assert answer.citations
        assert len(llm.calls) == 1
        payload = answer_to_api_payload(answer)
        assert payload["validity_notice"] == "unknown_validity"


def test_wiki_and_baseline_agree_historical_draft_is_insufficient():
    for answer, llm in _validity_answers("draft", query_date=date(2021, 6, 1)):
        assert answer.status == "insufficient_evidence"
        assert answer.summary == INSUFFICIENT_SUMMARY
        assert answer.citations == []
        assert llm.calls == []
        assert answer_to_api_payload(answer)["validity_notice"] == "insufficient_evidence"


# ---------------------------------------------------------------------------
# 2. No substantive claims / placeholders / unsourced wiki / graph facts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fictional", [False, True])
@pytest.mark.parametrize(
    "claims",
    [
        [],
        [
            {
                "text": "示例申请应当在十个工作日内提出。",
                "kind": "finding",
                "section": "general",
                "evidence_ids": ["E999"],
            }
        ],
    ],
)
def test_zero_claims_or_only_invalid_refs_do_not_keep_confident_summary(fictional, claims):
    backend = make_backend()

    def responder(messages):
        return {
            "summary": "TEST CERTAIN CONCLUSION",
            "claims": claims,
            "uncertainty": {"insufficient_evidence": False},
        }

    llm = FakeLLM(responder)
    engine = WikiQAEngine(backend, llm, QAConfig())
    answer = engine.answer(
        QueryRequest(
            question="示例申请期限是多久？",
            options=QueryOptions(is_fictional_case=fictional),
        ),
        today=date(2026, 12, 17),
    )
    assert answer.status == "insufficient_evidence"
    assert answer.summary == INSUFFICIENT_SUMMARY
    assert "TEST CERTAIN CONCLUSION" not in answer.summary
    assert answer.citations == []
    assert any(n.kind == "insufficient_evidence" for n in answer.notices)
    payload = answer_to_api_payload(answer)
    assert payload["validity_notice"] == "insufficient_evidence"
    assert payload["validity_notice"] != "current_effective"


def test_pending_verification_claims_are_not_substantive_support():
    backend = make_backend()

    def responder(messages):
        return {
            "summary": "TEST CERTAIN CONCLUSION",
            "claims": [
                {
                    "text": "示例申请逾期提交。",
                    "kind": "key_fact",
                    "section": "key_facts",
                    "evidence_ids": [],
                    "requires_verification": True,
                },
                {
                    "text": "需要核实是否申请延期。",
                    "kind": "fact_to_verify",
                    "section": "facts_to_verify",
                    "evidence_ids": [],
                    "requires_verification": True,
                },
            ],
            "uncertainty": {"insufficient_evidence": False},
        }

    llm = FakeLLM(responder)
    engine = WikiQAEngine(backend, llm, QAConfig())
    answer = engine.answer(
        QueryRequest(
            question="如果示例申请逾期了，应当如何办理？",
            options=QueryOptions(is_fictional_case=True),
        ),
        today=date(2026, 12, 17),
    )
    assert answer.status == "insufficient_evidence"
    assert answer.summary == INSUFFICIENT_SUMMARY
    assert "TEST CERTAIN CONCLUSION" not in answer.summary
    assert answer.citations == []
    payload = answer_to_api_payload(answer)
    assert payload["validity_notice"] == "insufficient_evidence"


def test_model_claim_citing_only_non_substantive_evidence_is_refused():
    backend = make_backend()

    def responder(messages):
        user = messages[-1]["content"]
        blocks = re.split(r"\n\s*\n", user)
        bad_id = None
        for block in blocks:
            if "provenance_warning" in block:
                match = re.search(r"^\[(E\d+)\]", block, flags=re.MULTILINE)
                if match:
                    bad_id = match.group(1)
                    break
        assert bad_id is not None, "expected a non-substantive wiki chunk in the prompt"
        return {
            "summary": "TEST CERTAIN CONCLUSION",
            "claims": [
                {
                    "text": "示例申请应当在十个工作日内提出。",
                    "kind": "finding",
                    "section": "general",
                    "evidence_ids": [bad_id],
                }
            ],
            "uncertainty": {"insufficient_evidence": False},
        }

    llm = FakeLLM(responder)
    engine = WikiQAEngine(backend, llm, QAConfig())
    answer = engine.answer(
        QueryRequest(question="示例申请期限是多久？"),
        today=date(2026, 12, 17),
    )
    assert answer.status == "insufficient_evidence"
    assert answer.summary == INSUFFICIENT_SUMMARY
    assert answer.claims
    assert all(not claim.supported for claim in answer.claims)
    assert answer_to_api_payload(answer)["validity_notice"] == "insufficient_evidence"


def test_unsourced_wiki_self_description_does_not_count_as_support():
    backend = InMemoryKnowledgeBackend(
        pages=[
            {
                "page_id": "concept-unsourced",
                "title": "示例无来源概念",
                "page_type": "concept",
                "body": "示例无来源概念的自述内容。",
                "claims": [
                    {
                        "claim_id": "c-unsourced",
                        "text": "示例无来源概念应当在十个工作日内提出。",
                    }
                ],
            }
        ],
        metadata={"index_revision": "idx-unsourced", "wiki_revision": "rev-unsourced"},
    )
    llm = FakeLLM()
    engine = WikiQAEngine(backend, llm, QAConfig())
    answer = engine.answer(
        QueryRequest(question="什么是示例无来源概念？"),
        today=date(2026, 12, 17),
    )
    assert answer.status == "insufficient_evidence"
    assert answer.summary == INSUFFICIENT_SUMMARY
    assert answer.citations == []
    assert llm.calls == []
    assert answer_to_api_payload(answer)["validity_notice"] == "insufficient_evidence"


def test_locationless_graph_fact_does_not_count_as_support():
    backend = InMemoryKnowledgeBackend(
        graph_facts=[
            {
                "subject": "示例办理流程",
                "subject_type": "Procedure",
                "relation": "filed_with",
                "object": "示例受理机关",
                "object_type": "Concept",
                "evidence": [
                    {
                        "source_id": "src-graph",
                        "source_title": "示例图来源",
                        "regulation_name": "示例图来源",
                        "official_url": "https://example.invalid/sources/src-graph",
                        "excerpt": "示例办理流程送交示例受理机关。",
                        "location": {},
                    }
                ],
            }
        ],
        metadata={"index_revision": "idx-graph", "wiki_revision": "rev-graph"},
    )
    llm = FakeLLM()
    engine = WikiQAEngine(backend, llm, QAConfig())
    answer = engine.answer(
        QueryRequest(question="示例办理流程与示例受理机关有什么关系？"),
        today=date(2026, 12, 17),
    )
    assert answer.status == "insufficient_evidence"
    assert answer.summary == INSUFFICIENT_SUMMARY
    assert answer.citations == []
    assert llm.calls == []
    assert answer_to_api_payload(answer)["validity_notice"] == "insufficient_evidence"


def test_conflict_notice_is_preserved_when_model_returns_no_supported_claim():
    backend = make_backend(include_conflict_page=True)

    def responder(messages):
        return {
            "summary": "TEST CERTAIN CONCLUSION",
            "claims": [],
            "uncertainty": {"insufficient_evidence": False},
        }

    engine = WikiQAEngine(backend, FakeLLM(responder), QAConfig())
    answer = engine.answer(
        QueryRequest(question="什么是示例冲突期限？"),
        today=date(2026, 12, 17),
    )
    assert answer.status == "insufficient_evidence"
    assert answer.summary == INSUFFICIENT_SUMMARY
    assert any(n.kind == "conflict" for n in answer.notices)
    assert any(n.kind == "insufficient_evidence" for n in answer.notices)
    payload = answer_to_api_payload(answer)
    assert payload["validity_notice"] == "insufficient_evidence"
    assert payload["conflicts"]
    assert "conflict" in payload["uncertainty_flags"]
    assert "insufficient_evidence" in payload["uncertainty_flags"]


def test_git_merged_wiki_claim_enters_prompt_but_citations_keep_original_excerpt():
    backend = make_backend()
    page = next(p for p in backend.pages if p.page_id == "concept-demo-application")
    edited_text = "经 Git 合并编辑：示例申请应当在七个工作日内提出。"
    page.claims[0].text = edited_text

    llm = FakeLLM()
    engine = WikiQAEngine(backend, llm, QAConfig())
    answer = engine.answer(
        QueryRequest(question="什么是示例申请程序？"),
        today=date(2026, 12, 17),
    )
    prompt = llm.calls[0][-1]["content"]
    assert edited_text in prompt
    assert "示例申请应当在十个工作日内提出。" in prompt
    assert answer.citations
    citation = answer.citations[0]
    assert citation.excerpt == "示例申请应当在十个工作日内提出。"
    assert edited_text not in (citation.excerpt or "")
    assert citation.source_id == "src-new"
    assert citation.provision_number == "第一条"


# ---------------------------------------------------------------------------
# 3. Approved-question refusal and scoring corrections
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"expected_evidence": []},
        {"expected_evidence": [{}]},
        {"expected_evidence": [{"source_id": " ", "provision_number": " "}]},
        {"expected_answer": "[UNREVIEWED DRAFT — NOT VALIDATED] reviewer to populate"},
        {"expected_answer": "TBD"},
        {"expected_answer": "待验证占位答案"},
    ],
)
def test_approved_question_rejects_empty_evidence_and_placeholder_answers(overrides):
    with pytest.raises(Exception):
        EvaluationQuestion.model_validate(approved_question_dict(**overrides))


@pytest.mark.parametrize(
    "overrides",
    [
        {"expected_evidence": []},
        {"expected_answer": "[UNREVIEWED DRAFT] reviewer to populate"},
        {"expected_answer": "TBD"},
        {"expected_answer": "待验证占位答案"},
        {"expected_evidence": [{"source_id": "A"}]},
    ],
)
def test_validation_and_runner_refuse_approved_question_without_traceable_evidence(overrides):
    # Bypass constructor validation with model_copy to exercise the
    # validation gate that protects evaluation runs from bad approved data.
    update = dict(overrides)
    if "expected_evidence" in update:
        update["expected_evidence"] = [
            EvaluationEvidenceSpec.model_validate(item)
            for item in update["expected_evidence"]
        ]
    bad = make_question().model_copy(update=update)
    report = validate_questions([bad])
    assert not report.valid

    backend = make_backend()
    wiki_engine = WikiQAEngine(backend, FakeLLM(), QAConfig())
    vector_engine = VectorRAGEngine(
        backend, FakeLLM(), QAConfig(), embedder=HashingEmbedder()
    )
    runner = EvaluationRunner(wiki_engine, vector_engine)
    with pytest.raises(EvaluationDataError):
        runner.run([bad])


def _scoring_evidence(
    *,
    evidence_id: str = "E1",
    source_id: str,
    source_title: str,
    regulation_name: str,
    provision_number: str,
    page: int,
    excerpt: str = "相同条文文本。",
    official_url: str | None = None,
) -> Evidence:
    return Evidence(
        evidence_id=evidence_id,
        source_id=source_id,
        source_title=source_title,
        regulation_name=regulation_name,
        provision_number=provision_number,
        official_url=official_url or f"https://example.invalid/sources/{source_id}",
        excerpt=excerpt,
        location={"page": page},
        validity=ValidityInfo(
            status="effective",
            effective_from=date(2020, 1, 1),
            as_of=date(2026, 12, 17),
            determination="in_force",
        ),
        retrieval_channel="provision_lookup",
    )


def _scoring_answer(evidence: Evidence, *, retrieved: list[Evidence] | None = None):
    claim = AnswerClaim(
        claim_id="C1",
        text="示例申请应当在十个工作日内提出。",
        kind="basis",
        section="general",
        evidence=[evidence],
        evidence_ids=[evidence.evidence_id or "E1"],
        supported=True,
    )
    return make_answer(
        summary="示例申请应当在十个工作日内提出。",
        claims=[claim],
        citations=[evidence],
        retrieved=retrieved if retrieved is not None else [evidence],
        query_plan={"intent": "provision_lookup"},
    )


def _article1_question(**overrides):
    return make_question(
        id="q-scoring-repro",
        question="《示例A条例》第一条规定了什么？",
        expected_answer="示例申请应当在十个工作日内提出。",
        expected_evidence=[
            {
                "source_id": "A",
                "regulation_name": "示例A条例",
                "provision_number": "Article 1",
                "official_url": "https://example.invalid/sources/A",
                "location": {"page": 1},
            }
        ],
        **overrides,
    )


def test_scoring_rejects_same_source_wrong_provision_and_location_with_same_text():
    question = _article1_question()
    wrong = _scoring_evidence(
        source_id="A",
        source_title="示例A条例",
        regulation_name="示例A条例",
        provision_number="Article 99",
        page=99,
        excerpt="示例申请应当在十个工作日内提出。",
    )
    answer = _scoring_answer(wrong)
    result = score_answer(
        question,
        answer,
        corpus_sources=[
            {
                "id": "A",
                "title": "示例A条例",
                "official_url": "https://example.invalid/sources/A",
            }
        ],
    )
    assert result.scores.citation_location == pytest.approx(0.0)
    # The claim cites substantive evidence, but it is the wrong provision;
    # expected-evidence coverage is tracked separately in details.
    assert result.scores.evidence_support == pytest.approx(1.0)
    assert result.details.get("claims_with_expected_evidence") == 0
    assert result.error_category == "retrieval_miss"
    assert "Retrieved evidence covered 0 of 1" in (result.error_reason or "")
    assert match_expected_evidence(question.expected_evidence[0], wrong) == 0.0


@pytest.mark.parametrize(
    "actual_kwargs",
    [
        {"provision_number": "Article 99", "page": 1},
        {"provision_number": "Article 1", "page": 99},
    ],
)
def test_scoring_same_source_wrong_provision_or_location_is_retrieval_miss(actual_kwargs):
    question = _article1_question()
    wrong = _scoring_evidence(
        source_id="A",
        source_title="示例A条例",
        regulation_name="示例A条例",
        **actual_kwargs,
    )
    result = score_answer(
        question,
        _scoring_answer(wrong),
        corpus_sources=[{"id": "A", "title": "示例A条例"}],
    )
    assert result.scores.citation_location == pytest.approx(0.0)
    assert result.scores.evidence_support == pytest.approx(1.0)
    assert result.details.get("claims_with_expected_evidence") == 0
    assert result.error_category == "retrieval_miss"


@pytest.mark.parametrize(
    "wrong_kwargs",
    [
        {"provision_number": "Article 99", "page": 1},
        {"provision_number": "Article 1", "page": 99},
    ],
)
def test_scoring_correct_retrieval_but_wrong_citation_is_citation_error(wrong_kwargs):
    question = _article1_question()
    correct = _scoring_evidence(
        source_id="A",
        source_title="示例A条例",
        regulation_name="示例A条例",
        provision_number="Article 1",
        page=1,
    )
    wrong = _scoring_evidence(
        source_id="A",
        source_title="示例A条例",
        regulation_name="示例A条例",
        **wrong_kwargs,
    )
    answer = _scoring_answer(wrong, retrieved=[correct])
    result = score_answer(
        question,
        answer,
        corpus_sources=[{"id": "A", "title": "示例A条例"}],
    )
    assert result.error_category == "citation_error"
    assert result.scores.citation_location == pytest.approx(0.0)
    assert result.scores.evidence_support == pytest.approx(1.0)
    assert result.details.get("claims_with_expected_evidence") == 0
    assert "Cited evidence covered 0 of 1" in (result.error_reason or "")


def test_scoring_correct_answer_is_positive_control():
    question = _article1_question()
    correct = _scoring_evidence(
        source_id="A",
        source_title="示例A条例",
        regulation_name="示例A条例",
        provision_number="Article 1",
        page=1,
    )
    result = score_answer(
        question,
        _scoring_answer(correct),
        corpus_sources=[{"id": "A", "title": "示例A条例"}],
    )
    assert result.error_category == "none"
    assert result.scores.citation_location == pytest.approx(1.0)
    assert result.scores.evidence_support == pytest.approx(1.0)


def test_scoring_rejects_identical_text_impersonating_cross_document_source():
    question = make_question(
        id="q-cross-document",
        category="cross_document",
        question="不同条例对相同条文的规定是什么？",
        expected_answer="相同条文文本。",
        is_cross_document=True,
        expected_evidence=[
            {
                "source_id": "A",
                "regulation_name": "示例A条例",
                "provision_number": "Article 1",
                "official_url": "https://example.invalid/sources/A",
                "location": {"page": 1},
            },
            {
                "source_id": "B",
                "regulation_name": "示例B条例",
                "provision_number": "Article 1",
                "official_url": "https://example.invalid/sources/B",
                "location": {"page": 1},
            },
        ],
    )
    impersonator = _scoring_evidence(
        source_id="C",
        source_title="示例C条例",
        regulation_name="示例C条例",
        provision_number="Article 1",
        page=1,
        excerpt="相同条文文本。",
    )
    result = score_answer(
        question,
        _scoring_answer(impersonator),
        corpus_sources=[
            {"id": "A", "title": "示例A条例"},
            {"id": "B", "title": "示例B条例"},
            {"id": "C", "title": "示例C条例"},
        ],
    )
    assert all(
        match_expected_evidence(spec, impersonator) == 0.0
        for spec in question.expected_evidence
    )
    assert result.scores.cross_document_coverage == pytest.approx(0.0)
    assert result.scores.citation_location == pytest.approx(0.0)
    assert result.scores.evidence_support == pytest.approx(1.0)
    assert result.details.get("claims_with_expected_evidence") == 0
    assert result.error_category == "retrieval_miss"


def test_scoring_cross_document_positive_control_requires_each_source():
    question = make_question(
        id="q-cross-document-ok",
        category="cross_document",
        question="不同条例对相同条文的规定是什么？",
        expected_answer="相同条文文本。",
        is_cross_document=True,
        expected_evidence=[
            {
                "source_id": "A",
                "regulation_name": "示例A条例",
                "provision_number": "Article 1",
                "official_url": "https://example.invalid/sources/A",
                "location": {"page": 1},
            },
            {
                "source_id": "B",
                "regulation_name": "示例B条例",
                "provision_number": "Article 1",
                "official_url": "https://example.invalid/sources/B",
                "location": {"page": 1},
            },
        ],
    )
    ev_a = _scoring_evidence(
        evidence_id="E1",
        source_id="A",
        source_title="示例A条例",
        regulation_name="示例A条例",
        provision_number="Article 1",
        page=1,
    )
    ev_b = _scoring_evidence(
        evidence_id="E2",
        source_id="B",
        source_title="示例B条例",
        regulation_name="示例B条例",
        provision_number="Article 1",
        page=1,
    )
    claims = [
        AnswerClaim(
            claim_id="C1",
            text="相同条文文本。",
            kind="basis",
            section="general",
            evidence=[ev_a],
            evidence_ids=["E1"],
            supported=True,
        ),
        AnswerClaim(
            claim_id="C2",
            text="相同条文文本。",
            kind="basis",
            section="general",
            evidence=[ev_b],
            evidence_ids=["E2"],
            supported=True,
        ),
    ]
    answer = make_answer(
        summary="相同条文文本。",
        claims=claims,
        citations=[ev_a, ev_b],
        retrieved=[ev_a, ev_b],
        query_plan={"intent": "cross_document"},
    )
    result = score_answer(
        question,
        answer,
        corpus_sources=[
            {"id": "A", "title": "示例A条例"},
            {"id": "B", "title": "示例B条例"},
        ],
    )
    assert result.error_category == "none"
    assert result.scores.cross_document_coverage == pytest.approx(1.0)
    assert result.scores.citation_location == pytest.approx(1.0)
    assert result.scores.evidence_support == pytest.approx(1.0)

