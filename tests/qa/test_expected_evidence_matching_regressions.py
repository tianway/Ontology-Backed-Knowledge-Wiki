"""Regression tests for expected-evidence matching and error classification.

Synthetic fixtures only.
"""

from __future__ import annotations

from datetime import date

import pytest

from helpers import make_answer, make_question
from qa.models import AnswerClaim, EvaluationEvidenceSpec, Evidence, ValidityInfo
from qa.scoring import match_expected_evidence, score_answer


def _spec(**overrides) -> EvaluationEvidenceSpec:
    base = {
        "source_id": "A",
        "regulation_name": "示例A条例",
        "provision_number": "第三条",
        "official_url": "https://example.invalid/sources/A",
    }
    base.update(overrides)
    return EvaluationEvidenceSpec.model_validate(base)


def _ev(**overrides) -> Evidence:
    base = {
        "source_id": "A",
        "source_title": "示例A条例",
        "regulation_name": "示例A条例",
        "provision_number": "第三条",
        "official_url": "https://example.invalid/sources/A",
        "excerpt": None,
        "location": {},
    }
    base.update(overrides)
    return Evidence(**base)


def _evidence_preview(ev: Evidence) -> Evidence:
    return ev.model_copy(
        update={
            "evidence_id": "E1",
            "validity": ValidityInfo(
                status="effective",
                effective_from=date(2020, 1, 1),
                as_of=date(2026, 12, 17),
                determination="in_force",
            ),
        }
    )


def _question(**overrides):
    base = {
        "id": "q-matching",
        "question": "《示例A条例》第三条规定了什么？",
        "category": "provision_lookup",
        "expected_answer": "示例申请应当在十个工作日内提出。",
        "expected_evidence": [
            {
                "source_id": "A",
                "regulation_name": "示例A条例",
                "provision_number": "第三条",
                "official_url": "https://example.invalid/sources/A",
            }
        ],
    }
    base.update(overrides)
    return make_question(**base)


def _score(question, evidence: Evidence):
    evidence = _evidence_preview(evidence)
    claim = AnswerClaim(
        claim_id="C1",
        text="示例申请应当在十个工作日内提出。",
        kind="basis",
        section="general",
        evidence=[evidence],
        evidence_ids=["E1"],
        supported=True,
    )
    answer = make_answer(
        summary="示例申请应当在十个工作日内提出。",
        claims=[claim],
        citations=[evidence],
        retrieved=[evidence],
        query_plan={"intent": "provision_lookup"},
    )
    return score_answer(
        question,
        answer,
        corpus_sources=[
            {"id": "A", "title": "示例A条例", "official_url": "https://example.invalid/sources/A"}
        ],
    )


def test_antonym_excerpt_is_not_a_full_match():
    expected = _spec(excerpt="第三条 申请人应当提交申请材料。")
    actual = _ev(excerpt="第三条 申请人无需提交申请材料。")
    assert match_expected_evidence(expected, actual) == 0.0


def test_bare_article_label_does_not_match_full_expected_excerpt():
    expected = _spec(excerpt="第三条 申请人应当提交申请材料。")
    actual = _ev(excerpt="第三条")
    assert match_expected_evidence(expected, actual) == 0.0


def test_different_numbers_are_not_a_full_match():
    expected = _spec(excerpt="第三条 申请人应当在十五个工作日内提出申请。")
    actual = _ev(excerpt="第三条 申请人应当在三十个工作日内提出申请。")
    assert match_expected_evidence(expected, actual) == 0.0


def test_reasonable_excerpt_format_differences_still_match():
    expected = _spec(excerpt="第三条 申请人应当提交申请材料。")
    for actual_excerpt in (
        "第三条，申请人应当提交申请材料",
        "第 三 条  申请人应当提交申请材料。",
        "申请人应当提交申请材料。",
        "第三条 申请人应当提交申请材料。\r\n",
        "第3条 申请人应当提交申请材料。",
    ):
        assert match_expected_evidence(expected, _ev(excerpt=actual_excerpt)) == 1.0, actual_excerpt
    # Actual chunk longer than the expected excerpt (contains it) still matches.
    assert (
        match_expected_evidence(
            _spec(excerpt="申请人应当提交申请材料。"),
            _ev(excerpt="第三条 申请人应当提交申请材料，并附身份证明。"),
        )
        == 1.0
    )


def test_exact_character_location_is_a_full_match():
    expected = _spec(location={"char_start": 0, "char_end": 10})
    actual = _ev(location={"char_start": 0, "char_end": 10})
    assert match_expected_evidence(expected, actual) == 1.0


def test_same_paragraph_but_disjoint_character_range_is_not_a_match():
    expected = _spec(
        location={"paragraph": 12, "char_start": 10, "char_end": 20}
    )
    actual = _ev(location={"paragraph": 12, "char_start": 120, "char_end": 250})
    assert match_expected_evidence(expected, actual) == 0.0


def test_expected_paragraph_cannot_be_replaced_by_arbitrary_tiny_offsets():
    expected = _spec(location={"paragraph": 12})
    actual = _ev(location={"char_start": 0, "char_end": 2}, excerpt="相同条文文本。")
    assert match_expected_evidence(expected, actual) == 0.0
    # Even without an excerpt, a tiny 0-2 range is not credible provenance.
    actual_no_excerpt = _ev(location={"char_start": 0, "char_end": 2}, excerpt=None)
    assert match_expected_evidence(expected, actual_no_excerpt) == 0.0


def test_vector_chunk_offset_location_remains_compatible_with_page_heading():
    expected = _spec(
        provision_number="第一条",
        location={"page": 1, "heading": "第一条"},
    )
    actual = _ev(
        provision_number="第一条",
        location={"chunk_index": 0, "char_start": 0, "char_end": 51},
        excerpt="第一条 示例申请应当在十个工作日内提出。\n第二条 申请材料包括示例申请表和身份证明，送交示例受理机关。",
    )
    assert match_expected_evidence(expected, actual) == 1.0


def test_antonym_excerpt_answer_is_categorized_as_citation_error_when_retrieval_was_correct():
    question = _question(
        expected_evidence=[
            {
                "source_id": "A",
                "regulation_name": "示例A条例",
                "provision_number": "第三条",
                "official_url": "https://example.invalid/sources/A",
                "location": {"paragraph": 12},
                "excerpt": "第三条 申请人应当提交申请材料。",
            }
        ]
    )
    correct = _evidence_preview(
        _ev(
            excerpt="第三条 申请人应当提交申请材料。",
            location={"paragraph": 12},
        )
    )
    wrong_excerpt = _evidence_preview(
        _ev(
            excerpt="第三条 申请人无需提交申请材料。",
            location={"paragraph": 12},
        )
    )
    claim = AnswerClaim(
        claim_id="C1",
        text="申请人应当提交申请材料。",
        kind="basis",
        section="general",
        evidence=[wrong_excerpt],
        evidence_ids=["E1"],
        supported=True,
    )
    answer = make_answer(
        summary="申请人应当提交申请材料。",
        claims=[claim],
        citations=[wrong_excerpt],
        retrieved=[correct],
        query_plan={"intent": "provision_lookup"},
    )
    result = score_answer(
        question,
        answer,
        corpus_sources=[
            {"id": "A", "title": "示例A条例", "official_url": "https://example.invalid/sources/A"}
        ],
    )
    assert result.error_category == "citation_error"
    assert result.scores.citation_location == pytest.approx(0.0)
    assert result.scores.evidence_support == pytest.approx(0.0)


def test_wrong_location_answer_is_categorized_as_retrieval_miss():
    question = _question(
        expected_evidence=[
            {
                "source_id": "A",
                "regulation_name": "示例A条例",
                "provision_number": "第三条",
                "official_url": "https://example.invalid/sources/A",
                "location": {"paragraph": 12},
            }
        ]
    )
    wrong = _evidence_preview(
        _ev(location={"paragraph": 1})
    )
    result = _score(question, wrong)
    assert result.error_category == "retrieval_miss"
    assert result.scores.citation_location == pytest.approx(0.0)


def test_correct_character_location_answer_scores_full_credit():
    question = _question(
        expected_evidence=[
            {
                "source_id": "A",
                "regulation_name": "示例A条例",
                "provision_number": "第三条",
                "official_url": "https://example.invalid/sources/A",
                "location": {"char_start": 0, "char_end": 10},
            }
        ]
    )
    correct = _ev(location={"char_start": 0, "char_end": 10})
    result = _score(question, correct)
    assert result.error_category == "none"
    assert result.scores.citation_location == pytest.approx(1.0)
    assert result.scores.evidence_support == pytest.approx(1.0)
