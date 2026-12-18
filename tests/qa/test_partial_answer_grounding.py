"""Regression tests: partially supported answers must not leak unsupported claims.

Synthetic fixtures only; FakeLLM is an offline deterministic test double, not
a real model.
"""

from __future__ import annotations

from datetime import date

import pytest

from helpers import (
    FakeLLM,
    HashingEmbedder,
    evidence_ids_from_prompt,
    make_backend,
)
from qa.answer import INSUFFICIENT_SUMMARY, VectorRAGEngine, WikiQAEngine
from qa.api_adapter import answer_to_api_payload
from qa.config import QAConfig
from qa.llm import ModelCallError
from qa.models import QueryRequest


FAKE_CLAIM = "申请人一定能获赔999999元。"
GROUNDED_CLAIM = "示例申请应当在十个工作日内提出。"


def _mixed_responder(messages):
    ids = evidence_ids_from_prompt(messages)
    return {
        "summary": FAKE_CLAIM,
        "claims": [
            {"text": GROUNDED_CLAIM, "kind": "finding", "section": "general", "evidence_ids": [ids[0]]},
            {"text": FAKE_CLAIM, "kind": "recommendation", "section": "general", "evidence_ids": ["E999"]},
        ],
        "uncertainty": {"insufficient_evidence": False},
    }


@pytest.mark.parametrize("approach", ["wiki", "vector"])
def test_mixed_answer_does_not_leak_unsupported_claim_into_summary(approach):
    backend = make_backend()
    llm = FakeLLM(_mixed_responder)
    if approach == "wiki":
        engine = WikiQAEngine(backend, llm, QAConfig())
    else:
        engine = VectorRAGEngine(backend, llm, QAConfig(), embedder=HashingEmbedder())
    answer = engine.answer(
        QueryRequest(question="《示例现行条例》第一条规定了什么？"),
        today=date(2026, 12, 17),
    )
    assert answer.status == "answered_with_caveats"
    assert FAKE_CLAIM not in answer.summary
    assert GROUNDED_CLAIM in answer.summary
    assert answer.summary == GROUNDED_CLAIM

    # Per-claim marking is preserved: first supported, second rejected.
    assert [c.supported for c in answer.claims] == [True, False]
    assert answer.claims[1].evidence == []
    assert "E999" in answer.claims[1].metadata.get("invalid_evidence_ids", [])
    unsupported_notices = [n for n in answer.notices if n.kind == "unsupported_claim"]
    assert unsupported_notices
    assert "C2" in unsupported_notices[-1].claim_ids

    payload = answer_to_api_payload(answer)
    assert payload["status"] == "answered_with_caveats"
    assert payload["answer"] == answer.summary
    assert FAKE_CLAIM not in payload["answer"]
    assert [c["confidence"] for c in payload["claims"]] == ["supported", "insufficient_evidence"]
    assert payload["validity_notice"] != "current_effective"
    assert payload["validity_notice"] == "insufficient_evidence"


@pytest.mark.parametrize("approach", ["wiki", "vector"])
def test_mixed_answer_with_empty_evidence_claim_does_not_keep_confident_summary(approach):
    backend = make_backend()

    def responder(messages):
        ids = evidence_ids_from_prompt(messages)
        return {
            "summary": f"{GROUNDED_CLAIM}{FAKE_CLAIM}",
            "claims": [
                {"text": GROUNDED_CLAIM, "kind": "finding", "section": "general", "evidence_ids": [ids[0]]},
                {"text": FAKE_CLAIM, "kind": "recommendation", "section": "general", "evidence_ids": []},
            ],
            "uncertainty": {"insufficient_evidence": False},
        }

    llm = FakeLLM(responder)
    if approach == "wiki":
        engine = WikiQAEngine(backend, llm, QAConfig())
    else:
        engine = VectorRAGEngine(backend, llm, QAConfig(), embedder=HashingEmbedder())
    answer = engine.answer(
        QueryRequest(question="《示例现行条例》第一条规定了什么？"),
        today=date(2026, 12, 17),
    )
    assert answer.status == "answered_with_caveats"
    assert FAKE_CLAIM not in answer.summary
    assert answer.summary == GROUNDED_CLAIM
    assert [c.supported for c in answer.claims] == [True, False]
    payload = answer_to_api_payload(answer)
    assert payload["validity_notice"] != "current_effective"


def test_grounded_fully_supported_answer_keeps_model_summary_and_current_effective():
    backend = make_backend()

    def responder(messages):
        ids = evidence_ids_from_prompt(messages)
        return {
            "summary": "有证据支持的示例摘要。",
            "claims": [
                {"text": GROUNDED_CLAIM, "kind": "finding", "section": "general", "evidence_ids": [ids[0]]}
            ],
            "uncertainty": {"insufficient_evidence": False},
        }

    engine = WikiQAEngine(backend, FakeLLM(responder), QAConfig())
    answer = engine.answer(
        QueryRequest(question="《示例现行条例》第一条规定了什么？"),
        today=date(2026, 12, 17),
    )
    assert answer.status == "answered"
    assert answer.summary == "有证据支持的示例摘要。"
    assert answer_to_api_payload(answer)["validity_notice"] == "current_effective"


@pytest.mark.parametrize("approach", ["wiki", "vector"])
def test_model_call_error_does_not_report_current_effective(approach):
    backend = make_backend()
    llm = FakeLLM(lambda messages: ModelCallError("endpoint down"))
    if approach == "wiki":
        engine = WikiQAEngine(backend, llm, QAConfig())
    else:
        engine = VectorRAGEngine(backend, llm, QAConfig(), embedder=HashingEmbedder())
    answer = engine.answer(
        QueryRequest(question="《示例现行条例》第一条规定了什么？"),
        today=date(2026, 12, 17),
    )
    assert answer.status == "error"
    payload = answer_to_api_payload(answer)
    assert payload["validity_notice"] != "current_effective"
    assert payload["validity_notice"] == "insufficient_evidence"


def test_case_facts_requiring_verification_do_not_trigger_summary_replacement():
    from helpers import case_responder

    backend = make_backend()
    engine = WikiQAEngine(backend, FakeLLM(case_responder), QAConfig())
    answer = engine.answer(
        QueryRequest(question="如果示例申请逾期了，应当如何办理？"),
        today=date(2026, 12, 17),
    )
    assert answer.status in {"answered", "answered_with_caveats"}
    assert answer.summary == "Structured analysis of the fictional scenario based on retrieved evidence."
    assert answer.case_analysis is not None
    assert any(c.requires_verification for c in answer.case_analysis.facts_to_verify)


def test_only_unsupported_claims_still_refuse_certain_summary():
    backend = make_backend()

    def responder(messages):
        return {
            "summary": FAKE_CLAIM,
            "claims": [
                {"text": FAKE_CLAIM, "kind": "recommendation", "section": "general", "evidence_ids": ["E999"]}
            ],
            "uncertainty": {"insufficient_evidence": False},
        }

    engine = WikiQAEngine(backend, FakeLLM(responder), QAConfig())
    answer = engine.answer(
        QueryRequest(question="《示例现行条例》第一条规定了什么？"),
        today=date(2026, 12, 17),
    )
    assert answer.status == "insufficient_evidence"
    assert answer.summary == INSUFFICIENT_SUMMARY
    assert FAKE_CLAIM not in answer.summary
    payload = answer_to_api_payload(answer)
    assert payload["validity_notice"] == "insufficient_evidence"
    assert FAKE_CLAIM not in payload["answer"]
