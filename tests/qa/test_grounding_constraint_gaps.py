"""Regression tests for explicit regulation/provision grounding gaps.

Synthetic fixtures only; FakeLLM / HashingEmbedder are offline test doubles.
"""

from __future__ import annotations

from datetime import date

import pytest

from helpers import (
    FakeLLM,
    HashingEmbedder,
    case_responder,
    evidence_ids_from_prompt,
    make_backend,
)
from qa.answer import VectorRAGEngine, WikiQAEngine
from qa.config import QAConfig, RetrievalConfig
from qa.grounding import (
    build_query_anchor,
    build_query_requirements,
    evidence_matches_anchor,
    requirement_trace_record,
)
from qa.models import QueryOptions, QueryRequest
from qa.retrieval import extract_provision_numbers, extract_regulation_titles

TODAY = date(2026, 12, 18)
HISTORICAL = date(2024, 1, 1)


def _engine(approach: str, backend, llm):
    if approach == "wiki":
        return WikiQAEngine(backend, llm, QAConfig())
    return VectorRAGEngine(backend, llm, QAConfig(), embedder=HashingEmbedder())


def _ask(approach: str, question: str, *, query_date: date | None = None):
    backend = make_backend()
    llm = FakeLLM()
    engine = _engine(approach, backend, llm)
    options = QueryOptions(query_date=query_date) if query_date else QueryOptions()
    answer = engine.answer(
        QueryRequest(question=question, options=options), today=TODAY
    )
    return answer, llm


def _gap_messages(answer) -> list[str]:
    return [n.message for n in answer.notices if n.kind == "evidence_gap"]


def _requirements(question: str, *, historical: bool = False):
    sources = make_backend().list_sources()
    return build_query_requirements(
        question,
        extract_provision_numbers(question),
        regulation_titles=extract_regulation_titles(question),
        sources=sources,
        historical=historical,
    )


# ---------------------------------------------------------------------------
# Grounding unit tests: pairing, historical version family, unknown title
# ---------------------------------------------------------------------------


def test_query_requirements_keep_explicit_pairs_not_cartesian_product():
    reqs = _requirements("《示例现行条例》第一条和《示例旧版条例》第二条规定了什么？")
    assert [requirement_trace_record(r)["regulation"] for r in reqs] == [
        "示例现行条例",
        "示例旧版条例",
    ]
    assert [r.anchor.source_ids for r in reqs] == [
        frozenset({"src-new"}),
        frozenset({"src-old"}),
    ]
    assert [r.provision_key for r in reqs] == ["1", "2"]
    # Neither (示例现行条例, 第二条) nor (示例旧版条例, 第一条) is requested.
    assert ("2" in reqs[0].anchor.provision_keys) is False
    assert reqs[1].anchor.provision_keys == frozenset({"2"})


def test_query_requirements_attach_multiple_provisions_to_one_regulation():
    reqs = _requirements("《示例现行条例》第一条和第九百九十九条规定了什么？")
    assert [(r.regulation_label, r.provision_key) for r in reqs] == [
        ("示例现行条例", "1"),
        ("示例现行条例", "999"),
    ]
    assert reqs[0].anchor.source_ids == frozenset({"src-new"})
    assert reqs[1].anchor.source_ids == frozenset({"src-new"})


def test_query_requirements_have_no_anchor_without_explicit_title_or_article():
    assert _requirements("示例申请期限是多久？") == []
    assert _requirements("《示例现行条例》规定了什么？") == []
    assert _requirements("第一条规定了什么？") == []


def test_unknown_single_regulation_anchor_rejects_titleless_evidence():
    anchor = build_query_anchor(
        "《并不存在的条例》第九百九十九条规定了什么？",
        ["第九百九十九条"],
        regulation_titles=["并不存在的条例"],
        sources=make_backend().list_sources(),
    )
    assert anchor is not None

    class _NoTitleEvidence:
        source_id = None
        regulation_name = None
        source_title = None
        provision_number = "第九百九十九条"
        location = {}

    ok, _reason = evidence_matches_anchor(_NoTitleEvidence(), anchor)
    assert ok is False


def test_historical_anchor_keeps_same_law_version_family_but_not_other_laws():
    sources = make_backend().list_sources()
    anchor = build_query_anchor(
        "《示例现行条例》第一条规定了什么？",
        ["第一条"],
        regulation_titles=["示例现行条例"],
        sources=sources,
        historical=True,
    )
    assert anchor is not None
    assert anchor.source_ids == frozenset({"src-new", "src-old"})
    assert anchor.provision_keys == frozenset({"1"})

    class _Ev:
        def __init__(self, source_id, title, provision):
            self.source_id = source_id
            self.regulation_name = title
            self.source_title = title
            self.provision_number = provision
            self.location = {}

    assert evidence_matches_anchor(_Ev("src-old", "示例旧版条例", "第一条"), anchor) == (True, "")
    assert evidence_matches_anchor(_Ev("src-old", "示例旧版条例", "第二条"), anchor)[0] is False
    assert evidence_matches_anchor(_Ev("src-other", "示例其他条例", "第一条"), anchor)[0] is False


# ---------------------------------------------------------------------------
# Complete miss: refuse without calling the model (current AND historical)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("approach", ["wiki", "vector"])
@pytest.mark.parametrize("query_date", [None, HISTORICAL])
def test_unknown_regulation_with_article_is_refused_without_model_call(approach, query_date):
    answer, llm = _ask(
        approach,
        "《并不存在的条例》第九百九十九条规定了什么？",
        query_date=query_date,
    )
    assert answer.status == "insufficient_evidence"
    assert answer.citations == []
    assert llm.calls == []
    assert all(ev.source_id != "src-new" for ev in answer.citations)
    messages = _gap_messages(answer)
    assert any("并不存在的条例" in m and "第九百九十九条" in m for m in messages)
    coverage = answer.retrieval.retrieval_params["query_coverage"]
    assert coverage["covered"] == []
    assert [item["provision_key"] for item in coverage["missing"]] == ["999"]
    assert answer.retrieval.retrieved_evidence == []


# ---------------------------------------------------------------------------
# Partial matches: report missing regulation/article and never full "answered"
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("approach", ["wiki", "vector"])
@pytest.mark.parametrize("query_date", [None, HISTORICAL])
def test_same_regulation_missing_article_reports_gap(approach, query_date):
    answer, llm = _ask(
        approach,
        "《示例现行条例》第一条和第九百九十九条规定了什么？",
        query_date=query_date,
    )
    assert answer.status == "answered_with_caveats"
    assert answer.status != "answered"
    assert len(llm.calls) == 1
    # Only the existing article is cited; nothing from another regulation or
    # another article of the same regulation leaks in.
    assert {(ev.source_id, ev.provision_number) for ev in answer.citations} == {
        ("src-new", "第一条")
    }
    messages = _gap_messages(answer)
    assert any("示例现行条例" in m and "第九百九十九条" in m for m in messages)
    assert not any("第九百九十九条" in m and "示例现行条例" not in m for m in messages)
    coverage = answer.retrieval.retrieval_params["query_coverage"]
    assert [item["provision_key"] for item in coverage["covered"]] == ["1"]
    assert [item["provision_key"] for item in coverage["missing"]] == ["999"]


@pytest.mark.parametrize("approach", ["wiki", "vector"])
@pytest.mark.parametrize("query_date", [None, HISTORICAL])
def test_cross_regulation_missing_article_does_not_borrow_other_regulation(approach, query_date):
    answer, llm = _ask(
        approach,
        "《示例现行条例》第一条和《并不存在的条例》第二条规定了什么？",
        query_date=query_date,
    )
    assert answer.status == "answered_with_caveats"
    assert answer.status != "answered"
    assert len(llm.calls) == 1
    # The 示例现行条例 第二条 chunk must NOT be used to fill the nonexistent
    # regulation's 第二条 (no cross-regulation substitution).
    assert {(ev.source_id, ev.provision_number) for ev in answer.citations} == {
        ("src-new", "第一条")
    }
    messages = _gap_messages(answer)
    assert any("并不存在的条例" in m and "第二条" in m for m in messages)
    coverage = answer.retrieval.retrieval_params["query_coverage"]
    assert [item["provision_key"] for item in coverage["missing"]] == ["2"]
    assert coverage["missing"][0]["identity"] == "并不存在的条例"


@pytest.mark.parametrize("approach", ["wiki", "vector"])
def test_multi_regulation_pairing_rejects_cross_paired_article(approach):
    # 《示例现行条例》第二条 exists and 《示例旧版条例》第一条 exists, but the
    # question explicitly pairs 现行条例 with 第二条 and 旧版条例 with 第一条.
    # Asking for 旧版条例's nonexistent 第二条 must not be satisfied by
    # 现行条例 第二条 or by 旧版条例 第一条.
    answer, llm = _ask(
        approach,
        "《示例现行条例》第一条和《示例旧版条例》第二条规定了什么？",
    )
    assert answer.status == "answered_with_caveats"
    assert answer.status != "answered"
    assert len(llm.calls) == 1
    assert {(ev.source_id, ev.provision_number) for ev in answer.citations} == {
        ("src-new", "第一条")
    }
    messages = _gap_messages(answer)
    assert any("示例旧版条例" in m and "第二条" in m for m in messages)
    missing = answer.retrieval.retrieval_params["query_coverage"]["missing"]
    assert [(item["regulation"], item["provision_key"]) for item in missing] == [
        ("示例旧版条例", "2")
    ]


def test_all_explicit_pairs_covered_is_answered_for_wiki_retrieval():
    answer, llm = _ask(
        "wiki",
        "《示例现行条例》第一条和第二条分别规定什么？",
    )
    assert answer.status == "answered"
    assert len(llm.calls) == 1
    assert {(ev.source_id, ev.provision_number) for ev in answer.citations} == {
        ("src-new", "第一条"),
        ("src-new", "第二条"),
    }
    assert _gap_messages(answer) == []
    coverage = answer.retrieval.retrieval_params["query_coverage"]
    assert coverage["missing"] == []
    assert [item["provision_key"] for item in coverage["covered"]] == ["1", "2"]


def test_all_explicit_pairs_covered_is_answered_for_vector_with_separate_chunks():
    # Default 800-char baseline chunks merge both articles of src-new into a
    # single chunk labeled 第一条; smaller chunks keep them as separate
    # retrievable provisions so both explicit pairs are genuinely covered.
    backend = make_backend()
    llm = FakeLLM()
    config = QAConfig(
        retrieval=RetrievalConfig(baseline_chunk_size=25, baseline_chunk_overlap=5)
    )
    engine = VectorRAGEngine(backend, llm, config, embedder=HashingEmbedder())
    answer = engine.answer(
        QueryRequest(question="《示例现行条例》第一条和第二条分别规定什么？"),
        today=TODAY,
    )
    assert answer.status == "answered"
    assert {(ev.source_id, ev.provision_number) for ev in answer.citations} == {
        ("src-new", "第一条"),
        ("src-new", "第二条"),
    }
    assert _gap_messages(answer) == []
    coverage = answer.retrieval.retrieval_params["query_coverage"]
    assert coverage["missing"] == []
    assert [item["provision_key"] for item in coverage["covered"]] == ["1", "2"]


def test_vector_default_chunk_merging_two_articles_reports_missing_second_article():
    # A single baseline chunk only has provision_number 第一条 even though its
    # text spans both articles; the second requested pair must still be reported
    # as uncovered instead of silently answered.
    answer, llm = _ask(
        "vector",
        "《示例现行条例》第一条和第二条分别规定什么？",
    )
    assert answer.status == "answered_with_caveats"
    assert len(llm.calls) == 1
    assert [(ev.source_id, ev.provision_number) for ev in answer.citations] == [
        ("src-new", "第一条")
    ]
    messages = _gap_messages(answer)
    assert any("示例现行条例" in m and "第二条" in m for m in messages)


# ---------------------------------------------------------------------------
# Historical queries: constraints stay enforced, valid old version is kept
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("approach", ["wiki", "vector"])
def test_historical_query_keeps_same_law_old_version_in_force(approach):
    answer, llm = _ask(
        approach,
        "《示例现行条例》第一条规定了什么？",
        query_date=date(2020, 6, 1),
    )
    assert answer.status == "answered"
    assert len(llm.calls) == 1
    assert {(ev.source_id, ev.provision_number) for ev in answer.citations} == {
        ("src-old", "第一条")
    }
    assert _gap_messages(answer) == []


@pytest.mark.parametrize("approach", ["wiki", "vector"])
def test_historical_query_missing_article_on_in_force_version_reports_gap(approach):
    # On 2020-06-01 only src-old (第一条) is in force; asking for 第二条 must
    # not fall back to the current src-new 第二条.
    answer, llm = _ask(
        approach,
        "《示例现行条例》第二条规定了什么？",
        query_date=date(2020, 6, 1),
    )
    assert answer.status == "insufficient_evidence"
    assert answer.citations == []
    assert llm.calls == []
    messages = _gap_messages(answer)
    assert any("示例现行条例" in m and "第二条" in m for m in messages)


# ---------------------------------------------------------------------------
# Final citation coverage (answer.py): model cites only part of retrieved pairs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("approach", ["wiki", "vector"])
def test_final_citations_not_covering_all_requested_pairs_reports_gap(approach):
    backend = make_backend()

    def partial_responder(messages):
        ids = evidence_ids_from_prompt(messages)
        user = messages[-1]["content"]
        article_one_ids = [
            eid
            for eid in ids
            if any(
                line.startswith(f"[{eid}]") and "十个工作日" in line
                for line in user.splitlines()
            )
        ]
        # Prompt blocks are multi-line; fall back to locating the block.
        if not article_one_ids:
            blocks = user.split("\n\n")
            for block in blocks:
                first_line = block.strip().splitlines()[0] if block.strip() else ""
                if first_line.startswith("[") and "十个工作日" in block:
                    article_one_ids.append(first_line.strip("[]"))
        cited = article_one_ids or ids[:1]
        return {
            "summary": "示例申请应当在十个工作日内提出。",
            "claims": [
                {
                    "text": "示例申请应当在十个工作日内提出。",
                    "kind": "finding",
                    "section": "general",
                    "evidence_ids": [cited[0]],
                }
            ],
            "uncertainty": {"insufficient_evidence": False},
        }

    llm = FakeLLM(partial_responder)
    if approach == "vector":
        engine = VectorRAGEngine(
            backend,
            llm,
            QAConfig(
                retrieval=RetrievalConfig(
                    baseline_chunk_size=25, baseline_chunk_overlap=5
                )
            ),
            embedder=HashingEmbedder(),
        )
    else:
        engine = _engine(approach, backend, llm)
    answer = engine.answer(
        QueryRequest(question="《示例现行条例》第一条和第二条分别规定什么？"),
        today=TODAY,
    )
    # Retrieval found both pairs (small separate chunks for the vector
    # baseline), so there is no retrieval gap; the model cited only the first
    # article, so final citation coverage must still flag 第二条.
    assert answer.retrieval.retrieval_params["query_coverage"]["missing"] == []
    assert answer.status == "answered_with_caveats"
    assert answer.status != "answered"
    assert {(ev.source_id, ev.provision_number) for ev in answer.citations} == {
        ("src-new", "第一条")
    }
    messages = _gap_messages(answer)
    assert any("示例现行条例" in m and "第二条" in m for m in messages)


# ---------------------------------------------------------------------------
# Non-anchored retrieval behaviour is preserved (concept / case / pure vector)
# ---------------------------------------------------------------------------


def test_concept_and_case_retrieval_unchanged_without_explicit_anchor():
    backend = make_backend()
    wiki_engine = WikiQAEngine(backend, FakeLLM(), QAConfig())
    concept = wiki_engine.answer(
        QueryRequest(question="什么是示例申请程序？"), today=TODAY
    )
    assert concept.status == "answered"
    assert concept.retrieval.channels_used == ["concept_pages"]
    assert "query_requirements" not in concept.retrieval.retrieval_params

    case = wiki_engine.answer(
        QueryRequest(question="如果示例申请逾期了，应当如何办理？"), today=TODAY
    )
    assert case.status in {"answered", "answered_with_caveats"}
    assert case.case_analysis is not None
    assert "query_requirements" not in case.retrieval.retrieval_params

    vector_llm = FakeLLM()
    vector_engine = VectorRAGEngine(
        backend, vector_llm, QAConfig(), embedder=HashingEmbedder()
    )
    vector = vector_engine.answer(
        QueryRequest(question="示例申请期限是多久？"), today=TODAY
    )
    assert vector.status in {"answered", "answered_with_caveats"}
    assert vector.citations
    assert vector.retrieval.retrieval_params["retrieval_mode"] == "baseline_chunk_index"
    assert "query_requirements" not in vector.retrieval.retrieval_params
