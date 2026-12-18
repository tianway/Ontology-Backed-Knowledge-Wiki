"""Regression tests for explicit Chinese regulation + provision query anchors.

All titles/sources here are synthetic fixtures used only to test plumbing;
they are not real legal material.
"""

from __future__ import annotations

from datetime import date

from helpers import FakeLLM, make_backend
from qa.answer import WikiQAEngine
from qa.config import QAConfig
from qa.grounding import (
    build_query_anchor,
    evidence_matches_anchor,
    filter_evidence_for_anchor,
)
from qa.models import QueryRequest
from qa.retrieval import extract_provision_numbers, extract_regulation_titles


SOURCES = [
    {"id": "src-xz", "title": "中华人民共和国行政许可法"},
    {"id": "src-cf", "title": "中华人民共和国行政处罚法"},
    {"id": "src-sx", "title": "陕西省行政执法监督条例"},
]


def _anchor(question: str, sources=SOURCES, provision_numbers=None):
    return build_query_anchor(
        question,
        provision_numbers
        if provision_numbers is not None
        else extract_provision_numbers(question),
        regulation_titles=extract_regulation_titles(question),
        sources=sources,
    )


def test_bracketed_exact_chinese_regulation_with_chinese_article_number():
    anchor = _anchor("《中华人民共和国行政许可法》第三十二条的规定是什么？")
    assert anchor is not None
    assert anchor.source_ids == frozenset({"src-xz"})
    assert anchor.provision_keys == frozenset({"32"})
    assert "行政许可法" in anchor.aliases


def test_bracketed_exact_chinese_regulation_with_arabic_article_number():
    anchor = _anchor("《中华人民共和国行政许可法》第32条的规定是什么？")
    assert anchor is not None
    assert anchor.source_ids == frozenset({"src-xz"})
    assert anchor.provision_keys == frozenset({"32"})
    arabic = _anchor(
        "《中华人民共和国行政许可法》第 32 条的规定是什么？",
        provision_numbers=["第 32 条"],
    )
    assert arabic is not None and arabic.provision_keys == frozenset({"32"})


def test_shaanxi_bracketed_exact_title_resolves_without_type_error():
    anchor = _anchor("《陕西省行政执法监督条例》第二条有什么要求？")
    assert anchor is not None
    assert anchor.source_ids == frozenset({"src-sx"})
    assert anchor.provision_keys == frozenset({"2"})


def test_unbracketed_or_abbreviated_title_still_anchors():
    for question in (
        "中华人民共和国行政许可法第三十二条的规定是什么？",
        "行政许可法第三十二条的规定是什么？",
    ):
        anchor = _anchor(question)
        assert anchor is not None, question
        assert anchor.source_ids == frozenset({"src-xz"})
        assert anchor.provision_keys == frozenset({"32"})


def test_missing_article_number_returns_no_anchor():
    assert _anchor("《中华人民共和国行政许可法》规定了什么？") is None
    assert _anchor("《中华人民共和国行政许可法》的规定是什么？", provision_numbers=[]) is None


def test_multi_regulation_queries_return_no_anchor():
    assert (
        _anchor(
            "《中华人民共和国行政许可法》第三十二条与《中华人民共和国行政处罚法》第四十二条分别规定什么？"
        )
        is None
    )
    # One bracketed title and one unbracketed title still count as multi-regulation.
    assert (
        _anchor("《中华人民共和国行政许可法》第三十二条和行政处罚法第四十二条有什么区别？")
        is None
    )
    # Two unknown/different titles do not collapse into one anchor.
    assert (
        _anchor(
            "《不存在的甲条例》第一条和《不存在的乙条例》第二条",
            provision_numbers=["第一条"],
        )
        is None
    )


def test_unknown_single_regulation_anchor_rejects_other_sources():
    anchor = _anchor("《不存在的条例》第二条规定了什么？", provision_numbers=["第二条"])
    assert anchor is not None
    assert anchor.source_ids == frozenset()
    assert anchor.provision_keys == frozenset({"2"})

    class _Ev:
        def __init__(self, source_id, title, provision):
            self.source_id = source_id
            self.regulation_name = title
            self.source_title = title
            self.provision_number = provision
            self.location = {}

    real = _Ev("src-xz", "中华人民共和国行政许可法", "第二条")
    kept, rejected = filter_evidence_for_anchor([real], anchor)
    assert kept == [] and len(rejected) == 1
    assert evidence_matches_anchor(real, anchor)[0] is False


def test_version_marked_titles_with_same_core_identity_are_isolated():
    versioned = [
        {"id": "src-current", "title": "示例现行条例"},
        {"id": "src-old", "title": "示例旧版条例"},
        {"id": "src-server", "title": "示例其他条例"},
    ]
    current = _anchor("《示例现行条例》第二条规定了什么？", sources=versioned)
    assert current is not None
    assert current.source_ids == frozenset({"src-current"})
    assert current.identity == "示例条例"

    old = _anchor("《示例旧版条例》第二条规定了什么？", sources=versioned)
    assert old is not None
    assert old.source_ids == frozenset({"src-old"})

    # An explicit version title must not accept evidence titled with the
    # other version via title fallback when source_id is missing.
    class _Ev:
        def __init__(self, title, provision="第二条"):
            self.source_id = None
            self.regulation_name = title
            self.source_title = title
            self.provision_number = provision
            self.location = {}

    assert evidence_matches_anchor(_Ev("示例现行条例"), current) == (True, "")
    assert evidence_matches_anchor(_Ev("示例旧版条例"), current)[0] is False
    assert evidence_matches_anchor(_Ev("示例旧版条例"), old) == (True, "")


def test_anchor_rejects_wrong_provision_and_source():
    anchor = _anchor("《中华人民共和国行政许可法》第三十二条的规定是什么？")
    assert anchor is not None

    class _Ev:
        def __init__(self, source_id, title, provision):
            self.source_id = source_id
            self.regulation_name = title
            self.source_title = title
            self.provision_number = provision
            self.location = {}

    right = _Ev("src-xz", "中华人民共和国行政许可法", "第三十二条")
    wrong_provision = _Ev("src-xz", "中华人民共和国行政许可法", "第三十三条")
    wrong_source = _Ev("src-cf", "中华人民共和国行政处罚法", "第三十二条")
    assert evidence_matches_anchor(right, anchor) == (True, "")
    kept, rejected = filter_evidence_for_anchor([right, wrong_provision, wrong_source], anchor)
    assert kept == [right]
    assert len(rejected) == 2


def test_retrieval_filters_same_article_from_other_regulations():
    """Two regulations sharing Article 2 text: explicit title keeps only its own."""
    shared = "第二条 示例申请应当在十个工作日内提出。"
    backend = make_backend()
    # Add a second source whose Article 2 has identical text.
    from qa.models import Evidence

    other = Evidence(
        source_id="src-other",
        source_title="示例其他条例",
        regulation_name="示例其他条例",
        provision_number="第二条",
        official_url="https://example.invalid/sources/src-other",
        excerpt=shared,
        location={"page": 1, "heading": "第二条"},
    )
    anon = Evidence(
        source_id="src-new",
        source_title="示例现行条例",
        regulation_name="示例现行条例",
        provision_number="第二条",
        official_url="https://example.invalid/sources/src-new",
        excerpt=shared,
        location={"page": 1, "heading": "第二条"},
    )
    backend.source_chunks[1].text = shared
    extra = backend.source_chunks[1].model_copy(deep=True)
    extra.source_id = "src-other"
    extra.source_title = "示例其他条例"
    extra.regulation_name = "示例其他条例"
    extra.official_url = "https://example.invalid/sources/src-other"
    extra.chunk_id = "src-other-chunk-2"
    backend.source_chunks.append(extra)
    backend.sources.append(
        {
            "id": "src-other",
            "title": "示例其他条例",
            "official_url": "https://example.invalid/sources/src-other",
            "validity": {"status": "effective", "effective_from": "2023-01-01"},
        }
    )
    # Sanity: evidence objects are filterable by the explicit anchor.
    anchor = build_query_anchor(
        "《示例现行条例》第二条规定了什么？",
        ["第二条"],
        regulation_titles=["示例现行条例"],
        sources=backend.list_sources(),
    )
    assert anchor is not None
    assert anchor.source_ids == frozenset({"src-new"})
    kept, rejected = filter_evidence_for_anchor([anon, other], anchor)
    assert [ev.source_id for ev in kept] == ["src-new"]
    assert [ev.source_id for ev, _reason in rejected] == ["src-other"]

    engine = WikiQAEngine(backend, FakeLLM(), QAConfig())
    answer = engine.answer(
        QueryRequest(question="《示例现行条例》第二条规定了什么？"),
        today=date(2026, 12, 17),
    )
    cited_sources = {ev.source_id for ev in answer.citations}
    assert "src-other" not in cited_sources
    assert cited_sources <= {"src-new"}
