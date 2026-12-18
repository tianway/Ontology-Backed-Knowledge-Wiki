"""Independent DOCX provision-splitting regressions.

Covers soft line breaks inside one DOCX paragraph (provision + chapter +
in-paragraph list items), spaced article/chapter numbers, multi-paragraph
provisions/list paragraphs, and location traceability.
"""

from __future__ import annotations

import re
from pathlib import Path

from backend.parsing import detect_provision_number, is_chapter_heading, parse_document
from okw_backend_test_helpers import make_docx_with_soft_breaks, make_settings


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def test_spaced_provision_numbers_and_chapter_headings_are_recognized():
    assert detect_provision_number("第 三 条 内容") == ("第三条", "内容")
    assert detect_provision_number("第 十 二 条之一 附则") == ("第十二条之一", "附则")
    assert detect_provision_number("第 4 5 条 罚款") == ("第45条", "罚款")
    assert is_chapter_heading("第 六 章 法律责任")
    assert is_chapter_heading("第 六 章")
    assert is_chapter_heading("附 则")
    assert is_chapter_heading("附则")
    assert not is_chapter_heading("附则中规定的其他事项")


def test_docx_soft_breaks_split_provisions_chapters_and_lists(tmp_path: Path):
    path = make_docx_with_soft_breaks(
        tmp_path / "docs" / "soft_breaks.docx",
        [
            "第一条 为了规范罚款设定，制定本规定。",
            [
                "第二条  设定罚款应当遵循过罚相当原则。",
                "    第 三 条　设定罚款的限额为：",
                "　　（一）对公民设定的罚款不得超过一千元；",
                "　　（二）对法人或者其他组织设定的罚款不得超过三万元。",
            ],
            [
                "第 四 章 法律责任",
                "    第 四 条 违反本规定的，由有关部门责令改正：",
            ],
            "（一）责令限期改正；",
            "（二）给予警告。",
            "附 则",
            "第 五 条 本规定自公布之日起施行。",
        ],
    )
    doc = parse_document(path, "src_docxsplit01")

    assert doc.format == "docx"
    assert doc.parse_status == "ok"
    assert [p.number for p in doc.provisions] == [
        "第一条",
        "第二条",
        "第三条",
        "第四条",
        "第五条",
    ]

    by_number = {p.number: p for p in doc.provisions}
    # The intra-paragraph soft break must not let 第三条 leak into 第二条.
    assert "第 三 条" not in by_number["第二条"].text
    assert "第三条" not in by_number["第二条"].text
    assert "第三条" not in by_number["第二条"].heading
    assert by_number["第二条"].text.startswith("第二条")
    assert by_number["第三条"].text.startswith("第 三 条")
    # In-paragraph list items stay with their own provision.
    assert "（一）对公民设定的罚款不得超过一千元" in by_number["第三条"].text
    assert "（二）对法人或者其他组织设定的罚款不得超过三万元" in by_number["第三条"].text
    assert "第四条" not in by_number["第三条"].text

    # Chapter heading in the same DOCX paragraph is separated from both
    # neighboring provisions, and sets the heading for what follows.
    assert "第 四 章 法律责任" not in by_number["第三条"].text
    assert "第 四 章 法律责任" not in by_number["第四条"].text
    assert by_number["第四条"].location.get("heading") == "第 四 章 法律责任"
    assert by_number["第四条"].text.startswith("第 四 条")
    # Multi-paragraph list items remain part of 第四条.
    assert "（一）责令限期改正；" in by_number["第四条"].text
    assert "（二）给予警告。" in by_number["第四条"].text

    # Spaced 附 则 heading is standalone and does not join 第四条.
    assert "附 则" not in by_number["第四条"].text
    assert by_number["第五条"].location.get("heading") == "附 则"

    chapter_chunks = [c for c in doc.chunks if "第 四 章 法律责任" in c.text]
    assert len(chapter_chunks) == 1
    assert chapter_chunks[0].provision_number is None
    assert chapter_chunks[0].text == "第 四 章 法律责任"

    ending_chunks = [c for c in doc.chunks if "附 则" in c.text]
    assert len(ending_chunks) == 1
    assert ending_chunks[0].provision_number is None
    assert ending_chunks[0].text == "附 则"

    # Locations remain traceable to the original DOCX paragraph and chars.
    # 第二条 and 第三条 came from the same original DOCX paragraph.
    assert by_number["第二条"].location["paragraph"] == by_number["第三条"].location["paragraph"]
    assert by_number["第四条"].location["paragraph"] == chapter_chunks[0].location["paragraph"]
    assert by_number["第四条"].location["paragraph"] != by_number["第五条"].location["paragraph"]
    for number in ("第二条", "第三条"):
        loc = by_number[number].location
        assert doc.text[loc["char_start"] : loc["char_end"]] == by_number[number].text
    for provision in doc.provisions:
        loc = provision.location
        assert 0 <= loc["char_start"] < loc["char_end"] <= len(doc.text)
        assert _norm(doc.text[loc["char_start"] : loc["char_end"]]) == _norm(provision.text)

    # Every chunk maps to its declared extracted-text character range and the
    # chunks cover the text in order without non-whitespace gaps.
    cursor = 0
    for chunk in doc.chunks:
        loc = chunk.location
        assert 0 <= loc["char_start"] < loc["char_end"] <= len(doc.text)
        assert _norm(doc.text[loc["char_start"] : loc["char_end"]]) == _norm(chunk.text)
        assert not doc.text[cursor : loc["char_start"]].strip()
        cursor = max(cursor, loc["char_end"])
    assert not doc.text[cursor:].strip()


def test_docx_soft_break_regression_is_deterministic_across_reparse(tmp_path: Path):
    path = make_docx_with_soft_breaks(
        tmp_path / "docs" / "stable.docx",
        [
            "Article 1 First provision.",
            ["Article 2 Second provision.", "Article 3 Third provision."],
            "Article 4 Final provision.",
        ],
    )
    settings = make_settings(tmp_path)
    # Same source id re-parsed from the stored original produces identical
    # chunks and provisions (stable IDs and locations).
    first = parse_document(path, "src_docxsplit02", settings=settings)
    second = parse_document(path, "src_docxsplit02", settings=settings)
    assert [p.number for p in first.provisions] == ["Article 1", "Article 2", "Article 3", "Article 4"]
    assert [p.number for p in second.provisions] == [p.number for p in first.provisions]
    assert [c.chunk_id for c in second.chunks] == [c.chunk_id for c in first.chunks]
    assert [c.location for c in second.chunks] == [c.location for c in first.chunks]
    assert [p.location for p in second.provisions] == [p.location for p in first.provisions]
    assert first.provisions[1].text == "Article 2 Second provision."
    assert first.provisions[2].text == "Article 3 Third provision."
