from __future__ import annotations

import re
from pathlib import Path

import pytest

from backend.errors import ParseFailure
from backend.parsing import detect_format, detect_provision_number, parse_document
from okw_backend_test_helpers import (
    make_docx,
    make_pdf,
    make_scanned_pdf,
    make_settings,
    write_md,
    write_txt,
)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def test_detect_provision_numbers_english_and_chinese():
    assert detect_provision_number("Article 5 The applicant shall submit Form A.")[0] == "Article 5"
    assert detect_provision_number("第五条 申请条件")[0] == "第五条"
    assert detect_provision_number("第十二条之一 附则")[0] == "第十二条之一"
    assert detect_provision_number("This is a normal paragraph.")[0] is None


def test_txt_parse_retains_locations_and_provisions(workspace: Path):
    path = workspace / "docs" / "sample.txt"
    write_txt(
        path,
        "Test Administrative Procedure Regulation\n\n"
        "Article 1 This regulation applies to fictional test procedures.\n\n"
        "Article 2 Applicants shall submit Form A within 15 working days.\n\n"
        "Article 3 The competent authority shall decide within 20 working days.\n",
    )
    doc = parse_document(path, "src_aaaaaaaaaaaa")
    assert doc.format == "txt"
    assert doc.parse_status == "ok"
    assert doc.ocr_status == "not_needed"
    assert [p.number for p in doc.provisions] == ["Article 1", "Article 2", "Article 3"]
    assert len(doc.chunks) == 4
    assert all(chunk.location.get("paragraph") is not None for chunk in doc.chunks)
    for chunk in doc.chunks:
        assert chunk.source_id == "src_aaaaaaaaaaaa"
        assert 0 <= chunk.location["char_start"] < chunk.location["char_end"] <= len(doc.text)
        assert _norm(chunk.text) in _norm(doc.text)
        assert chunk.chunk_id.startswith("chk_")
    assert doc.provisions[1].text.startswith("Article 2")
    assert doc.provisions[1].location["provision_number"] == "Article 2"

    # Stable chunk IDs on repeat parse.
    doc2 = parse_document(path, "src_aaaaaaaaaaaa")
    assert [c.chunk_id for c in doc.chunks] == [c.chunk_id for c in doc2.chunks]


def test_txt_supports_gb18030_and_chinese_provisions(workspace: Path):
    path = workspace / "docs" / "cn.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        "测试条例\n\n第一条 为了规范测试程序，制定本条例。\n\n第二条 申请人应当提交申请表。\n".encode("gb18030")
    )
    doc = parse_document(path, "src_bbbbbbbbbbbb")
    assert doc.parse_status == "ok"
    assert "第一条" in doc.text
    assert [p.number for p in doc.provisions] == ["第一条", "第二条"]
    assert all(c.location.get("paragraph") for c in doc.chunks)


def test_markdown_parse_retains_headings_and_provisions(workspace: Path):
    path = workspace / "docs" / "sample.md"
    write_md(path)
    doc = parse_document(path, "src_cccccccccccc")
    assert doc.format == "markdown"
    assert doc.parse_status == "ok"
    assert [p.number for p in doc.provisions] == ["Article 1", "Article 2"]
    chunk = doc.chunks[0]
    assert "Test Markdown Regulation" in chunk.location.get("heading", "")
    assert chunk.location.get("paragraph") is not None
    assert "char_start" in chunk.location and "char_end" in chunk.location
    assert any("Chapter I" in str(c.location.get("heading")) for c in doc.chunks)
    assert "Article 1" in doc.text


def test_docx_parse_retains_headings_paragraphs_and_tables(workspace: Path):
    path = make_docx(workspace / "docs" / "sample.docx")
    doc = parse_document(path, "src_dddddddddddd")
    assert doc.format == "docx"
    assert doc.parse_status == "ok"
    assert [p.number for p in doc.provisions] == ["Article 1", "Article 2"]
    assert any("Test DOCX Regulation" in str(c.location.get("heading", "")) for c in doc.chunks)
    assert "Form A" in doc.text and "15 working days" in doc.text
    assert any("table row" in str(c.location.get("description", "")) for c in doc.chunks)
    assert all(c.location.get("paragraph") is not None for c in doc.chunks)
    assert all(0 <= c.location["char_start"] < c.location["char_end"] for c in doc.chunks)


def test_pdf_text_parse_retains_pages(workspace: Path):
    path = make_pdf(workspace / "docs" / "sample.pdf")
    doc = parse_document(path, "src_eeeeeeeeeeee")
    assert doc.format == "pdf"
    assert doc.parse_status == "ok"
    assert doc.ocr_status == "not_needed"
    assert doc.page_count == 2
    pages = {c.location.get("page") for c in doc.chunks}
    assert pages == {1, 2}
    assert "Form A" in doc.text
    assert all(c.location.get("page") in {1, 2} for c in doc.chunks)
    assert all(not c.ocr for c in doc.chunks)


def test_scanned_pdf_ocr_is_applied_and_traceable(workspace: Path):
    path = make_scanned_pdf(workspace / "docs" / "scanned.pdf")
    doc = parse_document(path, "src_ffffffffffff", settings=make_settings(workspace))
    assert doc.format == "pdf"
    assert doc.parse_status == "ok", doc.errors
    assert doc.ocr_status == "applied"
    assert doc.ocr_pages == [1]
    assert "form b" in doc.text.lower()
    assert "applicant" in doc.text.lower()
    ocr_chunks = [c for c in doc.chunks if c.ocr]
    assert ocr_chunks
    assert all(c.location.get("page") == 1 and c.location.get("ocr") is True for c in ocr_chunks)
    assert doc.metadata.get("ocr_engine", "").startswith("rapidocr-onnxruntime")


def test_scanned_pdf_without_ocr_is_surfaced_as_failure(workspace: Path):
    path = make_scanned_pdf(workspace / "docs" / "scanned.pdf")
    settings = make_settings(workspace, ocr_enabled=False)
    doc = parse_document(path, "src_ffffffffffff", settings=settings)
    assert doc.parse_status == "failed"
    assert doc.ocr_status == "failed"
    assert doc.errors and any(e.get("stage") == "ocr" for e in doc.errors)
    assert doc.chunks == []


def test_corrupt_pdf_raises_parse_failure(workspace: Path):
    path = workspace / "docs" / "corrupt.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"%PDF-1.4 this is not a real pdf")
    with pytest.raises(ParseFailure) as exc_info:
        parse_document(path, "src_123456789abc")
    assert "PDF" in str(exc_info.value) or "pdf" in str(exc_info.value)


def test_empty_txt_is_reported_as_parse_failure(workspace: Path):
    path = workspace / "docs" / "empty.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n   \n", encoding="utf-8")
    doc = parse_document(path, "src_123456789abc")
    assert doc.parse_status == "failed"
    assert doc.errors


def test_unsupported_format_is_rejected(workspace: Path):
    path = workspace / "docs" / "page.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("<html><body>not supported</body></html>", encoding="utf-8")
    with pytest.raises(ParseFailure):
        detect_format(path)
    with pytest.raises(ParseFailure):
        parse_document(path, "src_123456789abc")


def test_long_text_splits_into_overlapping_chunks(workspace: Path):
    path = workspace / "docs" / "long.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    sentence = "The applicant shall submit the required materials to the competent authority. "
    path.write_text(sentence * 40, encoding="utf-8")
    settings = make_settings(workspace, chunk_size=300, chunk_overlap=40)
    doc = parse_document(path, "src_123456789abc", settings=settings)
    assert len(doc.chunks) > 1
    assert all(len(c.text) <= 320 for c in doc.chunks)
    # No content silently lost: last chunk contains the final sentence ending.
    assert doc.chunks[-1].text.rstrip().endswith("authority.")
    ids = [c.chunk_id for c in doc.chunks]
    assert len(ids) == len(set(ids))


def test_txt_single_newline_adjacent_provisions_english_and_chinese(tmp_path: Path):
    english = tmp_path / "adjacent_en.txt"
    english.write_text(
        "Application Procedure Regulation\n\n"
        "Article 1 Applicants must submit a form.\n"
        "Article 2 The authority decides within 5 days.\n",
        encoding="utf-8",
    )
    doc = parse_document(english, "src_adjacent001")
    assert doc.parse_status == "ok"
    assert [p.number for p in doc.provisions] == ["Article 1", "Article 2"]
    assert doc.provisions[0].text == "Article 1 Applicants must submit a form."
    assert doc.provisions[1].text == "Article 2 The authority decides within 5 days."
    assert doc.provisions[0].location["line_start"] == 3
    assert doc.provisions[0].location["line_end"] == 3
    assert doc.provisions[1].location["line_start"] == 4
    assert doc.provisions[1].location["line_end"] == 4
    for provision in doc.provisions:
        loc = provision.location
        assert doc.text[loc["char_start"] : loc["char_end"]] == provision.text
    chunk_by_provision = {c.provision_number: c for c in doc.chunks if c.provision_number}
    assert set(chunk_by_provision) == {"Article 1", "Article 2"}
    assert chunk_by_provision["Article 1"].text == "Article 1 Applicants must submit a form."
    assert chunk_by_provision["Article 1"].location["line_start"] == 3
    assert chunk_by_provision["Article 2"].location["line_start"] == 4
    assert "Article 2" not in chunk_by_provision["Article 1"].text

    chinese = tmp_path / "adjacent_zh.txt"
    chinese.write_text(
        "申请办理条例\n\n"
        "第一条 申请人应当提交申请表。\n"
        "第二条 主管机关应当在五日内作出决定。\n",
        encoding="utf-8",
    )
    zh = parse_document(chinese, "src_adjacent002")
    assert zh.parse_status == "ok"
    assert [p.number for p in zh.provisions] == ["第一条", "第二条"]
    assert zh.provisions[0].text == "第一条 申请人应当提交申请表。"
    assert zh.provisions[1].text == "第二条 主管机关应当在五日内作出决定。"
    assert zh.provisions[0].location["line_start"] == 3
    assert zh.provisions[1].location["line_start"] == 4
    for provision in zh.provisions:
        loc = provision.location
        assert zh.text[loc["char_start"] : loc["char_end"]] == provision.text
    zh_chunks = {c.provision_number: c for c in zh.chunks if c.provision_number}
    assert zh_chunks["第一条"].location["line_start"] == 3
    assert zh_chunks["第二条"].location["line_start"] == 4
    assert "第二条" not in zh_chunks["第一条"].text


def test_txt_chapter_heading_does_not_join_previous_provision(tmp_path: Path):
    path = tmp_path / "chapters.txt"
    path.write_text(
        "Title\n\nIntro paragraph.\n"
        "Article 1 First rule.\ncontinued line of article one.\n"
        "Article 2 Second rule.\n\nChapter II\nArticle 3 Third rule.\n",
        encoding="utf-8",
    )
    doc = parse_document(path, "src_chapter001")
    assert [p.number for p in doc.provisions] == ["Article 1", "Article 2", "Article 3"]
    assert doc.provisions[1].text == "Article 2 Second rule."
    assert doc.provisions[2].location["heading"] == "Chapter II"
    assert doc.provisions[0].location["line_start"] == 4
    assert doc.provisions[0].location["line_end"] == 5
