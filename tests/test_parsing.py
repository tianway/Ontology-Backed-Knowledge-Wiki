"""通用文档标题、段落与字符区间定位测试。"""

from __future__ import annotations

import io

from backend.parsing import (
    detect_heading,
    is_heading_line,
    parse_document,
)


def write_tmp(tmp_path, name, data):
    path = tmp_path / name
    path.write_bytes(data if isinstance(data, bytes) else data.encode('utf-8'))
    return path


def assert_chunk_offsets(doc):
    text = doc.text
    for chunk in doc.chunks:
        loc = chunk.location
        assert 0 <= loc['char_start'] < loc['char_end'] <= len(text)
        snippet = text[loc['char_start']:loc['char_end']]
        assert snippet.strip()
        assert chunk.chunk_id.startswith('chk_')
        assert loc['section_id'] == chunk.section_id
        # 分块中的每个非空行都能在该字符区间内找到。
        for line in chunk.text.splitlines():
            if line.strip():
                assert line.strip() in snippet


def test_generic_heading_detection_and_no_domain_special_case():
    assert is_heading_line('1. 项目背景')
    assert is_heading_line('1.1 目标范围')
    assert is_heading_line('一、总体说明')
    assert is_heading_line('（二）实施步骤')
    assert is_heading_line('OVERVIEW')
    assert not is_heading_line('这是一段普通的正文，包含句号。')
    assert not is_heading_line('1. 这是一个很长的编号段落，' + '内容' * 40 + '。')
    assert not is_heading_line('')
    assert detect_heading('2.3 详细设计')[0] == '2.3 详细设计'
    assert detect_heading('普通段落')[0] is None
    # 不对特定领域措辞做固定分段。
    assert not is_heading_line('Article 5 The quick brown fox.')
    assert not is_heading_line('第5条 这是一段普通正文。')


def test_txt_generic_headings_paragraphs_and_offsets(tmp_path):
    content = (
        '1. 项目背景\n'
        '第一段正文说明。\n'
        '第二行补充说明。\n'
        '\n'
        '1.1 目标范围\n'
        '目标正文内容。\n'
        '\n'
        '一、实施步骤\n'
        '步骤一说明。\n'
        '步骤二说明。\n'
    )
    path = write_tmp(tmp_path, 'notes.txt', content)
    doc = parse_document(path, 'src_txt')
    assert doc.parse_status == 'ok'
    assert [s.title for s in doc.sections] == ['1. 项目背景', '1.1 目标范围', '一、实施步骤']
    assert [s.id for s in doc.sections] == ['sec_0001', 'sec_0002', 'sec_0003']
    assert len(doc.sections) == 3
    assert all(s.chunk_ids for s in doc.sections)
    assert not hasattr(doc, 'provisions')
    meta = doc.to_meta()
    assert meta['section_count'] == 3
    assert 'provision_count' not in meta
    assert_chunk_offsets(doc)
    assert any(c.heading == '1. 项目背景' for c in doc.chunks)
    assert any(c.location.get('line_start') == 1 for c in doc.chunks)
    first = doc.sections[0]
    assert '第一段正文说明。' in first.text
    first_slice = doc.text[first.location['char_start']:first.location['char_end']]
    assert first_slice.startswith('1. 项目背景')
    for line in first.text.splitlines():
        assert line in first_slice
    assert '第5条' not in ''.join(s.title or '' for s in doc.sections)
    # 相同输入重复解析产生稳定分块/章节标识。
    again = parse_document(path, 'src_txt')
    assert [c.chunk_id for c in again.chunks] == [c.chunk_id for c in doc.chunks]
    assert [s.id for s in again.sections] == [s.id for s in doc.sections]


def test_plain_txt_single_paragraph_exact_slice(tmp_path):
    content = '只有一段普通文字，没有任何编号标题。'
    path = write_tmp(tmp_path, 'plain.txt', content)
    doc = parse_document(path, 'src_plain')
    assert len(doc.chunks) == 1
    chunk = doc.chunks[0]
    assert chunk.text == content
    assert doc.text[chunk.location['char_start']:chunk.location['char_end']] == content
    assert doc.sections[0].title is None
    assert doc.sections[0].text == content
    assert doc.sections[0].chunk_ids == [chunk.chunk_id]


def test_markdown_heading_hierarchy_and_section_ranges(tmp_path):
    content = (
        '# 手册\n\n'
        '开头说明。\n\n'
        '## 第一部分\n\n'
        '第一部分正文。\n\n'
        '### 细节\n\n'
        '细节正文。\n\n'
        '## 第一部分\n\n'
        '同名标题的新章节。\n'
    )
    path = write_tmp(tmp_path, 'doc.md', content)
    doc = parse_document(path, 'src_md')
    assert [s.title for s in doc.sections] == ['手册', '第一部分', '细节', '第一部分']
    assert len({s.id for s in doc.sections}) == 4
    assert_chunk_offsets(doc)
    detail_chunk = next(c for c in doc.chunks if '细节正文' in c.text)
    assert detail_chunk.heading == '手册 > 第一部分 > 细节'
    assert detail_chunk.location['heading'] == '手册 > 第一部分 > 细节'
    assert detail_chunk.section_title == '细节'
    assert detail_chunk.location['paragraph'] >= 1
    assert detail_chunk.location['line_start'] >= 1
    assert '细节正文' in doc.text[detail_chunk.location['char_start']:detail_chunk.location['char_end']]


def test_docx_heading_styles_and_generic_offsets(tmp_path):
    from docx import Document

    document = Document()
    document.add_heading('项目说明', level=1)
    document.add_paragraph('这是第一段正文，包含普通文本。')
    document.add_heading('一、范围', level=2)
    document.add_paragraph('范围正文内容。')
    buffer = io.BytesIO()
    document.save(buffer)
    path = write_tmp(tmp_path, 'doc.docx', buffer.getvalue())
    doc = parse_document(path, 'src_docx')
    assert doc.parse_status == 'ok'
    assert doc.page_count >= 1
    assert [s.title for s in doc.sections] == ['项目说明', '一、范围']
    assert_chunk_offsets(doc)
    first = next(c for c in doc.chunks if '第一段正文' in c.text)
    assert '项目说明' in (first.heading or '')
    assert first.section_title == '项目说明'
    assert first.location['paragraph'] >= 1
    first_slice = doc.text[first.location['char_start']:first.location['char_end']]
    for line in first.text.splitlines():
        assert line in first_slice


def test_pdf_generic_text_location_and_ocr_offsets(tmp_path):
    import pymupdf
    from PIL import Image

    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), '1. Overview', fontsize=14)
    page.insert_text((72, 100), 'Generic paragraph content for location checks.', fontsize=11)
    pdf_path = write_tmp(tmp_path, 'doc.pdf', pdf.tobytes())
    pdf.close()
    doc = parse_document(pdf_path, 'src_pdf')
    assert doc.parse_status == 'ok'
    assert_chunk_offsets(doc)
    assert any(c.location.get('page') == 1 for c in doc.chunks)
    assert any('Generic paragraph content' in c.text for c in doc.chunks)
    assert doc.sections and doc.sections[0].location.get('page') == 1

    class FakeOcr:
        engine_label = 'fake-ocr'

        def recognize(self, image):
            return ['1. 扫描标题', '扫描正文内容。'], [0.9, 0.8]

    image = Image.new('RGB', (300, 120), 'white')
    image_path = tmp_path / 'scan.png'
    image.save(image_path)
    scan = pymupdf.open()
    scan_page = scan.new_page()
    scan_page.insert_image(scan_page.rect, filename=str(image_path))
    scan_path = write_tmp(tmp_path, 'scan.pdf', scan.tobytes())
    scan.close()
    scanned = parse_document(scan_path, 'src_scan', ocr_engine=FakeOcr())
    assert scanned.parse_status == 'ok'
    assert scanned.ocr_status == 'applied'
    assert scanned.ocr_pages == [1]
    assert all(c.ocr for c in scanned.chunks)
    assert all(c.location.get('ocr') is True for c in scanned.chunks)
    assert_chunk_offsets(scanned)
    assert any('扫描正文内容' in c.text for c in scanned.chunks)
    assert scanned.sections[0].title == '1. 扫描标题'
