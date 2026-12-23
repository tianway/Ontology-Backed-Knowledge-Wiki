"""文档解析：带来源位置，并支持扫描版 PDF 的 OCR。

支持的输入格式：PDF、DOCX、Markdown 和 TXT。每个解析器都会产出：

* 规范化文本（保留原始措辞；规范化空白/换行符），
* 带来源位置的文本块（页码、标题、段落、行号、字符偏移、OCR 标记），
* 带稳定 ID 和位置元数据的检索分块，
* 由文本块分组得到的通用章节/标题结构（标题、正文、字符区间与分块引用）。

此处绝不修改原始文件；调用方会单独存储它们。
"""

from __future__ import annotations

import logging
import math
import re
import unicodedata
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import ParseFailure
from .ids import normalize_text, stable_chunk_id

logger = logging.getLogger("backend.parsing")

SUPPORTED_FORMATS = ("pdf", "docx", "markdown", "txt")
_ESTIMATED_CHARS_PER_PAGE = 1800


def estimate_page_count(text: str) -> int:
    """为没有排版页码的文本格式提供稳定的正整数页数估计。"""
    length = len(text.strip())
    return max(1, math.ceil(length / _ESTIMATED_CHARS_PER_PAGE)) if length else 0
EXTENSION_FORMATS = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".md": "markdown",
    ".markdown": "markdown",
    ".txt": "txt",
}

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
# 通用标题行：数字编号、中文序号、括号编号或全大写短行。
_HEADING_PATTERNS = (
    re.compile(r"^\d+(?:\.\d+)*[.、．)）]\s*\S"),
    re.compile(r"^\d+(?:\.\d+)+\s+\S"),
    re.compile(r"^\d+\s+\S"),
    re.compile(r"^[一二三四五六七八九十百千万零〇两]+[、.．]\s*\S"),
    re.compile(r"^[（(][一二三四五六七八九十百千万零〇两0-9]+[)）]\s*\S"),
    re.compile(r"^[A-Z][A-Z0-9 &/_-]{2,}$"),
)
_HEADING_TERMINAL_PUNCT = "。！？!?；;，,"
_HEADING_INNER_PUNCT = "。！？!?；;"
_DOCX_LINE_BREAK_RE = re.compile(r"\r\n|\r|\n|\v|\f|\x85|\u2028|\u2029")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；.!?;])\s*|\n+")
_OCR_ENGINE_NAME = "rapidocr-onnxruntime"


def detect_format(path: str | Path, *, content_type: str | None = None, data: bytes | None = None) -> str:
    """根据扩展名、内容类型或魔数检测受支持的格式。"""
    suffix = Path(path).suffix.lower()
    if suffix in EXTENSION_FORMATS:
        return EXTENSION_FORMATS[suffix]
    if content_type:
        ct = content_type.split(";")[0].strip().lower()
        mapping = {
            "application/pdf": "pdf",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
            "text/markdown": "markdown",
            "text/x-markdown": "markdown",
            "text/plain": "txt",
        }
        if ct in mapping:
            return mapping[ct]
    if data is None:
        try:
            data = Path(path).read_bytes()[:4096]
        except OSError:
            data = b""
    if data.startswith(b"%PDF"):
        return "pdf"
    if data.startswith(b"PK\x03\x04"):
        # docx 是一个包含 word/document.xml 的 zip 文件。
        try:
            with zipfile.ZipFile(path) as archive:
                if "word/document.xml" in archive.namelist():
                    return "docx"
        except Exception:
            pass
    stripped = data.lstrip()[:1024].lower()
    if stripped.startswith(b"<!doctype html") or stripped.startswith(b"<html"):
        raise ParseFailure(
            f"不支持的 HTML 内容：{Path(path).name!r}；支持的格式：PDF、DOCX、Markdown、TXT",
            stage="parse",
            file=str(path),
        )
    if suffix:
        raise ParseFailure(
            f"不支持的文档格式：{Path(path).name!r}；支持的格式：PDF、DOCX、Markdown、TXT",
            stage="parse",
            file=str(path),
        )
    if data and not data.startswith(b"\x00\x00"):
        try:
            data.decode("utf-8")
            return "txt"
        except UnicodeDecodeError:
            pass
    raise ParseFailure(
        f"不支持的文档格式：{Path(path).name!r}；支持的格式：PDF、DOCX、Markdown、TXT",
        stage="parse",
        file=str(path),
    )


# ---------------------------------------------------------------------------
# OCR 引擎封装
# ---------------------------------------------------------------------------


class OcrUnavailable(RuntimeError):
    pass


class OcrEngine:
    """RapidOCR（onnxruntime）的延迟封装，支持优雅失败。"""

    def __init__(self) -> None:
        self._engine: Any | None = None
        self._load_error: str | None = None
        self._loaded = False

    def _ensure(self) -> Any:
        if self._loaded:
            if self._engine is None:
                raise OcrUnavailable(self._load_error or "OCR 引擎不可用")
            return self._engine
        self._loaded = True
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore

            self._engine = RapidOCR()
        except Exception as exc:  # pragma: no cover - 取决于环境
            self._load_error = f"{type(exc).__name__}: {exc}"
            self._engine = None
            raise OcrUnavailable(self._load_error) from exc
        return self._engine

    @property
    def engine_label(self) -> str:
        try:
            import rapidocr_onnxruntime  # type: ignore

            version = getattr(rapidocr_onnxruntime, "__version__", "未知")
        except Exception:
            version = "未知"
        return f"{_OCR_ENGINE_NAME} {version}"

    def recognize(self, image: Any) -> tuple[list[str], list[float]]:
        engine = self._ensure()
        result, _elapsed = engine(image)
        if not result:
            return [], []
        items: list[tuple[float, float, str, float]] = []
        for entry in result:
            try:
                box, text, score = entry[0], entry[1], entry[2]
            except Exception:
                continue
            text = str(text or "").strip()
            if not text:
                continue
            try:
                top = min(float(point[1]) for point in box)
                left = min(float(point[0]) for point in box)
            except Exception:
                top, left = 0.0, 0.0
            items.append((top, left, text, float(score)))
        items.sort(key=lambda item: (round(item[0] / 12), item[1]))
        return [item[2] for item in items], [item[3] for item in items]


_OCR_SINGLETON: OcrEngine | None = None


def get_ocr_engine() -> OcrEngine:
    global _OCR_SINGLETON
    if _OCR_SINGLETON is None:
        _OCR_SINGLETON = OcrEngine()
    return _OCR_SINGLETON


def ocr_available() -> tuple[bool, str | None]:
    """探测 OCR 引擎能否导入/初始化。"""
    try:
        engine = get_ocr_engine()
        engine._ensure()
        return True, engine.engine_label
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class TextBlock:
    text: str
    location: dict[str, Any] = field(default_factory=dict)
    heading: str | None = None
    paragraph: int | None = None
    page: int | None = None
    ocr: bool = False
    level: int | None = None
    line_start: int | None = None
    line_end: int | None = None
    is_heading: bool = False


@dataclass
class ChunkRecord:
    chunk_id: str
    source_id: str
    ordinal: int
    text: str
    location: dict[str, Any]
    section_id: str | None = None
    section_title: str | None = None
    heading: str | None = None
    ocr: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "source_id": self.source_id,
            "ordinal": self.ordinal,
            "text": self.text,
            "location": self.location,
            "section_id": self.section_id,
            "section_title": self.section_title,
            "heading": self.heading,
            "ocr": self.ocr,
            "metadata": self.metadata,
        }


@dataclass
class SectionRecord:
    id: str
    title: str | None
    text: str
    order: int
    location: dict[str, Any]
    heading: str | None = None
    chunk_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "heading": self.heading,
            "text": self.text,
            "order": self.order,
            "location": self.location,
            "chunk_ids": self.chunk_ids,
        }


@dataclass
class ParsedDocument:
    source_id: str
    format: str
    text: str
    chunks: list[ChunkRecord]
    sections: list[SectionRecord]
    parse_status: str = "ok"
    ocr_status: str = "not_needed"
    errors: list[dict[str, Any]] = field(default_factory=list)
    page_count: int = 0
    ocr_pages: list[int] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_meta(self) -> dict[str, Any]:
        return {
            "format": self.format,
            "parse_status": self.parse_status,
            "ocr_status": self.ocr_status,
            "errors": self.errors,
            "page_count": self.page_count,
            "ocr_pages": self.ocr_pages,
            "chunk_count": len(self.chunks),
            "section_count": len(self.sections),
            "metadata": self.metadata,
        }


# ---------------------------------------------------------------------------
# 通用标题与段落辅助函数
# ---------------------------------------------------------------------------


def is_heading_line(text: str) -> bool:
    """判断文本行是否符合常见文档标题的通用排版特征。"""
    if not text:
        return False
    stripped = text.strip()
    if not stripped or "\n" in stripped or "\r" in stripped:
        return False
    if len(stripped) > 80:
        return False
    if stripped[-1] in _HEADING_TERMINAL_PUNCT:
        return False
    if any(char in stripped for char in _HEADING_INNER_PUNCT):
        return False
    if re.match(r"^\d+\s+\S", stripped) and len(stripped) > 60:
        return False
    return any(pattern.match(stripped) for pattern in _HEADING_PATTERNS)


def detect_heading(text: str) -> tuple[str | None, str]:
    """若文本行为通用标题，返回 ``(标题, 剩余文本)``。"""
    if not text:
        return None, ""
    stripped = text.strip()
    if is_heading_line(stripped):
        return stripped, ""
    return None, stripped


def _join_lines(lines: list[str]) -> str:
    """拼接 PDF/OCR 的换行文本，避免在 CJK 字符之间插入空格。"""
    out = ""
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if not out:
            out = line
            continue
        prev_char = out[-1]
        next_char = line[0]
        if _CJK_RE.match(prev_char) or _CJK_RE.match(next_char):
            out += line
        elif prev_char in "-/" or next_char in ",.;:!?)":
            out += line
        else:
            out += " " + line
    return out


def _split_paragraphs_from_text(text: str) -> list[str]:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    raw_paras = re.split(r"\n\s*\n+", text)
    paragraphs: list[str] = []
    for para in raw_paras:
        lines = [line.strip() for line in para.split("\n") if line.strip()]
        if not lines:
            continue
        paragraphs.append(_join_lines(lines))
    return paragraphs


# ---------------------------------------------------------------------------
# 各格式的文本块提取
# ---------------------------------------------------------------------------


def _decode_text_file(path: Path) -> tuple[str, str]:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "utf-16", "utf-16-le", "utf-16-be"):
        try:
            return raw.decode(encoding), encoding
        except (UnicodeDecodeError, UnicodeError):
            continue
    raise ParseFailure(
        f"无法解码文本文件 {path.name!r}（已尝试 UTF-8、GB18030、UTF-16）",
        stage="parse",
        file=str(path),
    )


def _parse_txt(path: Path) -> tuple[list[TextBlock], dict[str, Any]]:
    try:
        text, encoding = _decode_text_file(path)
    except ParseFailure:
        raise
    except OSError as exc:
        raise ParseFailure(f"无法读取 TXT 文件：{exc}", stage="parse", file=str(path)) from exc
    text = normalize_text(text)
    raw_lines = text.splitlines()
    blocks: list[TextBlock] = []
    heading: str | None = None
    paragraph_no = 0

    # 将非空行组合为段落。空行会结束段落；通用标题行也会单独成块并结束上一段落，
    # 使标题、段落、行号与字符区间都能稳定对应原文。
    def flush(lines: list[str], start_line: int) -> None:
        nonlocal paragraph_no
        if not lines:
            return
        joined = _join_lines(lines)
        if not joined:
            return
        end_line = start_line + len(lines) - 1
        paragraph_no += 1
        blocks.append(
            TextBlock(
                text=joined,
                heading=heading,
                paragraph=paragraph_no,
                line_start=start_line,
                line_end=end_line,
            )
        )

    current_lines: list[str] = []
    start_line = 0
    for idx, raw_line in enumerate(raw_lines, start=1):
        line = raw_line.strip()
        if not line:
            flush(current_lines, start_line)
            current_lines = []
            continue
        is_heading = is_heading_line(line)
        if current_lines and is_heading:
            flush(current_lines, start_line)
            current_lines = []
        if is_heading:
            heading = line
            paragraph_no += 1
            blocks.append(
                TextBlock(
                    text=line,
                    heading=heading,
                    paragraph=paragraph_no,
                    line_start=idx,
                    line_end=idx,
                    level=1,
                    is_heading=True,
                )
            )
            continue
        if not current_lines:
            start_line = idx
        current_lines.append(line)
    flush(current_lines, start_line)
    return blocks, {"encoding": encoding}


def _parse_markdown(path: Path) -> tuple[list[TextBlock], dict[str, Any]]:
    try:
        text, encoding = _decode_text_file(path)
    except OSError as exc:
        raise ParseFailure(f"无法读取 Markdown 文件：{exc}", stage="parse", file=str(path)) from exc
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    blocks: list[TextBlock] = []
    heading_stack: list[tuple[int, str]] = []
    paragraph_no = 0
    lines = text.split("\n")
    idx = 0
    in_fence = False
    fence_lines: list[str] = []
    fence_start = 0
    while idx < len(lines):
        line = lines[idx]
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            if in_fence:
                content = "\n".join(fence_lines).strip()
                if content:
                    paragraph_no += 1
                    blocks.append(
                        TextBlock(
                            text=content,
                            heading=" > ".join(h for _, h in heading_stack) or None,
                            paragraph=paragraph_no,
                            line_start=fence_start,
                            line_end=idx + 1,
                        )
                    )
                in_fence = False
                fence_lines = []
            else:
                in_fence = True
                fence_start = idx + 1
            idx += 1
            continue
        if in_fence:
            fence_lines.append(line)
            idx += 1
            continue
        if not stripped:
            idx += 1
            continue
        heading_match = re.match(r"^(#{1,6})\s+(.*?)\s*#*\s*$", line)
        if heading_match:
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            paragraph_no += 1
            heading_path = " > ".join(h for _, h in heading_stack)
            blocks.append(
                TextBlock(
                    text=title,
                    heading=heading_path,
                    paragraph=paragraph_no,
                    level=level,
                    line_start=idx + 1,
                    line_end=idx + 1,
                    is_heading=True,
                )
            )
            idx += 1
            continue
        # 收集段落，直到空行或标题为止。
        para_lines = [line.strip()]
        start_line = idx + 1
        idx += 1
        while idx < len(lines):
            nxt = lines[idx]
            nxt_stripped = nxt.strip()
            if not nxt_stripped or nxt_stripped.startswith("#") or nxt_stripped.startswith("```") or nxt_stripped.startswith("~~~"):
                break
            para_lines.append(nxt_stripped)
            idx += 1
        para_text = _join_lines(para_lines)
        if not para_text:
            continue
        # 去除简单列表标记，同时保留内容。
        para_text = re.sub(r"^[-*+]\s+", "", para_text)
        paragraph_no += 1
        blocks.append(
            TextBlock(
                text=para_text,
                heading=" > ".join(h for _, h in heading_stack) or None,
                paragraph=paragraph_no,
                line_start=start_line,
                line_end=start_line + len(para_lines) - 1,
            )
        )
    if in_fence and fence_lines:
        content = "\n".join(fence_lines).strip()
        if content:
            paragraph_no += 1
            blocks.append(
                TextBlock(
                    text=content,
                    heading=" > ".join(h for _, h in heading_stack) or None,
                    paragraph=paragraph_no,
                    line_start=fence_start,
                    line_end=len(lines),
                )
            )
    return blocks, {"encoding": encoding}


def _split_docx_segment_lines(text: str) -> list[str]:
    """将 DOCX 段落中的软换行拆分为逻辑行段。"""
    if not text:
        return []
    segments: list[str] = []
    start = 0
    for match in _DOCX_LINE_BREAK_RE.finditer(text):
        segment = text[start : match.start()].strip()
        if segment:
            segments.append(segment)
        start = match.end()
    tail = text[start:].strip()
    if tail:
        segments.append(tail)
    return segments


def _parse_docx(path: Path) -> tuple[list[TextBlock], dict[str, Any]]:
    try:
        from docx import Document
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except Exception as exc:  # pragma: no cover
        raise ParseFailure(f"python-docx 不可用：{exc}", stage="parse", file=str(path)) from exc
    try:
        document = Document(str(path))
    except Exception as exc:
        raise ParseFailure(f"无法打开 DOCX 文件：{exc}", stage="parse", file=str(path)) from exc
    blocks: list[TextBlock] = []
    heading_stack: list[tuple[int, str]] = []
    paragraph_no = 0
    inline_heading: str | None = None

    def current_heading() -> str | None:
        parts = [title for _, title in heading_stack]
        if inline_heading and (not parts or parts[-1] != inline_heading):
            parts.append(inline_heading)
        return " > ".join(parts) or None

    def add_heading(level: int, title: str) -> None:
        nonlocal paragraph_no, inline_heading
        inline_heading = None
        while heading_stack and heading_stack[-1][0] >= level:
            heading_stack.pop()
        heading_stack.append((level, title))
        paragraph_no += 1
        blocks.append(
            TextBlock(
                text=title,
                heading=" > ".join(h for _, h in heading_stack),
                paragraph=paragraph_no,
                level=level,
                is_heading=True,
            )
        )

    try:
        body = document.element.body
        for child in body.iterchildren():
            tag = str(child.tag)
            if tag.endswith("}p"):
                paragraph = Paragraph(child, document)
                raw_text = paragraph.text or ""
                if not raw_text.strip():
                    continue
                style_name = ""
                try:
                    style_name = (paragraph.style.name if paragraph.style is not None else "") or ""
                except Exception:
                    style_name = ""
                style_lower = style_name.lower()
                level: int | None = None
                if style_lower.startswith("heading") or style_lower.startswith("标题"):
                    digits = re.findall(r"\d+", style_name)
                    level = int(digits[0]) if digits else 1
                elif style_lower in {"title", "subtitle"}:
                    level = 1
                if level is not None:
                    add_heading(level, raw_text.strip())
                    continue
                segments = _split_docx_segment_lines(raw_text)
                if not segments:
                    continue
                # 同一 DOCX 段落拆分出的行段共用该段落编号，
                # 使位置仍可追溯到原始段落和文本。
                paragraph_no += 1
                para_no = paragraph_no
                for segment in segments:
                    is_heading = is_heading_line(segment)
                    if is_heading:
                        inline_heading = segment
                    blocks.append(
                        TextBlock(
                            text=segment,
                            heading=current_heading(),
                            paragraph=para_no,
                            is_heading=is_heading,
                            level=1 if is_heading else None,
                        )
                    )
            elif tag.endswith("}tbl"):
                table = Table(child, document)
                for row in table.rows:
                    cells = []
                    for cell in row.cells:
                        cell_text = " ".join(p.text.strip() for p in cell.paragraphs if p.text.strip())
                        if cell_text:
                            cells.append(cell_text)
                    row_text = " | ".join(cells).strip()
                    if not row_text:
                        continue
                    paragraph_no += 1
                    blocks.append(
                        TextBlock(
                            text=row_text,
                            heading=current_heading(),
                            paragraph=paragraph_no,
                            location={"description": "表格行"},
                        )
                    )
    except ParseFailure:
        raise
    except Exception as exc:
        raise ParseFailure(f"解析 DOCX 内容失败：{exc}", stage="parse", file=str(path)) from exc
    return blocks, {}


def _parse_pdf(
    path: Path,
    *,
    settings: Any | None = None,
    ocr_engine: OcrEngine | None = None,
) -> tuple[list[TextBlock], dict[str, Any], list[dict[str, Any]], str, list[int], int]:
    try:
        import pymupdf  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ParseFailure(f"PyMuPDF 不可用：{exc}", stage="parse", file=str(path)) from exc
    try:
        doc = pymupdf.open(str(path))
    except Exception as exc:
        raise ParseFailure(f"无法打开 PDF 文件：{exc}", stage="parse", file=str(path)) from exc
    if getattr(doc, "needs_pass", False):
        try:
            if not doc.authenticate(""):
                doc.close()
                raise ParseFailure("PDF 已设置密码保护/已加密", stage="parse", file=str(path))
        except ParseFailure:
            raise
        except Exception as exc:
            doc.close()
            raise ParseFailure(f"PDF 已加密：{exc}", stage="parse", file=str(path)) from exc

    ocr_enabled = bool(getattr(settings, "ocr_enabled", True)) if settings is not None else True
    ocr_dpi = int(getattr(settings, "ocr_dpi", 200)) if settings is not None else 200
    min_chars = int(getattr(settings, "ocr_min_text_chars", 20)) if settings is not None else 20
    engine = ocr_engine or get_ocr_engine()

    blocks: list[TextBlock] = []
    errors: list[dict[str, Any]] = []
    ocr_pages: list[int] = []
    ocr_needed_pages: list[int] = []
    ocr_failed_pages: list[int] = []
    paragraph_no = 0
    current_heading: str | None = None
    page_count = 0
    try:
        page_count = int(doc.page_count)
        for page_index in range(page_count):
            page = doc.load_page(page_index)
            page_no = page_index + 1
            text_dict = page.get_text("text") or ""
            stripped_chars = len(re.sub(r"\s+", "", text_dict))
            images = []
            try:
                images = page.get_images(full=True)
            except Exception:
                images = []
            use_ocr = stripped_chars < min_chars and (bool(images) or stripped_chars == 0)
            if use_ocr and not images and stripped_chars == 0:
                # 完全空白的页面：不记录内容，但也不算 OCR 失败。
                continue
            if use_ocr:
                ocr_needed_pages.append(page_no)
                if not ocr_enabled:
                    errors.append(
                        {
                            "stage": "ocr",
                            "page": page_no,
                            "message": "页面没有文本层且 OCR 已禁用（OKW_OCR_ENABLED=false）",
                        }
                    )
                    ocr_failed_pages.append(page_no)
                    continue
                try:
                    pix = page.get_pixmap(dpi=ocr_dpi, alpha=False)
                    import numpy as np  # type: ignore

                    image = np.frombuffer(pix.samples, dtype=np.uint8)
                    if pix.n == 3:
                        image = image.reshape(pix.height, pix.width, 3)
                    elif pix.n == 4:
                        image = image.reshape(pix.height, pix.width, 4)[:, :, :3]
                    else:
                        image = image.reshape(pix.height, pix.width, pix.n)
                    image = np.ascontiguousarray(image)
                    lines, scores = engine.recognize(image)
                except Exception as exc:
                    errors.append(
                        {
                            "stage": "ocr",
                            "page": page_no,
                            "message": f"OCR 失败：{type(exc).__name__}: {exc}",
                        }
                    )
                    ocr_failed_pages.append(page_no)
                    continue
                if not lines:
                    errors.append(
                        {
                            "stage": "ocr",
                            "page": page_no,
                            "message": "扫描页面 OCR 未识别出文本",
                        }
                    )
                    ocr_failed_pages.append(page_no)
                    continue
                ocr_pages.append(page_no)
                for line_no, line in enumerate(lines, start=1):
                    line_text = line.strip()
                    if not line_text:
                        continue
                    paragraph_no += 1
                    is_heading = is_heading_line(line_text)
                    if is_heading:
                        current_heading = line_text
                    blocks.append(
                        TextBlock(
                            text=line_text,
                            heading=current_heading,
                            page=page_no,
                            paragraph=paragraph_no,
                            ocr=True,
                            is_heading=is_heading,
                            level=1 if is_heading else None,
                            location={"description": f"OCR 行 {line_no}", "ocr_confidence": round(sum(scores) / max(len(scores), 1), 4)},
                        )
                    )
                continue
            # 文本层页面：按从上到下的顺序提取文本块。
            try:
                raw_blocks = page.get_text("blocks", sort=True)
            except Exception:
                raw_blocks = []
            page_blocks: list[str] = []
            for raw in raw_blocks:
                if len(raw) >= 7 and raw[6] != 0:
                    continue  # 图像块
                block_text = str(raw[4] if len(raw) > 4 else "")
                if not block_text.strip():
                    continue
                paragraphs = _split_paragraphs_from_text(block_text)
                if not paragraphs:
                    continue
                # 将每个 PDF 块中的段落分别保留为文本块。
                page_blocks.extend(paragraphs)
            if not page_blocks and text_dict.strip():
                page_blocks = _split_paragraphs_from_text(text_dict)
            for block_text in page_blocks:
                paragraph_no += 1
                is_heading = is_heading_line(block_text)
                if is_heading:
                    current_heading = block_text
                blocks.append(
                    TextBlock(
                        text=block_text,
                        heading=current_heading,
                        page=page_no,
                        paragraph=paragraph_no,
                        is_heading=is_heading,
                        level=1 if is_heading else None,
                    )
                )
    except ParseFailure:
        raise
    except Exception as exc:
        errors.append({"stage": "parse", "message": f"{type(exc).__name__}: {exc}"})
    finally:
        try:
            doc.close()
        except Exception:
            pass

    if ocr_needed_pages:
        if not ocr_failed_pages:
            ocr_status = "applied"
        elif ocr_pages:
            ocr_status = "partial"
        else:
            ocr_status = "failed"
    else:
        ocr_status = "not_needed"
    metadata: dict[str, Any] = {
        "ocr_engine": engine.engine_label if ocr_needed_pages else None,
        "ocr_pages": ocr_pages,
        "ocr_needed_pages": ocr_needed_pages,
        "ocr_failed_pages": ocr_failed_pages,
        "page_count": page_count,
    }
    return blocks, metadata, errors, ocr_status, ocr_pages, page_count


# ---------------------------------------------------------------------------
# 文本块组装、分块与通用章节/标题分组
# ---------------------------------------------------------------------------


def _assemble_text(blocks: list[TextBlock]) -> tuple[str, list[tuple[int, int]]]:
    """用空行拼接文本块文本，并返回 (text, 字符范围)。

    从同一原始段落拆分出的连续文本块（``paragraph`` 编号相同）会用单个换行
    重新拼接，使段落和字符位置仍能对应回该来源段落。
    """
    parts: list[str] = []
    ranges: list[tuple[int, int]] = []
    cursor = 0
    previous_paragraph: int | None = None
    for block in blocks:
        text = normalize_text(block.text).strip()
        block.text = text
        if not text:
            ranges.append((cursor, cursor))
            continue
        if parts:
            same_paragraph = (
                block.paragraph is not None and block.paragraph == previous_paragraph
            )
            separator = "\n" if same_paragraph else "\n\n"
            parts.append(separator)
            cursor += len(separator)
        start = cursor
        parts.append(text)
        cursor += len(text)
        ranges.append((start, cursor))
        previous_paragraph = block.paragraph
    return "".join(parts), ranges


def _split_long_text(text: str, max_chars: int, overlap: int) -> list[tuple[int, int]]:
    """返回在句子边界拆分长文本所得的字符范围。"""
    if len(text) <= max_chars:
        return [(0, len(text))]
    ranges: list[tuple[int, int]] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + max_chars, length)
        if end < length:
            window = text[start:end]
            best = -1
            for match in _SENTENCE_SPLIT_RE.finditer(window):
                if match.end() >= int(max_chars * 0.45):
                    best = match.end()
            if best > 0:
                end = start + best
            else:
                # 回退到最后一个空白处或硬截断。
                space = window.rfind(" ")
                if space >= int(max_chars * 0.6):
                    end = start + space + 1
        ranges.append((start, end))
        if end >= length:
            break
        next_start = max(end - overlap, start + 1)
        start = next_start
    return ranges


def _assign_blocks_to_chunks(
    source_id: str,
    blocks: list[TextBlock],
    ranges: list[tuple[int, int]],
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[list[ChunkRecord], list[SectionRecord]]:
    chunks: list[ChunkRecord] = []
    section_meta: dict[str, dict[str, Any]] = {}
    section_order: list[str] = []
    current_section_id: str | None = None

    def start_section(block: TextBlock, start: int, end: int, title: str | None) -> str:
        section_id = f"sec_{len(section_order) + 1:04d}"
        loc: dict[str, Any] = {
            "section_id": section_id,
            "char_start": start,
            "char_end": end,
        }
        if title:
            loc["section_title"] = title
            loc["heading"] = block.heading or title
        elif block.heading:
            loc["heading"] = block.heading
        if block.paragraph is not None:
            loc["paragraph"] = block.paragraph
        if block.page is not None:
            loc["page"] = block.page
        if block.line_start is not None:
            loc["line_start"] = block.line_start
            loc["line_end"] = block.line_end or block.line_start
        if block.ocr:
            loc["ocr"] = True
        section_order.append(section_id)
        section_meta[section_id] = {
            "id": section_id,
            "title": title,
            "heading": block.heading or title,
            "text_parts": [],
            "location": loc,
            "chunk_ids": [],
        }
        return section_id

    # 将文本块按通用标题/章节边界分组为“单元”（用于分块）。
    units: list[dict[str, Any]] = []
    for block, (start, end) in zip(blocks, ranges):
        text = block.text
        if not text:
            continue
        is_heading = block.is_heading or block.level is not None or is_heading_line(text)
        if is_heading or current_section_id is None:
            current_section_id = start_section(block, start, end, text.strip() if is_heading else None)
        meta = section_meta[current_section_id]
        meta["text_parts"].append(text)
        loc = meta["location"]
        if end > int(loc.get("char_end", end)):
            loc["char_end"] = end
        if start < int(loc.get("char_start", start)):
            loc["char_start"] = start
        if block.page is not None:
            if loc.get("page") is None:
                loc["page"] = block.page
            elif block.page != loc.get("page"):
                loc["page_end"] = block.page
        if block.paragraph is not None:
            if loc.get("paragraph") is None:
                loc["paragraph"] = block.paragraph
            elif block.paragraph != loc.get("paragraph"):
                loc["paragraph_end"] = block.paragraph
        if block.line_start is not None:
            loc["line_start"] = min(int(loc.get("line_start", block.line_start)), block.line_start)
            block_line_end = block.line_end or block.line_start
            loc["line_end"] = max(int(loc.get("line_end", block_line_end)), block_line_end)
        if block.ocr:
            loc["ocr"] = True
        if meta.get("title") is None and block.heading:
            meta["title"] = block.heading
            meta["heading"] = block.heading
            loc["section_title"] = block.heading
            loc.setdefault("heading", block.heading)
        units.append(
            {
                "text": text,
                "block": block,
                "start": start,
                "end": end,
                "section_id": current_section_id,
                "section_title": meta.get("title"),
                "heading": block.heading,
            }
        )

    # 按连续章节分组构建分块；拆分过长的单元。
    def flush(group: list[dict[str, Any]]) -> None:
        if not group:
            return
        text = "\n".join(item["text"] for item in group).strip()
        if not text:
            return
        first_block: TextBlock = group[0]["block"]
        last_block: TextBlock = group[-1]["block"]
        section_id = group[0]["section_id"]
        section_title = group[0]["section_title"]
        loc: dict[str, Any] = {"section_id": section_id}
        if section_title:
            loc["section_title"] = section_title
        if first_block.page is not None:
            loc["page"] = first_block.page
            if last_block.page is not None and last_block.page != first_block.page:
                loc["page_end"] = last_block.page
        heading = first_block.heading or section_title
        if heading:
            loc["heading"] = heading
        if first_block.paragraph is not None:
            loc["paragraph"] = first_block.paragraph
            if last_block.paragraph is not None and last_block.paragraph != first_block.paragraph:
                loc["paragraph_end"] = last_block.paragraph
        if first_block.line_start is not None:
            loc["line_start"] = first_block.line_start
            loc["line_end"] = last_block.line_end or last_block.line_start or first_block.line_start
        loc["char_start"] = group[0]["start"]
        loc["char_end"] = group[-1]["end"]
        if any(item["block"].ocr for item in group):
            loc["ocr"] = True
        descriptions: list[str] = []
        for item in group:
            for extra_key, extra_value in (item["block"].location or {}).items():
                if extra_key == "description":
                    if extra_value and extra_value not in descriptions:
                        descriptions.append(str(extra_value))
                elif extra_key not in loc and extra_value is not None:
                    loc[extra_key] = extra_value
        if descriptions:
            loc["description"] = "; ".join(descriptions)
        location_key = (
            f"{loc.get('page', '')}:{loc.get('heading', '')}:{loc.get('paragraph', '')}:"
            f"{loc.get('char_start', '')}:{loc.get('char_end', '')}:{section_id or ''}"
        )
        chunk_id = stable_chunk_id(source_id, location_key, text)
        chunk = ChunkRecord(
            chunk_id=chunk_id,
            source_id=source_id,
            ordinal=len(chunks),
            text=text,
            location=loc,
            section_id=section_id,
            section_title=section_title,
            heading=heading,
            ocr=bool(loc.get("ocr")),
            metadata={"ocr": bool(loc.get("ocr"))},
        )
        chunks.append(chunk)
        if section_id in section_meta:
            section_meta[section_id]["chunk_ids"].append(chunk_id)

    group: list[dict[str, Any]] = []
    group_chars = 0
    for unit in units:
        unit_text: str = unit["text"]
        unit_section_id = unit["section_id"]
        unit_section_title = unit["section_title"]
        # 将超长的单个单元拆分为有重叠的子单元。
        if len(unit_text) > chunk_size:
            if group:
                flush(group)
                group, group_chars = [], 0
            sub_ranges = _split_long_text(unit_text, chunk_size, chunk_overlap)
            block = unit["block"]
            for sub_start, sub_end in sub_ranges:
                sub_text = unit_text[sub_start:sub_end].strip()
                if not sub_text:
                    continue
                loc: dict[str, Any] = {"section_id": unit_section_id}
                if unit_section_title:
                    loc["section_title"] = unit_section_title
                if block.page is not None:
                    loc["page"] = block.page
                heading = block.heading or unit_section_title
                if heading:
                    loc["heading"] = heading
                if block.paragraph is not None:
                    loc["paragraph"] = block.paragraph
                if block.line_start is not None:
                    loc["line_start"] = block.line_start
                    if block.line_end is not None:
                        loc["line_end"] = block.line_end
                loc["char_start"] = unit["start"] + sub_start
                loc["char_end"] = unit["start"] + sub_end
                if block.ocr:
                    loc["ocr"] = True
                for extra_key, extra_value in (block.location or {}).items():
                    if extra_key not in loc and extra_value is not None:
                        loc[extra_key] = extra_value
                location_key = (
                    f"{loc.get('page', '')}:{loc.get('heading', '')}:{loc.get('paragraph', '')}:"
                    f"{loc.get('char_start', '')}:{loc.get('char_end', '')}:{unit_section_id or ''}"
                )
                chunk = ChunkRecord(
                    chunk_id=stable_chunk_id(source_id, location_key, sub_text),
                    source_id=source_id,
                    ordinal=len(chunks),
                    text=sub_text,
                    location=loc,
                    section_id=unit_section_id,
                    section_title=unit_section_title,
                    heading=heading,
                    ocr=bool(block.ocr),
                    metadata={"ocr": bool(block.ocr), "split": True},
                )
                chunks.append(chunk)
                if unit_section_id in section_meta:
                    section_meta[unit_section_id]["chunk_ids"].append(chunk.chunk_id)
            continue
        if group and (group[0]["section_id"] != unit_section_id or group_chars + len(unit_text) > chunk_size):
            flush(group)
            group, group_chars = [], 0
        group.append(unit)
        group_chars += len(unit_text) + 1
    flush(group)

    sections: list[SectionRecord] = []
    for order, section_id in enumerate(section_order, start=1):
        data = section_meta[section_id]
        text = "\n".join(data["text_parts"]).strip()
        if not text:
            continue
        sections.append(
            SectionRecord(
                id=section_id,
                title=data["title"],
                text=text,
                order=order,
                location=data["location"],
                heading=data["heading"],
                chunk_ids=list(data["chunk_ids"]),
            )
        )
    return chunks, sections


# ---------------------------------------------------------------------------
# 公共入口
# ---------------------------------------------------------------------------


def parse_document(
    path: str | Path,
    source_id: str,
    *,
    format: str | None = None,
    content_type: str | None = None,
    settings: Any | None = None,
    ocr_engine: OcrEngine | None = None,
) -> ParsedDocument:
    """将受支持的文档解析为规范化文本、分块和通用章节结构。"""
    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        raise ParseFailure(f"文档不存在：{file_path}", stage="parse", file=str(file_path))
    fmt = format or detect_format(file_path, content_type=content_type)
    fmt = fmt.lower()
    if fmt in {"md", "markdown"}:
        fmt = "markdown"
    if fmt not in SUPPORTED_FORMATS:
        raise ParseFailure(
            f"不支持的格式 {fmt!r}；支持：{', '.join(SUPPORTED_FORMATS)}",
            stage="parse",
            file=str(file_path),
        )
    chunk_size = int(getattr(settings, "chunk_size", 900)) if settings is not None else 900
    chunk_overlap = int(getattr(settings, "chunk_overlap", 100)) if settings is not None else 100

    errors: list[dict[str, Any]] = []
    ocr_status = "not_needed"
    ocr_pages: list[int] = []
    page_count = 0
    extra_meta: dict[str, Any] = {}
    if fmt == "txt":
        blocks, extra_meta = _parse_txt(file_path)
    elif fmt == "markdown":
        blocks, extra_meta = _parse_markdown(file_path)
    elif fmt == "docx":
        blocks, extra_meta = _parse_docx(file_path)
    elif fmt == "pdf":
        blocks, extra_meta, pdf_errors, ocr_status, ocr_pages, page_count = _parse_pdf(
            file_path, settings=settings, ocr_engine=ocr_engine
        )
        errors.extend(pdf_errors)
    else:  # pragma: no cover - 已在上面拦截
        raise ParseFailure(f"不支持的格式 {fmt!r}", stage="parse", file=str(file_path))

    # 移除空文本块，并组装带偏移量的规范化文本。
    blocks = [block for block in blocks if block.text and block.text.strip()]
    text, ranges = _assemble_text(blocks)
    chunks, sections = _assign_blocks_to_chunks(
        source_id,
        blocks,
        ranges,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    parse_status = "ok"
    if not chunks or not text.strip():
        parse_status = "failed"
        if not errors:
            errors.append({"stage": "parse", "message": "文档中未找到可提取的文本"})
    elif errors:
        parse_status = "partial"
    # 调整 PDF 的 OCR 状态：部分页面 OCR 失败但其他页面解析成功时。
    if fmt == "pdf":
        failed_ocr = [e for e in errors if e.get("stage") == "ocr"]
        if failed_ocr and not chunks:
            parse_status = "failed"
            if ocr_status == "not_needed":
                ocr_status = "failed"

    metadata = {
        "format": fmt,
        "ocr_engine": extra_meta.get("ocr_engine") or (get_ocr_engine().engine_label if ocr_pages else None),
        **{k: v for k, v in extra_meta.items() if k != "ocr_engine"},
    }
    return ParsedDocument(
        source_id=source_id,
        format=fmt,
        text=text,
        chunks=chunks,
        sections=sections,
        parse_status=parse_status,
        ocr_status=ocr_status,
        errors=errors,
        page_count=page_count or (extra_meta.get("page_count") or 0) or estimate_page_count(text),
        ocr_pages=ocr_pages,
        metadata=metadata,
    )
