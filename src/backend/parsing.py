"""Document parsing with source locations and OCR for scanned PDFs.

Supported input formats: PDF, DOCX, Markdown and TXT.  Every parser produces:

* normalized text (original wording preserved; whitespace/line endings normalized),
* blocks with source locations (page, heading, paragraph, provision number,
  character offsets, OCR flag),
* retrieval chunks with stable IDs and location metadata,
* structured provisions (``第X条`` / ``Article N``) grouped from blocks.

Original files are never modified here; callers store them separately.
"""

from __future__ import annotations

import logging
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
EXTENSION_FORMATS = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".md": "markdown",
    ".markdown": "markdown",
    ".txt": "txt",
}

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_CN_NUMERAL_CHARS = "零〇一二三四五六七八九十百千万两0-9０-９"
_CN_NUMERAL_RE = rf"[{_CN_NUMERAL_CHARS}](?:\s*[{_CN_NUMERAL_CHARS}])*"
_CN_PROVISION_RE = re.compile(
    rf"^\s*第\s*({_CN_NUMERAL_RE})\s*条(?:\s*之\s*({_CN_NUMERAL_RE}))?\s*[、.．:：]?\s*(.*)$",
    re.DOTALL,
)
_EN_PROVISION_RE = re.compile(
    r"^\s*(?:Article|ARTICLE|Art\.?)\s*([0-9]+[A-Za-z]?)\s*[.:：、\-]?\s*(.*)$",
    re.DOTALL,
)
_CN_CHAPTER_RE = re.compile(
    rf"^\s*(?:第\s*{_CN_NUMERAL_RE}\s*[编章节分]|附\s*则(?=\s|$))\s*(.*)$"
)
_EN_CHAPTER_RE = re.compile(r"^\s*(?:Chapter|Section|Part)\s+[0-9IVXLC]+\b.*$", re.IGNORECASE)
_DOCX_LINE_BREAK_RE = re.compile(r"\r\n|\r|\n|\v|\f|\x85|\u2028|\u2029")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；.!?;])\s*|\n+")
_OCR_ENGINE_NAME = "rapidocr-onnxruntime"


def detect_format(path: str | Path, *, content_type: str | None = None, data: bytes | None = None) -> str:
    """Detect supported format from extension, content type or magic bytes."""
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
        # A docx is a zip containing word/document.xml.
        try:
            with zipfile.ZipFile(path) as archive:
                if "word/document.xml" in archive.namelist():
                    return "docx"
        except Exception:
            pass
    stripped = data.lstrip()[:1024].lower()
    if stripped.startswith(b"<!doctype html") or stripped.startswith(b"<html"):
        raise ParseFailure(
            f"Unsupported HTML content in {Path(path).name!r}; supported formats: PDF, DOCX, Markdown, TXT",
            stage="parse",
            file=str(path),
        )
    if suffix:
        raise ParseFailure(
            f"Unsupported document format for {Path(path).name!r}; supported formats: PDF, DOCX, Markdown, TXT",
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
        f"Unsupported document format for {Path(path).name!r}; supported formats: PDF, DOCX, Markdown, TXT",
        stage="parse",
        file=str(path),
    )


# ---------------------------------------------------------------------------
# OCR engine wrapper
# ---------------------------------------------------------------------------


class OcrUnavailable(RuntimeError):
    pass


class OcrEngine:
    """Lazy wrapper around RapidOCR (onnxruntime) with graceful failure."""

    def __init__(self) -> None:
        self._engine: Any | None = None
        self._load_error: str | None = None
        self._loaded = False

    def _ensure(self) -> Any:
        if self._loaded:
            if self._engine is None:
                raise OcrUnavailable(self._load_error or "OCR engine unavailable")
            return self._engine
        self._loaded = True
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore

            self._engine = RapidOCR()
        except Exception as exc:  # pragma: no cover - environment dependent
            self._load_error = f"{type(exc).__name__}: {exc}"
            self._engine = None
            raise OcrUnavailable(self._load_error) from exc
        return self._engine

    @property
    def engine_label(self) -> str:
        try:
            import rapidocr_onnxruntime  # type: ignore

            version = getattr(rapidocr_onnxruntime, "__version__", "unknown")
        except Exception:
            version = "unknown"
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
    """Probe whether the OCR engine can be imported/initialised."""
    try:
        engine = get_ocr_engine()
        engine._ensure()
        return True, engine.engine_label
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


# ---------------------------------------------------------------------------
# Data structures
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


@dataclass
class ChunkRecord:
    chunk_id: str
    source_id: str
    ordinal: int
    text: str
    location: dict[str, Any]
    provision_number: str | None = None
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
            "provision_number": self.provision_number,
            "heading": self.heading,
            "ocr": self.ocr,
            "metadata": self.metadata,
        }


@dataclass
class ProvisionRecord:
    number: str
    text: str
    order: int
    location: dict[str, Any]
    heading: str | None = None
    chunk_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "number": self.number,
            "text": self.text,
            "order": self.order,
            "location": self.location,
            "heading": self.heading,
            "chunk_ids": self.chunk_ids,
        }


@dataclass
class ParsedDocument:
    source_id: str
    format: str
    text: str
    chunks: list[ChunkRecord]
    provisions: list[ProvisionRecord]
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
            "provision_count": len(self.provisions),
            "metadata": self.metadata,
        }


# ---------------------------------------------------------------------------
# Provision detection helpers
# ---------------------------------------------------------------------------


def detect_provision_number(text: str) -> tuple[str | None, str]:
    """Return ``(canonical_number, remaining_text)`` if text starts a provision."""
    if not text:
        return None, ""
    stripped = text.lstrip()
    match = _CN_PROVISION_RE.match(stripped)
    if match:
        base = re.sub(r"\s+", "", match.group(1))
        suffix = match.group(2)
        suffix_clean = re.sub(r"\s+", "", suffix) if suffix else ""
        number = f"第{base}条" + (f"之{suffix_clean}" if suffix_clean else "")
        rest = (match.group(3) or "").strip()
        return number, rest
    match = _EN_PROVISION_RE.match(stripped)
    if match:
        number = f"Article {match.group(1).upper() if match.group(1)[-1:].isalpha() else match.group(1)}"
        rest = (match.group(2) or "").strip()
        return number, rest
    return None, stripped


def is_chapter_heading(text: str) -> bool:
    stripped = (text or "").strip()
    return bool(_CN_CHAPTER_RE.match(stripped) or _EN_CHAPTER_RE.match(stripped))


def _join_lines(lines: list[str]) -> str:
    """Join wrapped lines from PDF/OCR, avoiding spaces between CJK characters."""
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
# Format-specific block extraction
# ---------------------------------------------------------------------------


def _decode_text_file(path: Path) -> tuple[str, str]:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "utf-16", "utf-16-le", "utf-16-be"):
        try:
            return raw.decode(encoding), encoding
        except (UnicodeDecodeError, UnicodeError):
            continue
    raise ParseFailure(
        f"Unable to decode text file {path.name!r} (tried UTF-8, GB18030, UTF-16)",
        stage="parse",
        file=str(path),
    )


def _txt_chapter_heading(text: str) -> bool:
    stripped = (text or "").strip()
    if not stripped:
        return False
    if is_chapter_heading(stripped):
        return True
    return len(stripped) <= 40 and (
        stripped.startswith("Chapter")
        or (stripped.startswith("第") and stripped.endswith(("章", "编", "节")))
    )


def _parse_txt(path: Path) -> tuple[list[TextBlock], dict[str, Any]]:
    try:
        text, encoding = _decode_text_file(path)
    except ParseFailure:
        raise
    except OSError as exc:
        raise ParseFailure(f"Cannot read TXT file: {exc}", stage="parse", file=str(path)) from exc
    text = normalize_text(text)
    raw_lines = text.splitlines()
    blocks: list[TextBlock] = []
    heading: str | None = None
    paragraph_no = 0

    # Group non-empty lines into paragraphs.  Blank lines end a paragraph, but
    # a provision start (``Article N`` / ``第N条``) always ends the previous
    # paragraph too, even when adjacent provisions are separated by a single
    # newline inside a file that also uses blank lines elsewhere.
    def flush(lines: list[str], start_line: int) -> None:
        nonlocal paragraph_no, heading
        if not lines:
            return
        joined = _join_lines(lines)
        if not joined:
            return
        end_line = start_line + len(lines) - 1
        paragraph_no += 1
        if _txt_chapter_heading(joined):
            heading = joined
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
        number, _rest = detect_provision_number(line)
        is_heading = _txt_chapter_heading(line)
        if current_lines and (number or is_heading):
            flush(current_lines, start_line)
            current_lines = []
        if not current_lines:
            start_line = idx
        if is_heading:
            # Chapter/section headings stand alone; they set the heading for
            # the following blocks.
            flush([line], idx)
            continue
        current_lines.append(line)
    flush(current_lines, start_line)
    return blocks, {"encoding": encoding}


def _parse_markdown(path: Path) -> tuple[list[TextBlock], dict[str, Any]]:
    try:
        text, encoding = _decode_text_file(path)
    except OSError as exc:
        raise ParseFailure(f"Cannot read Markdown file: {exc}", stage="parse", file=str(path)) from exc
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
                )
            )
            idx += 1
            continue
        # Collect paragraph until blank line or heading.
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
        # Strip simple list markers while keeping content.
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
    """Split a DOCX paragraph's soft line breaks into logical line segments."""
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
        raise ParseFailure(f"python-docx is not available: {exc}", stage="parse", file=str(path)) from exc
    try:
        document = Document(str(path))
    except Exception as exc:
        raise ParseFailure(f"Unable to open DOCX file: {exc}", stage="parse", file=str(path)) from exc
    blocks: list[TextBlock] = []
    heading_stack: list[tuple[int, str]] = []
    paragraph_no = 0
    chapter_heading: str | None = None

    def current_heading() -> str | None:
        parts = [title for _, title in heading_stack]
        if chapter_heading and (not parts or parts[-1] != chapter_heading):
            parts.append(chapter_heading)
        return " > ".join(parts) or None

    def add_heading(level: int, title: str) -> None:
        nonlocal paragraph_no, chapter_heading
        chapter_heading = None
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
                # Segments from one DOCX paragraph share its paragraph number so
                # locations stay traceable to the original paragraph and text.
                paragraph_no += 1
                para_no = paragraph_no
                for segment in segments:
                    if is_chapter_heading(segment):
                        chapter_heading = segment
                    blocks.append(
                        TextBlock(
                            text=segment,
                            heading=current_heading(),
                            paragraph=para_no,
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
                            location={"description": "table row"},
                        )
                    )
    except ParseFailure:
        raise
    except Exception as exc:
        raise ParseFailure(f"Failed to parse DOCX content: {exc}", stage="parse", file=str(path)) from exc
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
        raise ParseFailure(f"PyMuPDF is not available: {exc}", stage="parse", file=str(path)) from exc
    try:
        doc = pymupdf.open(str(path))
    except Exception as exc:
        raise ParseFailure(f"Unable to open PDF file: {exc}", stage="parse", file=str(path)) from exc
    if getattr(doc, "needs_pass", False):
        try:
            if not doc.authenticate(""):
                doc.close()
                raise ParseFailure("PDF is password-protected/encrypted", stage="parse", file=str(path))
        except ParseFailure:
            raise
        except Exception as exc:
            doc.close()
            raise ParseFailure(f"PDF is encrypted: {exc}", stage="parse", file=str(path)) from exc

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
                # Truly blank page: record no content but not an OCR failure.
                continue
            if use_ocr:
                ocr_needed_pages.append(page_no)
                if not ocr_enabled:
                    errors.append(
                        {
                            "stage": "ocr",
                            "page": page_no,
                            "message": "page has no text layer and OCR is disabled (OKW_OCR_ENABLED=false)",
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
                            "message": f"OCR failed: {type(exc).__name__}: {exc}",
                        }
                    )
                    ocr_failed_pages.append(page_no)
                    continue
                if not lines:
                    errors.append(
                        {
                            "stage": "ocr",
                            "page": page_no,
                            "message": "OCR produced no text for scanned page",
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
                    blocks.append(
                        TextBlock(
                            text=line_text,
                            page=page_no,
                            paragraph=paragraph_no,
                            ocr=True,
                            location={"description": f"ocr line {line_no}", "ocr_confidence": round(sum(scores) / max(len(scores), 1), 4)},
                        )
                    )
                continue
            # Text-layer page: extract blocks sorted top-to-bottom.
            try:
                raw_blocks = page.get_text("blocks", sort=True)
            except Exception:
                raw_blocks = []
            page_blocks: list[str] = []
            for raw in raw_blocks:
                if len(raw) >= 7 and raw[6] != 0:
                    continue  # image block
                block_text = str(raw[4] if len(raw) > 4 else "")
                if not block_text.strip():
                    continue
                paragraphs = _split_paragraphs_from_text(block_text)
                if not paragraphs:
                    continue
                # Keep each PDF block's paragraphs as blocks.
                page_blocks.extend(paragraphs)
            if not page_blocks and text_dict.strip():
                page_blocks = _split_paragraphs_from_text(text_dict)
            for block_text in page_blocks:
                paragraph_no += 1
                blocks.append(
                    TextBlock(
                        text=block_text,
                        page=page_no,
                        paragraph=paragraph_no,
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
# Block assembly, chunking and provision grouping
# ---------------------------------------------------------------------------


def _assemble_text(blocks: list[TextBlock]) -> tuple[str, list[tuple[int, int]]]:
    """Join block texts with blank lines and return (text, char ranges).

    Consecutive blocks that were split from the same original paragraph (same
    ``paragraph`` number) are re-joined with a single newline so paragraph and
    character locations still point back to that source paragraph.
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
    """Return character ranges splitting long text at sentence boundaries."""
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
                # Fall back to the last whitespace or hard cut.
                space = window.rfind(" ")
                if space >= int(max_chars * 0.6):
                    end = start + space + 1
        ranges.append((start, end))
        if end >= length:
            break
        next_start = max(end - overlap, start + 1)
        start = next_start
    return ranges


def _provision_for_block(block: TextBlock) -> tuple[str | None, str | None]:
    """Return (provision_number, heading_remainder) for a block."""
    number, rest = detect_provision_number(block.text)
    if number:
        return number, rest
    return None, None


def _assign_blocks_to_chunks(
    source_id: str,
    blocks: list[TextBlock],
    ranges: list[tuple[int, int]],
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[list[ChunkRecord], list[ProvisionRecord]]:
    chunks: list[ChunkRecord] = []
    provision_blocks: dict[str, dict[str, Any]] = {}
    provision_order: list[str] = []
    current_provision: str | None = None
    current_provision_heading: str | None = None

    # Group blocks into "units" that share a provision number (for chunking).
    units: list[dict[str, Any]] = []
    for block, (start, end) in zip(blocks, ranges):
        text = block.text
        if not text:
            continue
        number, remainder = _provision_for_block(block)
        if number:
            current_provision = number
            current_provision_heading = remainder or None
        elif is_chapter_heading(text):
            # Chapter/section headings are structural: keep them as standalone
            # non-provision units so they never leak into the preceding
            # provision's text, location range or chunk.
            units.append(
                {
                    "text": text,
                    "block": block,
                    "start": start,
                    "end": end,
                    "provision": None,
                    "heading": block.heading,
                }
            )
            continue
        # Record provision text blocks (including the provision's own block).
        if current_provision:
            if current_provision not in provision_blocks:
                provision_order.append(current_provision)
                loc = {
                    "provision_number": current_provision,
                    "heading": block.heading,
                    "paragraph": block.paragraph,
                    "char_start": start,
                    "char_end": end,
                }
                if block.page is not None:
                    loc["page"] = block.page
                if block.line_start is not None:
                    loc["line_start"] = block.line_start
                    loc["line_end"] = block.line_end or block.line_start
                if block.ocr:
                    loc["ocr"] = True
                provision_blocks[current_provision] = {
                    "number": current_provision,
                    "heading": current_provision_heading,
                    "text_parts": [],
                    "location": {k: v for k, v in loc.items() if v is not None},
                    "chunk_ids": [],
                }
            provision_blocks[current_provision]["text_parts"].append(text)
            if provision_blocks[current_provision]["heading"] is None and current_provision_heading:
                provision_blocks[current_provision]["heading"] = current_provision_heading
            ploc = provision_blocks[current_provision]["location"]
            if end > int(ploc.get("char_end", end)):
                ploc["char_end"] = end
            if start < int(ploc.get("char_start", start)):
                ploc["char_start"] = start
            if block.line_start is not None:
                ploc["line_start"] = min(int(ploc.get("line_start", block.line_start)), block.line_start)
                block_line_end = block.line_end or block.line_start
                ploc["line_end"] = max(int(ploc.get("line_end", block_line_end)), block_line_end)
        units.append(
            {
                "text": text,
                "block": block,
                "start": start,
                "end": end,
                "provision": current_provision,
                "heading": block.heading,
            }
        )

    # Build chunks grouped by consecutive provision; split long units.
    def flush(group: list[dict[str, Any]]) -> None:
        if not group:
            return
        text = "\n".join(item["text"] for item in group).strip()
        if not text:
            return
        first_block: TextBlock = group[0]["block"]
        last_block: TextBlock = group[-1]["block"]
        provision = group[0]["provision"]
        loc: dict[str, Any] = {}
        if first_block.page is not None:
            loc["page"] = first_block.page
            if last_block.page is not None and last_block.page != first_block.page:
                loc["page_end"] = last_block.page
        if first_block.heading:
            loc["heading"] = first_block.heading
        if first_block.paragraph is not None:
            loc["paragraph"] = first_block.paragraph
            if last_block.paragraph is not None and last_block.paragraph != first_block.paragraph:
                loc["paragraph_end"] = last_block.paragraph
        if first_block.line_start is not None:
            loc["line_start"] = first_block.line_start
            loc["line_end"] = last_block.line_end or last_block.line_start or first_block.line_start
        if provision:
            loc["provision_number"] = provision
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
            f"{loc.get('char_start', '')}:{loc.get('char_end', '')}:{provision or ''}"
        )
        chunk_id = stable_chunk_id(source_id, location_key, text)
        chunk = ChunkRecord(
            chunk_id=chunk_id,
            source_id=source_id,
            ordinal=len(chunks),
            text=text,
            location=loc,
            provision_number=provision,
            heading=first_block.heading,
            ocr=bool(loc.get("ocr")),
            metadata={"ocr": bool(loc.get("ocr"))},
        )
        chunks.append(chunk)
        if provision and provision in provision_blocks:
            provision_blocks[provision]["chunk_ids"].append(chunk_id)

    group: list[dict[str, Any]] = []
    group_chars = 0
    for unit in units:
        unit_text: str = unit["text"]
        unit_provision = unit["provision"]
        # Split oversized single unit into overlapping sub-units.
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
                loc: dict[str, Any] = {}
                if block.page is not None:
                    loc["page"] = block.page
                if block.heading:
                    loc["heading"] = block.heading
                if block.paragraph is not None:
                    loc["paragraph"] = block.paragraph
                if block.line_start is not None:
                    loc["line_start"] = block.line_start
                    if block.line_end is not None:
                        loc["line_end"] = block.line_end
                if unit_provision:
                    loc["provision_number"] = unit_provision
                loc["char_start"] = unit["start"] + sub_start
                loc["char_end"] = unit["start"] + sub_end
                if block.ocr:
                    loc["ocr"] = True
                for extra_key, extra_value in (block.location or {}).items():
                    if extra_key not in loc and extra_value is not None:
                        loc[extra_key] = extra_value
                location_key = (
                    f"{loc.get('page', '')}:{loc.get('heading', '')}:{loc.get('paragraph', '')}:"
                    f"{loc.get('char_start', '')}:{loc.get('char_end', '')}:{unit_provision or ''}"
                )
                chunk = ChunkRecord(
                    chunk_id=stable_chunk_id(source_id, location_key, sub_text),
                    source_id=source_id,
                    ordinal=len(chunks),
                    text=sub_text,
                    location=loc,
                    provision_number=unit_provision,
                    heading=block.heading,
                    ocr=bool(block.ocr),
                    metadata={"ocr": bool(block.ocr), "split": True},
                )
                chunks.append(chunk)
                if unit_provision and unit_provision in provision_blocks:
                    provision_blocks[unit_provision]["chunk_ids"].append(chunk.chunk_id)
            continue
        if group and (group[0]["provision"] != unit_provision or group_chars + len(unit_text) > chunk_size):
            flush(group)
            group, group_chars = [], 0
        group.append(unit)
        group_chars += len(unit_text) + 1
    flush(group)

    provisions: list[ProvisionRecord] = []
    for order, number in enumerate(provision_order, start=1):
        data = provision_blocks[number]
        text = "\n".join(data["text_parts"]).strip()
        if not text:
            continue
        provisions.append(
            ProvisionRecord(
                number=number,
                text=text,
                order=order,
                location=data["location"],
                heading=data["heading"],
                chunk_ids=list(data["chunk_ids"]),
            )
        )
    return chunks, provisions


# ---------------------------------------------------------------------------
# Public entry point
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
    """Parse a supported document into normalized text, chunks and provisions."""
    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        raise ParseFailure(f"Document does not exist: {file_path}", stage="parse", file=str(file_path))
    fmt = format or detect_format(file_path, content_type=content_type)
    fmt = fmt.lower()
    if fmt in {"md", "markdown"}:
        fmt = "markdown"
    if fmt not in SUPPORTED_FORMATS:
        raise ParseFailure(
            f"Unsupported format {fmt!r}; supported: {', '.join(SUPPORTED_FORMATS)}",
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
    else:  # pragma: no cover - guarded above
        raise ParseFailure(f"Unsupported format {fmt!r}", stage="parse", file=str(file_path))

    # Remove empty blocks and assemble normalized text with offsets.
    blocks = [block for block in blocks if block.text and block.text.strip()]
    text, ranges = _assemble_text(blocks)
    chunks, provisions = _assign_blocks_to_chunks(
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
            errors.append({"stage": "parse", "message": "No extractable text was found in the document"})
    elif errors:
        parse_status = "partial"
    # PDF OCR status adjustment: if some pages failed OCR but others parsed.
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
        provisions=provisions,
        parse_status=parse_status,
        ocr_status=ocr_status,
        errors=errors,
        page_count=page_count or (extra_meta.get("page_count") or 0),
        ocr_pages=ocr_pages,
        metadata=metadata,
    )
