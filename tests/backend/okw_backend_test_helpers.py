"""Shared non-fixture helpers for the backend test suite.

This module intentionally has a unique name: ``tests/qa`` also provides a
top-level ``conftest.py``, and a single pytest invocation collecting both
suites can otherwise let the other directory's ``conftest`` module shadow the
helper imports in backend tests.  Pytest fixtures remain in
``tests/backend/conftest.py`` for automatic discovery.
"""

from __future__ import annotations

import io
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
for path in (str(SRC), str(Path(__file__).resolve().parent)):
    if path not in sys.path:
        sys.path.insert(0, path)

from backend.config import Settings  # noqa: E402


def make_settings(repo_root: Path, **overrides) -> Settings:
    params = {
        "repo_root": repo_root,
        "data_dir": Path("data"),
        "llm_base_url": None,
        "llm_model": None,
        "llm_api_key": None,
        "embedding_provider": "local_hash",
        "auto_commit": False,
        "auto_sync": False,
        "ocr_enabled": True,
    }
    params.update(overrides)
    return Settings(_env_file=None, **params)


def write_txt(path: Path, text: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    default = (
        "Test Administrative Procedure Regulation\n\n"
        "Article 1 This regulation applies to fictional test procedures.\n\n"
        "Article 2 Applicants shall submit Form A within 15 working days.\n\n"
        "Article 3 The competent authority shall decide within 20 working days.\n"
    )
    path.write_text(text or default, encoding="utf-8")
    return path


def write_md(path: Path, text: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    default = (
        "# Test Markdown Regulation\n\n"
        "## Chapter I General Provisions\n\n"
        "### Article 1 Scope\n\n"
        "This regulation applies to fictional test procedures.\n\n"
        "### Article 2 Submission\n\n"
        "Applicants shall submit Form A within 15 working days.\n"
    )
    path.write_text(text or default, encoding="utf-8")
    return path


def make_docx(path: Path) -> Path:
    from docx import Document

    path.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()
    doc.add_heading("Test DOCX Regulation", level=1)
    doc.add_paragraph("Article 1 This regulation applies to test procedures.")
    doc.add_heading("Article 2 Submission", level=2)
    doc.add_paragraph("Applicants shall submit Form A within 15 working days.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Form"
    table.cell(0, 1).text = "Deadline"
    table.cell(1, 0).text = "Form A"
    table.cell(1, 1).text = "15 working days"
    doc.save(str(path))
    return path


def make_docx_with_soft_breaks(path: Path, paragraphs: list[str | list[str]]) -> Path:
    """Build a DOCX where list items become soft line breaks inside one paragraph."""
    from docx import Document

    path.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()
    for spec in paragraphs:
        lines = [spec] if isinstance(spec, str) else list(spec)
        paragraph = doc.add_paragraph()
        for index, line in enumerate(lines):
            if index:
                paragraph.add_run().add_break()
            paragraph.add_run(line)
    doc.save(str(path))
    return path


def make_pdf(path: Path, pages: list[str] | None = None) -> Path:
    import pymupdf

    path.parent.mkdir(parents=True, exist_ok=True)
    pages = pages or [
        "Test PDF Regulation\nArticle 1 This regulation applies to test procedures.",
        "Article 2 Applicants shall submit Form A within 15 working days.",
    ]
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text, fontsize=11)
    doc.save(str(path))
    doc.close()
    return path


def make_scanned_pdf(
    path: Path, text: str = "Article 7 The applicant shall submit Form B."
) -> Path:
    import pymupdf
    from PIL import Image, ImageDraw, ImageFont

    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (1100, 260), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 38)
    draw.text((40, 90), text, fill="black", font=font)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    doc = pymupdf.open()
    page = doc.new_page(width=1100, height=260)
    page.insert_image(page.rect, stream=buffer.getvalue())
    doc.save(str(path))
    doc.close()
    return path


def run_git(cwd: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr}\n{result.stdout}")
    return result.stdout.strip()


def init_git_repo(workspace: Path, branch: str = "main") -> Path:
    run_git(workspace, "init", "-b", branch)
    run_git(workspace, "config", "user.name", "Test User")
    run_git(workspace, "config", "user.email", "test@example.invalid")
    (workspace / ".gitignore").write_text(
        "data/indexes/\ndata/sync/\n__pycache__/\n.pytest_cache/\n", encoding="utf-8"
    )
    return workspace
