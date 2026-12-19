"""Rebuildable graph (LadybugDB) and vector (LanceDB) projections from the Wiki.

The Wiki Markdown (plus raw source chunks) is the source of truth.  Both
projections are derived data:

* the graph projection contains only ontology entity types (``ENTITY_TYPES``)
  and ontology-allowed relations (``RELATION_SPECS``); every record is owned by
  a Wiki ``page_id`` so page-scoped deletion/replacement is exact;
* the vector projection embeds compiled Wiki pages/chunks and raw source chunks
  with the configured embedder (``local_hash`` deterministic fallback or an
  OpenAI-compatible embedding endpoint);
* a full rebuild produces a fresh index directory; an incremental update diffs
  page records and source chunks and replaces only the stale records.

Index directory layout (``data/indexes/versions/<index_version>/``)::

    graph.lbug        LadybugDB database
    vectors/          LanceDB directory (wiki_pages, wiki_chunks, source_chunks)
    pages.json        snapshot of compiled Wiki page records
    sources.json      snapshot of source metadata + extracted text
    meta.json         index metadata / revision tracking
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from . import COMPILER_VERSION, ONTOLOGY_VERSION, WIKI_SCHEMA_VERSION
from .embeddings import Embedder, build_embedder
from .errors import ProjectionFailure, WikiValidationError
from .graph_store import GraphStore
from .ids import (
    normalize_key,
    normalize_provision_number,
    normalize_whitespace,
    sha256_bytes,
    sha256_file,
    sha256_text,
    stable_concept_id,
    stable_jurisdiction_id,
    stable_procedure_id,
    stable_regulation_id,
    stable_source_id,
    stable_wiki_chunk_id,
)
from .ontology import (
    ENTITY_TYPES,
    JURISDICTION_NAMES,
    RELATION_SPECS,
    normalize_jurisdiction,
    normalize_relation_name,
    normalize_validity_status,
)
from .vector_store import VectorStore
from .wiki import _cached_source_index, _canonical_provision_number, load_wiki_pages

_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def _sha(value: Any) -> str:
    return sha256_text(_canonical(value))


def _truncate(text: str, limit: int = 160) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def make_index_version(wiki_revision: str | None = None) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    rev = re.sub(r"[^A-Za-z0-9]", "", wiki_revision or "")[:7] or "local"
    return f"idx-{stamp}-{rev}"


def _canonical_page_id(value: Any) -> str:
    """Normalize a Wiki page id/path to the snapshot form (no ``.md``)."""
    text = str(value or "").strip().replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    if text.endswith(".md"):
        text = text[:-3]
    return text


def _staging_dir(target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    return target.parent / f".{target.name}.staging-{os.getpid()}-{uuid4().hex[:8]}"


def _replace_retry(src: Path, dst: Path, *, attempts: int = 100) -> None:
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt + 1 >= attempts:
                raise
            time.sleep(0.02)


def _publish_staging(stage: Path, target: Path) -> None:
    """Swap a fully built staging directory into ``target`` atomically enough
    that a failed build never replaces the previous complete index."""
    if not target.exists():
        _replace_retry(stage, target)
        return
    backup = target.parent / f".{target.name}.backup-{os.getpid()}-{uuid4().hex[:8]}"
    _replace_retry(target, backup)
    try:
        _replace_retry(stage, target)
    except BaseException:
        try:
            if not target.exists():
                _replace_retry(backup, target)
        except Exception:
            pass
        raise
    shutil.rmtree(backup, ignore_errors=True)


# ---------------------------------------------------------------------------
# Corpus loading
# ---------------------------------------------------------------------------


@dataclass
class Corpus:
    pages: dict[str, dict[str, Any]]
    manifest: dict[str, Any]
    source_docs: list[dict[str, Any]]
    source_meta_by_id: dict[str, dict[str, Any]]
    source_chunks: dict[str, list[dict[str, Any]]]


def _load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _snapshot_failure(sid: str, message: str) -> ProjectionFailure:
    return ProjectionFailure(
        f"Source snapshot for {sid!r} failed integrity validation: {message}",
        stage="projection",
        details={"source_id": sid, "reason": message},
    )


_WS_TOKEN_RE = re.compile(r"\s+|\S")
_WS_ONLY_RE = re.compile(r"\s+")


def _normalized_text_with_offsets(text: str) -> tuple[str, list[tuple[int, int]]]:
    """Collapse whitespace like ``normalize_whitespace`` and map offsets back.

    Used only for legacy chunks that do not carry explicit character offsets;
    each normalized character records the original ``(start, end)`` span.
    """
    chars: list[str] = []
    spans: list[tuple[int, int]] = []
    pending_ws: tuple[int, int] | None = None
    for match in _WS_TOKEN_RE.finditer(text or ""):
        token = match.group(0)
        if _WS_ONLY_RE.fullmatch(token):
            pending_ws = (match.start(), match.end())
            continue
        if pending_ws is not None and chars:
            chars.append(" ")
            spans.append(pending_ws)
        pending_ws = None
        chars.append(token)
        spans.append((match.start(), match.end()))
    return "".join(chars), spans


def _locate_original_snapshot(sid: str, source_dir: Path, meta: dict[str, Any]) -> Path:
    try:
        matches = sorted(path for path in source_dir.glob("original.*") if path.is_file())
    except OSError as exc:
        raise _snapshot_failure(sid, f"cannot inspect original source files: {exc}") from exc
    if not matches:
        raise _snapshot_failure(sid, f"original source file is missing under {source_dir}")

    local_file = meta.get("local_file")
    if local_file in (None, ""):
        if len(matches) > 1:
            raise _snapshot_failure(
                sid, "multiple original.* files found and metadata local_file does not identify one"
            )
        return matches[0]
    if not isinstance(local_file, str):
        raise _snapshot_failure(sid, "metadata local_file must be a string")
    raw = local_file.strip().replace("\\", "/")
    if not raw:
        raise _snapshot_failure(sid, "metadata local_file is empty")
    rel = Path(raw)
    try:
        source_resolved = source_dir.resolve()
    except OSError as exc:
        raise _snapshot_failure(sid, f"cannot resolve source directory: {exc}") from exc

    if rel.is_absolute():
        candidates = [rel]
    else:
        # SourceStore records local_file relative to the data directory
        # (sources/<id>/original.ext); also accept sources-dir-relative or
        # source-dir-relative legacy forms.
        candidates = [
            source_dir.parent.parent / rel,
            source_dir.parent / rel,
            source_dir / rel,
        ]

    resolved: Path | None = None
    escaped = False
    for candidate in candidates:
        try:
            current = candidate.resolve()
        except OSError:
            continue
        if current == source_resolved or source_resolved in current.parents:
            if current.is_file():
                resolved = current
                break
        else:
            escaped = True
    if resolved is None:
        if escaped:
            raise _snapshot_failure(
                sid, f"metadata local_file {local_file!r} points outside the source directory"
            )
        raise _snapshot_failure(
            sid,
            f"metadata local_file {local_file!r} does not identify an existing original file under {source_dir}",
        )
    try:
        known = {path.resolve() for path in matches}
    except OSError as exc:
        raise _snapshot_failure(sid, f"cannot resolve original source files: {exc}") from exc
    if resolved not in known:
        raise _snapshot_failure(
            sid, f"metadata local_file {local_file!r} does not identify an original.* snapshot file"
        )
    return resolved


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _meta_page_count(meta: dict[str, Any]) -> int:
    value = meta.get("page_count")
    if value in (None, ""):
        metadata = meta.get("metadata")
        if isinstance(metadata, dict):
            value = metadata.get("page_count")
    return value if _is_int(value) and value > 0 else 0


def _parse_provision_records(
    sid: str,
    provisions: list[Any] | None,
    extracted: str,
    page_count: int,
) -> dict[str, list[dict[str, Any]]]:
    """Validate ``provisions.json`` records and index them by canonical number.

    The records are part of the source snapshot: their number, character range
    and text must agree with the extracted text, so a chunk cannot be
    "verified" against a fabricated provision record.
    """
    records: dict[str, list[dict[str, Any]]] = {}
    if not provisions:
        return records
    text_index = _cached_source_index(extracted)
    paragraph_count = len(text_index.paragraphs)
    for index, raw in enumerate(provisions):
        if not isinstance(raw, dict):
            raise _snapshot_failure(sid, f"provision record #{index} must be a JSON object")
        number = raw.get("number")
        if not isinstance(number, str) or not number.strip():
            raise _snapshot_failure(sid, f"provision record #{index} has an invalid number")
        number = number.strip()
        key = _canonical_provision_number(number)
        if key is None:
            raise _snapshot_failure(
                sid, f"provision record #{index} has unrecognized number {number!r}"
            )
        location = raw.get("location")
        if location is None:
            location = {}
        elif not isinstance(location, dict):
            raise _snapshot_failure(
                sid, f"provision record #{index} ({number}) location must be a JSON object"
            )
        loc_prov_raw = location.get("provision_number")
        if loc_prov_raw not in (None, ""):
            if not isinstance(loc_prov_raw, str):
                raise _snapshot_failure(
                    sid,
                    f"provision record #{index} ({number}) location.provision_number must be a string",
                )
            loc_key = _canonical_provision_number(loc_prov_raw)
            if loc_key is None or loc_key != key:
                raise _snapshot_failure(
                    sid,
                    f"provision record #{index} ({number}) location.provision_number "
                    f"{loc_prov_raw!r} conflicts with its number",
                )
        char_start = location.get("char_start")
        char_end = location.get("char_end")
        has_start = char_start not in (None, "")
        has_end = char_end not in (None, "")
        if has_start != has_end:
            raise _snapshot_failure(
                sid,
                f"provision record #{index} ({number}) location has only one of "
                "char_start/char_end",
            )
        if has_start:
            if (
                not _is_int(char_start)
                or not _is_int(char_end)
                or char_start < 0
                or char_end > len(extracted)
                or char_start >= char_end
            ):
                raise _snapshot_failure(
                    sid,
                    f"provision record #{index} ({number}) has invalid char range "
                    f"{char_start}:{char_end} for extracted text length {len(extracted)}",
                )
            text = raw.get("text")
            if isinstance(text, str) and text.strip():
                if normalize_whitespace(extracted[char_start:char_end]) != normalize_whitespace(text):
                    raise _snapshot_failure(
                        sid,
                        f"provision record #{index} ({number}) text does not match extracted text "
                        f"at char {char_start}:{char_end}",
                    )
            spans = text_index.spans_for(key)
            if not any(
                span_start <= char_start and char_end <= span_end
                for span_start, span_end in spans
            ):
                raise _snapshot_failure(
                    sid,
                    f"provision record #{index} ({number}) char range {char_start}:{char_end} "
                    "does not belong to that provision in the referenced source text",
                )
        for field_name in ("paragraph", "paragraph_end", "page", "page_end", "line_start", "line_end"):
            value = location.get(field_name)
            if value not in (None, "") and not _is_int(value):
                raise _snapshot_failure(
                    sid,
                    f"provision record #{index} ({number}) location.{field_name} must be an integer",
                )
        paragraph = location.get("paragraph")
        if paragraph not in (None, "") and has_start:
            if paragraph < 1 or paragraph > paragraph_count:
                raise _snapshot_failure(
                    sid,
                    f"provision record #{index} ({number}) location.paragraph {paragraph} is out "
                    f"of range for the referenced source text ({paragraph_count} paragraphs)",
                )
            p_start, p_end, _ = text_index.paragraphs[paragraph - 1]
            if not (p_start <= char_start < p_end):
                raise _snapshot_failure(
                    sid,
                    f"provision record #{index} ({number}) char range {char_start}:{char_end} "
                    f"is not located at location.paragraph {paragraph}",
                )
        page = location.get("page")
        if page not in (None, ""):
            if page_count <= 0 or page < 1 or page > page_count:
                raise _snapshot_failure(
                    sid,
                    f"provision record #{index} ({number}) location.page {page} is out of range "
                    f"for the referenced source text ({page_count} pages)",
                )
        if has_start:
            records.setdefault(key, []).append(
                {
                    "number": number,
                    "key": key,
                    "location": location,
                    "text": raw.get("text") if isinstance(raw.get("text"), str) else "",
                }
            )
    return records


def _validate_chunk_location_metadata(
    sid: str,
    chunk_index: int,
    raw_chunk: dict[str, Any],
    location: dict[str, Any],
    start: int,
    end: int,
    extracted: str,
    *,
    provision_records: dict[str, list[dict[str, Any]]] | None = None,
    page_count: int = 0,
) -> None:
    """Verify chunk provision/paragraph/page/line labels match the source.

    Character offsets alone are not enough: a chunk whose text/offsets are
    authentic must not be published with a fabricated or mislabelled
    ``provision_number`` / ``location.provision_number`` / ``paragraph`` /
    ``page`` / line metadata.  Labels are checked against the extracted text
    markers, the snapshot's ``provisions.json`` records and the chunk's own
    character range.
    """
    chunk_prov_value = raw_chunk.get("provision_number")
    if chunk_prov_value not in (None, ""):
        if not isinstance(chunk_prov_value, str):
            raise _snapshot_failure(
                sid, f"chunk #{chunk_index} provision_number must be a string"
            )
    chunk_prov_raw = str(chunk_prov_value).strip() if chunk_prov_value not in (None, "") else ""
    loc_prov_value = location.get("provision_number")
    if loc_prov_value not in (None, ""):
        if not isinstance(loc_prov_value, str):
            raise _snapshot_failure(
                sid, f"chunk #{chunk_index} location.provision_number must be a string"
            )
    loc_prov_raw = str(loc_prov_value).strip() if loc_prov_value not in (None, "") else ""
    chunk_key: str | None = None
    loc_key: str | None = None
    if chunk_prov_raw:
        chunk_key = _canonical_provision_number(chunk_prov_raw)
        if chunk_key is None:
            raise _snapshot_failure(
                sid,
                f"chunk #{chunk_index} has unrecognized provision_number {chunk_prov_raw!r}",
            )
    if loc_prov_raw:
        loc_key = _canonical_provision_number(loc_prov_raw)
        if loc_key is None:
            raise _snapshot_failure(
                sid,
                f"chunk #{chunk_index} location has unrecognized provision_number {loc_prov_raw!r}",
            )
    if chunk_key and loc_key and chunk_key != loc_key:
        raise _snapshot_failure(
            sid,
            f"chunk #{chunk_index} provision_number {chunk_prov_raw!r} conflicts with "
            f"location.provision_number {loc_prov_raw!r}",
        )
    effective_key = chunk_key or loc_key
    effective_raw = chunk_prov_raw or loc_prov_raw
    text_index = _cached_source_index(extracted)
    if effective_key:
        spans = text_index.spans_for(effective_key)
        if not spans:
            raise _snapshot_failure(
                sid,
                f"chunk #{chunk_index} provision_number {effective_raw!r} does not exist in the "
                "referenced source text",
            )
        if not any(
            span_start <= start and end <= span_end
            for span_start, span_end in spans
        ):
            raise _snapshot_failure(
                sid,
                f"chunk #{chunk_index} char range {start}:{end} does not belong to provision "
                f"{effective_raw!r}",
            )

    covering_records: list[dict[str, Any]] = []
    if effective_key and provision_records:
        candidates = provision_records.get(effective_key, [])
        if not candidates:
            raise _snapshot_failure(
                sid,
                f"chunk #{chunk_index} provision_number {effective_raw!r} does not exist in the "
                "source provisions snapshot",
            )
        covering_records = [
            record
            for record in candidates
            if int(record["location"]["char_start"]) <= start
            and end <= int(record["location"]["char_end"])
        ]
        if not covering_records:
            raise _snapshot_failure(
                sid,
                f"chunk #{chunk_index} char range {start}:{end} does not belong to provision "
                f"record {effective_raw!r}",
            )

    paragraph_count = len(text_index.paragraphs)
    paragraph_raw = location.get("paragraph")
    paragraph: int | None = None
    if paragraph_raw not in (None, ""):
        if isinstance(paragraph_raw, bool) or not isinstance(paragraph_raw, int):
            raise _snapshot_failure(
                sid, f"chunk #{chunk_index} location.paragraph must be an integer"
            )
        paragraph = paragraph_raw
        if paragraph < 1 or paragraph > paragraph_count:
            raise _snapshot_failure(
                sid,
                f"chunk #{chunk_index} location.paragraph {paragraph} is out of range for the "
                f"referenced source text ({paragraph_count} paragraphs)",
            )
        p_start, p_end, _ = text_index.paragraphs[paragraph - 1]
        if not (p_start <= start < p_end):
            raise _snapshot_failure(
                sid,
                f"chunk #{chunk_index} char range {start}:{end} is not located at "
                f"location.paragraph {paragraph}",
            )
        if effective_key and effective_key not in text_index.paragraph_provisions[paragraph - 1]:
            raise _snapshot_failure(
                sid,
                f"chunk #{chunk_index} location.paragraph {paragraph} does not belong to "
                f"provision {effective_raw!r}",
            )

    paragraph_end_raw = location.get("paragraph_end")
    if paragraph_end_raw not in (None, ""):
        if isinstance(paragraph_end_raw, bool) or not isinstance(paragraph_end_raw, int):
            raise _snapshot_failure(
                sid, f"chunk #{chunk_index} location.paragraph_end must be an integer"
            )
        paragraph_end = paragraph_end_raw
        if paragraph_end < 1 or paragraph_end > paragraph_count:
            raise _snapshot_failure(
                sid,
                f"chunk #{chunk_index} location.paragraph_end {paragraph_end} is out of range for "
                f"the referenced source text ({paragraph_count} paragraphs)",
            )
        if paragraph is not None and paragraph_end < paragraph:
            raise _snapshot_failure(
                sid,
                f"chunk #{chunk_index} location.paragraph_end {paragraph_end} precedes "
                f"location.paragraph {paragraph}",
            )
        pe_start, pe_end, _ = text_index.paragraphs[paragraph_end - 1]
        if not (pe_start < end <= pe_end):
            raise _snapshot_failure(
                sid,
                f"chunk #{chunk_index} char range {start}:{end} does not end at "
                f"location.paragraph_end {paragraph_end}",
            )
        if effective_key and effective_key not in text_index.paragraph_provisions[paragraph_end - 1]:
            raise _snapshot_failure(
                sid,
                f"chunk #{chunk_index} location.paragraph_end {paragraph_end} does not belong to "
                f"provision {effective_raw!r}",
            )

    page_raw = location.get("page")
    page: int | None = None
    if page_raw not in (None, ""):
        if not _is_int(page_raw):
            raise _snapshot_failure(
                sid, f"chunk #{chunk_index} location.page must be an integer"
            )
        page = page_raw
        if page_count <= 0 or page < 1 or page > page_count:
            raise _snapshot_failure(
                sid,
                f"chunk #{chunk_index} location.page {page} is out of range for the "
                f"referenced source text ({page_count} pages)",
            )
    page_end_raw = location.get("page_end")
    page_end: int | None = None
    if page_end_raw not in (None, ""):
        if not _is_int(page_end_raw):
            raise _snapshot_failure(
                sid, f"chunk #{chunk_index} location.page_end must be an integer"
            )
        page_end = page_end_raw
        if page is None:
            raise _snapshot_failure(
                sid, f"chunk #{chunk_index} location.page_end requires location.page"
            )
        if page_end < page:
            raise _snapshot_failure(
                sid,
                f"chunk #{chunk_index} location.page_end {page_end} precedes location.page {page}",
            )
        if page_count <= 0 or page_end < 1 or page_end > page_count:
            raise _snapshot_failure(
                sid,
                f"chunk #{chunk_index} location.page_end {page_end} is out of range for the "
                f"referenced source text ({page_count} pages)",
            )

    line_start_raw = location.get("line_start")
    line_start: int | None = None
    if line_start_raw not in (None, ""):
        if not _is_int(line_start_raw):
            raise _snapshot_failure(
                sid, f"chunk #{chunk_index} location.line_start must be an integer"
            )
        line_start = line_start_raw
        if line_start < 1:
            raise _snapshot_failure(
                sid,
                f"chunk #{chunk_index} location.line_start {line_start} is out of range",
            )
    line_end_raw = location.get("line_end")
    line_end: int | None = None
    if line_end_raw not in (None, ""):
        if not _is_int(line_end_raw):
            raise _snapshot_failure(
                sid, f"chunk #{chunk_index} location.line_end must be an integer"
            )
        line_end = line_end_raw
        if line_start is None:
            raise _snapshot_failure(
                sid, f"chunk #{chunk_index} location.line_end requires location.line_start"
            )
        if line_end < line_start:
            raise _snapshot_failure(
                sid,
                f"chunk #{chunk_index} location.line_end {line_end} precedes "
                f"location.line_start {line_start}",
            )

    for record in covering_records:
        rec_location = record["location"]
        rec_number = record["number"]
        rec_start = int(rec_location["char_start"])
        starts_record = start == rec_start
        rec_paragraph = rec_location.get("paragraph")
        if _is_int(rec_paragraph) and paragraph is not None:
            if paragraph < rec_paragraph:
                raise _snapshot_failure(
                    sid,
                    f"chunk #{chunk_index} location.paragraph {paragraph} precedes provision "
                    f"record {rec_number!r} paragraph {rec_paragraph}",
                )
            if starts_record and paragraph != rec_paragraph:
                raise _snapshot_failure(
                    sid,
                    f"chunk #{chunk_index} location.paragraph {paragraph} conflicts with "
                    f"provision record {rec_number!r} paragraph {rec_paragraph}",
                )
        rec_page = rec_location.get("page")
        if _is_int(rec_page) and page is not None:
            if page < rec_page:
                raise _snapshot_failure(
                    sid,
                    f"chunk #{chunk_index} location.page {page} precedes provision record "
                    f"{rec_number!r} page {rec_page}",
                )
            if starts_record and page != rec_page:
                raise _snapshot_failure(
                    sid,
                    f"chunk #{chunk_index} location.page {page} conflicts with provision "
                    f"record {rec_number!r} page {rec_page}",
                )
        rec_line_start = rec_location.get("line_start")
        rec_line_end = rec_location.get("line_end")
        if _is_int(rec_line_start) and line_start is not None:
            if line_start < rec_line_start:
                raise _snapshot_failure(
                    sid,
                    f"chunk #{chunk_index} location.line_start {line_start} precedes provision "
                    f"record {rec_number!r} line_start {rec_line_start}",
                )
            if starts_record and line_start != rec_line_start:
                raise _snapshot_failure(
                    sid,
                    f"chunk #{chunk_index} location.line_start {line_start} conflicts with "
                    f"provision record {rec_number!r} line_start {rec_line_start}",
                )
            if _is_int(rec_line_end) and line_end is not None and line_end > rec_line_end:
                raise _snapshot_failure(
                    sid,
                    f"chunk #{chunk_index} location.line_end {line_end} exceeds provision "
                    f"record {rec_number!r} line_end {rec_line_end}",
                )


def _validate_source_snapshot(
    sid: str,
    source_dir: Path,
    raw_entry: dict[str, Any],
    meta: dict[str, Any],
    chunks: list[Any],
    extracted: str,
    provisions: list[Any] | None = None,
) -> None:
    """Verify source provenance and chunk/extracted-text consistency before projection.

    Original bytes are content-addressed by SHA-256, so a tampered original,
    metadata hash or manifest hash is fatal.  Chunks must match the snapshot's
    own extracted text (whitespace-normalized) at their recorded character
    offsets, in order, without uncovered non-whitespace gaps or trailing text.
    Validation is read-only and never re-parses/re-OCRs the original.
    """
    meta_sid = meta.get("source_id")
    if meta_sid not in (None, ""):
        if str(meta_sid) != sid:
            raise _snapshot_failure(
                sid, f"metadata source_id {meta_sid!r} does not match manifest key {sid!r}"
            )
    manifest_sid = raw_entry.get("source_id")
    if manifest_sid not in (None, ""):
        if str(manifest_sid) != sid:
            raise _snapshot_failure(
                sid, f"manifest source_id {manifest_sid!r} does not match manifest key {sid!r}"
            )

    original_path = _locate_original_snapshot(sid, source_dir, meta)
    try:
        actual_sha = sha256_file(original_path)
    except OSError as exc:
        raise _snapshot_failure(sid, f"cannot read original source file {original_path}: {exc}") from exc
    meta_sha = meta.get("sha256")
    if not isinstance(meta_sha, str) or not meta_sha.strip():
        raise _snapshot_failure(sid, "source metadata is missing sha256")
    meta_sha = meta_sha.strip().lower()
    manifest_sha = raw_entry.get("sha256")
    if not isinstance(manifest_sha, str) or not manifest_sha.strip():
        raise _snapshot_failure(sid, "import manifest entry is missing sha256")
    manifest_sha = manifest_sha.strip().lower()
    if meta_sha != actual_sha or manifest_sha != actual_sha:
        # Windows Git checkouts/archives may normalize text line endings when
        # no .gitattributes rule protects the file.  For text originals only,
        # accept a hash that matches the LF/CRLF-equivalent bytes; content
        # changes can never match these candidates.
        fmt = str(meta.get("format") or "").lower()
        ext = original_path.suffix.lower()
        if fmt in {"txt", "markdown", "md"} or ext in {".txt", ".md", ".markdown"}:
            try:
                data = original_path.read_bytes()
            except OSError as exc:
                raise _snapshot_failure(
                    sid, f"cannot read original source file {original_path}: {exc}"
                ) from exc
            lf = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
            candidates: list[bytes] = [lf, lf.replace(b"\n", b"\r\n")]
            for candidate in candidates:
                if candidate == data:
                    continue
                digest = sha256_bytes(candidate)
                if digest == meta_sha and digest == manifest_sha:
                    actual_sha = digest
                    break
    if meta_sha != actual_sha:
        raise _snapshot_failure(
            sid,
            f"original file SHA-256 {actual_sha} does not match metadata sha256 {meta_sha}",
        )
    if manifest_sha != actual_sha:
        raise _snapshot_failure(
            sid,
            f"original file SHA-256 {actual_sha} does not match import manifest sha256 {manifest_sha}",
        )
    derived_sid = stable_source_id(actual_sha)
    if derived_sid != sid:
        raise _snapshot_failure(
            sid, f"source id does not match SHA-256 derived id {derived_sid}"
        )

    chunk_count = len(chunks)
    for label, container in (("source metadata", meta), ("import manifest", raw_entry)):
        if "chunk_count" not in container:
            raise _snapshot_failure(sid, f"{label} is missing chunk_count")
        value = container.get("chunk_count")
        if isinstance(value, bool) or not isinstance(value, int):
            raise _snapshot_failure(sid, f"{label} chunk_count must be an integer")
        if value != chunk_count:
            raise _snapshot_failure(
                sid,
                f"{label} chunk_count {value} does not match chunks.json count {chunk_count}",
            )

    seen_chunk_ids: set[str] = set()
    ordinals: list[int | None] = []
    prev_start = -1
    covered_until = 0
    norm_ext: str | None = None
    norm_offsets: list[tuple[int, int]] | None = None
    page_count = _meta_page_count(meta)
    provision_records = _parse_provision_records(sid, provisions, extracted, page_count)
    prev_page_end: int | None = None
    prev_line_start: int | None = None
    prev_line_end: int | None = None

    for index, raw_chunk in enumerate(chunks):
        if not isinstance(raw_chunk, dict):
            raise _snapshot_failure(sid, f"chunk #{index} must be a JSON object")
        chunk_sid = raw_chunk.get("source_id")
        if chunk_sid is not None and str(chunk_sid) != sid:
            raise _snapshot_failure(
                sid, f"chunk #{index} source_id {chunk_sid!r} does not match {sid!r}"
            )
        chunk_id = raw_chunk.get("chunk_id")
        if chunk_id is not None:
            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise _snapshot_failure(sid, f"chunk #{index} has an invalid chunk_id")
            if chunk_id in seen_chunk_ids:
                raise _snapshot_failure(sid, f"duplicate chunk_id {chunk_id!r} at chunk #{index}")
            seen_chunk_ids.add(chunk_id)
        if raw_chunk.get("ordinal") is not None:
            ordinal = raw_chunk.get("ordinal")
            if isinstance(ordinal, bool) or not isinstance(ordinal, int):
                raise _snapshot_failure(sid, f"chunk #{index} ordinal must be an integer")
            ordinals.append(ordinal)
        else:
            ordinals.append(None)

        text = raw_chunk.get("text")
        if not isinstance(text, str):
            raise _snapshot_failure(sid, f"chunk #{index} text must be a string")
        chunk_norm = normalize_whitespace(text)
        if not chunk_norm:
            raise _snapshot_failure(sid, f"chunk #{index} text is empty")

        location = raw_chunk.get("location")
        if location is None:
            location = {}
        elif not isinstance(location, dict):
            raise _snapshot_failure(sid, f"chunk #{index} location must be a JSON object")
        char_start = location.get("char_start")
        char_end = location.get("char_end")
        has_start = char_start is not None
        has_end = char_end is not None
        if has_start != has_end:
            raise _snapshot_failure(
                sid, f"chunk #{index} location has only one of char_start/char_end"
            )
        if has_start:
            if (
                isinstance(char_start, bool)
                or not isinstance(char_start, int)
                or isinstance(char_end, bool)
                or not isinstance(char_end, int)
            ):
                raise _snapshot_failure(
                    sid, f"chunk #{index} char_start/char_end must be integers"
                )
            if char_start < 0 or char_end > len(extracted) or char_start >= char_end:
                raise _snapshot_failure(
                    sid,
                    f"chunk #{index} char range {char_start}:{char_end} is invalid for "
                    f"extracted text length {len(extracted)}",
                )
            if normalize_whitespace(extracted[char_start:char_end]) != chunk_norm:
                raise _snapshot_failure(
                    sid,
                    f"chunk #{index} text does not match extracted text at trusted location "
                    f"char {char_start}:{char_end} (misaligned or altered chunk)",
                )
            start, end = char_start, char_end
        else:
            # Legacy chunks without explicit offsets: locate by normalized
            # whitespace in order, then enforce the same coverage checks.
            if norm_ext is None or norm_offsets is None:
                norm_ext, norm_offsets = _normalized_text_with_offsets(extracted)
            search_from = 0
            while True:
                pos = norm_ext.find(chunk_norm, search_from)
                if pos < 0:
                    raise _snapshot_failure(
                        sid,
                        f"chunk #{index} text cannot be located in extracted text by normalized whitespace",
                    )
                start = norm_offsets[pos][0]
                end = norm_offsets[pos + len(chunk_norm) - 1][1]
                if start > prev_start:
                    break
                search_from = pos + 1
            if normalize_whitespace(extracted[start:end]) != chunk_norm:
                raise _snapshot_failure(
                    sid, f"chunk #{index} could not be aligned to extracted text at char {start}:{end}"
                )
        _validate_chunk_location_metadata(
            sid,
            index,
            raw_chunk,
            location,
            start,
            end,
            extracted,
            provision_records=provision_records,
            page_count=page_count,
        )

        page_raw = location.get("page")
        if _is_int(page_raw):
            page_end_raw = location.get("page_end")
            effective_page_end = page_end_raw if _is_int(page_end_raw) else page_raw
            if prev_page_end is not None and page_raw < prev_page_end:
                raise _snapshot_failure(
                    sid,
                    f"chunk #{index} location.page {page_raw} precedes the previous chunk's "
                    f"page {prev_page_end}",
                )
            prev_page_end = effective_page_end

        line_start_raw = location.get("line_start")
        if _is_int(line_start_raw):
            line_end_raw = location.get("line_end")
            effective_line_end = line_end_raw if _is_int(line_end_raw) else line_start_raw
            if prev_line_start is not None and line_start_raw < prev_line_start:
                raise _snapshot_failure(
                    sid,
                    f"chunk #{index} location.line_start {line_start_raw} precedes the previous "
                    f"chunk's line_start {prev_line_start}",
                )
            if prev_line_end is not None and effective_line_end < prev_line_end:
                raise _snapshot_failure(
                    sid,
                    f"chunk #{index} location.line_end {effective_line_end} precedes the "
                    f"previous chunk's line_end {prev_line_end}",
                )
            prev_line_start = line_start_raw
            prev_line_end = effective_line_end

        if start <= prev_start:
            raise _snapshot_failure(
                sid,
                f"chunk #{index} is out of order or overlaps a prior chunk start "
                f"(char {start} after {prev_start})",
            )
        if start > covered_until:
            gap = extracted[covered_until:start]
            if normalize_whitespace(gap):
                raise _snapshot_failure(
                    sid,
                    f"extracted text between char {covered_until} and {start} is not covered "
                    "by any chunk (gap or missing chunk)",
                )
        if end > covered_until:
            covered_until = end
        prev_start = start

    if covered_until < len(extracted) and normalize_whitespace(extracted[covered_until:]):
        raise _snapshot_failure(
            sid,
            f"extracted text after char {covered_until} is not covered by any chunk "
            "(gap or missing chunk)",
        )
    if any(value is not None for value in ordinals) and any(value is None for value in ordinals):
        raise _snapshot_failure(sid, "chunks have a partially missing ordinal sequence")
    present_ordinals = [value for value in ordinals if value is not None]
    if present_ordinals:
        if present_ordinals != list(range(chunk_count)) and present_ordinals != list(
            range(1, chunk_count + 1)
        ):
            raise _snapshot_failure(
                sid, "chunk ordinals are not contiguous/ordered (gap or misalignment)"
            )


def load_corpus(
    settings: Any,
    *,
    wiki_dir: Path | None = None,
    sources_dir: Path | None = None,
    manifest_path: Path | None = None,
) -> Corpus:
    wiki_dir = Path(wiki_dir or settings.wiki_path)
    sources_dir = Path(sources_dir or settings.sources_path)
    manifest_path = Path(manifest_path) if manifest_path else (sources_dir.parent / "manifests" / "imports.json")
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ProjectionFailure(
                f"Import manifest {manifest_path} is unreadable or corrupt: {exc}", stage="projection"
            ) from exc
    else:
        manifest = {"sources": {}}
    if not isinstance(manifest, dict) or not isinstance(manifest.get("sources", {}), dict):
        raise ProjectionFailure("Import manifest has an invalid 'sources' structure", stage="projection")
    manifest_sources = manifest.get("sources", {})

    source_texts: dict[str, str] = {}
    source_meta_by_id: dict[str, dict[str, Any]] = {}
    source_chunks: dict[str, list[dict[str, Any]]] = {}
    failed_source_ids: set[str] = set()
    for sid in sorted(manifest_sources):
        if not isinstance(manifest_sources[sid], dict):
            raise ProjectionFailure(
                f"Import manifest entry for {sid!r} must be a JSON object", stage="projection"
            )
        raw_entry = manifest_sources[sid]
        source_dir = sources_dir / sid
        meta_path = source_dir / "meta.json"
        if not source_dir.exists():
            raise ProjectionFailure(
                f"Source directory for {sid!r} is missing at {source_dir}; rebuild after restoring source snapshots",
                stage="projection",
            )
        if not meta_path.exists():
            raise ProjectionFailure(
                f"Source metadata for {sid!r} is missing at {meta_path}; cannot publish an incomplete index",
                stage="projection",
            )
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ProjectionFailure(
                f"Source metadata for {sid!r} is unreadable: {exc}", stage="projection"
            ) from exc
        if not isinstance(meta, dict):
            raise ProjectionFailure(f"Source metadata for {sid!r} must be a JSON object", stage="projection")
        meta_sid = meta.get("source_id")
        if meta_sid in (None, ""):
            meta["source_id"] = sid
        elif str(meta_sid) != sid:
            raise _snapshot_failure(
                sid, f"metadata source_id {meta_sid!r} does not match manifest key {sid!r}"
            )
        parse_status = str(meta.get("parse_status") or raw_entry.get("parse_status") or "unknown").lower()
        if parse_status == "failed":
            # Failed parses must never become question-answering sources.
            failed_source_ids.add(sid)
            continue

        extracted = source_dir / "extracted.txt"
        chunks_file = source_dir / "chunks.json"
        if not extracted.exists():
            raise ProjectionFailure(
                f"Extracted text for {sid!r} is missing at {extracted}; cannot publish an incomplete index",
                stage="projection",
            )
        if not chunks_file.exists():
            raise ProjectionFailure(
                f"Chunk snapshot for {sid!r} is missing at {chunks_file}; cannot publish an incomplete index",
                stage="projection",
            )
        try:
            chunks = json.loads(chunks_file.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ProjectionFailure(
                f"Chunk snapshot for {sid!r} is unreadable: {exc}", stage="projection"
            ) from exc
        if not isinstance(chunks, list):
            raise ProjectionFailure(f"Chunk snapshot for {sid!r} must be a JSON list", stage="projection")
        try:
            text_value = extracted.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise ProjectionFailure(
                f"Extracted text for {sid!r} is unreadable: {exc}", stage="projection"
            ) from exc
        provisions_file = source_dir / "provisions.json"
        provisions_value: list[Any] | None = None
        if provisions_file.exists():
            try:
                provisions_value = json.loads(provisions_file.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                raise ProjectionFailure(
                    f"Provision snapshot for {sid!r} is unreadable: {exc}", stage="projection"
                ) from exc
            if not isinstance(provisions_value, list):
                raise ProjectionFailure(
                    f"Provision snapshot for {sid!r} must be a JSON list", stage="projection"
                )
        _validate_source_snapshot(
            sid, source_dir, raw_entry, meta, chunks, text_value, provisions_value
        )
        meta["parse_status"] = parse_status
        source_meta_by_id[sid] = meta
        source_texts[sid] = text_value
        source_chunks[sid] = chunks

    raw_pages = load_wiki_pages(
        wiki_dir,
        sources_manifest=manifest,
        source_texts=source_texts,
        validate=True,
    )
    # Normalize page keys to canonical page_id (no ``.md``) so snapshots,
    # project_page_graphs and incremental diffs all use the same identifiers.
    pages: dict[str, dict[str, Any]] = {}
    for path_key, record in raw_pages.items():
        fm = record.get("frontmatter") or {}
        if record.get("page_type") == "source":
            sid = str(fm.get("source_id") or fm.get("id") or "")
            if str(fm.get("parse_status") or "").lower() == "failed" or sid in failed_source_ids:
                continue
        page_id = _canonical_page_id(record.get("page_id") or record.get("id") or path_key)
        normalized = dict(record)
        normalized["page_id"] = page_id
        normalized.setdefault("path", path_key)
        pages[page_id] = normalized

    source_docs: list[dict[str, Any]] = []
    for sid in sorted(source_meta_by_id):
        meta = source_meta_by_id[sid]
        validity = {
            "status": normalize_validity_status(meta.get("validity_status")),
            "effective_from": meta.get("effective_from"),
            "effective_to": meta.get("effective_to"),
        }
        doc = {
            "source_id": sid,
            "id": sid,
            "title": meta.get("title") or sid,
            "regulation_name": meta.get("title") or sid,
            "regulation_id": meta.get("regulation_id"),
            "official_url": meta.get("official_url"),
            "issuing_authority": meta.get("issuing_authority"),
            "publication_date": meta.get("publication_date"),
            "jurisdiction": meta.get("jurisdiction"),
            "document_type": meta.get("document_type"),
            "validity_status": validity["status"],
            "effective_from": validity["effective_from"],
            "effective_to": validity["effective_to"],
            "validity": validity,
            "sha256": meta.get("sha256"),
            "local_file": meta.get("local_file"),
            "format": meta.get("format"),
            "origin": meta.get("origin"),
            "parse_status": meta.get("parse_status"),
            "ocr_status": meta.get("ocr_status"),
            "chunk_count": meta.get("chunk_count", len(source_chunks.get(sid, []))),
            "text": source_texts.get(sid),
        }
        doc["chunks_hash"] = _source_chunks_hash(doc, source_chunks.get(sid, []))
        source_docs.append(doc)

    return Corpus(
        pages=pages,
        manifest=manifest,
        source_docs=source_docs,
        source_meta_by_id=source_meta_by_id,
        source_chunks=source_chunks,
    )


def _source_chunks_hash(doc: dict[str, Any], chunks: list[dict[str, Any]]) -> str:
    payload = {
        "source_id": doc["source_id"],
        "title": doc.get("title"),
        "validity": doc.get("validity"),
        "official_url": doc.get("official_url"),
        "chunks": [
            {
                "chunk_id": c.get("chunk_id"),
                "text": c.get("text"),
                "location": c.get("location"),
                "provision_number": c.get("provision_number"),
            }
            for c in chunks
        ],
    }
    return _sha(payload)


# ---------------------------------------------------------------------------
# Graph projection
# ---------------------------------------------------------------------------


class _PageGraphBuilder:
    def __init__(self, page_id: str) -> None:
        self.page_id = page_id
        self.nodes: dict[tuple[str, str], dict[str, Any]] = {}
        self.edges: list[dict[str, Any]] = []
        self._edge_keys: set[tuple[str, str, str]] = set()

    def add_node(
        self,
        node_type: str,
        entity_id: str,
        title: str | None = None,
        properties: dict[str, Any] | None = None,
    ) -> str:
        if node_type not in ENTITY_TYPES:
            raise ProjectionFailure(f"Unknown ontology entity type {node_type!r}", stage="projection")
        if not entity_id:
            raise ProjectionFailure(f"Empty entity id for {node_type} on page {self.page_id}", stage="projection")
        key = (node_type, entity_id)
        uid = f"{self.page_id}::{node_type}::{entity_id}"
        if key not in self.nodes:
            self.nodes[key] = {
                "uid": uid,
                "id": entity_id,
                "title": title or entity_id,
                "type": node_type,
                "page_id": self.page_id,
                "properties": dict(properties or {}),
            }
        else:
            existing = self.nodes[key]
            if properties:
                merged = dict(existing.get("properties") or {})
                for prop_key, value in properties.items():
                    if prop_key not in merged or merged[prop_key] in (None, "", [], {}):
                        merged[prop_key] = value
                existing["properties"] = merged
            if (not existing.get("title") or existing["title"] == entity_id) and title and title != entity_id:
                existing["title"] = title
        return uid

    def add_edge(
        self,
        relation: str,
        subject_type: str,
        subject_id: str,
        object_type: str,
        object_id: str,
        *,
        evidence: list[dict[str, Any]] | None = None,
        source_id: str | None = None,
        provision_number: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        relation = normalize_relation_name(relation)
        spec = RELATION_SPECS.get(relation)
        if not spec:
            raise ProjectionFailure(f"Relation {relation!r} is not allowed by the ontology", stage="projection")
        if spec != (subject_type, object_type):
            raise ProjectionFailure(
                f"Relation {relation} must connect {spec[0]} -> {spec[1]}, got {subject_type} -> {object_type}",
                stage="projection",
            )
        subject = self.nodes.get((subject_type, subject_id))
        obj = self.nodes.get((object_type, object_id))
        if subject is None or obj is None:
            raise ProjectionFailure(
                f"Edge {relation} references unprojected node on page {self.page_id}: "
                f"{subject_type}/{subject_id} -> {object_type}/{object_id}",
                stage="projection",
            )
        key = (relation, subject["uid"], obj["uid"])
        if key in self._edge_keys:
            return
        self._edge_keys.add(key)
        self.edges.append(
            {
                "relation": relation,
                "subject_type": subject_type,
                "subject_uid": subject["uid"],
                "object_type": object_type,
                "object_uid": obj["uid"],
                "evidence": evidence or [],
                "source_id": source_id,
                "provision_number": provision_number,
                "metadata": metadata or {},
            }
        )

    def as_dict(self) -> dict[str, Any]:
        return {"nodes": list(self.nodes.values()), "edges": list(self.edges)}


def _validity_from_fm(fm: dict[str, Any]) -> dict[str, Any]:
    validity = fm.get("validity") if isinstance(fm.get("validity"), dict) else {}
    return {
        "status": normalize_validity_status(fm.get("validity_status") or validity.get("status")),
        "effective_from": fm.get("effective_from") or validity.get("effective_from"),
        "effective_to": fm.get("effective_to") or validity.get("effective_to"),
    }


def _jurisdiction_codes(raw: Any) -> list[str]:
    jurisdiction = normalize_jurisdiction(raw)
    if jurisdiction == "both":
        return ["national", "shaanxi"]
    if jurisdiction in {"national", "shaanxi"}:
        return [jurisdiction]
    return []


def _source_info_from_pages(pages: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    info: dict[str, dict[str, Any]] = {}
    for record in pages.values():
        if record.get("page_type") != "source":
            continue
        fm = record["frontmatter"]
        sid = str(fm.get("source_id") or fm.get("id") or "")
        if not sid:
            continue
        info[sid] = {
            "source_id": sid,
            "title": fm.get("title") or sid,
            "regulation_name": fm.get("regulation_title") or fm.get("title") or sid,
            "regulation_id": fm.get("regulation_id"),
            "official_url": fm.get("official_url"),
            "validity": _validity_from_fm(fm),
            "issuing_authority": fm.get("issuing_authority"),
            "publication_date": fm.get("publication_date"),
            "jurisdiction": fm.get("jurisdiction"),
        }
    return info


def _source_evidence(
    source_id: str | None,
    source_info: dict[str, dict[str, Any]],
    *,
    location: dict[str, Any] | None = None,
    excerpt: str | None = None,
    provision_number: str | None = None,
    fallback_title: str | None = None,
    fallback_url: str | None = None,
    fallback_validity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    info = source_info.get(source_id or "", {})
    return {
        "source_id": source_id,
        "source_title": info.get("title") or fallback_title or source_id,
        "regulation_name": info.get("regulation_name") or fallback_title or source_id,
        "official_url": info.get("official_url") or fallback_url,
        "provision_number": provision_number,
        "location": dict(location or {"description": "document"}),
        "excerpt": excerpt or "",
        "validity": info.get("validity") or fallback_validity or {"status": "unknown"},
        "wiki_page": f"sources/{source_id}" if source_id else None,
    }


def _claim_evidence(
    claim: dict[str, Any],
    source_info: dict[str, dict[str, Any]],
    page_id: str,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for raw in claim.get("evidence") or []:
        if not isinstance(raw, dict):
            continue
        entry = dict(raw)
        sid = entry.get("source_id") or claim.get("source_id")
        info = source_info.get(str(sid) or "", {})
        entry["source_id"] = sid
        if not entry.get("source_title"):
            entry["source_title"] = info.get("title") or sid
        if not entry.get("regulation_name"):
            entry["regulation_name"] = info.get("regulation_name") or info.get("title") or sid
        if not entry.get("official_url"):
            entry["official_url"] = info.get("official_url")
        if not entry.get("validity"):
            entry["validity"] = claim.get("validity") or info.get("validity") or {"status": "unknown"}
        if not entry.get("wiki_page"):
            entry["wiki_page"] = f"sources/{sid}" if sid else page_id
        if not entry.get("location"):
            entry["location"] = {"description": "document"}
        out.append(entry)
    if not out:
        sid = claim.get("source_id")
        out.append(
            _source_evidence(
                sid,
                source_info,
                location={"description": "document"},
                excerpt=claim.get("text") or "",
                provision_number=claim.get("provision_number"),
            )
        )
    return out


def _add_jurisdiction(builder: _PageGraphBuilder, code: str, evidence: list[dict[str, Any]], source_id: str | None, metadata: dict[str, Any]) -> str:
    jid = stable_jurisdiction_id(code)
    name = JURISDICTION_NAMES.get(code, code)
    builder.add_node("Jurisdiction", jid, name, {"code": code, "name": name})
    return jid


def _add_claim(
    builder: _PageGraphBuilder,
    claim: dict[str, Any],
    about_relation: str,
    about_type: str,
    about_id: str,
    source_info: dict[str, dict[str, Any]],
    page_id: str,
    page_type: str,
) -> None:
    claim_id = str(claim.get("id") or "").strip()
    text = str(claim.get("text") or claim.get("statement") or "").strip()
    if not claim_id or not text:
        return
    evidence = _claim_evidence(claim, source_info, page_id)
    source_id = claim.get("source_id") or (evidence[0].get("source_id") if evidence else None)
    provision_number = claim.get("provision_number")
    builder.add_node(
        "Claim",
        claim_id,
        _truncate(text, 160),
        {
            "text": text,
            "status": claim.get("status") or "supported",
            "source_id": source_id,
            "provision_number": provision_number,
            "provision_id": claim.get("provision_id"),
            "validity": claim.get("validity") or {"status": "unknown"},
            "conflict_group": claim.get("conflict_group"),
            "conflicts_with": claim.get("conflicts_with") or [],
            "evidence": evidence,
            "wiki_page": page_id,
            "page_type": page_type,
        },
    )
    meta: dict[str, Any] = {"claim_id": claim_id, "page_id": page_id}
    if claim.get("conflict_group"):
        meta["conflict_group"] = claim.get("conflict_group")
    builder.add_edge(
        about_relation,
        "Claim",
        claim_id,
        about_type,
        about_id,
        evidence=evidence,
        source_id=source_id,
        provision_number=provision_number,
        metadata=meta,
    )
    provision_id = claim.get("provision_id")
    if provision_id:
        builder.add_node(
            "Provision",
            str(provision_id),
            str(provision_number or provision_id),
            {
                "number": provision_number,
                "provision_id": provision_id,
                "source_id": source_id,
                "stub": True,
            },
        )
        builder.add_edge(
            "SUPPORTED_BY",
            "Claim",
            claim_id,
            "Provision",
            str(provision_id),
            evidence=evidence,
            source_id=source_id,
            provision_number=provision_number,
            metadata=meta,
        )
    for extra_concept_id in claim.get("concept_ids") or []:
        if extra_concept_id and extra_concept_id != about_id:
            builder.add_node("Concept", str(extra_concept_id), str(extra_concept_id), {"stub": True})
            builder.add_edge(
                "ABOUT_CONCEPT",
                "Claim",
                claim_id,
                "Concept",
                str(extra_concept_id),
                evidence=evidence,
                source_id=source_id,
                provision_number=provision_number,
                metadata=meta,
            )
    for extra_procedure_id in claim.get("procedure_ids") or []:
        if extra_procedure_id:
            builder.add_node("Procedure", str(extra_procedure_id), str(extra_procedure_id), {"stub": True})
            builder.add_edge(
                "ABOUT_PROCEDURE",
                "Claim",
                claim_id,
                "Procedure",
                str(extra_procedure_id),
                evidence=evidence,
                source_id=source_id,
                provision_number=provision_number,
                metadata=meta,
            )


def project_page_graphs(pages: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Project compiled Wiki pages to ontology graph nodes/edges (page-scoped)."""
    source_info = _source_info_from_pages(pages)

    concept_lookup: dict[str, dict[str, Any]] = {}
    procedure_lookup: dict[str, dict[str, Any]] = {}
    regulation_lookup: dict[str, dict[str, Any]] = {}
    for record in pages.values():
        fm = record["frontmatter"]
        page_type = record.get("page_type")
        if page_type == "concept" and fm.get("id"):
            entry = {"id": str(fm["id"]), "title": str(fm.get("title") or fm["id"])}
            concept_lookup[normalize_key(entry["title"])] = entry
            for alias in fm.get("aliases") or []:
                concept_lookup.setdefault(normalize_key(str(alias)), entry)
        elif page_type == "procedure" and fm.get("id"):
            entry = {"id": str(fm["id"]), "title": str(fm.get("title") or fm["id"])}
            procedure_lookup[normalize_key(entry["title"])] = entry
        elif page_type == "source":
            reg_id = fm.get("regulation_id")
            if reg_id:
                entry = {"id": str(reg_id), "title": str(fm.get("regulation_title") or fm.get("title") or reg_id)}
                regulation_lookup[str(reg_id)] = entry
                regulation_lookup.setdefault(normalize_key(entry["title"]), entry)

    def resolve_concept(title: str) -> dict[str, Any]:
        return concept_lookup.get(normalize_key(title)) or {"id": stable_concept_id(title), "title": title}

    def resolve_procedure(title: str) -> dict[str, Any]:
        return procedure_lookup.get(normalize_key(title)) or {"id": stable_procedure_id(title), "title": title}

    def resolve_regulation(ref: str) -> dict[str, Any]:
        return regulation_lookup.get(ref) or regulation_lookup.get(normalize_key(ref)) or {"id": ref, "title": ref}

    result: dict[str, dict[str, Any]] = {}
    for page_path, record in sorted(pages.items()):
        page_id = _canonical_page_id(record.get("page_id") or page_path)
        page_type = record["page_type"]
        fm = record["frontmatter"]
        title = str(record.get("title") or page_id)
        builder = _PageGraphBuilder(page_id)
        claims = record.get("claims") or []

        if page_type == "source":
            source_id = str(fm.get("source_id") or fm.get("id") or "")
            regulation_id = str(
                fm.get("regulation_id")
                or stable_regulation_id(
                    title,
                    jurisdiction=str(fm.get("jurisdiction") or ""),
                    effective_from=fm.get("effective_from"),
                    publication_date=fm.get("publication_date"),
                )
            )
            regulation_title = str(fm.get("regulation_title") or title)
            validity = _validity_from_fm(fm)
            jurisdiction = normalize_jurisdiction(fm.get("jurisdiction"))
            doc_evidence = [
                _source_evidence(
                    source_id,
                    source_info,
                    location={"description": "document"},
                    excerpt=title,
                    fallback_title=title,
                    fallback_url=fm.get("official_url"),
                    fallback_validity=validity,
                )
            ]
            builder.add_node(
                "Source",
                source_id,
                title,
                {
                    "source_id": source_id,
                    "title": title,
                    "official_url": fm.get("official_url"),
                    "issuing_authority": fm.get("issuing_authority"),
                    "publication_date": fm.get("publication_date"),
                    "jurisdiction": jurisdiction,
                    "document_type": fm.get("document_type"),
                    "validity": validity,
                    "sha256": fm.get("sha256"),
                    "local_file": fm.get("local_file"),
                    "parse_status": fm.get("parse_status"),
                    "ocr_status": fm.get("ocr_status"),
                    "chunk_count": fm.get("chunk_count"),
                    "wiki_page": page_id,
                },
            )
            builder.add_node(
                "Regulation",
                regulation_id,
                regulation_title,
                {
                    "title": regulation_title,
                    "jurisdiction": jurisdiction,
                    "validity": validity,
                    "issuing_authority": fm.get("issuing_authority"),
                    "publication_date": fm.get("publication_date"),
                    "document_type": fm.get("document_type"),
                    "official_url": fm.get("official_url"),
                    "source_id": source_id,
                    "wiki_page": page_id,
                },
            )
            builder.add_edge(
                "DOCUMENTS",
                "Source",
                source_id,
                "Regulation",
                regulation_id,
                evidence=doc_evidence,
                source_id=source_id,
                metadata={"regulation_name": regulation_title, "source_id": source_id},
            )
            if jurisdiction in {"national", "shaanxi"}:
                jid = _add_jurisdiction(builder, jurisdiction, doc_evidence, source_id, {"regulation_name": regulation_title})
                builder.add_edge(
                    "APPLIES_IN",
                    "Regulation",
                    regulation_id,
                    "Jurisdiction",
                    jid,
                    evidence=doc_evidence,
                    source_id=source_id,
                    metadata={"regulation_name": regulation_title, "source_id": source_id, "jurisdiction": jurisdiction},
                )
            for prov in record.get("provisions") or []:
                prov_id = str(prov.get("id") or "").strip()
                number = str(prov.get("number") or "").strip()
                text = str(prov.get("text") or "")
                if not prov_id:
                    continue
                location = prov.get("location") or {}
                evidence = [
                    _source_evidence(
                        source_id,
                        source_info,
                        location=location,
                        excerpt=text,
                        provision_number=number,
                        fallback_title=regulation_title,
                        fallback_url=fm.get("official_url"),
                        fallback_validity=validity,
                    )
                ]
                builder.add_node(
                    "Provision",
                    prov_id,
                    number or prov_id,
                    {
                        "number": number,
                        "heading": prov.get("heading"),
                        "text": text,
                        "order": prov.get("order"),
                        "regulation_id": regulation_id,
                        "regulation_title": regulation_title,
                        "source_id": source_id,
                        "location": location,
                        "validity": validity,
                        "official_url": fm.get("official_url"),
                        "evidence": evidence,
                        "wiki_page": page_id,
                    },
                )
                builder.add_edge(
                    "HAS_PROVISION",
                    "Regulation",
                    regulation_id,
                    "Provision",
                    prov_id,
                    evidence=evidence,
                    source_id=source_id,
                    provision_number=number,
                    metadata={
                        "regulation_name": regulation_title,
                        "source_id": source_id,
                        "provision_number": number,
                        "page_id": page_id,
                    },
                )
            for claim in claims:
                _add_claim(
                    builder, claim, "ABOUT_REGULATION", "Regulation", regulation_id, source_info, page_id, page_type
                )

        elif page_type == "concept":
            concept_id = str(fm.get("id") or "")
            summary = str(fm.get("summary") or "")
            source_ids = [str(s) for s in (fm.get("source_ids") or []) if s]
            primary_source = source_ids[0] if source_ids else None
            builder.add_node(
                "Concept",
                concept_id,
                title,
                {
                    "summary": summary,
                    "aliases": fm.get("aliases") or [],
                    "jurisdiction": fm.get("jurisdiction"),
                    "source_ids": source_ids,
                    "related_concepts": fm.get("related_concepts") or [],
                    "related_procedures": fm.get("related_procedures") or [],
                    "tags": fm.get("tags") or [],
                    "wiki_page": page_id,
                },
            )
            rel_evidence = (
                [
                    _source_evidence(
                        primary_source,
                        source_info,
                        location={"description": "concept page"},
                        excerpt=summary or title,
                    )
                ]
                if primary_source
                else []
            )
            for rel_title in fm.get("related_concepts") or []:
                target = resolve_concept(str(rel_title))
                builder.add_node("Concept", target["id"], target["title"], {"stub": True})
                builder.add_edge(
                    "RELATED_TO",
                    "Concept",
                    concept_id,
                    "Concept",
                    target["id"],
                    evidence=rel_evidence,
                    source_id=primary_source,
                    metadata={"page_id": page_id},
                )
            for rel_title in fm.get("related_procedures") or []:
                target = resolve_procedure(str(rel_title))
                builder.add_node("Procedure", target["id"], target["title"], {"stub": True})
                builder.add_edge(
                    "RELATED_PROCEDURE",
                    "Concept",
                    concept_id,
                    "Procedure",
                    target["id"],
                    evidence=rel_evidence,
                    source_id=primary_source,
                    metadata={"page_id": page_id},
                )
            for claim in claims:
                _add_claim(builder, claim, "ABOUT_CONCEPT", "Concept", concept_id, source_info, page_id, page_type)
                provision_id = claim.get("provision_id")
                if provision_id:
                    builder.add_node(
                        "Provision",
                        str(provision_id),
                        str(claim.get("provision_number") or provision_id),
                        {"number": claim.get("provision_number"), "provision_id": provision_id, "stub": True},
                    )
                    builder.add_edge(
                        "DEFINES",
                        "Provision",
                        str(provision_id),
                        "Concept",
                        concept_id,
                        evidence=_claim_evidence(claim, source_info, page_id),
                        source_id=claim.get("source_id"),
                        provision_number=claim.get("provision_number"),
                        metadata={"claim_id": claim.get("id"), "page_id": page_id},
                    )

        elif page_type == "procedure":
            procedure_id = str(fm.get("id") or "")
            summary = str(fm.get("summary") or "")
            source_ids = [str(s) for s in (fm.get("source_ids") or []) if s]
            primary_source = source_ids[0] if source_ids else None
            builder.add_node(
                "Procedure",
                procedure_id,
                title,
                {
                    "summary": summary,
                    "steps": fm.get("steps") or [],
                    "requirements": fm.get("requirements") or [],
                    "jurisdiction": fm.get("jurisdiction"),
                    "source_ids": source_ids,
                    "related_concepts": fm.get("related_concepts") or [],
                    "regulation_ids": fm.get("regulation_ids") or [],
                    "tags": fm.get("tags") or [],
                    "wiki_page": page_id,
                },
            )
            rel_evidence = (
                [
                    _source_evidence(
                        primary_source,
                        source_info,
                        location={"description": "procedure page"},
                        excerpt=summary or title,
                    )
                ]
                if primary_source
                else []
            )
            for rel_title in fm.get("related_concepts") or []:
                target = resolve_concept(str(rel_title))
                builder.add_node("Concept", target["id"], target["title"], {"stub": True})
                builder.add_edge(
                    "PROCEDURE_RELATED_CONCEPT",
                    "Procedure",
                    procedure_id,
                    "Concept",
                    target["id"],
                    evidence=rel_evidence,
                    source_id=primary_source,
                    metadata={"page_id": page_id},
                )
            for code in _jurisdiction_codes(fm.get("jurisdiction")):
                jid = _add_jurisdiction(builder, code, rel_evidence, primary_source, {"page_id": page_id})
                builder.add_edge(
                    "PROCEDURE_APPLIES_IN",
                    "Procedure",
                    procedure_id,
                    "Jurisdiction",
                    jid,
                    evidence=rel_evidence,
                    source_id=primary_source,
                    metadata={"page_id": page_id, "jurisdiction": code},
                )
            for ref in fm.get("regulation_ids") or []:
                reg = resolve_regulation(str(ref))
                builder.add_node("Regulation", reg["id"], reg["title"], {"stub": True})
                builder.add_edge(
                    "GOVERNED_BY",
                    "Procedure",
                    procedure_id,
                    "Regulation",
                    reg["id"],
                    evidence=rel_evidence,
                    source_id=primary_source,
                    metadata={"page_id": page_id, "regulation_name": reg["title"]},
                )
            for claim in claims:
                _add_claim(builder, claim, "ABOUT_PROCEDURE", "Procedure", procedure_id, source_info, page_id, page_type)
                provision_id = claim.get("provision_id")
                if provision_id:
                    builder.add_node(
                        "Provision",
                        str(provision_id),
                        str(claim.get("provision_number") or provision_id),
                        {"number": claim.get("provision_number"), "provision_id": provision_id, "stub": True},
                    )
                    builder.add_edge(
                        "GOVERNS",
                        "Provision",
                        str(provision_id),
                        "Procedure",
                        procedure_id,
                        evidence=_claim_evidence(claim, source_info, page_id),
                        source_id=claim.get("source_id"),
                        provision_number=claim.get("provision_number"),
                        metadata={"claim_id": claim.get("id"), "page_id": page_id},
                    )

        elif page_type == "scenario":
            scenario_id = str(fm.get("id") or "")
            description = str(fm.get("description") or "")
            source_ids = [str(s) for s in (fm.get("source_ids") or []) if s]
            primary_source = source_ids[0] if source_ids else None
            builder.add_node(
                "Scenario",
                scenario_id,
                title,
                {
                    "description": description,
                    "facts": fm.get("facts") or [],
                    "jurisdiction": fm.get("jurisdiction"),
                    "source_ids": source_ids,
                    "concept_titles": fm.get("concept_titles") or [],
                    "procedure_titles": fm.get("procedure_titles") or [],
                    "regulation_ids": fm.get("regulation_ids") or [],
                    "wiki_page": page_id,
                },
            )
            rel_evidence = (
                [
                    _source_evidence(
                        primary_source,
                        source_info,
                        location={"description": "scenario page"},
                        excerpt=description or title,
                    )
                ]
                if primary_source
                else []
            )
            for rel_title in fm.get("concept_titles") or []:
                target = resolve_concept(str(rel_title))
                builder.add_node("Concept", target["id"], target["title"], {"stub": True})
                builder.add_edge(
                    "SCENARIO_INVOLVES",
                    "Scenario",
                    scenario_id,
                    "Concept",
                    target["id"],
                    evidence=rel_evidence,
                    source_id=primary_source,
                    metadata={"page_id": page_id},
                )
            for rel_title in fm.get("procedure_titles") or []:
                target = resolve_procedure(str(rel_title))
                builder.add_node("Procedure", target["id"], target["title"], {"stub": True})
                builder.add_edge(
                    "SCENARIO_USES_PROCEDURE",
                    "Scenario",
                    scenario_id,
                    "Procedure",
                    target["id"],
                    evidence=rel_evidence,
                    source_id=primary_source,
                    metadata={"page_id": page_id},
                )
            for ref in fm.get("regulation_ids") or []:
                reg = resolve_regulation(str(ref))
                builder.add_node("Regulation", reg["id"], reg["title"], {"stub": True})
                builder.add_edge(
                    "SCENARIO_GOVERNED_BY",
                    "Scenario",
                    scenario_id,
                    "Regulation",
                    reg["id"],
                    evidence=rel_evidence,
                    source_id=primary_source,
                    metadata={"page_id": page_id, "regulation_name": reg["title"]},
                )
            for code in _jurisdiction_codes(fm.get("jurisdiction")):
                jid = _add_jurisdiction(builder, code, rel_evidence, primary_source, {"page_id": page_id})
                builder.add_edge(
                    "SCENARIO_APPLIES_IN",
                    "Scenario",
                    scenario_id,
                    "Jurisdiction",
                    jid,
                    evidence=rel_evidence,
                    source_id=primary_source,
                    metadata={"page_id": page_id, "jurisdiction": code},
                )
            for claim in claims:
                _add_claim(builder, claim, "ABOUT_SCENARIO", "Scenario", scenario_id, source_info, page_id, page_type)

        result[page_id] = builder.as_dict()
    return result


# ---------------------------------------------------------------------------
# Wiki chunking / embedding rows
# ---------------------------------------------------------------------------


def _clean_body(body: str) -> str:
    return _COMMENT_RE.sub("", body or "").strip()


def _paragraphs_with_headings(body: str, default_heading: str) -> list[tuple[str, str]]:
    blocks: list[tuple[str, str]] = []
    current_heading = default_heading
    buffer: list[str] = []

    def flush() -> None:
        nonlocal buffer
        text = "\n".join(buffer).strip()
        if text:
            blocks.append((current_heading, text))
        buffer = []

    for raw_line in body.splitlines():
        line = raw_line.rstrip()
        heading_match = re.match(r"^(#{1,6})\s+(.*)$", line.strip())
        if heading_match:
            flush()
            current_heading = heading_match.group(2).strip() or current_heading
            blocks.append((current_heading, line.strip()))
            continue
        if not line.strip():
            flush()
            continue
        buffer.append(line)
    flush()
    return blocks


def _split_text(text: str, size: int, overlap: int) -> list[str]:
    if len(text) <= size:
        return [text]
    step = max(1, size - max(0, overlap))
    pieces: list[str] = []
    start = 0
    while start < len(text):
        piece = text[start : start + size].strip()
        if piece:
            pieces.append(piece)
        if start + size >= len(text):
            break
        start += step
    return pieces


def chunk_page_text(record: dict[str, Any], *, chunk_size: int = 900, chunk_overlap: int = 100) -> list[dict[str, Any]]:
    """Split a Wiki page into stable, locatable chunks."""
    body = _clean_body(record.get("body") or "")
    blocks = _paragraphs_with_headings(body, str(record.get("title") or record.get("page_id")))
    chunks: list[dict[str, Any]] = []
    current_parts: list[str] = []
    current_len = 0
    current_heading = str(record.get("title") or "")

    def flush() -> None:
        nonlocal current_parts, current_len
        if not current_parts:
            return
        text = "\n\n".join(current_parts).strip()
        if text:
            chunks.append(
                {
                    "text": text,
                    "location": {"heading": current_heading, "section": record.get("page_type") or "page"},
                }
            )
        current_parts = []
        current_len = 0

    for heading, block in blocks:
        if len(block) > chunk_size:
            flush()
            for piece in _split_text(block, chunk_size, chunk_overlap):
                chunks.append(
                    {
                        "text": piece,
                        "location": {"heading": heading, "section": record.get("page_type") or "page"},
                    }
                )
            continue
        added = len(block) + (2 if current_parts else 0)
        if current_parts and current_len + added > chunk_size:
            flush()
        if not current_parts:
            current_heading = heading
        current_parts.append(block)
        current_len += added
    flush()
    return chunks


def _page_embedding_text(record: dict[str, Any]) -> str:
    fm = record.get("frontmatter") or {}
    parts = [
        str(record.get("title") or ""),
        str(record.get("page_type") or ""),
        str(fm.get("summary") or fm.get("description") or ""),
        " ".join(str(a) for a in (fm.get("aliases") or [])),
        " ".join(str(t) for t in (fm.get("tags") or [])),
        " ".join(str(c.get("text") or "") for c in (record.get("claims") or [])[:12]),
        _clean_body(record.get("body") or ""),
    ]
    return " ".join(p for p in parts if p)[:8000]


def _wiki_rows(
    record: dict[str, Any],
    *,
    chunk_size: int,
    chunk_overlap: int,
    source_info: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
    """Return (page_row, chunk_rows, embedding_texts) without vectors."""
    page_id = record["page_id"]
    page_type = record.get("page_type") or "page"
    fm = record.get("frontmatter") or {}
    title = str(record.get("title") or page_id)
    path = str(record.get("path") or f"{page_id}.md")
    validity = record.get("validity") or _validity_from_fm(fm)
    source_id = fm.get("source_id")
    if not source_id and page_type in {"concept", "procedure", "scenario"}:
        source_ids = [s for s in (fm.get("source_ids") or []) if s]
        if len(source_ids) == 1:
            source_id = source_ids[0]
    info = source_info.get(str(source_id) or "", {})
    embed_text = _page_embedding_text(record)
    page_row = {
        "page_id": page_id,
        "path": path,
        "page_type": page_type,
        "title": title,
        "text": _clean_body(record.get("body") or "")[:4000],
    }
    chunk_rows: list[dict[str, Any]] = []
    embed_texts: list[str] = [embed_text]
    for chunk in chunk_page_text(record, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
        location = chunk["location"]
        chunk_id = stable_wiki_chunk_id(page_id, _canonical(location), chunk["text"])
        chunk_rows.append(
            {
                "chunk_id": chunk_id,
                "page_id": page_id,
                "page_type": page_type,
                "source_id": str(source_id) if source_id else None,
                "source_title": info.get("title") or ((fm.get("regulation_title") or title) if page_type == "source" else title),
                "regulation_name": info.get("regulation_name") or ((fm.get("regulation_title") or title) if page_type == "source" else title),
                "provision_number": None,
                "official_url": info.get("official_url") or fm.get("official_url"),
                "wiki_page": page_id,
                "text": chunk["text"],
                "location": _canonical(location),
                "validity": _canonical(validity),
                "metadata": _canonical(
                    {
                        "channel": "wiki",
                        "page_id": page_id,
                        "page_type": page_type,
                        "title": title,
                        "heading": location.get("heading"),
                    }
                ),
            }
        )
        embed_texts.append(f"{title}\n\n{chunk['text']}")
    return page_row, chunk_rows, embed_texts


def _source_chunk_rows(
    doc: dict[str, Any],
    chunks: list[dict[str, Any]],
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    source_id = doc["source_id"]
    if str(doc.get("parse_status") or "").lower() == "failed":
        return [], []
    rows: list[dict[str, Any]] = []
    texts: list[str] = []
    validity = doc.get("validity") or {
        "status": normalize_validity_status(doc.get("validity_status")),
        "effective_from": doc.get("effective_from"),
        "effective_to": doc.get("effective_to"),
    }
    for chunk in chunks:
        text = str(chunk.get("text") or "").strip()
        if not text:
            continue
        chunk_id = str(chunk.get("chunk_id") or f"{source_id}-{len(rows)}")
        location = chunk.get("location") or {"description": "document"}
        provision_number = chunk.get("provision_number")
        rows.append(
            {
                "chunk_id": chunk_id,
                "source_id": source_id,
                "source_title": doc.get("title") or source_id,
                "regulation_name": doc.get("regulation_name") or doc.get("title") or source_id,
                "provision_number": provision_number,
                "official_url": doc.get("official_url"),
                "wiki_page": f"sources/{source_id}",
                "text": text,
                "location": _canonical(location),
                "validity": _canonical(validity),
                "metadata": _canonical(
                    {
                        "channel": "source",
                        "source_id": source_id,
                        "ordinal": chunk.get("ordinal"),
                        "heading": chunk.get("heading"),
                        "ocr": bool(chunk.get("ocr")),
                    }
                ),
            }
        )
        texts.append(f"{doc.get('title') or source_id}\n\n{text}")
    return rows, texts


# ---------------------------------------------------------------------------
# Index projector
# ---------------------------------------------------------------------------


@dataclass
class IndexProjector:
    settings: Any
    index_dir: Path
    wiki_dir: Path | None = None
    sources_dir: Path | None = None
    manifest_path: Path | None = None
    embedder: Embedder | None = None
    wiki_revision: str = ""
    index_version: str | None = None

    def __post_init__(self) -> None:
        self.index_dir = Path(self.index_dir)
        self.wiki_dir = Path(self.wiki_dir) if self.wiki_dir else self.settings.wiki_path
        self.sources_dir = Path(self.sources_dir) if self.sources_dir else self.settings.sources_path
        self.manifest_path = (
            Path(self.manifest_path)
            if self.manifest_path
            else (self.sources_dir.parent / "manifests" / "imports.json")
        )
        self.embedder = self.embedder or build_embedder(self.settings)

    # --- helpers ----------------------------------------------------------
    def _embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.embedder.embed(texts)  # type: ignore[union-attr]
        if len(vectors) != len(texts):
            raise ProjectionFailure(
                f"Embedder returned {len(vectors)} vectors for {len(texts)} texts", stage="projection"
            )
        return vectors

    def _load_corpus(self) -> Corpus:
        try:
            return load_corpus(
                self.settings,
                wiki_dir=self.wiki_dir,
                sources_dir=self.sources_dir,
                manifest_path=self.manifest_path,
            )
        except WikiValidationError:
            raise
        except ProjectionFailure:
            raise
        except Exception as exc:
            raise ProjectionFailure(f"Failed to load Wiki/source corpus for projection: {exc}", stage="projection") from exc

    def _base_meta(self, corpus: Corpus, *, index_version: str, wiki_revision: str, built_at: str, graph_engine: str, vector_engine: str) -> dict[str, Any]:
        embedder_info = dict(self.embedder.info)  # type: ignore[union-attr]
        page_types: dict[str, int] = {}
        for record in corpus.pages.values():
            page_types[record.get("page_type") or "unknown"] = page_types.get(record.get("page_type") or "unknown", 0) + 1
        return {
            "index_version": index_version,
            "wiki_revision": wiki_revision or "",
            "wiki_revision_short": (wiki_revision or "")[:7],
            "ontology_version": ONTOLOGY_VERSION,
            "wiki_schema_version": WIKI_SCHEMA_VERSION,
            "compiler_version": COMPILER_VERSION,
            "built_at": built_at,
            "graph_store": "ladybugdb",
            "vector_store": "lancedb",
            "graph_store_engine": graph_engine,
            "vector_store_engine": vector_engine,
            "embedding": embedder_info,
            "embedding_provider": embedder_info.get("provider") or self.settings.embedding_provider,
            "embedding_model": embedder_info.get("model") or self.settings.embedding_model,
            "embedding_dimension": self.embedder.dimension,  # type: ignore[union-attr]
            "chunk_size": self.settings.chunk_size,
            "chunk_overlap": self.settings.chunk_overlap,
            "chunking": {
                "chunk_size": self.settings.chunk_size,
                "chunk_overlap": self.settings.chunk_overlap,
                "unit": "characters",
                "wiki": "paragraph-pack",
                "source": "parser-blocks",
            },
            "vector_backend": "lancedb",
            "document_count": len(corpus.source_docs),
            "wiki_page_count": len(corpus.pages),
            "page_types": page_types,
            "source_ids": [doc["source_id"] for doc in corpus.source_docs],
        }

    def _write_snapshots(self, corpus: Corpus) -> None:
        pages_list = [corpus.pages[key] for key in sorted(corpus.pages, key=lambda k: corpus.pages[k].get("path") or k)]
        _write_json(self.index_dir / "pages.json", {"pages": pages_list})
        _write_json(self.index_dir / "sources.json", {"sources": corpus.source_docs})

    # --- full rebuild -----------------------------------------------------
    def rebuild(
        self,
        *,
        wiki_revision: str | None = None,
        index_version: str | None = None,
        extra_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        revision = wiki_revision if wiki_revision is not None else self.wiki_revision
        version = index_version or self.index_version or make_index_version(revision)
        corpus = self._load_corpus()
        source_info = _source_info_from_pages(corpus.pages)
        graph_data = project_page_graphs(corpus.pages)

        # Build into a sibling staging directory and swap only after every
        # projection and snapshot succeeds, so a failure never replaces the
        # previous complete index with partial output.
        target = self.index_dir
        stage = _staging_dir(target)
        stage.mkdir(parents=True, exist_ok=True)
        original_dir = self.index_dir
        self.index_dir = stage
        success = False
        try:
            # Graph projection.
            with GraphStore(self.index_dir / "graph.lbug") as graph:
                for page_id in sorted(graph_data):
                    graph.replace_page(page_id, graph_data[page_id]["nodes"], graph_data[page_id]["edges"])
                graph_counts = graph.counts()
                graph_engine = graph.engine_label

            # Vector projection.
            vectors = VectorStore(self.index_dir / "vectors", dimension=self.embedder.dimension)  # type: ignore[union-attr]
            vectors.reset()
            page_rows: list[dict[str, Any]] = []
            page_texts: list[str] = []
            chunk_rows: list[dict[str, Any]] = []
            chunk_texts: list[str] = []
            for page_id in sorted(corpus.pages):
                page_row, page_chunks, texts = _wiki_rows(
                    corpus.pages[page_id],
                    chunk_size=self.settings.chunk_size,
                    chunk_overlap=self.settings.chunk_overlap,
                    source_info=source_info,
                )
                page_rows.append(page_row)
                page_texts.append(texts[0])
                chunk_rows.extend(page_chunks)
                chunk_texts.extend(texts[1:])
            page_vectors = self._embed(page_texts)
            for row, vector in zip(page_rows, page_vectors):
                row["vector"] = vector
            chunk_vectors = self._embed(chunk_texts)
            for row, vector in zip(chunk_rows, chunk_vectors):
                row["vector"] = vector
            vectors.add_wiki_pages(page_rows)
            vectors.add_wiki_chunks(chunk_rows)

            source_rows: list[dict[str, Any]] = []
            source_texts: list[str] = []
            for doc in corpus.source_docs:
                rows, texts = _source_chunk_rows(
                    doc,
                    corpus.source_chunks.get(doc["source_id"], []),
                    chunk_size=self.settings.chunk_size,
                    chunk_overlap=self.settings.chunk_overlap,
                )
                source_rows.extend(rows)
                source_texts.extend(texts)
            source_vectors = self._embed(source_texts)
            for row, vector in zip(source_rows, source_vectors):
                row["vector"] = vector
            vectors.add_source_chunks(source_rows)
            vector_counts = vectors.counts()
            vector_engine = vectors.engine_label
            vectors.close()

            self._write_snapshots(corpus)

            meta = self._base_meta(
                corpus,
                index_version=version,
                wiki_revision=revision,
                built_at=utcnow_iso(),
                graph_engine=graph_engine,
                vector_engine=vector_engine,
            )
            meta.update(
                {
                    "wiki_chunk_count": vector_counts.get("wiki_chunks", 0),
                    "source_chunk_count": vector_counts.get("source_chunks", 0),
                    "wiki_page_vector_count": vector_counts.get("wiki_pages", 0),
                    "graph_node_count": graph_counts["nodes"],
                    "graph_edge_count": graph_counts["edges"],
                    "graph_nodes_by_type": graph_counts["nodes_by_type"],
                    "last_update": {
                        "mode": "rebuild",
                        "updated_at": meta["built_at"],
                        "changed_pages": sorted(corpus.pages),
                        "removed_pages": [],
                        "changed_sources": [doc["source_id"] for doc in corpus.source_docs],
                        "removed_sources": [],
                    },
                }
            )
            if extra_meta:
                meta.update(extra_meta)
            _write_json(self.index_dir / "meta.json", meta)
            success = True
        finally:
            self.index_dir = original_dir
            if not success:
                shutil.rmtree(stage, ignore_errors=True)
        try:
            _publish_staging(stage, target)
        except BaseException:
            shutil.rmtree(stage, ignore_errors=True)
            raise
        return meta

    # --- incremental update ----------------------------------------------
    def _validate_existing_index(self) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        meta_path = self.index_dir / "meta.json"
        old_meta = _load_json(meta_path, {})
        if not isinstance(old_meta, dict):
            old_meta = {}
        pages_path = self.index_dir / "pages.json"
        sources_path = self.index_dir / "sources.json"
        if not pages_path.exists() or not sources_path.exists():
            raise ProjectionFailure(
                "Existing index is missing pages.json/sources.json snapshots; a full rebuild is required",
                stage="projection",
            )
        try:
            old_pages_raw = json.loads(pages_path.read_text(encoding="utf-8"))
            old_sources_raw = json.loads(sources_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ProjectionFailure(
                f"Existing index snapshots are unreadable: {exc}; a full rebuild is required",
                stage="projection",
            ) from exc
        old_pages_list = old_pages_raw.get("pages", []) if isinstance(old_pages_raw, dict) else []
        old_sources_list = old_sources_raw.get("sources", []) if isinstance(old_sources_raw, dict) else []
        old_pages: dict[str, dict[str, Any]] = {}
        for item in old_pages_list:
            if isinstance(item, dict):
                pid = _canonical_page_id(item.get("page_id") or item.get("path"))
                if pid:
                    record = dict(item)
                    record["page_id"] = pid
                    old_pages[pid] = record
        old_sources: dict[str, dict[str, Any]] = {}
        for item in old_sources_list:
            if isinstance(item, dict) and item.get("source_id"):
                old_sources[str(item["source_id"])] = item
        vectors_dir = self.index_dir / "vectors"
        if not vectors_dir.exists():
            raise ProjectionFailure(
                "Existing index is missing its vector projection directory; a full rebuild is required",
                stage="projection",
            )
        validator = VectorStore(vectors_dir, dimension=self.embedder.dimension)  # type: ignore[union-attr]
        try:
            missing_tables = validator.missing_tables()
        finally:
            validator.close()
        if missing_tables:
            raise ProjectionFailure(
                "Existing vector projection is missing table(s): "
                + ", ".join(missing_tables)
                + "; refusing to publish an incomplete index (run a full rebuild)",
                stage="projection",
            )
        return old_meta, old_pages, old_sources

    def update(
        self,
        *,
        wiki_revision: str | None = None,
        index_version: str | None = None,
        changed_page_ids: list[str] | None = None,
        removed_page_ids: list[str] | None = None,
        changed_source_ids: list[str] | None = None,
        removed_source_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Incrementally update the index, deleting/replacing stale records.

        If no existing index is present, falls back to :meth:`rebuild`.
        """
        meta_path = self.index_dir / "meta.json"
        if not meta_path.exists() or not (self.index_dir / "graph.lbug").exists():
            return self.rebuild(wiki_revision=wiki_revision, index_version=index_version)
        old_meta, old_pages, old_sources = self._validate_existing_index()

        corpus = self._load_corpus()
        source_info = _source_info_from_pages(corpus.pages)
        graph_data = project_page_graphs(corpus.pages)

        old_hashes = {pid: _sha(record) for pid, record in old_pages.items()}
        new_hashes = {pid: _sha(record) for pid, record in corpus.pages.items()}
        diff_changed = {pid for pid in corpus.pages if old_hashes.get(pid) != new_hashes[pid]}
        diff_removed = {pid for pid in old_pages if pid not in corpus.pages}
        changed = set(diff_changed)
        removed = set(diff_removed)
        if changed_page_ids is not None:
            explicit_changed = {_canonical_page_id(pid) for pid in changed_page_ids}
            changed = {pid for pid in explicit_changed if pid in corpus.pages} | changed
        if removed_page_ids is not None:
            explicit_removed = {_canonical_page_id(pid) for pid in removed_page_ids}
            removed = {pid for pid in explicit_removed if pid not in corpus.pages} | removed
        changed -= removed

        old_source_hashes = {sid: str(doc.get("chunks_hash") or "") for sid, doc in old_sources.items()}
        new_source_hashes = {doc["source_id"]: str(doc.get("chunks_hash") or "") for doc in corpus.source_docs}
        diff_changed_sources = {
            sid for sid, digest in new_source_hashes.items() if old_source_hashes.get(sid) != digest
        }
        diff_removed_sources = {sid for sid in old_sources if sid not in new_source_hashes}
        changed_sources = set(diff_changed_sources)
        removed_sources = set(diff_removed_sources)
        if changed_source_ids is not None:
            changed_sources = {sid for sid in changed_source_ids if sid in new_source_hashes} | changed_sources
        if removed_source_ids is not None:
            removed_sources = {sid for sid in removed_source_ids if sid not in new_source_hashes} | removed_sources
        changed_sources -= removed_sources

        # Work on a staged copy so any failure leaves the previous complete
        # index untouched, then swap on success.
        target = self.index_dir
        stage = _staging_dir(target)
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
        shutil.copytree(target, stage)
        original_dir = self.index_dir
        self.index_dir = stage
        success = False
        try:
            # Graph: replace/delete only changed and removed pages.
            with GraphStore(self.index_dir / "graph.lbug") as graph:
                for page_id in sorted(changed):
                    graph.replace_page(page_id, graph_data[page_id]["nodes"], graph_data[page_id]["edges"])
                for page_id in sorted(removed):
                    graph.delete_page(page_id)
                graph_counts = graph.counts()
                graph_engine = graph.engine_label

            # Vector: diff source chunks and wiki rows.
            vectors = VectorStore(self.index_dir / "vectors", dimension=self.embedder.dimension)  # type: ignore[union-attr]
            missing_after_copy = vectors.missing_tables()
            if missing_after_copy:
                vectors.close()
                raise ProjectionFailure(
                    "Staged vector projection is missing table(s): "
                    + ", ".join(missing_after_copy)
                    + "; refusing to publish an incomplete index",
                    stage="projection",
                )

            if removed:
                vectors.delete_pages(sorted(removed))
            if changed:
                vectors.delete_pages(sorted(changed))
                page_rows: list[dict[str, Any]] = []
                page_texts: list[str] = []
                chunk_rows: list[dict[str, Any]] = []
                chunk_texts: list[str] = []
                for page_id in sorted(changed):
                    page_row, page_chunks, texts = _wiki_rows(
                        corpus.pages[page_id],
                        chunk_size=self.settings.chunk_size,
                        chunk_overlap=self.settings.chunk_overlap,
                        source_info=source_info,
                    )
                    page_rows.append(page_row)
                    page_texts.append(texts[0])
                    chunk_rows.extend(page_chunks)
                    chunk_texts.extend(texts[1:])
                for row, vector in zip(page_rows, self._embed(page_texts)):
                    row["vector"] = vector
                for row, vector in zip(chunk_rows, self._embed(chunk_texts)):
                    row["vector"] = vector
                vectors.add_wiki_pages(page_rows)
                vectors.add_wiki_chunks(chunk_rows)

            if removed_sources:
                vectors.delete_sources(sorted(removed_sources))
            if changed_sources:
                vectors.delete_sources(sorted(changed_sources))
                docs_by_id = {doc["source_id"]: doc for doc in corpus.source_docs}
                source_rows: list[dict[str, Any]] = []
                source_texts: list[str] = []
                for sid in sorted(changed_sources):
                    rows, texts = _source_chunk_rows(
                        docs_by_id[sid],
                        corpus.source_chunks.get(sid, []),
                        chunk_size=self.settings.chunk_size,
                        chunk_overlap=self.settings.chunk_overlap,
                    )
                    source_rows.extend(rows)
                    source_texts.extend(texts)
                for row, vector in zip(source_rows, self._embed(source_texts)):
                    row["vector"] = vector
                vectors.add_source_chunks(source_rows)

            vector_counts = vectors.counts()
            vector_engine = vectors.engine_label
            vectors.close()
            self._write_snapshots(corpus)

            updated_at = utcnow_iso()
            if wiki_revision is not None:
                revision = wiki_revision
            elif self.wiki_revision:
                revision = self.wiki_revision
            else:
                revision = old_meta.get("wiki_revision") or ""
            version = (
                index_version
                or self.index_version
                or old_meta.get("index_version")
                or make_index_version(revision)
            )
            meta = self._base_meta(
                corpus,
                index_version=version,
                wiki_revision=revision,
                built_at=old_meta.get("built_at") or updated_at,
                graph_engine=graph_engine,
                vector_engine=vector_engine,
            )
            meta.update(
                {
                    "wiki_chunk_count": vector_counts.get("wiki_chunks", 0),
                    "source_chunk_count": vector_counts.get("source_chunks", 0),
                    "wiki_page_vector_count": vector_counts.get("wiki_pages", 0),
                    "graph_node_count": graph_counts["nodes"],
                    "graph_edge_count": graph_counts["edges"],
                    "graph_nodes_by_type": graph_counts["nodes_by_type"],
                    "updated_at": updated_at,
                    "last_update": {
                        "mode": "incremental",
                        "updated_at": updated_at,
                        "changed_pages": sorted(changed),
                        "removed_pages": sorted(removed),
                        "changed_sources": sorted(changed_sources),
                        "removed_sources": sorted(removed_sources),
                    },
                }
            )
            _write_json(self.index_dir / "meta.json", meta)
            success = True
        finally:
            self.index_dir = original_dir
            if not success:
                shutil.rmtree(stage, ignore_errors=True)
        try:
            _publish_staging(stage, target)
        except BaseException:
            shutil.rmtree(stage, ignore_errors=True)
            raise
        return meta


def build_index(
    settings: Any,
    index_dir: str | Path,
    *,
    wiki_revision: str = "",
    index_version: str | None = None,
    embedder: Embedder | None = None,
    wiki_dir: Path | None = None,
    sources_dir: Path | None = None,
    manifest_path: Path | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Full rebuild of graph + vector projections into ``index_dir``."""
    projector = IndexProjector(
        settings,
        Path(index_dir),
        wiki_dir=wiki_dir,
        sources_dir=sources_dir,
        manifest_path=manifest_path,
        embedder=embedder,
        wiki_revision=wiki_revision,
        index_version=index_version,
    )
    return projector.rebuild(extra_meta=extra_meta)


def update_index(
    settings: Any,
    index_dir: str | Path,
    *,
    wiki_revision: str | None = None,
    index_version: str | None = None,
    embedder: Embedder | None = None,
    wiki_dir: Path | None = None,
    sources_dir: Path | None = None,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Incremental update of an existing index directory."""
    projector = IndexProjector(
        settings,
        Path(index_dir),
        wiki_dir=wiki_dir,
        sources_dir=sources_dir,
        manifest_path=manifest_path,
        embedder=embedder,
        wiki_revision=wiki_revision or "",
        index_version=index_version,
    )
    return projector.update(wiki_revision=wiki_revision, index_version=index_version)
