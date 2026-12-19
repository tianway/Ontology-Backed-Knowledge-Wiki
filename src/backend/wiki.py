"""Markdown Wiki contract: YAML frontmatter parsing, rendering and validation.

Pages live under ``data/wiki/``:

* ``sources/<source_id>.md`` -- one page per imported source document, with
  provisions structured inside the regulation source page.
* ``concepts/<slug>.md`` -- cross-source concept pages.
* ``procedures/<slug>.md`` -- cross-source procedure pages.
* ``scenarios/<slug>.md`` -- optional fictional scenario pages.

Every page has YAML frontmatter with ``id``, ``type``, ``title`` and
``ontology_version`` plus type-specific fields.  Claims MUST carry evidence
with a ``source_id`` and a location in the original text.  Wikilinks use
``[[relative/path|label]]`` and must resolve to an existing page.

Generated sections in compiled pages are delimited by::

    <!-- okw:generated:start:NAME -->
    ...
    <!-- okw:generated:end:NAME -->

Human edits outside generated sections (for example a ``## Notes`` section)
are preserved by the compiler on later recompiles.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from functools import lru_cache
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import yaml
from pydantic import ValidationError as PydanticValidationError

from . import ONTOLOGY_VERSION, WIKI_SCHEMA_VERSION
from .errors import WikiValidationError
from .ids import sha256_text
from .ontology import (
    ENTITY_TYPES,
    Claim,
    Concept,
    EntityRelation,
    EvidenceRef,
    Procedure,
    Provision,
    Scenario,
    SourceLocation,
    Validity,
    is_allowed_relation,
    normalize_jurisdiction,
    normalize_validity_status,
    parse_date_value,
    relation_error,
)

_WIKILINK_RE = re.compile(r"\[\[([^\[\]\n]+?)\]\]")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_FRONTMATTER_KEY_RE = re.compile(r"^([A-Za-z0-9_]+)\s*:")

PAGE_TYPES = ("source", "concept", "procedure", "scenario")
_PAGE_ID_PATTERNS = {
    "source": re.compile(r"^src_[A-Za-z0-9][A-Za-z0-9_-]{2,}$"),
    "concept": re.compile(r"^concept_[A-Za-z0-9][A-Za-z0-9_-]{2,}$"),
    "procedure": re.compile(r"^procedure_[A-Za-z0-9][A-Za-z0-9_-]{2,}$"),
    "scenario": re.compile(r"^scenario_[A-Za-z0-9][A-Za-z0-9_-]{2,}$"),
}
_CANONICAL_VALIDITY = {"effective", "amended", "repealed", "draft", "unknown"}
_PARSE_STATUSES = {"ok", "partial", "failed"}
_OCR_STATUSES = {"not_needed", "applied", "partial", "failed"}


@dataclass
class WikiIssue:
    file: str
    message: str
    field: str | None = None
    line: int | None = None
    severity: str = "error"

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "file": self.file,
            "message": self.message,
            "severity": self.severity,
        }
        if self.field:
            data["field"] = self.field
        if self.line is not None:
            data["line"] = self.line
        return data

    def __str__(self) -> str:  # pragma: no cover - convenience
        return f"{self.file}:{self.line or ''} [{self.field or ''}] {self.message}"


@dataclass
class ParsedPage:
    path: str  # posix relative path under wiki/
    frontmatter: dict[str, Any]
    body: str
    body_start_line: int
    raw_text: str
    key_lines: dict[str, int] = field(default_factory=dict)


@dataclass
class ValidationResult:
    issues: list[WikiIssue] = field(default_factory=list)
    pages: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not any(issue.severity == "error" for issue in self.issues)

    def raise_if_invalid(self) -> None:
        if not self.ok:
            raise WikiValidationError(self.issues)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "page_count": len(self.pages),
            "issues": [issue.to_dict() for issue in self.issues],
        }


class FrontmatterParseError(ValueError):
    def __init__(self, message: str, line: int | None = None) -> None:
        super().__init__(message)
        self.line = line


def parse_markdown_text(text: str, path: str = "<page>") -> ParsedPage:
    """Split YAML frontmatter and Markdown body with line tracking."""
    if text.startswith("\ufeff"):
        text = text.lstrip("\ufeff")
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise FrontmatterParseError(
            "missing YAML frontmatter: page must start with a '---' delimiter line", line=1
        )
    end_index: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_index = idx
            break
    if end_index is None:
        raise FrontmatterParseError("unterminated YAML frontmatter: missing closing '---' line", line=1)
    fm_text = "\n".join(lines[1:end_index])
    key_lines: dict[str, int] = {}
    for offset, line in enumerate(lines[1:end_index]):
        match = _FRONTMATTER_KEY_RE.match(line)
        if match and match.group(1) not in key_lines:
            key_lines[match.group(1)] = offset + 2  # file lines are 1-based, +1 for opening ---
    try:
        loaded = yaml.safe_load(fm_text) if fm_text.strip() else {}
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        line = (mark.line + 2) if mark is not None else 2
        problem = getattr(exc, "problem", None) or str(exc)
        raise FrontmatterParseError(f"invalid YAML frontmatter: {problem}", line=line) from exc
    if loaded is None:
        loaded = {}
    if not isinstance(loaded, dict):
        raise FrontmatterParseError("YAML frontmatter must be a mapping/object", line=2)
    body = "\n".join(lines[end_index + 1 :])
    body_start_line = end_index + 2  # 1-based file line of the first line after closing ---
    # Strip a single leading blank line after the closing delimiter.
    if body.startswith("\n"):
        body = body[1:]
        body_start_line += 1
    elif body == "":
        body_start_line = end_index + 2
    return ParsedPage(
        path=path.replace("\\", "/"),
        frontmatter=loaded,
        body=body,
        body_start_line=body_start_line,
        raw_text=text,
        key_lines=key_lines,
    )


def render_markdown_page(frontmatter: dict[str, Any], body: str) -> str:
    """Render frontmatter + body into deterministic Markdown."""
    clean = _yaml_safe(frontmatter)
    dumped = yaml.safe_dump(
        clean,
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
        width=1000,
    ).rstrip("\n")
    body_text = (body or "").strip("\n")
    return f"---\n{dumped}\n---\n\n{body_text}\n"


def _yaml_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _yaml_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_yaml_safe(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if hasattr(value, "model_dump"):
        return _yaml_safe(value.model_dump(mode="json"))
    return str(value)


# ---------------------------------------------------------------------------
# Wikilinks and generated sections
# ---------------------------------------------------------------------------


@dataclass
class WikiLink:
    target: str
    anchor: str | None
    label: str | None
    line: int


def extract_wikilinks(body: str, *, body_start_line: int = 1) -> list[WikiLink]:
    """Extract ``[[target#anchor|label]]`` links, skipping fenced code blocks."""
    links: list[WikiLink] = []
    in_fence = False
    for idx, line in enumerate((body or "").splitlines()):
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        for match in _WIKILINK_RE.finditer(line):
            raw = match.group(1).strip()
            if not raw:
                continue
            target_part, _, label = raw.partition("|")
            target, _, anchor = target_part.partition("#")
            target = target.strip().replace("\\", "/")
            if not target:
                continue
            links.append(
                WikiLink(
                    target=target,
                    anchor=anchor.strip() or None,
                    label=label.strip() or None,
                    line=body_start_line + idx,
                )
            )
    return links


def wikilink_target(page_path: str) -> str:
    return page_path[:-3] if page_path.endswith(".md") else page_path


def resolve_wikilink(
    target: str,
    pages: dict[str, Any],
    *,
    current_path: str | None = None,
) -> str | None:
    """Resolve a wikilink target to a page path (``sources/src_x.md``).

    Supports root-relative targets (``concepts/foo``), same-directory targets,
    and unique matches by page id, file stem or title.
    """
    norm = target.strip().replace("\\", "/")
    if norm.startswith("./"):
        norm = norm[2:]
    if norm.endswith(".md"):
        norm = norm[:-3]
    norm = norm.lstrip("/")
    if not norm:
        return None
    direct = f"{norm}.md"
    if direct in pages:
        return direct
    if current_path:
        parent = current_path.rsplit("/", 1)[0] if "/" in current_path else ""
        candidate = f"{parent}/{norm}.md" if parent else f"{norm}.md"
        if candidate in pages:
            return candidate
    # Match by frontmatter id, stem or title.
    matches: list[str] = []
    for path, page in pages.items():
        fm = page.get("frontmatter", {}) if isinstance(page, dict) else {}
        page_id = page.get("page_id") if isinstance(page, dict) else None
        title = page.get("title") if isinstance(page, dict) else None
        stem = path.rsplit("/", 1)[-1][:-3]
        candidates = {
            str(fm.get("id") or ""),
            str(page_id or ""),
            str(stem),
            str(title or ""),
        }
        if norm in candidates or norm == page_id:
            matches.append(path)
    if len(matches) == 1:
        return matches[0]
    return None


def generated_block_markers(name: str) -> tuple[str, str]:
    safe = re.sub(r"[^A-Za-z0-9_-]+", "-", name)
    return (
        f"<!-- okw:generated:start:{safe} -->",
        f"<!-- okw:generated:end:{safe} -->",
    )


def replace_generated_block(body: str, name: str, content: str) -> str:
    """Insert or replace a generated block, preserving all other text."""
    start, end = generated_block_markers(name)
    block = f"{start}\n{content.strip()}\n{end}"
    pattern = re.compile(
        re.escape(start) + r".*?" + re.escape(end),
        re.DOTALL,
    )
    if pattern.search(body or ""):
        return pattern.sub(lambda _: block, body, count=1)
    base = (body or "").rstrip()
    return f"{base}\n\n{block}" if base else block


_GENERATED_BLOCK_RE = re.compile(
    r"<!--\s*okw:generated:start:([A-Za-z0-9_-]+)\s*-->.*?<!--\s*okw:generated:end:\1\s*-->",
    re.DOTALL,
)


def extract_generated_blocks(body: str) -> dict[str, str]:
    """Return ``name -> raw block text`` for all generated blocks in a body."""
    blocks: dict[str, str] = {}
    for match in _GENERATED_BLOCK_RE.finditer(body or ""):
        blocks[match.group(1)] = match.group(0)
    return blocks


def strip_generated_blocks(body: str) -> str:
    """Remove all generated blocks, leaving human-owned text only."""
    return _GENERATED_BLOCK_RE.sub("", body or "")


def compute_generated_hash(frontmatter: dict[str, Any], body: str) -> str:
    """Hash of generated frontmatter plus generated blocks only.

    Human text outside generated blocks (for example ``## Notes``) is
    deliberately excluded so that it can be detected and preserved separately.
    """
    clean = {k: v for k, v in frontmatter.items() if k not in {"generated_hash", "human_hash", "content_hash"}}
    blocks = extract_generated_blocks(body)
    if blocks:
        generated = "\n\n".join(blocks[name] for name in sorted(blocks))
    else:
        generated = body or ""
    payload = json.dumps(_yaml_safe(clean), sort_keys=True, ensure_ascii=False) + "\n" + generated
    return sha256_text(payload)


def compute_human_hash(body: str) -> str:
    """Hash of the human-owned text outside generated blocks."""
    outside = strip_generated_blocks(body)
    outside = re.sub(r"\n{3,}", "\n\n", outside).strip()
    return sha256_text(outside)


# ---------------------------------------------------------------------------
# Page record helpers
# ---------------------------------------------------------------------------


def default_validity_from_frontmatter(frontmatter: dict[str, Any]) -> dict[str, Any]:
    raw = frontmatter.get("validity")
    if isinstance(raw, dict):
        data = dict(raw)
        if data.get("status") is None and frontmatter.get("validity_status") is not None:
            data["status"] = frontmatter.get("validity_status")
        if data.get("effective_from") is None and frontmatter.get("effective_from") is not None:
            data["effective_from"] = frontmatter.get("effective_from")
        if data.get("effective_to") is None and frontmatter.get("effective_to") is not None:
            data["effective_to"] = frontmatter.get("effective_to")
        return _json_safe(data)
    return _json_safe(
        {
            "status": frontmatter.get("validity_status", "unknown"),
            "effective_from": frontmatter.get("effective_from"),
            "effective_to": frontmatter.get("effective_to"),
        }
    )


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if hasattr(value, "model_dump"):
        return _json_safe(value.model_dump(mode="json"))
    return value


def build_page_record(parsed: ParsedPage) -> dict[str, Any]:
    """Convert a parsed Markdown page into the record consumed by projections/QA."""
    fm = parsed.frontmatter
    page_type = str(fm.get("type", "")).lower()
    page_id = wikilink_target(parsed.path)
    body_links = extract_wikilinks(parsed.body, body_start_line=parsed.body_start_line)
    links = [link.target for link in body_links]
    for extra in fm.get("wikilinks") or []:
        if isinstance(extra, str) and extra.strip() and extra.strip() not in links:
            links.append(extra.strip())
    return {
        "page_id": page_id,
        "id": fm.get("id", page_id.rsplit("/", 1)[-1]),
        "title": fm.get("title") or page_id,
        "page_type": page_type,
        "path": parsed.path,
        "frontmatter": _json_safe(fm),
        "body": parsed.body,
        "wikilinks": links,
        "body_wikilinks": [link.target for link in body_links],
        "claims": _json_safe(fm.get("claims") or []),
        "provisions": _json_safe(fm.get("provisions") or []),
        "validity": default_validity_from_frontmatter(fm),
        "wikilink_lines": {link.target: link.line for link in body_links},
    }


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _issue(
    issues: list[WikiIssue],
    file: str,
    field_name: str | None,
    message: str,
    line: int | None = None,
) -> None:
    issues.append(WikiIssue(file=file, field=field_name, message=message, line=line))


def _validation_errors(exc: PydanticValidationError) -> list[tuple[str, str]]:
    errors: list[tuple[str, str]] = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ()))
        msg = err.get("msg", "invalid value")
        errors.append((loc, msg))
    return errors


def _field_line(page: ParsedPage, field_name: str | None) -> int | None:
    if not field_name:
        return None
    root = re.split(r"[.\[]", field_name, maxsplit=1)[0]
    return page.key_lines.get(root) or page.key_lines.get(field_name)


def _valid_status_raw(raw: Any) -> bool:
    if raw is None:
        return True
    text = str(raw).strip().lower()
    if text in _CANONICAL_VALIDITY:
        return True
    # Accept localized synonyms that normalize to a canonical value.
    normalized = normalize_validity_status(raw)
    if normalized == "unknown" and text not in {"unknown", "unclear", "未知", "待确认", ""}:
        return False
    return True


def validate_wiki(
    wiki_dir: str | Path | None,
    *,
    pages_text: dict[str, str] | None = None,
    sources_manifest: dict[str, Any] | None = None,
    source_texts: dict[str, str] | None = None,
    ontology_version: str = ONTOLOGY_VERSION,
    extra_known_source_ids: Iterable[str] | None = None,
) -> ValidationResult:
    """Validate all Markdown pages in a Wiki directory (and optional in-memory pages)."""
    issues: list[WikiIssue] = []
    raw_pages: dict[str, str] = {}
    if wiki_dir is not None:
        root = Path(wiki_dir)
        if root.exists():
            for path in sorted(root.rglob("*.md")):
                rel = path.relative_to(root).as_posix()
                if any(part.startswith(("_", ".")) for part in rel.split("/")):
                    continue
                try:
                    raw_pages[rel] = path.read_text(encoding="utf-8")
                except OSError as exc:
                    _issue(issues, rel, None, f"cannot read page: {exc}")
    for rel, text in (pages_text or {}).items():
        raw_pages[rel.replace("\\", "/")] = text

    parsed_pages: dict[str, ParsedPage] = {}
    for rel, text in sorted(raw_pages.items()):
        try:
            parsed_pages[rel] = parse_markdown_text(text, rel)
        except FrontmatterParseError as exc:
            _issue(issues, rel, "frontmatter", str(exc), exc.line)

    # Source ids available for claim evidence validation.
    known_source_ids: set[str] = set(extra_known_source_ids or [])
    if sources_manifest:
        sources_section = sources_manifest.get("sources") if isinstance(sources_manifest, dict) else None
        if isinstance(sources_section, dict):
            known_source_ids.update(str(k) for k in sources_section)
        elif isinstance(sources_section, list):
            for item in sources_section:
                if isinstance(item, dict):
                    sid = item.get("source_id") or item.get("id")
                    if sid:
                        known_source_ids.add(str(sid))
    for parsed in parsed_pages.values():
        if str(parsed.frontmatter.get("type", "")).lower() == "source":
            sid = parsed.frontmatter.get("source_id") or parsed.frontmatter.get("id")
            if sid:
                known_source_ids.add(str(sid))

    # Load extracted source texts if available (for excerpt verification).
    texts: dict[str, str] = dict(source_texts or {})
    if wiki_dir is not None and not texts:
        sources_dir = Path(wiki_dir).parent / "sources"
        if sources_dir.exists():
            for sid in list(known_source_ids):
                extracted = sources_dir / sid / "extracted.txt"
                if extracted.exists():
                    try:
                        texts[sid] = extracted.read_text(encoding="utf-8")
                    except OSError:
                        pass

    page_ids: dict[str, str] = {}
    frontmatter_ids: dict[str, str] = {}
    entity_ids: dict[str, str] = {}
    records: dict[str, dict[str, Any]] = {}

    # First pass: structural checks + collect ids/records.
    for rel, page in parsed_pages.items():
        fm = page.frontmatter
        page_type = str(fm.get("type", "")).strip().lower()
        if not fm.get("id"):
            _issue(issues, rel, "id", "missing required field 'id'", _field_line(page, "id"))
        else:
            fm_id = str(fm.get("id"))
            if fm_id in frontmatter_ids and frontmatter_ids[fm_id] != rel:
                _issue(
                    issues,
                    rel,
                    "id",
                    f"duplicate page id {fm_id!r} (also used by {frontmatter_ids[fm_id]})",
                    _field_line(page, "id"),
                )
            frontmatter_ids[fm_id] = rel
            if page_type in _PAGE_ID_PATTERNS and not _PAGE_ID_PATTERNS[page_type].match(fm_id):
                _issue(
                    issues,
                    rel,
                    "id",
                    f"id {fm_id!r} does not match stable id pattern for type '{page_type}'",
                    _field_line(page, "id"),
                )
        if page_type not in PAGE_TYPES:
            _issue(
                issues,
                rel,
                "type",
                f"invalid or missing page type {fm.get('type')!r}; expected one of {', '.join(PAGE_TYPES)}",
                _field_line(page, "type"),
            )
        if not fm.get("title") or not str(fm.get("title")).strip():
            _issue(issues, rel, "title", "missing required field 'title'", _field_line(page, "title"))
        if not fm.get("ontology_version"):
            _issue(
                issues,
                rel,
                "ontology_version",
                "missing required field 'ontology_version'",
                _field_line(page, "ontology_version"),
            )
        elif not isinstance(fm.get("ontology_version"), str):
            _issue(
                issues,
                rel,
                "ontology_version",
                "ontology_version must be a string",
                _field_line(page, "ontology_version"),
            )
        page_id = wikilink_target(rel)
        if page_id in page_ids:
            _issue(issues, rel, None, f"duplicate page path/id {page_id!r}")
        page_ids[page_id] = rel
        records[rel] = build_page_record(page)
        # Collect entity ids for relation reference checks.
        if fm.get("id"):
            entity_ids[str(fm.get("id"))] = rel
        for prov in fm.get("provisions") or []:
            if isinstance(prov, dict) and prov.get("id"):
                entity_ids[str(prov["id"])] = rel
        for claim in fm.get("claims") or []:
            if isinstance(claim, dict) and claim.get("id"):
                entity_ids[str(claim["id"])] = rel

    # Second pass: type-specific validation.
    for rel, page in parsed_pages.items():
        fm = page.frontmatter
        page_type = str(fm.get("type", "")).strip().lower()
        if page_type not in PAGE_TYPES:
            continue
        _validate_common(page, rel, issues)
        if page_type == "source":
            _validate_source_page(page, rel, issues, known_source_ids, texts, entity_ids)
        elif page_type == "concept":
            _validate_concept_page(page, rel, issues, known_source_ids, texts)
        elif page_type == "procedure":
            _validate_procedure_page(page, rel, issues, known_source_ids, texts)
        elif page_type == "scenario":
            _validate_scenario_page(page, rel, issues, known_source_ids, texts, entity_ids)

    # Third pass: wikilinks + relations (need full page map).
    for rel, page in parsed_pages.items():
        _validate_wikilinks(page, rel, records, issues)
        _validate_relations(page, rel, issues, entity_ids)

    return ValidationResult(issues=issues, pages=records)


def _validate_common(page: ParsedPage, rel: str, issues: list[WikiIssue]) -> None:
    fm = page.frontmatter
    parsed_dates: dict[str, Any] = {}
    for key in ("publication_date", "effective_from", "effective_to", "fetched_at", "imported_at"):
        if key in fm and fm[key] not in (None, ""):
            if key in {"publication_date", "effective_from", "effective_to"}:
                try:
                    parsed_dates[key] = parse_date_value(fm[key])
                except ValueError as exc:
                    _issue(issues, rel, key, str(exc), _field_line(page, key))
            elif not isinstance(fm[key], (str, int, float)):
                _issue(issues, rel, key, f"{key} must be a string", _field_line(page, key))
    start = parsed_dates.get("effective_from")
    end = parsed_dates.get("effective_to")
    if start is not None and end is not None and end <= start:
        _issue(
            issues,
            rel,
            "effective_to",
            "effective_to must be strictly later than effective_from",
            _field_line(page, "effective_to"),
        )
    if "validity_status" in fm and not _valid_status_raw(fm.get("validity_status")):
        _issue(
            issues,
            rel,
            "validity_status",
            f"invalid validity_status {fm.get('validity_status')!r}",
            _field_line(page, "validity_status"),
        )
    if "validity" in fm and fm.get("validity") is not None:
        try:
            Validity.model_validate(fm.get("validity") if isinstance(fm.get("validity"), dict) else {})
        except PydanticValidationError as exc:
            for loc, msg in _validation_errors(exc):
                _issue(issues, rel, f"validity.{loc}", msg, _field_line(page, "validity"))
    if "jurisdiction" in fm:
        raw_j = fm.get("jurisdiction")
        normalized = normalize_jurisdiction(raw_j)
        allowed = {"national", "shaanxi"} if str(fm.get("type", "")).lower() == "source" else {"national", "shaanxi", "both"}
        if normalized not in allowed:
            _issue(
                issues,
                rel,
                "jurisdiction",
                f"invalid jurisdiction {raw_j!r}; expected one of {', '.join(sorted(allowed))}",
                _field_line(page, "jurisdiction"),
            )


def _validate_claims(
    page: ParsedPage,
    rel: str,
    issues: list[WikiIssue],
    known_source_ids: set[str],
    texts: dict[str, str],
) -> None:
    fm = page.frontmatter
    claims = fm.get("claims")
    if claims is None:
        _issue(issues, rel, "claims", "missing required field 'claims'", _field_line(page, "claims"))
        return
    if not isinstance(claims, list):
        _issue(issues, rel, "claims", "'claims' must be a list", _field_line(page, "claims"))
        return
    seen_claim_ids: set[str] = set()
    for idx, raw_claim in enumerate(claims):
        prefix = f"claims[{idx}]"
        if not isinstance(raw_claim, dict):
            _issue(issues, rel, prefix, "claim entry must be a mapping", _field_line(page, "claims"))
            continue
        if not raw_claim.get("id"):
            _issue(issues, rel, f"{prefix}.id", "missing required field 'id' (stable claim id)", _field_line(page, "claims"))
        elif str(raw_claim["id"]) in seen_claim_ids:
            _issue(issues, rel, f"{prefix}.id", f"duplicate claim id {raw_claim['id']!r}", _field_line(page, "claims"))
        else:
            seen_claim_ids.add(str(raw_claim["id"]))
        if not str(raw_claim.get("id", "")).startswith("clm_"):
            _issue(issues, rel, f"{prefix}.id", "claim id must use the stable 'clm_' prefix", _field_line(page, "claims"))
        raw_evidence = raw_claim.get("evidence")
        if not isinstance(raw_evidence, list) or not raw_evidence:
            _issue(
                issues,
                rel,
                f"{prefix}.evidence",
                "claim must reference at least one source and location in 'evidence'",
                _field_line(page, "claims"),
            )
        else:
            for ev_idx, ev in enumerate(raw_evidence):
                ev_prefix = f"{prefix}.evidence[{ev_idx}]"
                if not isinstance(ev, dict):
                    _issue(issues, rel, ev_prefix, "evidence entry must be a mapping", _field_line(page, "claims"))
                    continue
                sid = ev.get("source_id")
                if not sid or not str(sid).strip():
                    _issue(issues, rel, f"{ev_prefix}.source_id", "evidence must reference a source_id", _field_line(page, "claims"))
                elif str(sid) not in known_source_ids:
                    _issue(
                        issues,
                        rel,
                        f"{ev_prefix}.source_id",
                        f"evidence references unknown source_id {sid!r}",
                        _field_line(page, "claims"),
                    )
                location = ev.get("location")
                provision_number = ev.get("provision_number")
                if location is not None and not isinstance(location, (dict, str)):
                    _issue(issues, rel, f"{ev_prefix}.location", "location must be a mapping or string", _field_line(page, "claims"))
                    location = {}
                try:
                    evidence_model = EvidenceRef.model_validate(
                        {
                            "source_id": str(sid) if sid else "missing",
                            "provision_number": provision_number,
                            "location": location or {},
                            "excerpt": ev.get("excerpt"),
                        }
                    )
                except PydanticValidationError as exc:
                    for loc, msg in _validation_errors(exc):
                        field_name = f"{ev_prefix}.{loc}" if loc else ev_prefix
                        if "source_id" in loc and not sid:
                            continue
                        _issue(issues, rel, field_name, msg, _field_line(page, "claims"))
                else:
                    excerpt = evidence_model.excerpt
                    raw_text = texts.get(str(sid)) if sid else None
                    missing_globally = False
                    if excerpt and raw_text is not None:
                        haystack = re.sub(r"\s+", " ", raw_text).strip()
                        needle = re.sub(r"\s+", " ", excerpt).strip()
                        if needle and needle not in haystack:
                            missing_globally = True
                            _issue(
                                issues,
                                rel,
                                f"{ev_prefix}.excerpt",
                                "excerpt was not found in the referenced source text",
                                _field_line(page, "claims"),
                            )
                    if raw_text and raw_text.strip():
                        source_index = _cached_source_index(raw_text)
                        for suffix, message in _validate_evidence_grounding(
                            evidence_model, raw_text, source_index
                        ):
                            if missing_globally and message == "excerpt was not found in the referenced source text":
                                continue
                            _issue(
                                issues,
                                rel,
                                f"{ev_prefix}.{suffix}",
                                message,
                                _field_line(page, "claims"),
                            )
        # Validate full Claim model (location + evidence + fields).
        try:
            Claim.model_validate(
                {
                    **raw_claim,
                    "id": raw_claim.get("id") or "clm_missing",
                    "text": raw_claim.get("text") or raw_claim.get("statement") or "",
                    "evidence": raw_claim.get("evidence") or [],
                }
            )
        except PydanticValidationError as exc:
            for loc, msg in _validation_errors(exc):
                if loc in {"id", "text"} or loc.startswith("evidence"):
                    continue  # evidence errors are reported above with field context
                _issue(issues, rel, f"{prefix}.{loc}" if loc else prefix, msg, _field_line(page, "claims"))


# ---------------------------------------------------------------------------
# Source-text grounding helpers for evidence validation
# ---------------------------------------------------------------------------

_CN_DIGITS = {
    "零": 0,
    "〇": 0,
    "○": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000}
_CN_NUMERAL_CHARS = "0-9０-９零〇○一二两三四五六七八九十百千万"
_CN_NUMERAL_PATTERN = rf"[{_CN_NUMERAL_CHARS}](?:\s*[{_CN_NUMERAL_CHARS}])*"
_CN_PROVISION_RE = re.compile(
    rf"^第\s*({_CN_NUMERAL_PATTERN})\s*条(?:\s*之\s*({_CN_NUMERAL_PATTERN}))?$"
)
_ARTICLE_PROVISION_RE = re.compile(r"^(?:article|art\.?)\s*([0-9]+)\s*([a-z])?$", re.IGNORECASE)
_PLAIN_PROVISION_RE = re.compile(r"^([0-9]+)(?:\.([0-9]+))?$")
_SOURCE_MARKER_RE = re.compile(
    rf"(?m)^[ \t\u3000]*(?:#{{1,6}}[ \t]*)?"
    rf"(?P<cn>第\s*{_CN_NUMERAL_PATTERN}\s*条(?:\s*之\s*{_CN_NUMERAL_PATTERN})?)"
    rf"|(?P<en>(?:article|art\.?)\s*[0-9]+[a-z]?)(?![a-z0-9])",
    re.IGNORECASE,
)
_SOURCE_HEADING_RE = re.compile(
    rf"(?m)^[ \t\u3000]*(?:#{{1,6}}[ \t]*)?"
    rf"(?:第\s*[{_CN_NUMERAL_CHARS}]+\s*[编章节分]|(?:chapter|section|part)\b)",
    re.IGNORECASE,
)
_WHITESPACE_RE = re.compile(r"\s+")


def _cn_numeral_to_int(raw: str) -> int | None:
    text = re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(raw or "")))
    if not text:
        return None
    if text.isdigit():
        return int(text)
    total = 0
    section = 0
    number = 0
    saw_digit = False
    for ch in text:
        if ch in _CN_DIGITS:
            number = _CN_DIGITS[ch]
            saw_digit = True
        elif ch in _CN_UNITS:
            unit = _CN_UNITS[ch]
            if number == 0 and (ch == "十" or saw_digit is False):
                number = 1
            section += number * unit
            number = 0
            saw_digit = True
        elif ch in {"万", "萬"}:
            section += number
            if section == 0:
                section = 1
            total += section * 10000
            section = 0
            number = 0
            saw_digit = True
        else:
            return None
    if not saw_digit:
        return None
    return total + section + number


def _canonical_provision_number(value: Any) -> str | None:
    """Canonical key so 第一条 / 第1条 / Article 1 / 第九百九十九条 compare equal."""
    if value is None:
        return None
    text = unicodedata.normalize("NFKC", str(value)).strip()
    if not text:
        return None
    match = _CN_PROVISION_RE.match(text)
    if match:
        base = _cn_numeral_to_int(match.group(1))
        if base is None:
            return None
        suffix = ""
        if match.group(2):
            sub = _cn_numeral_to_int(match.group(2))
            if sub is None:
                return None
            suffix = f".{sub}"
        return f"{base}{suffix}"
    match = _ARTICLE_PROVISION_RE.match(text)
    if match:
        return f"{int(match.group(1))}{(match.group(2) or '').lower()}"
    match = _PLAIN_PROVISION_RE.match(text)
    if match:
        return f"{int(match.group(1))}.{int(match.group(2))}" if match.group(2) else str(int(match.group(1)))
    return None


def _normalize_for_match(text: Any) -> str:
    return _WHITESPACE_RE.sub(" ", unicodedata.normalize("NFKC", str(text or ""))).strip()


def _excerpt_starts_in_paragraph(excerpt_norm: str, paragraph_norm: str) -> bool:
    """True when the excerpt begins inside the referenced paragraph.

    A multi-paragraph excerpt is allowed when the referenced paragraph is its
    first paragraph (the excerpt starts at a suffix of that paragraph), but an
    excerpt that begins in a later paragraph must not match an earlier one.
    """
    if not excerpt_norm or not paragraph_norm:
        return False
    if excerpt_norm in paragraph_norm or paragraph_norm in excerpt_norm:
        return True
    for index in range(1, len(paragraph_norm)):
        suffix = paragraph_norm[index:]
        if len(suffix) < 4:
            continue
        if excerpt_norm.startswith(suffix):
            return True
    return False


@lru_cache(maxsize=64)
def _cached_source_index(text: str) -> "_WikiSourceIndex":
    return _WikiSourceIndex.build(text)


@dataclass
class _WikiSourceIndex:
    text: str
    paragraphs: list[tuple[int, int, str]]
    paragraph_provisions: list[set[str]]
    provision_spans: dict[str, list[tuple[int, int]]]

    @classmethod
    def build(cls, text: str) -> "_WikiSourceIndex":
        paragraphs: list[tuple[int, int, str]] = []
        pos = 0
        for match in re.finditer(r"\n\s*\n+", text):
            segment = text[pos : match.start()]
            if segment != "":
                paragraphs.append((pos, match.start(), _normalize_for_match(segment)))
            pos = match.end()
        tail = text[pos:]
        if tail != "":
            paragraphs.append((pos, len(text), _normalize_for_match(tail)))

        markers: list[tuple[int, str | None]] = []
        for match in _SOURCE_MARKER_RE.finditer(text):
            raw_key = match.group("cn") or match.group("en")
            key = _canonical_provision_number(raw_key)
            if key:
                markers.append((match.start(), key))
        headings = [m.start() for m in _SOURCE_HEADING_RE.finditer(text)]
        boundaries = sorted({start for start, _ in markers} | set(headings))

        provision_spans: dict[str, list[tuple[int, int]]] = {}
        for start, key in markers:
            end = len(text)
            for boundary in boundaries:
                if boundary > start:
                    end = boundary
                    break
            provision_spans.setdefault(key, []).append((start, end))

        paragraph_provisions: list[set[str]] = []
        for p_start, p_end, _ in paragraphs:
            keys: set[str] = set()
            for start, key in markers:
                span_end = len(text)
                for boundary in boundaries:
                    if boundary > start:
                        span_end = boundary
                        break
                if start < p_end and p_start < span_end:
                    keys.add(key)
            paragraph_provisions.append(keys)
        return cls(
            text=text,
            paragraphs=paragraphs,
            paragraph_provisions=paragraph_provisions,
            provision_spans=provision_spans,
        )

    def normalized_span(self, start: int, end: int) -> str:
        return _normalize_for_match(self.text[start:end])

    def spans_for(self, key: str) -> list[tuple[int, int]]:
        return self.provision_spans.get(key, [])


def _validate_evidence_grounding(
    evidence_model: EvidenceRef,
    raw_text: str,
    index: _WikiSourceIndex,
) -> list[tuple[str, str]]:
    """Return (field suffix, message) pairs for evidence/raw-source contradictions."""
    problems: list[tuple[str, str]] = []
    location = evidence_model.location
    evidence_provision_raw = evidence_model.provision_number
    location_provision_raw = location.provision_number
    excerpt_norm = _normalize_for_match(evidence_model.excerpt)

    evidence_provision_key: str | None = None
    if evidence_provision_raw is not None and str(evidence_provision_raw).strip():
        evidence_provision_key = _canonical_provision_number(evidence_provision_raw)
        if evidence_provision_key is None:
            problems.append(
                ("provision_number", f"unrecognized provision_number {evidence_provision_raw!r}")
            )

    location_provision_key: str | None = None
    if location_provision_raw is not None and str(location_provision_raw).strip():
        location_provision_key = _canonical_provision_number(location_provision_raw)
        if location_provision_key is None:
            problems.append(
                (
                    "location.provision_number",
                    f"unrecognized location.provision_number {location_provision_raw!r}",
                )
            )

    if (
        evidence_provision_key
        and location_provision_key
        and evidence_provision_key != location_provision_key
    ):
        problems.append(
            (
                "location.provision_number",
                f"location.provision_number {location_provision_raw!r} conflicts with "
                f"provision_number {evidence_provision_raw!r}",
            )
        )
    effective_key = evidence_provision_key or location_provision_key

    spans: list[tuple[int, int]] = []
    if effective_key:
        spans = index.spans_for(effective_key)
        if not spans:
            problems.append(
                (
                    "provision_number",
                    f"provision_number {evidence_provision_raw or location_provision_raw!r} "
                    "does not exist in the referenced source text",
                )
            )

    paragraph_number = location.paragraph
    paragraph_idx: int | None = None
    if paragraph_number is not None:
        paragraph_idx = int(paragraph_number)
        if paragraph_idx < 1 or paragraph_idx > len(index.paragraphs):
            problems.append(
                (
                    "location.paragraph",
                    f"location.paragraph {paragraph_idx} is out of range for the referenced "
                    f"source text ({len(index.paragraphs)} paragraphs)",
                )
            )
            paragraph_idx = None
        elif effective_key and spans:
            if effective_key not in index.paragraph_provisions[paragraph_idx - 1]:
                problems.append(
                    (
                        "location.paragraph",
                        f"location.paragraph {paragraph_idx} does not belong to provision "
                        f"{evidence_provision_raw or location_provision_raw!r}",
                    )
                )

    if excerpt_norm and index.text:
        # If a provision is stated, the excerpt must occur inside that provision.
        if effective_key and spans:
            if not any(
                excerpt_norm in index.normalized_span(span_start, span_end)
                for span_start, span_end in spans
            ):
                if excerpt_norm in _normalize_for_match(raw_text):
                    problems.append(
                        (
                            "excerpt",
                            f"excerpt was not found within provision "
                            f"{evidence_provision_raw or location_provision_raw!r}; "
                            "it belongs to a different part of the source text",
                        )
                    )
                else:
                    problems.append(
                        ("excerpt", "excerpt was not found in the referenced source text")
                    )
            if paragraph_idx is not None:
                paragraph_norm = index.paragraphs[paragraph_idx - 1][2]
                if not _excerpt_starts_in_paragraph(excerpt_norm, paragraph_norm):
                    problems.append(
                        (
                            "location.paragraph",
                            f"excerpt does not start at location.paragraph {paragraph_idx} "
                            "in the referenced source text",
                        )
                    )
        elif paragraph_idx is not None:
            paragraph_norm = index.paragraphs[paragraph_idx - 1][2]
            if not _excerpt_starts_in_paragraph(excerpt_norm, paragraph_norm):
                problems.append(
                    (
                        "excerpt",
                        f"excerpt was not found at location.paragraph {paragraph_idx} "
                        "in the referenced source text",
                    )
                )

    char_start = location.char_start
    char_end = location.char_end
    if char_start is not None or char_end is not None:
        cs = int(char_start) if char_start is not None else None
        ce = int(char_end) if char_end is not None else None
        if cs is not None and (cs < 0 or cs > len(raw_text)):
            problems.append(
                ("location.char_start", f"location.char_start {cs} is out of range for the source text")
            )
        if ce is not None and (ce < 0 or ce > len(raw_text)):
            problems.append(
                ("location.char_end", f"location.char_end {ce} is out of range for the source text")
            )
        if cs is not None and ce is not None and ce < cs:
            problems.append(
                ("location.char_end", "location.char_end must not precede location.char_start")
            )
        elif cs is not None and ce is not None and ce <= len(raw_text):
            span_norm = _normalize_for_match(raw_text[cs:ce])
            if excerpt_norm and excerpt_norm not in span_norm:
                problems.append(
                    (
                        "excerpt",
                        "excerpt was not found at the referenced character range",
                    )
                )
            if effective_key and spans:
                if not any(cs < span_end and ce > span_start for span_start, span_end in spans):
                    problems.append(
                        (
                            "location.char_start",
                            "location character range does not belong to provision "
                            f"{evidence_provision_raw or location_provision_raw!r}",
                        )
                    )
            if paragraph_idx is not None:
                p_start, p_end, _ = index.paragraphs[paragraph_idx - 1]
                if not (cs < p_end and ce > p_start):
                    problems.append(
                        (
                            "location.paragraph",
                            "location.paragraph does not overlap the referenced character range",
                        )
                    )
        elif paragraph_idx is not None and cs is not None and ce is None:
            p_start, p_end, _ = index.paragraphs[paragraph_idx - 1]
            if not (p_start <= cs < p_end):
                problems.append(
                    (
                        "location.char_start",
                        "location.char_start does not belong to location.paragraph",
                    )
                )
    return problems


def _validate_source_page(
    page: ParsedPage,
    rel: str,
    issues: list[WikiIssue],
    known_source_ids: set[str],
    texts: dict[str, str],
    entity_ids: dict[str, str],
) -> None:
    fm = page.frontmatter
    for key in (
        "source_id",
        "jurisdiction",
        "validity_status",
        "local_file",
        "sha256",
        "parse_status",
        "ocr_status",
        "imported_at",
        "issuing_authority",
        "publication_date",
        "document_type",
    ):
        if key not in fm:
            _issue(issues, rel, key, f"missing required field '{key}' on source page", _field_line(page, key))
    if fm.get("source_id") and fm.get("id") and str(fm.get("source_id")) != str(fm.get("id")):
        _issue(
            issues,
            rel,
            "source_id",
            f"source_id {fm.get('source_id')!r} must match page id {fm.get('id')!r}",
            _field_line(page, "source_id"),
        )
    for key, allowed in (("parse_status", _PARSE_STATUSES), ("ocr_status", _OCR_STATUSES)):
        if key in fm and fm.get(key) is not None and str(fm.get(key)).lower() not in allowed:
            _issue(
                issues,
                rel,
                key,
                f"invalid {key} {fm.get(key)!r}; expected one of {', '.join(sorted(allowed))}",
                _field_line(page, key),
            )
    if "sha256" in fm and fm.get("sha256") is not None:
        value = str(fm.get("sha256"))
        if not re.match(r"^[0-9a-fA-F]{64}$", value):
            _issue(issues, rel, "sha256", "sha256 must be a 64-character hex digest", _field_line(page, "sha256"))
    # Provisions structured inside the regulation source page.
    provisions = fm.get("provisions", [])
    if provisions is None:
        provisions = []
    if not isinstance(provisions, list):
        _issue(issues, rel, "provisions", "'provisions' must be a list", _field_line(page, "provisions"))
    else:
        seen_numbers: set[str] = set()
        seen_ids: set[str] = set()
        regulation_id = str(fm.get("regulation_id") or fm.get("id") or "missing")
        for idx, raw in enumerate(provisions):
            prefix = f"provisions[{idx}]"
            if not isinstance(raw, dict):
                _issue(issues, rel, prefix, "provision entry must be a mapping", _field_line(page, "provisions"))
                continue
            number = str(raw.get("number") or "").strip()
            if number and number.lower() in seen_numbers:
                _issue(issues, rel, f"{prefix}.number", f"duplicate provision number {number!r}", _field_line(page, "provisions"))
            if number:
                seen_numbers.add(number.lower())
            pid = raw.get("id")
            if pid and str(pid) in seen_ids:
                _issue(issues, rel, f"{prefix}.id", f"duplicate provision id {pid!r}", _field_line(page, "provisions"))
            if pid:
                seen_ids.add(str(pid))
            payload = {
                **raw,
                "id": pid or "prov_missing",
                "regulation_id": raw.get("regulation_id") or regulation_id,
                "number": number or "missing",
                "text": raw.get("text") or "",
                "location": raw.get("location") or {},
            }
            try:
                prov_model = Provision.model_validate(payload)
            except PydanticValidationError as exc:
                for loc, msg in _validation_errors(exc):
                    if loc == "id" and not pid:
                        continue
                    _issue(issues, rel, f"{prefix}.{loc}" if loc else prefix, msg, _field_line(page, "provisions"))
            else:
                if not prov_model.id.startswith("prov_"):
                    _issue(issues, rel, f"{prefix}.id", "provision id must use the stable 'prov_' prefix", _field_line(page, "provisions"))
    _validate_claims(page, rel, issues, known_source_ids, texts)


def _validate_source_list(
    page: ParsedPage,
    rel: str,
    issues: list[WikiIssue],
    known_source_ids: set[str],
) -> None:
    fm = page.frontmatter
    source_ids = fm.get("source_ids")
    if source_ids is None:
        _issue(issues, rel, "source_ids", "missing required field 'source_ids'", _field_line(page, "source_ids"))
        return
    if not isinstance(source_ids, list) or not source_ids:
        _issue(issues, rel, "source_ids", "source_ids must be a non-empty list", _field_line(page, "source_ids"))
        return
    for idx, sid in enumerate(source_ids):
        if str(sid) not in known_source_ids:
            _issue(
                issues,
                rel,
                f"source_ids[{idx}]",
                f"unknown source_id {sid!r}",
                _field_line(page, "source_ids"),
            )


def _validate_concept_page(
    page: ParsedPage,
    rel: str,
    issues: list[WikiIssue],
    known_source_ids: set[str],
    texts: dict[str, str],
) -> None:
    fm = page.frontmatter
    if not str(fm.get("summary") or "").strip():
        _issue(issues, rel, "summary", "concept page requires a non-empty 'summary'", _field_line(page, "summary"))
    if "aliases" in fm and not isinstance(fm.get("aliases"), list):
        _issue(issues, rel, "aliases", "aliases must be a list", _field_line(page, "aliases"))
    _validate_source_list(page, rel, issues, known_source_ids)
    _validate_claims(page, rel, issues, known_source_ids, texts)


def _validate_procedure_page(
    page: ParsedPage,
    rel: str,
    issues: list[WikiIssue],
    known_source_ids: set[str],
    texts: dict[str, str],
) -> None:
    fm = page.frontmatter
    if not str(fm.get("summary") or "").strip():
        _issue(issues, rel, "summary", "procedure page requires a non-empty 'summary'", _field_line(page, "summary"))
    for key in ("steps", "requirements"):
        if key not in fm:
            _issue(issues, rel, key, f"missing required field '{key}' on procedure page", _field_line(page, key))
        elif not isinstance(fm.get(key), list) or not all(isinstance(item, str) for item in fm.get(key) or []):
            _issue(issues, rel, key, f"'{key}' must be a list of strings", _field_line(page, key))
    _validate_source_list(page, rel, issues, known_source_ids)
    _validate_claims(page, rel, issues, known_source_ids, texts)


def _validate_scenario_page(
    page: ParsedPage,
    rel: str,
    issues: list[WikiIssue],
    known_source_ids: set[str],
    texts: dict[str, str],
    entity_ids: dict[str, str],
) -> None:
    fm = page.frontmatter
    if not str(fm.get("description") or "").strip() and not fm.get("facts"):
        _issue(issues, rel, "description", "scenario page requires 'description' or 'facts'", _field_line(page, "description"))
    if "facts" in fm and not isinstance(fm.get("facts"), list):
        _issue(issues, rel, "facts", "facts must be a list", _field_line(page, "facts"))
    _validate_claims(page, rel, issues, known_source_ids, texts)


def _validate_wikilinks(
    page: ParsedPage,
    rel: str,
    records: dict[str, dict[str, Any]],
    issues: list[WikiIssue],
) -> None:
    for link in extract_wikilinks(page.body, body_start_line=page.body_start_line):
        if resolve_wikilink(link.target, records, current_path=rel) is None:
            _issue(
                issues,
                rel,
                "wikilink",
                f"broken Wikilink [[{link.target}]]: no matching Wiki page",
                link.line,
            )
    for idx, target in enumerate(page.frontmatter.get("wikilinks") or []):
        if not isinstance(target, str) or not target.strip():
            _issue(issues, rel, f"wikilinks[{idx}]", "wikilinks entries must be non-empty strings", _field_line(page, "wikilinks"))
            continue
        if resolve_wikilink(target, records, current_path=rel) is None:
            _issue(
                issues,
                rel,
                f"wikilinks[{idx}]",
                f"broken Wikilink {target!r}: no matching Wiki page",
                _field_line(page, "wikilinks"),
            )


def _validate_relations(
    page: ParsedPage,
    rel: str,
    issues: list[WikiIssue],
    entity_ids: dict[str, str],
) -> None:
    relations = page.frontmatter.get("relations")
    if relations is None:
        return
    if not isinstance(relations, list):
        _issue(issues, rel, "relations", "'relations' must be a list", _field_line(page, "relations"))
        return
    for idx, raw in enumerate(relations):
        prefix = f"relations[{idx}]"
        if not isinstance(raw, dict):
            _issue(issues, rel, prefix, "relation entry must be a mapping", _field_line(page, "relations"))
            continue
        subject_type = raw.get("subject_type")
        object_type = raw.get("object_type")
        relation = raw.get("relation")
        if not all(isinstance(v, str) and v for v in (subject_type, object_type, relation)):
            _issue(
                issues,
                rel,
                prefix,
                "relation requires subject_type, relation and object_type",
                _field_line(page, "relations"),
            )
            continue
        if subject_type not in ENTITY_TYPES or object_type not in ENTITY_TYPES:
            _issue(
                issues,
                rel,
                prefix,
                f"relation types must be ontology types ({', '.join(ENTITY_TYPES)})",
                _field_line(page, "relations"),
            )
            continue
        if not is_allowed_relation(relation, subject_type, object_type):
            _issue(
                issues,
                rel,
                prefix,
                relation_error(relation, subject_type, object_type),
                _field_line(page, "relations"),
            )
            continue
        for side in ("subject_id", "object_id"):
            value = raw.get(side)
            if not value:
                _issue(issues, rel, f"{prefix}.{side}", f"missing required '{side}'", _field_line(page, "relations"))
            elif str(value) not in entity_ids:
                _issue(
                    issues,
                    rel,
                    f"{prefix}.{side}",
                    f"relation references unknown entity id {value!r}",
                    _field_line(page, "relations"),
                )


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_wiki_pages(
    wiki_dir: str | Path,
    *,
    sources_manifest: dict[str, Any] | None = None,
    source_texts: dict[str, str] | None = None,
    validate: bool = True,
) -> dict[str, dict[str, Any]]:
    """Load and (by default) validate all pages; returns ``path -> page record``."""
    root = Path(wiki_dir)
    if validate:
        result = validate_wiki(root, sources_manifest=sources_manifest, source_texts=source_texts)
        result.raise_if_invalid()
        return result.pages
    pages: dict[str, dict[str, Any]] = {}
    if not root.exists():
        return pages
    for path in sorted(root.rglob("*.md")):
        rel = path.relative_to(root).as_posix()
        if any(part.startswith(("_", ".")) for part in rel.split("/")):
            continue
        parsed = parse_markdown_text(path.read_text(encoding="utf-8"), rel)
        pages[rel] = build_page_record(parsed)
    return pages
