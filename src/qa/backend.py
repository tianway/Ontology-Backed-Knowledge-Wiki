"""Adapters over the shared ontology/source/index backend.

The QA layer only depends on the protocol below.  :class:`SharedBackendAdapter`
normalises duck-typed objects returned by the shared backend (Pydantic models,
dataclasses or dictionaries) into the QA records.  This keeps the QA package
isolated while still consuming the shared ontology/source/index APIs.
"""

from __future__ import annotations

import inspect
import re
from datetime import date, datetime
from typing import Any, Iterable, Protocol, runtime_checkable

from .models import (
    Evidence,
    GraphFact,
    GraphPath,
    GraphQuery,
    GraphResult,
    SourceChunkRecord,
    ValidityInfo,
    WikiClaim,
    WikiPageRecord,
)


@runtime_checkable
class KnowledgeBackend(Protocol):
    """Protocol exposed by the shared index/ontology backend to the QA layer."""

    def index_metadata(self) -> dict[str, Any]: ...

    def search_wiki_pages(
        self, query: str, *, page_types: list[str] | None = None, top_k: int = 5
    ) -> list[WikiPageRecord]: ...

    def get_wiki_page(self, page_id: str) -> WikiPageRecord | None: ...

    def search_wiki_chunks(self, query: str, *, top_k: int = 8) -> list[SourceChunkRecord]: ...

    def search_source_chunks(
        self, query: str, *, top_k: int = 8, filters: dict[str, Any] | None = None
    ) -> list[SourceChunkRecord]: ...

    def graph_query(self, query: GraphQuery) -> GraphResult: ...

    def list_sources(self) -> list[dict[str, Any]]: ...

    def get_source(self, source_id: str) -> dict[str, Any] | None: ...


def _as_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return dict(obj)
    if hasattr(obj, "model_dump"):
        try:
            return dict(obj.model_dump(mode="python"))
        except Exception:  # pragma: no cover - defensive
            pass
    if hasattr(obj, "dict") and callable(obj.dict):
        try:
            return dict(obj.dict())
        except Exception:  # pragma: no cover
            pass
    if hasattr(obj, "__dict__"):
        return {k: v for k, v in vars(obj).items() if not k.startswith("_")}
    return {"value": obj}


def _get(obj: Any, *keys: str, default: Any = None) -> Any:
    if obj is None:
        return default
    for key in keys:
        if isinstance(obj, dict):
            if key in obj and obj[key] is not None:
                return obj[key]
        else:
            value = getattr(obj, key, None)
            if value is not None:
                return value
    return default


def _first(*values: Any) -> Any:
    for value in values:
        if value is not None and value != "":
            return value
    return None


def _parse_date(value: Any) -> date | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        # Handle Chinese-style dates like 2024年1月1日 and ISO timestamps.
        match = re.match(r"^(\d{4})年(\d{1,2})月(\d{1,2})日?", text)
        if match:
            try:
                return date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
            except ValueError:
                return None
        try:
            return date.fromisoformat(text[:10])
        except ValueError:
            return None
    return None


def _parse_datetime(value: Any) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        text = value.strip().replace("Z", "+00:00")
        try:
            return datetime.fromisoformat(text)
        except ValueError:
            parsed = _parse_date(value)
            if parsed:
                return datetime(parsed.year, parsed.month, parsed.day)
    return None


def _has_specific_validity(validity: ValidityInfo | None) -> bool:
    if validity is None:
        return False
    status = (validity.status or "").strip().lower()
    return bool(
        status not in {"", "unknown", "unclear", "未知", "待确认"}
        or validity.effective_from is not None
        or validity.effective_to is not None
    )


def _merge_validity(
    primary: ValidityInfo | None, fallback: ValidityInfo | None
) -> ValidityInfo | None:
    if primary is None:
        return fallback
    if not _has_specific_validity(primary) and _has_specific_validity(fallback):
        return fallback
    return primary


def normalize_validity(raw: Any) -> ValidityInfo | None:
    if raw is None:
        return None
    if isinstance(raw, ValidityInfo):
        return raw
    if isinstance(raw, (str, date, datetime)):
        # A bare string could be a status; dates alone are not a full validity record.
        if isinstance(raw, str):
            return ValidityInfo(status=raw.strip().lower() or None)
        return None
    data = _as_dict(raw)
    if not data:
        return None
    status = _first(
        data.get("status"),
        data.get("validity_status"),
        data.get("validity"),
        data.get("state"),
        data.get("legal_status"),
    )
    if isinstance(status, dict):
        status = _first(status.get("status"), status.get("value"))
    effective_from = _parse_date(
        _first(
            data.get("effective_from"),
            data.get("effective_date"),
            data.get("effective_start"),
            data.get("valid_from"),
            data.get("promulgation_date"),
            data.get("implementation_date"),
            data.get("published_at"),
        )
    )
    effective_to = _parse_date(
        _first(
            data.get("effective_to"),
            data.get("expiry_date"),
            data.get("effective_end"),
            data.get("valid_to"),
            data.get("repealed_date"),
            data.get("abolished_date"),
        )
    )
    return ValidityInfo(
        status=str(status).strip().lower() if status is not None else None,
        effective_from=effective_from,
        effective_to=effective_to,
        note=data.get("note") or data.get("validity_note"),
    )


def normalize_evidence(
    raw: Any,
    *,
    default_source_id: str | None = None,
    default_source_title: str | None = None,
    default_regulation_name: str | None = None,
    default_url: str | None = None,
    default_location: dict[str, Any] | None = None,
    default_provision_number: str | None = None,
    default_wiki_page: str | None = None,
    default_validity: ValidityInfo | None = None,
) -> Evidence:
    if isinstance(raw, Evidence):
        return raw
    if isinstance(raw, str):
        # Treat as a source id / reference string.
        return Evidence(
            source_id=raw,
            source_title=default_source_title,
            regulation_name=default_regulation_name,
            official_url=default_url,
            location=dict(default_location or {}),
            provision_number=default_provision_number,
            wiki_page=default_wiki_page,
            validity=default_validity,
        )
    data = _as_dict(raw)
    location = _first(
        data.get("location"),
        data.get("source_location"),
        data.get("locator"),
        data.get("position"),
        default_location,
    )
    if isinstance(location, str):
        location = {"description": location}
    if not isinstance(location, dict):
        location = dict(default_location or {})
    else:
        location = dict(location)
    # Pull common location fields out of flat dicts.
    for key in ("page", "page_number", "heading", "section", "paragraph", "char_start", "char_end"):
        if key in data and data[key] is not None and key not in location:
            location[key] = data[key]
    # Drop empty fields emitted by dataclass/model dumps so citations stay compact.
    location = {k: v for k, v in location.items() if v is not None and v is not False and v != "" and v != [] and v != {}}
    source_id = _first(
        data.get("source_id"),
        data.get("source"),
        data.get("document_id"),
        default_source_id,
    )
    if isinstance(source_id, dict):
        nested = source_id
        source_id = _first(nested.get("id"), nested.get("source_id"), default_source_id)
        default_source_title = _first(
            data.get("source_title"), nested.get("title"), default_source_title
        )
        default_url = _first(data.get("official_url"), nested.get("url"), default_url)
    elif isinstance(source_id, str) and not default_source_title and data.get("title"):
        pass
    excerpt = _first(
        data.get("excerpt"),
        data.get("quote"),
        data.get("text"),
        data.get("evidence_text"),
        data.get("snippet"),
    )
    if excerpt is not None:
        excerpt = str(excerpt)
    provision_number = _first(
        data.get("provision_number"),
        data.get("provision"),
        data.get("article"),
        data.get("article_number"),
        data.get("clause"),
        default_provision_number,
    )
    if isinstance(provision_number, dict):
        provision_number = _first(
            provision_number.get("number"),
            provision_number.get("label"),
            provision_number.get("id"),
        )
    validity = _merge_validity(
        normalize_validity(data.get("validity")), default_validity
    )
    return Evidence(
        evidence_id=data.get("evidence_id") or data.get("id"),
        source_id=str(source_id) if source_id is not None else None,
        source_title=_first(data.get("source_title"), data.get("document_title"), default_source_title),
        regulation_name=_first(
            data.get("regulation_name"),
            data.get("regulation_title"),
            data.get("regulation"),
            default_regulation_name,
        ),
        provision_number=str(provision_number) if provision_number is not None else None,
        official_url=_first(data.get("official_url"), data.get("url"), default_url),
        excerpt=excerpt,
        location=location,
        wiki_page=_first(data.get("wiki_page"), data.get("page_id"), default_wiki_page),
        chunk_id=_first(data.get("chunk_id"), data.get("id")),
        validity=validity,
        retrieval_channel=data.get("retrieval_channel") or data.get("channel"),
        score=data.get("score"),
        metadata={
            k: v
            for k, v in data.items()
            if k
            not in {
                "evidence_id",
                "id",
                "source_id",
                "source",
                "source_title",
                "regulation_name",
                "provision_number",
                "official_url",
                "url",
                "excerpt",
                "text",
                "location",
                "wiki_page",
                "chunk_id",
                "validity",
                "score",
            }
        },
    )


def normalize_claim(
    raw: Any,
    *,
    page_id: str | None = None,
    default_evidence: list[Evidence] | None = None,
    default_validity: ValidityInfo | None = None,
) -> WikiClaim:
    if isinstance(raw, WikiClaim):
        return raw
    data = _as_dict(raw)
    if isinstance(raw, str):
        data = {"text": raw}
    text = _first(data.get("text"), data.get("statement"), data.get("claim"), data.get("content"))
    if text is None:
        text = str(raw)
    claim_id = _first(data.get("claim_id"), data.get("id"), data.get("slug"))
    if claim_id is None:
        claim_id = f"{page_id or 'claim'}-claim-{abs(hash(text)) % 100000}"
    raw_evidence = _first(data.get("evidence"), data.get("sources"), data.get("source_refs"))
    evidence: list[Evidence] = []
    if isinstance(raw_evidence, list):
        evidence = [normalize_evidence(item) for item in raw_evidence]
    elif raw_evidence is not None:
        evidence = [normalize_evidence(raw_evidence)]
    if not evidence:
        if any(
            data.get(k) is not None
            for k in ("source_id", "source", "location", "provision_number", "official_url")
        ):
            evidence = [normalize_evidence(data)]
        elif default_evidence:
            evidence = [ev.model_copy(deep=True) for ev in default_evidence]
    conflicts_with = _first(data.get("conflicts_with"), data.get("conflict_with"), [])
    if isinstance(conflicts_with, str):
        conflicts_with = [conflicts_with]
    conflict_group = _first(data.get("conflict_group"), data.get("conflict"))
    if isinstance(conflict_group, bool):
        conflict_group = "conflict" if conflict_group else None
    if isinstance(conflict_group, dict):
        conflict_group = _first(conflict_group.get("group"), conflict_group.get("id"))
    validity = _merge_validity(
        normalize_validity(data.get("validity")), default_validity
    )
    return WikiClaim(
        claim_id=str(claim_id),
        text=str(text),
        page_id=page_id,
        evidence=evidence,
        validity=validity,
        status=data.get("status"),
        conflict_group=str(conflict_group) if conflict_group else None,
        conflicts_with=[str(item) for item in conflicts_with],
        metadata={
            k: v
            for k, v in data.items()
            if k
            not in {
                "claim_id",
                "id",
                "text",
                "statement",
                "claim",
                "content",
                "evidence",
                "sources",
                "source_refs",
                "conflicts_with",
                "validity",
                "status",
                "conflict_group",
                "conflict",
            }
        },
    )


_WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]+)?(?:\|[^\]]+)?\]\]")
_CLAIM_BULLET_RE = re.compile(r"^\s*[-*]\s+(?:\[(?P<id>[^\]]+)\]\s*)?(?P<text>.+?)\s*$")


def _extract_wikilinks(body: str) -> list[str]:
    return [match.strip() for match in _WIKILINK_RE.findall(body or "") if match.strip()]


def _default_page_evidence(
    page_id: str, frontmatter: dict[str, Any], page_type: str
) -> list[Evidence]:
    evidence: list[Evidence] = []
    default_location = _first(frontmatter.get("location"), frontmatter.get("source_location"))
    if not isinstance(default_location, dict):
        default_location = {}
    for key in ("page", "page_number", "heading", "section", "paragraph"):
        if frontmatter.get(key) is not None and key not in default_location:
            default_location[key] = frontmatter[key]
    validity = _merge_validity(
        normalize_validity(frontmatter.get("validity")), normalize_validity(frontmatter)
    )
    raw_list = _first(frontmatter.get("evidence"), frontmatter.get("sources"))
    if isinstance(raw_list, list):
        for item in raw_list:
            evidence.append(
                normalize_evidence(
                    item,
                    default_source_id=frontmatter.get("source_id"),
                    default_source_title=frontmatter.get("title"),
                    default_regulation_name=frontmatter.get("regulation_name"),
                    default_url=frontmatter.get("official_url"),
                    default_location=default_location,
                    default_provision_number=frontmatter.get("provision_number"),
                    default_wiki_page=page_id,
                    default_validity=validity,
                )
            )
    elif raw_list is not None:
        evidence.append(
            normalize_evidence(
                raw_list,
                default_source_id=frontmatter.get("source_id"),
                default_source_title=frontmatter.get("title"),
                default_regulation_name=frontmatter.get("regulation_name"),
                default_url=frontmatter.get("official_url"),
                default_location=default_location,
                default_provision_number=frontmatter.get("provision_number"),
                default_wiki_page=page_id,
                default_validity=validity,
            )
        )
    elif page_type in {"source", "regulation"} or any(
        frontmatter.get(k)
        for k in ("source_id", "official_url", "provision_number", "location", "source")
    ):
        evidence.append(
            normalize_evidence(
                frontmatter.get("source") or {},
                default_source_id=_first(
                    frontmatter.get("source_id"),
                    frontmatter.get("source"),
                    page_id if page_type in {"source", "regulation"} else None,
                ),
                default_source_title=frontmatter.get("title"),
                default_regulation_name=frontmatter.get("regulation_name"),
                default_url=frontmatter.get("official_url"),
                default_location=default_location,
                default_provision_number=frontmatter.get("provision_number"),
                default_wiki_page=page_id,
                default_validity=validity,
            )
        )
    return evidence


def normalize_wiki_page(raw: Any) -> WikiPageRecord:
    if isinstance(raw, WikiPageRecord):
        return raw
    data = _as_dict(raw)
    frontmatter = _first(data.get("frontmatter"), data.get("metadata"), data.get("meta"), {})
    if not isinstance(frontmatter, dict):
        frontmatter = {}
    # Merge top-level fields that the backend may expose outside frontmatter.
    for key in (
        "title",
        "type",
        "page_type",
        "entity_type",
        "validity",
        "validity_status",
        "effective_from",
        "effective_to",
        "source_id",
        "official_url",
        "provision_number",
        "sources",
        "evidence",
        "claims",
        "tags",
        "jurisdiction",
        "regulation_name",
    ):
        if key in data and key not in frontmatter and data[key] is not None:
            frontmatter[key] = data[key]
    page_id = _first(
        data.get("page_id"),
        data.get("id"),
        data.get("slug"),
        data.get("path"),
        frontmatter.get("id"),
        frontmatter.get("slug"),
    )
    if page_id is None:
        page_id = "unknown-page"
    path = _first(data.get("path"), data.get("file_path"), data.get("relative_path"))
    if isinstance(page_id, str) and path and page_id == path:
        stem = path.replace("\\", "/").rsplit("/", 1)[-1]
        if stem.endswith(".md"):
            page_id = stem[:-3]
    title = _first(data.get("title"), frontmatter.get("title"), page_id)
    page_type = str(
        _first(
            data.get("page_type"),
            data.get("type"),
            data.get("entity_type"),
            frontmatter.get("type"),
            frontmatter.get("page_type"),
            "concept",
        )
    ).lower()
    body = _first(data.get("body"), data.get("content"), data.get("markdown"), data.get("text"), "")
    if body is None:
        body = ""
    validity = _merge_validity(
        normalize_validity(
            _first(data.get("validity"), frontmatter.get("validity"))
        ),
        normalize_validity(frontmatter),
    )
    wikilinks = _first(data.get("wikilinks"), data.get("links"), frontmatter.get("wikilinks"))
    if not isinstance(wikilinks, list):
        wikilinks = _extract_wikilinks(str(body))
    default_evidence = _default_page_evidence(str(page_id), frontmatter, page_type)
    raw_claims = _first(data.get("claims"), frontmatter.get("claims"))
    claims: list[WikiClaim] = []
    if isinstance(raw_claims, list) and raw_claims:
        claims = [
            normalize_claim(
                item,
                page_id=str(page_id),
                default_evidence=default_evidence,
                default_validity=validity,
            )
            for item in raw_claims
        ]
    elif str(body).strip():
        # Without structured claims, expose the page text as one page-level claim
        # so concept/procedure answers still carry traceable evidence.
        claims = [
            WikiClaim(
                claim_id=f"{page_id}-page",
                text=str(body).strip(),
                page_id=str(page_id),
                evidence=default_evidence,
                validity=validity,
                metadata={"synthetic_page_claim": True},
            )
        ]
    # Apply page-level conflict metadata (frontmatter `conflicts` / data `conflicts`).
    raw_conflicts = _first(data.get("conflicts"), frontmatter.get("conflicts"))
    if isinstance(raw_conflicts, list) and claims:
        for conflict_idx, conflict in enumerate(raw_conflicts):
            if isinstance(conflict, dict):
                claim_ids = _first(
                    conflict.get("claim_ids"), conflict.get("claims"), conflict.get("ids"), []
                )
                description = _first(
                    conflict.get("description"),
                    conflict.get("topic"),
                    conflict.get("summary"),
                    conflict.get("note"),
                )
                group = str(
                    _first(
                        conflict.get("id"),
                        conflict.get("group"),
                        conflict.get("topic"),
                        f"wiki-conflict-{conflict_idx}",
                    )
                )
            elif isinstance(conflict, list):
                claim_ids = conflict
                description = None
                group = f"wiki-conflict-{conflict_idx}"
            else:
                continue
            if isinstance(claim_ids, str):
                claim_ids = [claim_ids]
            if not isinstance(claim_ids, list):
                continue
            claim_id_set = {str(item) for item in claim_ids}
            for claim in claims:
                if claim.claim_id in claim_id_set:
                    if not claim.conflict_group:
                        claim.conflict_group = group
                    if description:
                        claim.metadata["conflict_description"] = description
    score = data.get("score")
    return WikiPageRecord(
        page_id=str(page_id),
        title=str(title),
        page_type=page_type,
        path=path,
        frontmatter=frontmatter,
        body=str(body),
        wikilinks=[str(link) for link in wikilinks],
        claims=claims,
        validity=validity,
        score=float(score) if score is not None else None,
        metadata={
            k: v
            for k, v in data.items()
            if k
            not in {
                "page_id",
                "id",
                "slug",
                "path",
                "file_path",
                "relative_path",
                "title",
                "page_type",
                "type",
                "entity_type",
                "frontmatter",
                "metadata",
                "meta",
                "body",
                "content",
                "markdown",
                "text",
                "wikilinks",
                "links",
                "claims",
                "validity",
                "score",
            }
        },
    )


def normalize_chunk(raw: Any, *, default_channel: str | None = None) -> SourceChunkRecord:
    if isinstance(raw, SourceChunkRecord):
        if default_channel and not raw.metadata.get("channel"):
            raw.metadata["channel"] = default_channel
        return raw
    data = _as_dict(raw)
    location = _first(data.get("location"), data.get("source_location"), {})
    if isinstance(location, str):
        location = {"description": location}
    if not isinstance(location, dict):
        location = {}
    else:
        location = dict(location)
    for key in ("page", "page_number", "heading", "section", "paragraph", "char_start", "char_end"):
        if data.get(key) is not None and key not in location:
            location[key] = data[key]
    location = {k: v for k, v in location.items() if v is not None and v is not False and v != "" and v != [] and v != {}}
    source_id = _first(data.get("source_id"), data.get("source"), data.get("document_id"))
    if isinstance(source_id, dict):
        source_id = _first(source_id.get("id"), source_id.get("source_id"))
    text = _first(data.get("text"), data.get("content"), data.get("chunk_text"), "")
    provision_number = _first(
        data.get("provision_number"), data.get("provision"), data.get("article")
    )
    if isinstance(provision_number, dict):
        provision_number = _first(
            provision_number.get("number"),
            provision_number.get("label"),
            provision_number.get("id"),
        )
    score = data.get("score")
    if score is None and data.get("distance") is not None:
        try:
            score = 1.0 - float(data["distance"])
        except (TypeError, ValueError):
            score = None
    metadata = dict(data.get("metadata") or {}) if isinstance(data.get("metadata"), dict) else {}
    if default_channel:
        metadata.setdefault("channel", default_channel)
    validity = normalize_validity(data.get("validity")) or normalize_validity(data)
    return SourceChunkRecord(
        chunk_id=str(
            _first(data.get("chunk_id"), data.get("id"), f"{source_id or 'chunk'}-{abs(hash(str(text))) % 100000}")
        ),
        source_id=str(source_id) if source_id is not None else None,
        text=str(text or ""),
        location=location,
        source_title=_first(data.get("source_title"), data.get("document_title"), data.get("title")),
        regulation_name=_first(data.get("regulation_name"), data.get("regulation_title")),
        provision_number=str(provision_number) if provision_number is not None else None,
        official_url=_first(data.get("official_url"), data.get("url")),
        wiki_page=_first(data.get("wiki_page"), data.get("page_id")),
        validity=validity,
        score=float(score) if score is not None else None,
        metadata=metadata,
    )


def normalize_graph_fact(raw: Any) -> GraphFact:
    if isinstance(raw, GraphFact):
        return raw
    data = _as_dict(raw)
    raw_evidence = _first(data.get("evidence"), data.get("sources"))
    if isinstance(raw_evidence, list):
        evidence = [normalize_evidence(item) for item in raw_evidence]
    elif raw_evidence is not None:
        evidence = [normalize_evidence(raw_evidence)]
    elif data.get("source_id") or data.get("location"):
        evidence = [normalize_evidence(data)]
    else:
        evidence = []
    relation = _first(data.get("relation"), data.get("predicate"), data.get("type"), "related_to")
    return GraphFact(
        subject=str(
            _first(
                data.get("subject"),
                data.get("subject_name"),
                data.get("subject_id"),
                data.get("source"),
                data.get("from"),
                "",
            )
        ),
        subject_type=_first(data.get("subject_type"), data.get("source_type")),
        relation=str(relation),
        object=str(
            _first(
                data.get("object"),
                data.get("object_name"),
                data.get("object_id"),
                data.get("target"),
                data.get("to"),
                "",
            )
        ),
        object_type=_first(data.get("object_type"), data.get("target_type")),
        evidence=evidence,
        metadata={
            k: v
            for k, v in data.items()
            if k
            not in {
                "subject",
                "subject_name",
                "subject_id",
                "subject_type",
                "source",
                "source_type",
                "from",
                "relation",
                "predicate",
                "type",
                "object",
                "object_name",
                "object_id",
                "object_type",
                "target",
                "target_type",
                "to",
                "evidence",
                "sources",
            }
        },
    )


def normalize_graph_result(raw: Any) -> GraphResult:
    if isinstance(raw, GraphResult):
        return raw
    if raw is None:
        return GraphResult()
    if isinstance(raw, list):
        facts = [normalize_graph_fact(item) for item in raw]
        # Lists of plain facts vs paths are distinguished by dict keys.
        paths: list[GraphPath] = []
        plain_facts: list[GraphFact] = []
        for item, fact in zip(raw, facts):
            d = _as_dict(item)
            if "facts" in d or "nodes" in d or "relations" in d or "edges" in d:
                paths.append(_normalize_graph_path(item))
            else:
                plain_facts.append(fact)
        return GraphResult(facts=plain_facts, paths=paths)
    data = _as_dict(raw)
    raw_facts = _first(data.get("facts"), data.get("edges"), data.get("relations"), [])
    raw_paths = _first(data.get("paths"), data.get("chains"), [])
    facts: list[GraphFact] = []
    if isinstance(raw_facts, list):
        for item in raw_facts:
            d = _as_dict(item)
            if "facts" in d and "subject" not in d:
                paths_item = _normalize_graph_path(item)
                facts.extend(paths_item.facts)
            else:
                facts.append(normalize_graph_fact(item))
    paths = [_normalize_graph_path(item) for item in raw_paths] if isinstance(raw_paths, list) else []
    return GraphResult(
        facts=facts,
        paths=paths,
        metadata=data.get("metadata") if isinstance(data.get("metadata"), dict) else {},
    )


def _normalize_graph_path(raw: Any) -> GraphPath:
    if isinstance(raw, GraphPath):
        return raw
    data = _as_dict(raw)
    raw_facts = _first(data.get("facts"), data.get("edges"), [])
    facts = [normalize_graph_fact(item) for item in raw_facts] if isinstance(raw_facts, list) else []
    nodes = data.get("nodes") or []
    if not nodes and facts:
        nodes = [facts[0].subject] + [fact.object for fact in facts]
    raw_evidence = data.get("evidence")
    if isinstance(raw_evidence, list):
        evidence = [normalize_evidence(item) for item in raw_evidence]
    else:
        evidence = [ev for fact in facts for ev in fact.evidence]
    return GraphPath(
        nodes=[str(n) for n in nodes],
        relations=[str(r) for r in (data.get("relations") or [fact.relation for fact in facts])],
        facts=facts,
        evidence=evidence,
        metadata=data.get("metadata") if isinstance(data.get("metadata"), dict) else {},
    )


def _filter_kwargs(func: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        return kwargs
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in signature.parameters}


class SharedBackendAdapter:
    """Normalises a shared backend object to the QA retrieval protocol."""

    def __init__(self, backend: Any) -> None:
        self.backend = backend

    def _call(self, names: Iterable[str], *args: Any, **kwargs: Any) -> Any:
        for name in names:
            method = getattr(self.backend, name, None)
            if callable(method):
                filtered = _filter_kwargs(method, kwargs)
                try:
                    return method(*args, **filtered)
                except TypeError:
                    # Retry positionally only for the first argument if filtering
                    # removed something the method actually needs.
                    raise
        raise AttributeError(
            f"Shared backend {type(self.backend).__name__} does not provide any of: "
            f"{', '.join(names)}"
        )

    def _has(self, *names: str) -> bool:
        return any(callable(getattr(self.backend, name, None)) for name in names)

    def index_metadata(self) -> dict[str, Any]:
        for name in ("index_metadata", "get_index_metadata", "active_index_metadata"):
            method = getattr(self.backend, name, None)
            if callable(method):
                return _as_dict(method())
        for attr in ("metadata", "index_state", "active_index"):
            value = getattr(self.backend, attr, None)
            if value is not None:
                if callable(value):
                    value = value()
                data = _as_dict(value)
                if data:
                    return data
        return {}

    def search_wiki_pages(
        self, query: str, *, page_types: list[str] | None = None, top_k: int = 5
    ) -> list[WikiPageRecord]:
        names = (
            "search_wiki_pages",
            "search_pages",
            "search_concept_pages",
            "search_compiled_pages",
        )
        if self._has(*names):
            raw = self._call(
                names, query, page_types=page_types, types=page_types, top_k=top_k, limit=top_k
            )
            if isinstance(raw, dict):
                raw = _first(raw.get("pages"), raw.get("results"), raw.get("items"), [])
            return [normalize_wiki_page(item) for item in (raw or [])]
        if self._has("search_wiki"):
            raw = self._call(
                ("search_wiki",), query, page_types=page_types, top_k=top_k, limit=top_k
            )
            if isinstance(raw, dict):
                raw = _first(raw.get("pages"), raw.get("results"), [])
            return [normalize_wiki_page(item) for item in (raw or [])]
        return []

    def get_wiki_page(self, page_id: str) -> WikiPageRecord | None:
        for name in ("get_wiki_page", "get_page", "read_page", "load_page"):
            method = getattr(self.backend, name, None)
            if callable(method):
                raw = method(page_id)
                if raw is None:
                    return None
                return normalize_wiki_page(raw)
        return None

    def search_wiki_chunks(self, query: str, *, top_k: int = 8) -> list[SourceChunkRecord]:
        names = ("search_wiki_chunks", "search_compiled_chunks", "search_page_chunks")
        if self._has(*names):
            raw = self._call(names, query, top_k=top_k, limit=top_k)
            return [normalize_chunk(item, default_channel="wiki") for item in (raw or [])]
        if self._has("search_chunks", "hybrid_search"):
            try:
                raw = self._call(
                    ("search_chunks", "hybrid_search"),
                    query,
                    top_k=top_k,
                    limit=top_k,
                    scope="wiki",
                    source="wiki",
                )
                return [normalize_chunk(item, default_channel="wiki") for item in (raw or [])]
            except TypeError:
                return []
        return []

    def search_source_chunks(
        self, query: str, *, top_k: int = 8, filters: dict[str, Any] | None = None
    ) -> list[SourceChunkRecord]:
        names = (
            "search_source_chunks",
            "search_raw_chunks",
            "search_source_documents",
            "search_chunks",
            "vector_search",
            "hybrid_search",
        )
        if self._has(*names):
            raw = self._call(
                names,
                query,
                top_k=top_k,
                limit=top_k,
                filters=filters,
                filter=filters,
                scope="source",
            )
            if isinstance(raw, dict):
                raw = _first(raw.get("results"), raw.get("chunks"), raw.get("hits"), [])
            return [normalize_chunk(item, default_channel="source") for item in (raw or [])]
        return []

    def graph_query(self, query: GraphQuery) -> GraphResult:
        names = ("graph_query", "query_graph", "run_graph_query", "execute_graph_query")
        if self._has(*names):
            method = None
            for name in names:
                method = getattr(self.backend, name, None)
                if callable(method):
                    break
            assert method is not None
            try:
                raw = method(query)
            except (TypeError, AttributeError):
                try:
                    raw = method(query.model_dump())
                except TypeError:
                    raw = method(**_filter_kwargs(method, query.model_dump()))
            return normalize_graph_result(raw)
        if self._has("search_graph", "neighbors", "get_relations"):
            names2 = ("search_graph", "neighbors", "get_relations")
            raw = self._call(
                names2,
                query.entity,
                entity=query.entity,
                relations=query.relations or None,
                relation=query.relations[0] if query.relations else None,
                hops=query.hops,
                limit=query.limit,
            )
            return normalize_graph_result(raw)
        return GraphResult()

    def list_sources(self) -> list[dict[str, Any]]:
        for name in ("list_sources", "get_sources", "all_sources"):
            method = getattr(self.backend, name, None)
            if callable(method):
                raw = method()
                if isinstance(raw, dict):
                    raw = list(raw.values())
                return [_as_dict(item) for item in (raw or [])]
        value = getattr(self.backend, "sources", None)
        if value is not None:
            if callable(value):
                value = value()
            if isinstance(value, dict):
                value = list(value.values())
            return [_as_dict(item) for item in (value or [])]
        return []

    def get_source(self, source_id: str) -> dict[str, Any] | None:
        for name in ("get_source", "get_source_by_id", "get_source_record"):
            method = getattr(self.backend, name, None)
            if callable(method):
                raw = method(source_id)
                return _as_dict(raw) if raw is not None else None
        for source in self.list_sources():
            if str(_first(source.get("id"), source.get("source_id"), "")) == source_id:
                return source
        return None

    def lookup_provision(
        self, provision_number: str, *, regulation: str | None = None
    ) -> list[SourceChunkRecord]:
        for name in ("lookup_provision", "find_provision", "get_provision"):
            method = getattr(self.backend, name, None)
            if callable(method):
                try:
                    raw = method(
                        provision_number,
                        **_filter_kwargs(method, {"regulation": regulation}),
                    )
                except TypeError:
                    raw = method(provision_number)
                if isinstance(raw, dict):
                    raw = raw.get("chunks") or raw.get("provisions") or [raw]
                return [normalize_chunk(item, default_channel="provision") for item in (raw or [])]
        return []

    def supports_source_chunks_vector(self) -> bool:
        """True when the shared backend exposes a dedicated pure-vector raw-source search."""
        return self._has("search_source_chunks_vector")

    def search_source_chunks_vector(
        self, query: str, *, top_k: int = 8
    ) -> list[SourceChunkRecord]:
        """Call the backend's dedicated pure-vector source-chunk search API.

        This intentionally does not fall back to the hybrid
        ``search_source_chunks`` method: callers that want keyword+vector search
        must ask for it explicitly, while the ordinary vector RAG baseline must
        not silently mix lexical scoring into its retrieval.
        """
        method = getattr(self.backend, "search_source_chunks_vector", None)
        if not callable(method):
            raise AttributeError(
                f"Shared backend {type(self.backend).__name__} does not provide "
                "search_source_chunks_vector"
            )
        filtered = _filter_kwargs(method, {"top_k": top_k, "limit": top_k})
        raw = method(query, **filtered)
        if isinstance(raw, dict):
            raw = _first(
                raw.get("results"),
                raw.get("chunks"),
                raw.get("hits"),
                raw.get("items"),
                [],
            )
        return [
            normalize_chunk(item, default_channel="source_vector")
            for item in (raw or [])
        ]

    def list_source_documents(self) -> list[dict[str, Any]] | None:
        """Return raw source documents (with text) when the backend exposes them."""
        for name in (
            "list_source_documents",
            "iter_source_documents",
            "list_documents",
            "get_source_documents",
        ):
            method = getattr(self.backend, name, None)
            if callable(method):
                raw = method()
                if raw is None:
                    return None
                if isinstance(raw, dict):
                    raw = _first(
                        raw.get("documents"), raw.get("sources"), raw.get("items"), []
                    )
                if not isinstance(raw, list):
                    raw = list(raw)
                return [_as_dict(item) for item in raw]
        attr = getattr(self.backend, "source_documents", None)
        if isinstance(attr, (list, tuple)):
            return [_as_dict(item) for item in attr]
        return None

    def get_source_text(self, source_id: str) -> str | None:
        """Return raw extracted text for a source when the backend exposes it."""
        for name in (
            "get_source_text",
            "load_source_text",
            "read_source_text",
            "get_source_content",
        ):
            method = getattr(self.backend, name, None)
            if callable(method):
                try:
                    text = method(source_id)
                except Exception:
                    text = None
                if text is not None:
                    return str(text)
        doc = next(
            (
                item
                for item in (self.list_source_documents() or [])
                if str(_first(item.get("source_id"), item.get("id")) or "") == source_id
            ),
            None,
        )
        if doc is not None:
            text = _first(
                doc.get("text"),
                doc.get("content"),
                doc.get("raw_text"),
                doc.get("extracted_text"),
            )
            return str(text) if text is not None else None
        return None

    def supports_graph(self) -> bool:
        return self._has(
            "graph_query",
            "query_graph",
            "run_graph_query",
            "execute_graph_query",
            "search_graph",
            "neighbors",
            "get_relations",
        )

    def supports_provision_lookup(self) -> bool:
        return self._has("lookup_provision", "find_provision", "get_provision")
