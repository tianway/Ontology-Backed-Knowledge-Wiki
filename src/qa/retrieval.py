"""Retrieval strategies for Wiki-as-SSOT QA and the ordinary vector RAG baseline."""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Iterable, Literal

from .backend import SharedBackendAdapter, _as_dict, _first, normalize_chunk, normalize_validity
from .config import ConfigurationError, RerankConfig, RetrievalConfig, normalize_rerank_provider
from .grounding import (
    QueryAnchor,
    RequiredProvision,
    align_evidence_to_source,
    build_query_anchor,
    build_query_requirements,
    canonical_provision_number,
    evidence_matches_anchor,
    evidence_matches_requirement,
    filter_evidence_for_anchor,
    filter_evidence_for_requirements,
    get_source_index,
    missing_trace_requirements,
    normalize_match_text,
    requirement_gap_message,
    requirement_trace_record,
    requirement_trace_records,
    uncovered_requirements,
)
from .llm import EmbeddingClient
from .rerank import RerankError, Reranker, build_reranker
from .models import (
    ConflictInfo,
    Evidence,
    GraphFact,
    GraphQuery,
    QueryOptions,
    QueryRequest,
    RetrievalTrace,
    SourceChunkRecord,
    UncertaintyNotice,
    ValidityInfo,
    WikiClaim,
    WikiPageRecord,
)

PROVISION_RE = re.compile(r"第\s*([0-9一二三四五六七八九十百千零〇两]+)\s*条")
ARTICLE_RE = re.compile(r"\barticle\s+(\d+)\b", re.IGNORECASE)
REGULATION_TITLE_RE = re.compile(r"《([^》]+)》")

CASE_PATTERNS = re.compile(
    r"(如果|假设|假如|假定|虚构|情景|情形|案例|某公司|某人|小王|小李|小张|甲某|乙某|"
    r"我于|我在|我公司|请问我|该怎么办|如何维权|能否起诉|是否违法|"
    r"hypothetical|scenario|suppose|assume that|what if)",
    re.IGNORECASE,
)
CONCEPT_PATTERNS = re.compile(
    r"(什么是|是何|概念|定义|含义|是指|指的是|意思|what\s+is|what\s+are|define|definition)",
    re.IGNORECASE,
)
VERSION_PATTERNS = re.compile(
    r"(修订|版本|旧版|新版|历史|当时|生效前|施行前|对比|比较|变化|沿革|修改前后|"
    r"新旧|原条文|现行.*旧|旧.*现行|version|amend|repeal|previous|prior|compare)",
    re.IGNORECASE,
)
RELATION_PATTERNS = re.compile(
    r"(关系|关联|前置|依赖于|前提|联系|"
    r"related|relation|prerequisite|depends\s+on)",
    re.IGNORECASE,
)
COMPARISON_PATTERNS = re.compile(
    r"(对比|比较|区别|差异|异同|分别|各自|两边|两者|二者|双方|不同|相比|相较|"
    r"哪个更|哪一个更|一样吗|是否相同|跨文件|跨法规|cross[- ]?document|compare|difference)",
    re.IGNORECASE,
)
_RELEVANCE_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]+")
_TITLE_STRIP_RE = re.compile(r"[《》〈〉\s\"'“”‘’·•.,，。:：;；()（）\[\]【】]")


@dataclass
class QueryPlan:
    question: str
    query_date: date
    historical: bool
    is_case: bool
    intent: str
    channels: list[str]
    provision_numbers: list[str] = field(default_factory=list)
    regulation_titles: list[str] = field(default_factory=list)
    requires_version_comparison: bool = False
    include_superseded: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "channels": list(self.channels),
            "query_date": self.query_date.isoformat(),
            "historical": self.historical,
            "is_fictional_case": self.is_case,
            "provision_numbers": list(self.provision_numbers),
            "regulation_titles": list(self.regulation_titles),
            "requires_version_comparison": self.requires_version_comparison,
            "include_superseded": self.include_superseded,
        }


@dataclass
class RetrievalBundle:
    plan: QueryPlan
    evidence: list[Evidence] = field(default_factory=list)
    wiki_claims: list[WikiClaim] = field(default_factory=list)
    pages: list[WikiPageRecord] = field(default_factory=list)
    graph_facts: list[GraphFact] = field(default_factory=list)
    conflicts: list[ConflictInfo] = field(default_factory=list)
    notices: list[UncertaintyNotice] = field(default_factory=list)
    trace: RetrievalTrace = field(default_factory=RetrievalTrace)


def detect_case_query(question: str, explicit: bool | None = None) -> bool:
    if explicit is not None:
        return explicit
    return bool(CASE_PATTERNS.search(question))


def extract_provision_numbers(question: str) -> list[str]:
    matches = [f"第{m.group(1)}条" for m in PROVISION_RE.finditer(question)]
    matches.extend(f"Article {m.group(1)}" for m in ARTICLE_RE.finditer(question))
    # Preserve order, remove duplicates.
    seen: set[str] = set()
    result: list[str] = []
    for item in matches:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def extract_regulation_titles(question: str) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for match in REGULATION_TITLE_RE.finditer(question):
        title = match.group(1).strip()
        if title and title not in seen:
            seen.add(title)
            result.append(title)
    return result


def plan_query(request: QueryRequest, *, today: date | None = None) -> QueryPlan:
    question = request.question
    today = today or date.today()
    options = request.options
    is_case = detect_case_query(question, options.is_fictional_case)
    provision_numbers = extract_provision_numbers(question)
    regulation_titles = extract_regulation_titles(question)
    version_compare = bool(VERSION_PATTERNS.search(question)) or options.force_version_comparison
    historical = options.query_date is not None and options.query_date != today
    query_date = options.query_date or today

    if is_case:
        intent = "fictional_case"
        channels = ["concept_pages", "graph", "hybrid"]
    elif version_compare:
        intent = "version_comparison"
        channels = ["provision_lookup", "hybrid", "graph"]
    elif provision_numbers:
        intent = "provision_lookup"
        channels = ["provision_lookup", "graph", "hybrid"]
    elif CONCEPT_PATTERNS.search(question):
        intent = "concept"
        channels = ["concept_pages", "hybrid"]
    elif RELATION_PATTERNS.search(question):
        intent = "relation_multi_hop"
        channels = ["graph", "hybrid"]
    else:
        intent = "general"
        channels = ["hybrid"]

    return QueryPlan(
        question=question,
        query_date=query_date,
        historical=historical,
        is_case=is_case,
        intent=intent,
        channels=channels,
        provision_numbers=provision_numbers,
        regulation_titles=regulation_titles,
        requires_version_comparison=version_compare,
        include_superseded=options.include_superseded or version_compare,
    )


def _evidence_from_claim(
    claim: WikiClaim,
    page: WikiPageRecord | None,
    resolver: "_SourceEvidenceResolver | None" = None,
) -> list[Evidence]:
    evidence: list[Evidence] = []
    for ev in claim.evidence:
        copy = ev.model_copy(deep=True)
        # Keep the original source excerpt separate from the compiled/edited
        # Wiki claim conclusion. Never overwrite one with the other.
        if claim.claim_id:
            copy.metadata.setdefault("claim_id", claim.claim_id)
        if claim.text:
            copy.metadata["wiki_claim_text"] = claim.text
        if not copy.wiki_page and page is not None:
            copy.wiki_page = page.page_id
        if not copy.retrieval_channel:
            copy.retrieval_channel = "concept_page" if page and page.page_type in {
                "concept",
                "procedure",
                "scenario",
            } else "wiki_claim"
        if copy.validity is None:
            copy.validity = claim.validity or (page.validity if page else None)
        if copy.score is None and page is not None:
            copy.score = page.score
        if resolver is not None:
            copy = resolver.resolve_claim_evidence(copy, claim=claim, page=page)
        evidence.append(copy)
    if not evidence:
        # A claim without explicit evidence is an unsourced Wiki self-description.
        # Keep it visible as a wiki claim, but it has no original excerpt/location
        # and is therefore not substantive support.
        evidence.append(
            Evidence(
                source_id=None,
                source_title=page.title if page else None,
                regulation_name=page.title if page else None,
                excerpt=None,
                wiki_page=page.page_id if page else claim.page_id,
                validity=claim.validity or (page.validity if page else None),
                retrieval_channel="concept_page" if page else "wiki_claim",
                score=page.score if page else None,
                metadata={
                    "claim_id": claim.claim_id,
                    "wiki_claim_text": claim.text,
                    "wiki_self_description": True,
                },
            )
        )
    return evidence


def _evidence_from_chunk(chunk: SourceChunkRecord, channel: str) -> Evidence:
    return Evidence(
        source_id=chunk.source_id,
        source_title=chunk.source_title,
        regulation_name=chunk.regulation_name,
        provision_number=chunk.provision_number,
        official_url=chunk.official_url,
        excerpt=chunk.text,
        location=dict(chunk.location),
        wiki_page=chunk.wiki_page,
        chunk_id=chunk.chunk_id,
        validity=chunk.validity,
        retrieval_channel=channel,
        score=chunk.score,
        metadata=dict(chunk.metadata),
    )


def _apply_fused_score(ev: Evidence, fused_score: float) -> None:
    if ev.score is None:
        ev.score = fused_score
    else:
        ev.metadata.setdefault("original_score", ev.score)
        ev.score = fused_score


def _apply_rerank_metadata(
    ev: Evidence,
    rerank_meta: dict[str, Any] | None,
    *,
    provider: str | None,
    model: str | None,
) -> None:
    """Attach non-secret rerank provenance to evidence metadata."""
    if not rerank_meta:
        return
    ev.metadata["rerank_score"] = rerank_meta.get("relevance_score")
    ev.metadata["rerank_rank"] = rerank_meta.get("reranked_rank")
    ev.metadata["rerank_original_rank"] = rerank_meta.get("original_rank")
    if provider:
        ev.metadata["rerank_provider"] = provider
    if model:
        ev.metadata["rerank_model"] = model


def _normalize_rerank_items(
    items: Any, candidate_count: int, top_n: int
) -> list[tuple[int, float]]:
    """Validate reranker output and return ``(candidate_index, score)`` pairs."""
    if not isinstance(items, (list, tuple)):
        raise RerankError("Reranker returned an invalid result list")
    if not items:
        raise RerankError(
            "Reranker returned no results for a non-empty candidate list"
        )
    seen: set[int] = set()
    ordered: list[tuple[int, float]] = []
    for item in items:
        if isinstance(item, dict):
            index = item.get("index")
            score_raw = item.get("relevance_score")
        else:
            index = getattr(item, "index", None)
            score_raw = getattr(item, "relevance_score", None)
        if isinstance(index, bool) or not isinstance(index, int):
            raise RerankError("Reranker result index must be an integer")
        if index < 0 or index >= candidate_count:
            raise RerankError(f"Reranker result index {index} is out of range")
        if index in seen:
            raise RerankError(f"Reranker returned duplicate index {index}")
        seen.add(index)
        if isinstance(score_raw, bool) or not isinstance(score_raw, (int, float)):
            raise RerankError("Reranker relevance_score must be a number")
        score = float(score_raw)
        if not math.isfinite(score):
            raise RerankError("Reranker relevance_score must be finite")
        ordered.append((index, score))
    ordered.sort(key=lambda pair: (-pair[1], pair[0]))
    return ordered[: max(1, int(top_n))]


def _wiki_context_evidence(chunk: SourceChunkRecord, channel: str) -> Evidence | None:
    """A non-substantive pointer to compiled Wiki context.

    The compiled Wiki text is kept only as retrieval context (never in the
    ``excerpt`` field, which is reserved for original source text).  Generated
    source-page metadata is not echoed as context text at all; source-page
    context resolves to raw source chunks instead.
    """
    text = (chunk.text or "").strip()
    page_id = chunk.wiki_page or chunk.metadata.get("page_id")
    page_type = str(chunk.metadata.get("page_type") or "").strip().lower()
    is_source_page = page_type == "source" or (
        not page_type and bool(page_id) and str(page_id).startswith("sources/")
    )
    context_text = "" if is_source_page else text[:4000]
    if not context_text and not page_id:
        return None
    return Evidence(
        source_id=None,
        source_title=chunk.source_title or chunk.regulation_name,
        excerpt=None,
        location={},
        wiki_page=page_id,
        chunk_id=None,
        validity=chunk.validity,
        retrieval_channel=channel,
        score=chunk.score,
        metadata={
            "wiki_context_only": True,
            "wiki_chunk_id": chunk.chunk_id,
            "wiki_context_page": page_id,
            "page_type": chunk.metadata.get("page_type"),
            **({"wiki_context_text": context_text} if context_text else {}),
        },
    )


def _evidence_from_graph_fact(
    fact: GraphFact,
    resolver: "_SourceEvidenceResolver | None" = None,
) -> list[Evidence]:
    evidence: list[Evidence] = []
    statement = f"{fact.subject} --{fact.relation}--> {fact.object}"
    if fact.evidence:
        for ev in fact.evidence:
            copy = ev.model_copy(deep=True)
            if not copy.excerpt:
                # The graph triple is retrieval context, never an original excerpt.
                copy.metadata.setdefault("graph_fact_statement", statement)
            if not copy.retrieval_channel:
                copy.retrieval_channel = "graph"
            if not copy.provision_number and fact.metadata.get("provision_number"):
                copy.provision_number = str(fact.metadata["provision_number"])
            if not copy.official_url and fact.metadata.get("official_url"):
                copy.official_url = str(fact.metadata["official_url"])
            if resolver is not None:
                copy = resolver.resolve_graph_evidence(copy, statement=statement)
            evidence.append(copy)
    else:
        copy = Evidence(
            source_id=str(fact.metadata.get("source_id") or "") or None,
            source_title=str(fact.metadata.get("source_title") or "") or None,
            regulation_name=str(fact.metadata.get("regulation_name") or "") or None,
            provision_number=str(fact.metadata.get("provision_number") or "") or None,
            official_url=str(fact.metadata.get("official_url") or "") or None,
            excerpt=None,
            location=dict(fact.metadata.get("location") or {}),
            validity=None,
            retrieval_channel="graph",
            metadata={"graph_fact": statement, **fact.metadata},
        )
        if resolver is not None:
            copy = resolver.resolve_graph_evidence(copy, statement=statement)
        evidence.append(copy)
    return evidence


def _evidence_key(ev: Evidence) -> str:
    excerpt = (ev.excerpt or "").strip()
    digest = hashlib.sha1(excerpt.encode("utf-8")).hexdigest()[:12] if excerpt else ""
    return "|".join(
        [
            str(ev.source_id or ""),
            str(ev.provision_number or ""),
            str(ev.chunk_id or ""),
            str(ev.wiki_page or ""),
            digest,
        ]
    )


def _enrich_evidence_from_sources(
    evidence: list[Evidence], adapter: SharedBackendAdapter
) -> list[Evidence]:
    """Fill missing citation fields (title, URL, validity) from the source registry."""
    cache: dict[str, dict[str, Any] | None] = {}
    for ev in evidence:
        if not ev.source_id:
            continue
        if ev.source_id not in cache:
            try:
                cache[ev.source_id] = adapter.get_source(ev.source_id)
            except Exception:
                cache[ev.source_id] = None
        source = cache[ev.source_id]
        if not source:
            continue
        title = _first(
            source.get("title"),
            source.get("regulation_name"),
            source.get("source_title"),
        )
        if title:
            if not ev.regulation_name:
                ev.regulation_name = str(title)
            if not ev.source_title:
                ev.source_title = str(title)
        if not ev.official_url:
            url = _first(source.get("official_url"), source.get("url"))
            if url:
                ev.official_url = str(url)
        if ev.validity is None:
            source_validity = normalize_validity(source)
            if source_validity and (
                source_validity.status
                or source_validity.effective_from
                or source_validity.effective_to
            ):
                ev.validity = source_validity
        if source.get("issuing_authority") and not ev.metadata.get("issuing_authority"):
            ev.metadata["issuing_authority"] = source["issuing_authority"]
        if source.get("jurisdiction") and not ev.metadata.get("jurisdiction"):
            ev.metadata["jurisdiction"] = source["jurisdiction"]
    return evidence


def _claim_key(claim: WikiClaim) -> str:
    return claim.claim_id or hashlib.sha1(claim.text.encode("utf-8")).hexdigest()[:12]


def _claim_validity(claim: WikiClaim) -> ValidityInfo | None:
    if claim.validity is not None:
        return claim.validity
    for ev in claim.evidence:
        if ev.validity is not None:
            return ev.validity
    return None


def _is_active(validity: ValidityInfo | None, *, include_superseded: bool) -> bool:
    if validity is None:
        return True
    if validity.determination == "not_in_force":
        return include_superseded
    return True


def _assign_evidence_ids(evidence: list[Evidence]) -> list[Evidence]:
    result: list[Evidence] = []
    for idx, ev in enumerate(evidence, start=1):
        copy = ev.model_copy(deep=True)
        copy.evidence_id = f"E{idx}"
        result.append(copy)
    return result


def _dedupe_evidence(evidence: list[Evidence]) -> list[Evidence]:
    dedup: list[Evidence] = []
    seen: dict[str, Evidence] = {}
    for ev in evidence:
        key = _evidence_key(ev)
        if key not in seen:
            seen[key] = ev
            dedup.append(ev)
            continue
        existing = seen[key]
        # Preserve the compiled Wiki claim conclusion when the same original
        # source chunk was seen first through another channel.
        for meta_key in ("wiki_claim_text", "claim_id"):
            if ev.metadata.get(meta_key) and not existing.metadata.get(meta_key):
                existing.metadata[meta_key] = ev.metadata[meta_key]
    return dedup


def _filter_evidence_validity(
    evidence: list[Evidence], plan: QueryPlan
) -> tuple[list[Evidence], list[dict[str, Any]], list[str]]:
    active_evidence: list[Evidence] = []
    filtered: list[dict[str, Any]] = []
    unknown_ids: list[str] = []
    for ev in evidence:
        if ev.validity is not None:
            resolved = ev.validity.determine(plan.query_date, historical=plan.historical)
            ev.validity = resolved
            if resolved.determination == "not_in_force" and not plan.include_superseded:
                filtered.append(
                    {
                        "channel": ev.retrieval_channel,
                        "source_id": ev.source_id,
                        "provision_number": ev.provision_number,
                        "reason": "not in force for query date",
                        "validity_note": resolved.note,
                    }
                )
                continue
            if resolved.determination == "unknown":
                unknown_ids.append(ev.evidence_id or "")
                active_evidence.append(ev)
            elif resolved.determination == "not_in_force" and plan.include_superseded:
                # Kept only for version comparison; labelled explicitly.
                ev.metadata["superseded_context"] = True
                active_evidence.append(ev)
            else:
                active_evidence.append(ev)
        else:
            ev.validity = ValidityInfo(
                as_of=plan.query_date,
                determination="unknown",
                note="no validity metadata was available for this evidence",
            )
            active_evidence.append(ev)
            unknown_ids.append(ev.evidence_id or "")
    return active_evidence, filtered, unknown_ids


def _relevance_tokens(text: str) -> set[str]:
    """Lowercase alphanumeric tokens plus CJK bigrams (mirrors scoring.tokenize)."""
    tokens: set[str] = set()
    for match in _RELEVANCE_TOKEN_RE.finditer(text or ""):
        piece = match.group(0)
        if re.match(r"^[\u4e00-\u9fff]+$", piece):
            if len(piece) == 1:
                tokens.add(piece)
            else:
                tokens.update(piece[i : i + 2] for i in range(len(piece) - 1))
        else:
            tokens.add(piece.lower())
    return tokens


def _norm_title_key(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or ""))
    return _TITLE_STRIP_RE.sub("", text).lower()


def _title_aliases_for(value: Any) -> set[str]:
    full = _norm_title_key(value)
    if not full:
        return set()
    aliases = {full}
    if full.startswith("中华人民共和国"):
        rest = full[len("中华人民共和国") :]
        if len(rest) >= 3:
            aliases.add(rest)
    province = re.match(r"^([\u4e00-\u9fff]{2,8}?(?:省|自治区|市))(.+)$", full)
    if province:
        rest = province.group(2)
        if len(rest) >= 4:
            aliases.add(rest)
    return aliases


def _evidence_title_values(ev: Evidence) -> list[str]:
    return [
        str(value)
        for value in (ev.regulation_name, ev.source_title, ev.metadata.get("regulation_name"))
        if value
    ]


def _evidence_matches_title_aliases(ev: Evidence, aliases: set[str]) -> bool:
    if not aliases:
        return False
    return any(_norm_title_key(value) in aliases for value in _evidence_title_values(ev))


def _page_matches_query(query_tokens: set[str], page: WikiPageRecord) -> bool:
    """Accept a concept/procedure page only when it shares enough terms with the question."""
    if not query_tokens:
        return True
    parts = [page.title or "", str(page.frontmatter.get("summary") or "")]
    parts.extend(getattr(claim, "text", "") or "" for claim in page.claims)
    page_tokens = _relevance_tokens(" ".join(part for part in parts if part))
    return len(query_tokens & page_tokens) >= 2


def _mentioned_source_ids(question: str, sources: list[dict[str, Any]]) -> set[str]:
    """Source ids whose known title/alias is explicitly mentioned in the question."""
    if not question or not sources:
        return set()
    compact = _TITLE_STRIP_RE.sub(
        "", unicodedata.normalize("NFKC", str(question))
    ).lower()
    if not compact:
        return set()
    matched: set[str] = set()
    for source in sources:
        if not isinstance(source, dict):
            continue
        sid = str(source.get("id") or source.get("source_id") or "")
        if not sid:
            continue
        aliases: set[str] = set()
        for key in ("title", "regulation_name", "source_title", "regulation_title"):
            value = source.get(key)
            if value:
                aliases |= _title_aliases_for(value)
        if any(len(alias) >= 3 and alias in compact for alias in aliases):
            matched.add(sid)
    return matched


def _evidence_rank_tuple(
    ev: Evidence,
    index: int,
    *,
    query_tokens: set[str],
    title_aliases: set[str],
    provision_keys: set[str],
    matches_requirement: bool,
) -> tuple[Any, ...]:
    text_parts = [
        ev.excerpt,
        ev.metadata.get("wiki_claim_text"),
        ev.metadata.get("wiki_context_text"),
        ev.metadata.get("graph_fact_statement"),
        ev.provision_number,
        ev.regulation_name,
        ev.source_title,
    ]
    ev_tokens = _relevance_tokens(" ".join(str(part) for part in text_parts if part))
    overlap = len(query_tokens & ev_tokens)
    ratio = overlap / len(query_tokens) if query_tokens else 0.0
    title_match = (
        1 if title_aliases and _evidence_matches_title_aliases(ev, title_aliases) else 0
    )
    location = ev.location if isinstance(ev.location, dict) else {}
    provision_key = canonical_provision_number(
        ev.provision_number or location.get("provision_number")
    )
    provision_match = 1 if provision_key and provision_key in provision_keys else 0
    rerank_raw = ev.metadata.get("rerank_score")
    rerank_val = (
        float(rerank_raw)
        if isinstance(rerank_raw, (int, float)) and not isinstance(rerank_raw, bool)
        else None
    )
    retrieval_score = (
        float(ev.score)
        if isinstance(ev.score, (int, float)) and not isinstance(ev.score, bool)
        else 0.0
    )
    substantive = 1 if ev.is_substantive() else 0
    return (
        substantive,
        1 if matches_requirement else 0,
        title_match,
        provision_match,
        round(ratio, 6),
        overlap,
        1 if rerank_val is not None else 0,
        rerank_val if rerank_val is not None else retrieval_score,
        -index,
    )


def _selected_entry(ev: Evidence, reason: str, overlap: int) -> dict[str, Any]:
    return {
        "evidence_id": None,
        "source_id": ev.source_id,
        "regulation_name": ev.regulation_name or ev.source_title,
        "provision_number": ev.provision_number,
        "retrieval_channel": ev.retrieval_channel,
        "chunk_id": ev.chunk_id,
        "selection_reason": reason,
        "substantive": ev.is_substantive(),
        "lexical_overlap": overlap,
    }


def _select_prompt_evidence(
    evidence: list[Evidence],
    *,
    plan: QueryPlan,
    config: RetrievalConfig,
    top_k: int,
    requirements: list[RequiredProvision],
    conflicts: list[ConflictInfo],
    source_catalog: list[dict[str, Any]],
) -> tuple[list[Evidence], dict[str, Any]]:
    """Bound the evidence passed to the generation model.

    The prompt budget is derived from configured ``top_k``/``min_evidence`` and
    expanded when required for explicit query coverage, conflict evidence,
    named regulations or multi-source comparison groups.  Selection never
    invents support: it only reorders/limits already filtered, validity-checked
    traceable candidates.  Non-substantive context items rank after substantive
    evidence and are dropped first when over budget.
    """
    candidates = list(evidence)
    candidate_count = len(candidates)
    top_k_value = max(1, int(top_k))
    min_evidence = max(0, int(config.min_evidence or 0))
    query_tokens = _relevance_tokens(plan.question)
    named_title_aliases: set[str] = set()
    for title in plan.regulation_titles:
        named_title_aliases |= _title_aliases_for(title)
    provision_keys = {
        key
        for key in (canonical_provision_number(number) for number in plan.provision_numbers)
        if key
    }
    mentioned_source_ids = _mentioned_source_ids(plan.question, source_catalog)

    req_matches: list[list[int]] = []
    for ev in candidates:
        req_matches.append(
            [
                r_idx
                for r_idx, requirement in enumerate(requirements)
                if evidence_matches_requirement(ev, requirement)[0]
            ]
        )
    rank_tuples = [
        _evidence_rank_tuple(
            ev,
            idx,
            query_tokens=query_tokens,
            title_aliases=named_title_aliases,
            provision_keys=provision_keys,
            matches_requirement=bool(req_matches[idx]),
        )
        for idx, ev in enumerate(candidates)
    ]
    overlap_by_index = [int(rank[5]) for rank in rank_tuples]
    ranked_indices = sorted(
        range(candidate_count), key=lambda idx: rank_tuples[idx], reverse=True
    )

    # -- required coverage / diversity groups -----------------------------
    requirement_groups: list[tuple[dict[str, Any], list[int]]] = []
    for r_idx, requirement in enumerate(requirements):
        matching = [i for i in ranked_indices if r_idx in req_matches[i]]
        if not matching:
            continue
        substantive = [i for i in matching if candidates[i].is_substantive()]
        requirement_groups.append(
            (requirement_trace_record(requirement), substantive or matching)
        )

    title_groups: list[tuple[str, set[str], list[int]]] = []
    for title in plan.regulation_titles:
        aliases = _title_aliases_for(title)
        matching = [
            i
            for i in ranked_indices
            if _evidence_matches_title_aliases(candidates[i], aliases)
        ]
        if matching:
            title_groups.append((title, aliases, matching))

    source_groups: list[tuple[str, list[int]]] = []
    for sid in sorted(mentioned_source_ids):
        matching = [
            i for i in ranked_indices if str(candidates[i].source_id or "") == sid
        ]
        if matching:
            source_groups.append((sid, matching))

    version_mode = (
        plan.requires_version_comparison or plan.intent == "version_comparison"
    )
    version_groups: list[tuple[str, list[int]]] = []
    if version_mode:
        superseded = [
            i for i in ranked_indices if candidates[i].metadata.get("superseded_context")
        ]
        current = [
            i
            for i in ranked_indices
            if not candidates[i].metadata.get("superseded_context")
        ]
        if superseded:
            version_groups.append(("superseded_context", superseded))
        if current:
            version_groups.append(("current_or_in_force", current))

    conflict_key_set = {
        _evidence_key(ev) for conflict in conflicts for ev in conflict.evidence
    }
    conflict_candidates = [
        i
        for i in range(candidate_count)
        if conflict_key_set and _evidence_key(candidates[i]) in conflict_key_set
    ]

    comparison_like = (
        bool(COMPARISON_PATTERNS.search(plan.question))
        or version_mode
        or len(plan.regulation_titles) >= 2
        or len(mentioned_source_ids) >= 2
        or len(requirements) > 1
    )
    diversity_kind: str | None = None
    diversity_groups: list[tuple[str, list[int]]] = []
    if plan.is_case:
        diversity_kind = "case_channel_page"
        grouped: dict[str, list[int]] = {}
        for i in ranked_indices:
            ev = candidates[i]
            key = "|".join(
                [
                    str(ev.retrieval_channel or ""),
                    str(ev.wiki_page or ev.source_id or ev.regulation_name or ""),
                ]
            )
            grouped.setdefault(key, []).append(i)
        diversity_groups = [(f"page:{key}", items) for key, items in grouped.items()]
    elif comparison_like:
        if source_groups:
            diversity_kind = "mentioned_sources"
            diversity_groups = [
                (f"source:{sid}", items) for sid, items in source_groups
            ]
        elif title_groups:
            diversity_kind = "mentioned_titles"
            diversity_groups = [
                (f"title:{title}", items) for title, _aliases, items in title_groups
            ]
        elif version_groups:
            diversity_kind = "version_status"
            diversity_groups = [
                (f"version:{name}", items) for name, items in version_groups
            ]
        else:
            diversity_kind = "source_round_robin"
            grouped = {}
            for i in ranked_indices:
                ev = candidates[i]
                sid = str(
                    ev.source_id
                    or ev.regulation_name
                    or ev.source_title
                    or "unknown"
                )
                grouped.setdefault(sid, []).append(i)
            diversity_groups = [
                (f"source:{sid}", items) for sid, items in grouped.items()
            ]

    explicit_diversity = diversity_kind in {
        "mentioned_sources",
        "mentioned_titles",
        "version_status",
    }
    coverage_floor = max(
        len(requirement_groups),
        len(title_groups),
        len(source_groups),
        len(version_groups),
    )
    if explicit_diversity:
        coverage_floor = max(coverage_floor, len(diversity_groups))
    elif diversity_groups:
        coverage_floor = max(coverage_floor, min(len(diversity_groups), top_k_value))
    budget = max(
        top_k_value, min_evidence, coverage_floor, len(conflict_candidates)
    )

    preserved = {
        "conflict_evidence_candidates": len(conflict_candidates),
        "query_requirement_groups": len(requirement_groups),
        "named_regulation_groups": len(title_groups),
        "mentioned_source_groups": len(source_groups),
        "version_groups": len(version_groups),
        "diversity_kind": diversity_kind,
        "diversity_groups": len(diversity_groups),
        "diversity_required": bool(diversity_kind),
    }
    initial_budget = budget
    base_record: dict[str, Any] = {
        "budget_formula": (
            "max(top_k, min_evidence, coverage_floor, conflict_evidence_count)"
        ),
        "ranking": (
            "substantive > requirement > named_regulation > named_provision > "
            "lexical_overlap > retrieval_score > original_order"
        ),
        "top_k": top_k_value,
        "min_evidence": min_evidence,
        "budget": budget,
        "coverage_floor": coverage_floor,
        "candidate_count": candidate_count,
        "preserved": preserved,
    }

    if candidate_count <= budget:
        selected_entries = [
            _selected_entry(ev, "within_budget", overlap_by_index[idx])
            for idx, ev in enumerate(candidates)
        ]
        record = {
            **base_record,
            "rule": "within_budget_no_trim",
            "selected_count": candidate_count,
            "trimmed_count": 0,
            "prompt_evidence_count": candidate_count,
            "trimmed_by_channel": {},
            "trimmed_by_source": {},
            "selected": selected_entries,
        }
        return candidates, record

    selected_indices: list[int] = []
    selected_reasons: dict[int, str] = {}

    def _add(idx: int, reason: str) -> None:
        if idx in selected_reasons:
            return
        selected_reasons[idx] = reason
        selected_indices.append(idx)

    # 1. Conflict evidence is required so competing positions stay visible.
    for idx in conflict_candidates:
        _add(idx, "conflict_evidence")

    # 2. Explicit (regulation, provision) query coverage requirements.
    for _record, pool in requirement_groups:
        if any(idx in selected_reasons for idx in pool):
            continue
        for idx in pool:
            if idx not in selected_reasons:
                _add(idx, "required_coverage")
                break

    # 3. Explicitly named regulations / mentioned sources.
    for _title, aliases, pool in title_groups:
        if any(
            _evidence_matches_title_aliases(candidates[i], aliases)
            for i in selected_indices
        ):
            continue
        for idx in pool:
            if idx not in selected_reasons:
                _add(idx, "named_regulation")
                break
    for sid, pool in source_groups:
        if any(str(candidates[i].source_id or "") == sid for i in selected_indices):
            continue
        for idx in pool:
            if idx not in selected_reasons:
                _add(idx, "mentioned_source")
                break

    # 4. Version comparison keeps both superseded and current evidence.
    for name, pool in version_groups:
        want_superseded = name == "superseded_context"
        if any(
            bool(candidates[i].metadata.get("superseded_context")) == want_superseded
            for i in selected_indices
        ):
            continue
        for idx in pool:
            if idx not in selected_reasons:
                _add(idx, "version_comparison")
                break

    # 5. Explicit diversity groups (mentioned sources/titles/version status).
    if explicit_diversity:
        for _key, pool in diversity_groups:
            if any(idx in selected_reasons for idx in pool):
                continue
            for idx in pool:
                if idx not in selected_reasons:
                    _add(idx, "diversity")
                    break

    # Mandatory evidence is never dropped; expand the budget if needed.
    if len(selected_indices) > budget:
        budget = len(selected_indices)
        base_record["budget"] = budget
    base_record["budget_expanded_for_mandatory"] = budget > initial_budget

    # 6. Capped diversity round-robin (case / generic comparison queries).
    if not explicit_diversity and diversity_groups:
        for _key, pool in diversity_groups:
            if any(idx in selected_reasons for idx in pool):
                continue
            if len(selected_indices) >= budget:
                break
            for idx in pool:
                if idx not in selected_reasons:
                    _add(idx, "diversity")
                    break

    # 7. Fill remaining budget by relevance rank.
    for idx in ranked_indices:
        if len(selected_indices) >= budget:
            break
        if idx in selected_reasons:
            continue
        _add(idx, "relevance_fill")

    selected_evidence = [candidates[idx] for idx in selected_indices]
    selected_set = set(selected_indices)
    trimmed_by_channel: dict[str, int] = {}
    trimmed_by_source: dict[str, int] = {}
    for idx, ev in enumerate(candidates):
        if idx in selected_set:
            continue
        channel = str(ev.retrieval_channel or "unknown")
        trimmed_by_channel[channel] = trimmed_by_channel.get(channel, 0) + 1
        source_key = str(ev.source_id or ev.regulation_name or "unknown")
        trimmed_by_source[source_key] = trimmed_by_source.get(source_key, 0) + 1
    selected_entries = [
        _selected_entry(
            candidates[idx], selected_reasons[idx], overlap_by_index[idx]
        )
        for idx in selected_indices
    ]
    record = {
        **base_record,
        "rule": "top_k_budget_with_required_coverage_and_diversity",
        "selected_count": len(selected_evidence),
        "trimmed_count": candidate_count - len(selected_evidence),
        "prompt_evidence_count": len(selected_evidence),
        "trimmed_by_channel": trimmed_by_channel,
        "trimmed_by_source": trimmed_by_source,
        "selected": selected_entries,
    }
    return selected_evidence, record


class WikiRetriever:
    """Implements Wiki-as-SSOT retrieval: concept pages, graph, hybrid fallback."""

    def __init__(
        self,
        backend: Any,
        config: RetrievalConfig | None = None,
        *,
        reranker: Reranker | None = None,
        rerank_config: RerankConfig | None = None,
    ) -> None:
        self.backend = backend if isinstance(backend, SharedBackendAdapter) else SharedBackendAdapter(backend)
        self.config = config or RetrievalConfig()
        self.rerank_config = rerank_config or RerankConfig()
        if not self.rerank_config.enabled:
            # Default off: an injected reranker is ignored unless explicitly enabled.
            self.reranker: Reranker | None = None
        elif reranker is not None:
            self.reranker = reranker
        else:
            self.reranker = build_reranker(self.rerank_config)

    # -- channel implementations -----------------------------------------
    def _concept_pages(
        self,
        plan: QueryPlan,
        top_k: int,
        resolver: "_SourceEvidenceResolver | None" = None,
    ) -> tuple[list[WikiPageRecord], list[Evidence], list[WikiClaim]]:
        page_types = ["concept", "procedure"] if not plan.is_case else ["procedure", "concept", "scenario"]
        pages = self.backend.search_wiki_pages(
            plan.question, page_types=page_types, top_k=top_k
        )
        query_tokens = _relevance_tokens(plan.question)
        pages = [
            p
            for p in pages
            if p.page_type in page_types
            and (p.score is None or p.score >= self.config.wiki_score_threshold)
            and _page_matches_query(query_tokens, p)
        ]
        evidence: list[Evidence] = []
        claims: list[WikiClaim] = []
        for page in pages:
            for claim in page.claims:
                claims.append(claim)
                evidence.extend(_evidence_from_claim(claim, page, resolver=resolver))
        return pages, evidence, claims

    def _provision_lookup(
        self,
        plan: QueryPlan,
        resolver: "_SourceEvidenceResolver | None" = None,
        anchor: QueryAnchor | None = None,
        requirements: list[RequiredProvision] | None = None,
    ) -> tuple[list[Evidence], list[WikiClaim], list[GraphFact]]:
        evidence: list[Evidence] = []
        claims: list[WikiClaim] = []
        facts: list[GraphFact] = []
        regulation = (
            plan.regulation_titles[0]
            if plan.regulation_titles
            else (anchor.label if anchor is not None else None)
        )
        lookup_pairs: list[tuple[str, str | None]] = []
        if requirements:
            # Explicit multi-regulation queries keep their pairings: each
            # provision is looked up only under its paired regulation instead
            # of combining every regulation with every provision.
            seen_pairs: set[tuple[str, str]] = set()
            for requirement in requirements:
                pair = (requirement.provision_label, requirement.regulation_label)
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    lookup_pairs.append(pair)
        else:
            lookup_pairs = [(number, regulation) for number in plan.provision_numbers]
        if self.backend.supports_provision_lookup():
            for number, lookup_regulation in lookup_pairs:
                chunks = self.backend.lookup_provision(number, regulation=lookup_regulation)
                for chunk in chunks:
                    # Lookup may append compiled Wiki chunks after raw source
                    # chunks; Wiki text is retrieval context, never evidence.
                    if str(chunk.metadata.get("channel") or "").lower() == "wiki":
                        continue
                    evidence.append(_evidence_from_chunk(chunk, "provision_lookup"))
        elif self.backend.supports_graph():
            for number, lookup_regulation in lookup_pairs:
                result = self.backend.graph_query(
                    GraphQuery(
                        query_type="provision_lookup",
                        entity=number,
                        entity_type="Provision",
                        filters={"regulation": lookup_regulation} if lookup_regulation else {},
                        limit=self.config.top_k,
                    )
                )
                facts.extend(result.facts)
                for fact in result.facts:
                    evidence.extend(_evidence_from_graph_fact(fact, resolver=resolver))
                for path in result.paths:
                    facts.extend(path.facts)
                    for fact in path.facts:
                        evidence.extend(_evidence_from_graph_fact(fact, resolver=resolver))
        return evidence, claims, facts

    def _graph(
        self,
        plan: QueryPlan,
        seed_pages: list[WikiPageRecord],
        resolver: "_SourceEvidenceResolver | None" = None,
        query_tokens: set[str] | None = None,
    ) -> tuple[list[GraphFact], list[Evidence]]:
        if not self.backend.supports_graph():
            return [], []
        entities: list[tuple[str, str | None]] = []
        for title in plan.regulation_titles:
            entities.append((title, "Regulation"))
        for number in plan.provision_numbers:
            entities.append((number, "Provision"))
        for page in seed_pages:
            entities.append((page.title, page.page_type))
            if page.page_id and page.page_id != page.title:
                entities.append((page.page_id, page.page_type))
        if not entities:
            entities.append((plan.question, None))
        # Deduplicate preserving order.
        seen: set[tuple[str, str | None]] = set()
        unique_entities = []
        for entity in entities:
            if entity[0] and entity not in seen:
                seen.add(entity)
                unique_entities.append(entity)
        facts: list[GraphFact] = []
        evidence: list[Evidence] = []
        hops = max(1, plan_graph_hops(self.config, plan))
        for entity, entity_type in unique_entities[:4]:
            query_type: Literal["relations", "multi_hop", "entity"] = (
                "multi_hop" if plan.intent in {"relation_multi_hop", "fictional_case"} or hops > 1 else "relations"
            )
            if plan.is_case and entity_type in {"procedure", "scenario"}:
                query_type = "multi_hop"
            result = self.backend.graph_query(
                GraphQuery(
                    query_type=query_type,
                    entity=entity,
                    entity_type=entity_type,
                    hops=hops,
                    filters=(
                        {"query_date": plan.query_date.isoformat()}
                        if plan.historical
                        else {}
                    ),
                    limit=self.config.top_k * 3,
                )
            )
            entity_facts: list[GraphFact] = list(result.facts)
            for path in result.paths:
                entity_facts.extend(path.facts)
            facts.extend(entity_facts)
            for fact in entity_facts:
                evidence.extend(_evidence_from_graph_fact(fact, resolver=resolver))
        # Deduplicate facts by triple.
        dedup_facts: list[GraphFact] = []
        seen_facts: set[tuple[str, str, str]] = set()
        for fact in facts:
            key = (fact.subject, fact.relation, fact.object)
            if key not in seen_facts:
                seen_facts.add(key)
                dedup_facts.append(fact)
        # Deduplicate evidence again after dedup facts.
        dedup_evidence: list[Evidence] = []
        seen_ev: set[str] = set()
        for ev in evidence:
            key = _evidence_key(ev)
            if key not in seen_ev:
                seen_ev.add(key)
                dedup_evidence.append(ev)
        if query_tokens and not plan.regulation_titles and not plan.provision_numbers:
            # Without a named regulation/provision, graph traversal is only
            # supplementary: drop facts whose evidence text shares no
            # meaningful terms with the question so wrong seed pages cannot
            # crowd out hybrid evidence.  The graph triple statement itself is
            # not counted (it always repeats the seed entity).
            dedup_evidence = [
                ev
                for ev in dedup_evidence
                if len(
                    query_tokens
                    & _relevance_tokens(
                        " ".join(
                            str(part)
                            for part in (
                                ev.regulation_name,
                                ev.source_title,
                                ev.provision_number,
                                ev.excerpt,
                            )
                            if part
                        )
                    )
                )
                >= 2
            ]
        return dedup_facts, dedup_evidence

    def _hybrid(
        self,
        plan: QueryPlan,
        top_k: int,
        resolver: "_SourceEvidenceResolver | None" = None,
        trace: RetrievalTrace | None = None,
    ) -> tuple[list[Evidence], list[SourceChunkRecord]]:
        wiki_chunks = self.backend.search_wiki_chunks(plan.question, top_k=top_k)
        source_chunks = self.backend.search_source_chunks(
            plan.question, top_k=top_k, filters=None
        )
        # Reciprocal rank fusion across the two channels.
        scores: dict[str, float] = {}
        chunk_map: dict[str, tuple[SourceChunkRecord, str]] = {}
        for channel, chunks in (("wiki_hybrid", wiki_chunks), ("source_hybrid", source_chunks)):
            for rank, chunk in enumerate(chunks, start=1):
                key = f"{channel}:{chunk.chunk_id}"
                scores[key] = scores.get(key, 0.0) + 1.0 / (60 + rank)
                chunk_map[key] = (chunk, channel)
        fused_ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        rerank_meta_by_key: dict[str, dict[str, Any]] = {}
        rerank_provider: str | None = None
        rerank_model: str | None = None
        if self.reranker is None:
            ranked = fused_ranked[:top_k]
        else:
            ranked = self._rerank_hybrid_candidates(
                plan, top_k, fused_ranked, chunk_map, trace
            )
            rerank_info = self.reranker.info or {}
            rerank_provider = str(
                rerank_info.get("provider")
                or normalize_rerank_provider(self.rerank_config.provider)
            )
            rerank_model = str(rerank_info.get("model") or self.rerank_config.model or "")
            rerank_record = (
                trace.retrieval_params.get("rerank") if trace is not None else None
            )
            if isinstance(rerank_record, dict):
                for entry in rerank_record.get("scores") or []:
                    key = f"{entry.get('channel')}:{entry.get('chunk_id')}"
                    rerank_meta_by_key[key] = entry
        evidence: list[Evidence] = []
        selected_chunks: list[SourceChunkRecord] = []
        pending_extra: list[Evidence] = []
        pending_context: list[Evidence] = []
        for key, fused_score in ranked:
            chunk, channel = chunk_map[key]
            selected_chunks.append(chunk)
            rerank_meta = rerank_meta_by_key.get(key)
            if channel == "wiki_hybrid":
                # Wiki chunks are retrieval context only.  They never become
                # source excerpts themselves; resolve them to raw source chunks
                # or validated claim evidence.
                if resolver is not None:
                    resolved, _page = resolver.resolve_wiki_chunk(chunk, channel)
                else:
                    resolved = []
                if resolved:
                    first, rest = resolved[0], resolved[1:]
                    for ev in (first,):
                        _apply_fused_score(ev, fused_score)
                        _apply_rerank_metadata(
                            ev, rerank_meta, provider=rerank_provider, model=rerank_model
                        )
                        evidence.append(ev)
                    for ev in rest:
                        _apply_fused_score(ev, fused_score)
                        _apply_rerank_metadata(
                            ev, rerank_meta, provider=rerank_provider, model=rerank_model
                        )
                        pending_extra.append(ev)
                context = _wiki_context_evidence(chunk, channel)
                if context is not None:
                    _apply_fused_score(context, fused_score)
                    _apply_rerank_metadata(
                        context, rerank_meta, provider=rerank_provider, model=rerank_model
                    )
                    pending_context.append(context)
                continue
            ev = _evidence_from_chunk(chunk, channel)
            _apply_fused_score(ev, fused_score)
            _apply_rerank_metadata(
                ev, rerank_meta, provider=rerank_provider, model=rerank_model
            )
            evidence.append(ev)
        evidence.extend(pending_extra)
        # Non-substantive Wiki context items stay in the prompt after the
        # traceable source evidence so they can inform the model without ever
        # masquerading as original source text.
        evidence.extend(pending_context)
        return evidence, selected_chunks

    def _rerank_hybrid_candidates(
        self,
        plan: QueryPlan,
        top_k: int,
        fused_ranked: list[tuple[str, float]],
        chunk_map: dict[str, tuple[SourceChunkRecord, str]],
        trace: RetrievalTrace | None,
    ) -> list[tuple[str, float]]:
        """Rerank fused wiki/hybrid candidates; fail closed on rerank errors."""
        assert self.reranker is not None
        info = self.reranker.info or {}
        provider = str(
            info.get("provider") or normalize_rerank_provider(self.rerank_config.provider)
        )
        model = str(info.get("model") or self.rerank_config.model or "")
        configured_top_n = self.rerank_config.top_n
        requested_top_n = int(configured_top_n) if configured_top_n else max(1, int(top_k))
        effective_top_n = (
            min(requested_top_n, len(fused_ranked)) if fused_ranked else 0
        )
        record: dict[str, Any] = {
            "enabled": True,
            "stage": "wiki_hybrid",
            "provider": provider,
            "model": model,
            "top_n": effective_top_n,
            "candidate_count": len(fused_ranked),
            "failure_mode": str(self.rerank_config.failure_mode or "").strip().lower(),
        }
        if not fused_ranked:
            record.update(
                {
                    "applied": False,
                    "status": "empty_candidates",
                    "returned_count": 0,
                    "scores": [],
                }
            )
            if trace is not None:
                trace.retrieval_params["rerank"] = record
            return []

        def _fail(message: str, exc: RerankError) -> None:
            record.update(
                {
                    "applied": False,
                    "status": "error",
                    "error": message,
                    "returned_count": 0,
                    "scores": [],
                }
            )
            if trace is not None:
                trace.retrieval_params["rerank"] = record
            setattr(exc, "retrieval_trace", trace)
            raise exc

        documents = [chunk_map[key][0].text or "" for key, _ in fused_ranked]
        try:
            items = self.reranker.rerank(
                plan.question, documents, top_n=effective_top_n
            )
            ordered = _normalize_rerank_items(items, len(fused_ranked), effective_top_n)
        except RerankError as exc:
            message = str(exc)
            if self.rerank_config.api_key:
                message = message.replace(self.rerank_config.api_key, "***")
            _fail(message, RerankError(message))
            raise  # pragma: no cover - _fail always raises

        scores_payload: list[dict[str, Any]] = []
        reranked: list[tuple[str, float]] = []
        for reranked_rank, (candidate_index, relevance_score) in enumerate(
            ordered, start=1
        ):
            key, fused_score = fused_ranked[candidate_index]
            chunk, channel = chunk_map[key]
            reranked.append((key, fused_score))
            scores_payload.append(
                {
                    "candidate_index": candidate_index,
                    "original_rank": candidate_index + 1,
                    "reranked_rank": reranked_rank,
                    "relevance_score": relevance_score,
                    "chunk_id": chunk.chunk_id,
                    "source_id": chunk.source_id,
                    "channel": channel,
                }
            )
        record.update(
            {
                "applied": True,
                "status": "ok",
                "returned_count": len(reranked),
                "scores": scores_payload,
            }
        )
        if trace is not None:
            trace.retrieval_params["rerank"] = record
        return reranked

    # -- main entry ------------------------------------------------------
    def retrieve(self, request: QueryRequest, *, today: date | None = None) -> RetrievalBundle:
        plan = plan_query(request, today=today)
        trace = RetrievalTrace(query_plan=plan.as_dict(), retrieval_params=self.config.describe())
        evidence: list[Evidence] = []
        claims: list[WikiClaim] = []
        pages: list[WikiPageRecord] = []
        graph_facts: list[GraphFact] = []
        channels_used: list[str] = []

        top_k = max(1, request.options.top_k or self.config.top_k)
        resolver = _SourceEvidenceResolver(
            self.backend, plan=plan, config=self.config, top_k=top_k
        )
        try:
            source_catalog = self.backend.list_sources()
        except Exception:
            source_catalog = []
        anchor = build_query_anchor(
            plan.question,
            plan.provision_numbers,
            regulation_titles=plan.regulation_titles,
            sources=source_catalog,
            historical=plan.historical,
        )
        requirements = build_query_requirements(
            plan.question,
            plan.provision_numbers,
            regulation_titles=plan.regulation_titles,
            sources=source_catalog,
            historical=plan.historical,
        )
        if requirements:
            trace.retrieval_params["query_requirements"] = requirement_trace_records(
                requirements
            )
            summary_anchor = _single_query_anchor_summary(requirements)
            if summary_anchor is not None:
                trace.retrieval_params["query_anchor"] = summary_anchor
        elif anchor is not None:
            trace.retrieval_params["query_anchor"] = {
                "identity": anchor.identity,
                "source_ids": sorted(anchor.source_ids),
                "provision_keys": sorted(anchor.provision_keys),
            }

        # Channel 1: concept/procedure pages (preferred for concept and case questions)
        cp_evidence: list[Evidence] = []
        if "concept_pages" in plan.channels:
            trace.channels_attempted.append("concept_pages")
            cp_pages, cp_evidence, cp_claims = self._concept_pages(
                plan,
                self.config.concept_top_k if plan.intent == "concept" else max(2, self.config.concept_top_k),
                resolver=resolver,
            )
            pages.extend(cp_pages)
            claims.extend(cp_claims)
            evidence.extend(cp_evidence)
            trace.concept_hits = len(cp_pages)
            if cp_pages:
                channels_used.append("concept_pages")

        # Channel 2: controlled provision lookup
        if "provision_lookup" in plan.channels and plan.provision_numbers:
            trace.channels_attempted.append("provision_lookup")
            pl_evidence, pl_claims, pl_facts = self._provision_lookup(
                plan, resolver=resolver, anchor=anchor, requirements=requirements
            )
            evidence.extend(pl_evidence)
            claims.extend(pl_claims)
            graph_facts.extend(pl_facts)
            if pl_evidence or pl_facts:
                channels_used.append("provision_lookup")
                trace.graph_hits += len(pl_facts)

        # Channel 3: graph relations / multi-hop
        def _run_graph_channel() -> None:
            trace.channels_attempted.append("graph")
            seed_pages = pages[:2]
            resolved_seed_pages: list[WikiPageRecord] = []
            if not seed_pages:
                # Resolve entity candidates via wiki page search.
                try:
                    seed_pages = self.backend.search_wiki_pages(
                        plan.question, page_types=None, top_k=2
                    )
                    resolved_seed_pages = list(seed_pages)
                    pages.extend(seed_pages)
                except AttributeError:
                    seed_pages = []
            g_facts, g_evidence = self._graph(
                plan,
                seed_pages,
                resolver=resolver,
                query_tokens=_relevance_tokens(plan.question),
            )
            # Only use graph evidence when it meets the minimum fact threshold.
            if len(g_facts) >= self.config.graph_fallback_min_facts:
                graph_facts.extend(g_facts)
                # Graph evidence is primary for relation/multi-hop questions;
                # seed page claims are appended afterwards as supplementary context.
                evidence.extend(g_evidence)
                for page in resolved_seed_pages:
                    for claim in page.claims:
                        claims.append(claim)
                        evidence.extend(_evidence_from_claim(claim, page, resolver=resolver))
                channels_used.append("graph")
                trace.graph_hits += len(g_facts)
            else:
                # Seed page claims can still provide useful evidence for fallback.
                for page in resolved_seed_pages:
                    for claim in page.claims:
                        claims.append(claim)
                        evidence.extend(_evidence_from_claim(claim, page, resolver=resolver))
                trace.filtered_out.append(
                    {"channel": "graph", "reason": "graph returned no matching facts"}
                )

        if "graph" in plan.channels and self.backend.supports_graph():
            _run_graph_channel()
        elif "graph" in plan.channels:
            trace.channels_attempted.append("graph")
            trace.filtered_out.append(
                {"channel": "graph", "reason": "shared backend has no graph query API"}
            )

        # Decide whether hybrid fallback is needed.
        need_hybrid = "hybrid" in plan.channels
        if plan.intent == "concept" and evidence:
            # Concept pages succeeded; still add hybrid only if evidence is thin.
            need_hybrid = len(evidence) < self.config.min_evidence
        # fictional_case keeps hybrid as a supplement: concept/procedure pages
        # often cover only part of the expected source provisions, while the
        # hybrid channel adds relevant source/wiki chunks. Evidence selection
        # below ranks and trims the merged candidates, so the concept-page
        # evidence is not evicted merely because hybrid returned something.
        if plan.intent == "provision_lookup" and evidence:
            need_hybrid = False

        if need_hybrid:
            trace.channels_attempted.append("hybrid")
            h_evidence, h_chunks = self._hybrid(plan, top_k, resolver=resolver, trace=trace)
            evidence.extend(h_evidence)
            trace.hybrid_hits = len(h_chunks)
            if h_chunks:
                channels_used.append("hybrid")

        if (
            not evidence
            and "graph" not in plan.channels
            and self.backend.supports_graph()
        ):
            # General/long-tail questions whose hybrid search returned nothing
            # fall back to controlled graph lookup as a last resort.
            _run_graph_channel()

        # Enrich missing citation fields from the shared source registry.
        evidence = _enrich_evidence_from_sources(evidence, self.backend)

        # Deduplicate evidence and apply validity filtering.  If every candidate
        # was filtered out (for example a historical query whose provision lookup
        # returned only the current version), retry once with hybrid fallback.
        notices: list[UncertaintyNotice] = []
        hybrid_retried = False
        filtered_additions: list[dict[str, Any]] = []
        active_evidence: list[Evidence] = []
        unknown_validity_ids: list[str] = []
        while True:
            dedup = _dedupe_evidence(evidence)
            active_evidence, filtered_now, unknown_validity_ids = _filter_evidence_validity(
                dedup, plan
            )
            filtered_additions.extend(filtered_now)
            if active_evidence:
                break
            if hybrid_retried or "hybrid" not in plan.channels or "hybrid" in channels_used:
                break
            hybrid_retried = True
            trace.channels_attempted.append("hybrid")
            h_evidence, h_chunks = self._hybrid(plan, top_k, resolver=resolver, trace=trace)
            trace.hybrid_hits += len(h_chunks)
            if not h_chunks:
                break
            channels_used.append("hybrid")
            evidence.extend(h_evidence)
        filtered_out = list(trace.filtered_out) + filtered_additions
        # Explicit regulation/provision requirements apply to BOTH current and
        # historical queries.  Historical anchors resolve to the regulation's
        # version family (see build_query_requirements(..., historical=True))
        # so the version in force on the requested date is still kept, while
        # the requested article numbers and regulation identity stay enforced.
        if requirements:
            anchored_evidence, anchor_rejected = filter_evidence_for_requirements(
                active_evidence, requirements
            )
            for rejected_ev, reason in anchor_rejected:
                filtered_out.append(
                    {
                        "channel": rejected_ev.retrieval_channel,
                        "source_id": rejected_ev.source_id,
                        "provision_number": rejected_ev.provision_number,
                        "reason": f"explicit query anchor mismatch: {reason}",
                    }
                )
            active_evidence = anchored_evidence

        # Deduplicate claims and filter by claim validity.
        active_claims: list[WikiClaim] = []
        seen_claims: set[str] = set()
        for claim in claims:
            key = _claim_key(claim)
            if key in seen_claims:
                continue
            seen_claims.add(key)
            cv = _claim_validity(claim)
            if cv is not None:
                resolved = cv.determine(plan.query_date, historical=plan.historical)
                claim.validity = resolved
                if resolved.determination == "not_in_force" and not plan.include_superseded:
                    filtered_out.append(
                        {
                            "channel": "wiki_claim",
                            "claim_id": claim.claim_id,
                            "reason": "claim not in force for query date",
                            "validity_note": resolved.note,
                        }
                    )
                    continue
            active_claims.append(claim)

        if requirements:
            active_claims = [
                claim
                for claim in active_claims
                if any(
                    evidence_matches_requirement(ev, requirement)[0]
                    for ev in claim.evidence
                    for requirement in requirements
                )
            ]

        # Conflicts among active claims.
        conflicts = detect_conflicts(active_claims)

        # Bound the evidence passed to the generation model.  Candidates above
        # the prompt budget (for example a graph query expanding a whole source
        # page into 80+ claims) are trimmed deterministically; explicit query
        # coverage, conflict evidence, named regulations and multi-source
        # comparison groups are preserved.
        selected_evidence, selection_record = _select_prompt_evidence(
            active_evidence,
            plan=plan,
            config=self.config,
            top_k=top_k,
            requirements=requirements,
            conflicts=conflicts,
            source_catalog=source_catalog,
        )

        # Assign evidence IDs after filtering/ranking/selection so the prompt
        # receives contiguous IDs for exactly the selected evidence.
        active_evidence = _assign_evidence_ids(selected_evidence)
        for entry, selected in zip(selection_record.get("selected", []), active_evidence):
            entry["evidence_id"] = selected.evidence_id
        selection_record["prompt_evidence_count"] = len(active_evidence)
        trace.retrieval_params["evidence_selection"] = selection_record
        id_by_key = {_evidence_key(ev): ev.evidence_id for ev in active_evidence}
        for claim in active_claims:
            for ev in claim.evidence:
                if ev.evidence_id is None:
                    ev.evidence_id = _match_evidence_id(ev, active_evidence)
        for conflict in conflicts:
            for ev in conflict.evidence:
                if not ev.evidence_id:
                    ev.evidence_id = id_by_key.get(_evidence_key(ev))

        if requirements:
            missing_requirements = uncovered_requirements(requirements, active_evidence)
            missing_keys = {
                (record["regulation"], record["provision_key"])
                for record in requirement_trace_records(missing_requirements)
            }
            covered_requirements = [
                r
                for r in requirements
                if (r.regulation_label, r.provision_key) not in missing_keys
            ]
            trace.retrieval_params["query_coverage"] = {
                "covered": requirement_trace_records(covered_requirements),
                "missing": requirement_trace_records(missing_requirements),
            }
            if missing_requirements:
                notices.append(
                    UncertaintyNotice(
                        kind="evidence_gap",
                        message=requirement_gap_message(
                            requirement_trace_records(missing_requirements)
                        ),
                    )
                )

        if plan.historical:
            notices.append(
                UncertaintyNotice(
                    kind="historical_query",
                    message=(
                        f"Validity was evaluated as of {plan.query_date.isoformat()} "
                        "(historical date requested)."
                    ),
                )
            )
        if unknown_validity_ids or any(
            ev.validity and ev.validity.determination == "unknown" for ev in active_evidence
        ):
            unknown_refs = [
                ev.evidence_id or ev.chunk_id or ev.source_id or "evidence"
                for ev in active_evidence
                if ev.validity and ev.validity.determination == "unknown"
            ]
            if unknown_refs:
                notices.append(
                    UncertaintyNotice(
                        kind="unknown_validity",
                        message=(
                            "Validity could not be confirmed for some evidence "
                            f"({', '.join(str(x) for x in unknown_refs)}); "
                            "the answer must state this uncertainty."
                        ),
                        evidence_ids=[str(x) for x in unknown_refs if str(x).startswith("E")],
                    )
                )
        for conflict in conflicts:
            notices.append(
                UncertaintyNotice(
                    kind="conflict",
                    message=conflict.description,
                    claim_ids=conflict.claim_ids,
                    evidence_ids=[
                        ev.evidence_id for ev in conflict.evidence if ev.evidence_id
                    ],
                )
            )
        substantive_evidence = [ev for ev in active_evidence if ev.is_substantive()]
        if len(substantive_evidence) < self.config.min_evidence:
            notices.append(
                UncertaintyNotice(
                    kind="insufficient_evidence",
                    message=(
                        "Insufficient traceable substantive evidence was retrieved from "
                        "the active index; no certain legal conclusion can be provided."
                    ),
                )
            )
        else:
            # Flag evidence missing source provenance / citation fields.
            gaps = [
                ev
                for ev in active_evidence
                if not ev.excerpt and not ev.location and not ev.wiki_page and not ev.chunk_id
            ]
            if gaps:
                notices.append(
                    UncertaintyNotice(
                        kind="evidence_gap",
                        message="Some retrieved evidence lacks a source excerpt or location.",
                    )
                )

        trace.channels_used = channels_used
        trace.filtered_out = filtered_out
        trace.retrieved_evidence = [
            {
                "evidence_id": ev.evidence_id,
                "source_id": ev.source_id,
                "source_title": ev.source_title,
                "regulation_name": ev.regulation_name,
                "provision_number": ev.provision_number,
                "official_url": ev.official_url,
                "location": dict(ev.location),
                "excerpt": ev.excerpt,
                "retrieval_channel": ev.retrieval_channel,
                "score": ev.score,
                "validity": ev.validity.model_dump(mode="json") if ev.validity else None,
                "wiki_page": ev.wiki_page,
                "chunk_id": ev.chunk_id,
                "metadata": dict(ev.metadata),
            }
            for ev in active_evidence
        ]
        return RetrievalBundle(
            plan=plan,
            evidence=active_evidence,
            wiki_claims=active_claims,
            pages=pages,
            graph_facts=graph_facts,
            conflicts=conflicts,
            notices=notices,
            trace=trace,
        )


def plan_graph_hops(config: RetrievalConfig, plan: QueryPlan) -> int:
    return max(1, config.graph_hops)


def _single_query_anchor_summary(
    requirements: list[RequiredProvision],
) -> dict[str, Any] | None:
    """Backward-compatible ``query_anchor`` trace summary for single-regulation queries."""
    if not requirements:
        return None
    first = requirements[0].anchor
    for requirement in requirements[1:]:
        anchor = requirement.anchor
        if (
            anchor.identity != first.identity
            or anchor.source_ids != first.source_ids
            or anchor.aliases != first.aliases
        ):
            return None
    return {
        "identity": first.identity,
        "source_ids": sorted(first.source_ids),
        "provision_keys": sorted(
            {requirement.provision_key for requirement in requirements}
        ),
    }


def _match_evidence_id(ev: Evidence, active: list[Evidence]) -> str | None:
    key = _evidence_key(ev)
    for candidate in active:
        if _evidence_key(candidate) == key:
            return candidate.evidence_id
    return None


def detect_conflicts(claims: Iterable[WikiClaim]) -> list[ConflictInfo]:
    """Detect explicitly marked or grouped conflicting claims."""
    claims = list(claims)
    by_id = {claim.claim_id: claim for claim in claims}
    groups: dict[str, list[WikiClaim]] = {}
    pairs: list[tuple[WikiClaim, WikiClaim]] = []
    seen_pairs: set[tuple[str, str]] = set()

    for claim in claims:
        status = (claim.status or "").lower()
        if claim.conflict_group:
            groups.setdefault(claim.conflict_group, []).append(claim)
        if status in {"conflict", "conflicting", "contested", "disputed"} and not claim.conflict_group:
            groups.setdefault(f"status-conflict:{claim.claim_id}", []).append(claim)
        for other_id in claim.conflicts_with:
            other = by_id.get(other_id)
            if other is not None:
                pair_key = tuple(sorted((claim.claim_id, other.claim_id)))
                if pair_key not in seen_pairs:
                    seen_pairs.add(pair_key)
                    pairs.append((claim, other))

    conflicts: list[ConflictInfo] = []
    index = 0
    for group_name, members in groups.items():
        if len(members) < 2:
            continue
        index += 1
        evidence: list[Evidence] = []
        for member in members:
            evidence.extend(ev.model_copy(deep=True) for ev in member.evidence)
        description = next(
            (
                str(member.metadata["conflict_description"])
                for member in members
                if member.metadata.get("conflict_description")
            ),
            None,
        )
        conflicts.append(
            ConflictInfo(
                conflict_id=f"conflict-{index}",
                subject=group_name,
                claim_ids=[m.claim_id for m in members],
                description=description
                or (
                    "Conflicting evidence was found across claims "
                    f"({', '.join(m.claim_id for m in members)}); competing positions "
                    "must be shown and no single conclusion should be asserted as certain."
                ),
                evidence=evidence,
            )
        )
    for left, right in pairs:
        if any(
            left.claim_id in conflict.claim_ids and right.claim_id in conflict.claim_ids
            for conflict in conflicts
        ):
            continue
        index += 1
        evidence = [ev.model_copy(deep=True) for ev in left.evidence + right.evidence]
        conflicts.append(
            ConflictInfo(
                conflict_id=f"conflict-{index}",
                subject=left.conflict_group or left.claim_id,
                claim_ids=[left.claim_id, right.claim_id],
                description=(
                    f"Claims {left.claim_id} and {right.claim_id} explicitly conflict; "
                    "both positions must be presented without asserting one as certain."
                ),
                evidence=evidence,
            )
        )
    return conflicts


# ---------------------------------------------------------------------------
# Ordinary vector RAG baseline
# ---------------------------------------------------------------------------


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list[dict[str, Any]]:
    """Ordinary fixed-size overlapping chunking, preferring paragraph/sentence breaks."""
    text = (text or "").strip()
    if not text:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    overlap = max(0, min(overlap, chunk_size - 1))
    chunks: list[dict[str, Any]] = []
    start = 0
    length = len(text)
    index = 0
    while start < length:
        end = min(length, start + chunk_size)
        if end < length:
            # Prefer a paragraph, line or sentence boundary within the last 30%.
            window_start = start + int(chunk_size * 0.7)
            candidates = [
                text.rfind("\n\n", window_start, end),
                text.rfind("\n", window_start, end),
                text.rfind("。", window_start, end),
                text.rfind(". ", window_start, end),
            ]
            best = max(candidates)
            if best > start:
                end = best + (1 if text[best] in "。." else 0)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(
                {
                    "chunk_index": index,
                    "char_start": start,
                    "char_end": end,
                    "text": chunk,
                }
            )
            index += 1
        if end >= length:
            break
        next_start = max(start + 1, end - overlap)
        start = next_start
    return chunks


_PROVISION_HEADER_RE = re.compile(
    r"(第\s*[0-9一二三四五六七八九十百千零〇两]+\s*条|Article\s+\d+)", re.IGNORECASE
)


def _normalize_provision_label(raw: str) -> str:
    value = str(raw or "").strip()
    if value.lower().startswith("article"):
        digits = re.search(r"\d+", value)
        return f"Article {digits.group(0)}" if digits else value
    return re.sub(r"\s+", "", value)


def _provision_numbers_in_text(text: str) -> list[str]:
    numbers: list[str] = []
    for match in _PROVISION_HEADER_RE.finditer(text or ""):
        label = _normalize_provision_label(match.group(1))
        if label and label not in numbers:
            numbers.append(label)
    return numbers


def _provision_aware_chunks(
    text: str, chunk_size: int, overlap: int
) -> list[dict[str, Any]]:
    """Ordinary vector chunks split at statutory provision boundaries first.

    Long provisions are still split with the same fixed-size overlapping
    chunker, but each chunk is labelled with the provision it belongs to so a
    chunk is never attributed to a neighbouring article by its first heading.
    Documents without provision headings keep the plain fixed-size chunking.
    """
    stripped = (text or "").strip()
    if not stripped:
        return []
    matches = list(_PROVISION_HEADER_RE.finditer(stripped))
    if not matches:
        return chunk_text(stripped, chunk_size, overlap)
    segments: list[tuple[int, int, str | None]] = []
    if matches[0].start() > 0:
        segments.append((0, matches[0].start(), None))
    for idx, match in enumerate(matches):
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(stripped)
        segments.append((start, end, _normalize_provision_label(match.group(1))))
    chunks: list[dict[str, Any]] = []
    for seg_start, seg_end, label in segments:
        seg_text = stripped[seg_start:seg_end]
        if not seg_text.strip():
            continue
        lead = len(seg_text) - len(seg_text.lstrip())
        if len(seg_text.strip()) <= chunk_size:
            chunks.append(
                {
                    "chunk_index": len(chunks),
                    "char_start": seg_start + lead,
                    "char_end": seg_end,
                    "text": seg_text.strip(),
                    "provision_number": label,
                }
            )
            continue
        for piece in chunk_text(seg_text, chunk_size, overlap):
            chunks.append(
                {
                    "chunk_index": len(chunks),
                    "char_start": seg_start + lead + piece["char_start"],
                    "char_end": seg_start + lead + piece["char_end"],
                    "text": piece["text"],
                    "provision_number": label,
                }
            )
    return chunks


def _cosine(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    norm_left = math.sqrt(sum(a * a for a in left))
    norm_right = math.sqrt(sum(b * b for b in right))
    if norm_left == 0 or norm_right == 0:
        return 0.0
    return dot / (norm_left * norm_right)


def normalize_source_document(raw: Any) -> dict[str, Any]:
    data = _as_dict(raw)
    text = _first(
        data.get("text"),
        data.get("content"),
        data.get("raw_text"),
        data.get("extracted_text"),
        data.get("body"),
        "",
    )
    source_id = _first(data.get("source_id"), data.get("id"), data.get("document_id"))
    location = _first(data.get("location"), {})
    if not isinstance(location, dict):
        location = {}
    return {
        "source_id": str(source_id) if source_id is not None else None,
        "title": _first(data.get("title"), data.get("source_title"), source_id),
        "regulation_name": _first(data.get("regulation_name"), data.get("title")),
        "official_url": _first(data.get("official_url"), data.get("url")),
        "validity": data.get("validity") or data,
        "text": str(text or ""),
        "metadata": {
            k: v
            for k, v in data.items()
            if k
            not in {
                "source_id",
                "id",
                "document_id",
                "title",
                "source_title",
                "regulation_name",
                "official_url",
                "url",
                "text",
                "content",
                "raw_text",
                "extracted_text",
                "body",
                "validity",
                "validity_status",
                "effective_from",
                "effective_to",
                "effective_date",
            }
        },
    }


_WIKI_LOCATION_SECTIONS = {
    "source",
    "concept",
    "procedure",
    "scenario",
    "page",
    "wiki",
    "compiled concept",
}


def _normalise_ws(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _provision_key(value: Any) -> str:
    return re.sub(r"\s+", "", str(value or "")).lower()


def _location_looks_wiki_derived(location: dict[str, Any] | None) -> bool:
    if not location:
        return True
    meaningful = {k: v for k, v in location.items() if v not in (None, "", [], {})}
    if not meaningful:
        return True
    if set(meaningful) <= {"description"}:
        return True
    if (
        str(meaningful.get("section", "")).strip().lower() in _WIKI_LOCATION_SECTIONS
        and "heading" in meaningful
    ):
        return True
    return False


class _SourceEvidenceResolver:
    """Re-anchor Wiki/page/graph context to traceable original source text.

    Wiki pages, concepts, graph facts and hybrid wiki chunks are retrieval
    context only.  They are never allowed to supply an "original excerpt":
    evidence excerpts must trace to the raw source chunks/documents exposed by
    the shared backend.  Validated claim evidence whose excerpt is already
    present in the raw source snapshot is kept verbatim (so human-edited Wiki
    claim text stays context, not citation text).
    """

    def __init__(
        self,
        adapter: SharedBackendAdapter,
        *,
        plan: QueryPlan,
        config: RetrievalConfig,
        top_k: int,
    ) -> None:
        self.adapter = adapter
        self.plan = plan
        self.config = config
        self.top_k = max(1, top_k)
        self.query = plan.question
        self._docs_loaded = False
        self._docs: dict[str, dict[str, Any]] = {}
        self._raw_chunks: dict[tuple[str, str, str, int], list[SourceChunkRecord]] = {}
        self._pages: dict[str, WikiPageRecord | None] = {}

    # -- raw source corpus access ----------------------------------------
    def _load_docs(self) -> None:
        if self._docs_loaded:
            return
        self._docs_loaded = True
        raw_docs: list[dict[str, Any]] | None = None
        try:
            raw_docs = self.adapter.list_source_documents()
        except Exception:
            raw_docs = None
        if not raw_docs:
            return
        for item in raw_docs:
            doc = normalize_source_document(item)
            sid = doc.get("source_id")
            if not sid:
                continue
            validity = normalize_validity(
                (item.get("validity") if isinstance(item, dict) else None)
                or doc.get("validity")
            )
            doc["validity"] = validity
            self._docs[str(sid)] = doc

    def _doc(self, source_id: str | None) -> dict[str, Any] | None:
        if not source_id:
            return None
        sid = str(source_id)
        self._load_docs()
        doc = self._docs.get(sid)
        if doc is not None and str(doc.get("text") or "").strip():
            return doc
        try:
            text = self.adapter.get_source_text(sid)
        except Exception:
            text = None
        if text is not None and str(text).strip():
            if doc is None:
                info: dict[str, Any] = {}
                try:
                    info = self.adapter.get_source(sid) or {}
                except Exception:
                    info = {}
                doc = normalize_source_document({**info, "source_id": sid, "text": text})
                doc["validity"] = normalize_validity(
                    info.get("validity") if isinstance(info, dict) else None
                ) or normalize_validity(doc.get("validity"))
                self._docs[sid] = doc
            else:
                doc["text"] = str(text)
        return doc

    def raw_text_for(self, source_id: str | None) -> str | None:
        doc = self._doc(source_id)
        if not doc:
            return None
        text = str(doc.get("text") or "")
        return text if text.strip() else None

    def _validity_for(
        self, source_id: str | None, *, chunk: SourceChunkRecord | None = None
    ) -> ValidityInfo | None:
        if chunk is not None and chunk.validity is not None:
            return chunk.validity
        doc = self._doc(source_id)
        if not doc:
            return None
        validity = doc.get("validity")
        if isinstance(validity, ValidityInfo):
            if (
                validity.status
                or validity.effective_from is not None
                or validity.effective_to is not None
            ):
                return validity
            return None
        parsed = normalize_validity(validity)
        if parsed and (
            parsed.status or parsed.effective_from is not None or parsed.effective_to is not None
        ):
            return parsed
        return None

    def _apply_source_validity(
        self, evidence: Evidence, *, chunk: SourceChunkRecord | None = None
    ) -> Evidence:
        validity = self._validity_for(evidence.source_id, chunk=chunk)
        if validity is not None:
            evidence.validity = validity.model_copy(deep=True)
        return evidence

    def _fetch_source_chunks(
        self,
        source_id: str,
        *,
        query: str | None = None,
        provision_number: str | None = None,
        limit: int | None = None,
    ) -> list[SourceChunkRecord]:
        sid = str(source_id)
        query_text = query or self.query
        limit_int = max(1, int(limit or max(self.top_k * 4, 16)))
        key = (sid, query_text, str(provision_number or ""), limit_int)
        if key in self._raw_chunks:
            return self._raw_chunks[key]
        chunks: list[SourceChunkRecord] = []
        if provision_number:
            doc = self._doc(sid)
            regulation = None
            if doc:
                regulation = doc.get("regulation_name") or doc.get("title")
            if not regulation and len(self.plan.regulation_titles) == 1:
                regulation = self.plan.regulation_titles[0]
            try:
                if regulation:
                    via_lookup = self.adapter.lookup_provision(
                        str(provision_number), regulation=str(regulation)
                    )
                else:
                    via_lookup = self.adapter.lookup_provision(str(provision_number))
            except Exception:
                via_lookup = []
            chunks = [
                chunk
                for chunk in via_lookup
                if (not chunk.source_id or str(chunk.source_id) == sid)
                and chunk.metadata.get("channel") != "wiki"
            ]
        if not chunks:
            search_query = query_text
            if provision_number:
                search_query = f"{search_query} {provision_number}".strip()
            try:
                found = self.adapter.search_source_chunks(
                    search_query, top_k=limit_int, filters={"source_id": sid}
                )
            except Exception:
                found = []
            chunks = [
                chunk
                for chunk in found
                if (not chunk.source_id or str(chunk.source_id) == sid)
                and chunk.metadata.get("channel") != "wiki"
            ]
        self._raw_chunks[key] = chunks
        return chunks

    @staticmethod
    def _loc_int(value: Any) -> int | None:
        if value in (None, "") or isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, str) and value.strip().lstrip("-").isdigit():
            return int(value.strip())
        return None

    def _chunk_grounding_problem(
        self,
        chunk: SourceChunkRecord,
        sid: str,
        raw_text: str,
        index: Any,
    ) -> str | None:
        chunk_sid = str(chunk.source_id or "")
        if chunk_sid and chunk_sid != sid:
            return "chunk_source_mismatch"
        if str(chunk.metadata.get("channel") or "").lower() == "wiki":
            return "wiki_chunk_not_source"
        text = (chunk.text or "").strip()
        if not text:
            return "chunk_empty"
        if normalize_match_text(text) not in index.raw_norm:
            return "chunk_text_not_found_in_source"
        alignment = align_evidence_to_source(
            raw_text,
            excerpt=text,
            provision_number=chunk.provision_number,
            location=chunk.location,
            check_excerpt=True,
            index=index,
        )
        if not alignment.ok:
            return "chunk_not_grounded:" + ",".join(alignment.reasons())
        return None

    def _find_chunk_by_id(
        self,
        sid: str,
        chunk_id: str,
        *,
        provision_number: str | None = None,
        query: str | None = None,
    ) -> SourceChunkRecord | None:
        limit = max(self.top_k * 10, 60)
        candidates: list[SourceChunkRecord] = []
        if provision_number:
            candidates.extend(
                self._fetch_source_chunks(
                    sid,
                    query=query,
                    provision_number=str(provision_number),
                    limit=limit,
                )
            )
        for search_query in (
            query,
            provision_number,
            chunk_id,
            self.query,
        ):
            if not search_query:
                continue
            try:
                found = self.adapter.search_source_chunks(
                    str(search_query),
                    top_k=limit,
                    filters={"source_id": sid},
                )
            except Exception:
                found = []
            candidates.extend(
                chunk
                for chunk in found
                if (not chunk.source_id or str(chunk.source_id) == sid)
                and str(chunk.metadata.get("channel") or "").lower() != "wiki"
            )
        seen: set[str] = set()
        for chunk in candidates:
            cid = str(chunk.chunk_id or "")
            if not cid or cid in seen:
                continue
            seen.add(cid)
            if cid == str(chunk_id):
                return chunk
        return None

    def _chunk_compatibility_problem(
        self,
        chunk: SourceChunkRecord,
        evidence: Evidence,
        alignment: Any,
        index: Any,
    ) -> str | None:
        chunk_loc = chunk.location or {}
        chunk_key = canonical_provision_number(
            chunk.provision_number or chunk_loc.get("provision_number")
        )
        ev_key = alignment.effective_key
        if ev_key and chunk_key and ev_key != chunk_key:
            return "chunk_provision_mismatch"
        if ev_key and not chunk_key:
            chunk_norm = normalize_match_text(chunk.text)
            if not any(
                chunk_norm in index.normalized_span(start, end)
                for start, end in index.spans_for(ev_key)
            ):
                return "chunk_provision_mismatch"
        loc = evidence.location or {}
        ev_para = self._loc_int(loc.get("paragraph"))
        chunk_para = self._loc_int(chunk_loc.get("paragraph"))
        if ev_para is not None and chunk_para is not None and ev_para != chunk_para:
            return "chunk_paragraph_mismatch"
        ev_cs = self._loc_int(loc.get("char_start"))
        ev_ce = self._loc_int(loc.get("char_end"))
        chunk_cs = self._loc_int(chunk_loc.get("char_start"))
        chunk_ce = self._loc_int(chunk_loc.get("char_end"))
        if None not in (ev_cs, ev_ce, chunk_cs, chunk_ce):
            assert ev_cs is not None and ev_ce is not None and chunk_cs is not None and chunk_ce is not None
            if not (ev_cs < chunk_ce and ev_ce > chunk_cs):
                return "chunk_char_range_mismatch"
        if alignment.excerpt_original and evidence.excerpt:
            ev_norm = normalize_match_text(evidence.excerpt)
            chunk_norm = normalize_match_text(chunk.text)
            if ev_norm and chunk_norm and not (
                ev_norm in chunk_norm or chunk_norm in ev_norm
            ):
                return "chunk_excerpt_mismatch"
        return None

    def _provision_chunk_for(
        self,
        sid: str,
        key: str,
        evidence: Evidence,
        alignment: Any,
        raw_text: str,
        index: Any,
        *,
        query: str | None = None,
    ) -> SourceChunkRecord | None:
        loc = evidence.location or {}
        label = (
            evidence.provision_number
            or loc.get("provision_number")
            or loc.get("heading")
        )
        if not label:
            return None
        chunks = self._fetch_source_chunks(
            sid,
            query=query,
            provision_number=str(label),
            limit=max(self.top_k * 8, 40),
        )
        candidates: list[SourceChunkRecord] = []
        seen: set[str] = set()
        for chunk in chunks:
            cid = str(chunk.chunk_id or "")
            if cid and cid in seen:
                continue
            if cid:
                seen.add(cid)
            chunk_key = canonical_provision_number(
                chunk.provision_number or (chunk.location or {}).get("provision_number")
            )
            if chunk_key != key:
                continue
            if self._chunk_grounding_problem(chunk, sid, raw_text, index):
                continue
            candidates.append(chunk)
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            narrowed = [
                chunk
                for chunk in candidates
                if self._chunk_compatibility_problem(
                    chunk, evidence, alignment, index
                )
                is None
            ]
            if len(narrowed) == 1:
                return narrowed[0]
        return None

    def _reanchor_from_span(
        self,
        evidence: Evidence,
        key: str,
        raw_text: str,
        index: Any,
    ) -> Evidence | None:
        spans = list(index.spans_for(key))
        if not spans:
            return None
        loc = evidence.location or {}
        if len(spans) > 1:
            candidates = list(spans)
            para = self._loc_int(loc.get("paragraph"))
            if para is not None and 1 <= para <= len(index.paragraphs):
                p_start, p_end, _ = index.paragraphs[para - 1]
                narrowed = [
                    (start, end)
                    for start, end in candidates
                    if start < p_end and p_start < end
                ]
                if not narrowed:
                    return None
                candidates = narrowed
            cs = self._loc_int(loc.get("char_start"))
            ce = self._loc_int(loc.get("char_end"))
            if cs is not None and ce is not None:
                narrowed = [
                    (start, end)
                    for start, end in candidates
                    if cs < end and ce > start
                ]
                if not narrowed:
                    return None
                candidates = narrowed
            if len(candidates) != 1:
                return None
            spans = candidates
        start, end = spans[0]
        excerpt = raw_text[start:end].strip()
        if not excerpt:
            return None
        display = (
            evidence.provision_number
            or loc.get("provision_number")
            or loc.get("heading")
        )
        if not display:
            display = f"第{key}条"
        label = str(display)
        new_location: dict[str, Any] = {
            "provision_number": label,
            "char_start": start,
            "char_end": end,
        }
        paragraph = index.paragraph_at(start)
        if paragraph is not None:
            new_location["paragraph"] = paragraph
        copy = evidence.model_copy(deep=True)
        if copy.excerpt and not (
            copy.metadata.get("wiki_derived_excerpt")
        ):
            copy.metadata.setdefault("wiki_derived_excerpt", copy.excerpt[:2000])
        copy.excerpt = excerpt
        copy.provision_number = label
        copy.location = new_location
        copy.chunk_id = None
        copy.metadata["excerpt_source"] = "source_document"
        copy.metadata.pop("unverified_source_excerpt", None)
        copy.metadata.pop("wiki_context_only", None)
        return copy

    def _mark_unverified(self, evidence: Evidence, reasons: Iterable[str]) -> Evidence:
        copy = evidence.model_copy(deep=True)
        if copy.excerpt:
            copy.metadata.setdefault("unverified_excerpt", copy.excerpt[:2000])
        if copy.location:
            copy.metadata.setdefault("unverified_location", dict(copy.location))
        if copy.provision_number:
            copy.metadata.setdefault("unverified_provision_number", copy.provision_number)
        copy.metadata["unverified_source_excerpt"] = True
        copy.metadata["wiki_context_only"] = True
        copy.metadata["grounding_failure"] = tuple(str(r) for r in reasons)
        copy.excerpt = None
        copy.location = {}
        copy.provision_number = None
        copy.chunk_id = None
        return copy

    def _choose_chunk(
        self,
        chunks: list[SourceChunkRecord],
        *,
        chunk_id: str | None = None,
        provision_number: str | None = None,
        location: dict[str, Any] | None = None,
        excerpt: str | None = None,
        query: str | None = None,
    ) -> SourceChunkRecord | None:
        if not chunks:
            return None
        if chunk_id:
            for chunk in chunks:
                if str(chunk.chunk_id) == str(chunk_id):
                    return chunk
        wanted_provision = _provision_key(provision_number)
        if wanted_provision:
            for chunk in chunks:
                if _provision_key(chunk.provision_number) == wanted_provision:
                    return chunk
        if location:
            keys = (
                "page",
                "page_number",
                "heading",
                "section",
                "paragraph",
                "char_start",
                "char_end",
                "line_start",
                "line_end",
                "provision_number",
            )
            wanted = {
                k: v for k, v in location.items() if k in keys and v not in (None, "")
            }
            if wanted:
                for chunk in chunks:
                    if all(
                        chunk.location.get(k) is not None
                        and str(chunk.location.get(k)) == str(v)
                        for k, v in wanted.items()
                    ):
                        return chunk
        normalized_excerpt = _normalise_ws(excerpt)
        if normalized_excerpt:
            for chunk in chunks:
                chunk_text = _normalise_ws(chunk.text)
                if chunk_text and (
                    normalized_excerpt in chunk_text or chunk_text in normalized_excerpt
                ):
                    return chunk
        if query:
            q_tokens = {
                tok
                for tok in re.findall(r"[a-z0-9]{2,}|[\u4e00-\u9fff]{2,}", query.lower())
            }
            best: SourceChunkRecord | None = None
            best_score = 0
            for chunk in chunks:
                haystack = " ".join(
                    [chunk.text or "", chunk.provision_number or "", chunk.source_title or ""]
                ).lower()
                score = sum(1 for tok in q_tokens if tok in haystack)
                if score > best_score:
                    best_score = score
                    best = chunk
            if best is not None:
                return best
        if len(chunks) == 1:
            return chunks[0]
        return None

    @staticmethod
    def _excerpt_from_raw_text(
        raw_text: str, *, provision_number: str | None = None
    ) -> str | None:
        text = str(raw_text or "").strip()
        if not text:
            return None
        if provision_number:
            number = str(provision_number).strip()
            number_re = re.escape(number)
            segments = re.split(r"\n\s*\n", text)
            for segment in segments:
                if number and re.search(number_re, segment, flags=re.IGNORECASE):
                    return segment.strip()[:1000]
            index = text.lower().find(number.lower()) if number else -1
            if index >= 0:
                return text[index : index + 1000].strip()
        return text[:1000]

    def _is_original_excerpt(self, excerpt: str | None, raw_text: str | None) -> bool:
        normalized = _normalise_ws(excerpt)
        if not normalized:
            return False
        if raw_text is None:
            # No raw snapshot is exposed by this backend; keep validated claim
            # evidence from the shared ontology as-is (legacy compatibility).
            return True
        return normalized in _normalise_ws(raw_text)

    # -- public resolution helpers ---------------------------------------
    def resolve_claim_evidence(
        self,
        evidence: Evidence,
        *,
        claim: WikiClaim | None = None,
        page: WikiPageRecord | None = None,
    ) -> Evidence:
        hint = (claim.text if claim is not None else None) or self.query
        # Keep the raw source chunk traceable through its chunk_id when the
        # Wiki claim already records one.
        resolved = self._resolve(evidence, query_hint=hint)
        if page is not None and not resolved.wiki_page:
            resolved.wiki_page = page.page_id
        return resolved

    def resolve_graph_evidence(self, evidence: Evidence, *, statement: str) -> Evidence:
        evidence.metadata.setdefault("graph_fact_statement", statement)
        resolved = self._resolve(evidence, query_hint=self.query)
        if resolved.metadata.get("excerpt_source") in {"source_chunk", "source_document"}:
            resolved.metadata.setdefault("resolved_from", "graph_context")
        return resolved

    def _resolve(
        self, evidence: Evidence, *, query_hint: str | None = None
    ) -> Evidence:
        copy = evidence.model_copy(deep=True)
        sid = str(copy.source_id).strip() if copy.source_id else ""
        excerpt = (copy.excerpt or "").strip()
        raw_text = self.raw_text_for(sid) if sid else None

        if not sid:
            # Unsourced Wiki page/concept/graph text is only context; scrub the
            # Wiki-derived text out of the original-excerpt field.
            if excerpt:
                copy.metadata.setdefault("wiki_derived_excerpt", excerpt[:2000])
            copy.excerpt = None
            if not copy.metadata.get("wiki_self_description"):
                copy.metadata.setdefault("wiki_context_only", True)
            return copy

        if raw_text is None:
            # Backend exposes no raw snapshot for this source.  Legacy
            # compatibility keeps validated claim evidence as-is; never
            # invent text from another source.
            return self._apply_source_validity(copy)

        index = get_source_index(raw_text)
        excerpt_norm = normalize_match_text(excerpt)
        excerpt_original = bool(excerpt_norm) and excerpt_norm in index.raw_norm
        alignment = align_evidence_to_source(
            raw_text,
            excerpt=excerpt or None,
            provision_number=copy.provision_number,
            location=copy.location,
            check_excerpt=excerpt_original,
            index=index,
        )
        if not alignment.ok:
            return self._apply_source_validity(
                self._mark_unverified(copy, alignment.reasons())
            )

        query = query_hint or self.query
        if excerpt_original:
            # The excerpt is genuine original text.  Provision/location must
            # agree with it; never silently choose another clause.
            if copy.chunk_id:
                chunk = self._find_chunk_by_id(
                    sid,
                    str(copy.chunk_id),
                    provision_number=copy.provision_number
                    or (copy.location or {}).get("provision_number"),
                    query=query,
                )
                if chunk is None:
                    return self._apply_source_validity(
                        self._mark_unverified(copy, ["chunk_id_not_found"])
                    )
                problem = self._chunk_grounding_problem(chunk, sid, raw_text, index)
                if problem:
                    return self._apply_source_validity(
                        self._mark_unverified(copy, [problem])
                    )
                problem = self._chunk_compatibility_problem(
                    chunk, copy, alignment, index
                )
                if problem:
                    return self._apply_source_validity(
                        self._mark_unverified(copy, [problem])
                    )
                if not copy.provision_number and chunk.provision_number:
                    copy.provision_number = chunk.provision_number
                if not copy.location and chunk.location:
                    copy.location = dict(chunk.location)
                copy.metadata["excerpt_source"] = "source_chunk"
                copy.metadata.pop("unverified_source_excerpt", None)
                copy.metadata.pop("wiki_context_only", None)
                return self._apply_source_validity(copy, chunk=chunk)
            return self._apply_source_validity(copy)

        # Excerpt is missing or not found in the original source (Wiki-derived
        # context).  It may only be re-anchored to a reliable, unique original
        # location: an explicitly named existing chunk, a unique provision, or
        # an explicitly valid paragraph/character range.
        key = alignment.effective_key
        if copy.chunk_id:
            label = (
                copy.provision_number
                or (copy.location or {}).get("provision_number")
                or (copy.location or {}).get("heading")
            )
            chunk = self._find_chunk_by_id(
                sid,
                str(copy.chunk_id),
                provision_number=label,
                query=query,
            )
            if chunk is None:
                return self._apply_source_validity(
                    self._mark_unverified(copy, ["chunk_id_not_found"])
                )
            problem = self._chunk_grounding_problem(chunk, sid, raw_text, index)
            if problem:
                return self._apply_source_validity(
                    self._mark_unverified(copy, [problem])
                )
            problem = self._chunk_compatibility_problem(
                chunk, copy, alignment, index
            )
            if problem:
                return self._apply_source_validity(
                    self._mark_unverified(copy, [problem])
                )
            return self._apply_reanchored_chunk(
                copy, chunk, raw_text=raw_text, excerpt=excerpt
            )

        if key:
            chunk = self._provision_chunk_for(
                sid,
                key,
                copy,
                alignment,
                raw_text,
                index,
                query=query,
            )
            if chunk is not None:
                return self._apply_reanchored_chunk(
                    copy, chunk, raw_text=raw_text, excerpt=excerpt
                )
            reanchored = self._reanchor_from_span(copy, key, raw_text, index)
            if reanchored is not None:
                return self._apply_source_validity(reanchored)
            return self._apply_source_validity(
                self._mark_unverified(copy, ["ambiguous_or_missing_provision_location"])
            )

        loc = copy.location or {}
        cs = self._loc_int(loc.get("char_start"))
        ce = self._loc_int(loc.get("char_end"))
        if cs is not None and ce is not None and 0 <= cs < ce <= len(raw_text):
            raw_excerpt = raw_text[cs:ce].strip()
            if raw_excerpt:
                if excerpt and not excerpt_original:
                    copy.metadata.setdefault("wiki_derived_excerpt", excerpt[:2000])
                copy.excerpt = raw_excerpt
                copy.chunk_id = None
                copy.metadata["excerpt_source"] = "source_document"
                copy.metadata.pop("unverified_source_excerpt", None)
                copy.metadata.pop("wiki_context_only", None)
                return self._apply_source_validity(copy)
        para = self._loc_int(loc.get("paragraph"))
        if para is not None:
            raw_excerpt = index.paragraph_text(para)
            if raw_excerpt:
                if excerpt and not excerpt_original:
                    copy.metadata.setdefault("wiki_derived_excerpt", excerpt[:2000])
                copy.excerpt = raw_excerpt
                copy.chunk_id = None
                copy.metadata["excerpt_source"] = "source_document"
                copy.metadata.pop("unverified_source_excerpt", None)
                copy.metadata.pop("wiki_context_only", None)
                return self._apply_source_validity(copy)
        return self._apply_source_validity(
            self._mark_unverified(copy, ["no_reliable_source_location"])
        )

    def _apply_reanchored_chunk(
        self,
        evidence: Evidence,
        chunk: SourceChunkRecord,
        *,
        raw_text: str,
        excerpt: str,
    ) -> Evidence:
        copy = evidence.model_copy(deep=True)
        if excerpt and not (
            copy.metadata.get("wiki_derived_excerpt")
            or normalize_match_text(excerpt) in normalize_match_text(raw_text)
        ):
            copy.metadata.setdefault("wiki_derived_excerpt", excerpt[:2000])
        copy.excerpt = chunk.text
        if chunk.provision_number:
            copy.provision_number = chunk.provision_number
        if not copy.chunk_id:
            copy.chunk_id = chunk.chunk_id
        copy.location = dict(chunk.location)
        if not copy.source_title and chunk.source_title:
            copy.source_title = chunk.source_title
        if not copy.regulation_name and chunk.regulation_name:
            copy.regulation_name = chunk.regulation_name
        if not copy.official_url and chunk.official_url:
            copy.official_url = chunk.official_url
        copy.metadata["excerpt_source"] = "source_chunk"
        copy.metadata.pop("unverified_source_excerpt", None)
        copy.metadata.pop("wiki_context_only", None)
        return self._apply_source_validity(copy, chunk=chunk)

    def _page(self, page_id: str | None) -> WikiPageRecord | None:
        if not page_id:
            return None
        key = str(page_id)
        if key in self._pages:
            return self._pages[key]
        try:
            page = self.adapter.get_wiki_page(key)
        except Exception:
            page = None
        self._pages[key] = page
        return page

    def resolve_wiki_chunk(
        self, chunk: SourceChunkRecord, channel: str
    ) -> tuple[list[Evidence], WikiPageRecord | None]:
        """Turn a retrieved Wiki chunk (context) into traceable evidence."""
        page_id = chunk.wiki_page or chunk.metadata.get("page_id")
        page_type = str(chunk.metadata.get("page_type") or "").strip().lower()
        page: WikiPageRecord | None = None
        if page_id and page_type != "source":
            page = self._page(str(page_id))
            if page is not None:
                page_type = page_type or page.page_type.lower()
        is_source_page = (
            page_type == "source"
            or (page is not None and page.page_type.lower() == "source")
            or (not page_type and bool(page_id) and str(page_id).startswith("sources/"))
        )
        if is_source_page:
            sid = chunk.source_id
            if not sid and page_id and str(page_id).startswith("sources/"):
                sid = str(page_id).split("/", 1)[1]
            if not sid and page is not None:
                fm = page.frontmatter or {}
                sid = _first(fm.get("source_id"), fm.get("id"), page.page_id)
            if not sid:
                return [], page
            resolved: list[Evidence] = []
            chunks = self._fetch_source_chunks(
                str(sid),
                query=self.query,
                limit=max(1, min(self.top_k, 3)),
            )
            for raw_chunk in chunks:
                ev = _evidence_from_chunk(raw_chunk, "source_hybrid")
                ev.metadata["resolved_from"] = "wiki_source_page"
                ev.metadata["wiki_context_page"] = page_id
                ev.metadata["wiki_chunk_id"] = chunk.chunk_id
                resolved.append(self._apply_source_validity(ev, chunk=raw_chunk))
            if resolved:
                return resolved, page
            doc = self._doc(str(sid))
            if doc and str(doc.get("text") or "").strip():
                raw_text = str(doc["text"]).strip()
                ev = Evidence(
                    source_id=str(sid),
                    source_title=doc.get("title") or chunk.source_title,
                    regulation_name=doc.get("regulation_name")
                    or doc.get("title")
                    or chunk.regulation_name,
                    official_url=doc.get("official_url") or chunk.official_url,
                    excerpt=raw_text[:1000],
                    location={"description": "source document"},
                    wiki_page=page_id,
                    validity=self._validity_for(str(sid)),
                    retrieval_channel="source_hybrid",
                    metadata={
                        "resolved_from": "wiki_source_page",
                        "wiki_context_page": page_id,
                        "wiki_chunk_id": chunk.chunk_id,
                        "excerpt_source": "source_document",
                    },
                )
                return [ev], page
            return [], page

        if page is not None:
            resolved = []
            for claim in page.claims:
                for ev in _evidence_from_claim(claim, page, resolver=self):
                    ev.retrieval_channel = channel
                    ev.metadata.setdefault("resolved_from", "wiki_page_claim")
                    ev.metadata.setdefault("wiki_context_page", page.page_id)
                    resolved.append(ev)
            return resolved, page
        return [], None


class BaselineVectorIndex:
    """In-memory ordinary vector index over chunked raw source documents."""

    def __init__(
        self,
        embedder: EmbeddingClient,
        *,
        chunk_size: int = 800,
        chunk_overlap: int = 100,
    ) -> None:
        self.embedder = embedder
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._chunks: list[SourceChunkRecord] = []
        self._vectors: list[list[float]] = []
        self._built = False
        self.source_ids: list[str] = []

    @property
    def config_description(self) -> dict[str, Any]:
        return {
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "retrieval": "cosine_similarity",
            "embedding": self.embedder.info,
            "chunk_count": len(self._chunks),
            "document_count": len(set(self.source_ids)),
        }

    def build(self, documents: Iterable[Any]) -> "BaselineVectorIndex":
        from .backend import normalize_validity

        chunks: list[SourceChunkRecord] = []
        for raw_doc in documents:
            doc = normalize_source_document(raw_doc)
            source_id = doc["source_id"]
            if not doc["text"].strip():
                continue
            validity = normalize_validity(doc.get("validity"))
            for piece in _provision_aware_chunks(doc["text"], self.chunk_size, self.chunk_overlap):
                location = {
                    "chunk_index": piece["chunk_index"],
                    "char_start": piece["char_start"],
                    "char_end": piece["char_end"],
                }
                provision_numbers = _provision_numbers_in_text(piece["text"])
                chunk_provision = piece.get("provision_number") or _infer_provision_number(piece["text"])
                if chunk_provision and chunk_provision not in provision_numbers:
                    provision_numbers.insert(0, chunk_provision)
                chunks.append(
                    SourceChunkRecord(
                        chunk_id=f"{source_id or 'doc'}:baseline:{piece['chunk_index']}",
                        source_id=source_id,
                        text=piece["text"],
                        location=location,
                        source_title=doc["title"],
                        regulation_name=doc["regulation_name"],
                        provision_number=chunk_provision,
                        official_url=doc["official_url"],
                        validity=validity,
                        metadata={
                            "baseline_chunk_index": piece["chunk_index"],
                            "provision_numbers": provision_numbers,
                            **doc["metadata"],
                        },
                    )
                )
        self._chunks = chunks
        self._vectors = self.embedder.embed([chunk.text for chunk in chunks]) if chunks else []
        if len(self._vectors) != len(self._chunks):
            raise RuntimeError("embedding client returned a mismatched number of vectors")
        self.source_ids = [c.source_id for c in chunks if c.source_id]
        self._built = True
        return self

    def search(self, query: str, *, top_k: int = 8) -> list[SourceChunkRecord]:
        if not self._built:
            raise RuntimeError("BaselineVectorIndex.build() must be called before search()")
        if not self._chunks:
            return []
        query_vector = self.embedder.embed([query])[0]
        scored = [
            (_cosine(query_vector, vector), idx)
            for idx, vector in enumerate(self._vectors)
        ]
        scored.sort(key=lambda item: item[0], reverse=True)
        results: list[SourceChunkRecord] = []
        for score, idx in scored[:top_k]:
            chunk = self._chunks[idx].model_copy(deep=True)
            chunk.score = score
            chunk.metadata["channel"] = "vector_baseline"
            results.append(chunk)
        return results

    def all_chunks(self) -> list[SourceChunkRecord]:
        return list(self._chunks)


def _infer_provision_number(text: str) -> str | None:
    match = PROVISION_RE.search(text or "")
    if match:
        return f"第{match.group(1)}条"
    match = ARTICLE_RE.search(text or "")
    if match:
        return f"Article {match.group(1)}"
    return None


class VectorRAGRetriever:
    """Ordinary vector RAG baseline over raw source chunks.

    Uses an explicit :class:`BaselineVectorIndex` when supplied.  Otherwise it
    falls back to the shared backend's raw-source vector search (recording that
    mode) so both approaches can run against the same source corpus.
    """

    def __init__(
        self,
        backend: Any,
        *,
        config: RetrievalConfig | None = None,
        index: BaselineVectorIndex | None = None,
        embedder: EmbeddingClient | None = None,
    ) -> None:
        self.backend = backend if isinstance(backend, SharedBackendAdapter) else SharedBackendAdapter(backend)
        self.config = config or RetrievalConfig()
        self.index = index
        self.embedder = embedder
        self._auto_index: BaselineVectorIndex | None = None

    def _documents(self) -> list[dict[str, Any]] | None:
        for name in (
            "list_source_documents",
            "iter_source_documents",
            "list_documents",
            "get_source_documents",
        ):
            method = getattr(self.backend.backend, name, None)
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
                return [normalize_source_document(item) for item in raw]
        # Try building from list_sources + per-source text accessor.
        sources = self.backend.list_sources()
        if not sources:
            return None
        docs: list[dict[str, Any]] = []
        for source in sources:
            sid = _first(source.get("id"), source.get("source_id"))
            text = _first(
                source.get("text"),
                source.get("content"),
                source.get("raw_text"),
                source.get("extracted_text"),
            )
            if text is None and sid is not None:
                for getter_name in (
                    "get_source_text",
                    "load_source_text",
                    "read_source_text",
                    "get_source_content",
                ):
                    getter = getattr(self.backend.backend, getter_name, None)
                    if callable(getter):
                        try:
                            text = getter(sid)
                        except Exception:
                            text = None
                        break
            if text is None:
                return None
            doc = dict(source)
            doc["text"] = text
            doc.setdefault("source_id", sid)
            docs.append(normalize_source_document(doc))
        return docs

    def _ensure_index(self) -> BaselineVectorIndex | None:
        if self.index is not None:
            return self.index
        if self._auto_index is not None:
            return self._auto_index
        if self.embedder is None:
            return None
        docs = self._documents()
        if docs is None:
            return None
        self._auto_index = BaselineVectorIndex(
            self.embedder,
            chunk_size=self.config.baseline_chunk_size,
            chunk_overlap=self.config.baseline_chunk_overlap,
        ).build(docs)
        return self._auto_index

    def retrieve(self, request: QueryRequest, *, today: date | None = None) -> RetrievalBundle:
        plan = plan_query(request, today=today)
        top_k = max(1, request.options.top_k or self.config.baseline_top_k)
        trace = RetrievalTrace(
            query_plan=plan.as_dict(),
            channels_attempted=["vector_baseline"],
            retrieval_params={
                **self.config.describe(),
                "baseline_chunk_size": self.config.baseline_chunk_size,
                "baseline_chunk_overlap": self.config.baseline_chunk_overlap,
                "baseline_top_k": top_k,
            },
        )
        notices: list[UncertaintyNotice] = []
        index = self._ensure_index()
        retrieval_mode: str
        if index is not None:
            chunks = index.search(plan.question, top_k=top_k)
            retrieval_mode = "baseline_chunk_index"
            trace.retrieval_params["chunking"] = index.config_description
            trace.retrieval_params["source_search_api"] = "baseline_vector_index"
            trace.retrieval_params["vector_search"] = "cosine_similarity"
            trace.retrieval_params["keyword_mixing"] = False
        else:
            use_pure_vector = self.backend.supports_source_chunks_vector()
            if use_pure_vector:
                # Ordinary vector RAG baseline: dedicated pure-vector raw
                # LanceDB search.  Never quietly mix in lexical scoring.
                chunks = self.backend.search_source_chunks_vector(
                    plan.question, top_k=top_k
                )
                source_search_api = "search_source_chunks_vector"
                vector_search = "pure_vector"
                keyword_mixing: bool | str = False
                chunk_mode = "shared_backend_source_chunks_vector"
            else:
                # Legacy shared backends without a dedicated vector method:
                # kept for compatibility, explicitly recorded as not verified
                # to be pure vector search.
                chunks = self.backend.search_source_chunks(
                    plan.question, top_k=top_k, filters=None
                )
                source_search_api = "search_source_chunks"
                vector_search = "legacy_shared_or_hybrid_unverified"
                keyword_mixing = "legacy_backend_method_unverified"
                chunk_mode = "shared_backend_source_chunks"
            retrieval_mode = "shared_source_vector_search"
            try:
                backend_meta = self.backend.index_metadata() or {}
            except Exception:
                backend_meta = {}
            chunking_record: dict[str, Any] = {
                "mode": chunk_mode,
                "source_search_api": source_search_api,
                "vector_search": vector_search,
                "keyword_mixing": keyword_mixing,
                "baseline_chunk_size": self.config.baseline_chunk_size,
                "baseline_chunk_overlap": self.config.baseline_chunk_overlap,
            }
            for key in (
                "chunk_size",
                "chunk_overlap",
                "chunking",
                "embedding",
                "embedding_model",
                "embedding_provider",
                "embedding_dimension",
                "vector_store",
                "vector_store_engine",
                "vector_backend",
                "index_version",
                "wiki_revision",
            ):
                if key in backend_meta:
                    chunking_record[key] = backend_meta[key]
                    trace.retrieval_params.setdefault(key, backend_meta[key])
            trace.retrieval_params["chunking"] = chunking_record
            trace.retrieval_params["source_search_api"] = source_search_api
            trace.retrieval_params["vector_search"] = vector_search
            trace.retrieval_params["keyword_mixing"] = keyword_mixing
            for key in (
                "embedding",
                "embedding_provider",
                "embedding_model",
                "embedding_dimension",
                "vector_store",
                "vector_store_engine",
                "vector_backend",
                "index_version",
                "wiki_revision",
            ):
                if key in backend_meta:
                    trace.retrieval_params[key] = backend_meta[key]
        trace.retrieval_params["retrieval_mode"] = retrieval_mode
        trace.vector_hits = len(chunks)
        if chunks:
            trace.channels_used = ["vector_baseline"]

        evidence: list[Evidence] = []
        filtered_out: list[dict[str, Any]] = []
        for chunk in chunks:
            ev = _evidence_from_chunk(chunk, "vector_baseline")
            evidence.append(ev)
        evidence = _enrich_evidence_from_sources(evidence, self.backend)
        kept_evidence: list[Evidence] = []
        for ev in evidence:
            if ev.validity is not None:
                resolved = ev.validity.determine(plan.query_date, historical=plan.historical)
                ev.validity = resolved
                if resolved.determination == "not_in_force" and not plan.include_superseded:
                    filtered_out.append(
                        {
                            "channel": "vector_baseline",
                            "chunk_id": ev.chunk_id,
                            "reason": "not in force for query date",
                            "validity_note": resolved.note,
                        }
                    )
                    continue
            else:
                ev.validity = ValidityInfo(
                    as_of=plan.query_date,
                    determination="unknown",
                    note="no validity metadata was available for this evidence",
                )
            kept_evidence.append(ev)
        try:
            vector_sources = self.backend.list_sources()
        except Exception:
            vector_sources = []
        vector_anchor = build_query_anchor(
            plan.question,
            plan.provision_numbers,
            regulation_titles=plan.regulation_titles,
            sources=vector_sources,
            historical=plan.historical,
        )
        requirements = build_query_requirements(
            plan.question,
            plan.provision_numbers,
            regulation_titles=plan.regulation_titles,
            sources=vector_sources,
            historical=plan.historical,
        )
        if requirements:
            # Apply the explicit regulation/provision constraints for current
            # AND historical queries; historical anchors keep same-regulation
            # versions that are valid on the query date.
            anchored_kept, anchor_rejected = filter_evidence_for_requirements(
                kept_evidence, requirements
            )
            for rejected_ev, reason in anchor_rejected:
                filtered_out.append(
                    {
                        "channel": "vector_baseline",
                        "chunk_id": rejected_ev.chunk_id,
                        "source_id": rejected_ev.source_id,
                        "provision_number": rejected_ev.provision_number,
                        "reason": f"explicit query anchor mismatch: {reason}",
                    }
                )
            kept_evidence = anchored_kept
            trace.retrieval_params["query_requirements"] = requirement_trace_records(
                requirements
            )
            summary_anchor = _single_query_anchor_summary(requirements)
            if summary_anchor is not None:
                trace.retrieval_params["query_anchor"] = summary_anchor
        elif vector_anchor is not None:
            trace.retrieval_params["query_anchor"] = {
                "identity": vector_anchor.identity,
                "source_ids": sorted(vector_anchor.source_ids),
                "provision_keys": sorted(vector_anchor.provision_keys),
            }
        evidence = _assign_evidence_ids(kept_evidence)
        trace.filtered_out = filtered_out
        if requirements:
            missing_requirements = uncovered_requirements(requirements, evidence)
            missing_keys = {
                (record["regulation"], record["provision_key"])
                for record in requirement_trace_records(missing_requirements)
            }
            covered_requirements = [
                r
                for r in requirements
                if (r.regulation_label, r.provision_key) not in missing_keys
            ]
            trace.retrieval_params["query_coverage"] = {
                "covered": requirement_trace_records(covered_requirements),
                "missing": requirement_trace_records(missing_requirements),
            }
            if missing_requirements:
                notices.append(
                    UncertaintyNotice(
                        kind="evidence_gap",
                        message=requirement_gap_message(
                            requirement_trace_records(missing_requirements)
                        ),
                    )
                )
        if plan.historical:
            notices.append(
                UncertaintyNotice(
                    kind="historical_query",
                    message=(
                        f"Validity was evaluated as of {plan.query_date.isoformat()} "
                        "(historical date requested)."
                    ),
                )
            )
        unknown_refs = [
            ev.evidence_id
            for ev in evidence
            if ev.validity and ev.validity.determination == "unknown" and ev.evidence_id
        ]
        if unknown_refs:
            notices.append(
                UncertaintyNotice(
                    kind="unknown_validity",
                    message=(
                        "Validity could not be confirmed for some retrieved source chunks "
                        f"({', '.join(unknown_refs)}); the answer must state this uncertainty."
                    ),
                    evidence_ids=unknown_refs,
                )
            )
        substantive_evidence = [ev for ev in evidence if ev.is_substantive()]
        if len(substantive_evidence) < self.config.min_evidence:
            notices.append(
                UncertaintyNotice(
                    kind="insufficient_evidence",
                    message=(
                        "Insufficient traceable substantive evidence was retrieved from "
                        "the source corpus; no certain legal conclusion can be provided."
                    ),
                )
            )
        trace.retrieved_evidence = [
            {
                "evidence_id": ev.evidence_id,
                "source_id": ev.source_id,
                "source_title": ev.source_title,
                "regulation_name": ev.regulation_name,
                "provision_number": ev.provision_number,
                "official_url": ev.official_url,
                "location": dict(ev.location),
                "excerpt": ev.excerpt,
                "chunk_id": ev.chunk_id,
                "retrieval_channel": ev.retrieval_channel,
                "score": ev.score,
                "validity": ev.validity.model_dump(mode="json") if ev.validity else None,
                "wiki_page": ev.wiki_page,
                "metadata": dict(ev.metadata),
            }
            for ev in evidence
        ]
        return RetrievalBundle(
            plan=plan,
            evidence=evidence,
            notices=notices,
            trace=trace,
        )
