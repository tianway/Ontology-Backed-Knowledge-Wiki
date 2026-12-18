"""Shared data structures used by the QA and evaluation layers.

These models intentionally mirror the eight core ontology types and the
retrieval payloads exposed by the shared index backend.  The backend adapter
in :mod:`qa.backend` normalises shared backend objects into these records so
the QA package remains decoupled from storage implementation details.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

LegalVersionMode = Literal["current", "historical"]
Approach = Literal["wiki_ssot", "vector_rag"]
AnswerStatus = Literal[
    "answered",
    "answered_with_caveats",
    "insufficient_evidence",
    "conflict",
    "error",
]


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


import re as _re

_DRAFT_PLACEHOLDER_RE = _re.compile(
    r"(UNREVIEWED\s+DRAFT|\bUNREVIEWED\b|NOT\s+VALIDATED|NOT\s+REVIEWED|"
    r"未审核草稿|待审核草稿|草稿占位|占位答案|待验证|待核实|待填写|待补充|"
    r"REPLACE\s+ME|\bPLACEHOLDER\b|\bTBD\b|\bTODO\b)",
    _re.IGNORECASE,
)


def is_draft_placeholder_text(value: str | None) -> bool:
    """Detect template/draft placeholder reference answers that are not reviewed."""
    text = str(value or "").strip()
    if not text:
        return True
    return bool(_DRAFT_PLACEHOLDER_RE.search(text))


class ValidityInfo(BaseModel):
    """Validity metadata attached to a source, provision or claim."""

    status: str | None = None
    effective_from: date | None = None
    effective_to: date | None = None
    as_of: date | None = None
    determination: Literal["in_force", "not_in_force", "unknown"] | None = None
    note: str | None = None

    @field_validator("status", mode="before")
    @classmethod
    def _clean_status(cls, value: Any) -> Any:
        if value is None:
            return None
        return str(value).strip().lower() or None

    def determine(self, query_date: date, *, historical: bool) -> "ValidityInfo":
        """Return a copy with validity resolved for ``query_date``.

        Rules:
        - A recorded ``effective_from`` in the future or ``effective_to`` on/before
          the query date always means ``not_in_force`` for that date.
        - Draft status is never in force.
        - A complete recorded interval (both dates) is authoritative for dates
          inside the interval.
        - Known inactive statuses (repealed/abolished/expired/...) are never
          upgraded to in-force just because only a start date exists; for a
          current query they are ``not_in_force``. For a historical query the
          missing end date cannot be reconstructed, so dates on/after the start
          are ``unknown`` (unless a full interval was recorded).
        - An active status with a start date and no end date is open-ended: at
          or after the start date it is in force. An active status with no dates
          is in force for a current query (noting missing dates), but unknown for
          a historical query.
        - Everything else is ``unknown`` and must be surfaced to the user.
        """
        status = self.status
        draft_statuses = {
            "draft",
            "草案",
            "草稿",
            "征求意见稿",
            "draft_version",
        }
        inactive_statuses = {
            "repealed",
            "abolished",
            "expired",
            "invalid",
            "void",
            "superseded",
            "withdrawn",
            "amended",
            "not_yet_effective",
            "not effective",
            "rejected",
            "revoked",
            "annulled",
            "废止",
            "失效",
            "已废止",
            "已失效",
            "已修订",
            "已修改",
            "已撤销",
            "已作废",
            "撤销",
            "作废",
        }
        active_statuses = {
            "effective",
            "in_force",
            "in force",
            "valid",
            "current",
            "active",
            "现行有效",
            "有效",
            "施行",
            "已生效",
            "生效",
            "现行",
        }

        note_parts: list[str] = []
        determination: Literal["in_force", "not_in_force", "unknown"]
        has_from = self.effective_from is not None
        has_to = self.effective_to is not None
        complete_interval = has_from and has_to

        if has_from and query_date < self.effective_from:  # type: ignore[operator]
            determination = "not_in_force"
            note_parts.append(
                f"not yet effective on {query_date.isoformat()} "
                f"(effective from {self.effective_from.isoformat()})"  # type: ignore[union-attr]
            )
        elif has_to and query_date >= self.effective_to:  # type: ignore[operator]
            determination = "not_in_force"
            note_parts.append(
                f"no longer in force on {query_date.isoformat()} "
                f"(effective to {self.effective_to.isoformat()})"  # type: ignore[union-attr]
            )
        elif status in draft_statuses:
            determination = "not_in_force"
            note_parts.append(
                f"recorded validity status is '{status}' (draft material is not in force)"
            )
        elif complete_interval:
            # Recorded complete interval and query date falls inside it.
            determination = "in_force"
            note_parts.append(
                f"in force on {query_date.isoformat()} within recorded effective "
                f"interval {self.effective_from.isoformat()} to "  # type: ignore[union-attr]
                f"{self.effective_to.isoformat()}"  # type: ignore[union-attr]
            )
        elif status in active_statuses:
            if has_from:
                determination = "in_force"
                note_parts.append(
                    "effective end date is not recorded; the recorded active status "
                    "is treated as open-ended from the effective start date"
                )
            elif has_to:
                if historical:
                    determination = "unknown"
                    note_parts.append(
                        "effective start date is not recorded, so historical validity "
                        f"on {query_date.isoformat()} cannot be confirmed"
                    )
                else:
                    determination = "in_force"
                    note_parts.append(
                        "effective start date not recorded; validity is based on the "
                        "recorded current active status"
                    )
            else:
                if historical:
                    determination = "unknown"
                    note_parts.append(
                        "effective dates are not recorded, so historical validity "
                        f"on {query_date.isoformat()} cannot be confirmed"
                    )
                else:
                    determination = "in_force"
                    note_parts.append(
                        "effective dates are not recorded; validity is based on the "
                        "recorded current status"
                    )
        elif status in inactive_statuses:
            if historical:
                determination = "unknown"
                if has_from:
                    note_parts.append(
                        f"recorded validity status is '{status}' but the effective end "
                        "date is not recorded, so historical validity on "
                        f"{query_date.isoformat()} cannot be confirmed"
                    )
                elif has_to:
                    note_parts.append(
                        f"recorded validity status is '{status}' but the effective start "
                        "date is not recorded, so historical validity on "
                        f"{query_date.isoformat()} cannot be confirmed"
                    )
                else:
                    note_parts.append(
                        f"recorded validity status is '{status}' with no effective dates; "
                        f"historical validity on {query_date.isoformat()} cannot be confirmed"
                    )
            else:
                determination = "not_in_force"
                note_parts.append(f"recorded validity status is '{status}'")
        else:
            determination = "unknown"
            if historical:
                note_parts.append(
                    "validity status or effective dates are incomplete, so historical "
                    f"validity on {query_date.isoformat()} cannot be confirmed"
                )
            elif has_from or has_to:
                note_parts.append(
                    "validity status is not recorded and effective dates are incomplete"
                )
            else:
                note_parts.append("validity status and effective dates are not recorded")

        if self.note:
            note_parts.append(self.note)
        return ValidityInfo(
            status=self.status,
            effective_from=self.effective_from,
            effective_to=self.effective_to,
            as_of=query_date,
            determination=determination,
            note="; ".join(note_parts) or None,
        )


class Evidence(BaseModel):
    """A single piece of supporting evidence with a source location."""

    evidence_id: str | None = None
    source_id: str | None = None
    source_title: str | None = None
    regulation_name: str | None = None
    provision_number: str | None = None
    official_url: str | None = None
    excerpt: str | None = None
    location: dict[str, Any] = Field(default_factory=dict)
    wiki_page: str | None = None
    chunk_id: str | None = None
    validity: ValidityInfo | None = None
    retrieval_channel: str | None = None
    score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def has_source_provenance(self) -> bool:
        """True when the evidence is tied to an identifiable original source."""
        return bool(
            (self.source_id and str(self.source_id).strip())
            or (self.official_url and str(self.official_url).strip())
        )

    def has_original_location(self) -> bool:
        """True when the evidence points to a location in the original text."""
        if self.provision_number and str(self.provision_number).strip():
            return True
        for value in (self.location or {}).values():
            if value is None:
                continue
            if isinstance(value, str):
                if value.strip():
                    return True
            elif isinstance(value, (list, dict, tuple, set)):
                if value:
                    return True
            else:
                return True
        return False

    def is_substantive(self) -> bool:
        """Traceable support: original source provenance plus original location.

        Unsourced Wiki self-descriptions (wiki_page only), Wiki context items
        and graph relations that carry no original-text location are not
        substantive support.
        """
        if self.metadata.get("wiki_context_only") or self.metadata.get(
            "unverified_source_excerpt"
        ):
            return False
        return self.has_source_provenance() and self.has_original_location()

    def display_title(self) -> str:
        return self.regulation_name or self.source_title or self.source_id or "unknown source"

    def location_text(self) -> str:
        parts: list[str] = []
        if self.provision_number:
            parts.append(str(self.provision_number))
        for key in ("page", "page_number", "heading", "section", "paragraph"):
            value = self.location.get(key)
            if value not in (None, ""):
                parts.append(f"{key} {value}")
        if not parts and self.location:
            parts.append(", ".join(f"{k}={v}" for k, v in self.location.items() if v is not None))
        return ", ".join(parts)

    def has_location(self) -> bool:
        return bool(
            self.provision_number
            or any(
                self.location.get(k) not in (None, "")
                for k in ("page", "page_number", "heading", "section", "paragraph", "char_start")
            )
            or self.wiki_page
            or self.chunk_id
        )


class WikiClaim(BaseModel):
    """A claim parsed from a compiled Wiki page."""

    claim_id: str
    text: str
    page_id: str | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    validity: ValidityInfo | None = None
    status: str | None = None
    conflict_group: str | None = None
    conflicts_with: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class WikiPageRecord(BaseModel):
    """A compiled Wiki page returned by the shared index."""

    page_id: str
    title: str
    page_type: str = "concept"
    path: str | None = None
    frontmatter: dict[str, Any] = Field(default_factory=dict)
    body: str = ""
    wikilinks: list[str] = Field(default_factory=list)
    claims: list[WikiClaim] = Field(default_factory=list)
    validity: ValidityInfo | None = None
    score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class SourceChunkRecord(BaseModel):
    """A raw source chunk (or wiki chunk) returned by retrieval."""

    chunk_id: str
    source_id: str | None = None
    text: str
    location: dict[str, Any] = Field(default_factory=dict)
    source_title: str | None = None
    regulation_name: str | None = None
    provision_number: str | None = None
    official_url: str | None = None
    wiki_page: str | None = None
    validity: ValidityInfo | None = None
    score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class GraphFact(BaseModel):
    subject: str
    subject_type: str | None = None
    relation: str
    object: str
    object_type: str | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class GraphPath(BaseModel):
    nodes: list[str] = Field(default_factory=list)
    relations: list[str] = Field(default_factory=list)
    facts: list[GraphFact] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class GraphQuery(BaseModel):
    """Controlled graph query request understood by the shared graph API."""

    query_type: Literal["relations", "multi_hop", "entity", "provision_lookup"] = "relations"
    entity: str
    entity_type: str | None = None
    relations: list[str] = Field(default_factory=list)
    hops: int = 1
    filters: dict[str, Any] = Field(default_factory=dict)
    limit: int = 25


class GraphResult(BaseModel):
    facts: list[GraphFact] = Field(default_factory=list)
    paths: list[GraphPath] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class QueryOptions(BaseModel):
    query_date: date | None = None
    is_fictional_case: bool | None = None
    force_version_comparison: bool = False
    top_k: int = 8
    graph_hops: int = 2
    include_superseded: bool = False
    extra: dict[str, Any] = Field(default_factory=dict)


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    options: QueryOptions = Field(default_factory=QueryOptions)

    @field_validator("question")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be blank")
        return value


class ConflictInfo(BaseModel):
    conflict_id: str
    subject: str | None = None
    claim_ids: list[str] = Field(default_factory=list)
    description: str
    evidence: list[Evidence] = Field(default_factory=list)


class UncertaintyNotice(BaseModel):
    kind: Literal[
        "conflict",
        "unknown_validity",
        "insufficient_evidence",
        "unsupported_claim",
        "evidence_gap",
        "historical_query",
    ]
    message: str
    evidence_ids: list[str] = Field(default_factory=list)
    claim_ids: list[str] = Field(default_factory=list)


class ModelInfo(BaseModel):
    provider: str | None = None
    model: str | None = None
    model_version: str | None = None
    temperature: float | None = None
    prompt_version: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class AnswerClaim(BaseModel):
    claim_id: str
    text: str
    kind: str = "finding"
    section: str | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    supported: bool = True
    requires_verification: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class CaseAnalysis(BaseModel):
    applicable_basis: list[AnswerClaim] = Field(default_factory=list)
    key_facts: list[AnswerClaim] = Field(default_factory=list)
    facts_to_verify: list[AnswerClaim] = Field(default_factory=list)
    procedure_requirements: list[AnswerClaim] = Field(default_factory=list)
    available_courses_of_action: list[AnswerClaim] = Field(default_factory=list)
    concrete_steps: list[AnswerClaim] = Field(default_factory=list)


class RetrievalTrace(BaseModel):
    channels_attempted: list[str] = Field(default_factory=list)
    channels_used: list[str] = Field(default_factory=list)
    concept_hits: int = 0
    graph_hits: int = 0
    hybrid_hits: int = 0
    vector_hits: int = 0
    filtered_out: list[dict[str, Any]] = Field(default_factory=list)
    query_plan: dict[str, Any] = Field(default_factory=dict)
    retrieval_params: dict[str, Any] = Field(default_factory=dict)
    retrieved_evidence: list[dict[str, Any]] = Field(default_factory=list)


class Answer(BaseModel):
    question: str
    approach: Approach
    status: AnswerStatus
    summary: str
    claims: list[AnswerClaim] = Field(default_factory=list)
    case_analysis: CaseAnalysis | None = None
    notices: list[UncertaintyNotice] = Field(default_factory=list)
    citations: list[Evidence] = Field(default_factory=list)
    query_date: date
    historical_query: bool = False
    legal_version_mode: LegalVersionMode = "current"
    index_metadata: dict[str, Any] = Field(default_factory=dict)
    model: ModelInfo | None = None
    prompt_version: str | None = None
    retrieval: RetrievalTrace = Field(default_factory=RetrievalTrace)
    error: str | None = None
    created_at: datetime = Field(default_factory=utcnow)

    def evidence_gaps(self) -> list[UncertaintyNotice]:
        return [n for n in self.notices if n.kind in {"insufficient_evidence", "evidence_gap"}]

    def conflicts(self) -> list[UncertaintyNotice]:
        return [n for n in self.notices if n.kind == "conflict"]

    def unknown_validity(self) -> list[UncertaintyNotice]:
        return [n for n in self.notices if n.kind == "unknown_validity"]

    @model_validator(mode="after")
    def _citations_are_claims_evidence(self) -> "Answer":
        if not self.citations:
            seen: dict[str, Evidence] = {}
            for claim in self.claims:
                for ev in claim.evidence:
                    key = ev.evidence_id or ev.chunk_id or f"{ev.source_id}:{ev.provision_number}:{ev.excerpt}"
                    seen.setdefault(key, ev)
            if seen:
                self.citations = list(seen.values())
        return self


class EvaluationEvidenceSpec(BaseModel):
    source_id: str | None = None
    regulation_name: str | None = None
    provision_number: str | None = None
    official_url: str | None = None
    location: dict[str, Any] = Field(default_factory=dict)
    excerpt: str | None = None

    @staticmethod
    def _nonblank(value: Any) -> bool:
        if value is None:
            return False
        if isinstance(value, str):
            return bool(value.strip())
        if isinstance(value, dict):
            return any(
                EvaluationEvidenceSpec._nonblank(item) for item in value.values()
            )
        if isinstance(value, (list, tuple, set)):
            return any(EvaluationEvidenceSpec._nonblank(item) for item in value)
        return True

    def has_source_identifier(self) -> bool:
        return any(
            self._nonblank(value)
            for value in (self.source_id, self.regulation_name, self.official_url)
        )

    def has_traceable_detail(self) -> bool:
        return any(
            self._nonblank(value)
            for value in (self.provision_number, self.location, self.excerpt)
        )

    def is_blank(self) -> bool:
        return not self.has_source_identifier() and not self.has_traceable_detail()


class EvaluationQuestion(BaseModel):
    id: str
    question: str
    category: Literal[
        "provision_lookup",
        "version_comparison",
        "multi_hop",
        "cross_document",
        "fictional_case",
        "concept",
    ]
    expected_answer: str
    expected_evidence: list[EvaluationEvidenceSpec] = Field(default_factory=list)
    expected_cross_document_count: int | None = None
    expected_uncertainty: str | None = None
    query_date: date | None = None
    is_cross_document: bool = False
    review_status: Literal["pending", "approved", "rejected"] = "pending"
    reviewer: str | None = None
    reviewed_at: datetime | None = None
    notes: str | None = None
    scenario_facts: list[str] = Field(default_factory=list)
    expected_sections: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("id", "question", "expected_answer")
    @classmethod
    def _required_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value

    @model_validator(mode="after")
    def _approved_requires_review_metadata(self) -> "EvaluationQuestion":
        if self.review_status == "approved":
            if not self.expected_evidence:
                raise ValueError(
                    f"approved question {self.id!r} must list expected_evidence"
                )
            for idx, spec in enumerate(self.expected_evidence):
                if spec.is_blank():
                    raise ValueError(
                        f"approved question {self.id!r} expected_evidence[{idx}] "
                        "must identify source and location details, not be empty"
                    )
                if not spec.has_source_identifier():
                    raise ValueError(
                        f"approved question {self.id!r} expected_evidence[{idx}] "
                        "must identify a source (source_id, regulation_name or official_url)"
                    )
            if not (self.reviewer and self.reviewer.strip()):
                raise ValueError(
                    f"approved question {self.id!r} must record reviewer and reviewed_at"
                )
            if self.reviewed_at is None:
                raise ValueError(
                    f"approved question {self.id!r} must record reviewer and reviewed_at"
                )
            if is_draft_placeholder_text(self.expected_answer):
                raise ValueError(
                    f"approved question {self.id!r} must not use a draft placeholder "
                    "expected_answer; replace it with a reviewed reference answer"
                )
        return self

    @model_validator(mode="after")
    def _cross_document_count(self) -> "EvaluationQuestion":
        if self.expected_cross_document_count is None and self.is_cross_document:
            sources = {
                (e.source_id or e.regulation_name)
                for e in self.expected_evidence
                if e.source_id or e.regulation_name
            }
            if sources:
                self.expected_cross_document_count = len(sources)
        return self
