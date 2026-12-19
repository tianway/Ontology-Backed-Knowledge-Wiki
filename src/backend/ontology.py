"""Ontology schema: the eight core entity types and allowed relations.

The Pydantic models here are the single definition of the ontology used by
Wiki validation, the Wiki compiler and the graph projection.  Localized names
may appear in the UI/Wiki; canonical ``type`` values and relation names remain
English identifiers.

Core types: Regulation, Provision, Concept, Procedure, Claim, Source,
Jurisdiction, Scenario.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from . import ONTOLOGY_VERSION
from . import ids as stable_ids

JURISDICTION_CODES = ("national", "shaanxi")
JURISDICTION_NAMES = {"national": "国家", "shaanxi": "陕西省"}

ValidityStatus = Literal["effective", "amended", "repealed", "draft", "unknown"]
DocumentType = Literal[
    "law",
    "administrative_regulation",
    "local_regulation",
    "regulation",
    "administrative_normative_document",
    "procedure_guidance",
    "judicial_interpretation",
    "other",
]
ParseStatus = Literal["ok", "partial", "failed"]
OcrStatus = Literal["not_needed", "applied", "partial", "failed"]
ClaimStatus = Literal["supported", "partial", "conflict", "unknown_validity", "insufficient_evidence"]
PageType = Literal["source", "concept", "procedure", "scenario"]
EntityTypeName = Literal[
    "Regulation", "Provision", "Concept", "Procedure", "Claim", "Source", "Jurisdiction", "Scenario"
]
ENTITY_TYPES: tuple[str, ...] = (
    "Regulation",
    "Provision",
    "Concept",
    "Procedure",
    "Claim",
    "Source",
    "Jurisdiction",
    "Scenario",
)

_VALIDITY_ALIASES = {
    "effective": "effective",
    "in_force": "effective",
    "in force": "effective",
    "current": "effective",
    "valid": "effective",
    "active": "effective",
    "现行有效": "effective",
    "有效": "effective",
    "施行": "effective",
    "已生效": "effective",
    "amended": "amended",
    "revised": "amended",
    "已修订": "amended",
    "修订": "amended",
    "修正": "amended",
    "repealed": "repealed",
    "abolished": "repealed",
    "expired": "repealed",
    "invalid": "repealed",
    "superseded": "repealed",
    "withdrawn": "repealed",
    "废止": "repealed",
    "已废止": "repealed",
    "失效": "repealed",
    "已失效": "repealed",
    "draft": "draft",
    "proposed": "draft",
    "草案": "draft",
    "征求意见": "draft",
    "unknown": "unknown",
    "unclear": "unknown",
    "未知": "unknown",
    "待确认": "unknown",
    "": "unknown",
}

_DOC_TYPE_ALIASES = {
    "law": "law",
    "法律": "law",
    "administrative_regulation": "administrative_regulation",
    "行政法规": "administrative_regulation",
    "local_regulation": "local_regulation",
    "地方性法规": "local_regulation",
    "regulation": "regulation",
    "法规": "regulation",
    "规章": "regulation",
    "administrative_normative_document": "administrative_normative_document",
    "规范性文件": "administrative_normative_document",
    "行政规范性文件": "administrative_normative_document",
    "procedure_guidance": "procedure_guidance",
    "办事指南": "procedure_guidance",
    "政务服务": "procedure_guidance",
    "judicial_interpretation": "judicial_interpretation",
    "司法解释": "judicial_interpretation",
    "other": "other",
    "其他": "other",
}


def normalize_validity_status(value: Any) -> ValidityStatus:
    if value is None:
        return "unknown"
    key = str(value).strip().lower()
    if key in _VALIDITY_ALIASES:
        return _VALIDITY_ALIASES[key]  # type: ignore[return-value]
    # Try a non-lowercased Chinese lookup as well.
    raw = str(value).strip()
    if raw in _VALIDITY_ALIASES:
        return _VALIDITY_ALIASES[raw]  # type: ignore[return-value]
    return "unknown"


def normalize_document_type(value: Any) -> DocumentType:
    if value is None:
        return "other"
    key = str(value).strip().lower()
    if key in _DOC_TYPE_ALIASES:
        return _DOC_TYPE_ALIASES[key]  # type: ignore[return-value]
    raw = str(value).strip()
    if raw in _DOC_TYPE_ALIASES:
        return _DOC_TYPE_ALIASES[raw]  # type: ignore[return-value]
    return "other"


def normalize_jurisdiction(value: Any, *, default: str | None = None) -> str | None:
    if value is None:
        return default
    key = str(value).strip().lower()
    aliases = {
        "national": "national",
        "china": "national",
        "prc": "national",
        "国家": "national",
        "国家级": "national",
        "全国": "national",
        "中央": "national",
        "shaanxi": "shaanxi",
        "shaanxi province": "shaanxi",
        "陕西省": "shaanxi",
        "陕西": "shaanxi",
        "省": "shaanxi",
        "both": "both",
    }
    if key in aliases:
        return aliases[key]
    raw = str(value).strip()
    if raw in aliases:
        return aliases[raw]
    return default if default is not None else key


def parse_date_value(value: Any) -> date | None:
    """Parse ISO / Chinese date strings used in metadata and frontmatter."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text or text.lower() in {"unknown", "n/a", "null", "none", "未知"}:
        return None
    match = re.match(r"^(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日?", text)
    if match:
        return date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
    match = re.match(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", text)
    if match:
        return date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
    if re.match(r"^\d{8}$", text):
        return date(int(text[:4]), int(text[4:6]), int(text[6:8]))
    raise ValueError(f"Unrecognized date value: {value!r}")


def format_date(value: date | datetime | str | None) -> str | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    parsed = parse_date_value(value)
    return parsed.isoformat() if parsed else None


def validate_effective_dates(effective_from: date | None, effective_to: date | None) -> None:
    """Reject empty or inverted validity intervals (``effective_to`` is exclusive)."""
    if effective_from is not None and effective_to is not None and effective_to <= effective_from:
        raise ValueError("effective_to must be strictly later than effective_from")


class SourceLocation(BaseModel):
    """Location in an original source document (page, heading, paragraph, ...)."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    page: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    heading: str | None = None
    section: str | None = None
    paragraph: int | None = Field(default=None, ge=1)
    provision_number: str | None = None
    char_start: int | None = Field(default=None, ge=0)
    char_end: int | None = Field(default=None, ge=0)
    line_start: int | None = Field(default=None, ge=1)
    line_end: int | None = Field(default=None, ge=1)
    ocr: bool = False
    description: str | None = None

    @field_validator("heading", "section", "provision_number", "description", mode="before")
    @classmethod
    def _clean_optional_text(cls, value: Any) -> Any:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    @model_validator(mode="after")
    def _check_ranges(self) -> "SourceLocation":
        if self.char_start is not None and self.char_end is not None and self.char_end < self.char_start:
            raise ValueError("char_end must be >= char_start")
        if self.page is not None and self.page_end is not None and self.page_end < self.page:
            raise ValueError("page_end must be >= page")
        if self.line_start is not None and self.line_end is not None and self.line_end < self.line_start:
            raise ValueError("line_end must be >= line_start")
        return self

    def has_locator(self) -> bool:
        return any(
            value not in (None, "")
            for value in (
                self.page,
                self.page_end,
                self.heading,
                self.section,
                self.paragraph,
                self.provision_number,
                self.char_start,
                self.char_end,
                self.line_start,
                self.line_end,
                self.description,
            )
        )

    def location_text(self) -> str:
        parts: list[str] = []
        if self.provision_number:
            parts.append(self.provision_number)
        if self.page is not None:
            if self.page_end and self.page_end != self.page:
                parts.append(f"pages {self.page}-{self.page_end}")
            else:
                parts.append(f"page {self.page}")
        if self.heading:
            parts.append(f"heading {self.heading}")
        if self.section:
            parts.append(f"section {self.section}")
        if self.paragraph is not None:
            parts.append(f"paragraph {self.paragraph}")
        if self.char_start is not None and self.char_end is not None:
            parts.append(f"chars {self.char_start}-{self.char_end}")
        if self.description:
            parts.append(self.description)
        return ", ".join(parts) or "unlocated"

    def compact(self) -> dict[str, Any]:
        return {k: v for k, v in self.model_dump(exclude_none=True).items() if v not in (None, "", False)}


class Validity(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    status: ValidityStatus = "unknown"
    effective_from: date | None = None
    effective_to: date | None = None
    note: str | None = None

    @field_validator("status", mode="before")
    @classmethod
    def _normalize_status(cls, value: Any) -> Any:
        return normalize_validity_status(value)

    @field_validator("effective_from", "effective_to", mode="before")
    @classmethod
    def _parse_dates(cls, value: Any) -> Any:
        if value is None or value == "":
            return None
        return parse_date_value(value)

    @model_validator(mode="after")
    def _check_dates(self) -> "Validity":
        validate_effective_dates(self.effective_from, self.effective_to)
        return self

    def is_in_force(self, as_of: date) -> bool | None:
        """Return True/False when determinable, None when validity is unknown."""
        if self.effective_from is not None and as_of < self.effective_from:
            return False
        if self.effective_to is not None and as_of >= self.effective_to:
            return False
        if self.effective_from is not None or self.effective_to is not None:
            return True
        if self.status == "effective":
            return True
        if self.status in {"repealed", "draft"}:
            return False
        return None

    def compact(self) -> dict[str, Any]:
        data: dict[str, Any] = {"status": self.status}
        if self.effective_from:
            data["effective_from"] = self.effective_from.isoformat()
        if self.effective_to:
            data["effective_to"] = self.effective_to.isoformat()
        if self.note:
            data["note"] = self.note
        return data


class EvidenceRef(BaseModel):
    """A claim's evidence pointer into an original source document."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    source_id: str = Field(min_length=1)
    provision_number: str | None = None
    location: SourceLocation = Field(default_factory=SourceLocation)
    excerpt: str | None = None
    page_id: str | None = None

    @field_validator("source_id")
    @classmethod
    def _non_blank_source(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("evidence.source_id must not be blank")
        return value

    @field_validator("location", mode="before")
    @classmethod
    def _coerce_location(cls, value: Any) -> Any:
        if value is None:
            return {}
        if isinstance(value, str):
            return {"description": value}
        return value

    @model_validator(mode="after")
    def _require_location(self) -> "EvidenceRef":
        if not (self.location.has_locator() or self.provision_number):
            raise ValueError(
                "evidence must reference a location in the original text "
                "(page, heading, paragraph, provision_number or character offset)"
            )
        return self

    def compact(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "source_id": self.source_id,
            "location": self.location.compact(),
        }
        if self.provision_number:
            data["provision_number"] = self.provision_number
        if self.excerpt:
            data["excerpt"] = self.excerpt
        if self.page_id:
            data["page_id"] = self.page_id
        return data


# ---------------------------------------------------------------------------
# Allowed relations: relation name -> (subject type, object type)
# ---------------------------------------------------------------------------

RELATION_SPECS: dict[str, tuple[str, str]] = {
    "DOCUMENTS": ("Source", "Regulation"),
    "HAS_PROVISION": ("Regulation", "Provision"),
    "APPLIES_IN": ("Regulation", "Jurisdiction"),
    "AMENDS": ("Regulation", "Regulation"),
    "REPEALS": ("Regulation", "Regulation"),
    "SUPERSEDES": ("Regulation", "Regulation"),
    "BASED_ON": ("Regulation", "Regulation"),
    "DEFINES": ("Provision", "Concept"),
    "MENTIONS": ("Provision", "Concept"),
    "GOVERNS": ("Provision", "Procedure"),
    "REQUIRES": ("Procedure", "Provision"),
    "GOVERNED_BY": ("Procedure", "Regulation"),
    "PROCEDURE_APPLIES_IN": ("Procedure", "Jurisdiction"),
    "SCENARIO_GOVERNED_BY": ("Scenario", "Regulation"),
    "SCENARIO_USES_PROCEDURE": ("Scenario", "Procedure"),
    "SCENARIO_INVOLVES": ("Scenario", "Concept"),
    "SCENARIO_APPLIES_IN": ("Scenario", "Jurisdiction"),
    "SUPPORTED_BY": ("Claim", "Provision"),
    "ABOUT_CONCEPT": ("Claim", "Concept"),
    "ABOUT_PROCEDURE": ("Claim", "Procedure"),
    "ABOUT_REGULATION": ("Claim", "Regulation"),
    "ABOUT_SCENARIO": ("Claim", "Scenario"),
    "RELATED_TO": ("Concept", "Concept"),
    "RELATED_PROCEDURE": ("Concept", "Procedure"),
    "PROCEDURE_RELATED_CONCEPT": ("Procedure", "Concept"),
}

RELATION_DESCRIPTIONS: dict[str, str] = {
    "DOCUMENTS": "Source document contains or establishes a Regulation.",
    "HAS_PROVISION": "Regulation contains a structured Provision.",
    "APPLIES_IN": "Regulation applies in a Jurisdiction.",
    "AMENDS": "Regulation amends another Regulation.",
    "REPEALS": "Regulation repeals another Regulation.",
    "SUPERSEDES": "Regulation supersedes an earlier Regulation.",
    "BASED_ON": "Regulation is based on a higher-level Regulation.",
    "DEFINES": "Provision defines a Concept.",
    "MENTIONS": "Provision mentions a Concept.",
    "GOVERNS": "Provision governs a Procedure.",
    "REQUIRES": "Procedure requires a Provision.",
    "GOVERNED_BY": "Procedure is governed by a Regulation.",
    "PROCEDURE_APPLIES_IN": "Procedure applies in a Jurisdiction.",
    "SCENARIO_GOVERNED_BY": "Scenario is governed by a Regulation.",
    "SCENARIO_USES_PROCEDURE": "Scenario involves a Procedure.",
    "SCENARIO_INVOLVES": "Scenario involves a Concept.",
    "SCENARIO_APPLIES_IN": "Scenario applies in a Jurisdiction.",
    "SUPPORTED_BY": "Claim is supported by a Provision.",
    "ABOUT_CONCEPT": "Claim is about a Concept.",
    "ABOUT_PROCEDURE": "Claim is about a Procedure.",
    "ABOUT_REGULATION": "Claim is about a Regulation.",
    "ABOUT_SCENARIO": "Claim is about a Scenario.",
    "RELATED_TO": "Concept is related to another Concept.",
    "RELATED_PROCEDURE": "Concept is related to a Procedure.",
    "PROCEDURE_RELATED_CONCEPT": "Procedure is related to a Concept.",
}

ALLOWED_RELATIONS = RELATION_SPECS


def normalize_relation_name(relation: str) -> str:
    return re.sub(r"[\s\-]+", "_", str(relation or "").strip()).upper()


def is_allowed_relation(relation: str, subject_type: str, object_type: str) -> bool:
    spec = RELATION_SPECS.get(normalize_relation_name(relation))
    if not spec:
        return False
    return spec == (subject_type, object_type)


def relation_triples() -> list[tuple[str, str, str]]:
    return [(name, spec[0], spec[1]) for name, spec in RELATION_SPECS.items()]


def relation_error(relation: str, subject_type: str, object_type: str) -> str:
    name = normalize_relation_name(relation)
    spec = RELATION_SPECS.get(name)
    if not spec:
        return (
            f"unknown relation {relation!r}; allowed relations: "
            f"{', '.join(sorted(RELATION_SPECS))}"
        )
    return (
        f"relation {name} requires ({spec[0]} -> {spec[1]}), "
        f"got ({subject_type} -> {object_type})"
    )


# ---------------------------------------------------------------------------
# Entity models
# ---------------------------------------------------------------------------


class OntologyEntity(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    id: str = Field(min_length=1)
    type: str
    ontology_version: str = ONTOLOGY_VERSION

    @field_validator("id")
    @classmethod
    def _non_blank_id(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("id must not be blank")
        return value


class Source(OntologyEntity):
    type: Literal["Source"] = "Source"
    title: str = Field(min_length=1)
    local_file: str | None = None
    extracted_text: str | None = None
    format: str | None = None
    sha256: str | None = None
    official_url: str | None = None
    issuing_authority: str | None = None
    publication_date: date | None = None
    jurisdiction: str = "national"
    document_type: str = "other"
    validity_status: ValidityStatus = "unknown"
    effective_from: date | None = None
    effective_to: date | None = None
    fetched_at: str | None = None
    imported_at: str | None = None
    parse_status: ParseStatus = "ok"
    ocr_status: OcrStatus = "not_needed"
    chunk_count: int = 0
    provision_count: int = 0
    origin: str = "local"
    tags: list[str] = Field(default_factory=list)

    @field_validator("publication_date", "effective_from", "effective_to", mode="before")
    @classmethod
    def _dates(cls, value: Any) -> Any:
        if value is None or value == "":
            return None
        return parse_date_value(value)

    @field_validator("validity_status", mode="before")
    @classmethod
    def _status(cls, value: Any) -> Any:
        return normalize_validity_status(value)

    @field_validator("jurisdiction", mode="before")
    @classmethod
    def _jurisdiction(cls, value: Any) -> Any:
        return normalize_jurisdiction(value, default="national") or "national"

    @field_validator("document_type", mode="before")
    @classmethod
    def _doc_type(cls, value: Any) -> Any:
        return normalize_document_type(value)

    @model_validator(mode="after")
    def _check_effective_dates(self) -> "Source":
        validate_effective_dates(self.effective_from, self.effective_to)
        return self

    @classmethod
    def create_id(cls, sha256_hex: str) -> str:
        return stable_ids.stable_source_id(sha256_hex)


class Jurisdiction(OntologyEntity):
    type: Literal["Jurisdiction"] = "Jurisdiction"
    code: str = Field(min_length=1)
    name: str = Field(min_length=1)
    level: Literal["national", "provincial"] = "national"

    @classmethod
    def create_id(cls, code: str) -> str:
        return stable_ids.stable_jurisdiction_id(code)


class Provision(OntologyEntity):
    type: Literal["Provision"] = "Provision"
    regulation_id: str = Field(min_length=1)
    number: str = Field(min_length=1)
    text: str = Field(min_length=1)
    heading: str | None = None
    order: int = 0
    source_id: str | None = None
    location: SourceLocation = Field(default_factory=SourceLocation)

    @field_validator("number", "text")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value

    @classmethod
    def create_id(cls, regulation_id: str, number: str) -> str:
        return stable_ids.stable_provision_id(regulation_id, number)


class Regulation(OntologyEntity):
    type: Literal["Regulation"] = "Regulation"
    title: str = Field(min_length=1)
    short_title: str | None = None
    document_type: str = "other"
    issuing_authority: str | None = None
    jurisdiction: str = "national"
    publication_date: date | None = None
    effective_from: date | None = None
    effective_to: date | None = None
    validity_status: ValidityStatus = "unknown"
    official_url: str | None = None
    source_id: str | None = None
    version_label: str | None = None
    provisions: list[Provision] = Field(default_factory=list)

    @field_validator("publication_date", "effective_from", "effective_to", mode="before")
    @classmethod
    def _dates(cls, value: Any) -> Any:
        if value is None or value == "":
            return None
        return parse_date_value(value)

    @field_validator("validity_status", mode="before")
    @classmethod
    def _status(cls, value: Any) -> Any:
        return normalize_validity_status(value)

    @field_validator("jurisdiction", mode="before")
    @classmethod
    def _jurisdiction(cls, value: Any) -> Any:
        return normalize_jurisdiction(value, default="national") or "national"

    @model_validator(mode="after")
    def _check_effective_dates(self) -> "Regulation":
        validate_effective_dates(self.effective_from, self.effective_to)
        return self

    @classmethod
    def create_id(cls, title: str, **kwargs: Any) -> str:
        return stable_ids.stable_regulation_id(title, **kwargs)


class Concept(OntologyEntity):
    type: Literal["Concept"] = "Concept"
    title: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    summary: str | None = None
    jurisdiction: str = "both"
    source_ids: list[str] = Field(default_factory=list)
    related_concepts: list[str] = Field(default_factory=list)
    related_procedures: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)

    @classmethod
    def create_id(cls, title: str) -> str:
        return stable_ids.stable_concept_id(title)


class Procedure(OntologyEntity):
    type: Literal["Procedure"] = "Procedure"
    title: str = Field(min_length=1)
    summary: str | None = None
    jurisdiction: str = "both"
    source_ids: list[str] = Field(default_factory=list)
    steps: list[str] = Field(default_factory=list)
    requirements: list[str] = Field(default_factory=list)
    related_concepts: list[str] = Field(default_factory=list)
    regulation_ids: list[str] = Field(default_factory=list)

    @classmethod
    def create_id(cls, title: str) -> str:
        return stable_ids.stable_procedure_id(title)


class Claim(OntologyEntity):
    type: Literal["Claim"] = "Claim"
    text: str = Field(min_length=1)
    evidence: list[EvidenceRef] = Field(min_length=1)
    status: ClaimStatus = "supported"
    validity: Validity = Field(default_factory=Validity)
    source_id: str | None = None
    provision_number: str | None = None
    provision_id: str | None = None
    page_id: str | None = None
    conflict_group: str | None = None
    conflicts_with: list[str] = Field(default_factory=list)
    concept_ids: list[str] = Field(default_factory=list)
    procedure_ids: list[str] = Field(default_factory=list)

    @field_validator("text")
    @classmethod
    def _non_blank_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("claim text must not be blank")
        return value

    @model_validator(mode="after")
    def _check_evidence_completeness(self) -> "Claim":
        if not self.evidence:
            raise ValueError("claim must include at least one evidence reference")
        for idx, ev in enumerate(self.evidence):
            if not ev.source_id:
                raise ValueError(f"claim evidence[{idx}] must reference a source_id")
            if not (ev.location.has_locator() or ev.provision_number):
                raise ValueError(f"claim evidence[{idx}] must reference a location in the source")
        if self.source_id is None:
            self.source_id = self.evidence[0].source_id
        return self

    @classmethod
    def create_id(
        cls,
        text: str,
        source_id: str,
        *,
        provision_number: str | None = None,
        location_key: str | None = None,
    ) -> str:
        return stable_ids.stable_claim_id(
            text, source_id, provision_number=provision_number, location_key=location_key
        )


class Scenario(OntologyEntity):
    type: Literal["Scenario"] = "Scenario"
    title: str = Field(min_length=1)
    description: str | None = None
    facts: list[str] = Field(default_factory=list)
    jurisdiction: str = "both"
    concept_titles: list[str] = Field(default_factory=list)
    procedure_titles: list[str] = Field(default_factory=list)
    regulation_ids: list[str] = Field(default_factory=list)

    @classmethod
    def create_id(cls, title: str) -> str:
        return stable_ids.stable_scenario_id(title)


class EntityRelation(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    subject_id: str = Field(min_length=1)
    subject_type: EntityTypeName
    relation: str = Field(min_length=1)
    object_id: str = Field(min_length=1)
    object_type: EntityTypeName
    evidence: list[EvidenceRef] = Field(default_factory=list)

    @field_validator("relation")
    @classmethod
    def _normalize_relation(cls, value: str) -> str:
        return normalize_relation_name(value)

    @model_validator(mode="after")
    def _allowed(self) -> "EntityRelation":
        if not is_allowed_relation(self.relation, self.subject_type, self.object_type):
            raise ValueError(relation_error(self.relation, self.subject_type, self.object_type))
        return self


ENTITY_MODEL_BY_TYPE: dict[str, type[OntologyEntity]] = {
    "Source": Source,
    "Jurisdiction": Jurisdiction,
    "Regulation": Regulation,
    "Provision": Provision,
    "Concept": Concept,
    "Procedure": Procedure,
    "Claim": Claim,
    "Scenario": Scenario,
}

__all__ = [
    "ALLOWED_RELATIONS",
    "ENTITY_MODEL_BY_TYPE",
    "ENTITY_TYPES",
    "JURISDICTION_CODES",
    "JURISDICTION_NAMES",
    "ONTOLOGY_VERSION",
    "RELATION_DESCRIPTIONS",
    "RELATION_SPECS",
    "Claim",
    "ClaimStatus",
    "Concept",
    "DocumentType",
    "EntityRelation",
    "EntityTypeName",
    "EvidenceRef",
    "Jurisdiction",
    "OcrStatus",
    "OntologyEntity",
    "PageType",
    "ParseStatus",
    "Procedure",
    "Provision",
    "Regulation",
    "Scenario",
    "Source",
    "SourceLocation",
    "Validity",
    "ValidityStatus",
    "format_date",
    "is_allowed_relation",
    "normalize_document_type",
    "normalize_jurisdiction",
    "normalize_relation_name",
    "normalize_validity_status",
    "parse_date_value",
    "relation_error",
    "relation_triples",
]
