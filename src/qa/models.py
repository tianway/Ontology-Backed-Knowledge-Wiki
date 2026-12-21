"""QA 与评测层共用的数据结构。

这些模型有意对应八种核心本体类型，以及共享索引后端暴露的检索载荷。
:mod:`qa.backend` 中的后端适配器会将共享后端对象规范化为这些记录，
从而让 QA 包与存储实现细节保持解耦。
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
    """检测尚未经过审核的模板/草稿占位参考答案。"""
    text = str(value or "").strip()
    if not text:
        return True
    return bool(_DRAFT_PLACEHOLDER_RE.search(text))


class ValidityInfo(BaseModel):
    """附属于来源、条款或断言的效力元数据。"""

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
        """返回一个按 ``query_date`` 解析效力后的副本。

        规则：
        - 已记录的 ``effective_from`` 位于未来，或 ``effective_to`` 等于/早于
          查询日期时，对该日期始终意味着 ``not_in_force``。
        - 草稿状态永远不具有效力。
        - 完整记录的区间（同时具备起止日期）对该区间内的日期具有权威性。
        - 已知的失效状态（repealed/abolished/expired/...）不会仅因为只记录了
          起始日期就被提升为有效；对于当前查询，它们是 ``not_in_force``。对于
          历史查询，缺失的结束日期无法重建，因此起始日期当天及之后的日期为
          ``unknown``（除非记录了完整区间）。
        - 具备起始日期但没有结束日期的有效状态是开放式的：在起始日期当天或
          之后有效。没有任何日期的有效状态在当前查询下有效（并注明缺少日期），
          但在历史查询下为 unknown。
        - 其他所有情况均为 ``unknown``，且必须向用户呈现。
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
                f"在 {query_date.isoformat()} 尚未生效"
                f"（生效起始日期为 {self.effective_from.isoformat()}）"  # type: ignore[union-attr]
            )
        elif has_to and query_date >= self.effective_to:  # type: ignore[operator]
            determination = "not_in_force"
            note_parts.append(
                f"在 {query_date.isoformat()} 已不再有效"
                f"（生效截止日期为 {self.effective_to.isoformat()}）"  # type: ignore[union-attr]
            )
        elif status in draft_statuses:
            determination = "not_in_force"
            note_parts.append(
                f"记录的效力状态为 '{status}'（草稿材料不具有效力）"
            )
        elif complete_interval:
            # 记录了完整区间，且查询日期落在该区间内。
            determination = "in_force"
            note_parts.append(
                f"在 {query_date.isoformat()} 有效，处于已记录的生效区间 "
                f"{self.effective_from.isoformat()} 至 "  # type: ignore[union-attr]
                f"{self.effective_to.isoformat()} 内"  # type: ignore[union-attr]
            )
        elif status in active_statuses:
            if has_from:
                determination = "in_force"
                note_parts.append(
                    "未记录生效截止日期；已记录的有效状态自生效起始日期起"
                    "视为开放式有效"
                )
            elif has_to:
                if historical:
                    determination = "unknown"
                    note_parts.append(
                        "未记录生效起始日期，因此无法确认 "
                        f"{query_date.isoformat()} 的历史效力"
                    )
                else:
                    determination = "in_force"
                    note_parts.append(
                        "未记录生效起始日期；效力依据已记录的当前有效状态判定"
                    )
            else:
                if historical:
                    determination = "unknown"
                    note_parts.append(
                        "未记录生效日期，因此无法确认 "
                        f"{query_date.isoformat()} 的历史效力"
                    )
                else:
                    determination = "in_force"
                    note_parts.append(
                        "未记录生效日期；效力依据已记录的当前状态判定"
                    )
        elif status in inactive_statuses:
            if historical:
                determination = "unknown"
                if has_from:
                    note_parts.append(
                        f"记录的效力状态为 '{status}'，但未记录生效截止日期，"
                        f"因此无法确认 {query_date.isoformat()} 的历史效力"
                    )
                elif has_to:
                    note_parts.append(
                        f"记录的效力状态为 '{status}'，但未记录生效起始日期，"
                        f"因此无法确认 {query_date.isoformat()} 的历史效力"
                    )
                else:
                    note_parts.append(
                        f"记录的效力状态为 '{status}' 且没有生效日期；"
                        f"无法确认 {query_date.isoformat()} 的历史效力"
                    )
            else:
                determination = "not_in_force"
                note_parts.append(f"记录的效力状态为 '{status}'")
        else:
            determination = "unknown"
            if historical:
                note_parts.append(
                    "效力状态或生效日期不完整，因此无法确认 "
                    f"{query_date.isoformat()} 的历史效力"
                )
            elif has_from or has_to:
                note_parts.append(
                    "未记录效力状态，且生效日期不完整"
                )
            else:
                note_parts.append("未记录效力状态和生效日期")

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
    """带有来源位置的单条支撑证据。"""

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
        """当证据关联到可识别的原始来源时返回 True。"""
        return bool(
            (self.source_id and str(self.source_id).strip())
            or (self.official_url and str(self.official_url).strip())
        )

    def has_original_location(self) -> bool:
        """当证据指向原始文本中的某个位置时返回 True。"""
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
        """可溯源的支撑：具备原始来源溯源信息和原始位置。

        仅含 wiki_page 的无来源 Wiki 自述、Wiki 上下文条目，以及不携带
        原始文本位置的图关系，都不属于实质性支撑。

        注意：人工编写的 Wiki 内容（``metadata.authored_wiki``）可用
        :meth:`is_authored_wiki` 单独识别，它属于较弱的可引用来源，但**不**
        属于这里的原始来源实质性支撑，以保留与原始法规原文不同的可靠性语义。
        """
        if self.metadata.get("wiki_context_only") or self.metadata.get(
            "unverified_source_excerpt"
        ):
            return False
        return self.has_source_provenance() and self.has_original_location()

    def is_authored_wiki(self) -> bool:
        """当证据来自人工编写的 Wiki 正文（非编译器生成、非原始来源摘录）时返回 True。

        此类证据可作为可引用的 Wiki 页面/章节来源参与回答，但其可靠性低于
        原始法规原文：它不满足 :meth:`is_substantive`，回答状态被限制为
        ``answered_with_caveats``。
        """
        return bool(self.metadata.get("authored_wiki"))

    def evidence_reliability(self) -> str:
        """返回证据的可靠性层级，用于下游分支判断。

        - ``"raw_source"``：可溯源的原始来源证据（``is_substantive()``）。
        - ``"authored_wiki"``：人工编写的 Wiki 内容（``is_authored_wiki()``）。
        - ``"context"``：其他检索上下文（编译/派生 Wiki 文本、图关系等）。
        """
        if self.is_substantive():
            return "raw_source"
        if self.is_authored_wiki():
            return "authored_wiki"
        return "context"

    def display_title(self) -> str:
        return self.regulation_name or self.source_title or self.source_id or "未知来源"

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
    """从已编译 Wiki 页面中解析出的一条断言。"""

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
    """由共享索引返回的已编译 Wiki 页面。"""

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
    """检索返回的原始来源分块（或 Wiki 分块）。"""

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
    """共享图 API 能够理解的受控图查询请求。"""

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
            raise ValueError("问题不能为空")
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
            raise ValueError("不能为空")
        return value

    @model_validator(mode="after")
    def _approved_requires_review_metadata(self) -> "EvaluationQuestion":
        if self.review_status == "approved":
            if not self.expected_evidence:
                raise ValueError(
                    f"已通过审核的问题 {self.id!r} 必须列出 expected_evidence"
                )
            for idx, spec in enumerate(self.expected_evidence):
                if spec.is_blank():
                    raise ValueError(
                        f"已通过审核的问题 {self.id!r} 的 expected_evidence[{idx}] "
                        "必须标明来源与位置信息，不能为空"
                    )
                if not spec.has_source_identifier():
                    raise ValueError(
                        f"已通过审核的问题 {self.id!r} 的 expected_evidence[{idx}] "
                        "必须标明来源（source_id、regulation_name 或 official_url）"
                    )
            if not (self.reviewer and self.reviewer.strip()):
                raise ValueError(
                    f"已通过审核的问题 {self.id!r} 必须记录 reviewer 和 reviewed_at"
                )
            if self.reviewed_at is None:
                raise ValueError(
                    f"已通过审核的问题 {self.id!r} 必须记录 reviewer 和 reviewed_at"
                )
            if is_draft_placeholder_text(self.expected_answer):
                raise ValueError(
                    f"已通过审核的问题 {self.id!r} 不得使用草稿占位 "
                    "expected_answer；请替换为经审核的参考答案"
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
