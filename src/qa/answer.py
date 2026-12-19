"""Wiki-as-SSOT and vector RAG answer engines."""

from __future__ import annotations

import json
import re
from datetime import date
from typing import Any

from .backend import SharedBackendAdapter
from .config import QAConfig
from .grounding import (
    canonical_provision_number,
    missing_trace_requirements,
    requirement_display_label,
    requirement_gap_message,
)
from .llm import (
    GenerationClient,
    GenerationResult,
    ModelCallError,
    ModelOutputError,
    is_truncated_finish_reason,
)
from .models import (
    Answer,
    AnswerClaim,
    AnswerStatus,
    CaseAnalysis,
    Evidence,
    ModelInfo,
    QueryOptions,
    QueryRequest,
    RetrievalTrace,
    UncertaintyNotice,
    utcnow,
)
from .prompts import build_answer_messages
from .rerank import RerankError
from .retrieval import (
    RetrievalBundle,
    VectorRAGRetriever,
    WikiRetriever,
    plan_query,
)
from .user_role import normalize_user_role

CASE_SECTIONS = (
    "applicable_basis",
    "key_facts",
    "facts_to_verify",
    "procedure_requirements",
    "available_courses_of_action",
    "concrete_steps",
)

SECTION_ALIASES = {
    "general": "general",
    "applicable_basis": "applicable_basis",
    "basis": "applicable_basis",
    "legal_basis": "applicable_basis",
    "key_facts": "key_facts",
    "facts": "key_facts",
    "facts_to_verify": "facts_to_verify",
    "verification": "facts_to_verify",
    "procedure_requirements": "procedure_requirements",
    "procedure": "procedure_requirements",
    "available_courses_of_action": "available_courses_of_action",
    "courses_of_action": "available_courses_of_action",
    "options": "available_courses_of_action",
    "concrete_steps": "concrete_steps",
    "steps": "concrete_steps",
}

KIND_BY_SECTION = {
    "applicable_basis": "basis",
    "key_facts": "key_fact",
    "facts_to_verify": "fact_to_verify",
    "procedure_requirements": "requirement",
    "available_courses_of_action": "recommendation",
    "concrete_steps": "step",
    "general": "finding",
}

NO_EVIDENCE_SECTIONS = {"facts_to_verify", "key_facts"}
NO_EVIDENCE_KINDS = {"fact_to_verify", "key_fact"}

INSUFFICIENT_SUMMARY = (
    "Insufficient evidence was retrieved from the active index; no certain legal "
    "conclusion can be provided."
)


def _grounded_summary(claims: list[AnswerClaim]) -> str:
    """Deterministic summary built only from substantively supported claims."""
    texts: list[str] = []
    for claim in claims:
        text = (claim.text or "").strip()
        if text and text not in texts:
            texts.append(text)
    if not texts:
        return ""
    if len(texts) > 3:
        return "；".join(texts[:3]) + "…"
    return "；".join(texts)


def _claim_has_substantive_support(claim: AnswerClaim) -> bool:
    """True only when a claim is backed by traceable original-source evidence.

    Facts marked for verification (including generated verification
    placeholders), unsourced Wiki self-descriptions, and graph facts without an
    original-text location do not support a certain legal conclusion.
    """
    if not claim.supported or claim.requires_verification:
        return False
    if claim.metadata.get("generated_placeholder"):
        return False
    if claim.section in NO_EVIDENCE_SECTIONS or claim.kind in NO_EVIDENCE_KINDS:
        return False
    return any(ev.is_substantive() for ev in claim.evidence)


_LEXICAL_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]+")
_CJK_RUN_RE = re.compile(r"^[\u4e00-\u9fff]+$")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_EVIDENCE_ID_RE = re.compile(r"\bE\d+\b")
_ARABIC_QUANTITY_RE = re.compile(r"\d+(?:\.\d+)?")
_CN_QUANTITY_RE = re.compile(
    r"(?:第)?([零〇○一二两三四五六七八九十百千万亿]+)"
    r"(?=个工作日|工作日|个月|个?月|日|天|年|周|小时|分钟|元|块|角|%|％|"
    r"条|款|项|次|倍|份|人|名|家|页|章|节|岁|平方米|公里|米|公斤|千克|克)"
)
_CLAUSE_SPLIT_RE = re.compile(r"[。；;！!？?\n，,]+|(?<!\d)\.(?!\d)")
_SUMMARY_META_RE = re.compile(
    "|".join(
        [r"\b" + word + r"\b" for word in (
            "offline", "simulated", "answer", "summary", "grounded", "retrieved",
            "evidence", "structured", "analysis", "fictional", "scenario", "based",
            "partial", "case", "nested", "output", "from", "in", "on", "of", "the",
            "to", "is", "are", "was", "were", "a", "an", "and", "or", "as",
            "this", "that",
        )]
        + sorted(
            (
                "有证据支持", "证据支持", "结构化", "仅供参考", "示例摘要", "基于",
                "检索", "证据", "支持", "摘要", "示例", "总结", "回答", "答案",
                "分析", "案例", "参考", "说明", "概述", "以上", "如下", "综上",
                "所述", "的", "有", "本", "该",
            ),
            key=len,
            reverse=True,
        )
    ),
    re.IGNORECASE,
)


def _lexical_tokens(text: str) -> set[str]:
    """Lowercase word tokens plus CJK bigrams (single CJK chars kept as-is)."""
    tokens: set[str] = set()
    for match in _LEXICAL_TOKEN_RE.finditer(text or ""):
        piece = match.group(0)
        if _CJK_RUN_RE.match(piece):
            if len(piece) == 1:
                tokens.add(piece)
            else:
                tokens.update(piece[i : i + 2] for i in range(len(piece) - 1))
        else:
            tokens.add(piece.lower())
    return tokens


def _canonical_number(raw: str) -> str:
    if "." in raw:
        normalized = raw.rstrip("0").rstrip(".")
        return normalized or "0"
    return str(int(raw))


def _extract_quantities(text: str) -> set[str]:
    """Extract canonical numeric quantities (Arabic digits and Chinese numerals).

    Evidence IDs such as ``E999`` are not quantities.  Chinese numerals are only
    read when followed by a unit/measure word, so words like 一定/一般 do not
    register as fabricated numbers.
    """
    cleaned = _EVIDENCE_ID_RE.sub(" ", text or "")
    values: set[str] = set()
    for match in _ARABIC_QUANTITY_RE.finditer(cleaned):
        values.add(_canonical_number(match.group(0)))
    for match in _CN_QUANTITY_RE.finditer(cleaned):
        canonical = canonical_provision_number(f"第{match.group(1)}条")
        if canonical and canonical.isdigit():
            values.add(canonical)
    return values


def _evidence_verification_text(evidence: list[Evidence]) -> str:
    parts: list[str] = []
    for ev in evidence:
        parts.extend(
            str(value)
            for value in (
                ev.excerpt,
                ev.provision_number,
                ev.regulation_name,
                ev.source_title,
                ev.metadata.get("wiki_claim_text"),
            )
            if value
        )
    return " ".join(parts)


def _claim_text_grounded_in_evidence(text: str, evidence: list[Evidence]) -> bool:
    """Conservative check that a claim's content comes from its cited evidence.

    Rejects fabricated quantities (amounts, durations, percentages) that do not
    appear in the cited evidence, and claims in the same script as the evidence
    that share almost no lexical content with it.  Cross-language paraphrases
    and generic placeholder wording are not rejected lexically.
    """
    evidence_text = _evidence_verification_text(evidence)
    if not evidence_text.strip():
        return True
    if _extract_quantities(text) - _extract_quantities(evidence_text):
        return False
    claim_tokens = _lexical_tokens(text)
    if not claim_tokens:
        return True
    claim_has_cjk = bool(_CJK_CHAR_RE.search(text or ""))
    evidence_has_cjk = bool(_CJK_CHAR_RE.search(evidence_text))
    if claim_has_cjk != evidence_has_cjk:
        return True
    evidence_tokens = _lexical_tokens(evidence_text)
    if not evidence_tokens:
        return True
    overlap = len(claim_tokens & evidence_tokens)
    if claim_has_cjk:
        # CJK text is tokenized into overlapping bigrams; a fabricated claim
        # still shares generic bigrams with any Chinese sentence.
        return overlap / len(claim_tokens) >= 0.25
    # Latin-script claims: allow short generic placeholder claims (no digits,
    # no substantive overlap) while rejecting longer unrelated assertions.
    if overlap == 0 and not _ARABIC_QUANTITY_RE.search(_EVIDENCE_ID_RE.sub(" ", text or "")):
        return True
    return overlap / len(claim_tokens) >= 0.25


def _is_meta_only(fragment: str) -> bool:
    remaining = _SUMMARY_META_RE.sub("", fragment or "")
    remaining = re.sub(r"[\s\W_]+", "", remaining, flags=re.UNICODE)
    return not remaining


def _summary_grounded_in_claims(summary: str, claims: list[AnswerClaim]) -> bool:
    """True only when every clause of the summary is grounded in supported claims.

    Each clause must have its quantities present in the supported claims and,
    unless it is purely meta/framing text, enough lexical overlap with them.
    An empty or unverifiable summary returns False so callers fall back to the
    deterministic grounded summary.
    """
    text = (summary or "").strip()
    if not text:
        return False
    claim_text = "\n".join(claim.text or "" for claim in claims)
    claim_tokens = _lexical_tokens(claim_text)
    claim_quantities = _extract_quantities(claim_text)
    clauses = [part.strip() for part in _CLAUSE_SPLIT_RE.split(text) if part.strip()]
    if not clauses:
        return _is_meta_only(text)
    saw_content = False
    for clause in clauses:
        if _is_meta_only(clause):
            continue
        saw_content = True
        if _extract_quantities(clause) - claim_quantities:
            return False
        tokens = _lexical_tokens(clause)
        if tokens and claim_tokens:
            if len(tokens & claim_tokens) / len(tokens) < 0.3:
                return False
        elif tokens and not claim_tokens:
            return False
    return saw_content or _is_meta_only(text)


def parse_model_json(text: str) -> dict[str, Any]:
    """Parse JSON from a model response, tolerating markdown code fences."""
    raw = (text or "").strip()
    if not raw:
        raise ModelOutputError("Model returned an empty response")
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}")
        if start == -1 or end <= start:
            raise ModelOutputError("Model output does not contain a JSON object")
        try:
            data = json.loads(raw[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ModelOutputError(f"Model output is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ModelOutputError("Model output must be a JSON object")
    return data


def _normalize_section(value: Any, *, is_case: bool) -> str:
    if not is_case:
        return "general"
    text = str(value or "general").strip().lower().replace("-", "_").replace(" ", "_")
    return SECTION_ALIASES.get(text, "general")


def _normalize_evidence_ids(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list):
        result: list[str] = []
        for item in value:
            if isinstance(item, str) and item.strip():
                result.append(item.strip())
        return result
    return []


def _dedupe_evidence(evidence: list[Evidence]) -> list[Evidence]:
    seen: set[str] = set()
    result: list[Evidence] = []
    for ev in evidence:
        key = ev.evidence_id or ev.chunk_id or f"{ev.source_id}:{ev.provision_number}:{ev.excerpt}"
        if key not in seen:
            seen.add(key)
            result.append(ev)
    return result


class BaseQAEngine:
    approach: str = "wiki_ssot"
    prompt_version: str = "qa-wiki-v1"
    approach_label: str = "wiki_ssot"

    def __init__(self, backend: Any, llm: GenerationClient, config: QAConfig | None = None) -> None:
        self.adapter = backend if isinstance(backend, SharedBackendAdapter) else SharedBackendAdapter(backend)
        self.llm = llm
        self.config = config or QAConfig()

    def _retrieve(self, request: QueryRequest, *, today: date | None) -> RetrievalBundle:
        raise NotImplementedError

    def _index_metadata(self) -> dict[str, Any]:
        try:
            return dict(self.adapter.index_metadata() or {})
        except Exception as exc:  # pragma: no cover - defensive around shared backend
            return {"error": f"index metadata unavailable: {exc}"}

    def _model_info(self, result: GenerationResult | None = None) -> ModelInfo:
        info = getattr(self.llm, "info", {}) or {}
        extra: dict[str, Any] = {}
        if result is not None:
            extra["usage"] = result.usage
            extra["finish_reason"] = result.finish_reason
            extra["latency_ms"] = result.latency_ms
            if is_truncated_finish_reason(result.finish_reason):
                extra["truncated"] = True
        return ModelInfo(
            provider=result.provider if result else info.get("provider"),
            model=result.model if result else info.get("model"),
            model_version=(result.model_version if result else info.get("model_version"))
            or info.get("model_version"),
            temperature=info.get("temperature"),
            prompt_version=self.prompt_version,
            extra=extra,
        )

    def answer(
        self,
        request: QueryRequest,
        *,
        today: date | None = None,
        user_role: str | None = None,
    ) -> Answer:
        # Per-request presentation role resolved by the trusted caller; it is
        # never stored on the engine, so concurrent requests cannot leak roles.
        request_role = normalize_user_role(user_role)
        try:
            bundle = self._retrieve(request, today=today)
        except RerankError as exc:
            # Fail closed: when reranking is enabled and the rerank call fails,
            # do not silently answer from un-reranked order and do not call the
            # generation model.  Return a safe error answer with the sanitized
            # rerank failure recorded in the retrieval trace.
            plan = plan_query(request, today=today)
            trace = getattr(exc, "retrieval_trace", None)
            if not isinstance(trace, RetrievalTrace):
                trace = RetrievalTrace(
                    query_plan=plan.as_dict(),
                    retrieval_params={
                        "rerank": {
                            "enabled": True,
                            "applied": False,
                            "status": "error",
                            "error": str(exc),
                        }
                    },
                )
            index_metadata = self._index_metadata()
            index_metadata.setdefault("approach", self.approach)
            return Answer(
                question=request.question,
                approach=self.approach,  # type: ignore[arg-type]
                status="error",
                summary="The answer could not be generated because retrieval reranking failed.",
                notices=[
                    UncertaintyNotice(
                        kind="evidence_gap",
                        message=(
                            "Retrieval reranking failed; no answer was generated from "
                            "un-reranked results."
                        ),
                    )
                ],
                query_date=plan.query_date,
                historical_query=plan.historical,
                legal_version_mode="historical" if plan.historical else "current",
                index_metadata=index_metadata,
                model=self._model_info(),
                prompt_version=self.prompt_version,
                retrieval=trace,
                error=str(exc),
            )
        plan = bundle.plan
        index_metadata = self._index_metadata()
        index_metadata.setdefault("approach", self.approach)

        base_notices = list(bundle.notices)
        insufficient = any(n.kind == "insufficient_evidence" for n in base_notices)
        has_substantive_evidence = any(
            ev.is_substantive() for ev in bundle.evidence
        )

        if not bundle.evidence or insufficient or not has_substantive_evidence:
            # Do not call the model without substantive, traceable evidence:
            # placeholders, unsourced wiki self-descriptions and locationless
            # graph facts would otherwise invite fabrication.
            notices = list(base_notices)
            if not any(n.kind == "insufficient_evidence" for n in notices):
                notices.append(
                    UncertaintyNotice(kind="insufficient_evidence", message=INSUFFICIENT_SUMMARY)
                )
            case_analysis = None
            claims: list[AnswerClaim] = []
            if plan.is_case:
                case_analysis, claims = self._build_case_analysis(
                    [], bundle, notices, generated=False
                )
            return Answer(
                question=request.question,
                approach=self.approach,  # type: ignore[arg-type]
                status="insufficient_evidence",
                summary=INSUFFICIENT_SUMMARY,
                claims=claims,
                case_analysis=case_analysis,
                notices=notices,
                citations=[],
                query_date=plan.query_date,
                historical_query=plan.historical,
                legal_version_mode="historical" if plan.historical else "current",
                index_metadata=index_metadata,
                model=self._model_info(),
                prompt_version=self.prompt_version,
                retrieval=bundle.trace,
            )

        conflicts_payload = [
            {
                "conflict_id": conflict.conflict_id,
                "description": conflict.description,
                "claim_ids": conflict.claim_ids,
            }
            for conflict in bundle.conflicts
        ]
        messages = build_answer_messages(
            question=request.question,
            query_date=plan.query_date,
            historical=plan.historical,
            is_case=plan.is_case,
            approach_label=self.approach_label,
            evidence=bundle.evidence,
            notices=base_notices,
            conflicts=conflicts_payload,
            user_role=request_role,
        )
        result: GenerationResult | None = None
        configured_max_tokens = getattr(self.config.llm, "max_tokens", None)
        if (
            isinstance(configured_max_tokens, bool)
            or not isinstance(configured_max_tokens, int)
            or configured_max_tokens <= 0
        ):
            configured_max_tokens = None
        generate_kwargs: dict[str, Any] = {"json_mode": True}
        if configured_max_tokens is not None:
            generate_kwargs["max_tokens"] = configured_max_tokens
        try:
            result = self.llm.generate(messages, **generate_kwargs)
            if is_truncated_finish_reason(result.finish_reason):
                # Retry once with a larger completion budget before treating a
                # truncated JSON answer as a failure.  Partial JSON is never
                # parsed or presented as an answer.
                info = getattr(self.llm, "info", {}) or {}
                effective_max_tokens = configured_max_tokens
                if effective_max_tokens is None:
                    info_max = info.get("max_tokens")
                    effective_max_tokens = (
                        info_max
                        if isinstance(info_max, int)
                        and not isinstance(info_max, bool)
                        and info_max > 0
                        else None
                    )
                if effective_max_tokens is not None:
                    retry_max_tokens = effective_max_tokens * 2
                    retry_kwargs = dict(generate_kwargs)
                    retry_kwargs["max_tokens"] = retry_max_tokens
                    result = self.llm.generate(messages, **retry_kwargs)
                    configured_max_tokens = retry_max_tokens
            if is_truncated_finish_reason(result.finish_reason):
                # The output hit the model/token limit: partial JSON is never
                # parsed or presented as an answer.
                info = getattr(self.llm, "info", {}) or {}
                max_tokens = configured_max_tokens
                if max_tokens is None:
                    max_tokens = info.get("max_tokens")
                limit_note = (
                    f", max_tokens={max_tokens}" if max_tokens is not None else ""
                )
                model_info = self._model_info(result)
                if max_tokens is not None:
                    model_info.extra["max_tokens"] = max_tokens
                return Answer(
                    question=request.question,
                    approach=self.approach,  # type: ignore[arg-type]
                    status="error",
                    summary=(
                        "The answer could not be generated because the model output "
                        "was truncated before a complete JSON answer was produced."
                    ),
                    notices=list(base_notices),
                    query_date=plan.query_date,
                    historical_query=plan.historical,
                    legal_version_mode="historical" if plan.historical else "current",
                    index_metadata=index_metadata,
                    model=model_info,
                    prompt_version=self.prompt_version,
                    retrieval=bundle.trace,
                    error=(
                        "Model output was truncated before a complete JSON answer was "
                        f"produced (finish_reason={result.finish_reason!r}{limit_note}); "
                        "the partial output was discarded and is not treated as an answer."
                    ),
                )
            data = parse_model_json(result.text)
            answer = self._build_answer(
                request=request,
                bundle=bundle,
                data=data,
                result=result,
                index_metadata=index_metadata,
            )
            if not plan.is_case and any(not claim.supported for claim in answer.claims):
                repaired = self._repair_unsupported_claims(
                    messages=messages,
                    result=result,
                    request=request,
                    bundle=bundle,
                    index_metadata=index_metadata,
                    generate_kwargs=generate_kwargs,
                    original_answer=answer,
                )
                if repaired is not None:
                    return repaired
            return answer
        except (ModelCallError, ModelOutputError) as exc:
            return Answer(
                question=request.question,
                approach=self.approach,  # type: ignore[arg-type]
                status="error",
                summary="The answer could not be generated because the model call or output failed.",
                notices=list(base_notices),
                query_date=plan.query_date,
                historical_query=plan.historical,
                legal_version_mode="historical" if plan.historical else "current",
                index_metadata=index_metadata,
                model=self._model_info(result),
                prompt_version=self.prompt_version,
                retrieval=bundle.trace,
                error=str(exc),
            )

    def _repair_unsupported_claims(
        self,
        *,
        messages: list[dict[str, str]],
        result: GenerationResult,
        request: QueryRequest,
        bundle: RetrievalBundle,
        index_metadata: dict[str, Any],
        generate_kwargs: dict[str, Any],
        original_answer: Answer,
    ) -> Answer | None:
        """Ask the model once to cite or remove claims lacking valid evidence.

        Only accepted when the repaired answer has fewer unsupported claims;
        otherwise the original answer (with its explicit unsupported notices)
        is kept.  Repair failures never turn a valid answer into an error.
        """
        unsupported = [c for c in original_answer.claims if not c.supported]
        if not unsupported:
            return None
        listing = "; ".join(f"{c.claim_id}: {c.text}" for c in unsupported)
        repair_prompt = (
            "Your previous JSON answer contained claims that are not backed by the supplied "
            f"evidence IDs: {listing}. Rewrite the complete JSON answer. Every claim must cite "
            "one or more evidence IDs from the supplied evidence list that support its text; "
            "remove any claim that cannot be supported by a supplied evidence ID. Return only "
            "the complete JSON object with the same schema."
        )
        repair_messages = [dict(message) for message in messages]
        for message in reversed(repair_messages):
            if message.get("role") == "user":
                message["content"] = f"{message.get('content', '')}\n\n{repair_prompt}"
                break
        try:
            repair_result = self.llm.generate(repair_messages, **generate_kwargs)
        except (ModelCallError, ModelOutputError):
            return None
        if is_truncated_finish_reason(repair_result.finish_reason):
            return None
        try:
            repair_data = parse_model_json(repair_result.text)
        except ModelOutputError:
            return None
        repaired = self._build_answer(
            request=request,
            bundle=bundle,
            data=repair_data,
            result=repair_result,
            index_metadata=index_metadata,
        )
        original_unsupported = len(unsupported)
        repaired_unsupported = sum(1 for c in repaired.claims if not c.supported)
        if repaired_unsupported < original_unsupported:
            return repaired
        return None

    def _build_answer(
        self,
        *,
        request: QueryRequest,
        bundle: RetrievalBundle,
        data: dict[str, Any],
        result: GenerationResult,
        index_metadata: dict[str, Any],
    ) -> Answer:
        plan = bundle.plan
        evidence_by_id = {
            ev.evidence_id: ev for ev in bundle.evidence if ev.evidence_id is not None
        }
        notices: list[UncertaintyNotice] = list(bundle.notices)

        raw_claims: list[dict[str, Any]] = []
        raw_claims.extend(
            item for item in (data.get("claims") or []) if isinstance(item, dict)
        )
        # Also accept an explicit case_analysis object if the model returns one.
        case_obj = data.get("case_analysis")
        if isinstance(case_obj, dict):
            for section in CASE_SECTIONS:
                items = case_obj.get(section)
                if isinstance(items, list):
                    for item in items:
                        if isinstance(item, dict):
                            enriched = dict(item)
                            enriched.setdefault("section", section)
                            raw_claims.append(enriched)
                        elif isinstance(item, str):
                            raw_claims.append({"text": item, "section": section})

        summary = str(data.get("summary") or "").strip()
        claims: list[AnswerClaim] = []
        unsupported_claims: list[AnswerClaim] = []
        invalid_ref_claims: list[str] = []
        for idx, item in enumerate(raw_claims, start=1):
            text = str(
                item.get("text") or item.get("claim") or item.get("statement") or ""
            ).strip()
            if not text:
                continue
            section = _normalize_section(item.get("section"), is_case=plan.is_case)
            kind = str(item.get("kind") or KIND_BY_SECTION.get(section, "finding")).strip().lower()
            if plan.is_case:
                kind = KIND_BY_SECTION.get(section, kind)
            evidence_ids = _normalize_evidence_ids(item.get("evidence_ids"))
            valid_ids: list[str] = []
            invalid_ids: list[str] = []
            for eid in evidence_ids:
                if eid in evidence_by_id:
                    valid_ids.append(eid)
                else:
                    invalid_ids.append(eid)
            if invalid_ids:
                invalid_ref_claims.append(f"C{idx}")
            claim_evidence = [evidence_by_id[eid].model_copy(deep=True) for eid in valid_ids]
            requires_verification = bool(
                item.get("requires_verification")
                or section == "facts_to_verify"
                or kind == "fact_to_verify"
            )
            needs_evidence = not (
                section in NO_EVIDENCE_SECTIONS or kind in NO_EVIDENCE_KINDS
            )
            substantive_claim_evidence = [
                ev for ev in claim_evidence if ev.is_substantive()
            ]
            supported = True
            if needs_evidence and not substantive_claim_evidence:
                # Empty evidence, invalid references, unsourced Wiki
                # self-descriptions and locationless graph facts do not support
                # a legal claim.
                supported = False
            if section == "key_facts" and not claim_evidence:
                requires_verification = True
            claim_metadata: dict[str, Any] = {}
            if invalid_ids:
                claim_metadata["invalid_evidence_ids"] = invalid_ids
            non_substantive_only = bool(
                claim_evidence and not substantive_claim_evidence
            )
            if non_substantive_only:
                claim_metadata["non_substantive_evidence_ids"] = valid_ids
            elif len(substantive_claim_evidence) != len(claim_evidence):
                # Wiki/page/graph context cited alongside real source evidence
                # stays context only; it is not presented as a source citation.
                non_substantive_ids = [
                    ev.evidence_id
                    for ev in claim_evidence
                    if not ev.is_substantive() and ev.evidence_id
                ]
                if non_substantive_ids:
                    claim_metadata["non_substantive_evidence_ids"] = non_substantive_ids
                claim_evidence = substantive_claim_evidence
                valid_ids = [ev.evidence_id for ev in claim_evidence if ev.evidence_id]
            if (
                supported
                and substantive_claim_evidence
                and not _claim_text_grounded_in_evidence(text, substantive_claim_evidence)
            ):
                # Citing a valid evidence ID is not enough when the claim text
                # asserts an unrelated amount/fact absent from that evidence.
                supported = False
                claim_metadata["ungrounded_claim_text"] = True
                if valid_ids:
                    claim_metadata["ungrounded_evidence_ids"] = list(valid_ids)
                claim_evidence = []
                valid_ids = []
            claim = AnswerClaim(
                claim_id=f"C{idx}",
                text=text,
                kind=kind,
                section=section if plan.is_case else "general",
                evidence=claim_evidence,
                evidence_ids=valid_ids,
                supported=supported,
                requires_verification=requires_verification,
                metadata=claim_metadata,
            )
            claims.append(claim)
            if not supported:
                # Claims with no/invalid evidence, and claims citing only
                # non-substantive context (e.g. wiki_context_only), are flagged
                # as unsupported in both standalone and mixed answers.  They
                # never count as support or as real citations.
                unsupported_claims.append(claim)

        if unsupported_claims:
            notices.append(
                UncertaintyNotice(
                    kind="unsupported_claim",
                    message=(
                        "Some model claims were not backed by valid retrieved evidence "
                        f"({', '.join(c.claim_id for c in unsupported_claims)}) and are "
                        "marked unsupported; they do not support a certain legal conclusion."
                    ),
                    claim_ids=[c.claim_id for c in unsupported_claims],
                )
            )
        if invalid_ref_claims:
            notices.append(
                UncertaintyNotice(
                    kind="unsupported_claim",
                    message=(
                        "The model referenced evidence IDs that were not in the retrieved "
                        f"evidence set for claims {', '.join(invalid_ref_claims)}; those "
                        "references were ignored."
                    ),
                    claim_ids=invalid_ref_claims,
                )
            )
        if not claims and summary:
            notices.append(
                UncertaintyNotice(
                    kind="evidence_gap",
                    message=(
                        "The model returned no claim-level statements tied to evidence; "
                        "the summary is not supported by traceable claims."
                    ),
                )
            )

        # Incorporate model-reported uncertainty flags without hiding retrieval notices.
        uncertainty = data.get("uncertainty") if isinstance(data.get("uncertainty"), dict) else {}
        if uncertainty.get("conflict") and not any(n.kind == "conflict" for n in notices):
            notices.append(
                UncertaintyNotice(
                    kind="conflict",
                    message="The model reported conflicting evidence; competing positions should be shown.",
                )
            )
        if uncertainty.get("unknown_validity") and not any(
            n.kind == "unknown_validity" for n in notices
        ):
            notices.append(
                UncertaintyNotice(
                    kind="unknown_validity",
                    message="The model reported unknown validity for supporting evidence.",
                )
            )
        model_insufficient = bool(uncertainty.get("insufficient_evidence"))
        if model_insufficient and not any(
            n.kind == "insufficient_evidence" for n in notices
        ):
            notices.append(
                UncertaintyNotice(
                    kind="insufficient_evidence",
                    message="The model reported that retrieved evidence is insufficient to answer.",
                )
            )

        case_analysis: CaseAnalysis | None = None
        if plan.is_case:
            case_analysis, claims = self._build_case_analysis(
                claims, bundle, notices, generated=True
            )

        # Explicit regulation/provision citation coverage: every requested
        # (regulation, provision) pair must be backed by a substantive final
        # citation; otherwise report the missing pair(s) so a partial answer is
        # never presented as a complete "answered" result.
        required_trace = bundle.trace.retrieval_params.get("query_requirements") or []
        if required_trace:
            cited_evidence = _dedupe_evidence(
                [
                    ev
                    for claim in claims
                    for ev in claim.evidence
                    if ev.is_substantive()
                ]
            )
            missing_cited = missing_trace_requirements(required_trace, cited_evidence)
            if missing_cited:
                reported_labels = {
                    requirement_display_label(record)
                    for record in missing_cited
                    if any(
                        n.kind == "evidence_gap"
                        and requirement_display_label(record) in n.message
                        for n in notices
                    )
                }
                unreported = [
                    record
                    for record in missing_cited
                    if requirement_display_label(record) not in reported_labels
                ]
                if unreported:
                    notices.append(
                        UncertaintyNotice(
                            kind="evidence_gap",
                            message=requirement_gap_message(unreported),
                        )
                    )

        substantive_supported_claims = [
            c for c in claims if _claim_has_substantive_support(c)
        ]
        summary_replaced_for_grounding = False
        if substantive_supported_claims and (
            unsupported_claims or invalid_ref_claims
        ):
            # The model's free-text summary is not grounded when any claim was
            # rejected (missing/invalid evidence IDs, non-substantive context,
            # or claim text unrelated to cited evidence).  Replace it with a
            # deterministic summary of the supported claims; the unsupported
            # items remain visible and are individually marked unsupported.
            grounded = _grounded_summary(substantive_supported_claims)
            if grounded:
                summary = grounded
        elif substantive_supported_claims and not _summary_grounded_in_claims(
            summary, substantive_supported_claims
        ):
            # Even when every claim is individually supported, the top-level
            # summary may assert an unrelated conclusion.  Keep only what can
            # be verified against supported claims; otherwise fall back to the
            # deterministic grounded summary.
            grounded = _grounded_summary(substantive_supported_claims)
            if grounded:
                if summary:
                    summary_replaced_for_grounding = True
                summary = grounded
        if summary_replaced_for_grounding:
            notices.append(
                UncertaintyNotice(
                    kind="unsupported_claim",
                    message=(
                        "The model summary was not grounded in the supported claims "
                        "and was replaced with a deterministic summary derived only "
                        "from those claims."
                    ),
                )
            )
        if not substantive_supported_claims:
            # No claim is tied to substantive, traceable evidence: refuse a
            # certain legal conclusion and replace any confident model summary
            # with a safe, deterministic one.
            status: AnswerStatus = "insufficient_evidence"
            if not any(n.kind == "insufficient_evidence" for n in notices):
                notices.append(
                    UncertaintyNotice(kind="insufficient_evidence", message=INSUFFICIENT_SUMMARY)
                )
            summary = INSUFFICIENT_SUMMARY
        elif model_insufficient:
            status = "insufficient_evidence"
            summary = INSUFFICIENT_SUMMARY
        elif any(n.kind == "conflict" for n in notices):
            status = "conflict"
        elif any(
            n.kind in {"unknown_validity", "evidence_gap", "unsupported_claim"}
            for n in notices
        ):
            status = "answered_with_caveats"
        elif plan.is_case and any(
            not getattr(case_analysis, section)
            for section in ("applicable_basis", "procedure_requirements")
        ):
            status = "answered_with_caveats"
        else:
            status = "answered"

        citations = _dedupe_evidence(
            [
                ev
                for claim in claims
                for ev in claim.evidence
                if ev.is_substantive()
            ]
        )
        return Answer(
            question=request.question,
            approach=self.approach,  # type: ignore[arg-type]
            status=status,
            summary=summary,
            claims=claims,
            case_analysis=case_analysis,
            notices=notices,
            citations=citations,
            query_date=plan.query_date,
            historical_query=plan.historical,
            legal_version_mode="historical" if plan.historical else "current",
            index_metadata=index_metadata,
            model=self._model_info(result),
            prompt_version=self.prompt_version,
            retrieval=bundle.trace,
        )

    def _build_case_analysis(
        self,
        claims: list[AnswerClaim],
        bundle: RetrievalBundle,
        notices: list[UncertaintyNotice],
        *,
        generated: bool,
    ) -> tuple[CaseAnalysis, list[AnswerClaim]]:
        grouped: dict[str, list[AnswerClaim]] = {section: [] for section in CASE_SECTIONS}
        normalized_claims: list[AnswerClaim] = []
        for claim in claims:
            section = claim.section if claim.section in grouped else "applicable_basis"
            if claim.section == "general" or claim.section not in grouped:
                # A general claim in a case answer is treated as applicable basis.
                section = "applicable_basis"
            claim.section = section
            if section in {"facts_to_verify", "key_facts"} and not claim.evidence:
                claim.requires_verification = True
            grouped[section].append(claim)
            normalized_claims.append(claim)

        # Always make facts needing verification explicit.
        if not grouped["facts_to_verify"]:
            verification = AnswerClaim(
                claim_id=f"C{len(normalized_claims) + 1}",
                text=(
                    "Verify all scenario facts (dates, parties, documents, prior actions "
                    "and jurisdiction) against original materials before relying on this analysis."
                ),
                kind="fact_to_verify",
                section="facts_to_verify",
                evidence=[],
                evidence_ids=[],
                supported=True,
                requires_verification=True,
                metadata={"generated_placeholder": True},
            )
            grouped["facts_to_verify"].append(verification)
            normalized_claims.append(verification)

        if generated:
            for section in ("applicable_basis", "procedure_requirements"):
                if not grouped[section]:
                    notices.append(
                        UncertaintyNotice(
                            kind="evidence_gap",
                            message=(
                                f"The case analysis has no supported {section} claim; "
                                "this section must not be treated as complete."
                            ),
                        )
                    )
        case = CaseAnalysis(
            applicable_basis=grouped["applicable_basis"],
            key_facts=grouped["key_facts"],
            facts_to_verify=grouped["facts_to_verify"],
            procedure_requirements=grouped["procedure_requirements"],
            available_courses_of_action=grouped["available_courses_of_action"],
            concrete_steps=grouped["concrete_steps"],
        )
        return case, normalized_claims


class WikiQAEngine(BaseQAEngine):
    """Wiki-as-SSOT question answering engine."""

    approach = "wiki_ssot"
    prompt_version = "qa-wiki-v1"
    approach_label = "wiki_ssot (compiled Wiki pages + graph + hybrid fallback)"

    def __init__(
        self,
        backend: Any,
        llm: GenerationClient,
        config: QAConfig | None = None,
        *,
        reranker: Any = None,
    ) -> None:
        super().__init__(backend, llm, config)
        self.retriever = WikiRetriever(
            self.adapter,
            self.config.retrieval,
            reranker=reranker,
            rerank_config=self.config.rerank,
        )
        self.prompt_version = self.config.prompt_version

    def _retrieve(self, request: QueryRequest, *, today: date | None) -> RetrievalBundle:
        return self.retriever.retrieve(request, today=today)


class VectorRAGEngine(BaseQAEngine):
    """Ordinary vector RAG baseline over raw source chunks."""

    approach = "vector_rag"
    prompt_version = "qa-vector-v1"
    approach_label = "vector_rag (ordinary chunked vector retrieval over raw sources)"

    def __init__(
        self,
        backend: Any,
        llm: GenerationClient,
        config: QAConfig | None = None,
        *,
        index: Any = None,
        embedder: Any = None,
    ) -> None:
        super().__init__(backend, llm, config)
        self.retriever = VectorRAGRetriever(
            self.adapter,
            config=self.config.retrieval,
            index=index,
            embedder=embedder,
        )
        self.prompt_version = self.config.baseline_prompt_version

    def _retrieve(self, request: QueryRequest, *, today: date | None) -> RetrievalBundle:
        return self.retriever.retrieve(request, today=today)
