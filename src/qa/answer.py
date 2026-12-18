"""Wiki-as-SSOT and vector RAG answer engines."""

from __future__ import annotations

import json
import re
from datetime import date
from typing import Any

from .backend import SharedBackendAdapter
from .config import QAConfig
from .llm import GenerationClient, GenerationResult, ModelCallError, ModelOutputError
from .models import (
    Answer,
    AnswerClaim,
    AnswerStatus,
    CaseAnalysis,
    Evidence,
    ModelInfo,
    QueryOptions,
    QueryRequest,
    UncertaintyNotice,
    utcnow,
)
from .prompts import build_answer_messages
from .retrieval import RetrievalBundle, VectorRAGRetriever, WikiRetriever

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
    ) -> Answer:
        bundle = self._retrieve(request, today=today)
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
        )
        try:
            result = self.llm.generate(messages, json_mode=True)
            data = parse_model_json(result.text)
            return self._build_answer(
                request=request,
                bundle=bundle,
                data=data,
                result=result,
                index_metadata=index_metadata,
            )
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
                model=self._model_info(),
                prompt_version=self.prompt_version,
                retrieval=bundle.trace,
                error=str(exc),
            )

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

        substantive_supported_claims = [
            c for c in claims if _claim_has_substantive_support(c)
        ]
        if (unsupported_claims or invalid_ref_claims) and substantive_supported_claims:
            # The model's free-text summary is not grounded when any claim was
            # rejected (missing/invalid evidence IDs or non-substantive
            # context).  Replace it with a deterministic summary of the
            # supported claims; the unsupported items remain visible and are
            # individually marked unsupported below.
            grounded = _grounded_summary(substantive_supported_claims)
            if grounded:
                summary = grounded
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

    def __init__(self, backend: Any, llm: GenerationClient, config: QAConfig | None = None) -> None:
        super().__init__(backend, llm, config)
        self.retriever = WikiRetriever(self.adapter, self.config.retrieval)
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
