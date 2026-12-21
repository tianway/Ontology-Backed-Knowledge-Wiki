"""从 QA :class:`~qa.models.Answer` 到前端 HTTP 契约的适配器。

与 ``docs/API_CONTRACT.md`` 中记录的规范 ``POST /api/query`` 响应结构保持一致，
使共享的 FastAPI 后端无需重复实现映射逻辑即可暴露 QA 答案。
"""

from __future__ import annotations

from typing import Any

from .models import Answer, AnswerClaim, Evidence


def _claim_confidence(claim: AnswerClaim, answer: Answer) -> str:
    if not claim.supported:
        return "insufficient_evidence"
    if any(n.kind == "conflict" for n in answer.notices) and claim.evidence:
        return "conflict"
    if any(
        ev.validity and ev.validity.determination == "unknown" for ev in claim.evidence
    ):
        return "unknown_validity"
    if claim.requires_verification:
        return "partial"
    return "supported"


_EVIDENCE_METADATA_KEYS = (
    "authored_wiki",
    "wiki_context_only",
    "wiki_section",
    "wiki_context_text",
    "page_type",
    "wiki_context_page",
)


def _evidence_payload(ev: Evidence) -> dict[str, Any]:
    location = ev.location_text() or ev.wiki_page or ""
    payload: dict[str, Any] = {
        "source_id": ev.source_id,
        "regulation_name": ev.regulation_name or ev.source_title,
        "provision_number": ev.provision_number,
        "official_url": ev.official_url,
        "wiki_page": ev.wiki_page,
        "location": location,
        "excerpt": ev.excerpt,
    }
    metadata = {
        key: ev.metadata[key]
        for key in _EVIDENCE_METADATA_KEYS
        if ev.metadata.get(key) not in (None, "", False)
    }
    if metadata:
        # 保留人工编写 Wiki 内容的来源类型/章节/正文等元数据，供前端区分展示；
        # 原始来源证据通常不携带这些键。
        payload["metadata"] = metadata
    if ev.metadata.get("issuing_authority"):
        payload["issuing_authority"] = ev.metadata["issuing_authority"]
    if ev.validity and ev.validity.effective_from:
        payload["effective_date"] = ev.validity.effective_from.isoformat()
    if ev.validity and ev.validity.status:
        payload["validity_status"] = ev.validity.status
    return payload


def _validity_notice(answer: Answer) -> str:
    kinds = {n.kind for n in answer.notices}
    if "insufficient_evidence" in kinds or answer.status == "insufficient_evidence":
        return "insufficient_evidence"
    if "conflict" in kinds or answer.status == "conflict":
        return "conflict"
    if "unknown_validity" in kinds:
        return "unknown_validity"
    if answer.historical_query:
        return f"historical_as_of_{answer.query_date.isoformat()}"
    if answer.status == "error":
        # 生成失败时并未核实任何现行有效的依据。
        return "insufficient_evidence"
    if "unsupported_claim" in kinds or "evidence_gap" in kinds:
        # 答案中部分断言缺少可追溯的支撑证据；
        # 不要将整个答案宣称为现行有效。
        return "insufficient_evidence"
    return "current_effective"


def answer_to_api_payload(
    answer: Answer,
    *,
    mode: str | None = None,
    baseline_comparison: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """将 :class:`Answer` 转换为规范的 API 响应载荷。"""
    mode_value = mode or ("wiki" if answer.approach == "wiki_ssot" else "vector_baseline")
    flags: list[str] = []
    for notice in answer.notices:
        if notice.kind not in flags:
            flags.append(notice.kind)

    claims_payload: list[dict[str, Any]] = []
    for claim in answer.claims:
        claims_payload.append(
            {
                "claim_id": claim.claim_id,
                "statement": claim.text,
                "confidence": _claim_confidence(claim, answer),
                "validity_status": (
                    claim.evidence[0].validity.status
                    if claim.evidence and claim.evidence[0].validity
                    else None
                ),
                "evidence": [_evidence_payload(ev) for ev in claim.evidence],
                "section": claim.section,
                "requires_verification": claim.requires_verification,
            }
        )

    conflicts_payload: list[dict[str, Any]] = []
    for idx, notice in enumerate(answer.conflicts(), start=1):
        positions: list[dict[str, Any]] = []
        for ev in answer.citations:
            if notice.evidence_ids and ev.evidence_id not in notice.evidence_ids:
                continue
            positions.append(
                {
                    "statement": ev.excerpt or "",
                    "regulation_name": ev.regulation_name or ev.source_title,
                    "provision_number": ev.provision_number,
                    "effective_date": (
                        ev.validity.effective_from.isoformat()
                        if ev.validity and ev.validity.effective_from
                        else None
                    ),
                    "source_url": ev.official_url,
                }
            )
        conflicts_payload.append(
            {
                "topic": f"conflict-{idx}",
                "description": notice.message,
                "positions": positions,
            }
        )

    case_analysis_payload: dict[str, list[str]] | None = None
    if answer.case_analysis is not None:
        case_analysis_payload = {
            section: [claim.text for claim in getattr(answer.case_analysis, section)]
            for section in (
                "applicable_basis",
                "key_facts",
                "facts_to_verify",
                "procedure_requirements",
                "available_courses_of_action",
                "concrete_steps",
            )
        }

    wiki_pages_used: list[str] = []
    for ev in answer.citations:
        if ev.wiki_page and ev.wiki_page not in wiki_pages_used:
            wiki_pages_used.append(ev.wiki_page)
    latency_ms = None
    if answer.model is not None:
        latency_ms = answer.model.extra.get("latency_ms")
    retrieval_trace: dict[str, Any] = {
        "strategy": "+".join(answer.retrieval.channels_used) or "none",
        "wiki_pages_used": wiki_pages_used,
        "graph_hops": answer.retrieval.query_plan.get("graph_hops")
        or answer.retrieval.retrieval_params.get("graph_hops"),
        "chunk_count": len(answer.retrieval.retrieved_evidence),
        "latency_ms": latency_ms,
        "channels_attempted": answer.retrieval.channels_attempted,
        "filtered_out": answer.retrieval.filtered_out,
    }
    rerank_trace = answer.retrieval.retrieval_params.get("rerank")
    if rerank_trace is not None:
        # 仅在可选的重排阶段执行或尝试执行时出现；
        # 包含 provider/model/top_n/scores，绝不包含凭据。
        retrieval_trace["rerank"] = rerank_trace
    evidence_selection = answer.retrieval.retrieval_params.get("evidence_selection")
    if evidence_selection is not None:
        # 记录候选证据数量、提示词证据数量（预算）、
        # 裁剪规则以及保留了哪些证据组。
        retrieval_trace["evidence_selection"] = evidence_selection
    return {
        "question": answer.question,
        "mode": mode_value,
        "as_of_date": answer.query_date.isoformat() if answer.historical_query else None,
        "answer": answer.summary,
        "status": answer.status,
        "validity_notice": _validity_notice(answer),
        "uncertainty_flags": flags,
        "notices": [
            {
                "kind": n.kind,
                "message": n.message,
                "evidence_ids": n.evidence_ids,
                "claim_ids": n.claim_ids,
            }
            for n in answer.notices
        ],
        "conflicts": conflicts_payload,
        "claims": claims_payload,
        "case_analysis": case_analysis_payload,
        "retrieval_trace": retrieval_trace,
        "index_metadata": answer.index_metadata,
        "model": answer.model.model_dump(mode="json") if answer.model else None,
        "prompt_version": answer.prompt_version,
        "error": answer.error,
        "baseline_comparison": baseline_comparison,
    }
