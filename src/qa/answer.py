"""Wiki-as-SSOT 与向量 RAG 答案引擎。"""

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
    "从活动索引中检索到的证据不足；无法给出确定的法律结论。"
)

AUTHORED_WIKI_CAVEAT_MESSAGE = (
    "本回答的依据来自人工编写的 Wiki 页面内容，而非原始法规原文；"
    "其可靠性低于可溯源的原始来源，请按 Wiki 页面/章节引用并酌情核对原文。"
)


def _grounded_summary(claims: list[AnswerClaim]) -> str:
    """仅由有实质支撑的断言构建的确定性摘要。"""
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
    """仅当断言有可追溯的原始来源证据支撑时返回 True。

    标记为待核实的事实（包括生成的核实占位项）、无来源的 Wiki 自描述，
    以及没有原文位置的图事实，都不能支撑确定的法律结论。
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
    """小写单词 token 加中文二元组（单个中文字符保持不变）。"""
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
    """提取规范化的数值量（阿拉伯数字和中文数字）。

    像 ``E999`` 这样的证据 ID 不算作数值。中文数字只在后接单位/量词时才读取，
    因此像 一定/一般 这样的词不会被登记为编造的数值。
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
    """保守检查断言内容是否来自其引用的证据。

    拒绝引用证据中不存在的编造数值（金额、期限、百分比），以及与证据文字相同
    但几乎没有词法重合的断言。跨语言转述和通用占位措辞不会在词法层面被拒绝。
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
        # 中文文本被切分为重叠的二元组；编造的断言仍会与任何中文句子
        # 共享通用二元组。
        return overlap / len(claim_tokens) >= 0.25
    # 拉丁文字断言：允许简短的通用占位断言（不含数字、无实质重合），
    # 同时拒绝更长的不相关断言。
    if overlap == 0 and not _ARABIC_QUANTITY_RE.search(_EVIDENCE_ID_RE.sub(" ", text or "")):
        return True
    return overlap / len(claim_tokens) >= 0.25


def _is_meta_only(fragment: str) -> bool:
    remaining = _SUMMARY_META_RE.sub("", fragment or "")
    remaining = re.sub(r"[\s\W_]+", "", remaining, flags=re.UNICODE)
    return not remaining


def _summary_grounded_in_claims(summary: str, claims: list[AnswerClaim]) -> bool:
    """仅当摘要的每个分句都有受支持断言作为依据时返回 True。

    每个分句的数值都必须出现在受支持的断言中，并且除非它纯粹是元/框架文本，
    还必须有足够的词法重合。空摘要或无法核实的摘要返回 False，以便调用方回退到
    确定性的有据摘要。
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
    """解析模型响应中的 JSON，容许 markdown 代码围栏。"""
    raw = (text or "").strip()
    if not raw:
        raise ModelOutputError("模型返回了空响应")
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}")
        if start == -1 or end <= start:
            raise ModelOutputError("模型输出不包含 JSON 对象")
        try:
            data = json.loads(raw[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ModelOutputError(f"模型输出不是合法的 JSON：{exc}") from exc
    if not isinstance(data, dict):
        raise ModelOutputError("模型输出必须是 JSON 对象")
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
        except Exception as exc:  # pragma: no cover - 围绕共享后端的防御性处理
            return {"error": f"索引元数据不可用：{exc}"}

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
        # 由受信任的调用方按请求解析的呈现岗位；它绝不存储在引擎上，
        # 因此并发请求之间不会泄漏岗位。
        request_role = normalize_user_role(user_role)
        try:
            bundle = self._retrieve(request, today=today)
        except RerankError as exc:
            # 失败关闭：启用重排且重排调用失败时，不得悄悄基于未重排的顺序作答，
            # 也不得调用生成模型。返回一个安全的错误答案，并在检索轨迹中记录
            # 脱敏后的重排失败信息。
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
                summary="由于检索重排失败，无法生成答案。",
                notices=[
                    UncertaintyNotice(
                        kind="evidence_gap",
                        message=(
                            "检索重排失败；未基于未重排的结果生成答案。"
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
        has_substantive_evidence = any(
            ev.is_substantive() for ev in bundle.evidence
        )
        has_authored_wiki_evidence = any(
            ev.is_authored_wiki() for ev in bundle.evidence
        )

        if (
            not bundle.evidence
            or (not has_substantive_evidence and not has_authored_wiki_evidence)
        ):
            # 没有可追溯的原始来源证据、也没有人工编写的 Wiki 证据时不要调用模型：
            # 否则占位项、无来源的 Wiki 自描述和无位置的图事实会诱使模型编造。
            # 注意：检索层可能在缺乏实质性证据时附加 insufficient_evidence 提示；
            # 当仍有人工 Wiki 证据时，该提示仅表示原始来源 grounding 不足，
            # 不应阻止基于 Wiki 内容的回答（其状态会被限制为 answered_with_caveats）。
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
                # 在将截断的 JSON 答案视为失败之前，先以更大的补全预算重试一次。
                # 部分 JSON 绝不会被解析或作为答案呈现。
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
                # 输出触及模型/token 上限：部分 JSON 绝不会被解析或作为答案呈现。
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
                        "由于模型输出在生成完整的 JSON 答案前被截断，无法生成答案。"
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
                        "模型输出在生成完整的 JSON 答案前被截断"
                        f"（finish_reason={result.finish_reason!r}{limit_note}）；"
                        "部分输出已被丢弃，不作为答案。"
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
                summary="由于模型调用或输出失败，无法生成答案。",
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
        """要求模型引用或删除缺少有效证据的断言，仅尝试一次。

        只有当修复后的答案中不受支持的断言更少时才会采纳；否则保留原始答案
        （及其明确的不受支持提示）。修复失败绝不会把有效答案变成错误。
        """
        unsupported = [c for c in original_answer.claims if not c.supported]
        if not unsupported:
            return None
        listing = "; ".join(f"{c.claim_id}: {c.text}" for c in unsupported)
        repair_prompt = (
            "你上一次的 JSON 答案包含未被所提供证据 ID 支撑的断言："
            f"{listing}。请重写完整的 JSON 答案。每条断言都必须引用所提供证据清单中"
            "一个或多个支撑其文本的证据 ID；"
            "删除任何无法由所提供证据 ID 支撑的断言。"
            "只返回符合相同 schema 的完整 JSON 对象。"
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
        # 如果模型返回了显式的 case_analysis 对象，也一并接受。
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
            if plan.is_case and section == "key_facts":
                requires_verification = False
            needs_evidence = not (
                section in NO_EVIDENCE_SECTIONS or kind in NO_EVIDENCE_KINDS
            )
            substantive_claim_evidence = [
                ev for ev in claim_evidence if ev.is_substantive()
            ]
            authored_wiki_claim_evidence = [
                ev for ev in claim_evidence if ev.is_authored_wiki()
            ]
            supported = True
            authored_wiki_only = bool(
                needs_evidence
                and not substantive_claim_evidence
                and authored_wiki_claim_evidence
            )
            if needs_evidence and not substantive_claim_evidence and not authored_wiki_claim_evidence:
                # 空证据、无效引用、无来源的 Wiki 自描述以及无位置的图事实
                # 都不能支撑法律断言。
                supported = False
            claim_metadata: dict[str, Any] = {}
            if invalid_ids:
                claim_metadata["invalid_evidence_ids"] = invalid_ids
            non_substantive_only = bool(
                claim_evidence
                and not substantive_claim_evidence
                and not authored_wiki_claim_evidence
            )
            if non_substantive_only:
                claim_metadata["non_substantive_evidence_ids"] = valid_ids
            elif authored_wiki_only:
                # 仅由人工编写 Wiki 证据支撑的断言：可保留为受支持（参与回答），
                # 但标记为仅 Wiki 来源，且不计入"实质性受支持断言"，以确保
                # 纯 Wiki 答案状态为 answered_with_caveats 而非 answered。
                claim_metadata["authored_wiki_only"] = True
                claim_metadata["authored_wiki_evidence_ids"] = [
                    ev.evidence_id for ev in authored_wiki_claim_evidence if ev.evidence_id
                ]
            elif len(substantive_claim_evidence) != len(claim_evidence):
                # 与真实来源证据一同引用的 Wiki/页面/图上下文仅作为上下文；
                # 不会作为来源引用呈现。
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
                # 当断言文本声称了证据中不存在的不相关金额/事实时，
                # 仅引用有效的证据 ID 是不够的。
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
                # 无证据/证据无效的断言，以及仅引用非实质上下文（如
                # wiki_context_only）的断言，在独立答案和混合答案中都会被标记为
                # 不受支持。它们绝不计为支撑或真实引用。
                unsupported_claims.append(claim)

        if unsupported_claims:
            notices.append(
                UncertaintyNotice(
                    kind="unsupported_claim",
                    message=(
                        "部分模型断言未被有效的检索证据支撑"
                        f"（{', '.join(c.claim_id for c in unsupported_claims)}），"
                        "已标记为不受支持；它们不能支撑确定的法律结论。"
                    ),
                    claim_ids=[c.claim_id for c in unsupported_claims],
                )
            )
        if invalid_ref_claims:
            notices.append(
                UncertaintyNotice(
                    kind="unsupported_claim",
                    message=(
                        "模型为断言引用了不在检索证据集合中的证据 ID："
                        f"{', '.join(invalid_ref_claims)}；"
                        "这些引用已被忽略。"
                    ),
                    claim_ids=invalid_ref_claims,
                )
            )
        if not claims and summary:
            notices.append(
                UncertaintyNotice(
                    kind="evidence_gap",
                    message=(
                        "模型未返回与证据关联的断言级陈述；"
                        "该摘要没有可追溯的断言支撑。"
                    ),
                )
            )

        # 纳入模型报告的不确定性标记，同时不隐藏检索提示。
        uncertainty = data.get("uncertainty") if isinstance(data.get("uncertainty"), dict) else {}
        if uncertainty.get("conflict") and not any(n.kind == "conflict" for n in notices):
            notices.append(
                UncertaintyNotice(
                    kind="conflict",
                    message="模型报告证据存在冲突；应展示相互竞争的观点。",
                )
            )
        if uncertainty.get("unknown_validity") and not any(
            n.kind == "unknown_validity" for n in notices
        ):
            notices.append(
                UncertaintyNotice(
                    kind="unknown_validity",
                    message="模型报告支撑证据的效力未知。",
                )
            )
        model_insufficient = bool(uncertainty.get("insufficient_evidence"))
        if model_insufficient and not any(
            n.kind == "insufficient_evidence" for n in notices
        ):
            notices.append(
                UncertaintyNotice(
                    kind="insufficient_evidence",
                    message="模型报告检索到的证据不足以回答。",
                )
            )

        case_analysis: CaseAnalysis | None = None
        if plan.is_case:
            case_analysis, claims = self._build_case_analysis(
                claims, bundle, notices, generated=True
            )

        # 显式的法规/条款引用覆盖要求：每个被请求的（法规、条款）对都必须由
        # 实质性的最终引用支撑；否则报告缺失的对，确保部分答案绝不会被呈现为
        # 完整的 "answered" 结果。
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
        authored_wiki_supported_claims = [
            c
            for c in claims
            if c.supported
            and not _claim_has_substantive_support(c)
            and c.metadata.get("authored_wiki_only")
        ]
        summary_replaced_for_grounding = False
        if substantive_supported_claims and (
            unsupported_claims or invalid_ref_claims
        ):
            # 当任何断言被拒绝（缺少/无效证据 ID、非实质上下文，或断言文本与
            # 引用证据无关）时，模型的自由文本摘要即缺乏依据。将其替换为受支持
            # 断言的确定性摘要；不受支持的条目仍保持可见，并逐一标记为不受支持。
            grounded = _grounded_summary(substantive_supported_claims)
            if grounded:
                summary = grounded
        elif substantive_supported_claims and not _summary_grounded_in_claims(
            summary, substantive_supported_claims
        ):
            # 即使每条断言都单独受支持，顶层摘要仍可能断言不相关的结论。
            # 只保留能对照受支持断言核实的内容；否则回退到确定性的有据摘要。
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
                        "模型摘要未得到受支持断言的支撑，"
                        "已替换为仅由这些断言推导出的确定性摘要。"
                    ),
                )
            )
        if not substantive_supported_claims and not authored_wiki_supported_claims:
            # 没有任何断言与可追溯证据或人工 Wiki 证据相关联：拒绝确定的法律结论，
            # 并将任何自信的模型摘要替换为安全、确定性的摘要。
            status: AnswerStatus = "insufficient_evidence"
            if not any(n.kind == "insufficient_evidence" for n in notices):
                notices.append(
                    UncertaintyNotice(kind="insufficient_evidence", message=INSUFFICIENT_SUMMARY)
                )
            summary = INSUFFICIENT_SUMMARY
        elif model_insufficient:
            status = "insufficient_evidence"
            summary = INSUFFICIENT_SUMMARY
        elif not substantive_supported_claims and authored_wiki_supported_claims:
            # 仅有人工编写 Wiki 证据支撑的回答：允许呈现，但限制为带注意事项的
            # 回答，并明确说明其依据来自 Wiki 而非原始法规原文。
            status = "answered_with_caveats"
            if not any(
                n.kind == "evidence_gap" and AUTHORED_WIKI_CAVEAT_MESSAGE in n.message
                for n in notices
            ):
                notices.append(
                    UncertaintyNotice(
                        kind="evidence_gap",
                        message=AUTHORED_WIKI_CAVEAT_MESSAGE,
                    )
                )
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
                if ev.is_substantive() or ev.is_authored_wiki()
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
                # 案例答案中的通用断言视为适用依据。
                section = "applicable_basis"
            claim.section = section
            if section == "facts_to_verify" and not claim.evidence:
                claim.requires_verification = True
            elif section == "key_facts":
                claim.requires_verification = False
            grouped[section].append(claim)
            normalized_claims.append(claim)

        if generated:
            for section in ("applicable_basis", "procedure_requirements"):
                if not grouped[section]:
                    notices.append(
                        UncertaintyNotice(
                            kind="evidence_gap",
                            message=(
                                f"案例分析缺少受支持的 {section} 断言；"
                                "不得将该部分视为完整。"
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
    """Wiki-as-SSOT 问答引擎。"""

    approach = "wiki_ssot"
    prompt_version = "qa-wiki-v1"
    approach_label = "wiki_ssot（编译后的 Wiki 页面 + 图 + 混合检索回退）"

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
    """对原始来源分块的普通向量 RAG 基线。"""

    approach = "vector_rag"
    prompt_version = "qa-vector-v1"
    approach_label = "vector_rag（对原始来源的普通分块向量检索）"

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
