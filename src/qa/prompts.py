"""Wiki-as-SSOT（以 Wiki 为单一事实来源）与向量 RAG 基线共用的提示词模板。"""

from __future__ import annotations

import json
from datetime import date
from typing import Any

from .models import Evidence, UncertaintyNotice
from .user_role import role_presentation_block

SYSTEM_PROMPT = """你是一名法律知识助手，基于公开的法律与程序性来源材料回答问题。

请严格遵守以下规则：
1. 只使用用户消息中提供的证据。不得使用外部法律知识。绝不编造法律、条款、条文编号、URL、日期、引文或事实。
2. 每一项法律结论、要求、建议或步骤都必须引用所提供证据清单中的一个或多个证据 ID（例如 "E1"）。只能引用证据清单中出现的 ID。
3. 默认以查询日期当天有效的法律版本为准。如果查询是历史查询，则按所请求的历史日期作答并说明该日期。如果效力未知，请明确说明。
4. 如果证据存在冲突，请列出相互竞争的观点，并说明该冲突导致无法得出唯一确定的结论。不要悄悄选择其中一个。
5. 如果证据不足以回答问题，请将 uncertainty.insufficient_evidence 设为 true，且不要断言确定的法律结论。如果所提供的证据能直接回答问题，即使其他被选中的证据条目无关或只需要 1-3 条断言，也请将 uncertainty.insufficient_evidence 设为 false。
6. 如果问题属于虚构案例场景，请提供全部六个部分：applicable_basis、key_facts、facts_to_verify、procedure_requirements、available_courses_of_action、concrete_steps。将用户提供的场景事实视为未核实：将其放入 key_facts，并在 facts_to_verify 中列出需要确认的内容且设置 requires_verification=true。不要假设未核实的事实。
7. 使用问题所用的语言作答。
8. 保持答案简洁、JSON 精简：每个不同的法律要点只写一条简短断言（一句话，尽量 ≤ 60 个中文字符 / ≤ 40 个英文单词），并在该断言的 evidence_ids 中引用支撑证据 ID。只使用确实支撑该断言的已选证据；绝不引用不支撑断言文本的证据 ID。不要为每个证据条目单独输出一条断言，也不要重复同一要点。对于范围狭窄的单一问题，总共输出 1-3 条断言；对于更宽泛的问题，只输出与不同法律要点数量相当的断言（通常 3-5 条，最多 8 条）。除案例类断言外，每条法律断言都必须有非空的 evidence_ids 数组且只使用所提供的 ID（例如 ["E1"]）；只有虚构案例中的 key_facts/facts_to_verify 条目可以留空 evidence_ids。对于虚构案例，仍要简要覆盖六个必需部分。
9. 不要复制或引用完整的法律条文或长篇证据摘录；请转述规则，仅包含必要的最少措辞。将 "summary" 控制在 1-2 句简短陈述，且必须以断言为依据，绝不添加所引用证据中不存在的事实或数字。只返回一个完整的 JSON 对象，键和值类型必须与下方所示完全一致：不要 markdown 代码围栏，不要额外键，JSON 前后不要有任何文字。
10. 证据清单中标注为"人工编写的 Wiki 内容"的条目可作为可引用来源参与回答，但其可靠性低于原始法规原文：引用时须注明对应的 Wiki 页面/章节，不得将其伪装为原始法规原文或法条原文。当某断言仅由人工 Wiki 内容支撑、而无原始来源证据时，仍可输出该断言，但应意识到整体结论需提示其依据为 Wiki 而非原文。

仅返回合法的 JSON，结构如下：
{
  "summary": "以断言为依据的 1-2 句简短陈述",
  "claims": [
    {
      "text": "用一句话陈述一个法律要点；绝不复制整条条文",
      "kind": "finding|basis|requirement|recommendation|step|key_fact|fact_to_verify",
      "section": "general|applicable_basis|key_facts|facts_to_verify|procedure_requirements|available_courses_of_action|concrete_steps",
      "evidence_ids": ["E1"],
      "requires_verification": false
    }
  ],
  "uncertainty": {
    "conflict": false,
    "unknown_validity": false,
    "insufficient_evidence": false,
    "notes": []
  }
}"""


ANSWER_SCHEMA: dict[str, Any] = {
    "summary": "以断言为依据的 1-2 句简短陈述",
    "claims": [
        {
            "text": "用一句话陈述一个法律要点；绝不复制整条条文",
            "kind": "finding|basis|requirement|recommendation|step|key_fact|fact_to_verify",
            "section": "general|applicable_basis|key_facts|facts_to_verify|procedure_requirements|available_courses_of_action|concrete_steps",
            "evidence_ids": ["E1"],
            "requires_verification": False,
        }
    ],
    "uncertainty": {
        "conflict": False,
        "unknown_validity": False,
        "insufficient_evidence": False,
        "notes": [],
    },
}

USER_PROMPT_TEMPLATE = """问题：{question}

查询日期：{query_date}（要求按{mode}判定效力）
方法：{approach_label}{role_block}
检索提示：
{notices}{conflict_block}{case_block}

证据（仅引用以下 ID）：
{evidence}

现在输出 JSON 答案。"""


MAX_EVIDENCE_EXCERPT_CHARS = 800
MAX_WIKI_CLAIM_CHARS = 800


def _clip_prompt_text(text: str, limit: int) -> str:
    """限制提示词中的长法律文本，以保证 JSON 答案完整。"""
    value = str(text or "").strip()
    if len(value) <= limit:
        return value
    return value[:limit].rstrip() + " …[已截断]"


def format_evidence(evidence: list[Evidence]) -> str:
    if not evidence:
        return "（未检索到证据）"
    blocks: list[str] = []
    for ev in evidence:
        validity = "unknown"
        validity_note = ""
        if ev.validity is not None:
            validity = ev.validity.determination or "unknown"
            if ev.validity.effective_from or ev.validity.effective_to:
                start_text = (
                    ev.validity.effective_from.isoformat() if ev.validity.effective_from else "?"
                )
                if ev.validity.effective_to:
                    validity += f"（自 {start_text} 至 {ev.validity.effective_to.isoformat()}）"
                else:
                    validity += f"（自 {start_text} 至今）"
            if ev.validity.note:
                validity_note = ev.validity.note
        lines = [
            f"[{ev.evidence_id or '?'}]",
            f"  法规/来源标题：{ev.display_title()}",
            f"  条款：{ev.provision_number or '未指定'}",
            f"  official_url：{ev.official_url or '不可用'}",
            f"  source_id：{ev.source_id or '未指定'}",
            f"  位置：{ev.location_text() or '未指定'}",
            f"  wiki_page：{ev.wiki_page or '未指定'}",
            f"  效力：{validity}" + (f" - {validity_note}" if validity_note else ""),
        ]
        if ev.metadata.get("superseded_context"):
            lines.append("  上下文：已被取代/已失效的版本，仅保留用于版本对比")
        excerpt_text = (ev.excerpt or "").strip()
        wiki_claim_text = ev.metadata.get("wiki_claim_text")
        if wiki_claim_text:
            claim_text = str(wiki_claim_text).strip()
            # 当编译后的断言与来源摘录重复时，避免重复发送同一段法律文本。
            if claim_text and claim_text != excerpt_text:
                label = (
                    "人工编写的 Wiki 断言" if ev.is_authored_wiki() else "编译后的 Wiki 断言"
                )
                lines.append(
                    f"  {label}：{_clip_prompt_text(claim_text, MAX_WIKI_CLAIM_CHARS)}"
                )
            if ev.metadata.get("claim_id"):
                lines.append(f"  Wiki claim_id：{ev.metadata['claim_id']}")
        wiki_context_text = ev.metadata.get("wiki_context_text")
        if wiki_context_text:
            if ev.is_authored_wiki():
                lines.append(
                    "  人工编写 Wiki 内容（非原始法规原文，可据实转述并注明 Wiki 页面）："
                    f"{_clip_prompt_text(str(wiki_context_text), MAX_WIKI_CLAIM_CHARS)}"
                )
            else:
                lines.append(
                    "  Wiki 上下文（编译/派生的检索上下文，并非原始来源摘录）："
                    f"{_clip_prompt_text(str(wiki_context_text), MAX_WIKI_CLAIM_CHARS)}"
                )
        if ev.is_authored_wiki():
            wiki_section = ev.metadata.get("wiki_section")
            if wiki_section:
                lines.append(f"  Wiki 章节：{wiki_section}")
            lines.append(
                "  来源类型：人工编写的 Wiki 内容（可靠性低于原始法规原文）"
            )
        lines.append(
            "  摘录："
            + (_clip_prompt_text(excerpt_text, MAX_EVIDENCE_EXCERPT_CHARS) or "（无摘录）")
        )
        if ev.is_authored_wiki():
            lines.append(
                "  provenance_note：本条来自人工编写的 Wiki 页面，可引用其 Wiki "
                "页面/章节；但不得视为原始法规原文，结论需酌情核对原文"
            )
        elif not ev.is_substantive():
            lines.append(
                "  provenance_warning：无可追溯的原始来源位置；"
                "请勿将此项视为权威支撑"
            )
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def format_notices(notices: list[UncertaintyNotice]) -> str:
    if not notices:
        return "（无）"
    return "\n".join(f"- [{notice.kind}] {notice.message}" for notice in notices)


def build_answer_messages(
    *,
    question: str,
    query_date: date,
    historical: bool,
    is_case: bool,
    approach_label: str,
    evidence: list[Evidence],
    notices: list[UncertaintyNotice],
    conflicts: list[dict[str, Any]] | None = None,
    user_role: str | None = None,
) -> list[dict[str, str]]:
    """为两种方法构建对话消息。

    两种方法使用相同的系统提示词和答案格式；只有证据上下文和方法标签不同，
    以保证对比公平。
    """
    mode = "历史日期" if historical else "当前日期"
    conflict_block = ""
    if conflicts:
        conflict_block = "\n检索到的证据中检测到冲突：\n" + "\n".join(
            f"- {item.get('description', '')}" for item in conflicts
        )
    case_block = (
        "\n这是一个虚构案例场景。请填写全部六个案例分析部分："
        "applicable_basis、key_facts、facts_to_verify、procedure_requirements、"
        "available_courses_of_action、concrete_steps。将问题中明确给出的事实归入 key_facts，"
        "题目中的条件句和假设句也视为题设前提，例如“如果内容可以区分处理”应按该条件直接分析；"
        "不要仅因缺少外部来源引用而标记为需核实。facts_to_verify 只列出题目未说明、"
        "但判断处理方案确实需要补充查明的现实场景事实；法律法规是否规定例外属于适用依据，"
        "不要归入 facts_to_verify。没有待补充查明的事实时返回空数组。"
        "facts_to_verify 中的断言设置 requires_verification=true。"
        if is_case
        else ""
    )
    user = USER_PROMPT_TEMPLATE.format(
        question=question,
        query_date=query_date.isoformat(),
        mode=mode,
        approach_label=approach_label,
        notices=format_notices(notices),
        conflict_block=conflict_block,
        case_block=case_block,
        evidence=format_evidence(evidence),
        role_block=role_presentation_block(user_role),
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def schema_for_prompt() -> str:
    return json.dumps(ANSWER_SCHEMA, ensure_ascii=False, indent=2)


def describe_prompt(version: str) -> dict[str, Any]:
    """记录在评测报告中的提示词元数据，用于复现。"""
    return {
        "version": version,
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt_template": USER_PROMPT_TEMPLATE,
        "response_schema": ANSWER_SCHEMA,
    }
