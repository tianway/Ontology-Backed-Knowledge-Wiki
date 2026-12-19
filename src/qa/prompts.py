"""Prompt templates shared by Wiki-as-SSOT and the vector RAG baseline."""

from __future__ import annotations

import json
from datetime import date
from typing import Any

from .models import Evidence, UncertaintyNotice
from .user_role import role_presentation_block

SYSTEM_PROMPT = """You are a legal knowledge assistant answering questions over public legal and procedural source material.

Follow these rules strictly:
1. Use ONLY the evidence supplied in the user message. Do not use outside legal knowledge. Never invent laws, provisions, article numbers, URLs, dates, quotes, or facts.
2. Every legal conclusion, requirement, recommendation or step must cite one or more evidence IDs (for example "E1") from the supplied evidence list. Only cite IDs that appear in the evidence list.
3. Default to the legal version in force on the query date. If the query is historical, answer for the requested historical date and state the date. If validity is unknown, say so explicitly.
4. If evidence conflicts, present the competing positions and state that the conflict prevents a single certain conclusion. Do not silently choose one.
5. If evidence is insufficient to answer, set uncertainty.insufficient_evidence to true and do not assert a certain legal conclusion. If the supplied evidence directly answers the question, set uncertainty.insufficient_evidence to false even when some other selected evidence items are unrelated or only 1-3 claims are needed.
6. If the question is a fictional case scenario, provide all six sections: applicable_basis, key_facts, facts_to_verify, procedure_requirements, available_courses_of_action, concrete_steps. Treat user-supplied scenario facts as unverified: put them in key_facts and list what must be confirmed in facts_to_verify with requires_verification=true. Do not assume unverified facts.
7. Answer in the language of the question.
8. Keep the answer terse and the JSON small: write ONE short claim per distinct legal point (one sentence, preferably <= 60 Chinese characters / <= 40 words) and cite supporting evidence IDs in that claim's evidence_ids. Use only the supplied selected evidence that actually supports that claim; never cite an evidence ID that does not support the claim's text. Do not emit one claim per evidence item or restate the same point. For a narrow single-provision question, output 1-3 claims total; for broader questions, output only as many claims (typically 3-5, max 8) as there are distinct legal points. Every non-case legal claim must have a non-empty evidence_ids array using only supplied IDs (for example ["E1"]); only key_facts/facts_to_verify items in a fictional case may leave evidence_ids empty. For a fictional case, still cover the six required sections briefly.
9. Do not copy or quote full statutory articles or long evidence excerpts; paraphrase the rule and include only the minimum wording needed. Keep "summary" to 1-2 short sentences grounded in the claims, and never add facts or numbers absent from the cited evidence. Return ONLY one complete JSON object with exactly the keys and value types shown below: no markdown fences, no extra keys, no commentary before or after the JSON.

Return valid JSON only, with this exact structure:
{
  "summary": "1-2 short sentences grounded in the claims",
  "claims": [
    {
      "text": "one short sentence stating one legal point; never copy a whole article",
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
    "summary": "1-2 short sentences grounded in the claims",
    "claims": [
        {
            "text": "one short sentence stating one legal point; never copy a whole article",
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

USER_PROMPT_TEMPLATE = """Question: {question}

Query date: {query_date} ({mode} validity requested)
Approach: {approach_label}{role_block}
Retrieval notices:
{notices}{conflict_block}{case_block}

Evidence (cite these IDs only):
{evidence}

Produce the JSON answer now."""


MAX_EVIDENCE_EXCERPT_CHARS = 800
MAX_WIKI_CLAIM_CHARS = 800


def _clip_prompt_text(text: str, limit: int) -> str:
    """Bound long statutory text in the prompt to keep JSON answers complete."""
    value = str(text or "").strip()
    if len(value) <= limit:
        return value
    return value[:limit].rstrip() + " …[truncated]"


def format_evidence(evidence: list[Evidence]) -> str:
    if not evidence:
        return "(no evidence retrieved)"
    blocks: list[str] = []
    for ev in evidence:
        validity = "unknown"
        validity_note = ""
        if ev.validity is not None:
            validity = ev.validity.determination or "unknown"
            if ev.validity.effective_from or ev.validity.effective_to:
                validity += (
                    f" (from {ev.validity.effective_from.isoformat() if ev.validity.effective_from else '?'}"
                    f" to {ev.validity.effective_to.isoformat() if ev.validity.effective_to else 'present'})"
                )
            if ev.validity.note:
                validity_note = ev.validity.note
        lines = [
            f"[{ev.evidence_id or '?'}]",
            f"  regulation/source title: {ev.display_title()}",
            f"  provision: {ev.provision_number or 'not specified'}",
            f"  official_url: {ev.official_url or 'not available'}",
            f"  source_id: {ev.source_id or 'not specified'}",
            f"  location: {ev.location_text() or 'not specified'}",
            f"  wiki_page: {ev.wiki_page or 'not specified'}",
            f"  validity: {validity}" + (f" - {validity_note}" if validity_note else ""),
        ]
        if ev.metadata.get("superseded_context"):
            lines.append("  context: superseded/not-in-force version kept only for version comparison")
        excerpt_text = (ev.excerpt or "").strip()
        wiki_claim_text = ev.metadata.get("wiki_claim_text")
        if wiki_claim_text:
            claim_text = str(wiki_claim_text).strip()
            # Avoid sending the same statutory text twice when the compiled
            # claim duplicates the source excerpt.
            if claim_text and claim_text != excerpt_text:
                lines.append(
                    f"  compiled wiki claim: {_clip_prompt_text(claim_text, MAX_WIKI_CLAIM_CHARS)}"
                )
            if ev.metadata.get("claim_id"):
                lines.append(f"  wiki claim_id: {ev.metadata['claim_id']}")
        wiki_context_text = ev.metadata.get("wiki_context_text")
        if wiki_context_text:
            lines.append(
                "  wiki context (compiled/derived retrieval context, NOT an original "
                f"source excerpt): {_clip_prompt_text(str(wiki_context_text), MAX_WIKI_CLAIM_CHARS)}"
            )
        lines.append(
            "  excerpt: "
            + (_clip_prompt_text(excerpt_text, MAX_EVIDENCE_EXCERPT_CHARS) or "(no excerpt)")
        )
        if not ev.is_substantive():
            lines.append(
                "  provenance_warning: no traceable original source location; "
                "do not treat this item as authoritative support"
            )
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def format_notices(notices: list[UncertaintyNotice]) -> str:
    if not notices:
        return "(none)"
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
    """Build chat messages for either approach.

    Both approaches use the same system prompt and answer format; only the
    evidence context and approach label differ, keeping the comparison
    comparable.
    """
    mode = "historical" if historical else "current"
    conflict_block = ""
    if conflicts:
        conflict_block = "\nConflicts detected in retrieved evidence:\n" + "\n".join(
            f"- {item.get('description', '')}" for item in conflicts
        )
    case_block = (
        "\nThis is a fictional case scenario. Fill all six case analysis sections: "
        "applicable_basis, key_facts, facts_to_verify, procedure_requirements, "
        "available_courses_of_action, concrete_steps. Mark unverified scenario facts "
        "in facts_to_verify with requires_verification=true."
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
    """Prompt metadata recorded in evaluation reports for reproducibility."""
    return {
        "version": version,
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt_template": USER_PROMPT_TEMPLATE,
        "response_schema": ANSWER_SCHEMA,
    }
