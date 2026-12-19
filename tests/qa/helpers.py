"""Shared helpers and synthetic test fixtures for QA tests.

All legal-looking text here is an invented synthetic fixture used only to test
plumbing; it is NOT real legal source material.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date, datetime, timezone
from typing import Any, Callable

from qa.llm import GenerationResult, ModelCallError
from qa.memory_backend import InMemoryKnowledgeBackend
from qa.models import Answer, AnswerClaim, CaseAnalysis, Evidence, ValidityInfo

SYNTHETIC_NOTICE = "SYNTHETIC TEST FIXTURE - NOT LEGAL SOURCE MATERIAL"


class FakeLLM:
    """Deterministic test generation client.  Never used by production code."""

    def __init__(
        self,
        responder: Callable[[list[dict[str, str]]], Any] | None = None,
        *,
        model: str = "fake-generation-model",
        provider: str = "fake",
        model_version: str = "fake-v1",
        temperature: float = 0.0,
        finish_reason: str = "stop",
        finish_reasons: list[str] | None = None,
    ) -> None:
        self.responder = responder or default_responder
        self.calls: list[list[dict[str, str]]] = []
        self.call_kwargs: list[dict[str, Any]] = []
        self.finish_reason = finish_reason
        self.finish_reasons = list(finish_reasons) if finish_reasons else None
        self._info = {
            "provider": provider,
            "model": model,
            "model_version": model_version,
            "base_url": "fake://local",
            "temperature": temperature,
            "max_tokens": 8192,
        }

    @property
    def info(self) -> dict[str, Any]:
        return dict(self._info)

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = True,
    ) -> GenerationResult:
        self.calls.append(messages)
        self.call_kwargs.append(
            {"temperature": temperature, "max_tokens": max_tokens, "json_mode": json_mode}
        )
        output = self.responder(messages)
        if isinstance(output, Exception):
            raise output
        if isinstance(output, str):
            text = output
        else:
            text = json.dumps(output, ensure_ascii=False)
        finish_reason = self.finish_reason
        if self.finish_reasons is not None:
            call_index = len(self.calls) - 1
            if call_index < len(self.finish_reasons):
                finish_reason = self.finish_reasons[call_index]
        return GenerationResult(
            text=text,
            provider=self._info["provider"],
            model=self._info["model"],
            model_version=self._info["model_version"],
            usage={"prompt_tokens": 10, "completion_tokens": 10},
            finish_reason=finish_reason,
            latency_ms=1.0,
            raw={},
        )


class HashingEmbedder:
    """Deterministic token-hash embedder for baseline tests (not a production model)."""

    def __init__(self, dimensions: int = 128, model: str = "test-hash-embedding") -> None:
        self.dimensions = dimensions
        self._info = {
            "provider": "fake",
            "model": model,
            "model_version": "test",
            "base_url": "fake://local",
        }

    @property
    def info(self) -> dict[str, Any]:
        return dict(self._info)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * self.dimensions
            tokens = re.findall(r"[A-Za-z0-9]+|[\u4e00-\u9fff]", text or "")
            for token in tokens:
                digest = hashlib.sha1(token.lower().encode("utf-8")).digest()
                idx = int.from_bytes(digest[:4], "big") % self.dimensions
                vector[idx] += 1.0
            norm = sum(v * v for v in vector) ** 0.5
            if norm:
                vector = [v / norm for v in vector]
            vectors.append(vector)
        return vectors


def evidence_ids_from_prompt(messages: list[dict[str, str]]) -> list[str]:
    user = messages[-1]["content"]
    ids = re.findall(r"^\[(E\d+)\]", user, flags=re.MULTILINE)
    seen: list[str] = []
    for eid in ids:
        if eid not in seen:
            seen.append(eid)
    return seen


def default_responder(messages: list[dict[str, str]]) -> dict[str, Any]:
    ids = evidence_ids_from_prompt(messages)
    if not ids:
        return {
            "summary": "No supporting evidence was provided.",
            "claims": [],
            "uncertainty": {
                "conflict": False,
                "unknown_validity": False,
                "insufficient_evidence": True,
                "notes": [],
            },
        }
    claims = [
        {
            "text": f"Supported finding based on evidence {ids[0]}.",
            "kind": "finding",
            "section": "general",
            "evidence_ids": [ids[0]],
            "requires_verification": False,
        }
    ]
    if len(ids) > 1:
        claims.append(
            {
                "text": f"Additional finding based on evidence {ids[1]}.",
                "kind": "finding",
                "section": "general",
                "evidence_ids": [ids[1]],
                "requires_verification": False,
            }
        )
    return {
        "summary": "Summary grounded in the retrieved evidence.",
        "claims": claims,
        "uncertainty": {
            "conflict": False,
            "unknown_validity": False,
            "insufficient_evidence": False,
            "notes": [],
        },
    }


def case_responder(messages: list[dict[str, str]]) -> dict[str, Any]:
    ids = evidence_ids_from_prompt(messages)
    eid = ids[0] if ids else "E1"
    return {
        "summary": "Structured analysis of the fictional scenario based on retrieved evidence.",
        "claims": [
            {
                "text": "The synthetic regulation provision is the applicable basis.",
                "kind": "basis",
                "section": "applicable_basis",
                "evidence_ids": [eid],
            },
            {
                "text": "申请人称示例申请逾期提交。",
                "kind": "key_fact",
                "section": "key_facts",
                "evidence_ids": [],
                "requires_verification": True,
            },
            {
                "text": "Confirm the actual submission date and whether any extension was granted.",
                "kind": "fact_to_verify",
                "section": "facts_to_verify",
                "evidence_ids": [],
                "requires_verification": True,
            },
            {
                "text": "The application must include the example form and identification.",
                "kind": "requirement",
                "section": "procedure_requirements",
                "evidence_ids": [eid],
            },
            {
                "text": "The applicant may submit a corrected application.",
                "kind": "recommendation",
                "section": "available_courses_of_action",
                "evidence_ids": [eid],
            },
            {
                "text": "Prepare the example form, attach identification, and file with the receiving office.",
                "kind": "step",
                "section": "concrete_steps",
                "evidence_ids": [eid],
            },
        ],
        "uncertainty": {
            "conflict": False,
            "unknown_validity": False,
            "insufficient_evidence": False,
            "notes": [],
        },
    }


def make_backend(*, include_conflict_page: bool = False, include_unknown_page: bool = False) -> InMemoryKnowledgeBackend:
    """Build an in-memory synthetic corpus for tests."""
    new_validity = {
        "status": "effective",
        "effective_from": "2023-01-01",
    }
    old_validity = {
        "status": "amended",
        "effective_from": "2018-01-01",
        "effective_to": "2023-01-01",
    }
    evidence_new_1 = {
        "source_id": "src-new",
        "source_title": "示例现行条例",
        "regulation_name": "示例现行条例",
        "provision_number": "第一条",
        "official_url": "https://example.invalid/sources/src-new",
        "excerpt": "示例申请应当在十个工作日内提出。",
        "location": {"heading": "第一条", "page": 1},
        "validity": new_validity,
    }
    evidence_new_2 = {
        "source_id": "src-new",
        "source_title": "示例现行条例",
        "regulation_name": "示例现行条例",
        "provision_number": "第二条",
        "official_url": "https://example.invalid/sources/src-new",
        "excerpt": "申请材料包括示例申请表和身份证明。",
        "location": {"heading": "第二条", "page": 1},
        "validity": new_validity,
    }
    evidence_old_1 = {
        "source_id": "src-old",
        "source_title": "示例旧版条例",
        "regulation_name": "示例旧版条例",
        "provision_number": "第一条",
        "official_url": "https://example.invalid/sources/src-old",
        "excerpt": "示例申请应当在十五个工作日内提出。",
        "location": {"heading": "第一条", "page": 1},
        "validity": old_validity,
    }

    pages: list[dict[str, Any]] = [
        {
            "page_id": "concept-demo-application",
            "title": "示例申请程序",
            "page_type": "concept",
            "path": "wiki/concepts/示例申请程序.md",
            "body": "示例申请程序包括提交示例申请表。参见 [[procedure-demo]]。",
            "wikilinks": ["procedure-demo"],
            "claims": [
                {
                    "claim_id": "c-new-1",
                    "text": "示例申请应当在十个工作日内提出。",
                    "evidence": [evidence_new_1],
                    "validity": new_validity,
                },
                {
                    "claim_id": "c-new-2",
                    "text": "申请材料包括示例申请表和身份证明。",
                    "evidence": [evidence_new_2],
                    "validity": new_validity,
                },
            ],
            "validity": new_validity,
        },
        {
            "page_id": "procedure-demo",
            "title": "示例办理流程",
            "page_type": "procedure",
            "path": "wiki/procedures/示例办理流程.md",
            "body": "示例办理流程需要提交示例申请表并送交示例受理机关。",
            "wikilinks": ["concept-demo-application"],
            "claims": [
                {
                    "claim_id": "p-new-1",
                    "text": "示例办理流程需要提交示例申请表和身份证明。",
                    "evidence": [evidence_new_2],
                    "validity": new_validity,
                }
            ],
            "validity": new_validity,
        },
    ]
    if include_conflict_page:
        pages.append(
            {
                "page_id": "concept-conflict-deadline",
                "title": "示例冲突期限",
                "page_type": "concept",
                "body": "关于示例冲突期限存在不同规定。",
                "claims": [
                    {
                        "claim_id": "conflict-a",
                        "text": "示例冲突期限为十个工作日。",
                        "conflict_group": "demo-deadline",
                        "evidence": [evidence_new_1],
                        "validity": new_validity,
                    },
                    {
                        "claim_id": "conflict-b",
                        "text": "示例冲突期限为二十个工作日。",
                        "conflict_group": "demo-deadline",
                        "evidence": [
                            {
                                "source_id": "src-alt",
                                "source_title": "示例替代条例",
                                "regulation_name": "示例替代条例",
                                "provision_number": "第一条",
                                "official_url": "https://example.invalid/sources/src-alt",
                                "excerpt": "示例冲突期限为二十个工作日。",
                                "location": {"heading": "第一条", "page": 1},
                                "validity": new_validity,
                            }
                        ],
                        "validity": new_validity,
                    },
                ],
                "validity": new_validity,
            }
        )
    if include_unknown_page:
        pages.append(
            {
                "page_id": "concept-unknown-validity",
                "title": "示例未知效力概念",
                "page_type": "concept",
                "body": "示例未知效力概念的内容。",
                "claims": [
                    {
                        "claim_id": "unknown-1",
                        "text": "示例未知效力概念需要确认效力。",
                        "evidence": [
                            {
                                "source_id": "src-unknown",
                                "source_title": "示例效力不明文件",
                                "regulation_name": "示例效力不明文件",
                                "provision_number": "第一条",
                                "official_url": "https://example.invalid/sources/src-unknown",
                                "excerpt": "示例未知效力概念需要确认效力。",
                                "location": {"heading": "第一条"},
                            }
                        ],
                    }
                ],
            }
        )

    source_chunks = [
        {
            "chunk_id": "src-new-chunk-1",
            "source_id": "src-new",
            "source_title": "示例现行条例",
            "regulation_name": "示例现行条例",
            "provision_number": "第一条",
            "official_url": "https://example.invalid/sources/src-new",
            "text": "第一条 示例申请应当在十个工作日内提出。",
            "location": {"page": 1, "heading": "第一条"},
            "validity": new_validity,
        },
        {
            "chunk_id": "src-new-chunk-2",
            "source_id": "src-new",
            "source_title": "示例现行条例",
            "regulation_name": "示例现行条例",
            "provision_number": "第二条",
            "official_url": "https://example.invalid/sources/src-new",
            "text": "第二条 申请材料包括示例申请表和身份证明，送交示例受理机关。",
            "location": {"page": 1, "heading": "第二条"},
            "validity": new_validity,
        },
        {
            "chunk_id": "src-old-chunk-1",
            "source_id": "src-old",
            "source_title": "示例旧版条例",
            "regulation_name": "示例旧版条例",
            "provision_number": "第一条",
            "official_url": "https://example.invalid/sources/src-old",
            "text": "第一条 示例申请应当在十五个工作日内提出。",
            "location": {"page": 1, "heading": "第一条"},
            "validity": old_validity,
        },
    ]
    wiki_chunks = [
        {
            "chunk_id": "wiki-chunk-concept-demo",
            "source_id": None,
            "wiki_page": "concept-demo-application",
            "source_title": "示例申请程序",
            "regulation_name": "示例申请程序",
            "text": "示例申请程序：示例申请应当在十个工作日内提出，申请材料包括示例申请表和身份证明。",
            "location": {"heading": "Compiled concept"},
            "validity": new_validity,
        }
    ]
    graph_facts = [
        {
            "subject": "示例办理流程",
            "subject_type": "Procedure",
            "relation": "requires",
            "object": "示例申请表",
            "object_type": "Concept",
            "evidence": [evidence_new_2],
        },
        {
            "subject": "示例办理流程",
            "subject_type": "Procedure",
            "relation": "governed_by",
            "object": "示例现行条例",
            "object_type": "Regulation",
            "evidence": [evidence_new_1],
        },
        {
            "subject": "示例申请表",
            "subject_type": "Concept",
            "relation": "filed_with",
            "object": "示例受理机关",
            "object_type": "Concept",
            "evidence": [evidence_new_2],
        },
    ]
    graph_paths = [
        {
            "nodes": ["示例办理流程", "示例申请表", "示例受理机关"],
            "relations": ["requires", "filed_with"],
            "facts": [graph_facts[0], graph_facts[2]],
            "evidence": [evidence_new_2],
        }
    ]
    sources = [
        {
            "id": "src-new",
            "title": "示例现行条例",
            "official_url": "https://example.invalid/sources/src-new",
            "validity": new_validity,
        },
        {
            "id": "src-old",
            "title": "示例旧版条例",
            "official_url": "https://example.invalid/sources/src-old",
            "validity": old_validity,
        },
    ]
    source_documents = [
        {
            "source_id": "src-new",
            "title": "示例现行条例",
            "regulation_name": "示例现行条例",
            "official_url": "https://example.invalid/sources/src-new",
            "validity": new_validity,
            "text": (
                "第一条 示例申请应当在十个工作日内提出。\n"
                "第二条 申请材料包括示例申请表和身份证明，送交示例受理机关。"
            ),
        },
        {
            "source_id": "src-old",
            "title": "示例旧版条例",
            "regulation_name": "示例旧版条例",
            "official_url": "https://example.invalid/sources/src-old",
            "validity": old_validity,
            "text": "第一条 示例申请应当在十五个工作日内提出。",
        },
    ]
    return InMemoryKnowledgeBackend(
        pages=pages,
        wiki_chunks=wiki_chunks,
        source_chunks=source_chunks,
        graph_facts=graph_facts,
        graph_paths=graph_paths,
        sources=sources,
        source_documents=source_documents,
        metadata={
            "index_revision": "idx-test-001",
            "wiki_revision": "rev-test-abc",
            "built_at": "2026-01-01T00:00:00Z",
        },
    )


def approved_question_dict(**overrides: Any) -> dict[str, Any]:
    base = {
        "id": "q-test-1",
        "question": "《示例现行条例》第一条规定了什么？",
        "category": "provision_lookup",
        "expected_answer": "示例申请应当在十个工作日内提出。",
        "expected_evidence": [
            {
                "source_id": "src-new",
                "regulation_name": "示例现行条例",
                "provision_number": "第一条",
                "official_url": "https://example.invalid/sources/src-new",
                "location": {"page": 1, "heading": "第一条"},
            }
        ],
        "review_status": "approved",
        "reviewer": "test-reviewer",
        "reviewed_at": "2026-01-02T00:00:00Z",
        "notes": "synthetic test question",
    }
    base.update(overrides)
    return base


def make_question(**overrides: Any):
    from qa.models import EvaluationQuestion

    return EvaluationQuestion.model_validate(approved_question_dict(**overrides))


def make_answer(
    *,
    question: str = "示例问题",
    summary: str = "示例申请应当在十个工作日内提出。",
    claims: list[AnswerClaim] | None = None,
    status: str = "answered",
    notices: list[Any] | None = None,
    query_date: date | None = None,
    historical: bool = False,
    case_analysis: CaseAnalysis | None = None,
    retrieved: list[Evidence] | None = None,
    query_plan: dict[str, Any] | None = None,
    citations: list[Evidence] | None = None,
) -> Answer:
    ev = Evidence(
        evidence_id="E1",
        source_id="src-new",
        source_title="示例现行条例",
        regulation_name="示例现行条例",
        provision_number="第一条",
        official_url="https://example.invalid/sources/src-new",
        excerpt="示例申请应当在十个工作日内提出。",
        location={"page": 1, "heading": "第一条"},
        validity=ValidityInfo(
            status="effective",
            effective_from=date(2023, 1, 1),
            as_of=query_date or date(2026, 12, 17),
            determination="in_force",
        ),
        retrieval_channel="provision_lookup",
    )
    if claims is None:
        claims = [
            AnswerClaim(
                claim_id="C1",
                text="示例申请应当在十个工作日内提出。",
                kind="basis",
                section="general",
                evidence=[ev],
                evidence_ids=["E1"],
                supported=True,
            )
        ]
    if citations is None:
        citations = [ev]
    retrieved = retrieved if retrieved is not None else [ev]
    answer = Answer(
        question=question,
        approach="wiki_ssot",
        status=status,  # type: ignore[arg-type]
        summary=summary,
        claims=claims,
        case_analysis=case_analysis,
        notices=notices or [],
        citations=citations,
        query_date=query_date or date(2026, 12, 17),
        historical_query=historical,
        legal_version_mode="historical" if historical else "current",
        index_metadata={"index_revision": "idx-test-001", "wiki_revision": "rev-test-abc"},
        retrieval={
            "query_plan": query_plan or {"intent": "provision_lookup"},
            "retrieved_evidence": [
                {
                    "evidence_id": e.evidence_id,
                    "source_id": e.source_id,
                    "source_title": e.source_title,
                    "regulation_name": e.regulation_name,
                    "provision_number": e.provision_number,
                    "official_url": e.official_url,
                    "location": dict(e.location),
                    "excerpt": e.excerpt,
                    "chunk_id": e.chunk_id,
                    "wiki_page": e.wiki_page,
                    "retrieval_channel": e.retrieval_channel,
                    "validity": e.validity.model_dump(mode="json") if e.validity else None,
                }
                for e in retrieved
            ],
        },
    )
    return answer
