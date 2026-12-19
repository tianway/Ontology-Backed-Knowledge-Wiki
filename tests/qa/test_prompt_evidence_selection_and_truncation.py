"""Regressions for prompt evidence budgeting and truncated model output.

Synthetic fixtures only; FakeLLM is an offline deterministic test double.
"""

from __future__ import annotations

import json
import threading
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from helpers import FakeLLM, evidence_ids_from_prompt, make_backend
from qa.answer import WikiQAEngine
from qa.api_adapter import answer_to_api_payload
from qa.config import DEFAULT_LLM_MAX_TOKENS, ModelConfig, QAConfig, RetrievalConfig
from qa.llm import OpenAICompatibleClient
from qa.prompts import SYSTEM_PROMPT, format_evidence
from qa.models import Evidence, GraphFact, GraphResult, QueryOptions, QueryRequest, WikiClaim
from qa.memory_backend import InMemoryKnowledgeBackend

TODAY = date(2026, 12, 17)


class _ManyGraphFactsBackend(InMemoryKnowledgeBackend):
    """Synthetic backend whose graph retrieval returns a large fact set."""

    def __init__(self, facts: list[dict[str, Any]], **kwargs: Any) -> None:
        super().__init__(graph_facts=[], **kwargs)
        self._facts = facts

    def graph_query(self, query: Any) -> GraphResult:
        if getattr(query, "query_type", None) == "provision_lookup":
            return GraphResult()
        return GraphResult(
            facts=[GraphFact.model_validate(fact) for fact in self._facts]
        )


def _evidence(
    source_id: str,
    title: str,
    provision: str,
    excerpt: str,
    *,
    validity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "source_id": source_id,
        "source_title": title,
        "regulation_name": title,
        "provision_number": provision,
        "official_url": f"https://example.invalid/sources/{source_id}",
        "excerpt": excerpt,
        "location": {"provision_number": provision, "paragraph": 1},
        "validity": validity or {"status": "effective", "effective_from": "2020-01-01"},
    }


def _graph_facts(
    evidence_items: list[dict[str, Any]], *, prefix: str = "步骤"
) -> list[dict[str, Any]]:
    return [
        {
            "subject": "示例办理流程",
            "subject_type": "Procedure",
            "relation": "has_step",
            "object": f"{prefix}{idx}",
            "object_type": "Concept",
            "evidence": [evidence_item],
        }
        for idx, evidence_item in enumerate(evidence_items, start=1)
    ]


def _sources_for(evidence_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sources: dict[str, dict[str, Any]] = {}
    for item in evidence_items:
        sid = str(item["source_id"])
        sources.setdefault(
            sid,
            {
                "id": sid,
                "title": item["source_title"],
                "official_url": item["official_url"],
                "validity": item["validity"],
            },
        )
    return list(sources.values())


def test_graph_query_with_84_facts_trims_prompt_evidence_within_top_k_and_keeps_target():
    target = _evidence(
        "src-target",
        "示例许可条例",
        "第三十二条",
        "第三十二条 申请材料不齐全的，行政机关应当当场或者在五日内一次告知申请人需要补正的全部内容。",
    )
    noise_items = [
        _evidence(
            "src-noise",
            "示例噪声条例",
            f"第{idx}条",
            f"第{idx}条 示例办理流程相关的噪声条款内容。",
        )
        for idx in range(1, 84)
    ]
    facts = _graph_facts(noise_items[:40] + [target] + noise_items[40:])
    assert len(facts) == 84
    backend = _ManyGraphFactsBackend(
        facts,
        sources=_sources_for([target, *noise_items]),
        metadata={"index_revision": "idx-graph-84", "wiki_revision": "rev-graph-84"},
    )
    llm = FakeLLM()
    config = QAConfig(retrieval=RetrievalConfig(top_k=8, min_evidence=1))
    engine = WikiQAEngine(backend, llm, config)
    question = "示例办理流程中申请材料不齐全时补正告知的期限怎么算？"
    answer = engine.answer(
        QueryRequest(question=question, options=QueryOptions(top_k=8)),
        today=TODAY,
    )

    # FakeLLM call contract: one JSON-mode generation call with the bounded prompt.
    assert len(llm.calls) == 1
    assert llm.call_kwargs[0]["json_mode"] is True
    prompt_ids = evidence_ids_from_prompt(llm.calls[0])
    assert 1 <= len(prompt_ids) <= 8
    assert len(prompt_ids) == len(answer.retrieval.retrieved_evidence)
    assert answer.retrieval.retrieval_params["evidence_selection"]["candidate_count"] == 84
    assert answer.retrieval.retrieval_params["evidence_selection"]["selected_count"] == len(prompt_ids)
    assert answer.retrieval.retrieval_params["evidence_selection"]["rule"] == (
        "top_k_budget_with_required_coverage_and_diversity"
    )
    user_prompt = llm.calls[0][-1]["content"]
    assert "第三十二条" in user_prompt
    assert "src-target" in user_prompt
    assert "五日内一次告知" in user_prompt
    selected = answer.retrieval.retrieval_params["evidence_selection"]["selected"]
    assert any(
        item["source_id"] == "src-target" and item["provision_number"] == "第三十二条"
        for item in selected
    )
    payload = answer_to_api_payload(answer)
    assert payload["retrieval_trace"]["evidence_selection"]["candidate_count"] == 84
    assert payload["retrieval_trace"]["chunk_count"] == len(prompt_ids)


def test_multi_provision_and_multi_regulation_queries_keep_full_coverage_under_tight_budget():
    evidence_a1 = _evidence("src-a", "示例甲条例", "第一条", "第一条 甲条例关于示例申请期限的规定。")
    evidence_a2 = _evidence("src-a", "示例甲条例", "第二条", "第二条 甲条例关于示例申请材料的规定。")
    evidence_b1 = _evidence("src-b", "示例乙条例", "第一条", "第一条 乙条例关于示例申请程序的规定。")
    facts = _graph_facts(
        [evidence_a1, evidence_a2, evidence_b1]
        + [
            _evidence("src-noise", "示例噪声条例", f"第{idx}条", f"第{idx}条 无关噪声内容。")
            for idx in range(1, 30)
        ]
    )
    backend = _ManyGraphFactsBackend(
        facts,
        sources=_sources_for([evidence_a1, evidence_a2, evidence_b1]),
        metadata={"index_revision": "idx-multi", "wiki_revision": "rev-multi"},
    )
    llm = FakeLLM()
    engine = WikiQAEngine(
        backend,
        llm,
        QAConfig(retrieval=RetrievalConfig(top_k=1, min_evidence=1)),
    )

    multi_provision = "《示例甲条例》第一条和第二条分别规定什么？"
    answer = engine.answer(
        QueryRequest(question=multi_provision, options=QueryOptions(top_k=1)),
        today=TODAY,
    )
    prompt = llm.calls[-1][-1]["content"]
    assert "第一条 甲条例关于示例申请期限的规定" in prompt
    assert "第二条 甲条例关于示例申请材料的规定" in prompt
    coverage = answer.retrieval.retrieval_params["query_coverage"]
    assert coverage["missing"] == []
    assert [item["provision_key"] for item in coverage["covered"]] == ["1", "2"]

    multi_regulation = "《示例甲条例》第一条和《示例乙条例》第一条规定了什么？"
    answer = engine.answer(
        QueryRequest(question=multi_regulation, options=QueryOptions(top_k=1)),
        today=TODAY,
    )
    prompt = llm.calls[-1][-1]["content"]
    assert "甲条例关于示例申请期限的规定" in prompt
    assert "乙条例关于示例申请程序的规定" in prompt
    coverage = answer.retrieval.retrieval_params["query_coverage"]
    assert coverage["missing"] == []
    assert sorted(item["regulation"] for item in coverage["covered"]) == ["示例乙条例", "示例甲条例"]
    assert answer.retrieval.retrieval_params["evidence_selection"]["budget"] >= 2


def test_cross_document_comparison_keeps_evidence_from_both_named_regulations():
    evidence_a = _evidence(
        "src-a", "示例甲条例", "第一条", "第一条 甲条例规定示例申请期限为十日。"
    )
    evidence_b = _evidence(
        "src-b", "示例乙条例", "第一条", "第一条 乙条例规定示例申请期限为二十日。"
    )
    noise_items = [
        _evidence(
            "src-noise",
            "示例噪声条例",
            f"第{idx}条",
            f"第{idx}条 示例申请期限噪声条款，与甲条例无关。",
        )
        for idx in range(1, 40)
    ]
    facts = _graph_facts(noise_items + [evidence_a, evidence_b])
    backend = _ManyGraphFactsBackend(
        facts,
        sources=_sources_for([evidence_a, evidence_b, *noise_items]),
        metadata={"index_revision": "idx-cross", "wiki_revision": "rev-cross"},
    )
    llm = FakeLLM()
    engine = WikiQAEngine(
        backend,
        llm,
        QAConfig(retrieval=RetrievalConfig(top_k=4, min_evidence=1)),
    )
    question = "对比《示例甲条例》和《示例乙条例》关于示例申请期限的规定有什么不同？"
    answer = engine.answer(
        QueryRequest(question=question, options=QueryOptions(top_k=4)),
        today=TODAY,
    )
    prompt = llm.calls[-1][-1]["content"]
    assert "甲条例规定示例申请期限为十日" in prompt
    assert "乙条例规定示例申请期限为二十日" in prompt
    selection = answer.retrieval.retrieval_params["evidence_selection"]
    assert selection["candidate_count"] > selection["selected_count"]
    assert selection["selected_count"] <= 4
    assert selection["preserved"]["named_regulation_groups"] >= 2


def test_fictional_case_selection_preserves_evidence_across_sources_within_budget():
    procedure_evidence = _evidence(
        "src-proc", "示例办理流程规定", "第三条", "第三条 示例申请逾期后可以补正办理。"
    )
    concept_evidence = _evidence(
        "src-concept", "示例概念说明", "第一条", "第一条 示例申请逾期需要说明理由。"
    )
    noise_items = [
        _evidence(
            "src-proc",
            "示例办理流程规定",
            f"第{idx}条",
            f"第{idx}条 与逾期办理无关的流程噪声内容。",
        )
        for idx in range(4, 60)
    ]
    facts = _graph_facts([procedure_evidence, *noise_items, concept_evidence])
    backend = _ManyGraphFactsBackend(
        facts,
        sources=_sources_for([procedure_evidence, concept_evidence, *noise_items]),
        metadata={"index_revision": "idx-case", "wiki_revision": "rev-case"},
    )
    llm = FakeLLM()
    engine = WikiQAEngine(
        backend,
        llm,
        QAConfig(retrieval=RetrievalConfig(top_k=4, min_evidence=1)),
    )
    answer = engine.answer(
        QueryRequest(
            question="如果示例申请逾期了，应当如何办理？",
            options=QueryOptions(is_fictional_case=True, top_k=4),
        ),
        today=TODAY,
    )
    prompt_ids = evidence_ids_from_prompt(llm.calls[0])
    assert 1 <= len(prompt_ids) <= 4
    selection = answer.retrieval.retrieval_params["evidence_selection"]
    assert selection["candidate_count"] > selection["selected_count"]
    assert selection["preserved"]["diversity_kind"] == "case_channel_page"
    selected_sources = {item["source_id"] for item in selection["selected"]}
    assert {"src-proc", "src-concept"} <= selected_sources
    prompt = llm.calls[0][-1]["content"]
    assert "示例申请逾期后可以补正办理" in prompt
    assert "示例申请逾期需要说明理由" in prompt


def test_default_max_tokens_is_bounded_increase_and_configured_value_is_passed_to_llm():
    assert DEFAULT_LLM_MAX_TOKENS == 8192
    assert ModelConfig().max_tokens == 8192
    assert ModelConfig.from_env({}).max_tokens == 8192

    backend = make_backend()
    llm = FakeLLM()
    engine = WikiQAEngine(
        backend,
        llm,
        QAConfig(llm=ModelConfig(max_tokens=6144)),
    )
    answer = engine.answer(
        QueryRequest(question="《示例现行条例》第一条规定了什么？"),
        today=TODAY,
    )
    assert answer.status in {"answered", "answered_with_caveats"}
    assert len(llm.calls) == 1
    assert llm.call_kwargs[0]["max_tokens"] == 6144
    assert llm.call_kwargs[0]["json_mode"] is True

    # Defaults are passed explicitly as well, and normal stop behavior is unchanged.
    default_llm = FakeLLM()
    default_engine = WikiQAEngine(backend, default_llm, QAConfig())
    default_answer = default_engine.answer(
        QueryRequest(question="《示例现行条例》第一条规定了什么？"),
        today=TODAY,
    )
    assert default_answer.model is not None
    assert default_answer.model.extra.get("finish_reason") == "stop"
    assert "truncated" not in default_answer.model.extra
    assert default_llm.call_kwargs[0]["max_tokens"] == 8192


def test_prompt_instructs_terse_single_point_claims_and_evidence_ids():
    user_prompt = SYSTEM_PROMPT.lower()
    # Terse claims, fewer claims and no copied statutory articles.
    assert "one short claim per distinct legal point" in user_prompt
    assert "1-3 claims total" in user_prompt
    assert "do not copy or quote full statutory articles" in user_prompt
    assert "1-2 short sentences" in user_prompt
    # Evidence IDs stay mandatory and tied to supporting selected evidence.
    assert "evidence_ids" in user_prompt
    assert "never cite an evidence id that does not support" in user_prompt


def test_verbose_evidence_input_still_produces_parseable_answer_with_evidence_ids():
    sentences = "；".join(
        f"（{idx}）示例处理规则第{idx}项应当说明补正材料并一次性告知申请人全部内容"
        for idx in range(1, 16)
    )
    long_excerpt = (
        "第三十二条 行政机关对申请人提出的行政许可申请，应当根据下列情况分别作出处理："
        + sentences
        + "。"
    )
    evidence_items = [
        _evidence(
            f"src-long-{idx}",
            "中华人民共和国行政许可法",
            "第三十二条",
            long_excerpt,
        )
        for idx in range(1, 9)
    ]
    facts = _graph_facts(evidence_items)
    backend = _ManyGraphFactsBackend(
        facts,
        sources=_sources_for(evidence_items),
        metadata={"index_revision": "idx-long-evidence", "wiki_revision": "rev-long-evidence"},
    )
    llm = FakeLLM()
    engine = WikiQAEngine(
        backend,
        llm,
        QAConfig(retrieval=RetrievalConfig(top_k=8, min_evidence=1), llm=ModelConfig(max_tokens=8192)),
    )
    question = "窗口收到的行政许可申请材料不齐全，补正告知的期限怎么算？"
    answer = engine.answer(
        QueryRequest(question=question, options=QueryOptions(top_k=8)),
        today=TODAY,
    )
    assert len(llm.calls) == 1
    assert llm.call_kwargs[0]["max_tokens"] == 8192
    prompt_ids = evidence_ids_from_prompt(llm.calls[0])
    assert 1 <= len(prompt_ids) <= 8
    assert long_excerpt in llm.calls[0][-1]["content"]
    assert answer.status in {"answered", "answered_with_caveats"}
    assert answer.claims
    assert all(claim.evidence_ids for claim in answer.claims)
    assert all(
        eid in prompt_ids
        for claim in answer.claims
        for eid in claim.evidence_ids
    )
    assert answer.model is not None
    assert answer.model.extra.get("finish_reason") == "stop"
    assert "truncated" not in answer.model.extra


def test_truncated_model_output_retries_once_then_returns_safe_error_not_partial_json():
    backend = make_backend()
    truncated = '{"summary": "示例申请", "claims": [{"text": "示例申请应当在'
    llm = FakeLLM(lambda messages: truncated, finish_reason="length")
    engine = WikiQAEngine(backend, llm, QAConfig())
    answer = engine.answer(
        QueryRequest(question="《示例现行条例》第一条规定了什么？"),
        today=TODAY,
    )
    assert answer.status == "error"
    assert answer.claims == []
    assert answer.citations == []
    # One retry with a larger completion budget before giving up.
    assert [kw["max_tokens"] for kw in llm.call_kwargs] == [8192, 16384]
    assert answer.summary.startswith("The answer could not be generated")
    assert "truncated" in (answer.error or "")
    assert "finish_reason='length'" in (answer.error or "")
    assert "max_tokens=16384" in (answer.error or "")
    assert answer.model is not None
    assert answer.model.extra.get("finish_reason") == "length"
    assert answer.model.extra.get("max_tokens") == 16384
    assert answer.model.extra.get("truncated") is True
    payload = answer_to_api_payload(answer)
    assert payload["status"] == "error"
    assert payload["claims"] == []
    assert payload["validity_notice"] == "insufficient_evidence"


def test_truncated_first_attempt_recovers_on_larger_budget_retry():
    backend = make_backend()
    llm = FakeLLM(finish_reasons=["length", "stop"])
    engine = WikiQAEngine(backend, llm, QAConfig())
    answer = engine.answer(
        QueryRequest(question="《示例现行条例》第一条规定了什么？"),
        today=TODAY,
    )
    assert answer.status in {"answered", "answered_with_caveats"}
    assert [kw["max_tokens"] for kw in llm.call_kwargs] == [8192, 16384]
    assert answer.claims
    assert answer.model is not None
    assert answer.model.extra.get("finish_reason") == "stop"
    assert "truncated" not in answer.model.extra


def test_long_evidence_excerpt_is_clipped_in_prompt_to_keep_json_complete():
    long_excerpt = "第三十二条 " + "示例补正规则内容。" * 200
    evidence = Evidence.model_validate(
        _evidence(
            "src-long",
            "示例条例",
            "第三十二条",
            long_excerpt,
        )
    )
    prompt = format_evidence([evidence])
    assert len(prompt) < len(long_excerpt)
    assert "…[truncated]" in prompt
    assert "第三十二条" in prompt


def test_truncated_flag_does_not_affect_normal_stop_finish_reason():
    backend = make_backend()
    llm = FakeLLM()
    engine = WikiQAEngine(backend, llm, QAConfig())
    answer = engine.answer(
        QueryRequest(question="《示例现行条例》第一条规定了什么？"),
        today=TODAY,
    )
    assert answer.status in {"answered", "answered_with_caveats"}
    assert answer.model is not None
    assert answer.model.extra.get("finish_reason") == "stop"
    assert "truncated" not in answer.model.extra


class _TruncatedResponseHandler(BaseHTTPRequestHandler):
    requests: list[dict[str, Any]] = []

    def log_message(self, format, *args):  # noqa: A002
        return

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        type(self).requests.append({"path": self.path, "body": body})
        content = '{"summary": "示例申请", "claims": [{"text": "示例申请应当'
        payload = {
            "model": body.get("model"),
            "choices": [
                {
                    "message": {"content": content},
                    "finish_reason": "length",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": int(body.get("max_tokens") or 0)},
        }
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


def test_openai_compatible_client_reports_length_finish_reason_as_safe_error():
    _TruncatedResponseHandler.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _TruncatedResponseHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{server.server_address[1]}/v1"
        client_config = ModelConfig(
            base_url=base_url,
            model="truncating-model",
            max_tokens=32,
            temperature=0.0,
        )
        client = OpenAICompatibleClient(client_config)
        engine = WikiQAEngine(
            make_backend(),
            client,
            QAConfig(llm=ModelConfig(max_tokens=32)),
        )
        answer = engine.answer(
            QueryRequest(question="《示例现行条例》第一条规定了什么？"),
            today=TODAY,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
    assert _TruncatedResponseHandler.requests
    assert _TruncatedResponseHandler.requests[0]["body"]["max_tokens"] == 32
    assert _TruncatedResponseHandler.requests[1]["body"]["max_tokens"] == 64
    assert answer.status == "error"
    assert answer.claims == []
    assert answer.citations == []
    assert "truncated" in (answer.error or "")
    assert "finish_reason='length'" in (answer.error or "")
    assert "max_tokens=64" in (answer.error or "")
    assert answer.model is not None
    assert answer.model.extra.get("finish_reason") == "length"
    assert answer.model.extra.get("max_tokens") == 64
    assert answer.model.extra.get("truncated") is True
