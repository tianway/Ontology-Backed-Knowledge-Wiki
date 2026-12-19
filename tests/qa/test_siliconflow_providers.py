"""SiliconFlow embedding/rerank provider and QA retrieval rerank stage tests.

All HTTP endpoints are local fake servers; no external network or real
credentials are used.  Synthetic legal-looking text comes from ``helpers``.
"""

from __future__ import annotations

import contextlib
import json
import threading
import time
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from helpers import FakeLLM, HashingEmbedder, make_backend
from qa.answer import VectorRAGEngine, WikiQAEngine
from qa.api_adapter import answer_to_api_payload
from qa.cli import main
from qa.config import (
    ConfigurationError,
    ModelConfig,
    QAConfig,
    RerankConfig,
    SILICONFLOW_DEFAULT_BASE_URL,
)
from qa.llm import (
    ModelCallError,
    OpenAICompatibleEmbeddingClient,
    build_embedding_client,
)
from qa.models import QueryOptions, QueryRequest
from qa.rerank import RerankError, RerankItem, SiliconFlowReranker, build_reranker

SECRET = "sk-sf-secret-value-0123456789"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"


class _FakeHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):  # noqa: A002
        return

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception:
            body = None
        record = {
            "path": self.path,
            "body": body,
            "auth": self.headers.get("Authorization"),
            "raw": raw.decode("utf-8", errors="replace"),
        }
        self.server.requests.append(record)  # type: ignore[attr-defined]
        responder = self.server.responder  # type: ignore[attr-defined]
        result = responder(self.path, body, record)
        status = 200
        payload: Any = result
        if isinstance(result, tuple) and len(result) == 2 and isinstance(result[0], int):
            status, payload = result
        if isinstance(payload, (dict, list)):
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        elif isinstance(payload, str):
            encoded = payload.encode("utf-8")
        else:
            encoded = bytes(payload)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        try:
            self.wfile.write(encoded)
        except OSError:  # pragma: no cover - client timed out and closed
            pass


@contextlib.contextmanager
def fake_server(responder):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeHandler)
    server.requests = []  # type: ignore[attr-defined]
    server.responder = responder  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1", server.requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _embedding_responder(path, body, record):
    assert path.endswith("/embeddings")
    inputs = body.get("input") or []
    # Return indices out of order to verify client-side standardization.
    data = [
        {"index": idx, "embedding": [float(idx + 1), 0.5, 0.25, 0.125]}
        for idx in reversed(range(len(inputs)))
    ]
    return {"model": body.get("model"), "data": data}


def _rerank_responder(scores: list[float], *, include_model: bool = True, docs: bool = True):
    def responder(path, body, record):
        assert path.endswith("/rerank")
        documents = body.get("documents") or []
        top_n = int(body.get("top_n") or len(documents))
        results = []
        for idx in range(min(len(scores), len(documents), top_n)):
            score = scores[idx]
            entry: dict[str, Any] = {"index": idx, "relevance_score": score}
            if docs:
                entry["document"] = documents[idx]
            results.append(entry)
        payload: dict[str, Any] = {"results": results}
        if include_model:
            payload["model"] = body.get("model")
        return payload

    return responder


# ---------------------------------------------------------------------------
# SiliconFlow embedding client / config
# ---------------------------------------------------------------------------


def test_siliconflow_embedding_client_payload_standardization_and_info():
    base_url, requests = None, None
    with fake_server(_embedding_responder) as (base_url, requests):
        config = ModelConfig(
            provider="siliconflow",
            base_url=base_url,
            model="BAAI/bge-m3",
            api_key=SECRET,
        )
        config.validate(purpose="embedding")
        client = build_embedding_client(config)
        assert isinstance(client, OpenAICompatibleEmbeddingClient)
        vectors = client.embed(["alpha", "beta"])
    assert vectors == [[1.0, 0.5, 0.25, 0.125], [2.0, 0.5, 0.25, 0.125]]
    assert len(requests) == 1
    assert requests[0]["path"] == "/v1/embeddings"
    assert requests[0]["auth"] == f"Bearer {SECRET}"
    assert requests[0]["body"] == {"model": "BAAI/bge-m3", "input": ["alpha", "beta"]}
    assert SECRET not in json.dumps(requests[0]["body"])
    info = client.info
    assert info["provider"] == "siliconflow"
    assert info["model"] == "BAAI/bge-m3"
    assert info["base_url"] == base_url
    assert SECRET not in json.dumps(info)
    assert "api_key" not in info


def test_siliconflow_embedding_client_empty_input_skips_http():
    with fake_server(_embedding_responder) as (base_url, requests):
        client = OpenAICompatibleEmbeddingClient(
            ModelConfig(provider="siliconflow", base_url=base_url, model="m", api_key=SECRET)
        )
        assert client.embed([]) == []
    assert requests == []


def _bad_embedding_responder(kind: str):
    def responder(path, body, record):
        model = body.get("model")
        inputs = body.get("input") or []
        data = [{"index": i, "embedding": [1.0, 2.0]} for i in range(len(inputs))]
        if kind == "model_mismatch":
            return {"model": "other-model", "data": data}
        if kind == "missing_model":
            return {"data": data}
        if kind == "batch_length":
            return {"model": model, "data": data[:-1]}
        if kind == "duplicate_index":
            return {"model": model, "data": [{"index": 0, "embedding": [1.0]}, {"index": 0, "embedding": [2.0]}]}
        if kind == "out_of_range_index":
            return {"model": model, "data": [{"index": 0, "embedding": [1.0]}, {"index": 5, "embedding": [2.0]}]}
        if kind == "missing_index":
            return {"model": model, "data": [{"embedding": [1.0]}, {"index": 1, "embedding": [2.0]}]}
        if kind == "inconsistent_dim":
            return {"model": model, "data": [{"index": 0, "embedding": [1.0, 2.0]}, {"index": 1, "embedding": [1.0]}]}
        if kind == "non_numeric":
            return {"model": model, "data": [{"index": 0, "embedding": ["x"]}, {"index": 1, "embedding": [1.0]}]}
        if kind == "non_finite":
            return {"model": model, "data": [{"index": 0, "embedding": [float("nan")]}, {"index": 1, "embedding": [1.0]}]}
        if kind == "invalid_json":
            return "{not json"
        if kind == "http_error_with_secret":
            return 401, {"error": f"invalid api key {SECRET} Bearer {SECRET}"}
        raise AssertionError(kind)

    return responder


@pytest.mark.parametrize(
    "kind",
    [
        "model_mismatch",
        "missing_model",
        "batch_length",
        "duplicate_index",
        "out_of_range_index",
        "missing_index",
        "inconsistent_dim",
        "non_numeric",
        "non_finite",
        "invalid_json",
        "http_error_with_secret",
    ],
)
def test_siliconflow_embedding_client_rejects_invalid_responses_and_redacts_secret(kind: str):
    with fake_server(_bad_embedding_responder(kind)) as (base_url, _requests):
        client = OpenAICompatibleEmbeddingClient(
            ModelConfig(
                provider="siliconflow",
                base_url=base_url,
                model="BAAI/bge-m3",
                api_key=SECRET,
            )
        )
        with pytest.raises(ModelCallError) as exc_info:
            client.embed(["a", "b"])
    message = str(exc_info.value)
    assert SECRET not in message
    if kind == "http_error_with_secret":
        assert "HTTP 401" in message
        assert "***" in message


def test_siliconflow_embedding_client_rejects_dimension_change_across_calls():
    calls = {"n": 0}

    def responder(path, body, record):
        calls["n"] += 1
        dim = 2 if calls["n"] == 1 else 3
        return {
            "model": body["model"],
            "data": [
                {"index": i, "embedding": [1.0] * dim}
                for i in range(len(body["input"]))
            ],
        }

    with fake_server(responder) as (base_url, _requests):
        client = OpenAICompatibleEmbeddingClient(
            ModelConfig(provider="siliconflow", base_url=base_url, model="m", api_key=SECRET)
        )
        assert len(client.embed(["a"])[0]) == 2
        with pytest.raises(ModelCallError, match="dimension changed"):
            client.embed(["b"])


def test_embedding_model_config_siliconflow_alias_defaults_and_validation():
    config = ModelConfig.from_env(
        {
            "QA_EMBED_PROVIDER": "siliconflow",
            "QA_EMBED_MODEL": "BAAI/bge-m3",
            "QA_EMBED_API_KEY": SECRET,
        },
        prefix="QA_EMBED_",
    )
    assert config.provider == "siliconflow"
    assert config.base_url == SILICONFLOW_DEFAULT_BASE_URL
    config.validate(purpose="embedding")
    described = config.describe()
    assert SECRET not in json.dumps(described)
    assert "api_key" not in described
    client = build_embedding_client(config)
    assert client.info["provider"] == "siliconflow"

    with pytest.raises(ConfigurationError, match="QA_EMBED_MODEL"):
        ModelConfig.from_env(
            {"QA_EMBED_PROVIDER": "siliconflow", "QA_EMBED_API_KEY": SECRET},
            prefix="QA_EMBED_",
        ).validate(purpose="embedding")
    with pytest.raises(ConfigurationError, match="QA_EMBED_API_KEY"):
        ModelConfig.from_env(
            {"QA_EMBED_PROVIDER": "siliconflow", "QA_EMBED_MODEL": "BAAI/bge-m3"},
            prefix="QA_EMBED_",
        ).validate(purpose="embedding")
    with pytest.raises(ConfigurationError, match="Unsupported embedding provider"):
        ModelConfig(provider="bogus", base_url="http://x", model="m").validate(
            purpose="embedding"
        )
    # Generation still rejects non-OpenAI-compatible providers.
    with pytest.raises(ConfigurationError, match="Unsupported model provider"):
        ModelConfig(
            provider="siliconflow", base_url="http://x/v1", model="m"
        ).validate(purpose="generation")


def test_qa_config_reads_okw_siliconflow_embedding_aliases():
    config = QAConfig.from_env(
        {
            "OKW_EMBEDDING_PROVIDER": "siliconflow",
            "OKW_EMBEDDING_MODEL": "BAAI/bge-m3",
            "OKW_EMBEDDING_API_KEY": SECRET,
        }
    )
    assert config.embedding.provider == "siliconflow"
    assert config.embedding.base_url == SILICONFLOW_DEFAULT_BASE_URL
    assert config.embedding.api_key == SECRET
    assert config.rerank.enabled is False


# ---------------------------------------------------------------------------
# Rerank config
# ---------------------------------------------------------------------------


def test_rerank_config_defaults_disabled_and_env_parsing():
    default = QAConfig.from_env({}).rerank
    assert default.enabled is False
    assert default.provider == "siliconflow"
    assert default.failure_mode == "fail_closed"
    assert build_reranker(default) is None
    default.validate()

    configured = RerankConfig.from_env(
        {
            "OKW_RERANK_ENABLED": "true",
            "OKW_RERANK_MODEL": RERANK_MODEL,
            "OKW_RERANK_API_KEY": SECRET,
            "OKW_RERANK_TOP_N": "3",
        }
    )
    assert configured.enabled is True
    assert configured.provider == "siliconflow"
    assert configured.base_url == SILICONFLOW_DEFAULT_BASE_URL
    assert configured.model == RERANK_MODEL
    assert configured.top_n == 3
    configured.validate()
    described = configured.describe()
    assert described["provider"] == "siliconflow"
    assert described["model"] == RERANK_MODEL
    assert described["top_n"] == 3
    assert described["api_key_configured"] is True
    assert SECRET not in json.dumps(described)
    assert SECRET not in repr(configured)
    reranker = build_reranker(configured)
    assert isinstance(reranker, SiliconFlowReranker)
    assert SECRET not in json.dumps(reranker.info)


def test_rerank_config_key_fallback_to_embedding_key_and_validation_errors():
    fallback = RerankConfig.from_env(
        {
            "OKW_RERANK_ENABLED": "true",
            "OKW_RERANK_MODEL": RERANK_MODEL,
            "OKW_EMBEDDING_API_KEY": SECRET,
        }
    )
    assert fallback.api_key == SECRET
    fallback.validate()
    assert SECRET not in json.dumps(fallback.describe())

    with pytest.raises(ConfigurationError, match="QA_RERANK_MODEL"):
        RerankConfig.from_env(
            {"OKW_RERANK_ENABLED": "true", "OKW_RERANK_API_KEY": SECRET}
        ).validate()
    with pytest.raises(ConfigurationError, match="QA_RERANK_API_KEY"):
        RerankConfig.from_env(
            {"OKW_RERANK_ENABLED": "true", "OKW_RERANK_MODEL": RERANK_MODEL}
        ).validate()
    with pytest.raises(ConfigurationError, match="Unsupported rerank provider"):
        RerankConfig(
            enabled=True, provider="other", model=RERANK_MODEL, api_key=SECRET
        ).validate()
    with pytest.raises(ConfigurationError, match="failure mode"):
        RerankConfig(
            enabled=True, model=RERANK_MODEL, api_key=SECRET, failure_mode="fail_open"
        ).validate()
    with pytest.raises(ConfigurationError, match="positive integer"):
        RerankConfig.from_env(
            {"OKW_RERANK_ENABLED": "true", "OKW_RERANK_MODEL": RERANK_MODEL, "OKW_RERANK_TOP_N": "0"}
        )
    with pytest.raises(ConfigurationError, match="boolean"):
        RerankConfig.from_env({"OKW_RERANK_ENABLED": "maybe"})
    # Disabled config needs no model/key.
    RerankConfig(enabled=False, model=None, api_key=None).validate()


# ---------------------------------------------------------------------------
# Reranker client
# ---------------------------------------------------------------------------


def test_reranker_client_payload_sorting_and_top_n():
    responder = _rerank_responder([0.1, 0.5, 0.9])
    with fake_server(responder) as (base_url, requests):
        config = RerankConfig(
            enabled=True,
            provider="siliconflow",
            base_url=base_url,
            model=RERANK_MODEL,
            api_key=SECRET,
        )
        client = SiliconFlowReranker(config)
        items = client.rerank("what is the deadline?", ["d0", "d1", "d2"])
        assert [item.index for item in items] == [2, 1, 0]
        assert [item.relevance_score for item in items] == [0.9, 0.5, 0.1]
        assert [item.document for item in items] == ["d2", "d1", "d0"]
        assert requests[-1]["path"] == "/v1/rerank"
        assert requests[-1]["auth"] == f"Bearer {SECRET}"
        assert requests[-1]["body"] == {
            "model": RERANK_MODEL,
            "query": "what is the deadline?",
            "documents": ["d0", "d1", "d2"],
            "top_n": 3,
            "return_documents": True,
        }
        assert SECRET not in requests[-1]["raw"]

        # top_n is clamped to the candidate count and returns only the top N.
        items = client.rerank("q", ["d0", "d1", "d2"], top_n=2)
        assert [item.index for item in items] == [1, 0]
        assert requests[-1]["body"]["top_n"] == 2
        items = client.rerank("q", ["d0", "d1"], top_n=99)
        assert requests[-1]["body"]["top_n"] == 2
        assert len(items) == 2

        # Empty candidate list returns [] without any HTTP call.
        before = len(requests)
        assert client.rerank("q", []) == []
        assert len(requests) == before


def test_reranker_client_accepts_dict_document_and_ties_sort_by_index():
    def responder(path, body, record):
        return {
            "model": body["model"],
            "results": [
                {"index": 1, "relevance_score": 0.5, "document": {"text": "doc-1"}},
                {"index": 0, "relevance_score": 0.5, "document": {"content": "doc-0"}},
            ],
        }

    with fake_server(responder) as (base_url, _requests):
        client = SiliconFlowReranker(
            RerankConfig(enabled=True, base_url=base_url, model=RERANK_MODEL, api_key=SECRET)
        )
        items = client.rerank("q", ["a", "b"])
    assert [(item.index, item.relevance_score, item.document) for item in items] == [
        (0, 0.5, "doc-0"),
        (1, 0.5, "doc-1"),
    ]


def _bad_rerank_responder(kind: str):
    def responder(path, body, record):
        model = body.get("model")
        good = {"index": 0, "relevance_score": 0.9, "document": "a"}
        if kind == "http_error_with_secret":
            return 500, {"error": f"boom {SECRET}", "auth": f"Bearer {SECRET}"}
        if kind == "invalid_json":
            return "{oops"
        if kind == "not_object":
            return [1, 2]
        if kind == "missing_results":
            return {"model": model}
        if kind == "results_not_list":
            return {"model": model, "results": {"index": 0}}
        if kind == "empty_results":
            return {"model": model, "results": []}
        if kind == "duplicate_index":
            return {"model": model, "results": [good, {**good, "relevance_score": 0.2}]}
        if kind == "out_of_range":
            return {"model": model, "results": [{**good, "index": 9}]}
        if kind == "negative_index":
            return {"model": model, "results": [{**good, "index": -1}]}
        if kind == "non_int_index":
            return {"model": model, "results": [{**good, "index": "0"}]}
        if kind == "bool_index":
            return {"model": model, "results": [{**good, "index": True}]}
        if kind == "non_numeric_score":
            return {"model": model, "results": [{**good, "relevance_score": "high"}]}
        if kind == "nan_score":
            return {"model": model, "results": [{**good, "relevance_score": float("nan")}]}
        if kind == "model_mismatch":
            return {"model": "other-reranker", "results": [good]}
        if kind == "too_many_results":
            return {
                "model": model,
                "results": [
                    {"index": 0, "relevance_score": 0.9},
                    {"index": 1, "relevance_score": 0.8},
                ],
            }
        if kind == "bad_document_type":
            return {"model": model, "results": [{**good, "document": 123}]}
        raise AssertionError(kind)

    return responder


@pytest.mark.parametrize(
    "kind",
    [
        "http_error_with_secret",
        "invalid_json",
        "not_object",
        "missing_results",
        "results_not_list",
        "empty_results",
        "duplicate_index",
        "out_of_range",
        "negative_index",
        "non_int_index",
        "bool_index",
        "non_numeric_score",
        "nan_score",
        "model_mismatch",
        "too_many_results",
        "bad_document_type",
    ],
)
def test_reranker_client_rejects_errors_and_invalid_responses_without_leaking_secret(kind: str):
    with fake_server(_bad_rerank_responder(kind)) as (base_url, _requests):
        client = SiliconFlowReranker(
            RerankConfig(enabled=True, base_url=base_url, model=RERANK_MODEL, api_key=SECRET)
        )
        with pytest.raises(RerankError) as exc_info:
            client.rerank("q", ["a", "b"], top_n=1)
    message = str(exc_info.value)
    assert SECRET not in message
    if kind == "http_error_with_secret":
        assert "HTTP 500" in message
        assert "***" in message


def test_reranker_client_timeout_and_connection_error_are_sanitized():
    def slow_responder(path, body, record):
        time.sleep(0.6)
        return _rerank_responder([0.9, 0.1])(path, body, record)

    with fake_server(slow_responder) as (base_url, _requests):
        client = SiliconFlowReranker(
            RerankConfig(
                enabled=True,
                base_url=base_url,
                model=RERANK_MODEL,
                api_key=SECRET,
                timeout_seconds=0.1,
            )
        )
        started = time.perf_counter()
        with pytest.raises(RerankError) as exc_info:
            client.rerank("q", ["a", "b"])
        assert time.perf_counter() - started < 0.5
    assert SECRET not in str(exc_info.value)

    refused = SiliconFlowReranker(
        RerankConfig(
            enabled=True,
            base_url="http://127.0.0.1:1/v1",
            model=RERANK_MODEL,
            api_key=SECRET,
            timeout_seconds=0.5,
        )
    )
    with pytest.raises(RerankError) as exc_info:
        refused.rerank("q", ["a"])
    assert SECRET not in str(exc_info.value)


# ---------------------------------------------------------------------------
# Wiki hybrid rerank stage + fail-closed behavior
# ---------------------------------------------------------------------------


def _wiki_rerank_config(base_url: str, **overrides: Any) -> QAConfig:
    params: dict[str, Any] = {
        "enabled": True,
        "provider": "siliconflow",
        "base_url": base_url,
        "model": RERANK_MODEL,
        "api_key": SECRET,
    }
    params.update(overrides)
    return QAConfig(rerank=RerankConfig(**params))


class _RecordingReranker:
    def __init__(self, items: list[Any] | None = None, *, fail: Exception | None = None):
        self.calls: list[dict[str, Any]] = []
        self.items = items
        self.fail = fail

    @property
    def info(self) -> dict[str, Any]:
        return {"provider": "siliconflow", "model": RERANK_MODEL}

    def rerank(self, query: str, documents: list[str], *, top_n: int | None = None):
        self.calls.append({"query": query, "documents": list(documents), "top_n": top_n})
        if self.fail is not None:
            raise self.fail
        if self.items is not None:
            return self.items
        # Reverse the candidate order with descending scores.
        return [
            RerankItem(index=idx, relevance_score=float(idx + 1))
            for idx in range(len(documents))
        ]


def test_wiki_hybrid_rerank_reorders_candidates_and_records_trace():
    # Scores are intentionally highest for the last candidate.
    with fake_server(_rerank_responder([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])) as (
        base_url,
        requests,
    ):
        config = _wiki_rerank_config(base_url)
        backend = make_backend()
        engine = WikiQAEngine(backend, FakeLLM(), config)
        request = QueryRequest(question="示例申请期限是多久？")
        bundle = engine.retriever.retrieve(request, today=date(2026, 12, 17))
        rerank = bundle.trace.retrieval_params["rerank"]
        assert rerank["enabled"] is True
        assert rerank["applied"] is True
        assert rerank["status"] == "ok"
        assert rerank["stage"] == "wiki_hybrid"
        assert rerank["provider"] == "siliconflow"
        assert rerank["model"] == RERANK_MODEL
        assert rerank["failure_mode"] == "fail_closed"
        assert rerank["candidate_count"] >= 2
        assert rerank["top_n"] == min(8, rerank["candidate_count"])
        scores = rerank["scores"]
        assert len(scores) == rerank["returned_count"] == rerank["top_n"]
        assert [entry["reranked_rank"] for entry in scores] == list(range(1, len(scores) + 1))
        assert [entry["relevance_score"] for entry in scores] == sorted(
            (entry["relevance_score"] for entry in scores), reverse=True
        )
        assert all("chunk_id" in entry and "channel" in entry for entry in scores)
        # Fake server returned scores in candidate order; the highest candidate
        # (last) must be selected first after sorting.
        assert scores[0]["candidate_index"] == rerank["candidate_count"] - 1
        assert scores[0]["original_rank"] == rerank["candidate_count"]

        # Evidence order follows the rerank order and carries provenance metadata.
        # The top reranked candidate is a source chunk (src-old is filtered out
        # by validity for the current query date), so the first kept evidence is
        # the next reranked candidate (src-new-chunk-2, rank 2).
        expected_first = next(
            entry for entry in scores if entry["chunk_id"] == "src-new-chunk-2"
        )
        top_evidence = bundle.evidence[0]
        assert top_evidence.chunk_id == expected_first["chunk_id"]
        assert top_evidence.metadata["rerank_rank"] == expected_first["reranked_rank"]
        assert top_evidence.metadata["rerank_score"] == expected_first["relevance_score"]
        assert top_evidence.metadata["rerank_provider"] == "siliconflow"
        assert top_evidence.metadata["rerank_model"] == RERANK_MODEL

        # Request payload and header checks.
        assert requests
        sent = requests[-1]
        assert sent["path"] == "/v1/rerank"
        assert sent["auth"] == f"Bearer {SECRET}"
        assert sent["body"]["model"] == RERANK_MODEL
        assert sent["body"]["query"] == "示例申请期限是多久？"
        assert sent["body"]["top_n"] == rerank["top_n"]
        assert sent["body"]["return_documents"] is True
        assert len(sent["body"]["documents"]) == rerank["candidate_count"]
        assert SECRET not in sent["raw"]

        # Trace and API payload must not leak the credential.
        answer = engine.answer(request, today=date(2026, 12, 17))
        payload = answer_to_api_payload(answer)
        assert payload["retrieval_trace"]["rerank"]["provider"] == "siliconflow"
        assert payload["retrieval_trace"]["rerank"]["model"] == RERANK_MODEL
        assert payload["retrieval_trace"]["rerank"]["scores"]
        assert SECRET not in json.dumps(bundle.trace.model_dump(mode="json"), ensure_ascii=False)
        assert SECRET not in json.dumps(payload, ensure_ascii=False)


def test_wiki_hybrid_rerank_respects_configured_top_n():
    with fake_server(_rerank_responder([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])) as (
        base_url,
        requests,
    ):
        engine = WikiQAEngine(make_backend(), FakeLLM(), _wiki_rerank_config(base_url, top_n=1))
        bundle = engine.retriever.retrieve(
            QueryRequest(question="示例申请期限是多久？"), today=date(2026, 12, 17)
        )
        rerank = bundle.trace.retrieval_params["rerank"]
        assert rerank["top_n"] == 1
        assert len(rerank["scores"]) == 1
        assert requests[-1]["body"]["top_n"] == 1
        # Only the single reranked candidate is selected; all evidence carries
        # that candidate's rerank provenance and nothing else is kept.
        assert bundle.trace.hybrid_hits == 1
        assert len(rerank["scores"]) == 1
        assert all(
            ev.metadata.get("rerank_rank") == 1
            for ev in bundle.evidence
            if ev.metadata.get("rerank_rank") is not None
        )
        assert bundle.trace.hybrid_hits == 1
        assert len({ev.chunk_id for ev in bundle.evidence if ev.chunk_id}) <= 1


def test_wiki_rerank_default_off_keeps_old_path_and_ignores_injected_reranker():
    recording = _RecordingReranker()
    engine = WikiQAEngine(make_backend(), FakeLLM(), QAConfig(), reranker=recording)
    assert engine.retriever.reranker is None
    request = QueryRequest(question="示例申请期限是多久？")
    bundle = engine.retriever.retrieve(request, today=date(2026, 12, 17))
    assert recording.calls == []
    assert "rerank" not in bundle.trace.retrieval_params
    answer = engine.answer(request, today=date(2026, 12, 17))
    payload = answer_to_api_payload(answer)
    assert "rerank" not in payload["retrieval_trace"]
    assert "rerank" not in json.dumps(answer.retrieval.retrieval_params)


def test_vector_rag_baseline_never_uses_reranker_even_when_enabled():
    def responder(path, body, record):
        raise AssertionError("reranker must not be called by vector baseline")

    with fake_server(responder) as (base_url, requests):
        config = _wiki_rerank_config(base_url)
        engine = VectorRAGEngine(
            make_backend(), FakeLLM(), config, embedder=HashingEmbedder()
        )
        answer = engine.answer(
            QueryRequest(question="示例申请期限是多久？"), today=date(2026, 12, 17)
        )
    assert answer.status in {"answered", "answered_with_caveats"}
    assert requests == []
    assert "rerank" not in answer.retrieval.retrieval_params
    payload = answer_to_api_payload(answer)
    assert "rerank" not in payload["retrieval_trace"]


@pytest.mark.parametrize("failure", ["http_error", "timeout"])
def test_wiki_rerank_failure_fails_closed_without_generation_or_secret_leak(failure: str):
    def slow_or_error(path, body, record):
        if failure == "timeout":
            time.sleep(0.6)
            return _rerank_responder([0.9, 0.1])(path, body, record)
        return 503, {"error": f"upstream failed for key {SECRET} Bearer {SECRET}"}

    with fake_server(slow_or_error) as (base_url, requests):
        overrides: dict[str, Any] = {}
        if failure == "timeout":
            overrides["timeout_seconds"] = 0.1
        config = _wiki_rerank_config(base_url, **overrides)
        llm = FakeLLM()
        engine = WikiQAEngine(make_backend(), llm, config)
        answer = engine.answer(
            QueryRequest(question="示例申请期限是多久？"), today=date(2026, 12, 17)
        )
        assert requests, "reranker should have been attempted"
    assert answer.status == "error"
    assert "reranking failed" in answer.summary
    assert llm.calls == []
    assert answer.claims == []
    assert answer.citations == []
    assert answer.error
    assert SECRET not in answer.error
    rerank = answer.retrieval.retrieval_params["rerank"]
    assert rerank["enabled"] is True
    assert rerank["applied"] is False
    assert rerank["status"] == "error"
    assert rerank["provider"] == "siliconflow"
    assert rerank["model"] == RERANK_MODEL
    assert SECRET not in json.dumps(rerank, ensure_ascii=False)
    assert any(n.kind == "evidence_gap" for n in answer.notices)
    payload = answer_to_api_payload(answer)
    assert payload["status"] == "error"
    assert payload["validity_notice"] == "insufficient_evidence"
    assert payload["retrieval_trace"]["rerank"]["status"] == "error"
    serialized = json.dumps(payload, ensure_ascii=False)
    assert SECRET not in serialized
    if failure == "http_error":
        assert "HTTP 503" in answer.error


def test_wiki_rerank_invalid_custom_results_fail_closed():
    for items in (
        [],
        [
            RerankItem(index=0, relevance_score=0.5),
            RerankItem(index=0, relevance_score=0.4),
        ],
        [RerankItem(index=99, relevance_score=0.5)],
        [{"index": 0, "relevance_score": "bad"}],
    ):
        recording = _RecordingReranker(items=items)
        llm = FakeLLM()
        engine = WikiQAEngine(
            make_backend(), llm, _wiki_rerank_config("http://127.0.0.1:1/v1"), reranker=recording
        )
        answer = engine.answer(
            QueryRequest(question="示例申请期限是多久？"), today=date(2026, 12, 17)
        )
        assert recording.calls
        assert answer.status == "error"
        assert llm.calls == []
        assert answer.retrieval.retrieval_params["rerank"]["status"] == "error"


def test_wiki_rerank_empty_candidates_records_not_applied():
    class _EmptyBackend:
        def search_wiki_chunks(self, query, *, top_k=8):
            return []

        def search_source_chunks(self, query, *, top_k=8, filters=None):
            return []

        def list_sources(self):
            return []

        def get_source(self, source_id):
            return None

        def index_metadata(self):
            return {}

    recording = _RecordingReranker()
    engine = WikiQAEngine(
        _EmptyBackend(), FakeLLM(), _wiki_rerank_config("http://127.0.0.1:1/v1"), reranker=recording
    )
    bundle = engine.retriever.retrieve(
        QueryRequest(question="示例申请期限是多久？"), today=date(2026, 12, 17)
    )
    assert recording.calls == []
    rerank = bundle.trace.retrieval_params["rerank"]
    assert rerank["applied"] is False
    assert rerank["status"] == "empty_candidates"
    assert rerank["top_n"] == 0


# ---------------------------------------------------------------------------
# API wiring from Settings and QA CLI embedding path
# ---------------------------------------------------------------------------


def _settings(tmp_path: Path, **overrides: Any):
    from backend.config import Settings

    params: dict[str, Any] = {
        "_env_file": None,
        "repo_root": tmp_path,
        "data_dir": Path("data"),
        "auto_commit": False,
        "auto_sync": False,
        "ocr_enabled": False,
        "llm_base_url": None,
        "llm_model": None,
        "llm_api_key": None,
        "embedding_provider": "local_hash",
    }
    params.update(overrides)
    return Settings(**params)


def test_api_query_rerank_from_settings_and_baseline_not_reranked(tmp_path: Path):
    from backend.api import create_app

    with fake_server(_rerank_responder([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])) as (
        base_url,
        requests,
    ):
        settings = _settings(
            tmp_path,
            rerank_enabled=True,
            rerank_provider="siliconflow",
            rerank_base_url=base_url,
            rerank_model=RERANK_MODEL,
            rerank_api_key=SECRET,
        )
        app = create_app(settings, backend=make_backend(), llm_client=FakeLLM())
        client = TestClient(app)
        wiki_response = client.post(
            "/api/query", json={"question": "示例申请期限是多久？", "mode": "wiki"}
        )
        assert wiki_response.status_code == 200, wiki_response.text
        wiki_payload = wiki_response.json()
        assert wiki_payload["retrieval_trace"]["rerank"]["provider"] == "siliconflow"
        assert wiki_payload["retrieval_trace"]["rerank"]["model"] == RERANK_MODEL
        assert wiki_payload["retrieval_trace"]["rerank"]["applied"] is True
        assert wiki_payload["retrieval_trace"]["rerank"]["scores"]
        assert SECRET not in wiki_response.text
        rerank_requests_after_wiki = len(requests)
        assert rerank_requests_after_wiki >= 1

        baseline_response = client.post(
            "/api/query", json={"question": "示例申请期限是多久？", "mode": "vector_baseline"}
        )
        assert baseline_response.status_code == 200, baseline_response.text
        baseline_payload = baseline_response.json()
        assert "rerank" not in baseline_payload["retrieval_trace"]
        assert len(requests) == rerank_requests_after_wiki
        assert SECRET not in baseline_response.text

        compare_response = client.post(
            "/api/query", json={"question": "示例申请期限是多久？", "mode": "compare"}
        )
        assert compare_response.status_code == 200, compare_response.text
        compare_payload = compare_response.json()
        assert compare_payload["retrieval_trace"]["rerank"]["applied"] is True
        assert "rerank" not in compare_payload["baseline_comparison"]["retrieval_trace"]
        assert SECRET not in compare_response.text


def test_api_query_rerank_misconfigured_returns_configuration_error(tmp_path: Path):
    from backend.api import create_app

    settings = _settings(
        tmp_path,
        rerank_enabled=True,
        rerank_provider="siliconflow",
        rerank_base_url="https://api.siliconflow.cn/v1",
        rerank_model=None,
        rerank_api_key=SECRET,
    )
    app = create_app(settings, backend=make_backend(), llm_client=FakeLLM())
    client = TestClient(app)
    response = client.post(
        "/api/query", json={"question": "示例申请期限是多久？", "mode": "wiki"}
    )
    assert response.status_code == 503
    body = response.json()
    assert body["error_code"] == "CONFIGURATION_ERROR"
    assert "OKW_RERANK_MODEL" in body["detail"]
    assert SECRET not in response.text


def _full_fake_responder(path, body, record):
    if path.endswith("/embeddings"):
        return _embedding_responder(path, body, record)
    if path.endswith("/rerank"):
        return _rerank_responder([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])(
            path, body, record
        )
    if path.endswith("/chat/completions"):
        import re

        user = body["messages"][-1]["content"]
        ids = re.findall(r"^\[(E\d+)\]", user, flags=re.MULTILINE)
        claims = (
            [
                {
                    "text": "示例申请应当在十个工作日内提出。",
                    "kind": "finding",
                    "section": "general",
                    "evidence_ids": [ids[0]],
                }
            ]
            if ids
            else []
        )
        content = json.dumps(
            {
                "summary": "示例申请应当在十个工作日内提出。" if ids else "no evidence",
                "claims": claims,
                "uncertainty": {
                    "conflict": False,
                    "unknown_validity": False,
                    "insufficient_evidence": not bool(ids),
                },
            },
            ensure_ascii=False,
        )
        return {
            "model": body["model"],
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }
    return 404, {"error": "not found"}


def test_qa_cli_vector_uses_siliconflow_embedding_and_wiki_rerank_env(
    tmp_path: Path, capsys, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    with fake_server(_full_fake_responder) as (base_url, requests):
        env = {
            "QA_LLM_PROVIDER": "openai_compatible",
            "QA_LLM_BASE_URL": base_url,
            "QA_LLM_MODEL": "fake-generation-model",
            "QA_LLM_API_KEY": SECRET,
            "QA_EMBED_PROVIDER": "siliconflow",
            "QA_EMBED_BASE_URL": base_url,
            "QA_EMBED_MODEL": "BAAI/bge-m3",
            "QA_EMBED_API_KEY": SECRET,
            "QA_BACKEND_FACTORY": "helpers:make_backend",
        }
        code = main(
            [
                "answer",
                "--approach",
                "vector",
                "--question",
                "示例申请期限是多久？",
                "--backend-factory",
                "helpers:make_backend",
            ],
            env=env,
        )
        assert code == 0, capsys.readouterr().err
        payload = json.loads(capsys.readouterr().out)
        assert payload["mode"] == "vector_baseline"
        embedding_requests = [r for r in requests if r["path"].endswith("/embeddings")]
        assert embedding_requests
        assert embedding_requests[0]["body"]["model"] == "BAAI/bge-m3"
        assert embedding_requests[0]["auth"] == f"Bearer {SECRET}"
        assert not [r for r in requests if r["path"].endswith("/rerank")]
        assert "rerank" not in payload["retrieval_trace"]
        assert SECRET not in json.dumps(payload, ensure_ascii=False)

        requests.clear()
        wiki_env = {
            **env,
            "QA_RERANK_ENABLED": "true",
            "QA_RERANK_PROVIDER": "siliconflow",
            "QA_RERANK_BASE_URL": base_url,
            "QA_RERANK_MODEL": RERANK_MODEL,
            "QA_RERANK_API_KEY": SECRET,
        }
        code = main(
            [
                "answer",
                "--approach",
                "wiki",
                "--question",
                "示例申请期限是多久？",
                "--backend-factory",
                "helpers:make_backend",
            ],
            env=wiki_env,
        )
        captured = capsys.readouterr()
        assert code == 0, captured.err
        wiki_payload = json.loads(captured.out)
        rerank = wiki_payload["retrieval_trace"]["rerank"]
        assert rerank["provider"] == "siliconflow"
        assert rerank["model"] == RERANK_MODEL
        assert rerank["applied"] is True
        rerank_requests = [r for r in requests if r["path"].endswith("/rerank")]
        assert rerank_requests and rerank_requests[0]["auth"] == f"Bearer {SECRET}"
        assert SECRET not in captured.out
        assert SECRET not in captured.err
