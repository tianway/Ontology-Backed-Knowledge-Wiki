"""SiliconFlow embedding provider and rerank Settings tests for the backend.

All HTTP endpoints are local fake servers; no external network or real
credentials are used.
"""

from __future__ import annotations

import contextlib
import json
import threading
from pathlib import Path
from typing import Any

import pytest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from backend.backend import _build_snapshot_embedder
from backend.compiler import compile_wiki
from backend.config import SILICONFLOW_DEFAULT_BASE_URL, Settings, normalize_embedding_provider
from backend.embeddings import (
    EmbeddingError,
    LocalHashEmbedder,
    OpenAICompatibleEmbedder,
    build_embedder,
)
from backend.errors import ConfigurationError
from backend.projections import build_index
from backend.sources import SourceService
from backend.vector_store import VectorStore
from okw_backend_test_helpers import make_settings

SECRET = "sk-sf-backend-secret-0123456789"


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):  # noqa: A002
        return

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        body = json.loads(raw.decode("utf-8"))
        record = {
            "path": self.path,
            "body": body,
            "auth": self.headers.get("Authorization"),
            "raw": raw.decode("utf-8", errors="replace"),
        }
        self.server.requests.append(record)  # type: ignore[attr-defined]
        result = self.server.responder(self.path, body, record)  # type: ignore[attr-defined]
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
        self.wfile.write(encoded)


@contextlib.contextmanager
def fake_server(responder):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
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


def _echo_responder(path, body, record):
    inputs = body.get("input") or []
    data = [
        {"index": idx, "embedding": [float(idx + 1), 0.5, 0.25, 0.125]}
        for idx in reversed(range(len(inputs)))
    ]
    return {"model": body.get("model"), "data": data}


# ---------------------------------------------------------------------------
# Settings: provider alias, defaults, validation, secret handling
# ---------------------------------------------------------------------------


def test_settings_siliconflow_provider_alias_defaults_and_info(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        repo_root=tmp_path,
        data_dir=Path("data"),
        embedding_provider="siliconflow",
        embedding_model="BAAI/bge-m3",
        embedding_api_key=SECRET,
    )
    assert normalize_embedding_provider(settings.embedding_provider) == "siliconflow"
    assert settings.effective_embedding_base_url == SILICONFLOW_DEFAULT_BASE_URL
    settings.validate_embedding()
    info = settings.embedding_info()
    assert info["provider"] == "siliconflow"
    assert info["base_url"] == SILICONFLOW_DEFAULT_BASE_URL
    assert info["model"] == "BAAI/bge-m3"
    assert info["offline_fallback"] is False
    assert SECRET not in json.dumps(info)

    for alias in ("silicon_flow", "SILICONFLOW", "silicon-flow"):
        assert normalize_embedding_provider(alias) == "siliconflow"


def test_settings_siliconflow_validation_requires_model_and_remote_key(tmp_path: Path):
    no_model = Settings(
        _env_file=None,
        repo_root=tmp_path,
        data_dir=Path("data"),
        embedding_provider="siliconflow",
        embedding_api_key=SECRET,
    )
    with pytest.raises(ConfigurationError, match="OKW_EMBEDDING_MODEL"):
        no_model.validate_embedding()

    no_key = Settings(
        _env_file=None,
        repo_root=tmp_path,
        data_dir=Path("data"),
        embedding_provider="siliconflow",
        embedding_model="BAAI/bge-m3",
    )
    with pytest.raises(ConfigurationError, match="OKW_EMBEDDING_API_KEY"):
        no_key.validate_embedding()

    local = Settings(
        _env_file=None,
        repo_root=tmp_path,
        data_dir=Path("data"),
        embedding_provider="siliconflow",
        embedding_base_url="http://127.0.0.1:9999/v1",
        embedding_model="BAAI/bge-m3",
    )
    local.validate_embedding()

    unsupported = Settings(
        _env_file=None,
        repo_root=tmp_path,
        data_dir=Path("data"),
        embedding_provider="other",
    )
    with pytest.raises(ConfigurationError, match="Unsupported embedding provider"):
        unsupported.validate_embedding()


def test_settings_siliconflow_env_aliases_from_dotenv(tmp_path: Path, monkeypatch):
    for key in (
        "OKW_EMBEDDING_PROVIDER",
        "OKW_EMBEDDING_MODEL",
        "OKW_EMBEDDING_API_KEY",
        "OKW_EMBEDDING_BASE_URL",
        "QA_EMBED_PROVIDER",
        "QA_EMBED_MODEL",
        "QA_EMBED_API_KEY",
        "QA_EMBED_BASE_URL",
    ):
        monkeypatch.delenv(key, raising=False)
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "OKW_EMBEDDING_PROVIDER=siliconflow\n"
        "OKW_EMBEDDING_MODEL=BAAI/bge-m3\n"
        f"OKW_EMBEDDING_API_KEY={SECRET}\n",
        encoding="utf-8",
    )
    settings = Settings(_env_file=dotenv, repo_root=tmp_path, data_dir=Path("data"))
    assert settings.embedding_provider == "siliconflow"
    assert settings.effective_embedding_base_url == SILICONFLOW_DEFAULT_BASE_URL
    assert settings.embedding_model == "BAAI/bge-m3"
    assert settings.embedding_api_key_value == SECRET
    settings.validate_embedding()
    assert SECRET not in repr(settings)
    redacted = settings.redacted_dict()
    assert redacted["embedding_api_key"] == "***"
    assert SECRET not in json.dumps(redacted)


def test_settings_rerank_defaults_and_secret_redaction(tmp_path: Path):
    default = Settings(_env_file=None, repo_root=tmp_path, data_dir=Path("data"))
    assert default.rerank_enabled is False
    assert default.effective_rerank_base_url == SILICONFLOW_DEFAULT_BASE_URL
    assert default.rerank_info()["enabled"] is False
    default.validate_rerank()

    configured = Settings(
        _env_file=None,
        repo_root=tmp_path,
        data_dir=Path("data"),
        rerank_enabled=True,
        rerank_provider="siliconflow",
        rerank_model="BAAI/bge-reranker-v2-m3",
        rerank_api_key=SECRET,
        rerank_top_n=3,
    )
    configured.validate_rerank()
    info = configured.rerank_info()
    assert info["enabled"] is True
    assert info["provider"] == "siliconflow"
    assert info["model"] == "BAAI/bge-reranker-v2-m3"
    assert info["top_n"] == 3
    assert info["api_key_configured"] is True
    assert SECRET not in json.dumps(info)
    assert SECRET not in repr(configured)
    redacted = configured.redacted_dict()
    assert redacted["rerank_api_key"] == "***"
    assert SECRET not in json.dumps(redacted)

    # Embedding key can be reused when no dedicated rerank key is configured.
    reuse = Settings(
        _env_file=None,
        repo_root=tmp_path,
        data_dir=Path("data"),
        rerank_enabled=True,
        rerank_model="BAAI/bge-reranker-v2-m3",
        embedding_api_key=SECRET,
    )
    reuse.validate_rerank()
    assert reuse.rerank_info()["api_key_configured"] is True


def test_settings_rerank_validation_errors(tmp_path: Path):
    with pytest.raises(ConfigurationError, match="OKW_RERANK_MODEL"):
        Settings(
            _env_file=None,
            repo_root=tmp_path,
            data_dir=Path("data"),
            rerank_enabled=True,
            rerank_api_key=SECRET,
        ).validate_rerank()
    with pytest.raises(ConfigurationError, match="OKW_RERANK_API_KEY"):
        Settings(
            _env_file=None,
            repo_root=tmp_path,
            data_dir=Path("data"),
            rerank_enabled=True,
            rerank_model="m",
        ).validate_rerank()
    with pytest.raises(ConfigurationError, match="Unsupported rerank provider"):
        Settings(
            _env_file=None,
            repo_root=tmp_path,
            data_dir=Path("data"),
            rerank_enabled=True,
            rerank_provider="other",
            rerank_model="m",
            rerank_api_key=SECRET,
        ).validate_rerank()
    with pytest.raises(ConfigurationError, match="positive integer"):
        Settings(
            _env_file=None,
            repo_root=tmp_path,
            data_dir=Path("data"),
            rerank_enabled=True,
            rerank_model="m",
            rerank_api_key=SECRET,
            rerank_top_n=0,
        ).validate_rerank()
    with pytest.raises(ConfigurationError, match="failure mode"):
        Settings(
            _env_file=None,
            repo_root=tmp_path,
            data_dir=Path("data"),
            rerank_enabled=True,
            rerank_model="m",
            rerank_api_key=SECRET,
            rerank_failure_mode="fail_open",
        ).validate_rerank()


def test_settings_rerank_env_aliases_from_dotenv(tmp_path: Path, monkeypatch):
    for key in (
        "OKW_RERANK_ENABLED",
        "OKW_RERANK_MODEL",
        "OKW_RERANK_API_KEY",
        "OKW_RERANK_BASE_URL",
        "QA_RERANK_ENABLED",
        "QA_RERANK_MODEL",
        "QA_RERANK_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "OKW_RERANK_ENABLED=true\n"
        "OKW_RERANK_MODEL=BAAI/bge-reranker-v2-m3\n"
        f"OKW_RERANK_API_KEY={SECRET}\n",
        encoding="utf-8",
    )
    settings = Settings(_env_file=dotenv, repo_root=tmp_path, data_dir=Path("data"))
    assert settings.rerank_enabled is True
    assert settings.rerank_model == "BAAI/bge-reranker-v2-m3"
    assert settings.rerank_api_key_value == SECRET
    settings.validate_rerank()
    assert SECRET not in repr(settings)


# ---------------------------------------------------------------------------
# Embedder transport
# ---------------------------------------------------------------------------


def test_build_embedder_default_keeps_local_hash_and_old_provider(tmp_path: Path):
    default = Settings(_env_file=None, repo_root=tmp_path, data_dir=Path("data"))
    embedder = build_embedder(default)
    assert isinstance(embedder, LocalHashEmbedder)
    assert embedder.info["provider"] == "local_hash"
    assert embedder.dimension == 384

    old = Settings(
        _env_file=None,
        repo_root=tmp_path,
        data_dir=Path("data"),
        embedding_provider="openai_compatible",
        embedding_base_url="http://127.0.0.1:9/v1",
        embedding_model="embed-model",
    )
    old_embedder = build_embedder(old)
    assert isinstance(old_embedder, OpenAICompatibleEmbedder)
    assert old_embedder.info["provider"] == "openai_compatible"


def test_siliconflow_embedder_batches_validates_and_redacts_secret(tmp_path: Path):
    with fake_server(_echo_responder) as (base_url, requests):
        settings = Settings(
            _env_file=None,
            repo_root=tmp_path,
            data_dir=Path("data"),
            embedding_provider="siliconflow",
            embedding_base_url=base_url,
            embedding_model="BAAI/bge-m3",
            embedding_api_key=SECRET,
            embedding_batch_size=2,
        )
        embedder = build_embedder(settings)
        assert isinstance(embedder, OpenAICompatibleEmbedder)
        vectors = embedder.embed(["a", "b", "c"])
    assert len(vectors) == 3
    assert all(len(vector) == 4 for vector in vectors)
    assert vectors[0] == [1.0, 0.5, 0.25, 0.125]
    assert [len(r["body"]["input"]) for r in requests] == [2, 1]
    assert all(r["path"] == "/v1/embeddings" for r in requests)
    assert all(r["auth"] == f"Bearer {SECRET}" for r in requests)
    assert all(r["body"]["model"] == "BAAI/bge-m3" for r in requests)
    assert all(SECRET not in r["raw"] for r in requests)
    assert embedder.dimension == 4
    info = embedder.info
    assert info["provider"] == "siliconflow"
    assert info["model"] == "BAAI/bge-m3"
    assert info["base_url"] == base_url
    assert info["dimension"] == 4
    assert SECRET not in json.dumps(info)
    assert embedder.embed([]) == []


def test_siliconflow_embedder_dimension_probe_on_first_access(tmp_path: Path):
    with fake_server(_echo_responder) as (base_url, requests):
        embedder = OpenAICompatibleEmbedder(
            Settings(
                _env_file=None,
                repo_root=tmp_path,
                data_dir=Path("data"),
                embedding_provider="siliconflow",
                embedding_base_url=base_url,
                embedding_model="BAAI/bge-m3",
                embedding_api_key=SECRET,
            )
        )
        assert embedder.dimension == 4
        assert len(requests) == 1
        assert embedder.dimension == 4
        assert len(requests) == 1


def _bad_responder(kind: str):
    def responder(path, body, record):
        model = body.get("model")
        inputs = body.get("input") or []
        data = [{"index": i, "embedding": [1.0, 2.0]} for i in range(len(inputs))]
        if kind == "model_mismatch":
            return {"model": "other", "data": data}
        if kind == "missing_model":
            return {"data": data}
        if kind == "batch_length":
            return {"model": model, "data": data[:-1]}
        if kind == "duplicate_index":
            return {"model": model, "data": [{"index": 0, "embedding": [1.0]}, {"index": 0, "embedding": [2.0]}]}
        if kind == "out_of_range_index":
            return {"model": model, "data": [{"index": 0, "embedding": [1.0]}, {"index": 7, "embedding": [2.0]}]}
        if kind == "inconsistent_dim":
            return {"model": model, "data": [{"index": 0, "embedding": [1.0, 2.0]}, {"index": 1, "embedding": [1.0]}]}
        if kind == "empty_vector":
            return {"model": model, "data": [{"index": 0, "embedding": []}, {"index": 1, "embedding": [1.0]}]}
        if kind == "non_finite":
            return {"model": model, "data": [{"index": 0, "embedding": [float("inf")]}, {"index": 1, "embedding": [1.0]}]}
        if kind == "invalid_json":
            return "{bad"
        if kind == "http_error_with_secret":
            return 403, {"error": f"bad key {SECRET} Bearer {SECRET}"}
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
        "inconsistent_dim",
        "empty_vector",
        "non_finite",
        "invalid_json",
        "http_error_with_secret",
    ],
)
def test_siliconflow_embedder_rejects_invalid_responses_without_leaking_secret(
    tmp_path: Path, kind: str
):
    with fake_server(_bad_responder(kind)) as (base_url, _requests):
        embedder = OpenAICompatibleEmbedder(
            Settings(
                _env_file=None,
                repo_root=tmp_path,
                data_dir=Path("data"),
                embedding_provider="siliconflow",
                embedding_base_url=base_url,
                embedding_model="BAAI/bge-m3",
                embedding_api_key=SECRET,
            )
        )
        with pytest.raises(EmbeddingError) as exc_info:
            embedder.embed(["a", "b"])
    message = str(exc_info.value)
    assert SECRET not in message
    if kind == "http_error_with_secret":
        assert "HTTP 403" in message
        assert "***" in message


def test_embedder_rejects_dimension_change_between_batches(tmp_path: Path):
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
        embedder = OpenAICompatibleEmbedder(
            Settings(
                _env_file=None,
                repo_root=tmp_path,
                data_dir=Path("data"),
                embedding_provider="siliconflow",
                embedding_base_url=base_url,
                embedding_model="m",
                embedding_api_key=SECRET,
                embedding_batch_size=1,
            )
        )
        with pytest.raises(EmbeddingError, match="dimension changed"):
            embedder.embed(["a", "b"])


# ---------------------------------------------------------------------------
# Index build + snapshot embedder compatibility
# ---------------------------------------------------------------------------


def test_index_build_with_siliconflow_embedder_publishes_metadata_and_vectors(workspace: Path):
    with fake_server(_echo_responder) as (base_url, requests):
        settings = make_settings(
            workspace,
            embedding_provider="siliconflow",
            embedding_base_url=base_url,
            embedding_model="BAAI/bge-m3",
            embedding_api_key=SECRET,
            embedding_batch_size=2,
        )
        fixture = workspace / "fixtures" / "smoke.txt"
        fixture.parent.mkdir(parents=True, exist_ok=True)
        fixture.write_text(
            "Synthetic Regulation\n\n"
            "Article 1 Applicants must submit a form.\n"
            "Article 2 The authority decides within 5 days.\n",
            encoding="utf-8",
        )
        job = SourceService(settings).import_local_file(
            fixture,
            {
                "title": "Synthetic smoke fixture",
                "jurisdiction": "national",
                "validity_status": "effective",
                "effective_from": "2024-01-01",
                "document_type": "regulation",
                "concepts": [{"title": "Application form", "provision_number": "Article 1"}],
            },
        )
        assert job.status == "parsed" and job.parse_status == "ok"
        result = compile_wiki(settings, force=True)
        assert not result.skipped_sources

        index_dir = settings.indexes_path / "sf-v1"
        meta = build_index(settings, index_dir, wiki_revision="sf-rev", embedder=build_embedder(settings))
        assert meta["embedding_provider"] == "siliconflow"
        assert meta["embedding_model"] == "BAAI/bge-m3"
        assert meta["embedding_dimension"] == 4
        assert meta["embedding"]["provider"] == "siliconflow"
        assert meta["embedding"]["dimension"] == 4
        assert SECRET not in json.dumps(meta)
        assert requests
        assert all(r["path"] == "/v1/embeddings" for r in requests)
        assert all(r["auth"] == f"Bearer {SECRET}" for r in requests)
        assert all(SECRET not in r["raw"] for r in requests)
        vectors = VectorStore(index_dir / "vectors", dimension=4)
        counts = vectors.counts()
        assert counts["wiki_pages"] == 2
        assert counts["source_chunks"] >= 3
        assert counts["wiki_chunks"] >= 2

        # Snapshot embedder resolution accepts the matching SiliconFlow config.
        snapshot_embedder = _build_snapshot_embedder(settings, meta)
        assert snapshot_embedder.info["provider"] == "siliconflow"
        assert snapshot_embedder.dimension == 4


def test_snapshot_embedder_rejects_provider_or_model_mismatch(workspace: Path):
    meta = {
        "embedding_provider": "siliconflow",
        "embedding_model": "BAAI/bge-m3",
        "embedding_dimension": 4,
    }
    local = make_settings(workspace, embedding_provider="local_hash")
    with pytest.raises(ConfigurationError, match="remote embeddings"):
        _build_snapshot_embedder(local, meta)

    with fake_server(_echo_responder) as (base_url, _requests):
        wrong_model = make_settings(
            workspace,
            embedding_provider="siliconflow",
            embedding_base_url=base_url,
            embedding_model="other-embed-model",
            embedding_api_key=SECRET,
        )
        with pytest.raises(ConfigurationError, match="does not match active index model"):
            _build_snapshot_embedder(wrong_model, meta)

        wrong_dim = make_settings(
            workspace,
            embedding_provider="siliconflow",
            embedding_base_url=base_url,
            embedding_model="BAAI/bge-m3",
            embedding_api_key=SECRET,
        )
        with pytest.raises(ConfigurationError, match="does not match active index dimension"):
            _build_snapshot_embedder(wrong_dim, {**meta, "embedding_dimension": 1024})

        # Local hash active index keeps using the offline embedder even when
        # remote embedding settings are configured, and makes no HTTP call.
        requests_before = len(_requests)
        local_meta = {
            "embedding_provider": "local_hash",
            "embedding_model": "local-hash-v1",
            "embedding_dimension": 384,
        }
        embedder = _build_snapshot_embedder(wrong_dim, local_meta)
        assert isinstance(embedder, LocalHashEmbedder)
        assert embedder.dimension == 384
        assert len(_requests) == requests_before
