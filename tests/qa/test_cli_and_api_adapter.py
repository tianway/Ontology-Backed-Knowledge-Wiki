from __future__ import annotations

import io
import json
import sys
import threading
import types
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from helpers import (
    FakeLLM,
    approved_question_dict,
    make_answer,
    make_backend,
    make_question,
)
from qa.api_adapter import answer_to_api_payload
from qa.cli import main
from qa.config import ConfigurationError, ModelConfig
from qa.integration import BackendIntegrationError, load_configured_backend, load_shared_backend
from qa.llm import (
    ModelCallError,
    OpenAICompatibleClient,
    OpenAICompatibleEmbeddingClient,
)
from qa.answer import WikiQAEngine
from qa.config import QAConfig
from qa.eval_data import save_questions
from qa.models import QueryOptions, QueryRequest


def test_api_payload_matches_contract_shape():
    backend = make_backend()
    engine = WikiQAEngine(backend, FakeLLM(), QAConfig())
    answer = engine.answer(
        QueryRequest(question="《示例现行条例》第一条规定了什么？"),
        today=date(2026, 12, 17),
    )
    payload = answer_to_api_payload(answer)
    assert payload["question"] == "《示例现行条例》第一条规定了什么？"
    assert payload["mode"] == "wiki"
    assert payload["as_of_date"] is None
    assert payload["validity_notice"] == "current_effective"
    assert payload["answer"] == answer.summary
    assert payload["claims"]
    claim = payload["claims"][0]
    assert claim["statement"]
    assert claim["confidence"] == "supported"
    assert claim["evidence"][0]["source_id"] == "src-new"
    assert claim["evidence"][0]["provision_number"] == "第一条"
    assert claim["evidence"][0]["official_url"] == "https://example.invalid/sources/src-new"
    assert claim["evidence"][0]["excerpt"]
    assert claim["evidence"][0]["location"]
    assert payload["index_metadata"]["wiki_revision"] == "rev-test-abc"
    assert payload["retrieval_trace"]["strategy"] == "provision_lookup+graph"
    assert payload["retrieval_trace"]["chunk_count"] >= 1
    assert payload["baseline_comparison"] is None


def test_api_payload_historical_conflict_and_case_shapes():
    backend = make_backend(include_conflict_page=True)
    engine = WikiQAEngine(backend, FakeLLM(), QAConfig())
    answer = engine.answer(
        QueryRequest(question="什么是示例冲突期限？"),
        today=date(2026, 12, 17),
    )
    payload = answer_to_api_payload(answer)
    assert payload["validity_notice"] == "conflict"
    assert payload["conflicts"]
    assert payload["conflicts"][0]["positions"]
    assert "conflict" in payload["uncertainty_flags"]

    from helpers import case_responder

    case_engine = WikiQAEngine(make_backend(), FakeLLM(case_responder), QAConfig())
    case_answer = case_engine.answer(
        QueryRequest(question="如果示例申请逾期了，应当如何办理？"),
        today=date(2026, 12, 17),
    )
    case_payload = answer_to_api_payload(case_answer)
    assert case_payload["case_analysis"] is not None
    assert set(case_payload["case_analysis"]) == {
        "applicable_basis",
        "key_facts",
        "facts_to_verify",
        "procedure_requirements",
        "available_courses_of_action",
        "concrete_steps",
    }
    assert all(
        isinstance(item, str) for item in case_payload["case_analysis"]["applicable_basis"]
    )

    historical_engine = WikiQAEngine(make_backend(), FakeLLM(), QAConfig())
    historical_answer = historical_engine.answer(
        QueryRequest(
            question="示例申请期限是多久？",
            options=QueryOptions(query_date=date(2020, 6, 1)),
        ),
        today=date(2026, 12, 17),
    )
    historical_payload = answer_to_api_payload(historical_answer)
    assert historical_payload["as_of_date"] == "2020-06-01"
    assert historical_payload["validity_notice"] == "historical_as_of_2020-06-01"
    assert "historical_query" in historical_payload["uncertainty_flags"]


def test_integration_loader_requires_factory_and_loads_adapter():
    with pytest.raises(ConfigurationError, match="QA_BACKEND_FACTORY"):
        load_shared_backend(env={})
    adapter = load_shared_backend("helpers:make_backend", env={})
    assert adapter.index_metadata()["index_revision"] == "idx-test-001"
    assert adapter.list_sources()
    with pytest.raises(BackendIntegrationError, match="module:callable"):
        load_shared_backend("bad-spec", env={})
    with pytest.raises(BackendIntegrationError):
        load_shared_backend("no_such_module_xyz:factory", env={})


def test_cli_eval_validate_and_missing_config_errors(tmp_path, capsys, monkeypatch):
    dataset = tmp_path / "questions.json"
    save_questions(
        dataset,
        [
            make_question(),
            make_question(
                id="q-pending",
                review_status="pending",
                reviewer=None,
                reviewed_at=None,
            ),
        ],
    )
    code = main(["eval", "validate", "--dataset", str(dataset)], env={})
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["valid"] is True
    assert out["approved"] == 1
    assert out["pending"] == 1

    # Missing-config path must be isolated from the repository `.env` (which
    # may hold a real LLM configuration locally) and from the real active
    # index: run from an empty temporary working directory so no model,
    # backend or LadybugDB files are touched.
    empty_cwd = tmp_path / "empty_cwd"
    empty_cwd.mkdir()
    monkeypatch.chdir(empty_cwd)
    code = main(["answer", "--question", "示例问题"], env={})
    assert code == 2
    err = capsys.readouterr().err
    assert "QA_LLM_BASE_URL" in err
    assert "ConfigurationError" in err


class _FakeOpenAIHandler(BaseHTTPRequestHandler):
    requests: list[dict] = []

    def log_message(self, format, *args):  # noqa: A002
        return

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        type(self).requests.append({"path": self.path, "body": body, "auth": self.headers.get("Authorization")})
        if self.path.endswith("/chat/completions"):
            user = body["messages"][-1]["content"]
            import re

            ids = re.findall(r"^\[(E\d+)\]", user, flags=re.MULTILINE)
            if ids:
                content = json.dumps(
                    {
                        "summary": "示例申请应当在十个工作日内提出。",
                        "claims": [
                            {
                                "text": "示例申请应当在十个工作日内提出。",
                                "kind": "finding",
                                "section": "general",
                                "evidence_ids": [ids[0]],
                            }
                        ],
                        "uncertainty": {
                            "conflict": False,
                            "unknown_validity": False,
                            "insufficient_evidence": False,
                            "notes": [],
                        },
                    },
                    ensure_ascii=False,
                )
            else:
                content = json.dumps(
                    {
                        "summary": "no evidence",
                        "claims": [],
                        "uncertainty": {"insufficient_evidence": True},
                    }
                )
            response = {
                "model": body["model"],
                "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 5},
            }
        elif self.path.endswith("/embeddings"):
            inputs = body["input"]
            response = {
                "model": body["model"],
                "data": [
                    {"index": idx, "embedding": [1.0, 0.0, 0.0]} for idx, _ in enumerate(inputs)
                ],
            }
        else:
            self.send_response(404)
            self.end_headers()
            return
        payload = json.dumps(response).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@pytest.fixture()
def fake_openai_server():
    _FakeOpenAIHandler.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeOpenAIHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1", _FakeOpenAIHandler.requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_openai_compatible_clients_call_endpoints(fake_openai_server):
    base_url, requests = fake_openai_server
    client = OpenAICompatibleClient(
        ModelConfig(base_url=base_url, model="test-model", api_key="test-key")
    )
    result = client.generate([{"role": "user", "content": "hello"}])
    assert result.text
    assert result.model == "test-model"
    assert requests[-1]["path"] == "/v1/chat/completions"
    assert requests[-1]["auth"] == "Bearer test-key"
    assert requests[-1]["body"]["response_format"] == {"type": "json_object"}
    embedder = OpenAICompatibleEmbeddingClient(
        ModelConfig(base_url=base_url, model="embed-model", api_key="test-key")
    )
    vectors = embedder.embed(["a", "b"])
    assert len(vectors) == 2
    assert requests[-1]["path"] == "/v1/embeddings"


def test_openai_client_reports_http_errors(monkeypatch):
    base_url, _ = (None, None)
    client = OpenAICompatibleClient(
        ModelConfig(base_url="http://127.0.0.1:1/v1", model="m", api_key="k", timeout_seconds=1.0)
    )
    with pytest.raises(ModelCallError):
        client.generate([{"role": "user", "content": "hello"}])


def test_cli_eval_run_end_to_end_with_local_model_endpoint(tmp_path, capsys, fake_openai_server):
    base_url, _ = fake_openai_server
    dataset = tmp_path / "questions.json"
    save_questions(dataset, [make_question()])
    output_dir = tmp_path / "report"
    env = {
        "QA_LLM_BASE_URL": base_url,
        "QA_LLM_API_KEY": "test-key",
        "QA_LLM_MODEL": "test-model",
        "QA_EMBED_BASE_URL": base_url,
        "QA_EMBED_API_KEY": "test-key",
        "QA_EMBED_MODEL": "embed-model",
        "QA_BACKEND_FACTORY": "helpers:make_backend",
    }
    code = main(
        [
            "eval",
            "run",
            "--dataset",
            str(dataset),
            "--output",
            str(output_dir),
            "--today",
            "2026-12-17",
        ],
        env=env,
    )
    assert code == 0, capsys.readouterr().err
    out = json.loads(capsys.readouterr().out)
    assert out["failure_count"] == 0
    assert (output_dir / "evaluation_report.json").exists()
    report = json.loads((output_dir / "evaluation_report.json").read_text(encoding="utf-8"))
    assert report["summaries"]["wiki_ssot"]["question_count"] == 1
    assert report["summaries"]["vector_rag"]["question_count"] == 1
    assert report["config"]["generation_model"]["wiki_ssot"]["model"] == "test-model"
    assert report["config"]["retrieval"]["vector_rag"]["chunking"]["embedding"]["model"] == "embed-model"
    assert report["results"]
    assert all(r["error_category"] == "none" for r in report["results"])


# ---------------------------------------------------------------------------
# CLI .env/OKW/LocalBackend integration.  These tests use a synthetic local
# HTTP fake model server and a fake backend.backend:LocalBackend module that
# wraps the in-memory synthetic corpus; no real external model is called.
# ---------------------------------------------------------------------------


def test_cli_dotenv_okw_config_uses_default_local_backend_and_overrides(
    tmp_path, capsys, fake_openai_server, monkeypatch
):
    from backend.config import Settings as RealSettings

    base_url, requests = fake_openai_server
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(
        "\n".join(
            [
                f"OKW_REPO_ROOT={tmp_path}",
                "OKW_DATA_DIR=data",
                "OKW_LLM_PROVIDER=openai_compatible",
                f"OKW_LLM_BASE_URL={base_url}",
                "OKW_LLM_MODEL=okw-real-model",
                "OKW_LLM_API_KEY=test-key",
                "OKW_EMBEDDING_PROVIDER=local_hash",
                "QA_LLM_PROVIDER=openai_compatible",
                "QA_LLM_BASE_URL=http://127.0.0.1:11434/v1",
                "QA_LLM_MODEL=your-generation-model-id",
                "QA_LLM_API_KEY=your-api-key",
                "QA_EMBED_PROVIDER=openai_compatible",
                "QA_EMBED_BASE_URL=http://127.0.0.1:11434/v1",
                "QA_EMBED_MODEL=your-embedding-model-id",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    created_settings = []

    class FakeLocalBackend:
        def __init__(self, settings):
            assert isinstance(settings, RealSettings)
            created_settings.append(settings)
            self._inner = make_backend()

        def __getattr__(self, name):
            return getattr(self._inner, name)

    module = types.ModuleType("backend.backend")
    module.LocalBackend = FakeLocalBackend
    monkeypatch.setitem(sys.modules, "backend.backend", module)

    code = main(
        ["answer", "--question", "《示例现行条例》第一条规定了什么？"],
        env={},
    )
    assert code == 0, capsys.readouterr().err
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "wiki"
    assert payload["model"]["model"] == "okw-real-model"
    assert payload["model"]["provider"] == "openai_compatible"
    assert payload["answer"]
    assert created_settings
    settings = created_settings[0]
    assert settings.repo_root == tmp_path
    assert settings.llm_model == "okw-real-model"
    assert settings.llm_base_url == base_url
    assert settings.llm_api_key_value == "test-key"
    assert settings.embedding_provider == "local_hash"
    assert requests and requests[-1]["body"]["model"] == "okw-real-model"
    assert all("your-" not in str(r["body"].get("model")) for r in requests)

    # Explicit environment overrides must win over both .env OKW_* and QA_* values.
    code = main(
        ["answer", "--question", "《示例现行条例》第一条规定了什么？"],
        env={
            "OKW_LLM_MODEL": "explicit-override-model",
            "OKW_LLM_BASE_URL": base_url,
        },
    )
    assert code == 0, capsys.readouterr().err
    payload = json.loads(capsys.readouterr().out)
    assert payload["model"]["model"] == "explicit-override-model"
    assert created_settings[-1].llm_model == "explicit-override-model"
    assert requests[-1]["body"]["model"] == "explicit-override-model"


def test_cli_explicit_qa_overrides_win_and_default_backend_factory_is_local(
    tmp_path, capsys, fake_openai_server, monkeypatch
):
    from qa.integration import DEFAULT_BACKEND_FACTORY

    assert DEFAULT_BACKEND_FACTORY == "backend.backend:LocalBackend"

    base_url, requests = fake_openai_server
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(
        "\n".join(
            [
                "OKW_LLM_BASE_URL=https://should-not-be-used.invalid/v1",
                "OKW_LLM_MODEL=dotenv-okw-model",
                "QA_LLM_MODEL=your-generation-model-id",
                "QA_LLM_BASE_URL=http://127.0.0.1:11434/v1",
                "QA_LLM_API_KEY=your-api-key",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    code = main(
        [
            "answer",
            "--question",
            "《示例现行条例》第一条规定了什么？",
            "--backend-factory",
            "helpers:make_backend",
        ],
        env={
            "QA_LLM_MODEL": "explicit-qa-model",
            "QA_LLM_BASE_URL": base_url,
            "QA_LLM_API_KEY": "explicit-key",
        },
    )
    assert code == 0, capsys.readouterr().err
    payload = json.loads(capsys.readouterr().out)
    assert payload["model"]["model"] == "explicit-qa-model"
    assert requests[-1]["body"]["model"] == "explicit-qa-model"

    # When no factory is configured, load_configured_backend defaults to
    # backend.backend:LocalBackend with resolved Settings from .env/overrides.
    (tmp_path / ".env").write_text(
        "\n".join(
            [
                f"OKW_REPO_ROOT={tmp_path}",
                "OKW_LLM_PROVIDER=openai_compatible",
                f"OKW_LLM_BASE_URL={base_url}",
                "OKW_LLM_MODEL=settings-model",
                "OKW_LLM_API_KEY=test-key",
                "QA_LLM_MODEL=your-generation-model-id",
                "QA_LLM_BASE_URL=http://127.0.0.1:11434/v1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    calls = []

    class FakeLocalBackend:
        def __init__(self, settings):
            calls.append(settings)
            self._inner = make_backend()

        def __getattr__(self, name):
            return getattr(self._inner, name)

    module = types.ModuleType("backend.backend")
    module.LocalBackend = FakeLocalBackend
    monkeypatch.setitem(sys.modules, "backend.backend", module)

    adapter = load_configured_backend(env={})
    assert adapter.index_metadata()["index_revision"] == "idx-test-001"
    assert calls and calls[0].llm_model == "settings-model"
    assert calls[0].llm_base_url == base_url

    # Reloading with an explicit override picks up the new model.
    adapter2 = load_configured_backend(env={"OKW_LLM_MODEL": "override-model"})
    assert adapter2.index_metadata()["index_revision"] == "idx-test-001"
    assert calls[-1].llm_model == "override-model"
