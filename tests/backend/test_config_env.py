from __future__ import annotations

from pathlib import Path

import pytest

from backend.config import Settings
from backend.errors import ConfigurationError

_ENV_ALIASES = (
    "OKW_LLM_BASE_URL",
    "OKW_LLM_MODEL",
    "OKW_LLM_API_KEY",
    "QA_LLM_BASE_URL",
    "QA_LLM_MODEL",
    "QA_LLM_API_KEY",
    "LLM_BASE_URL",
    "LLM_MODEL",
    "LLM_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_MODEL",
    "OPENAI_API_KEY",
    "OKW_EMBEDDING_BASE_URL",
    "OKW_EMBEDDING_MODEL",
    "OKW_EMBEDDING_API_KEY",
    "OKW_EMBED_BASE_URL",
    "OKW_EMBED_MODEL",
    "OKW_EMBED_API_KEY",
    "QA_EMBED_BASE_URL",
    "QA_EMBEDDING_BASE_URL",
    "QA_EMBEDDING_MODEL",
    "QA_EMBED_MODEL",
    "QA_EMBED_API_KEY",
    "QA_EMBEDDING_API_KEY",
    "EMBEDDING_BASE_URL",
    "EMBEDDING_MODEL",
    "EMBEDDING_API_KEY",
)


def _clear_env(monkeypatch) -> None:
    for key in _ENV_ALIASES:
        monkeypatch.delenv(key, raising=False)


def test_dotenv_empty_okw_values_fall_back_to_populated_qa_values(tmp_path: Path, monkeypatch):
    _clear_env(monkeypatch)
    root = tmp_path / "workspace"
    (root / "data").mkdir(parents=True)
    dotenv = root / ".env"
    dotenv.write_text(
        "OKW_LLM_BASE_URL=\n"
        "OKW_LLM_MODEL=\n"
        "OKW_LLM_API_KEY=\n"
        "OKW_EMBEDDING_MODEL=\n"
        "OKW_EMBEDDING_BASE_URL=\n"
        "OKW_EMBEDDING_API_KEY=\n"
        "QA_LLM_BASE_URL=https://api.example.test/v1\n"
        "QA_LLM_MODEL=real-model\n"
        "QA_LLM_API_KEY=sk-test\n"
        "QA_EMBED_BASE_URL=https://api.example.test/v1\n"
        "QA_EMBED_MODEL=real-embed\n"
        "QA_EMBED_API_KEY=sk-embed\n",
        encoding="utf-8",
    )
    settings = Settings(_env_file=dotenv, repo_root=root, data_dir=Path("data"))
    assert settings.llm_base_url == "https://api.example.test/v1"
    assert settings.llm_model == "real-model"
    assert settings.llm_api_key_value == "sk-test"
    assert settings.embedding_base_url == "https://api.example.test/v1"
    assert settings.embedding_model == "real-embed"
    assert settings.embedding_api_key_value == "sk-embed"
    assert settings.llm_info()["configured"] is True


def test_empty_okw_process_variables_fall_back_to_qa(tmp_path: Path, monkeypatch):
    _clear_env(monkeypatch)
    root = tmp_path / "workspace"
    (root / "data").mkdir(parents=True)
    monkeypatch.setenv("OKW_LLM_BASE_URL", "")
    monkeypatch.setenv("OKW_LLM_MODEL", "")
    monkeypatch.setenv("OKW_LLM_API_KEY", "")
    monkeypatch.setenv("QA_LLM_BASE_URL", "https://api.example.test/v1")
    monkeypatch.setenv("QA_LLM_MODEL", "env-model")
    monkeypatch.setenv("QA_LLM_API_KEY", "sk-env")
    settings = Settings(_env_file=None, repo_root=root, data_dir=Path("data"))
    assert settings.llm_base_url == "https://api.example.test/v1"
    assert settings.llm_model == "env-model"
    assert settings.llm_api_key_value == "sk-env"
    assert settings.llm_info()["configured"] is True


@pytest.mark.parametrize(
    "placeholder",
    [
        "your-generation-model-id",
        "your_embedding_model",
        "replace-me",
        "placeholder",
        "change-me",
        "CHANGEME",
        "todo",
        "example-model",
        "   ",
    ],
)
def test_example_placeholder_models_are_not_treated_as_configured(tmp_path: Path, monkeypatch, placeholder: str):
    _clear_env(monkeypatch)
    root = tmp_path / "workspace"
    (root / "data").mkdir(parents=True)
    dotenv = root / ".env"
    dotenv.write_text(
        "QA_LLM_BASE_URL=https://api.example.test/v1\n"
        f"QA_LLM_MODEL={placeholder}\n"
        "QA_LLM_API_KEY=sk-test\n"
        f"QA_EMBED_MODEL={placeholder}\n",
        encoding="utf-8",
    )
    settings = Settings(_env_file=dotenv, repo_root=root, data_dir=Path("data"))
    assert settings.llm_model is None
    assert settings.embedding_model is None
    assert settings.llm_info()["configured"] is False
    with pytest.raises(ConfigurationError) as exc_info:
        settings.validate_llm()
    assert "Missing required configuration" in str(exc_info.value)


def test_env_example_placeholders_are_not_configured(tmp_path: Path, monkeypatch):
    _clear_env(monkeypatch)
    root = tmp_path / "workspace"
    (root / "data").mkdir(parents=True)
    example = Path(__file__).resolve().parents[2] / ".env.example"
    env_file = root / ".env"
    env_file.write_text(example.read_text(encoding="utf-8"), encoding="utf-8")
    settings = Settings(_env_file=env_file, repo_root=root, data_dir=Path("data"))
    assert settings.llm_model is None
    assert settings.embedding_model is None
    assert settings.llm_info()["configured"] is False
