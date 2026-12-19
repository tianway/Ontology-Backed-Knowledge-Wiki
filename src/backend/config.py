"""Environment-driven configuration for the local-first POC backend.

All credentials and service endpoints come from the environment (or a local
``.env`` file).  Nothing is hard-coded and secrets are never logged.  Missing
configuration for an explicitly requested operation raises
:class:`backend.errors.ConfigurationError` with an actionable message.

Environment variables use the ``OKW_`` prefix; LLM/embedding variables also
fall back to the QA package's ``QA_LLM_*`` / ``QA_EMBED_*`` and common
``OPENAI_*`` / ``EMBEDDING_*`` names so both layers can share one setup.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .errors import ConfigurationError


def _is_local_url(url: str | None) -> bool:
    host = (urlparse(url or "").hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1", "host.docker.internal"}


SILICONFLOW_DEFAULT_BASE_URL = "https://api.siliconflow.cn/v1"


def normalize_embedding_provider(value: Any) -> str:
    """Normalize embedding provider aliases to a canonical label."""
    text = str(value or "local_hash").strip().lower()
    if text in {"local_hash", "local-hash", "hash", "local"}:
        return "local_hash"
    if text in {"openai_compatible", "openai-compatible"}:
        return "openai_compatible"
    if text in {"siliconflow", "silicon_flow", "silicon-flow"}:
        return "siliconflow"
    return text


def normalize_rerank_provider(value: Any) -> str:
    text = str(value or "siliconflow").strip().lower()
    if text in {"siliconflow", "silicon_flow", "silicon-flow"}:
        return "siliconflow"
    return text


def default_embedding_base_url(provider: Any) -> str | None:
    if normalize_embedding_provider(provider) == "siliconflow":
        return SILICONFLOW_DEFAULT_BASE_URL
    return None


def default_rerank_base_url(provider: Any) -> str | None:
    if normalize_rerank_provider(provider) == "siliconflow":
        return SILICONFLOW_DEFAULT_BASE_URL
    return None


def _clean_secret(value: Any) -> Any:
    if isinstance(value, SecretStr):
        return value.get_secret_value()
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    return value


_PLACEHOLDER_MODEL_RE = re.compile(
    r"^(?:your[-_ ].*|replace[-_ ].*|placeholder(?:[-_ ].*)?|changeme|change[-_ ]me|todo|"
    r"example[-_ ].*)$",
    re.IGNORECASE,
)


def _clean_optional_text(value: Any) -> Any:
    if isinstance(value, SecretStr):
        value = value.get_secret_value()
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    return value


def _clean_model_name(value: Any) -> Any:
    cleaned = _clean_optional_text(value)
    if isinstance(cleaned, str) and _PLACEHOLDER_MODEL_RE.match(cleaned):
        return None
    return cleaned


class Settings(BaseSettings):
    """Backend settings loaded from ``OKW_*`` environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="OKW_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
        # Treat an empty ``OKW_*`` value as absent so AliasChoices can fall
        # back to a populated ``QA_*`` / ``OPENAI_*`` variable instead of
        # letting the blank first alias win.
        env_ignore_empty=True,
    )

    # --- workspace layout -------------------------------------------------
    repo_root: Path = Field(default_factory=Path.cwd)
    data_dir: Path = Field(default=Path("data"))
    catalog_file: Path | None = Field(default=None)
    allowlist_file: Path | None = Field(default=None)

    # --- git / sync -------------------------------------------------------
    git_main_branch: str = Field(
        default="",
        validation_alias=AliasChoices("OKW_GIT_MAIN_BRANCH", "OKW_MAIN_BRANCH"),
    )
    auto_commit: bool = True
    auto_sync: bool = True
    allow_unmerged: bool = False

    # --- LLM (discovery / optional normalization) ------------------------
    llm_provider: str = Field(
        default="openai_compatible",
        validation_alias=AliasChoices("OKW_LLM_PROVIDER", "QA_LLM_PROVIDER", "LLM_PROVIDER"),
    )
    llm_base_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "OKW_LLM_BASE_URL", "QA_LLM_BASE_URL", "LLM_BASE_URL", "OPENAI_BASE_URL"
        ),
    )
    llm_api_key: SecretStr | None = Field(
        default=None,
        repr=False,
        validation_alias=AliasChoices(
            "OKW_LLM_API_KEY", "QA_LLM_API_KEY", "LLM_API_KEY", "OPENAI_API_KEY"
        ),
    )
    llm_model: str | None = Field(
        default=None,
        validation_alias=AliasChoices("OKW_LLM_MODEL", "QA_LLM_MODEL", "LLM_MODEL", "OPENAI_MODEL"),
    )
    llm_temperature: float = Field(
        default=0.0,
        validation_alias=AliasChoices("OKW_LLM_TEMPERATURE", "QA_LLM_TEMPERATURE", "LLM_TEMPERATURE"),
    )
    llm_timeout: float = Field(
        default=60.0,
        validation_alias=AliasChoices(
            "OKW_LLM_TIMEOUT", "QA_LLM_TIMEOUT", "LLM_TIMEOUT", "LLM_TIMEOUT_SECONDS"
        ),
    )
    llm_max_tokens: int = Field(
        default=2048,
        validation_alias=AliasChoices("OKW_LLM_MAX_TOKENS", "QA_LLM_MAX_TOKENS", "LLM_MAX_TOKENS"),
    )

    # --- embeddings -------------------------------------------------------
    embedding_provider: str = Field(
        default="local_hash",
        validation_alias=AliasChoices(
            "OKW_EMBEDDING_PROVIDER",
            "OKW_EMBED_PROVIDER",
            "QA_EMBED_PROVIDER",
            "EMBEDDING_PROVIDER",
        ),
    )
    embedding_base_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "OKW_EMBEDDING_BASE_URL",
            "OKW_EMBED_BASE_URL",
            "QA_EMBED_BASE_URL",
            "QA_EMBEDDING_BASE_URL",
            "EMBEDDING_BASE_URL",
        ),
    )
    embedding_api_key: SecretStr | None = Field(
        default=None,
        repr=False,
        validation_alias=AliasChoices(
            "OKW_EMBEDDING_API_KEY",
            "OKW_EMBED_API_KEY",
            "QA_EMBED_API_KEY",
            "QA_EMBEDDING_API_KEY",
            "EMBEDDING_API_KEY",
        ),
    )
    embedding_model: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "OKW_EMBEDDING_MODEL",
            "OKW_EMBED_MODEL",
            "QA_EMBED_MODEL",
            "QA_EMBEDDING_MODEL",
            "EMBEDDING_MODEL",
        ),
    )
    embedding_dim: int = Field(
        default=384,
        validation_alias=AliasChoices(
            "OKW_EMBEDDING_DIM", "OKW_EMBED_DIM", "QA_EMBED_DIM", "EMBEDDING_DIM"
        ),
    )
    embedding_batch_size: int = Field(default=64, ge=1)

    # --- optional retrieval rerank (SiliconFlow /rerank; disabled by default) --
    rerank_enabled: bool = Field(
        default=False,
        validation_alias=AliasChoices("OKW_RERANK_ENABLED", "QA_RERANK_ENABLED", "RERANK_ENABLED"),
    )
    rerank_provider: str | None = Field(
        default="siliconflow",
        validation_alias=AliasChoices("OKW_RERANK_PROVIDER", "QA_RERANK_PROVIDER", "RERANK_PROVIDER"),
    )
    rerank_base_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices("OKW_RERANK_BASE_URL", "QA_RERANK_BASE_URL", "RERANK_BASE_URL"),
    )
    rerank_api_key: SecretStr | None = Field(
        default=None,
        repr=False,
        validation_alias=AliasChoices("OKW_RERANK_API_KEY", "QA_RERANK_API_KEY", "RERANK_API_KEY"),
    )
    rerank_model: str | None = Field(
        default=None,
        validation_alias=AliasChoices("OKW_RERANK_MODEL", "QA_RERANK_MODEL", "RERANK_MODEL"),
    )
    rerank_top_n: int | None = Field(
        default=None,
        validation_alias=AliasChoices("OKW_RERANK_TOP_N", "QA_RERANK_TOP_N", "RERANK_TOP_N"),
    )
    rerank_timeout: float = Field(
        default=60.0,
        validation_alias=AliasChoices(
            "OKW_RERANK_TIMEOUT", "QA_RERANK_TIMEOUT", "RERANK_TIMEOUT", "RERANK_TIMEOUT_SECONDS"
        ),
    )
    rerank_return_documents: bool = Field(
        default=True,
        validation_alias=AliasChoices(
            "OKW_RERANK_RETURN_DOCUMENTS", "QA_RERANK_RETURN_DOCUMENTS", "RERANK_RETURN_DOCUMENTS"
        ),
    )
    rerank_failure_mode: str = Field(
        default="fail_closed",
        validation_alias=AliasChoices(
            "OKW_RERANK_FAILURE_MODE", "QA_RERANK_FAILURE_MODE", "RERANK_FAILURE_MODE"
        ),
    )

    # --- HTTP downloader --------------------------------------------------
    http_timeout_seconds: float = 30.0
    http_max_bytes: int = 50 * 1024 * 1024
    http_max_redirects: int = 5
    http_user_agent: str = "OntologyWikiPOC/0.1 (local-first research POC)"
    max_upload_bytes: int = 50 * 1024 * 1024

    # --- parsing / chunking ----------------------------------------------
    chunk_size: int = 900
    chunk_overlap: int = 100
    ocr_enabled: bool = True
    ocr_dpi: int = 200
    ocr_min_text_chars: int = 20

    # --- local server -----------------------------------------------------
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    log_level: str = "INFO"
    log_json: bool = True
    log_file: Path | None = None

    # --- optional single-user local development role ----------------------
    # Only used when the host has not injected an authenticated request.user.
    # Never read from client request bodies, options or headers.
    user_role: str | None = Field(
        default=None,
        validation_alias=AliasChoices("OKW_USER_ROLE"),
    )

    @field_validator("llm_base_url", "llm_model", "embedding_base_url", "embedding_model",
                     "rerank_base_url", "rerank_model", "rerank_provider", mode="before")
    @classmethod
    def _clean_text_fields(cls, value: Any) -> Any:
        return _clean_optional_text(value)

    @field_validator("user_role", mode="before")
    @classmethod
    def _clean_user_role(cls, value: Any) -> Any:
        cleaned = _clean_optional_text(value)
        return cleaned.lower() if isinstance(cleaned, str) else cleaned

    @field_validator("llm_model", "embedding_model", "rerank_model", mode="before")
    @classmethod
    def _reject_placeholder_models(cls, value: Any) -> Any:
        return _clean_model_name(value)

    @field_validator("llm_api_key", "embedding_api_key", "rerank_api_key", mode="before")
    @classmethod
    def _clean_secret_fields(cls, value: Any) -> Any:
        return _clean_secret(value)

    @model_validator(mode="before")
    @classmethod
    def _normalize_secret_inputs(cls, data: Any) -> Any:
        if isinstance(data, dict):
            for key in ("llm_api_key", "embedding_api_key", "rerank_api_key"):
                if key in data:
                    data[key] = _clean_secret(data[key])
            for key in ("OKW_LLM_API_KEY", "QA_LLM_API_KEY", "LLM_API_KEY", "OPENAI_API_KEY",
                        "OKW_EMBEDDING_API_KEY", "OKW_EMBED_API_KEY", "QA_EMBED_API_KEY",
                        "QA_EMBEDDING_API_KEY", "EMBEDDING_API_KEY",
                        "OKW_RERANK_API_KEY", "QA_RERANK_API_KEY", "RERANK_API_KEY"):
                if key in data:
                    data[key] = _clean_secret(data[key])
            for key in ("OKW_LLM_BASE_URL", "OKW_LLM_MODEL", "QA_LLM_BASE_URL", "QA_LLM_MODEL",
                        "LLM_BASE_URL", "LLM_MODEL", "OPENAI_BASE_URL", "OPENAI_MODEL",
                        "OKW_EMBEDDING_BASE_URL", "OKW_EMBEDDING_MODEL", "OKW_EMBED_BASE_URL",
                        "OKW_EMBED_MODEL", "QA_EMBED_BASE_URL", "QA_EMBEDDING_BASE_URL",
                        "QA_EMBED_MODEL", "QA_EMBEDDING_MODEL", "EMBEDDING_BASE_URL", "EMBEDDING_MODEL",
                        "OKW_RERANK_BASE_URL", "OKW_RERANK_MODEL", "OKW_RERANK_PROVIDER",
                        "QA_RERANK_BASE_URL", "QA_RERANK_MODEL", "QA_RERANK_PROVIDER",
                        "RERANK_BASE_URL", "RERANK_MODEL", "RERANK_PROVIDER"):
                if key in data and isinstance(data[key], str):
                    stripped = data[key].strip()
                    data[key] = stripped or None
            if isinstance(data.get("repo_root"), str):
                data["repo_root"] = Path(data["repo_root"]).expanduser()
        return data

    # --- derived paths ----------------------------------------------------
    @property
    def data_path(self) -> Path:
        path = Path(self.data_dir).expanduser()
        if not path.is_absolute():
            path = Path(self.repo_root).expanduser() / path
        return path.resolve()

    @property
    def wiki_path(self) -> Path:
        return self.data_path / "wiki"

    @property
    def sources_path(self) -> Path:
        return self.data_path / "sources"

    @property
    def indexes_path(self) -> Path:
        return self.data_path / "indexes"

    @property
    def sync_path(self) -> Path:
        return self.data_path / "sync"

    @property
    def manifests_path(self) -> Path:
        return self.data_path / "manifests"

    @property
    def catalog_path(self) -> Path:
        if self.catalog_file is not None:
            path = Path(self.catalog_file).expanduser()
            return path if path.is_absolute() else (Path(self.repo_root) / path)
        return self.data_path / "catalog" / "entities.yaml"

    @property
    def allowlist_path(self) -> Path | None:
        if self.allowlist_file is not None:
            path = Path(self.allowlist_file).expanduser()
            return path if path.is_absolute() else (Path(self.repo_root) / path)
        default = Path(self.repo_root).expanduser() / "config" / "source_allowlist.yaml"
        return default if default.exists() else None

    @property
    def versions_path(self) -> Path:
        return self.indexes_path / "versions"

    @property
    def active_pointer_path(self) -> Path:
        return self.indexes_path / "active.json"

    @property
    def sync_state_path(self) -> Path:
        return self.sync_path / "state.json"

    @property
    def imports_manifest_path(self) -> Path:
        return self.manifests_path / "imports.json"

    @property
    def cors_origin_list(self) -> list[str]:
        return [item.strip() for item in self.cors_origins.split(",") if item.strip()]

    # --- secrets accessors -------------------------------------------------
    @property
    def llm_api_key_value(self) -> str | None:
        return _clean_secret(self.llm_api_key)

    @property
    def embedding_api_key_value(self) -> str | None:
        return _clean_secret(self.embedding_api_key)

    @property
    def rerank_api_key_value(self) -> str | None:
        """Explicit rerank key; callers may fall back to the embedding key."""
        return _clean_secret(self.rerank_api_key)

    @property
    def effective_embedding_base_url(self) -> str | None:
        base = _clean_optional_text(self.embedding_base_url)
        if isinstance(base, str):
            return base
        return default_embedding_base_url(self.embedding_provider)

    @property
    def effective_rerank_base_url(self) -> str | None:
        base = _clean_optional_text(self.rerank_base_url)
        if isinstance(base, str):
            return base
        return default_rerank_base_url(self.rerank_provider)

    # --- validation --------------------------------------------------------
    def validate_llm(self, *, purpose: str = "LLM call") -> None:
        if self.llm_provider != "openai_compatible":
            raise ConfigurationError(
                f"Unsupported LLM provider {self.llm_provider!r} for {purpose}; "
                "configure an OpenAI-compatible endpoint (OKW_LLM_PROVIDER=openai_compatible).",
                stage="config",
            )
        missing: list[str] = []
        if not self.llm_base_url:
            missing.append("OKW_LLM_BASE_URL (or QA_LLM_BASE_URL / OPENAI_BASE_URL)")
        if not self.llm_model:
            missing.append("OKW_LLM_MODEL (or QA_LLM_MODEL / OPENAI_MODEL)")
        if missing:
            raise ConfigurationError(
                f"Missing required configuration for {purpose}: {'; '.join(missing)}. "
                "Set these environment variables in .env or the shell; see .env.example.",
                stage="config",
            )
        if not self.llm_api_key_value and self.llm_base_url and not _is_local_url(self.llm_base_url):
            raise ConfigurationError(
                f"Missing required credential for {purpose}: OKW_LLM_API_KEY "
                "(or QA_LLM_API_KEY / OPENAI_API_KEY). Never commit secrets.",
                stage="config",
            )

    def validate_embedding(self) -> None:
        provider = normalize_embedding_provider(self.embedding_provider)
        if provider == "local_hash":
            return
        if provider not in {"openai_compatible", "siliconflow"}:
            raise ConfigurationError(
                f"Unsupported embedding provider {self.embedding_provider!r}; use "
                "'local_hash' (offline fallback), 'openai_compatible' or 'siliconflow'.",
                stage="config",
            )
        base_url = self.effective_embedding_base_url
        missing: list[str] = []
        if not base_url:
            missing.append("OKW_EMBEDDING_BASE_URL (or QA_EMBED_BASE_URL / EMBEDDING_BASE_URL)")
        if not self.embedding_model:
            missing.append("OKW_EMBEDDING_MODEL (or QA_EMBED_MODEL / EMBEDDING_MODEL)")
        if missing:
            raise ConfigurationError(
                f"Missing required embedding configuration: {'; '.join(missing)}. "
                "Set these environment variables or use OKW_EMBEDDING_PROVIDER=local_hash.",
                stage="config",
            )
        if not self.embedding_api_key_value and base_url and not _is_local_url(base_url):
            raise ConfigurationError(
                "Missing required embedding credential: OKW_EMBEDDING_API_KEY "
                "(or QA_EMBED_API_KEY / EMBEDDING_API_KEY). Never commit secrets.",
                stage="config",
            )

    def validate_rerank(self) -> None:
        if not self.rerank_enabled:
            return
        provider = normalize_rerank_provider(self.rerank_provider)
        if provider != "siliconflow":
            raise ConfigurationError(
                f"Unsupported rerank provider {self.rerank_provider!r}; use 'siliconflow'.",
                stage="config",
            )
        base_url = self.effective_rerank_base_url
        missing: list[str] = []
        if not base_url:
            missing.append("OKW_RERANK_BASE_URL")
        if not self.rerank_model:
            missing.append("OKW_RERANK_MODEL (or QA_RERANK_MODEL)")
        if self.rerank_top_n is not None and int(self.rerank_top_n) <= 0:
            missing.append("OKW_RERANK_TOP_N must be a positive integer")
        if float(self.rerank_timeout) <= 0:
            missing.append("OKW_RERANK_TIMEOUT must be a positive number")
        if missing:
            raise ConfigurationError(
                f"Missing required rerank configuration: {'; '.join(missing)}. "
                "Set these environment variables or disable OKW_RERANK_ENABLED.",
                stage="config",
            )
        if not (self.rerank_api_key_value or self.embedding_api_key_value) and base_url and not _is_local_url(
            base_url
        ):
            raise ConfigurationError(
                "Missing required rerank credential: OKW_RERANK_API_KEY "
                "(or OKW_EMBEDDING_API_KEY / QA_RERANK_API_KEY). Never commit secrets.",
                stage="config",
            )
        if str(self.rerank_failure_mode or "").strip().lower() != "fail_closed":
            raise ConfigurationError(
                "Unsupported rerank failure mode "
                f"{self.rerank_failure_mode!r}; only 'fail_closed' is supported.",
                stage="config",
            )

    def llm_info(self) -> dict[str, Any]:
        return {
            "provider": self.llm_provider,
            "base_url": self.llm_base_url,
            "model": self.llm_model,
            "temperature": self.llm_temperature,
            "max_tokens": self.llm_max_tokens,
            "configured": bool(self.llm_base_url and self.llm_model),
        }

    def embedding_info(self) -> dict[str, Any]:
        provider = normalize_embedding_provider(self.embedding_provider)
        if provider == "local_hash":
            return {
                "provider": "local_hash",
                "model": self.embedding_model or "local-hash-v1",
                "dimension": self.embedding_dim,
                "offline_fallback": True,
                "note": (
                    "Deterministic offline hashing embedder used for local POC/tests. "
                    "Configure OKW_EMBEDDING_PROVIDER=openai_compatible for real embeddings."
                ),
            }
        return {
            "provider": provider,
            "base_url": self.effective_embedding_base_url,
            "model": self.embedding_model,
            "dimension": None,
            "offline_fallback": False,
        }

    def rerank_info(self) -> dict[str, Any]:
        """Non-secret description of rerank configuration for diagnostics."""
        return {
            "enabled": bool(self.rerank_enabled),
            "provider": normalize_rerank_provider(self.rerank_provider),
            "base_url": self.effective_rerank_base_url,
            "model": self.rerank_model,
            "top_n": self.rerank_top_n,
            "timeout_seconds": self.rerank_timeout,
            "return_documents": bool(self.rerank_return_documents),
            "failure_mode": str(self.rerank_failure_mode or "").strip().lower(),
            "api_key_configured": bool(self.rerank_api_key_value or self.embedding_api_key_value),
        }

    def config_warnings(self) -> list[str]:
        warnings: list[str] = []
        provider = (self.embedding_provider or "local_hash").strip().lower()
        if provider in {"local_hash", "local-hash", "hash", "local"}:
            warnings.append(
                "Embedding provider is the offline deterministic local_hash fallback; "
                "configure OKW_EMBEDDING_PROVIDER=openai_compatible for production retrieval quality."
            )
        if not (self.llm_base_url and self.llm_model):
            warnings.append(
                "LLM endpoint is not configured (OKW_LLM_BASE_URL / OKW_LLM_MODEL); "
                "question answering and LLM discovery will return a configuration error."
            )
        if not self.active_pointer_path.exists():
            warnings.append("No active index has been published yet; run 'sync' or 'rebuild'.")
        if self.user_role:
            warnings.append(
                "OKW_USER_ROLE is set: single-user local development fallback role "
                f"{self.user_role!r} is used when no authenticated request.user is present."
            )
        return warnings

    def redacted_dict(self) -> dict[str, Any]:
        data = self.model_dump(mode="json")
        for key in list(data):
            if "api_key" in key or "secret" in key or "token" in key or "password" in key:
                data[key] = "***" if data.get(key) else None
        return data
