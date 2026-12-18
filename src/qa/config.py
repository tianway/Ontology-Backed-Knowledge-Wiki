"""Configuration for QA, vector baseline and evaluation runs.

All integrations are configured through environment variables (or an explicit
mapping passed by tests/callers).  No credentials are hard-coded.  Missing
required configuration raises :class:`ConfigurationError` with an actionable
message instead of silently falling back to a fake model.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any, Mapping
from urllib.parse import urlparse

DEFAULT_PROMPT_VERSION = "qa-wiki-v1"
DEFAULT_BASELINE_PROMPT_VERSION = "qa-vector-v1"

_PLACEHOLDER_CONFIG_RE = re.compile(
    r"^(?:"
    r"your(?:[\s_-].*)?|"
    r"replace[\s_-]?me|"
    r"change[\s_-]?me|"
    r"placeholder(?:[\s_-].*)?|"
    r"example[\s_-](?:model|key|id|url|endpoint).*|"
    r"todo|tbd|n/?a|none|null|"
    r"<[^>]+>|"
    r"\$\{[^}]+\}|"
    r"\{\{[^}]+\}\}"
    r")$",
    re.IGNORECASE,
)


class ConfigurationError(RuntimeError):
    """Raised when required runtime configuration is missing or invalid."""


def is_placeholder_config_value(value: Any) -> bool:
    """True for obvious template/placeholder values shipped in .env.example."""
    if value is None:
        return False
    text = str(value).strip()
    if not text:
        return True
    return bool(_PLACEHOLDER_CONFIG_RE.match(text))


def _get(
    env: Mapping[str, str],
    *names: str,
    default: str | None = None,
    skip_placeholders: bool = True,
) -> str | None:
    for name in names:
        value = env.get(name)
        if value is None or str(value).strip() == "":
            continue
        text = str(value).strip()
        if skip_placeholders and is_placeholder_config_value(text):
            continue
        return text
    return default


def _get_float(env: Mapping[str, str], *names: str, default: float) -> float:
    raw = _get(env, *names)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{names[0]} must be a number, got {raw!r}") from exc


def _get_int(env: Mapping[str, str], *names: str, default: int) -> int:
    raw = _get(env, *names)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{names[0]} must be an integer, got {raw!r}") from exc


def _is_local_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1", "host.docker.internal"}


@dataclass
class ModelConfig:
    provider: str = "openai_compatible"
    base_url: str | None = None
    api_key: str | None = None
    model: str | None = None
    model_version: str | None = None
    temperature: float = 0.0
    max_tokens: int = 2048
    timeout_seconds: float = 60.0
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        prefix: str = "QA_LLM_",
        fallback_prefixes: tuple[str, ...] = ("LLM_", "OPENAI_"),
    ) -> "ModelConfig":
        env = os.environ if env is None else env
        if prefix == "QA_EMBED_":
            aliases: dict[str, tuple[str, ...]] = {
                "PROVIDER": (
                    "QA_EMBED_PROVIDER",
                    "QA_EMBEDDING_PROVIDER",
                    "OKW_EMBEDDING_PROVIDER",
                    "OKW_EMBED_PROVIDER",
                    "EMBEDDING_PROVIDER",
                ),
                "BASE_URL": (
                    "QA_EMBED_BASE_URL",
                    "QA_EMBEDDING_BASE_URL",
                    "OKW_EMBEDDING_BASE_URL",
                    "OKW_EMBED_BASE_URL",
                    "EMBEDDING_BASE_URL",
                ),
                "API_KEY": (
                    "QA_EMBED_API_KEY",
                    "QA_EMBEDDING_API_KEY",
                    "OKW_EMBEDDING_API_KEY",
                    "OKW_EMBED_API_KEY",
                    "EMBEDDING_API_KEY",
                ),
                "MODEL": (
                    "QA_EMBED_MODEL",
                    "QA_EMBEDDING_MODEL",
                    "OKW_EMBEDDING_MODEL",
                    "OKW_EMBED_MODEL",
                    "EMBEDDING_MODEL",
                ),
                "MODEL_VERSION": (
                    "QA_EMBED_MODEL_VERSION",
                    "QA_EMBEDDING_MODEL_VERSION",
                    "OKW_EMBEDDING_MODEL_VERSION",
                    "EMBEDDING_MODEL_VERSION",
                ),
                "TEMPERATURE": (
                    "QA_EMBED_TEMPERATURE",
                    "QA_EMBEDDING_TEMPERATURE",
                ),
                "MAX_TOKENS": (
                    "QA_EMBED_MAX_TOKENS",
                    "QA_EMBEDDING_MAX_TOKENS",
                ),
                "TIMEOUT": (
                    "QA_EMBED_TIMEOUT",
                    "QA_EMBEDDING_TIMEOUT",
                    "OKW_EMBEDDING_TIMEOUT",
                    "OKW_EMBED_TIMEOUT",
                    "EMBEDDING_TIMEOUT",
                ),
                "TIMEOUT_SECONDS": (
                    "QA_EMBED_TIMEOUT_SECONDS",
                    "QA_EMBEDDING_TIMEOUT_SECONDS",
                ),
            }
            names = lambda key: aliases[key]  # noqa: E731
        else:
            aliases = {
                "PROVIDER": (
                    "QA_LLM_PROVIDER",
                    "OKW_LLM_PROVIDER",
                    "LLM_PROVIDER",
                ),
                "BASE_URL": (
                    "QA_LLM_BASE_URL",
                    "OKW_LLM_BASE_URL",
                    "LLM_BASE_URL",
                    "OPENAI_BASE_URL",
                ),
                "API_KEY": (
                    "QA_LLM_API_KEY",
                    "OKW_LLM_API_KEY",
                    "LLM_API_KEY",
                    "OPENAI_API_KEY",
                ),
                "MODEL": (
                    "QA_LLM_MODEL",
                    "OKW_LLM_MODEL",
                    "LLM_MODEL",
                    "OPENAI_MODEL",
                ),
                "MODEL_VERSION": (
                    "QA_LLM_MODEL_VERSION",
                    "OKW_LLM_MODEL_VERSION",
                    "LLM_MODEL_VERSION",
                ),
                "TEMPERATURE": (
                    "QA_LLM_TEMPERATURE",
                    "OKW_LLM_TEMPERATURE",
                    "LLM_TEMPERATURE",
                ),
                "MAX_TOKENS": (
                    "QA_LLM_MAX_TOKENS",
                    "OKW_LLM_MAX_TOKENS",
                    "LLM_MAX_TOKENS",
                ),
                "TIMEOUT": (
                    "QA_LLM_TIMEOUT",
                    "QA_LLM_TIMEOUT_SECONDS",
                    "OKW_LLM_TIMEOUT",
                    "LLM_TIMEOUT",
                    "LLM_TIMEOUT_SECONDS",
                ),
                "TIMEOUT_SECONDS": (
                    "QA_LLM_TIMEOUT_SECONDS",
                    "OKW_LLM_TIMEOUT",
                    "LLM_TIMEOUT_SECONDS",
                ),
            }
            names = lambda key: aliases[key]  # noqa: E731
        if prefix.startswith("QA_"):
            # Template .env files keep QA_* placeholder values while real
            # shared configuration lives in OKW_* variables.  If the QA model
            # value is only a placeholder, ignore the whole QA_* block so the
            # OKW_* / shared variables are used instead.
            qa_model_names = [
                name for name in aliases["MODEL"] if name.startswith("QA_")
            ]
            raw_qa_models = [
                str(env.get(name)).strip()
                for name in qa_model_names
                if env.get(name) is not None and str(env.get(name)).strip() != ""
            ]
            if raw_qa_models and all(
                is_placeholder_config_value(value) for value in raw_qa_models
            ):
                aliases = {
                    key: [name for name in values if not name.startswith("QA_")]
                    for key, values in aliases.items()
                }
        provider = _get(env, *names("PROVIDER"), default="openai_compatible") or "openai_compatible"
        return cls(
            provider=provider,
            base_url=_get(env, *names("BASE_URL")),
            api_key=_get(env, *names("API_KEY")),
            model=_get(env, *names("MODEL")),
            model_version=_get(env, *names("MODEL_VERSION")),
            temperature=_get_float(env, *names("TEMPERATURE"), default=0.0),
            max_tokens=_get_int(env, *names("MAX_TOKENS"), default=2048),
            timeout_seconds=_get_float(env, *names("TIMEOUT_SECONDS"), *names("TIMEOUT"), default=60.0),
        )

    def validate(self, *, purpose: str = "generation") -> None:
        missing: list[str] = []
        prefix = "QA_EMBED_" if purpose == "embedding" else "QA_LLM_"
        if self.provider != "openai_compatible":
            raise ConfigurationError(
                f"Unsupported model provider {self.provider!r} for {purpose}; "
                "configure an OpenAI-compatible endpoint or inject a custom client."
            )
        if not self.base_url:
            missing.append(f"{prefix}BASE_URL")
        if not self.model:
            missing.append(f"{prefix}MODEL")
        if not self.api_key and (not self.base_url or not _is_local_url(self.base_url)):
            missing.append(f"{prefix}API_KEY")
        if missing:
            raise ConfigurationError(
                f"Missing required {purpose} configuration: {', '.join(missing)}. "
                "Set these environment variables (see .env.example)."
            )

    def describe(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "base_url": self.base_url,
            "model": self.model,
            "model_version": self.model_version,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }


@dataclass
class RetrievalConfig:
    top_k: int = 8
    concept_top_k: int = 3
    graph_hops: int = 2
    wiki_score_threshold: float = 0.0
    min_evidence: int = 1
    graph_fallback_min_facts: int = 1
    baseline_chunk_size: int = 800
    baseline_chunk_overlap: int = 100
    baseline_top_k: int = 8

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "RetrievalConfig":
        env = os.environ if env is None else env
        return cls(
            top_k=_get_int(env, "QA_RETRIEVAL_TOP_K", default=8),
            concept_top_k=_get_int(env, "QA_CONCEPT_TOP_K", default=3),
            graph_hops=_get_int(env, "QA_GRAPH_HOPS", default=2),
            wiki_score_threshold=_get_float(env, "QA_WIKI_SCORE_THRESHOLD", default=0.0),
            min_evidence=_get_int(env, "QA_MIN_EVIDENCE", default=1),
            graph_fallback_min_facts=_get_int(env, "QA_GRAPH_MIN_FACTS", default=1),
            baseline_chunk_size=_get_int(env, "QA_BASELINE_CHUNK_SIZE", default=800),
            baseline_chunk_overlap=_get_int(env, "QA_BASELINE_CHUNK_OVERLAP", default=100),
            baseline_top_k=_get_int(env, "QA_BASELINE_TOP_K", default=8),
        )

    def describe(self) -> dict[str, Any]:
        return {
            "top_k": self.top_k,
            "concept_top_k": self.concept_top_k,
            "graph_hops": self.graph_hops,
            "wiki_score_threshold": self.wiki_score_threshold,
            "min_evidence": self.min_evidence,
            "graph_fallback_min_facts": self.graph_fallback_min_facts,
            "baseline_chunk_size": self.baseline_chunk_size,
            "baseline_chunk_overlap": self.baseline_chunk_overlap,
            "baseline_top_k": self.baseline_top_k,
        }


@dataclass
class QAConfig:
    llm: ModelConfig = field(default_factory=ModelConfig)
    embedding: ModelConfig = field(default_factory=ModelConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    prompt_version: str = DEFAULT_PROMPT_VERSION
    baseline_prompt_version: str = DEFAULT_BASELINE_PROMPT_VERSION

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "QAConfig":
        env = os.environ if env is None else env
        embedding = ModelConfig.from_env(
            env, prefix="QA_EMBED_", fallback_prefixes=("EMBEDDING_",)
        )
        return cls(
            llm=ModelConfig.from_env(env, prefix="QA_LLM_"),
            embedding=embedding,
            retrieval=RetrievalConfig.from_env(env),
            prompt_version=_get(env, "QA_PROMPT_VERSION", default=DEFAULT_PROMPT_VERSION)
            or DEFAULT_PROMPT_VERSION,
            baseline_prompt_version=_get(
                env, "QA_BASELINE_PROMPT_VERSION", default=DEFAULT_BASELINE_PROMPT_VERSION
            )
            or DEFAULT_BASELINE_PROMPT_VERSION,
        )
