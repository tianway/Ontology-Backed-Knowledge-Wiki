"""QA、向量基线和评测运行的配置。

所有集成均通过环境变量（或由测试/调用方传入的显式映射）配置。不会硬编码
任何凭据。缺少必需配置时会抛出带可操作提示的 :class:`ConfigurationError`，
而不是静默回退到伪造模型。
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any, Mapping
from urllib.parse import urlparse

DEFAULT_LLM_MAX_TOKENS = 8192
DEFAULT_PROMPT_VERSION = "qa-wiki-v1"
DEFAULT_BASELINE_PROMPT_VERSION = "qa-vector-v1"
SILICONFLOW_DEFAULT_BASE_URL = "https://api.siliconflow.cn/v1"
DEFAULT_RERANK_PROVIDER = "siliconflow"
SUPPORTED_RERANK_FAILURE_MODES = ("fail_closed",)

_EMBEDDING_KEY_ALIASES = (
    "QA_EMBED_API_KEY",
    "QA_EMBEDDING_API_KEY",
    "OKW_EMBEDDING_API_KEY",
    "OKW_EMBED_API_KEY",
    "EMBEDDING_API_KEY",
)


def normalize_embedding_provider(provider: Any) -> str:
    text = str(provider or "openai_compatible").strip().lower()
    if text in {"siliconflow", "silicon_flow", "silicon-flow"}:
        return "siliconflow"
    if text in {"openai_compatible", "openai-compatible"}:
        return "openai_compatible"
    return text


def normalize_rerank_provider(provider: Any) -> str:
    text = str(provider or DEFAULT_RERANK_PROVIDER).strip().lower()
    if text in {"siliconflow", "silicon_flow", "silicon-flow"}:
        return "siliconflow"
    return text


def is_remote_embedding_provider(provider: Any) -> bool:
    return normalize_embedding_provider(provider) in {"openai_compatible", "siliconflow"}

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
    """必需运行时配置缺失或无效时抛出。"""


def is_placeholder_config_value(value: Any) -> bool:
    """对于 .env.example 中自带的明显模板/占位值返回 True。"""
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
        raise ConfigurationError(f"{names[0]} 必须是数字，实际为 {raw!r}") from exc


def _get_int(env: Mapping[str, str], *names: str, default: int) -> int:
    raw = _get(env, *names)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{names[0]} 必须是整数，实际为 {raw!r}") from exc


def _get_optional_positive_int(env: Mapping[str, str], *names: str) -> int | None:
    raw = _get(env, *names)
    if raw is None:
        return None
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{names[0]} 必须是正整数，实际为 {raw!r}") from exc
    if value <= 0:
        raise ConfigurationError(f"{names[0]} 必须是正整数，实际为 {raw!r}")
    return value


_REASONING_EFFORT_LEVELS = {
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
    "ultra",
}


def _normalize_reasoning_effort(raw: str | None) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip().lower()
    if not text:
        return None
    if text not in _REASONING_EFFORT_LEVELS:
        allowed = "/".join(sorted(_REASONING_EFFORT_LEVELS))
        raise ConfigurationError(
            f"推理强度必须是以下值之一（{allowed}），实际为 {raw!r}"
        )
    return text


def _get_bool(env: Mapping[str, str], *names: str, default: bool) -> bool:
    raw = _get(env, *names)
    if raw is None:
        return default
    text = str(raw).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    raise ConfigurationError(f"{names[0]} 必须是布尔值（true/false），实际为 {raw!r}")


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
    max_tokens: int = DEFAULT_LLM_MAX_TOKENS
    reasoning_effort: str | None = None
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
                "REASONING_EFFORT": (
                    "QA_LLM_REASONING_EFFORT",
                    "OKW_LLM_REASONING_EFFORT",
                    "LLM_REASONING_EFFORT",
                    "QA_LLM_EFFORT",
                    "OKW_LLM_EFFORT",
                    "LLM_EFFORT",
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
            # 模板 .env 文件会保留 QA_* 占位值，而真正的共享配置位于
            # OKW_* 变量中。如果 QA 模型值只是占位符，则忽略整块 QA_* 配置，
            # 以便改用 OKW_* / 共享变量。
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
        base_url = _get(env, *names("BASE_URL"))
        if prefix == "QA_EMBED_":
            provider = normalize_embedding_provider(provider)
            if provider == "siliconflow" and not base_url:
                base_url = SILICONFLOW_DEFAULT_BASE_URL
        reasoning_effort = None
        if prefix != "QA_EMBED_":
            reasoning_effort = _normalize_reasoning_effort(
                _get(env, *names("REASONING_EFFORT"))
            )
        return cls(
            provider=provider,
            base_url=base_url,
            api_key=_get(env, *names("API_KEY")),
            model=_get(env, *names("MODEL")),
            model_version=_get(env, *names("MODEL_VERSION")),
            temperature=_get_float(env, *names("TEMPERATURE"), default=0.0),
            max_tokens=_get_int(env, *names("MAX_TOKENS"), default=DEFAULT_LLM_MAX_TOKENS),
            reasoning_effort=reasoning_effort,
            timeout_seconds=_get_float(env, *names("TIMEOUT_SECONDS"), *names("TIMEOUT"), default=60.0),
        )

    @property
    def effective_base_url(self) -> str | None:
        if self.base_url:
            return self.base_url
        if normalize_embedding_provider(self.provider) == "siliconflow":
            return SILICONFLOW_DEFAULT_BASE_URL
        return None

    def validate(self, *, purpose: str = "generation") -> None:
        missing: list[str] = []
        prefix = "QA_EMBED_" if purpose == "embedding" else "QA_LLM_"
        if purpose == "embedding":
            provider = normalize_embedding_provider(self.provider)
            if provider not in {"openai_compatible", "siliconflow"}:
                raise ConfigurationError(
                    f"不支持的嵌入提供方 {self.provider!r}；"
                    "请配置 OpenAI 兼容或 SiliconFlow 端点，或注入自定义客户端。"
                )
            base_url = self.effective_base_url
        else:
            if self.provider != "openai_compatible":
                raise ConfigurationError(
                    f"{purpose} 用途不支持模型提供方 {self.provider!r}；"
                    "请配置 OpenAI 兼容端点，或注入自定义客户端。"
                )
            base_url = self.base_url
        if not base_url:
            missing.append(f"{prefix}BASE_URL")
        if not self.model:
            missing.append(f"{prefix}MODEL")
        if not self.api_key and (not base_url or not _is_local_url(base_url)):
            missing.append(f"{prefix}API_KEY")
        if missing:
            raise ConfigurationError(
                f"缺少必需的 {purpose} 配置：{', '.join(missing)}。"
                "请设置这些环境变量（见 .env.example）。"
            )

    def describe(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "base_url": self.base_url,
            "model": self.model,
            "model_version": self.model_version,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "reasoning_effort": self.reasoning_effort,
        }


@dataclass
class RerankConfig:
    """可选的检索重排阶段配置（默认禁用）。

    凭据永远不会包含在 :meth:`describe` 或 ``repr`` 中。失败策略为
    fail-closed：启用重排后，如果重排器调用失败，检索会返回安全错误，
    而不是静默回退到未重排的顺序。
    """

    enabled: bool = False
    provider: str = DEFAULT_RERANK_PROVIDER
    base_url: str | None = None
    api_key: str | None = field(default=None, repr=False)
    model: str | None = None
    top_n: int | None = None
    timeout_seconds: float = 60.0
    return_documents: bool = True
    failure_mode: str = "fail_closed"

    @property
    def effective_base_url(self) -> str | None:
        if self.base_url:
            return self.base_url
        if normalize_rerank_provider(self.provider) == "siliconflow":
            return SILICONFLOW_DEFAULT_BASE_URL
        return None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "RerankConfig":
        env = os.environ if env is None else env
        provider = normalize_rerank_provider(
            _get(env, "QA_RERANK_PROVIDER", "OKW_RERANK_PROVIDER", "RERANK_PROVIDER")
        )
        base_url = _get(env, "QA_RERANK_BASE_URL", "OKW_RERANK_BASE_URL", "RERANK_BASE_URL")
        if provider == "siliconflow" and not base_url:
            base_url = SILICONFLOW_DEFAULT_BASE_URL
        api_key = _get(
            env,
            "QA_RERANK_API_KEY",
            "OKW_RERANK_API_KEY",
            "RERANK_API_KEY",
            *_EMBEDDING_KEY_ALIASES,
        )
        timeout = _get_float(
            env,
            "QA_RERANK_TIMEOUT_SECONDS",
            "QA_RERANK_TIMEOUT",
            "OKW_RERANK_TIMEOUT",
            "OKW_RERANK_TIMEOUT_SECONDS",
            "RERANK_TIMEOUT",
            "RERANK_TIMEOUT_SECONDS",
            default=60.0,
        )
        return cls(
            enabled=_get_bool(
                env, "QA_RERANK_ENABLED", "OKW_RERANK_ENABLED", "RERANK_ENABLED", default=False
            ),
            provider=provider,
            base_url=base_url,
            api_key=api_key,
            model=_get(env, "QA_RERANK_MODEL", "OKW_RERANK_MODEL", "RERANK_MODEL"),
            top_n=_get_optional_positive_int(
                env, "QA_RERANK_TOP_N", "OKW_RERANK_TOP_N", "RERANK_TOP_N"
            ),
            timeout_seconds=timeout,
            return_documents=_get_bool(
                env,
                "QA_RERANK_RETURN_DOCUMENTS",
                "OKW_RERANK_RETURN_DOCUMENTS",
                "RERANK_RETURN_DOCUMENTS",
                default=True,
            ),
            failure_mode=str(
                _get(
                    env,
                    "QA_RERANK_FAILURE_MODE",
                    "OKW_RERANK_FAILURE_MODE",
                    "RERANK_FAILURE_MODE",
                    default="fail_closed",
                )
            ).strip().lower(),
        )

    @classmethod
    def from_settings(cls, settings: Any) -> "RerankConfig":
        """根据后端 ``Settings`` 构建（环境变量别名已解析）。"""
        enabled = bool(getattr(settings, "rerank_enabled", False))
        provider = normalize_rerank_provider(getattr(settings, "rerank_provider", None))
        base_url = getattr(settings, "rerank_base_url", None)
        if provider == "siliconflow" and not base_url:
            base_url = SILICONFLOW_DEFAULT_BASE_URL
        api_key = getattr(settings, "rerank_api_key_value", None) or getattr(
            settings, "embedding_api_key_value", None
        )
        failure_mode = str(getattr(settings, "rerank_failure_mode", "fail_closed") or "").strip().lower()
        return cls(
            enabled=enabled,
            provider=provider,
            base_url=base_url,
            api_key=api_key,
            model=getattr(settings, "rerank_model", None),
            top_n=getattr(settings, "rerank_top_n", None),
            timeout_seconds=float(getattr(settings, "rerank_timeout", 60.0) or 60.0),
            return_documents=bool(getattr(settings, "rerank_return_documents", True)),
            failure_mode=failure_mode or "fail_closed",
        )

    def validate(self) -> None:
        if not self.enabled:
            return
        provider = normalize_rerank_provider(self.provider)
        if provider != "siliconflow":
            raise ConfigurationError(
                f"不支持的重排提供方 {self.provider!r}；请使用 'siliconflow'。"
            )
        base_url = self.effective_base_url
        missing: list[str] = []
        if not base_url:
            missing.append("QA_RERANK_BASE_URL（或 OKW_RERANK_BASE_URL）")
        if not self.model:
            missing.append("QA_RERANK_MODEL（或 OKW_RERANK_MODEL）")
        if self.top_n is not None and int(self.top_n) <= 0:
            missing.append("QA_RERANK_TOP_N 必须是正整数")
        if float(self.timeout_seconds) <= 0:
            missing.append("QA_RERANK_TIMEOUT_SECONDS 必须是正数")
        if not self.api_key and base_url and not _is_local_url(base_url):
            missing.append(
                "QA_RERANK_API_KEY（或 OKW_RERANK_API_KEY / OKW_EMBEDDING_API_KEY）"
            )
        if missing:
            raise ConfigurationError(
                f"缺少必需的重排配置：{', '.join(missing)}。"
                "请设置这些环境变量，或关闭 QA_RERANK_ENABLED/OKW_RERANK_ENABLED。"
            )
        if str(self.failure_mode or "").strip().lower() not in SUPPORTED_RERANK_FAILURE_MODES:
            raise ConfigurationError(
                f"不支持的重排失败模式 {self.failure_mode!r}；"
                "目前仅支持 'fail_closed'。"
            )

    def describe(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "provider": normalize_rerank_provider(self.provider),
            "base_url": self.effective_base_url,
            "model": self.model,
            "top_n": self.top_n,
            "timeout_seconds": self.timeout_seconds,
            "return_documents": bool(self.return_documents),
            "failure_mode": str(self.failure_mode or "").strip().lower(),
            "api_key_configured": bool(self.api_key),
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
    rerank: RerankConfig = field(default_factory=RerankConfig)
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
            rerank=RerankConfig.from_env(env),
            prompt_version=_get(env, "QA_PROMPT_VERSION", default=DEFAULT_PROMPT_VERSION)
            or DEFAULT_PROMPT_VERSION,
            baseline_prompt_version=_get(
                env, "QA_BASELINE_PROMPT_VERSION", default=DEFAULT_BASELINE_PROMPT_VERSION
            )
            or DEFAULT_BASELINE_PROMPT_VERSION,
        )
