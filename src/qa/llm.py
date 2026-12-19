"""Model client abstractions.

The default client talks to any OpenAI-compatible ``/chat/completions`` and
``/embeddings`` endpoint.  Tests inject deterministic in-memory clients; the
production path never fabricates model output.
"""

from __future__ import annotations

import json
import math
import re
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

from .config import ConfigurationError, ModelConfig, normalize_embedding_provider

_BEARER_RE = re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]+")


def redact_secret(text: str, secret: str | None) -> str:
    """Mask a configured secret and bearer tokens in error text."""
    result = str(text or "")
    if secret:
        result = result.replace(secret, "***")
    return _BEARER_RE.sub("Bearer ***", result)


class ModelCallError(RuntimeError):
    """Raised when a configured model/embedding endpoint fails."""


class ModelOutputError(RuntimeError):
    """Raised when model output cannot be parsed as the required structure."""


_TRUNCATED_FINISH_REASONS = {"length", "max_tokens", "max_output_tokens"}


def is_truncated_finish_reason(finish_reason: Any) -> bool:
    """True when the model stopped because it hit the output token limit."""
    return str(finish_reason or "").strip().lower() in _TRUNCATED_FINISH_REASONS


@dataclass
class GenerationResult:
    text: str
    provider: str
    model: str
    model_version: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    finish_reason: str | None = None
    latency_ms: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)


class GenerationClient(Protocol):
    @property
    def info(self) -> dict[str, Any]:
        ...

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = True,
    ) -> GenerationResult:
        ...


class EmbeddingClient(Protocol):
    @property
    def info(self) -> dict[str, Any]:
        ...

    def embed(self, texts: list[str]) -> list[list[float]]:
        ...


class OpenAICompatibleClient:
    """Minimal OpenAI-compatible chat completions client using urllib."""

    def __init__(self, config: ModelConfig, *, purpose: str = "generation") -> None:
        config.validate(purpose=purpose)
        self.config = config
        self.purpose = purpose

    @property
    def info(self) -> dict[str, Any]:
        return {
            "provider": self.config.provider,
            "model": self.config.model,
            "model_version": self.config.model_version,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "base_url": self.config.base_url,
        }

    def _endpoint(self, path: str) -> str:
        assert self.config.base_url
        return self.config.base_url.rstrip("/") + path

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = True,
    ) -> GenerationResult:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature if temperature is None else temperature,
            "max_tokens": self.config.max_tokens if max_tokens is None else max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        request = urllib.request.Request(
            self._endpoint("/chat/completions"), data=body, headers=headers, method="POST"
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_seconds) as response:
                raw = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:  # pragma: no cover - defensive
                detail = ""
            raise ModelCallError(
                f"Model endpoint returned HTTP {exc.code} for model {self.config.model!r}: {detail}"
            ) from exc
        except (urllib.error.URLError, socket.timeout, TimeoutError) as exc:
            raise ModelCallError(
                f"Model endpoint call failed for model {self.config.model!r}: {exc}"
            ) from exc
        except json.JSONDecodeError as exc:
            raise ModelCallError("Model endpoint returned invalid JSON") from exc
        latency_ms = (time.perf_counter() - started) * 1000
        try:
            choice = raw["choices"][0]
            content = choice["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ModelCallError("Model endpoint response is missing choices[0].message.content") from exc
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part) for part in content
            )
        if content is None:
            raise ModelCallError("Model returned empty content")
        return GenerationResult(
            text=str(content),
            provider=self.config.provider,
            model=self.config.model or "",
            model_version=self.config.model_version or str(raw.get("model") or self.config.model or ""),
            usage=raw.get("usage") or {},
            finish_reason=choice.get("finish_reason"),
            latency_ms=latency_ms,
            raw=raw,
        )


class OpenAICompatibleEmbeddingClient:
    """Minimal OpenAI-compatible embeddings client (also used by SiliconFlow)."""

    def __init__(self, config: ModelConfig) -> None:
        config.validate(purpose="embedding")
        self.config = config
        self.provider = normalize_embedding_provider(config.provider)
        base_url = config.effective_base_url
        if not base_url:
            raise ConfigurationError("Missing required embedding configuration: base URL")
        self.base_url = str(base_url).rstrip("/")
        self._dimension: int | None = None

    @property
    def info(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.config.model,
            "model_version": self.config.model_version,
            "base_url": self.base_url,
        }

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        payload = {"model": self.config.model, "input": texts}
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        request = urllib.request.Request(
            self.base_url + "/embeddings",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_seconds) as response:
                raw_bytes = response.read()
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:  # pragma: no cover
                detail = ""
            detail = redact_secret(detail, self.config.api_key)
            raise ModelCallError(
                f"Embedding endpoint returned HTTP {exc.code} for model {self.config.model!r}: {detail}"
            ) from exc
        except (urllib.error.URLError, socket.timeout, TimeoutError, OSError) as exc:
            raise ModelCallError(
                f"Embedding endpoint call failed: {redact_secret(str(exc), self.config.api_key)}"
            ) from exc
        try:
            raw = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ModelCallError("Embedding endpoint returned invalid JSON") from exc
        if not isinstance(raw, dict):
            raise ModelCallError("Embedding endpoint response must be a JSON object")
        returned_model = raw.get("model")
        if returned_model is not None:
            if not isinstance(returned_model, str) or returned_model != self.config.model:
                raise ModelCallError(
                    f"Embedding endpoint returned model {returned_model!r}, "
                    f"expected {self.config.model!r}"
                )
        elif self.provider == "siliconflow":
            raise ModelCallError("Embedding endpoint response is missing the model name")
        data = raw.get("data")
        if not isinstance(data, list):
            raise ModelCallError("Embedding endpoint response is missing data[]")
        if len(data) != len(texts):
            raise ModelCallError(
                f"Embedding endpoint returned {len(data)} vectors for {len(texts)} inputs"
            )
        by_index: dict[int, list[float]] = {}
        for item in data:
            if not isinstance(item, dict):
                raise ModelCallError("Embedding endpoint response data[] items must be objects")
            index = item.get("index")
            if isinstance(index, bool) or not isinstance(index, int):
                raise ModelCallError("Embedding endpoint response data[].index must be an integer")
            if index < 0 or index >= len(texts):
                raise ModelCallError(
                    f"Embedding endpoint response data[].index {index} is out of range"
                )
            if index in by_index:
                raise ModelCallError(
                    f"Embedding endpoint response has duplicate data[].index {index}"
                )
            embedding = item.get("embedding")
            if not isinstance(embedding, (list, tuple)) or not embedding:
                raise ModelCallError("Embedding endpoint response is missing data[].embedding")
            vector: list[float] = []
            for value in embedding:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ModelCallError("Embedding endpoint returned a non-numeric vector value")
                number = float(value)
                if not math.isfinite(number):
                    raise ModelCallError("Embedding endpoint returned a non-finite vector value")
                vector.append(number)
            by_index[index] = vector
        if set(by_index) != set(range(len(texts))):
            raise ModelCallError("Embedding endpoint response indices are incomplete")
        vectors = [by_index[idx] for idx in range(len(texts))]
        dim = len(vectors[0])
        for vector in vectors:
            if len(vector) != dim:
                raise ModelCallError(
                    f"Embedding endpoint returned inconsistent vector dimensions "
                    f"({len(vector)} vs {dim})"
                )
        if self._dimension is None:
            self._dimension = dim
        elif dim != self._dimension:
            raise ModelCallError(
                f"Embedding dimension changed from {self._dimension} to {dim}"
            )
        return vectors


def build_generation_client(config: ModelConfig) -> GenerationClient:
    """Create the configured production generation client."""
    if config.provider != "openai_compatible":
        raise ConfigurationError(f"Unsupported provider {config.provider!r}")
    return OpenAICompatibleClient(config)


def build_embedding_client(config: ModelConfig) -> EmbeddingClient:
    provider = normalize_embedding_provider(config.provider)
    if provider not in {"openai_compatible", "siliconflow"}:
        raise ConfigurationError(f"Unsupported embedding provider {config.provider!r}")
    return OpenAICompatibleEmbeddingClient(config)
