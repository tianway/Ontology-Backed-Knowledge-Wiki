"""Model client abstractions.

The default client talks to any OpenAI-compatible ``/chat/completions`` and
``/embeddings`` endpoint.  Tests inject deterministic in-memory clients; the
production path never fabricates model output.
"""

from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

from .config import ConfigurationError, ModelConfig


class ModelCallError(RuntimeError):
    """Raised when a configured model/embedding endpoint fails."""


class ModelOutputError(RuntimeError):
    """Raised when model output cannot be parsed as the required structure."""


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
    """Minimal OpenAI-compatible embeddings client."""

    def __init__(self, config: ModelConfig) -> None:
        config.validate(purpose="embedding")
        self.config = config

    @property
    def info(self) -> dict[str, Any]:
        return {
            "provider": self.config.provider,
            "model": self.config.model,
            "model_version": self.config.model_version,
            "base_url": self.config.base_url,
        }

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        payload = {"model": self.config.model, "input": texts}
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        request = urllib.request.Request(
            self.config.base_url.rstrip("/") + "/embeddings",  # type: ignore[union-attr]
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_seconds) as response:
                raw = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:  # pragma: no cover
                detail = ""
            raise ModelCallError(
                f"Embedding endpoint returned HTTP {exc.code} for model {self.config.model!r}: {detail}"
            ) from exc
        except (urllib.error.URLError, socket.timeout, TimeoutError, json.JSONDecodeError) as exc:
            raise ModelCallError(f"Embedding endpoint call failed: {exc}") from exc
        try:
            data = sorted(raw["data"], key=lambda item: item.get("index", 0))
            return [list(map(float, item["embedding"])) for item in data]
        except (KeyError, TypeError) as exc:
            raise ModelCallError("Embedding endpoint response is missing data[].embedding") from exc


def build_generation_client(config: ModelConfig) -> GenerationClient:
    """Create the configured production generation client."""
    if config.provider != "openai_compatible":
        raise ConfigurationError(f"Unsupported provider {config.provider!r}")
    return OpenAICompatibleClient(config)


def build_embedding_client(config: ModelConfig) -> EmbeddingClient:
    if config.provider != "openai_compatible":
        raise ConfigurationError(f"Unsupported embedding provider {config.provider!r}")
    return OpenAICompatibleEmbeddingClient(config)
