"""模型客户端抽象。

默认客户端与任何兼容 OpenAI 的 ``/chat/completions`` 和 ``/embeddings``
端点通信。测试会注入确定性的内存客户端；生产路径绝不编造模型输出。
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
    """在错误文本中遮蔽已配置的密钥和 bearer 令牌。"""
    result = str(text or "")
    if secret:
        result = result.replace(secret, "***")
    return _BEARER_RE.sub("Bearer ***", result)


class ModelCallError(RuntimeError):
    """当已配置的模型/嵌入端点失败时抛出。"""


class ModelOutputError(RuntimeError):
    """当模型输出无法解析为所需结构时抛出。"""


_TRUNCATED_FINISH_REASONS = {"length", "max_tokens", "max_output_tokens"}


def is_truncated_finish_reason(finish_reason: Any) -> bool:
    """当模型因达到输出 token 上限而停止时返回 True。"""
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
    """使用 urllib 的最小 OpenAI 兼容 chat completions 客户端。"""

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
            "reasoning_effort": self.config.reasoning_effort,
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
        if self.config.reasoning_effort:
            # Magpie / OpenAI 兼容端点使用 reasoning.effort 控制推理强度；
            # DeepSeek 模型支持 low/high/max，正式评测默认 low 以提升速度。
            payload["reasoning"] = {"effort": self.config.reasoning_effort}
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
            except Exception:  # pragma: no cover - 防御性处理 - 防御性处理
                detail = ""
            raise ModelCallError(
                f"模型端点返回 HTTP {exc.code}，模型为 {self.config.model!r}：{detail}"
            ) from exc
        except (urllib.error.URLError, socket.timeout, TimeoutError) as exc:
            raise ModelCallError(
                f"模型 {self.config.model!r} 的模型端点调用失败：{exc}"
            ) from exc
        except json.JSONDecodeError as exc:
            raise ModelCallError("模型端点返回了无效的 JSON") from exc
        latency_ms = (time.perf_counter() - started) * 1000
        try:
            choice = raw["choices"][0]
            content = choice["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ModelCallError("模型端点响应缺少 choices[0].message.content") from exc
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part) for part in content
            )
        if content is None:
            raise ModelCallError("模型返回了空内容")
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
    """最小 OpenAI 兼容嵌入客户端（SiliconFlow 亦使用）。"""

    def __init__(self, config: ModelConfig) -> None:
        config.validate(purpose="embedding")
        self.config = config
        self.provider = normalize_embedding_provider(config.provider)
        base_url = config.effective_base_url
        if not base_url:
            raise ConfigurationError("缺少必需的嵌入配置：base URL")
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
            except Exception:  # pragma: no cover - 防御性处理
                detail = ""
            detail = redact_secret(detail, self.config.api_key)
            raise ModelCallError(
                f"嵌入端点返回 HTTP {exc.code}，模型为 {self.config.model!r}：{detail}"
            ) from exc
        except (urllib.error.URLError, socket.timeout, TimeoutError, OSError) as exc:
            raise ModelCallError(
                f"嵌入端点调用失败：{redact_secret(str(exc), self.config.api_key)}"
            ) from exc
        try:
            raw = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ModelCallError("嵌入端点返回了无效的 JSON") from exc
        if not isinstance(raw, dict):
            raise ModelCallError("嵌入端点响应必须是 JSON 对象")
        returned_model = raw.get("model")
        if returned_model is not None:
            if not isinstance(returned_model, str) or returned_model != self.config.model:
                raise ModelCallError(
                    f"嵌入端点返回的模型为 {returned_model!r}，"
                    f"期望为 {self.config.model!r}"
                )
        elif self.provider == "siliconflow":
            raise ModelCallError("嵌入端点响应缺少模型名称")
        data = raw.get("data")
        if not isinstance(data, list):
            raise ModelCallError("嵌入端点响应缺少 data[]")
        if len(data) != len(texts):
            raise ModelCallError(
                f"嵌入端点针对 {len(texts)} 个输入返回了 {len(data)} 个向量"
            )
        by_index: dict[int, list[float]] = {}
        for item in data:
            if not isinstance(item, dict):
                raise ModelCallError("嵌入端点响应 data[] 的条目必须是对象")
            index = item.get("index")
            if isinstance(index, bool) or not isinstance(index, int):
                raise ModelCallError("嵌入端点响应 data[].index 必须是整数")
            if index < 0 or index >= len(texts):
                raise ModelCallError(
                    f"嵌入端点响应 data[].index {index} 超出范围"
                )
            if index in by_index:
                raise ModelCallError(
                    f"嵌入端点响应中存在重复的 data[].index {index}"
                )
            embedding = item.get("embedding")
            if not isinstance(embedding, (list, tuple)) or not embedding:
                raise ModelCallError("嵌入端点响应缺少 data[].embedding")
            vector: list[float] = []
            for value in embedding:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ModelCallError("嵌入端点返回了非数值的向量值")
                number = float(value)
                if not math.isfinite(number):
                    raise ModelCallError("嵌入端点返回了非有限的向量值")
                vector.append(number)
            by_index[index] = vector
        if set(by_index) != set(range(len(texts))):
            raise ModelCallError("嵌入端点响应的索引不完整")
        vectors = [by_index[idx] for idx in range(len(texts))]
        dim = len(vectors[0])
        for vector in vectors:
            if len(vector) != dim:
                raise ModelCallError(
                    f"嵌入端点返回的向量维度不一致"
                    f"（{len(vector)} 与 {dim}）"
                )
        if self._dimension is None:
            self._dimension = dim
        elif dim != self._dimension:
            raise ModelCallError(
                f"嵌入维度从 {self._dimension} 变为 {dim}"
            )
        return vectors


def build_generation_client(config: ModelConfig) -> GenerationClient:
    """创建已配置的生产生成客户端。"""
    if config.provider != "openai_compatible":
        raise ConfigurationError(f"不受支持的供应商 {config.provider!r}")
    return OpenAICompatibleClient(config)


def build_embedding_client(config: ModelConfig) -> EmbeddingClient:
    provider = normalize_embedding_provider(config.provider)
    if provider not in {"openai_compatible", "siliconflow"}:
        raise ConfigurationError(f"不受支持的嵌入供应商 {config.provider!r}")
    return OpenAICompatibleEmbeddingClient(config)
