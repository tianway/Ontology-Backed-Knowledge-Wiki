"""用于发现与可选 LLM 步骤的最小 OpenAI 兼容对话客户端。

代码中不存储任何凭据；端点/模型/密钥来自
:class:`backend.config.Settings`。错误信息从不包含 API 密钥。
"""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from typing import Any

from .config import Settings
from .errors import BackendError


class LLMClientError(BackendError):
    code = "LLM_CALL_FAILED"
    http_status = 502


class OpenAICompatibleChatClient:
    def __init__(self, settings: Settings) -> None:
        settings.validate_llm(purpose="LLM 生成")
        self.settings = settings
        self.base_url = str(settings.llm_base_url).rstrip("/")
        self.model = str(settings.llm_model)
        self.api_key = settings.llm_api_key_value
        self.temperature = float(settings.llm_temperature)
        self.max_tokens = int(settings.llm_max_tokens)
        self.timeout = float(settings.llm_timeout)

    @property
    def info(self) -> dict[str, Any]:
        return {
            "provider": self.settings.llm_provider,
            "base_url": self.base_url,
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = True,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                detail = ""
            raise LLMClientError(
                f"LLM 端点针对模型 {self.model!r} 返回了 HTTP {exc.code}：{detail}",
                stage="llm",
            ) from exc
        except (urllib.error.URLError, socket.timeout, TimeoutError, json.JSONDecodeError) as exc:
            raise LLMClientError(f"LLM 端点调用失败：{exc}", stage="llm") from exc
        try:
            choices = raw["choices"]
            content = choices[0]["message"]["content"]
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "") if isinstance(part, dict) else str(part) for part in content
                )
            return str(content or "")
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMClientError(
                "LLM 端点响应缺少 choices[0].message.content", stage="llm"
            ) from exc


def parse_json_response(text: str) -> dict[str, Any]:
    """从模型响应中解析 JSON 对象（容忍代码围栏）。"""
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned
        if cleaned.rstrip().endswith("```"):
            cleaned = cleaned.rstrip()[:-3]
        cleaned = cleaned.strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end <= start:
            raise LLMClientError("模型响应中未包含 JSON 对象", stage="llm")
        try:
            parsed = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise LLMClientError(f"模型响应不是有效的 JSON：{exc}", stage="llm") from exc
    if not isinstance(parsed, dict):
        raise LLMClientError("模型响应的 JSON 必须是一个对象", stage="llm")
    return parsed
