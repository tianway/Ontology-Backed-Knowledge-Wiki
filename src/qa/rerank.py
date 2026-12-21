"""问答检索重排阶段的可选重排器客户端。

唯一支持的提供方是 SiliconFlow 的 ``POST /rerank`` 端点（默认
``https://api.siliconflow.cn/v1/rerank``），使用 JSON 负载
``{model, query, documents, top_n, return_documents}`` 和 Bearer API 密钥。
除非通过配置显式启用，否则该客户端处于禁用状态；原始向量 RAG 基线从不使用它。

安全：API 密钥仅放在 ``Authorization`` 请求头中发送，并且会从所有错误消息中脱敏。
错误消息长度有界，且绝不包含请求负载的请求头。
"""

from __future__ import annotations

import json
import math
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol

from .config import ConfigurationError, RerankConfig, normalize_rerank_provider
from .llm import ModelCallError, redact_secret


class RerankError(ModelCallError):
    """重排端点调用失败或返回无效响应时抛出。"""


@dataclass
class RerankItem:
    index: int
    relevance_score: float
    document: str | None = None


class Reranker(Protocol):
    @property
    def info(self) -> dict[str, Any]: ...

    def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int | None = None,
    ) -> list[RerankItem]: ...


class SiliconFlowReranker:
    """基于 urllib 的 SiliconFlow 兼容 ``/rerank`` 客户端。"""

    def __init__(self, config: RerankConfig) -> None:
        if not config.enabled:
            raise ConfigurationError(
                "重排功能禁用期间无法构造重排客户端。"
            )
        config.validate()
        self.config = config
        self.provider = normalize_rerank_provider(config.provider)
        base_url = config.effective_base_url
        if not base_url:
            raise ConfigurationError("缺少必需的重排配置：base URL")
        self.base_url = str(base_url).rstrip("/")
        self.model = str(config.model)
        self._api_key = config.api_key or None
        self.top_n = config.top_n
        self.timeout = float(config.timeout_seconds)
        self.return_documents = bool(config.return_documents)

    @property
    def info(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "base_url": self.base_url,
            "top_n": self.top_n,
            "return_documents": self.return_documents,
            "failure_mode": str(self.config.failure_mode or "").strip().lower(),
        }

    def _endpoint(self) -> str:
        return f"{self.base_url}/rerank"

    def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int | None = None,
    ) -> list[RerankItem]:
        docs = ["" if doc is None else str(doc) for doc in documents]
        if not docs:
            return []
        effective_top_n = top_n if top_n is not None else self.top_n
        if effective_top_n is None:
            effective_top_n = len(docs)
        if isinstance(effective_top_n, bool):
            raise RerankError("重排 top_n 必须为正整数")
        try:
            effective_top_n = int(effective_top_n)
        except (TypeError, ValueError) as exc:
            raise RerankError("重排 top_n 必须为正整数") from exc
        if effective_top_n <= 0:
            raise RerankError("重排 top_n 必须为正整数")
        effective_top_n = min(effective_top_n, len(docs))
        payload = {
            "model": self.model,
            "query": str(query),
            "documents": docs,
            "top_n": effective_top_n,
            "return_documents": self.return_documents,
        }
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        request = urllib.request.Request(
            self._endpoint(),
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read()
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:  # pragma: no cover - 防御性处理
                detail = ""
            detail = redact_secret(detail, self._api_key)
            raise RerankError(
                f"重排端点返回 HTTP {exc.code}（模型 {self.model!r}）：{detail}"
            ) from exc
        except (urllib.error.URLError, socket.timeout, TimeoutError, OSError) as exc:
            raise RerankError(
                f"重排端点对模型 {self.model!r} 调用失败："
                f"{redact_secret(str(exc), self._api_key)}"
            ) from exc
        try:
            raw = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RerankError("重排端点返回了无效的 JSON") from exc
        return self._parse_response(raw, len(docs), effective_top_n)

    def _parse_response(
        self, raw: Any, document_count: int, top_n: int
    ) -> list[RerankItem]:
        if not isinstance(raw, dict):
            raise RerankError("重排端点响应必须是 JSON 对象")
        returned_model = raw.get("model")
        if returned_model is not None:
            if not isinstance(returned_model, str) or returned_model != self.model:
                raise RerankError(
                    f"重排端点返回的模型为 {returned_model!r}，"
                    f"期望 {self.model!r}"
                )
        results = raw.get("results")
        if not isinstance(results, list):
            raise RerankError("重排端点响应缺少 results[]")
        if not results:
            raise RerankError(
                "候选列表非空时重排端点未返回任何结果"
            )
        if len(results) > top_n:
            raise RerankError(
                f"重排端点返回了 {len(results)} 条结果，但 top_n={top_n}"
            )
        items: list[RerankItem] = []
        seen: set[int] = set()
        for position, entry in enumerate(results):
            if not isinstance(entry, dict):
                raise RerankError(f"重排端点 results[{position}] 必须是对象")
            index = entry.get("index")
            if isinstance(index, bool) or not isinstance(index, int):
                raise RerankError(
                    f"重排端点 results[{position}].index 必须是整数"
                )
            if index < 0 or index >= document_count:
                raise RerankError(
                    f"重排端点 results[{position}].index {index} 超出范围"
                )
            if index in seen:
                raise RerankError(
                    f"重排端点返回了重复的 results[].index {index}"
                )
            seen.add(index)
            score_raw = entry.get("relevance_score")
            if isinstance(score_raw, bool) or not isinstance(score_raw, (int, float)):
                raise RerankError(
                    f"重排端点 results[{position}].relevance_score 必须是数字"
                )
            score = float(score_raw)
            if not math.isfinite(score):
                raise RerankError(
                    f"重排端点 results[{position}].relevance_score 必须是有限数值"
                )
            document = entry.get("document")
            doc_text: str | None
            if document is None:
                doc_text = None
            elif isinstance(document, str):
                doc_text = document
            elif isinstance(document, dict):
                text_value = document.get("text")
                if text_value is None:
                    text_value = document.get("content")
                doc_text = (
                    str(text_value)
                    if text_value is not None
                    else json.dumps(document, ensure_ascii=False, sort_keys=True)
                )
            else:
                raise RerankError(
                    f"重排端点 results[{position}].document 必须是字符串或对象"
                )
            items.append(RerankItem(index=index, relevance_score=score, document=doc_text))
        # 确定性排序：相关性降序，其次原始索引升序。
        items.sort(key=lambda item: (-item.relevance_score, item.index))
        return items[:top_n]


def build_reranker(config: RerankConfig | None) -> Reranker | None:
    """返回已配置的重排器；重排禁用时返回 ``None``。"""
    if config is None or not config.enabled:
        return None
    provider = normalize_rerank_provider(config.provider)
    if provider != "siliconflow":
        raise ConfigurationError(
            f"不支持的重排提供方 {config.provider!r}；请使用 'siliconflow'。"
        )
    return SiliconFlowReranker(config)
