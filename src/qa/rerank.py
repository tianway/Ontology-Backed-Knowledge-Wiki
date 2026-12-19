"""Optional reranker client for the QA retrieval rerank stage.

The only supported provider is SiliconFlow's ``POST /rerank`` endpoint
(``https://api.siliconflow.cn/v1/rerank`` by default) using the JSON payload
``{model, query, documents, top_n, return_documents}`` and a Bearer API key.
The client is disabled unless explicitly enabled through configuration; the raw
vector RAG baseline never uses it.

Security: the API key is only sent in the ``Authorization`` header and is
redacted from every error message.  Error messages are bounded and never
include the request payload headers.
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
    """Raised when the rerank endpoint fails or returns an invalid response."""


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
    """SiliconFlow-compatible ``/rerank`` client using urllib."""

    def __init__(self, config: RerankConfig) -> None:
        if not config.enabled:
            raise ConfigurationError(
                "Rerank client cannot be constructed while rerank is disabled."
            )
        config.validate()
        self.config = config
        self.provider = normalize_rerank_provider(config.provider)
        base_url = config.effective_base_url
        if not base_url:
            raise ConfigurationError("Missing required rerank configuration: base URL")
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
            raise RerankError("Rerank top_n must be a positive integer")
        try:
            effective_top_n = int(effective_top_n)
        except (TypeError, ValueError) as exc:
            raise RerankError("Rerank top_n must be a positive integer") from exc
        if effective_top_n <= 0:
            raise RerankError("Rerank top_n must be a positive integer")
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
            except Exception:  # pragma: no cover - defensive
                detail = ""
            detail = redact_secret(detail, self._api_key)
            raise RerankError(
                f"Rerank endpoint returned HTTP {exc.code} for model {self.model!r}: {detail}"
            ) from exc
        except (urllib.error.URLError, socket.timeout, TimeoutError, OSError) as exc:
            raise RerankError(
                f"Rerank endpoint call failed for model {self.model!r}: "
                f"{redact_secret(str(exc), self._api_key)}"
            ) from exc
        try:
            raw = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RerankError("Rerank endpoint returned invalid JSON") from exc
        return self._parse_response(raw, len(docs), effective_top_n)

    def _parse_response(
        self, raw: Any, document_count: int, top_n: int
    ) -> list[RerankItem]:
        if not isinstance(raw, dict):
            raise RerankError("Rerank endpoint response must be a JSON object")
        returned_model = raw.get("model")
        if returned_model is not None:
            if not isinstance(returned_model, str) or returned_model != self.model:
                raise RerankError(
                    f"Rerank endpoint returned model {returned_model!r}, "
                    f"expected {self.model!r}"
                )
        results = raw.get("results")
        if not isinstance(results, list):
            raise RerankError("Rerank endpoint response is missing results[]")
        if not results:
            raise RerankError(
                "Rerank endpoint returned no results for a non-empty candidate list"
            )
        if len(results) > top_n:
            raise RerankError(
                f"Rerank endpoint returned {len(results)} results for top_n={top_n}"
            )
        items: list[RerankItem] = []
        seen: set[int] = set()
        for position, entry in enumerate(results):
            if not isinstance(entry, dict):
                raise RerankError(f"Rerank endpoint results[{position}] must be an object")
            index = entry.get("index")
            if isinstance(index, bool) or not isinstance(index, int):
                raise RerankError(
                    f"Rerank endpoint results[{position}].index must be an integer"
                )
            if index < 0 or index >= document_count:
                raise RerankError(
                    f"Rerank endpoint results[{position}].index {index} is out of range"
                )
            if index in seen:
                raise RerankError(
                    f"Rerank endpoint returned duplicate results[].index {index}"
                )
            seen.add(index)
            score_raw = entry.get("relevance_score")
            if isinstance(score_raw, bool) or not isinstance(score_raw, (int, float)):
                raise RerankError(
                    f"Rerank endpoint results[{position}].relevance_score must be a number"
                )
            score = float(score_raw)
            if not math.isfinite(score):
                raise RerankError(
                    f"Rerank endpoint results[{position}].relevance_score must be finite"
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
                    f"Rerank endpoint results[{position}].document must be a string or object"
                )
            items.append(RerankItem(index=index, relevance_score=score, document=doc_text))
        # Deterministic order: relevance descending, then original index ascending.
        items.sort(key=lambda item: (-item.relevance_score, item.index))
        return items[:top_n]


def build_reranker(config: RerankConfig | None) -> Reranker | None:
    """Return a configured reranker, or ``None`` when rerank is disabled."""
    if config is None or not config.enabled:
        return None
    provider = normalize_rerank_provider(config.provider)
    if provider != "siliconflow":
        raise ConfigurationError(
            f"Unsupported rerank provider {config.provider!r}; use 'siliconflow'."
        )
    return SiliconFlowReranker(config)
