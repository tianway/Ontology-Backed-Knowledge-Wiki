"""Embedding providers for vector projections.

Providers:

* ``local_hash`` -- deterministic offline feature-hashing embedder (bag of word
  tokens and CJK character bigrams) used for local POC/tests when no embedding
  service is configured.  It is explicitly labelled as an offline fallback.
* ``openai_compatible`` -- calls an OpenAI-compatible ``/embeddings`` endpoint
  configured via environment variables.
* ``siliconflow`` -- alias for the SiliconFlow OpenAI-compatible
  ``https://api.siliconflow.cn/v1/embeddings`` endpoint (defaults to that base
  URL when ``OKW_EMBEDDING_BASE_URL`` is not set).

Missing configuration raises a clear :class:`ConfigurationError`.  Responses are
standardized and validated: model name (when returned, and required for
SiliconFlow), complete unique batch indices, vector count equal to the batch
length, non-empty finite vectors, and a consistent vector dimension across
vectors and batches.  Credentials are only sent in the ``Authorization`` header
and are redacted from error messages.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import socket
import urllib.error
import urllib.request
from typing import Any, Protocol

from .config import (
    Settings,
    normalize_embedding_provider,
)
from .errors import BackendError, ConfigurationError

_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u3400-\u4dbf\u4e00-\u9fff]+")
_BEARER_RE = re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]+")


class EmbeddingError(BackendError):
    code = "EMBEDDING_FAILED"
    http_status = 502


class Embedder(Protocol):
    @property
    def info(self) -> dict[str, Any]: ...

    @property
    def dimension(self) -> int: ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def _redact(text: str, secret: str | None) -> str:
    result = str(text or "")
    if secret:
        result = result.replace(secret, "***")
    return _BEARER_RE.sub("Bearer ***", result)


def _features(text: str) -> list[str]:
    features: list[str] = []
    for match in _TOKEN_RE.finditer((text or "").lower()):
        piece = match.group(0)
        if re.match(r"^[\u3400-\u4dbf\u4e00-\u9fff]+$", piece):
            if len(piece) == 1:
                features.append(piece)
            else:
                features.extend(piece[i : i + 2] for i in range(len(piece) - 1))
                features.extend(piece)  # individual characters add recall
        else:
            features.append(piece)
    return features


class LocalHashEmbedder:
    """Deterministic offline hashing embedder (not a semantic model)."""

    def __init__(self, *, dimension: int = 384, model: str = "local-hash-v1") -> None:
        if dimension <= 0:
            raise ConfigurationError("OKW_EMBEDDING_DIM must be a positive integer", stage="config")
        self._dimension = int(dimension)
        self._model = model

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def info(self) -> dict[str, Any]:
        return {
            "provider": "local_hash",
            "model": self._model,
            "dimension": self._dimension,
            "offline_fallback": True,
            "note": (
                "Deterministic offline feature-hashing embedder for local POC/tests; "
                "configure OKW_EMBEDDING_PROVIDER=openai_compatible for real embeddings."
            ),
        }

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self._dimension
            features = _features(text)
            if not features:
                vectors.append(vec)
                continue
            counts: dict[str, int] = {}
            for feature in features:
                counts[feature] = counts.get(feature, 0) + 1
            for feature, count in counts.items():
                digest = hashlib.sha1(feature.encode("utf-8")).digest()
                index = int.from_bytes(digest[:4], "big") % self._dimension
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                vec[index] += sign * (1.0 + math.log(count))
            norm = math.sqrt(sum(value * value for value in vec))
            if norm > 0:
                vec = [value / norm for value in vec]
            vectors.append(vec)
        return vectors


class OpenAICompatibleEmbedder:
    """OpenAI-compatible ``/embeddings`` transport (also used by SiliconFlow)."""

    def __init__(self, settings: Settings) -> None:
        settings.validate_embedding()
        self.settings = settings
        self.provider = normalize_embedding_provider(settings.embedding_provider)
        base_url = settings.effective_embedding_base_url
        if not base_url:
            raise ConfigurationError(
                "Missing required embedding configuration: OKW_EMBEDDING_BASE_URL "
                "(or QA_EMBED_BASE_URL / EMBEDDING_BASE_URL).",
                stage="config",
            )
        self.base_url = str(base_url).rstrip("/")
        self.model = str(settings.embedding_model)
        self.api_key = settings.embedding_api_key_value
        self.batch_size = max(1, int(settings.embedding_batch_size))
        self.timeout = float(settings.llm_timeout)
        self._dimension: int | None = None

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            # Probe the configured model once so index projection can size the
            # LanceDB vector schema before the bulk embedding batches run.
            self._request_batch(["dimension probe"])
        if self._dimension is None:  # pragma: no cover - defensive
            raise EmbeddingError(
                "Embedding dimension could not be determined from the endpoint",
                stage="embedding",
            )
        return self._dimension

    @property
    def info(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "base_url": self.base_url,
            "model": self.model,
            "dimension": self._dimension,
            "offline_fallback": False,
        }

    def _request_batch(self, batch: list[str]) -> list[list[float]]:
        payload = {"model": self.model, "input": batch}
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw_bytes = response.read()
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                detail = ""
            detail = _redact(detail, self.api_key)
            raise EmbeddingError(
                f"Embedding endpoint returned HTTP {exc.code} for model {self.model!r}: {detail}",
                stage="embedding",
            ) from exc
        except (urllib.error.URLError, socket.timeout, TimeoutError, OSError) as exc:
            raise EmbeddingError(
                f"Embedding endpoint call failed: {_redact(str(exc), self.api_key)}",
                stage="embedding",
            ) from exc
        try:
            raw = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise EmbeddingError(
                "Embedding endpoint returned invalid JSON", stage="embedding"
            ) from exc
        if not isinstance(raw, dict):
            raise EmbeddingError(
                "Embedding endpoint response must be a JSON object", stage="embedding"
            )
        returned_model = raw.get("model")
        if returned_model is not None:
            if not isinstance(returned_model, str) or returned_model != self.model:
                raise EmbeddingError(
                    f"Embedding endpoint returned model {returned_model!r}, "
                    f"expected {self.model!r}",
                    stage="embedding",
                )
        elif self.provider == "siliconflow":
            raise EmbeddingError(
                "Embedding endpoint response is missing the model name",
                stage="embedding",
            )
        data = raw.get("data")
        if not isinstance(data, list):
            raise EmbeddingError(
                "Embedding endpoint response is missing data[]", stage="embedding"
            )
        if len(data) != len(batch):
            raise EmbeddingError(
                f"Embedding endpoint returned {len(data)} vectors for {len(batch)} inputs",
                stage="embedding",
            )
        by_index: dict[int, list[float]] = {}
        for item in data:
            if not isinstance(item, dict):
                raise EmbeddingError(
                    "Embedding endpoint response data[] items must be objects",
                    stage="embedding",
                )
            index = item.get("index")
            if isinstance(index, bool) or not isinstance(index, int):
                raise EmbeddingError(
                    "Embedding endpoint response data[].index must be an integer",
                    stage="embedding",
                )
            if index < 0 or index >= len(batch):
                raise EmbeddingError(
                    f"Embedding endpoint response data[].index {index} is out of range",
                    stage="embedding",
                )
            if index in by_index:
                raise EmbeddingError(
                    f"Embedding endpoint response has duplicate data[].index {index}",
                    stage="embedding",
                )
            embedding = item.get("embedding")
            if not isinstance(embedding, (list, tuple)) or not embedding:
                raise EmbeddingError(
                    "Embedding endpoint response is missing data[].embedding",
                    stage="embedding",
                )
            vector: list[float] = []
            for value in embedding:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise EmbeddingError(
                        "Embedding endpoint returned a non-numeric vector value",
                        stage="embedding",
                    )
                number = float(value)
                if not math.isfinite(number):
                    raise EmbeddingError(
                        "Embedding endpoint returned a non-finite vector value",
                        stage="embedding",
                    )
                vector.append(number)
            by_index[index] = vector
        if set(by_index) != set(range(len(batch))):
            raise EmbeddingError(
                "Embedding endpoint response indices are incomplete",
                stage="embedding",
            )
        vectors = [by_index[idx] for idx in range(len(batch))]
        dim = len(vectors[0])
        for vector in vectors:
            if len(vector) != dim:
                raise EmbeddingError(
                    f"Embedding endpoint returned inconsistent vector dimensions "
                    f"({len(vector)} vs {dim})",
                    stage="embedding",
                )
        if self._dimension is None:
            self._dimension = dim
        elif dim != self._dimension:
            raise EmbeddingError(
                f"Embedding dimension changed from {self._dimension} to {dim}",
                stage="embedding",
            )
        return vectors

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            vectors.extend(self._request_batch(batch))
        return vectors


def build_embedder(settings: Settings) -> Embedder:
    provider = normalize_embedding_provider(settings.embedding_provider)
    if provider == "local_hash":
        return LocalHashEmbedder(
            dimension=settings.embedding_dim,
            model=settings.embedding_model or "local-hash-v1",
        )
    if provider in {"openai_compatible", "siliconflow"}:
        return OpenAICompatibleEmbedder(settings)
    raise ConfigurationError(
        f"Unsupported embedding provider {settings.embedding_provider!r}; use "
        "'local_hash', 'openai_compatible' or 'siliconflow'.",
        stage="config",
    )
