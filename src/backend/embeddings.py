"""Embedding providers for vector projections.

Two providers are supported:

* ``local_hash`` -- deterministic offline feature-hashing embedder (bag of word
  tokens and CJK character bigrams) used for local POC/tests when no embedding
  service is configured.  It is explicitly labelled as an offline fallback.
* ``openai_compatible`` -- calls an OpenAI-compatible ``/embeddings`` endpoint
  configured via environment variables.  Missing configuration raises a clear
  :class:`ConfigurationError`.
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

from .config import Settings
from .errors import BackendError, ConfigurationError

_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u3400-\u4dbf\u4e00-\u9fff]+")


class EmbeddingError(BackendError):
    code = "EMBEDDING_FAILED"
    http_status = 502


class Embedder(Protocol):
    @property
    def info(self) -> dict[str, Any]: ...

    @property
    def dimension(self) -> int: ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...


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
    def __init__(self, settings: Settings) -> None:
        settings.validate_embedding()
        self.settings = settings
        self.base_url = str(settings.embedding_base_url).rstrip("/")
        self.model = str(settings.embedding_model)
        self.api_key = settings.embedding_api_key_value
        self.batch_size = max(1, int(settings.embedding_batch_size))
        self.timeout = float(settings.llm_timeout)
        self._dimension: int | None = None

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            raise EmbeddingError(
                "Embedding dimension is not known until the first embedding call completes",
                stage="embedding",
            )
        return self._dimension

    @property
    def info(self) -> dict[str, Any]:
        return {
            "provider": "openai_compatible",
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
            raise EmbeddingError(
                f"Embedding endpoint returned HTTP {exc.code} for model {self.model!r}: {detail}",
                stage="embedding",
            ) from exc
        except (urllib.error.URLError, socket.timeout, TimeoutError, json.JSONDecodeError) as exc:
            raise EmbeddingError(f"Embedding endpoint call failed: {exc}", stage="embedding") from exc
        try:
            data = sorted(raw["data"], key=lambda item: item.get("index", 0))
            vectors = [list(map(float, item["embedding"])) for item in data]
        except (KeyError, TypeError) as exc:
            raise EmbeddingError(
                "Embedding endpoint response is missing data[].embedding", stage="embedding"
            ) from exc
        if len(vectors) != len(batch):
            raise EmbeddingError(
                f"Embedding endpoint returned {len(vectors)} vectors for {len(batch)} inputs",
                stage="embedding",
            )
        return vectors

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            batch_vectors = self._request_batch(batch)
            if batch_vectors:
                dim = len(batch_vectors[0])
                if self._dimension is None:
                    self._dimension = dim
                elif dim != self._dimension:
                    raise EmbeddingError(
                        f"Embedding dimension changed from {self._dimension} to {dim}",
                        stage="embedding",
                    )
            vectors.extend(batch_vectors)
        return vectors


def build_embedder(settings: Settings) -> Embedder:
    provider = (settings.embedding_provider or "local_hash").strip().lower()
    if provider in {"local_hash", "local-hash", "hash", "local"}:
        return LocalHashEmbedder(
            dimension=settings.embedding_dim,
            model=settings.embedding_model or "local-hash-v1",
        )
    if provider == "openai_compatible":
        return OpenAICompatibleEmbedder(settings)
    raise ConfigurationError(
        f"Unsupported embedding provider {settings.embedding_provider!r}; use "
        "'local_hash' or 'openai_compatible'.",
        stage="config",
    )
