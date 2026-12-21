"""向量投影使用的嵌入供应商。

供应商：

* ``local_hash`` -- 确定性离线特征哈希嵌入器（词元词袋与 CJK 字符二元组），
  在未配置嵌入服务时用于本地 POC/测试。它被明确标记为离线回退方案。
* ``openai_compatible`` -- 调用通过环境变量配置的 OpenAI 兼容 ``/embeddings``
  端点。
* ``siliconflow`` -- SiliconFlow 的 OpenAI 兼容
  ``https://api.siliconflow.cn/v1/embeddings`` 端点别名（未设置
  ``OKW_EMBEDDING_BASE_URL`` 时默认使用该基础 URL）。

缺少配置时会抛出清晰的 :class:`ConfigurationError`。响应会被规范化并校验：
模型名称（返回时校验，SiliconFlow 必填）、完整且唯一的批次索引、向量数量与
批次长度一致、向量非空且有限，以及向量与批次间维度一致。凭据仅通过
``Authorization`` 请求头发送，并在错误消息中脱敏。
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
                features.extend(piece)  # 单字补充以提升召回
        else:
            features.append(piece)
    return features


class LocalHashEmbedder:
    """确定性离线哈希嵌入器（非语义模型）。"""

    def __init__(self, *, dimension: int = 384, model: str = "local-hash-v1") -> None:
        if dimension <= 0:
            raise ConfigurationError("OKW_EMBEDDING_DIM 必须为正整数", stage="config")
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
                "用于本地 POC/测试的确定性离线特征哈希嵌入器；"
                "如需真实嵌入，请配置 OKW_EMBEDDING_PROVIDER=openai_compatible。"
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
    """OpenAI 兼容的 ``/embeddings`` 传输实现（SiliconFlow 亦使用）。"""

    def __init__(self, settings: Settings) -> None:
        settings.validate_embedding()
        self.settings = settings
        self.provider = normalize_embedding_provider(settings.embedding_provider)
        base_url = settings.effective_embedding_base_url
        if not base_url:
            raise ConfigurationError(
                "缺少嵌入所需的配置：OKW_EMBEDDING_BASE_URL"
                "（或 QA_EMBED_BASE_URL / EMBEDDING_BASE_URL）。",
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
            # 先探测一次已配置的模型，以便索引投影在批量嵌入运行前
            # 确定 LanceDB 向量 schema 的维度。
            self._request_batch(["dimension probe"])
        if self._dimension is None:  # pragma: no cover - 防御性分支
            raise EmbeddingError(
                "无法从端点确定嵌入维度",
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
                f"嵌入端点针对模型 {self.model!r} 返回了 HTTP {exc.code}：{detail}",
                stage="embedding",
            ) from exc
        except (urllib.error.URLError, socket.timeout, TimeoutError, OSError) as exc:
            raise EmbeddingError(
                f"嵌入端点调用失败：{_redact(str(exc), self.api_key)}",
                stage="embedding",
            ) from exc
        try:
            raw = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise EmbeddingError(
                "嵌入端点返回了无效的 JSON", stage="embedding"
            ) from exc
        if not isinstance(raw, dict):
            raise EmbeddingError(
                "嵌入端点响应必须是一个 JSON 对象", stage="embedding"
            )
        returned_model = raw.get("model")
        if returned_model is not None:
            if not isinstance(returned_model, str) or returned_model != self.model:
                raise EmbeddingError(
                    f"嵌入端点返回的模型为 {returned_model!r}，"
                    f"期望为 {self.model!r}",
                    stage="embedding",
                )
        elif self.provider == "siliconflow":
            raise EmbeddingError(
                "嵌入端点响应缺少模型名称",
                stage="embedding",
            )
        data = raw.get("data")
        if not isinstance(data, list):
            raise EmbeddingError(
                "嵌入端点响应缺少 data[]", stage="embedding"
            )
        if len(data) != len(batch):
            raise EmbeddingError(
                f"嵌入端点针对 {len(batch)} 个输入返回了 {len(data)} 个向量",
                stage="embedding",
            )
        by_index: dict[int, list[float]] = {}
        for item in data:
            if not isinstance(item, dict):
                raise EmbeddingError(
                    "嵌入端点响应的 data[] 元素必须是对象",
                    stage="embedding",
                )
            index = item.get("index")
            if isinstance(index, bool) or not isinstance(index, int):
                raise EmbeddingError(
                    "嵌入端点响应的 data[].index 必须为整数",
                    stage="embedding",
                )
            if index < 0 or index >= len(batch):
                raise EmbeddingError(
                    f"嵌入端点响应的 data[].index {index} 超出范围",
                    stage="embedding",
                )
            if index in by_index:
                raise EmbeddingError(
                    f"嵌入端点响应的 data[].index {index} 重复",
                    stage="embedding",
                )
            embedding = item.get("embedding")
            if not isinstance(embedding, (list, tuple)) or not embedding:
                raise EmbeddingError(
                    "嵌入端点响应缺少 data[].embedding",
                    stage="embedding",
                )
            vector: list[float] = []
            for value in embedding:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise EmbeddingError(
                        "嵌入端点返回了非数值的向量元素",
                        stage="embedding",
                    )
                number = float(value)
                if not math.isfinite(number):
                    raise EmbeddingError(
                        "嵌入端点返回了非有限的向量值",
                        stage="embedding",
                    )
                vector.append(number)
            by_index[index] = vector
        if set(by_index) != set(range(len(batch))):
            raise EmbeddingError(
                "嵌入端点响应索引不完整",
                stage="embedding",
            )
        vectors = [by_index[idx] for idx in range(len(batch))]
        dim = len(vectors[0])
        for vector in vectors:
            if len(vector) != dim:
                raise EmbeddingError(
                    f"嵌入端点返回的向量维度不一致"
                    f"（{len(vector)} 与 {dim}）",
                    stage="embedding",
                )
        if self._dimension is None:
            self._dimension = dim
        elif dim != self._dimension:
            raise EmbeddingError(
                f"嵌入维度已从 {self._dimension} 变为 {dim}",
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
        f"不支持的嵌入供应商 {settings.embedding_provider!r}；请使用 "
        "'local_hash'、'openai_compatible' 或 'siliconflow'。",
        stage="config",
    )
