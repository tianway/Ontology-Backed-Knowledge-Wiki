"""基于当前活动已发布索引的查询侧本地后端。

``LocalBackend(settings=None)`` 在查询时解析 ``data/indexes/active.json``，
为该不可变索引版本打开真实的 LadybugDB 图存储与 LanceDB 向量表，并暴露供
``qa.integration`` / ``qa.backend`` / ``qa.cli`` 消费的知识后端协议。Wiki 页面、
原始来源文本与分块均从同一个已发布快照加载，因此基于 Wiki 的回答与向量基线
回答可以针对同一个 ``wiki_revision`` / ``index_version`` 复现。

此处不构建索引：请先运行 ``sync`` / ``rebuild``。缺少活动索引时会抛出带可操作
提示的 :class:`NoActiveIndexError`，而不是静默创建一个空索引。
"""

from __future__ import annotations

import copy
import json
import re
import threading
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from .config import Settings, normalize_embedding_provider
from .embeddings import LocalHashEmbedder, build_embedder
from .errors import (
    BackendError,
    ConfigurationError,
    NoActiveIndexError,
    ProjectionFailure,
    ValidationFailure,
)
from .ontology import normalize_validity_status
from .graph_store import GraphStore
from .ids import normalize_provision_number
from .sync import active_index_reference
from .vector_store import VectorStore

_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u3400-\u4dbf\u4e00-\u9fff]+")
_PROVISION_NUM_RE = re.compile(r"(?:第\s*)?([0-9]+|[一二三四五六七八九十百千零两]+)\s*(?:条|款|项|Article|Art\.?|Section|Sec\.?)?", re.IGNORECASE)


def _loads(raw: Any, default: Any) -> Any:
    if raw is None or raw == "":
        return default
    if isinstance(raw, (dict, list)):
        return raw
    try:
        return json.loads(str(raw))
    except (TypeError, ValueError):
        return default


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer((text or "").lower()):
        piece = match.group(0)
        if re.match(r"^[\u3400-\u4dbf\u4e00-\u9fff]+$", piece):
            if len(piece) == 1:
                tokens.append(piece)
            else:
                tokens.extend(piece[i : i + 2] for i in range(len(piece) - 1))
        elif len(piece) >= 2 or piece.isdigit():
            tokens.append(piece)
    return tokens


def _lexical_score(query: str, *, title: str, text: str) -> float:
    q = (query or "").strip().lower()
    if not q:
        return 0.0
    title_l = (title or "").lower()
    text_l = (text or "").lower()
    tokens = _tokenize(q)
    score = 0.0
    for tok in tokens:
        if tok in title_l:
            score += 3.0
        elif tok in text_l:
            score += 1.0
    if len(q) >= 2 and q in title_l:
        score += 3.0
    if len(q) >= 2 and q in text_l:
        score += 1.5
    if not tokens:
        return score
    # 大致归一到 0..4，使向量排名（0..1.5）与词法重叠可预期地组合，
    # 同时避免长文档占据主导。
    return min(4.0, score / max(1.0, len(tokens) * 0.75))


def _normalize_provision(value: Any) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    norm = normalize_provision_number(raw)
    if norm:
        return str(norm).strip().lower()
    return re.sub(r"\s+", "", raw).lower()


def _provision_canonical_key(value: Any) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    text = unicodedata.normalize("NFKC", raw).strip()
    cn_digits = {
        "零": 0, "〇": 0, "○": 0, "一": 1, "二": 2, "两": 2,
        "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
    }
    cn_units = {"十": 10, "百": 100, "千": 1000}

    def cn_to_int(part: str) -> int | None:
        if part.isdigit():
            return int(part)
        total = section = number = 0
        saw = False
        for ch in part:
            if ch in cn_digits:
                number = cn_digits[ch]
                saw = True
            elif ch in cn_units:
                if number == 0 and (ch == "十" or not saw):
                    number = 1
                section += number * cn_units[ch]
                number = 0
                saw = True
            elif ch in {"万", "萬"}:
                section += number
                total += (section or 1) * 10000
                section = number = 0
                saw = True
            else:
                return None
        return total + section + number if saw else None

    m = re.match(r"^第\s*([0-9０-９零〇○一二两三四五六七八九十百千万]+)\s*条(?:\s*之\s*([0-9０-９零〇○一二两三四五六七八九十百千万]+))?$", text)
    if m:
        base = cn_to_int(m.group(1))
        suffix = cn_to_int(m.group(2)) if m.group(2) else None
        if base is not None:
            return f"{base}.{suffix}" if suffix is not None else str(base)
    m = re.match(r"^(?:article|art\.?)\s*([0-9]+)\s*([a-z])?$", text, re.IGNORECASE)
    if m:
        return f"{int(m.group(1))}{(m.group(2) or '').lower()}"
    return _normalize_provision(raw)


def _normalize_regulation_title(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).lower()
    return re.sub(r"[《》〈〉\s\"'“”‘’·•.,，。:：;；()（）\[\]【】]", "", text)


def _regulation_aliases(value: Any) -> set[str]:
    full = _normalize_regulation_title(value)
    if not full:
        return set()
    aliases = {full}
    if full.startswith("中华人民共和国") and len(full) > len("中华人民共和国") + 2:
        aliases.add(full[len("中华人民共和国") :])
    province = re.match(r"^([\u4e00-\u9fff]{2,8}?(?:省|自治区|市))(.+)$", full)
    if province and len(province.group(2)) >= 4:
        aliases.add(province.group(2))
    core = full
    for marker in ("现行", "旧版", "新版", "原版"):
        core = core.replace(marker, "")
    if core != full and len(core) >= 2:
        aliases.add(core)
    return aliases


def _regulation_match_quality(query: str, candidate: str) -> int:
    q = _normalize_regulation_title(query)
    c = _normalize_regulation_title(candidate)
    if not q or not c:
        return 0
    if q == c:
        return 3
    if _regulation_aliases(query) & _regulation_aliases(candidate):
        return 2
    return 0


def _provisions_match(query_value: str, row_value: Any) -> bool:
    q = _normalize_provision(query_value)
    r = _normalize_provision(row_value)
    if not q or not r:
        return False
    if q == r:
        return True
    # 容忍 "Article 2" 与 "2" / "第2条" 与 "2" 之类的差异，同时
    # 避免 "1" 匹配 "12" 这类意外的子串命中。
    q_digits = re.sub(r"[^0-9a-z\u4e00-\u9fff]", "", q)
    r_digits = re.sub(r"[^0-9a-z\u4e00-\u9fff]", "", r)
    if not q_digits or not r_digits:
        return False
    if q_digits == r_digits:
        return True
    # 中文数字不做转换；精确规范化匹配已覆盖与解析器输出的一致性。
    return False


WIKI_PAGE_TYPES = ("source", "concept", "procedure", "scenario")
WIKI_PAGE_LIST_DEFAULT_LIMIT = 50
WIKI_PAGE_LIST_MAX_LIMIT = 500
_WIKI_SUMMARY_FIELD_LIMIT = 300
_WIKI_SUMMARY_EXCERPT_LIMIT = 160
_WIKI_VALIDITY_RANK = {"effective": 0, "amended": 1, "draft": 2, "repealed": 3}


def normalize_wiki_page_type_filter(value: Any) -> str | None:
    """校验 Wiki 页面列表的可选 ``page_type`` 过滤条件。

    空值/``None`` 表示“不做类型过滤”。非字符串或未知值会以标准校验错误拒绝，
    而不是静默匹配不到任何内容（缺失或非字符串的 ``page_type`` 记录由
    :func:`_record_page_type` 作防御性处理）。
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValidationFailure(
            f"字段 'page_type' 必须为字符串，实际为 {type(value).__name__}。",
            stage="validation",
            field="page_type",
        )
    text = value.strip().lower()
    if not text:
        return None
    if text not in WIKI_PAGE_TYPES:
        raise ValidationFailure(
            f"不支持的 page_type {value!r}；应为以下之一：{', '.join(WIKI_PAGE_TYPES)}。",
            stage="validation",
            field="page_type",
        )
    return text


def normalize_wiki_list_limit(value: Any) -> int:
    if isinstance(value, bool):
        raise ValidationFailure(
            f"字段 'limit' 必须为 1 到 {WIKI_PAGE_LIST_MAX_LIMIT} 之间的整数。",
            stage="validation",
            field="limit",
        )
    try:
        limit = int(value)
    except (TypeError, ValueError) as exc:
        raise ValidationFailure(
            f"字段 'limit' 必须为整数，实际为 {value!r}",
            stage="validation",
            field="limit",
        ) from exc
    if isinstance(value, float) and not value.is_integer():
        raise ValidationFailure(
            f"字段 'limit' 必须为整数，实际为 {value!r}",
            stage="validation",
            field="limit",
        )
    if limit < 1 or limit > WIKI_PAGE_LIST_MAX_LIMIT:
        raise ValidationFailure(
            f"字段 'limit' 必须在 1 到 {WIKI_PAGE_LIST_MAX_LIMIT} 之间，实际为 {limit}。",
            stage="validation",
            field="limit",
            details={"min": 1, "max": WIKI_PAGE_LIST_MAX_LIMIT},
        )
    return limit


def normalize_wiki_list_offset(value: Any) -> int:
    if isinstance(value, bool):
        raise ValidationFailure(
            "字段 'offset' 必须为非负整数。",
            stage="validation",
            field="offset",
        )
    try:
        offset = int(value)
    except (TypeError, ValueError) as exc:
        raise ValidationFailure(
            f"字段 'offset' 必须为整数，实际为 {value!r}",
            stage="validation",
            field="offset",
        ) from exc
    if offset < 0:
        raise ValidationFailure(
            f"字段 'offset' 必须 >= 0，实际为 {offset}。",
            stage="validation",
            field="offset",
        )
    return offset


def _record_page_id(record: dict[str, Any], fallback: str = "") -> str:
    for key in ("page_id", "id"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return fallback


def _record_page_type(record: dict[str, Any]) -> str:
    value = record.get("page_type")
    if isinstance(value, str) and value.strip():
        return value.strip().lower()
    frontmatter = record.get("frontmatter")
    if isinstance(frontmatter, dict):
        fm_type = frontmatter.get("type")
        if isinstance(fm_type, str) and fm_type.strip():
            return fm_type.strip().lower()
    return ""


def _record_title(record: dict[str, Any], page_id: str) -> str:
    value = record.get("title")
    if isinstance(value, str) and value.strip():
        return value.strip()
    frontmatter = record.get("frontmatter")
    if isinstance(frontmatter, dict):
        fm_title = frontmatter.get("title")
        if isinstance(fm_title, str) and fm_title.strip():
            return fm_title.strip()
    return page_id


def _record_path(record: dict[str, Any]) -> str:
    value = record.get("path")
    return value.strip() if isinstance(value, str) else ""


def _record_frontmatter(record: dict[str, Any]) -> dict[str, Any]:
    frontmatter = record.get("frontmatter")
    return copy.deepcopy(frontmatter) if isinstance(frontmatter, dict) else {}


def _record_validity_rank(record: dict[str, Any]) -> int:
    raw: Any = None
    validity = record.get("validity")
    if isinstance(validity, dict):
        status = validity.get("status")
        if isinstance(status, str) and status.strip():
            raw = status
    if raw is None:
        frontmatter = record.get("frontmatter")
        if isinstance(frontmatter, dict):
            candidates: list[Any] = [frontmatter.get("validity_status")]
            fm_validity = frontmatter.get("validity")
            if isinstance(fm_validity, dict):
                candidates.append(fm_validity.get("status"))
            for candidate in candidates:
                if isinstance(candidate, str) and candidate.strip():
                    raw = candidate
                    break
    if raw is None:
        return 4
    return _WIKI_VALIDITY_RANK.get(normalize_validity_status(raw), 4)


def _record_source_id(record: dict[str, Any], page_id: str, page_type: str) -> str | None:
    frontmatter = record.get("frontmatter")
    if isinstance(frontmatter, dict):
        sid = frontmatter.get("source_id")
        if isinstance(sid, str) and sid.strip():
            return sid.strip()
    if page_type == "source":
        rid = record.get("id")
        if isinstance(rid, str) and rid.strip():
            return rid.strip()
        prefix = "sources/"
        if page_id.startswith(prefix) and len(page_id) > len(prefix):
            return page_id[len(prefix) :]
    if page_type in {"concept", "procedure", "scenario"} and isinstance(frontmatter, dict):
        source_ids = frontmatter.get("source_ids")
        if isinstance(source_ids, list):
            cleaned = [s.strip() for s in source_ids if isinstance(s, str) and s.strip()]
            if len(cleaned) == 1:
                return cleaned[0]
    return None


def _truncate_summary(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


def _summary_excerpt(record: dict[str, Any]) -> str:
    frontmatter = record.get("frontmatter")
    if isinstance(frontmatter, dict):
        for key in ("summary", "description"):
            value = frontmatter.get(key)
            if isinstance(value, str) and value.strip():
                return _truncate_summary(" ".join(value.split()), _WIKI_SUMMARY_FIELD_LIMIT)
    body = record.get("body")
    if not isinstance(body, str) or not body.strip():
        return ""
    text = re.sub(r"<!--.*?-->", " ", body, flags=re.DOTALL)
    for line in text.splitlines():
        cleaned = line.strip()
        if not cleaned or cleaned.startswith("#") or cleaned.startswith("|"):
            continue
        cleaned = re.sub(r"^[-*+>\s]+", "", cleaned)
        cleaned = cleaned.replace("**", "").replace("__", "").replace("`", "")
        cleaned = " ".join(cleaned.split())
        if not cleaned or set(cleaned) <= {"-", "|", ":"}:
            continue
        return _truncate_summary(cleaned, _WIKI_SUMMARY_EXCERPT_LIMIT)
    return ""


def wiki_page_summary_from_record(
    record: dict[str, Any], *, fallback_page_id: str = ""
) -> dict[str, Any]:
    """构建 Wiki 页面的紧凑列表项（绝不包含完整正文）。"""
    page_id = _record_page_id(record, fallback_page_id)
    page_type = _record_page_type(record)
    item: dict[str, Any] = {
        "page_id": page_id,
        "title": _record_title(record, page_id),
        "page_type": page_type,
        "path": _record_path(record),
        "summary": _summary_excerpt(record),
    }
    source_id = _record_source_id(record, page_id, page_type)
    if source_id:
        item["source_id"] = source_id
    return item


def _optional_meta_text(meta: dict[str, Any], key: str) -> str | None:
    value = meta.get(key)
    if value is None:
        return None
    return value if isinstance(value, str) else str(value)


def wiki_page_detail_from_record(
    record: dict[str, Any],
    meta: dict[str, Any] | None,
    *,
    fallback_page_id: str = "",
) -> dict[str, Any]:
    """从快照页面记录构建单页详情载荷。"""
    page_id = _record_page_id(record, fallback_page_id)
    claims = record.get("claims")
    wikilinks = record.get("wikilinks")
    if not isinstance(wikilinks, list):
        wikilinks = record.get("body_wikilinks")
    if isinstance(wikilinks, list):
        links = [link for link in wikilinks if isinstance(link, str)]
    else:
        links = []
    body = record.get("body")
    meta_dict = meta if isinstance(meta, dict) else {}
    return {
        "page_id": page_id,
        "title": _record_title(record, page_id),
        "page_type": _record_page_type(record),
        "path": _record_path(record),
        "frontmatter": _record_frontmatter(record),
        "body": body if isinstance(body, str) else "",
        "wikilinks": links,
        "claims": copy.deepcopy(claims) if isinstance(claims, list) else [],
        "index_version": _optional_meta_text(meta_dict, "index_version"),
        "wiki_revision": _optional_meta_text(meta_dict, "wiki_revision"),
    }


def _pick_page_candidate(
    candidates: list[tuple[str, dict[str, Any]]],
) -> tuple[str, dict[str, Any]] | None:
    if not candidates:
        return None
    ordered = sorted(
        candidates,
        key=lambda item: (
            0 if _record_page_type(item[1]) == "source" else 1,
            _record_validity_rank(item[1]),
            item[0],
        ),
    )
    return ordered[0]


@dataclass
class _SnapshotData:
    meta: dict[str, Any]
    index_dir: Path
    pages: dict[str, dict[str, Any]]
    sources: list[dict[str, Any]]
    sources_by_id: dict[str, dict[str, Any]]
    embedder: Any
    vectors: VectorStore
    graph: GraphStore
    dimension: int
    _rows_lock: threading.RLock = field(default_factory=threading.RLock)
    _source_chunks_cache: list[dict[str, Any]] | None = None
    _wiki_chunks_cache: list[dict[str, Any]] | None = None

    # --- 数据访问 ---------------------------------------------------------
    def _source_chunks(self) -> list[dict[str, Any]]:
        with self._rows_lock:
            if self._source_chunks_cache is None:
                raw_rows = self.vectors.rows("source_chunks")
                self._source_chunks_cache = [
                    self._prepare_chunk_row(row, default_channel="source")
                    for row in raw_rows
                ]
            return self._source_chunks_cache

    def _wiki_chunks(self) -> list[dict[str, Any]]:
        with self._rows_lock:
            if self._wiki_chunks_cache is None:
                raw_rows = self.vectors.rows("wiki_chunks")
                self._wiki_chunks_cache = [
                    self._prepare_chunk_row(row, default_channel="wiki")
                    for row in raw_rows
                ]
            return self._wiki_chunks_cache

    @staticmethod
    def _prepare_chunk_row(row: dict[str, Any], *, default_channel: str) -> dict[str, Any]:
        metadata = _loads(row.get("metadata"), {})
        if not isinstance(metadata, dict):
            metadata = {}
        metadata.setdefault("channel", default_channel)
        location = _loads(row.get("location"), {})
        if isinstance(location, str):
            location = {"description": location}
        if not isinstance(location, dict):
            location = {}
        validity = _loads(row.get("validity"), None)
        return {
            "chunk_id": row.get("chunk_id"),
            "source_id": row.get("source_id"),
            "page_id": row.get("page_id"),
            "page_type": row.get("page_type"),
            "source_title": row.get("source_title"),
            "regulation_name": row.get("regulation_name"),
            "provision_number": row.get("provision_number"),
            "official_url": row.get("official_url"),
            "wiki_page": row.get("wiki_page"),
            "text": row.get("text") or "",
            "location": location,
            "validity": validity,
            "metadata": metadata,
        }

    def _embed_query(self, query: str) -> list[float]:
        vectors = self.embedder.embed([query])
        if not vectors or len(vectors) != 1:
            raise ProjectionFailure(
                "嵌入器为查询返回了数量不符合预期的向量。",
                stage="query",
            )
        vec = [float(x) for x in vectors[0]]
        if self.dimension and len(vec) != self.dimension:
            raise ProjectionFailure(
                f"查询嵌入维度 {len(vec)} 与活动索引维度 {self.dimension} 不一致；"
                "请使用当前嵌入器重建索引。",
                stage="query",
            )
        return vec

    def _vector_rank(self, table: str, query: str, *, limit: int, where: str | None = None) -> dict[str, int]:
        vec = self._embed_query(query)
        rows = self.vectors.search(table, vec, limit=limit, where=where)
        key = "page_id" if table == "wiki_pages" else "chunk_id"
        ranks: dict[str, int] = {}
        for idx, row in enumerate(rows):
            rid = str(row.get(key) or "")
            if rid and rid not in ranks:
                ranks[rid] = idx
        return ranks

    def _vector_ranks_for_pages_with_scores(self, query: str, *, limit: int) -> dict[str, int]:
        return self._vector_rank("wiki_pages", query, limit=limit)

    def _chunk_rank(self, table: str, query: str, *, limit: int) -> dict[str, int]:
        vec = self._embed_query(query)
        rows = self.vectors.search(table, vec, limit=limit)
        ranks: dict[str, int] = {}
        for idx, row in enumerate(rows):
            cid = str(row.get("chunk_id") or "")
            if cid and cid not in ranks:
                ranks[cid] = idx
        return ranks

    # --- 协议检索 ---------------------------------------------------------
    def search_wiki_pages(
        self, query: str, *, page_types: list[str] | None = None, top_k: int = 5
    ) -> list[dict[str, Any]]:
        allowed = {str(t).lower() for t in page_types} if page_types else None
        vector_limit = max(top_k * 6, 20)
        try:
            ranks = self._vector_ranks_for_pages_with_scores(query, limit=vector_limit)
        except ProjectionFailure:
            raise
        scored: list[tuple[float, dict[str, Any]]] = []
        vector_count = max(1, len(ranks))
        for page_id, record in self.pages.items():
            ptype = str(record.get("page_type") or "").lower()
            if allowed is not None and ptype not in allowed:
                continue
            title = str(record.get("title") or page_id)
            body_parts = [
                str(record.get("body") or ""),
                str(record.get("summary") or ""),
                str(record.get("frontmatter") or ""),
            ]
            claims = record.get("claims") or []
            for claim in claims if isinstance(claims, list) else []:
                if isinstance(claim, dict):
                    body_parts.append(str(claim.get("text") or claim.get("statement") or ""))
                else:
                    body_parts.append(str(claim))
            rank = ranks.get(page_id)
            vector_score = 0.0
            if rank is not None:
                vector_score = 1.5 * (1.0 - (rank / max(vector_count, vector_limit)))
            lex = _lexical_score(query, title=title, text="\n".join(body_parts))
            # 保持精确词法匹配的较高权重；向量排名始终参与贡献。
            total = lex + vector_score
            if total <= 0 and rank is None:
                continue
            out = dict(record)
            out["page_id"] = str(record.get("page_id") or page_id)
            out["title"] = title
            out["page_type"] = ptype or "concept"
            out["score"] = round(float(total), 6)
            out.setdefault("metadata", {})
            if isinstance(out.get("metadata"), dict):
                out["metadata"] = {
                    **out["metadata"],
                    "retrieval_channel": "wiki_pages",
                    "vector_rank": rank,
                    "lexical_score": round(lex, 6),
                }
            scored.append((total, out))
        scored.sort(key=lambda item: (-item[0], str(item[1].get("page_id") or "")))
        return [item[1] for item in scored[: max(1, int(top_k))]]

    def _resolve_page_record(
        self, page_id: str
    ) -> tuple[str, dict[str, Any]] | None:
        """仅在快照页面中解析用户提供的页面标识。

        接受的标识（按优先级排序），均与活动索引 ``pages.json`` 中加载的
        内存页面记录匹配；绝不打开任何文件系统路径：

        1. 规范 ``page_id``（``sources/src_x``、``concepts/foo``）；
           允许可选的 ``.md`` 后缀以及 ``wiki/`` / ``data/wiki/`` 前缀；
        2. 记录中的精确 ``path``（或唯一的末尾路径段）；
        3. 页面 ``id`` / 来源页面 ``source_id``（例如 ``src_x``）；
        4. 精确页面标题（回退为大小写不敏感）。歧义匹配优先来源页面，
           其次是有效效力状态，最后按 ``page_id``。
        """
        if not isinstance(page_id, str):
            return None
        raw = page_id.strip()
        if not raw or "\x00" in raw:
            return None
        normalized = raw.replace("\\", "/")
        while normalized.startswith("./"):
            normalized = normalized[2:]
        for prefix in ("data/wiki/", "wiki/"):
            if normalized.startswith(prefix):
                normalized = normalized[len(prefix) :]
                break
        normalized = normalized.lstrip("/")
        canonical = normalized[:-3] if normalized.endswith(".md") else normalized
        if not canonical:
            return None
        if any(part == ".." for part in canonical.split("/")):
            return None

        # 1. 精确的规范 page_id。
        for candidate in (canonical, normalized):
            rec = self.pages.get(candidate)
            if isinstance(rec, dict):
                return _record_page_id(rec, candidate), rec

        # 2. 精确的记录路径 / 末尾路径段匹配。
        path_candidates: list[tuple[str, dict[str, Any]]] = []
        for key, rec in self.pages.items():
            if not isinstance(rec, dict):
                continue
            path = _record_path(rec).replace("\\", "/")
            while path.startswith("./"):
                path = path[2:]
            path = path.lstrip("/")
            if not path:
                continue
            if path in {normalized, canonical, canonical + ".md"} or path.endswith(
                "/" + canonical + ".md"
            ) or path.endswith("/" + canonical):
                path_candidates.append((_record_page_id(rec, str(key)), rec))
        if path_candidates:
            picked = _pick_page_candidate(path_candidates)
            if picked is not None:
                return picked

        # 3. 页面 id / source_id 匹配（例如裸 ``src_xxxxxxxxxxxx``）。
        id_candidates: list[tuple[str, dict[str, Any]]] = []
        for key, rec in self.pages.items():
            if not isinstance(rec, dict):
                continue
            frontmatter = rec.get("frontmatter")
            fm = frontmatter if isinstance(frontmatter, dict) else {}
            ids: set[str] = set()
            for value in (
                rec.get("id"),
                rec.get("source_id"),
                fm.get("id"),
                fm.get("source_id"),
            ):
                if isinstance(value, str) and value.strip():
                    ids.add(value.strip())
            if canonical in ids or raw in ids:
                id_candidates.append((_record_page_id(rec, str(key)), rec))
        if id_candidates:
            picked = _pick_page_candidate(id_candidates)
            if picked is not None:
                return picked

        # 4. 精确标题（再大小写不敏感），范围限于快照页面。
        title_target = raw.strip()
        if title_target:
            title_candidates: list[tuple[str, dict[str, Any]]] = []
            folded_target = title_target.casefold()
            folded_candidates: list[tuple[str, dict[str, Any]]] = []
            for key, rec in self.pages.items():
                if not isinstance(rec, dict):
                    continue
                title = _record_title(rec, _record_page_id(rec, str(key)))
                if title == title_target:
                    title_candidates.append((_record_page_id(rec, str(key)), rec))
                elif title.casefold() == folded_target:
                    folded_candidates.append((_record_page_id(rec, str(key)), rec))
            picked = _pick_page_candidate(title_candidates) or _pick_page_candidate(
                folded_candidates
            )
            if picked is not None:
                return picked
        return None

    def get_wiki_page(self, page_id: str) -> dict[str, Any] | None:
        resolved = self._resolve_page_record(page_id)
        if resolved is None:
            return None
        resolved_id, record = resolved
        out = copy.deepcopy(record)
        out["page_id"] = resolved_id
        return out

    def get_wiki_page_detail(self, page_id: str) -> dict[str, Any] | None:
        resolved = self._resolve_page_record(page_id)
        if resolved is None:
            return None
        resolved_id, record = resolved
        return wiki_page_detail_from_record(
            record, self.meta, fallback_page_id=resolved_id
        )

    def list_wiki_pages(
        self,
        query: str = "",
        *,
        page_type: str | None = None,
        limit: int = WIKI_PAGE_LIST_DEFAULT_LIMIT,
        offset: int = 0,
    ) -> dict[str, Any]:
        """基于活动快照的稳定 Wiki 页面列表或搜索。

        ``query`` 为空：返回所有页面（可选按 ``page_type`` 过滤），
        按 ``page_id`` 升序排序，再按 ``offset``/``limit`` 切片。
        ``query`` 非空：在同一快照上通过 :meth:`search_wiki_pages` 排序，
        按严格的页面类型过滤，然后切片。条目为紧凑摘要（绝不含完整正文），
        并携带快照的 ``index_version``/``wiki_revision``。
        """
        limit_value = normalize_wiki_list_limit(limit)
        offset_value = normalize_wiki_list_offset(offset)
        wanted_type = normalize_wiki_page_type_filter(page_type)
        if query is None:
            text = ""
        elif isinstance(query, str):
            text = query.strip()
        else:
            raise ValidationFailure(
                f"字段 'query' 必须为字符串，实际为 {type(query).__name__}。",
                stage="validation",
                field="query",
            )

        if text:
            # 绝不用空搜索伪造“全部页面”：只有非空查询才会进入
            # 活动索引搜索路径。
            raw_hits = self.search_wiki_pages(
                text, page_types=None, top_k=max(1, len(self.pages))
            )
            ordered: list[tuple[str, dict[str, Any]]] = []
            for hit in raw_hits:
                if not isinstance(hit, dict):
                    continue
                hit_id = _record_page_id(hit)
                original = self.pages.get(hit_id) if hit_id else None
                record = original if isinstance(original, dict) else hit
                resolved_id = _record_page_id(record, hit_id)
                if wanted_type is not None and _record_page_type(record) != wanted_type:
                    continue
                ordered.append((resolved_id, record))
        else:
            ordered = []
            for key, record in self.pages.items():
                if not isinstance(record, dict):
                    continue
                if wanted_type is not None and _record_page_type(record) != wanted_type:
                    continue
                ordered.append((_record_page_id(record, str(key)), record))
            ordered.sort(key=lambda item: (item[0], _record_path(item[1])))

        total = len(ordered)
        window = ordered[offset_value : offset_value + limit_value]
        items = [
            wiki_page_summary_from_record(record, fallback_page_id=page_id)
            for page_id, record in window
        ]
        return {
            "items": items,
            "total": total,
            "index_version": _optional_meta_text(self.meta, "index_version"),
            "wiki_revision": _optional_meta_text(self.meta, "wiki_revision"),
        }

    def search_wiki_chunks(self, query: str, *, top_k: int = 8) -> list[dict[str, Any]]:
        return self._search_chunks(
            table="wiki_chunks",
            query=query,
            top_k=top_k,
            rows=self._wiki_chunks(),
            channel="wiki",
        )

    def search_source_chunks(
        self,
        query: str,
        *,
        top_k: int = 8,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        rows = self._source_chunks()
        filtered = self._filter_source_rows(rows, filters or {})
        results = self._search_chunks(
            table="source_chunks",
            query=query,
            top_k=top_k,
            rows=filtered,
            channel="source",
        )
        return results

    def search_source_chunks_vector(
        self,
        query: str,
        *,
        top_k: int = 8,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """面向向量 RAG 基线的纯原始来源向量检索。

        仅使用嵌入后的查询搜索 ``source_chunks`` LanceDB 表，并按 LanceDB
        余弦距离顺序返回行。不查询任何 Wiki 页面/分块，也不混入词法/关键词
        评分：这就是原始来源文本上未经改动的向量基线。
        """
        limit_int = max(1, int(top_k))
        vector = self._embed_query(query)
        # 过滤在向量搜索之后应用；过滤时请求更大的候选集，
        # 以便仍能填满 top_k。
        fetch_limit = limit_int if not filters else max(limit_int * 10, 50)
        raw_rows = self.vectors.search("source_chunks", vector, limit=fetch_limit)
        results: list[dict[str, Any]] = []
        for row in raw_rows:
            prepared = self._prepare_chunk_row(row, default_channel="source")
            if filters:
                kept = self._filter_source_rows([prepared], filters)
                if not kept:
                    continue
            rank = len(results)
            out = dict(prepared)
            # 纯向量排序分数（按 LanceDB 排名降序）；词法/标题/条款文本
            # 分数不参与排序。
            out["score"] = round(1.0 / (rank + 1), 6)
            out["metadata"] = {
                **dict(prepared.get("metadata") or {}),
                "channel": "source",
                "retrieval_channel": "source_vector",
                "vector_rank": rank,
            }
            results.append(out)
            if len(results) >= limit_int:
                break
        return results

    def _filter_source_rows(
        self, rows: list[dict[str, Any]], filters: dict[str, Any]
    ) -> list[dict[str, Any]]:
        if not filters:
            return rows
        source_id = filters.get("source_id")
        if source_id:
            rows = [r for r in rows if str(r.get("source_id") or "") == str(source_id)]
        jurisdiction = filters.get("jurisdiction")
        if jurisdiction:
            want = str(jurisdiction).strip().lower()
            matched: list[dict[str, Any]] = []
            for r in rows:
                src = self.sources_by_id.get(str(r.get("source_id") or ""), {})
                have = str(src.get("jurisdiction") or "").strip().lower()
                if have == want or want in have or have in want:
                    matched.append(r)
            rows = matched
        validity_status = filters.get("validity_status")
        if validity_status:
            want = str(validity_status).strip().lower()
            rows = [
                r
                for r in rows
                if str(_loads(r.get("validity"), {}).get("status") or "").strip().lower() == want
            ]
        return rows

    def _search_chunks(
        self,
        *,
        table: str,
        query: str,
        top_k: int,
        rows: list[dict[str, Any]],
        channel: str,
    ) -> list[dict[str, Any]]:
        limit_int = max(1, int(top_k))
        try:
            ranks = self._chunk_rank(table, query, limit=limit_int * 5)
        except ProjectionFailure:
            raise
        ranked_rows: list[tuple[float, dict[str, Any]]] = []
        for row in rows:
            cid = str(row.get("chunk_id") or "")
            rank = ranks.get(cid)
            vec_score = 0.0
            if rank is not None:
                vec_score = 1.5 * (1.0 - (rank / max(1, limit_int * 5)))
            title = str(row.get("source_title") or row.get("regulation_name") or "")
            provision = str(row.get("provision_number") or "")
            lex = _lexical_score(
                query,
                title=f"{title} {provision}",
                text=str(row.get("text") or ""),
            )
            total = lex + vec_score
            if total <= 0 and rank is None:
                continue
            out = dict(row)
            out["score"] = round(float(total), 6)
            out["metadata"] = {
                **dict(row.get("metadata") or {}),
                "channel": (row.get("metadata") or {}).get("channel") or channel,
                "retrieval_channel": channel,
                "vector_rank": rank,
                "lexical_score": round(lex, 6),
            }
            ranked_rows.append((total, out))
        ranked_rows.sort(
            key=lambda item: (
                -item[0],
                str(item[1].get("chunk_id") or ""),
            )
        )
        return [item[1] for item in ranked_rows[:limit_int]]

    def graph_query(self, query: Any) -> dict[str, Any]:
        result = self.graph.graph_query(query)
        if not isinstance(result, dict):
            try:
                result = dict(result)
            except Exception as exc:
                raise ProjectionFailure(
                    f"图查询返回了意外结果：{type(result).__name__}",
                    stage="query",
                ) from exc
        return result

    def lookup_provision(
        self,
        provision_number: str,
        *,
        regulation: str | None = None,
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        rows = self._source_chunks()
        target_key = _provision_canonical_key(provision_number)
        reg_l = (regulation or "").strip()
        ranked: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

        def regulation_quality(row: dict[str, Any]) -> int:
            if not reg_l:
                return 0
            titles: list[str] = [
                str(row.get(k))
                for k in ("regulation_name", "source_title")
                if row.get(k) not in (None, "")
            ]
            sid = str(row.get("source_id") or row.get("page_id") or "")
            info = self.sources_by_id.get(sid) if sid else None
            if isinstance(info, dict):
                for key_name in ("title", "regulation_name", "source_title"):
                    value = info.get(key_name)
                    if value not in (None, ""):
                        titles.append(str(value))
            return max((_regulation_match_quality(reg_l, title) for title in titles), default=0)

        for index, row in enumerate(rows):
            row_key = _provision_canonical_key(row.get("provision_number"))
            if not target_key or row_key != target_key:
                continue
            quality = regulation_quality(row)
            if reg_l and quality <= 0:
                continue
            out = dict(row)
            out["score"] = 1.0
            out["metadata"] = {
                **dict(row.get("metadata") or {}),
                "channel": "provision",
                "retrieval_channel": "provision",
                "regulation_match_quality": quality,
            }
            ranked.append(
                (
                    (-quality, 0, index, str(row.get("chunk_id") or "")),
                    out,
                )
            )
        # 当类似条款的 Wiki 分块在元数据中带有匹配的条款编号时，
        # 也一并纳入。
        for index, row in enumerate(self._wiki_chunks()):
            meta = row.get("metadata") or {}
            prov = meta.get("provision_number") or row.get("provision_number")
            if not target_key or _provision_canonical_key(prov) != target_key:
                continue
            quality = regulation_quality(row)
            if reg_l and quality <= 0:
                continue
            out = dict(row)
            out["score"] = 0.9
            ranked.append(
                (
                    (-quality, 1, index, str(row.get("chunk_id") or "")),
                    out,
                )
            )
        # 将精确法规匹配排在别名匹配之前，来源分块排在 Wiki 分块之前，
        # 然后截断，确保精确目标绝不会被无关的共享字符匹配挤出 top_k 窗口。
        ranked.sort(key=lambda item: item[0])
        return [item[1] for item in ranked[: max(1, int(top_k))]]

    def list_sources(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for doc in self.sources:
            item = dict(doc)
            # 保持列表响应紧凑，但保留 QA 使用的元数据字段。
            result.append(item)
        return result

    def get_source(self, source_id: str) -> dict[str, Any] | None:
        key = str(source_id or "")
        doc = self.sources_by_id.get(key)
        if doc is not None:
            return dict(doc)
        # 允许按 wiki_page 或 id 字段查找。
        for item in self.sources:
            if key in {str(item.get("source_id")), str(item.get("id")), str(item.get("wiki_page"))}:
                return dict(item)
        return None

    def list_source_documents(self) -> list[dict[str, Any]]:
        return self.list_sources()

    def get_source_text(self, source_id: str) -> str | None:
        doc = self.get_source(source_id)
        if not doc:
            return None
        text = doc.get("text")
        return str(text) if text is not None else None

    def index_metadata(self) -> dict[str, Any]:
        return dict(self.meta)


class ActiveSnapshot:
    """单个活动索引快照的引用计数实时句柄。"""

    def __init__(self, settings: Settings, meta: dict[str, Any], index_dir: Path) -> None:
        self.settings = settings
        self.meta = dict(meta)
        self.index_dir = Path(index_dir)
        self._lock = threading.RLock()
        self._refs = 0
        self._retired = False
        self._closed = False
        self.data: _SnapshotData | None = None

    def _open(self) -> _SnapshotData:
        if self.data is not None:
            return self.data
        meta = self.meta
        index_dir = self.index_dir
        pages_raw = _read_json_file(index_dir / "pages.json", {"pages": []})
        if isinstance(pages_raw, dict):
            pages_list = pages_raw.get("pages", [])
        elif isinstance(pages_raw, list):
            pages_list = pages_raw
        else:
            pages_list = []
        pages: dict[str, dict[str, Any]] = {}
        for rec in pages_list if isinstance(pages_list, list) else []:
            if isinstance(rec, dict):
                pid = str(rec.get("page_id") or rec.get("id") or "")
                if pid:
                    pages[pid] = rec
        sources_raw = _read_json_file(index_dir / "sources.json", {"sources": []})
        if isinstance(sources_raw, dict):
            sources_list = sources_raw.get("sources", [])
        elif isinstance(sources_raw, list):
            sources_list = sources_raw
        else:
            sources_list = []
        sources = [dict(s) for s in sources_list if isinstance(s, dict)]
        sources_by_id = {
            str(s.get("source_id") or s.get("id")): s
            for s in sources
            if s.get("source_id") or s.get("id")
        }

        settings = self.settings
        embedder = _build_snapshot_embedder(settings, meta)
        dimension = int(meta.get("embedding_dimension") or getattr(embedder, "dimension", 0) or settings.embedding_dim)
        vectors = VectorStore(index_dir / "vectors", dimension=dimension)
        try:
            graph = GraphStore(index_dir / "graph.lbug")
        except Exception:
            vectors.close()
            raise
        data = _SnapshotData(
            meta=meta,
            index_dir=index_dir,
            pages=pages,
            sources=sources,
            sources_by_id=sources_by_id,
            embedder=embedder,
            vectors=vectors,
            graph=graph,
            dimension=dimension,
        )
        self.data = data
        return data

    def acquire(self) -> "ActiveSnapshot":
        with self._lock:
            if self._closed:
                raise NoActiveIndexError(
                    "活动索引快照句柄已关闭；请重试查询。",
                    stage="query",
                )
            self._refs += 1
        return self

    def _mark_closed_locked(self) -> _SnapshotData | None:
        if self._closed:
            return None
        self._closed = True
        data = self.data
        self.data = None
        return data

    @staticmethod
    def _close_data(data: _SnapshotData | None) -> None:
        if data is None:
            return
        try:
            data.graph.close()
        except Exception:
            pass
        try:
            data.vectors.close()
        except Exception:
            pass

    def release(self) -> None:
        data_to_close: _SnapshotData | None = None
        with self._lock:
            if self._refs > 0:
                self._refs -= 1
            if self._retired and self._refs == 0:
                data_to_close = self._mark_closed_locked()
        self._close_data(data_to_close)

    def retire(self) -> None:
        data_to_close: _SnapshotData | None = None
        with self._lock:
            self._retired = True
            if self._refs == 0:
                data_to_close = self._mark_closed_locked()
        self._close_data(data_to_close)


def _read_json_file(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _build_snapshot_embedder(settings: Settings, meta: dict[str, Any]) -> Any:
    provider = normalize_embedding_provider(
        meta.get("embedding_provider") or settings.embedding_provider or "local_hash"
    )
    model = meta.get("embedding_model") or settings.embedding_model
    dimension = int(meta.get("embedding_dimension") or settings.embedding_dim)
    if provider == "local_hash":
        return LocalHashEmbedder(dimension=dimension, model=str(model or "local-hash-v1"))
    if provider not in {"openai_compatible", "siliconflow"}:
        raise ConfigurationError(
            f"活动索引使用了不支持的嵌入供应商 {provider!r}；"
            "请使用 'local_hash'、'openai_compatible' 或 'siliconflow' 重建索引。",
            stage="config",
        )
    configured = normalize_embedding_provider(settings.embedding_provider or "")
    if configured not in {"openai_compatible", "siliconflow"}:
        raise ConfigurationError(
            "活动索引使用远程嵌入构建，但当前设置为 "
            f"{settings.embedding_provider!r}。请设置与索引匹配的 OKW_EMBEDDING_PROVIDER 和"
            "凭据，或重建索引。",
            stage="config",
        )
    meta_model = meta.get("embedding_model")
    if meta_model and settings.embedding_model and str(meta_model) != str(settings.embedding_model):
        raise ConfigurationError(
            f"当前嵌入模型 {settings.embedding_model!r} 与活动索引模型 {meta_model!r} "
            "不一致；请将 OKW_EMBEDDING_MODEL 设置为与索引一致，或"
            "重建索引。",
            stage="config",
        )
    embedder = build_embedder(settings)
    meta_dim = meta.get("embedding_dimension")
    if meta_dim and int(meta_dim) != int(embedder.dimension):
        raise ConfigurationError(
            f"当前嵌入维度 {embedder.dimension} 与活动索引维度 {meta_dim} "
            "不一致；请重建索引。",
            stage="config",
        )
    return embedder


def _snapshot_methods() -> list[str]:
    return [
        "index_metadata",
        "search_wiki_pages",
        "get_wiki_page",
        "get_wiki_page_detail",
        "list_wiki_pages",
        "search_wiki_chunks",
        "search_source_chunks",
        "search_source_chunks_vector",
        "graph_query",
        "list_sources",
        "get_source",
        "list_source_documents",
        "get_source_text",
        "lookup_provision",
    ]


class PinnedBackend:
    """绑定到某个已获取 :class:`ActiveSnapshot` 的协议兼容视图。"""

    def __init__(self, snapshot: ActiveSnapshot) -> None:
        self._snapshot = snapshot

    def __getattr__(self, name: str) -> Any:
        data = self._snapshot.data
        if data is None:
            data = self._snapshot._open()
        try:
            return getattr(data, name)
        except AttributeError as exc:
            raise AttributeError(name) from exc


class LocalBackend:
    """针对 ``Settings`` 查询活动已发布索引的后端。

    ``LocalBackend(settings=None)`` 使用环境驱动的 :class:`Settings`。
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self._lock = threading.RLock()
        self._current: ActiveSnapshot | None = None
        self._current_key: tuple[str, str] | None = None

    # --- 快照生命周期 ----------------------------------------------------
    def _activation_reference(self) -> tuple[dict[str, Any], Path]:
        """从单次 ``active.json`` 读取中解析元数据 + 目录。

        发布过程会原子替换 ``active.json``，因此分别在两次读取中获取元数据与
        目录可能在并发同步期间观察到两个不同版本。所有快照选择都经过此辅助
        函数。
        """
        meta, index_dir = active_index_reference(self.settings)
        if not meta or index_dir is None:
            raise NoActiveIndexError(
                "没有可用的活动已发布索引。请在查询前运行 'sync'（或 'rebuild'）"
                "以投影已合并的 Git 修订版本。",
                stage="query",
            )
        if not str(meta.get("index_version") or ""):
            raise NoActiveIndexError(
                "活动索引指针缺少 index_version；请重新运行 'sync' 或 'rebuild'。",
                stage="query",
            )
        return meta, index_dir

    def _activation_key(self) -> tuple[str, str]:
        meta, index_dir = self._activation_reference()
        return str(meta["index_version"]), str(index_dir)

    def active_metadata(self) -> dict[str, Any]:
        try:
            meta, index_dir = self._activation_reference()
        except NoActiveIndexError:
            return {}
        out = dict(meta)
        out["index_dir"] = str(index_dir)
        return out

    def index_metadata(self) -> dict[str, Any]:
        with self._use_snapshot() as one:
            return one.index_metadata()

    def _ensure_snapshot_locked(self) -> ActiveSnapshot:
        meta, index_dir_path = self._activation_reference()
        version = str(meta["index_version"])
        index_dir = str(index_dir_path)
        key = (version, index_dir)
        if self._current_key != key or self._current is None:
            old = self._current
            snapshot = ActiveSnapshot(self.settings, meta, index_dir_path)
            # 立即打开，以便缺失/损坏的存储在单个检索调用之前
            # 就明确失败。
            try:
                snapshot.data = snapshot._open()
            except BackendError:
                raise
            except Exception as exc:
                raise ProjectionFailure(
                    f"无法打开位于 {index_dir} 的活动索引 {version}：{exc}",
                    stage="query",
                ) from exc
            snapshot.acquire()
            self._current = snapshot
            self._current_key = key
            if old is not None:
                old.release()
                old.retire()
        snapshot = self._current
        assert snapshot is not None
        return snapshot

    @contextmanager
    def _use_snapshot(self) -> Iterator[_SnapshotData]:
        with self._lock:
            snapshot = self._ensure_snapshot_locked()
            snapshot.acquire()
        try:
            data = snapshot.data
            if data is None:
                raise NoActiveIndexError(
                    "活动索引快照已不可用。", stage="query"
                )
            yield data
        finally:
            snapshot.release()

    @contextmanager
    def pin(self) -> Iterator[PinnedBackend]:
        """为多步查询/比较固定当前活动快照。"""
        with self._lock:
            snapshot = self._ensure_snapshot_locked()
            snapshot.acquire()
        try:
            yield PinnedBackend(snapshot)
        finally:
            snapshot.release()

    def close(self) -> None:
        with self._lock:
            old = self._current
            self._current = None
            self._current_key = None
        if old is not None:
            old.retire()
            old.release()

    def __enter__(self) -> "LocalBackend":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # --- KnowledgeBackend 协议委托 ---------------------------------------
    def search_wiki_pages(
        self, query: str, *, page_types: list[str] | None = None, top_k: int = 5
    ) -> list[dict[str, Any]]:
        with self._use_snapshot() as snap:
            return snap.search_wiki_pages(query, page_types=page_types, top_k=top_k)

    def get_wiki_page(self, page_id: str) -> dict[str, Any] | None:
        with self._use_snapshot() as snap:
            return snap.get_wiki_page(page_id)

    def get_wiki_page_detail(self, page_id: str) -> dict[str, Any] | None:
        with self._use_snapshot() as snap:
            return snap.get_wiki_page_detail(page_id)

    def list_wiki_pages(
        self,
        query: str = "",
        *,
        page_type: str | None = None,
        limit: int = WIKI_PAGE_LIST_DEFAULT_LIMIT,
        offset: int = 0,
    ) -> dict[str, Any]:
        with self._use_snapshot() as snap:
            return snap.list_wiki_pages(
                query, page_type=page_type, limit=limit, offset=offset
            )

    def search_wiki_chunks(self, query: str, *, top_k: int = 8) -> list[dict[str, Any]]:
        with self._use_snapshot() as snap:
            return snap.search_wiki_chunks(query, top_k=top_k)

    def search_source_chunks(
        self, query: str, *, top_k: int = 8, filters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        with self._use_snapshot() as snap:
            return snap.search_source_chunks(query, top_k=top_k, filters=filters)

    def search_source_chunks_vector(
        self, query: str, *, top_k: int = 8, filters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        with self._use_snapshot() as snap:
            return snap.search_source_chunks_vector(
                query, top_k=top_k, filters=filters
            )

    def graph_query(self, query: Any) -> dict[str, Any]:
        with self._use_snapshot() as snap:
            return snap.graph_query(query)

    def lookup_provision(
        self,
        provision_number: str,
        *,
        regulation: str | None = None,
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        with self._use_snapshot() as snap:
            return snap.lookup_provision(
                provision_number, regulation=regulation, top_k=top_k
            )

    def list_sources(self) -> list[dict[str, Any]]:
        with self._use_snapshot() as snap:
            return snap.list_sources()

    def get_source(self, source_id: str) -> dict[str, Any] | None:
        with self._use_snapshot() as snap:
            return snap.get_source(source_id)

    def list_source_documents(self) -> list[dict[str, Any]]:
        with self._use_snapshot() as snap:
            return snap.list_source_documents()

    def get_source_text(self, source_id: str) -> str | None:
        with self._use_snapshot() as snap:
            return snap.get_source_text(source_id)
