"""Query-side local backend over the currently active published index.

``LocalBackend(settings=None)`` resolves ``data/indexes/active.json`` at query
time, opens the real LadybugDB graph store and LanceDB vector tables for that
immutable index version, and exposes the knowledge-backend protocol consumed by
``qa.integration`` / ``qa.backend`` / ``qa.cli``.  Wiki pages, raw source text
and chunks are loaded from the same published snapshot, so Wiki-grounded and
vector-baseline answers are reproducible against one ``wiki_revision`` /
``index_version``.

No index is built here: run ``sync`` / ``rebuild`` first.  A missing active
index raises :class:`NoActiveIndexError` with an actionable message rather than
silently creating an empty one.
"""

from __future__ import annotations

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
from .errors import BackendError, ConfigurationError, NoActiveIndexError, ProjectionFailure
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
    # Normalise roughly to 0..4 so vector rank (0..1.5) and lexical overlap
    # combine predictably without letting long docs dominate.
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
    # Tolerate "Article 2" vs "2" / "第2条" vs "2" style differences while
    # avoiding accidental substring hits like "1" matching "12".
    q_digits = re.sub(r"[^0-9a-z\u4e00-\u9fff]", "", q)
    r_digits = re.sub(r"[^0-9a-z\u4e00-\u9fff]", "", r)
    if not q_digits or not r_digits:
        return False
    if q_digits == r_digits:
        return True
    # Chinese numerals are not converted; exact normalized match covers
    # consistency with parser output.
    return False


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

    # --- data access -----------------------------------------------------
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
                "Embedder returned an unexpected number of vectors for query.",
                stage="query",
            )
        vec = [float(x) for x in vectors[0]]
        if self.dimension and len(vec) != self.dimension:
            raise ProjectionFailure(
                f"Query embedding dimension {len(vec)} does not match active index "
                f"dimension {self.dimension}; rebuild the index with the current embedder.",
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

    # --- protocol retrieval ----------------------------------------------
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
            # Keep exact lexical matches strong; vector rank always contributes.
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

    def get_wiki_page(self, page_id: str) -> dict[str, Any] | None:
        key = str(page_id or "").strip()
        if not key:
            return None
        candidates = [key]
        if key.endswith(".md"):
            candidates.append(key[:-3])
        else:
            candidates.append(key + ".md")
        normalized = key.replace("\\", "/").lstrip("./")
        for prefix in ("wiki/", "data/wiki/"):
            if normalized.startswith(prefix):
                trimmed = normalized[len(prefix) :]
                candidates.append(trimmed)
                candidates.append(trimmed[:-3] if trimmed.endswith(".md") else trimmed + ".md")
        for cand in candidates:
            rec = self.pages.get(cand)
            if rec is not None:
                out = dict(rec)
                out["page_id"] = str(rec.get("page_id") or cand)
                return out
        # Fall back to path match (published snapshots store repo-relative paths).
        for pid, rec in self.pages.items():
            path = str(rec.get("path") or "")
            if path == normalized or path.endswith("/" + normalized) or pid == normalized:
                return dict(rec)
        return None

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
        """Pure raw-source vector retrieval for the vector RAG baseline.

        Searches only the ``source_chunks`` LanceDB table using the embedded
        query and returns rows in LanceDB cosine-distance order.  No Wiki
        pages/chunks are consulted and no lexical/keyword scoring is mixed in:
        this is the unmodified vector baseline over raw source text.
        """
        limit_int = max(1, int(top_k))
        vector = self._embed_query(query)
        # Filters are applied after the vector search; request a larger
        # candidate set when filtering so the top_k can still be filled.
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
            # Pure vector ordering score (descending by LanceDB rank); no
            # lexical/title/provision text score contributes to the ordering.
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
                    f"Graph query returned unexpected result: {type(result).__name__}",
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
        # Also include provision-like Wiki chunks when they carry a matching
        # provision number in metadata.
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
        # Rank exact regulation matches ahead of alias matches and source chunks
        # ahead of Wiki chunks, then cap so an exact target is never pushed out
        # of the top_k window by unrelated shared-character matches.
        ranked.sort(key=lambda item: item[0])
        return [item[1] for item in ranked[: max(1, int(top_k))]]

    def list_sources(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for doc in self.sources:
            item = dict(doc)
            # Keep list responses compact but retain metadata fields QA uses.
            result.append(item)
        return result

    def get_source(self, source_id: str) -> dict[str, Any] | None:
        key = str(source_id or "")
        doc = self.sources_by_id.get(key)
        if doc is not None:
            return dict(doc)
        # Allow lookup by wiki_page or id field.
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
    """Reference-counted live handle to one active index snapshot."""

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
                    "The active index snapshot handle was already closed; retry the query.",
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
            f"Active index uses unsupported embedding provider {provider!r}; "
            "rebuild the index with 'local_hash', 'openai_compatible' or 'siliconflow'.",
            stage="config",
        )
    configured = normalize_embedding_provider(settings.embedding_provider or "")
    if configured not in {"openai_compatible", "siliconflow"}:
        raise ConfigurationError(
            "The active index was built with remote embeddings, but current "
            f"settings use {settings.embedding_provider!r}. Set OKW_EMBEDDING_PROVIDER and "
            "credentials matching the index, or rebuild the index.",
            stage="config",
        )
    meta_model = meta.get("embedding_model")
    if meta_model and settings.embedding_model and str(meta_model) != str(settings.embedding_model):
        raise ConfigurationError(
            f"Current embedding model {settings.embedding_model!r} does not match active "
            f"index model {meta_model!r}; set OKW_EMBEDDING_MODEL to match the index, or "
            "rebuild the index.",
            stage="config",
        )
    embedder = build_embedder(settings)
    meta_dim = meta.get("embedding_dimension")
    if meta_dim and int(meta_dim) != int(embedder.dimension):
        raise ConfigurationError(
            f"Current embedding dimension {embedder.dimension} does not match active index "
            f"dimension {meta_dim}; rebuild the index.",
            stage="config",
        )
    return embedder


def _snapshot_methods() -> list[str]:
    return [
        "index_metadata",
        "search_wiki_pages",
        "get_wiki_page",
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
    """Protocol-compatible view bound to one acquired :class:`ActiveSnapshot`."""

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
    """Query backend over the active published index for ``Settings``.

    ``LocalBackend(settings=None)`` uses environment-driven :class:`Settings`.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self._lock = threading.RLock()
        self._current: ActiveSnapshot | None = None
        self._current_key: tuple[str, str] | None = None

    # --- snapshot lifecycle ----------------------------------------------
    def _activation_reference(self) -> tuple[dict[str, Any], Path]:
        """Resolve metadata + directory from one ``active.json`` read.

        Publication swaps ``active.json`` atomically, so reading metadata and
        directory separately could observe two different versions during a
        concurrent sync.  Every snapshot selection goes through this helper.
        """
        meta, index_dir = active_index_reference(self.settings)
        if not meta or index_dir is None:
            raise NoActiveIndexError(
                "No active published index is available. Run 'sync' (or 'rebuild') to "
                "project a merged Git revision before querying.",
                stage="query",
            )
        if not str(meta.get("index_version") or ""):
            raise NoActiveIndexError(
                "Active index pointer is missing index_version; re-run 'sync' or 'rebuild'.",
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
            # Open eagerly so missing/corrupt storage fails clearly before
            # individual retrieval calls.
            try:
                snapshot.data = snapshot._open()
            except BackendError:
                raise
            except Exception as exc:
                raise ProjectionFailure(
                    f"Cannot open active index {version} at {index_dir}: {exc}",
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
                    "The active index snapshot is no longer available.", stage="query"
                )
            yield data
        finally:
            snapshot.release()

    @contextmanager
    def pin(self) -> Iterator[PinnedBackend]:
        """Pin the current active snapshot for a multi-step query/comparison."""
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

    # --- KnowledgeBackend protocol delegation ----------------------------
    def search_wiki_pages(
        self, query: str, *, page_types: list[str] | None = None, top_k: int = 5
    ) -> list[dict[str, Any]]:
        with self._use_snapshot() as snap:
            return snap.search_wiki_pages(query, page_types=page_types, top_k=top_k)

    def get_wiki_page(self, page_id: str) -> dict[str, Any] | None:
        with self._use_snapshot() as snap:
            return snap.get_wiki_page(page_id)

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
