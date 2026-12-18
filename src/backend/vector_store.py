"""LanceDB vector projection store.

Three LanceDB tables live under ``<index_dir>/vectors``:

* ``wiki_pages`` -- one embedding per compiled Wiki page (page retrieval);
* ``wiki_chunks`` -- chunked compiled Wiki page text (hybrid retrieval);
* ``source_chunks`` -- chunked raw source text with parser source locations
  (vector RAG baseline + provision lookup).

All tables store the owning ``page_id`` / ``source_id`` so incremental
projection updates can delete and replace stale records.  Integration evidence
on the local Windows dev host: lancedb 0.42.1 / pyarrow 26.0.1 supports
``connect``, explicit fixed-size-list vector schemas, ``add``, cosine
``search(...).distance_type("cosine")``, SQL ``delete`` and persistence across
reopen (verified by the backend test-suite).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .errors import ProjectionFailure

_PAGE_COLUMNS = ("page_id", "path", "page_type", "title", "text")
_CHUNK_COLUMNS = (
    "chunk_id",
    "page_id",
    "page_type",
    "source_id",
    "source_title",
    "regulation_name",
    "provision_number",
    "official_url",
    "wiki_page",
    "text",
    "location",
    "validity",
    "metadata",
)
_SOURCE_CHUNK_COLUMNS = (
    "chunk_id",
    "source_id",
    "source_title",
    "regulation_name",
    "provision_number",
    "official_url",
    "wiki_page",
    "text",
    "location",
    "validity",
    "metadata",
)


def _sql_quote(value: str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


class VectorStore:
    def __init__(self, path: str | Path, *, dimension: int) -> None:
        try:
            import lancedb  # type: ignore
            import pyarrow as pa  # type: ignore
        except Exception as exc:  # pragma: no cover - environment specific
            raise ProjectionFailure(
                "LanceDB is not available; install lancedb and pyarrow from requirements.txt",
                stage="projection",
            ) from exc
        self._lancedb = lancedb
        self._pa = pa
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.dimension = int(dimension)
        self._db = lancedb.connect(str(self.path))

    @property
    def engine_label(self) -> str:
        return f"lancedb {getattr(self._lancedb, '__version__', '')}".strip()

    # --- schema / tables --------------------------------------------------
    def _schema(self, columns: tuple[str, ...]) -> Any:
        pa = self._pa
        fields = [pa.field(name, pa.string()) for name in columns]
        fields.append(pa.field("vector", pa.list_(pa.float32(), self.dimension)))
        return pa.schema(fields)

    def _schemas(self) -> dict[str, tuple[str, ...]]:
        return {
            "wiki_pages": _PAGE_COLUMNS,
            "wiki_chunks": _CHUNK_COLUMNS,
            "source_chunks": _SOURCE_CHUNK_COLUMNS,
        }

    def _open(self, name: str) -> Any | None:
        try:
            return self._db.open_table(name)
        except Exception:
            return None

    def _ensure_table(self, name: str) -> Any:
        table = self._open(name)
        if table is None:
            table = self._db.create_table(name, schema=self._schema(self._schemas()[name]))
        return table

    def missing_tables(self) -> list[str]:
        """Return required table names that do not exist in this vector store."""
        return [name for name in self._schemas() if self._open(name) is None]

    def reset(self) -> None:
        for name in self._schemas():
            try:
                self._db.drop_table(name)
            except Exception:
                pass
        for name in self._schemas():
            self._ensure_table(name)

    def close(self) -> None:
        return None

    # --- writes -----------------------------------------------------------
    def _add(self, name: str, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        table = self._ensure_table(name)
        columns = self._schemas()[name]
        clean: list[dict[str, Any]] = []
        for row in rows:
            payload = {key: (None if row.get(key) is None else str(row.get(key))) for key in columns}
            vector = row.get("vector")
            if vector is None or len(vector) != self.dimension:
                raise ProjectionFailure(
                    f"Vector for {name} row has dimension {len(vector) if vector is not None else None}, "
                    f"expected {self.dimension}",
                    stage="projection",
                )
            payload["vector"] = [float(x) for x in vector]
            clean.append(payload)
        table.add(clean)

    def add_wiki_pages(self, rows: list[dict[str, Any]]) -> None:
        self._add("wiki_pages", rows)

    def add_wiki_chunks(self, rows: list[dict[str, Any]]) -> None:
        self._add("wiki_chunks", rows)

    def add_source_chunks(self, rows: list[dict[str, Any]]) -> None:
        self._add("source_chunks", rows)

    def delete_pages(self, page_ids: list[str]) -> None:
        ids = [pid for pid in page_ids if pid]
        if not ids:
            return
        for name in ("wiki_pages", "wiki_chunks"):
            table = self._open(name)
            if table is None:
                continue
            for page_id in ids:
                table.delete(f"page_id = {_sql_quote(page_id)}")

    def delete_sources(self, source_ids: list[str]) -> None:
        ids = [sid for sid in source_ids if sid]
        if not ids:
            return
        table = self._open("source_chunks")
        if table is None:
            return
        for source_id in ids:
            table.delete(f"source_id = {_sql_quote(source_id)}")

    def replace_wiki_pages(self, rows: list[dict[str, Any]]) -> None:
        self._ensure_table("wiki_pages").delete("true")
        self._add("wiki_pages", rows)

    def replace_wiki_chunks(self, rows: list[dict[str, Any]]) -> None:
        self._ensure_table("wiki_chunks").delete("true")
        self._add("wiki_chunks", rows)

    def replace_source_chunks(self, rows: list[dict[str, Any]]) -> None:
        self._ensure_table("source_chunks").delete("true")
        self._add("source_chunks", rows)

    # --- reads ------------------------------------------------------------
    def search(self, name: str, vector: list[float], *, limit: int = 10, where: str | None = None) -> list[dict[str, Any]]:
        table = self._open(name)
        if table is None:
            return []
        columns = list(self._schemas()[name])
        try:
            query = table.search([float(x) for x in vector]).distance_type("cosine")
            if where:
                query = query.where(where, prefilter=True)
            query = query.select(columns)
            return list(query.limit(max(1, int(limit))).to_list())
        except Exception as exc:
            raise ProjectionFailure(f"LanceDB search on {name} failed: {exc}", stage="projection") from exc

    def rows(self, name: str) -> list[dict[str, Any]]:
        table = self._open(name)
        if table is None:
            return []
        columns = list(self._schemas()[name])
        try:
            return table.to_arrow().select(columns).to_pylist()
        except Exception as exc:
            raise ProjectionFailure(f"Reading LanceDB table {name} failed: {exc}", stage="projection") from exc

    def counts(self) -> dict[str, int]:
        result: dict[str, int] = {}
        for name in self._schemas():
            table = self._open(name)
            try:
                result[name] = int(table.count_rows()) if table is not None else 0
            except Exception:
                result[name] = 0
        return result
