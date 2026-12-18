"""In-memory implementation of the QA retrieval protocol.

This is a real lexical/in-memory backend used for focused automated tests and
for local wiring when a shared backend is injected.  It contains no seed data
and never fabricates legal sources, questions, answers or scores.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

from .backend import normalize_chunk, normalize_wiki_page, _get, _first
from .models import (
    GraphFact,
    GraphPath,
    GraphQuery,
    GraphResult,
    SourceChunkRecord,
    WikiPageRecord,
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]+")


def _tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for match in _TOKEN_RE.finditer(text or ""):
        piece = match.group(0)
        if re.match(r"^[\u4e00-\u9fff]+$", piece):
            if len(piece) == 1:
                tokens.add(piece)
            else:
                tokens.update(piece[i : i + 2] for i in range(len(piece) - 1))
        else:
            tokens.add(piece.lower())
    return tokens


def _lexical_score(query: str, text: str) -> float:
    query_tokens = _tokens(query)
    if not query_tokens:
        return 0.0
    text_tokens = _tokens(text)
    if not text_tokens:
        return 0.0
    hits = len(query_tokens & text_tokens)
    if hits == 0:
        return 0.0
    return hits / len(query_tokens)


class InMemoryKnowledgeBackend:
    """Simple deterministic backend implementing the shared retrieval protocol."""

    def __init__(
        self,
        *,
        pages: Iterable[Any] = (),
        wiki_chunks: Iterable[Any] = (),
        source_chunks: Iterable[Any] = (),
        graph_facts: Iterable[Any] = (),
        graph_paths: Iterable[Any] = (),
        sources: Iterable[dict[str, Any]] = (),
        source_documents: Iterable[Any] = (),
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.pages: list[WikiPageRecord] = [normalize_wiki_page(page) for page in pages]
        self.wiki_chunks: list[SourceChunkRecord] = [
            normalize_chunk(chunk, default_channel="wiki") for chunk in wiki_chunks
        ]
        self.source_chunks: list[SourceChunkRecord] = [
            normalize_chunk(chunk, default_channel="source") for chunk in source_chunks
        ]
        self.graph_facts: list[GraphFact] = [
            fact if isinstance(fact, GraphFact) else GraphFact.model_validate(fact)
            for fact in graph_facts
        ]
        self.graph_paths: list[GraphPath] = [
            path if isinstance(path, GraphPath) else GraphPath.model_validate(path)
            for path in graph_paths
        ]
        self.sources: list[dict[str, Any]] = [dict(source) for source in sources]
        self.source_documents: list[dict[str, Any]] = [dict(doc) for doc in source_documents]
        self.metadata: dict[str, Any] = dict(metadata or {})

    def index_metadata(self) -> dict[str, Any]:
        return dict(self.metadata)

    def search_wiki_pages(
        self, query: str, *, page_types: list[str] | None = None, top_k: int = 5
    ) -> list[WikiPageRecord]:
        scored: list[tuple[float, WikiPageRecord]] = []
        for page in self.pages:
            if page_types and page.page_type not in page_types:
                continue
            text = " ".join(
                [page.title, page.body]
                + [claim.text for claim in page.claims]
                + [str(v) for v in page.frontmatter.values() if isinstance(v, (str, int, float))]
            )
            score = _lexical_score(query, text)
            if score > 0:
                copy = page.model_copy(deep=True)
                copy.score = score
                scored.append((score, copy))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [page for _, page in scored[:top_k]]

    def get_wiki_page(self, page_id: str) -> WikiPageRecord | None:
        for page in self.pages:
            if page_id in {page.page_id, page.path, page.title}:
                return page.model_copy(deep=True)
        return None

    def _search_chunks(
        self, query: str, chunks: list[SourceChunkRecord], top_k: int
    ) -> list[SourceChunkRecord]:
        scored: list[tuple[float, SourceChunkRecord]] = []
        for chunk in chunks:
            text = " ".join(
                [
                    chunk.text,
                    chunk.source_title or "",
                    chunk.regulation_name or "",
                    chunk.provision_number or "",
                ]
            )
            score = _lexical_score(query, text)
            if score > 0:
                copy = chunk.model_copy(deep=True)
                copy.score = score
                scored.append((score, copy))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [chunk for _, chunk in scored[:top_k]]

    def search_wiki_chunks(self, query: str, *, top_k: int = 8) -> list[SourceChunkRecord]:
        return self._search_chunks(query, self.wiki_chunks, top_k)

    def search_source_chunks(
        self, query: str, *, top_k: int = 8, filters: dict[str, Any] | None = None
    ) -> list[SourceChunkRecord]:
        chunks = self.source_chunks
        if filters:
            filtered: list[SourceChunkRecord] = []
            for chunk in chunks:
                keep = True
                for key, value in filters.items():
                    if key == "source_id":
                        if chunk.source_id != value:
                            keep = False
                            break
                    elif key == "channel":
                        if chunk.metadata.get("channel") != value:
                            keep = False
                            break
                    elif chunk.metadata.get(key) != value:
                        keep = False
                        break
                if keep:
                    filtered.append(chunk)
            chunks = filtered
        return self._search_chunks(query, chunks, top_k)

    def lookup_provision(
        self, provision_number: str, *, regulation: str | None = None
    ) -> list[SourceChunkRecord]:
        norm = re.sub(r"\s+", "", provision_number).lower()
        results: list[SourceChunkRecord] = []
        for chunk in self.source_chunks:
            if chunk.provision_number is None:
                continue
            if re.sub(r"\s+", "", chunk.provision_number).lower() != norm:
                continue
            if regulation:
                haystack = " ".join(
                    [chunk.regulation_name or "", chunk.source_title or ""]
                ).lower()
                if regulation.lower() not in haystack and not any(
                    part in haystack for part in regulation.lower().split()
                ):
                    continue
            results.append(chunk.model_copy(deep=True))
        return results

    def graph_query(self, query: GraphQuery) -> GraphResult:
        if not isinstance(query, GraphQuery):
            query = GraphQuery.model_validate(query)
        entity_norm = (query.entity or "").strip().lower()
        relations = {r.lower() for r in query.relations if r}
        matched_facts: list[GraphFact] = []
        matched_paths: list[GraphPath] = []

        def fact_matches(fact: GraphFact) -> bool:
            subject = fact.subject.lower()
            obj = fact.object.lower()
            if query.query_type == "provision_lookup":
                target = query.entity.strip().lower()
                return target and (
                    target in subject or target in obj or target in str(fact.metadata).lower()
                )
            if entity_norm and not (
                entity_norm == subject
                or entity_norm == obj
                or entity_norm in subject
                or entity_norm in obj
                or subject in entity_norm
                or obj in entity_norm
            ):
                # Also allow entity id stored in metadata.
                meta_values = " ".join(str(v).lower() for v in fact.metadata.values())
                if entity_norm not in meta_values:
                    return False
            if relations and fact.relation.lower() not in relations:
                return False
            if query.filters:
                for key, value in query.filters.items():
                    if key == "regulation":
                        if value and str(value).lower() not in str(fact.metadata).lower():
                            return False
                    elif key in fact.metadata and fact.metadata[key] != value:
                        return False
            return True

        for fact in self.graph_facts:
            if fact_matches(fact):
                matched_facts.append(fact.model_copy(deep=True))
        for path in self.graph_paths:
            path_text = " ".join(path.nodes).lower()
            if entity_norm and entity_norm not in path_text and not any(
                node.lower() in entity_norm for node in path.nodes
            ):
                continue
            if relations and not (relations & {r.lower() for r in path.relations}):
                continue
            matched_paths.append(path.model_copy(deep=True))
            matched_facts.extend(f.model_copy(deep=True) for f in path.facts)

        # Multi-hop traversal over adjacency when more than one hop is requested.
        if query.hops > 1 and entity_norm and self.graph_facts:
            frontier = {entity_norm}
            visited = {entity_norm}
            for _ in range(max(1, query.hops - 1)):
                next_frontier: set[str] = set()
                for fact in self.graph_facts:
                    s, o = fact.subject.lower(), fact.object.lower()
                    if s in frontier or o in frontier:
                        for candidate in (s, o):
                            if candidate not in visited:
                                visited.add(candidate)
                                next_frontier.add(candidate)
                        if fact not in matched_facts:
                            matched_facts.append(fact.model_copy(deep=True))
                frontier = next_frontier
                if not frontier:
                    break
        # Deduplicate facts.
        dedup: list[GraphFact] = []
        seen: set[tuple[str, str, str]] = set()
        for fact in matched_facts:
            key = (fact.subject, fact.relation, fact.object)
            if key not in seen:
                seen.add(key)
                dedup.append(fact)
        return GraphResult(facts=dedup[: query.limit], paths=matched_paths[: query.limit])

    def list_sources(self) -> list[dict[str, Any]]:
        return [dict(source) for source in self.sources]

    def get_source(self, source_id: str) -> dict[str, Any] | None:
        for source in self.sources:
            if str(_first(source.get("id"), source.get("source_id"), "")) == source_id:
                return dict(source)
        return None

    def list_source_documents(self) -> list[dict[str, Any]]:
        return [dict(doc) for doc in self.source_documents]
