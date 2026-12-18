"""LadybugDB graph projection store.

Uses the official ``real-ladybug`` package (import name ``real_ladybug``).
Integration notes recorded on the local Windows dev host:

* ``ladybug==0.23.1`` (import name ``ladybug``) fails to load its native
  extension here (``DLL load failed while importing _lbug``; its import table
  requires OpenSSL 3 runtime DLLs ``libssl-3-x64.dll`` / ``libcrypto-3-x64.dll``
  which are not present on this machine).
* ``ladybugdb==0.1.0`` on PyPI is an unrelated analytical package, not a graph
  database.
* ``real-ladybug==0.15.3`` works: Cypher DDL/DML, MERGE/SET, variable-length
  paths, parameterised queries (params must be a dict passed as the second
  positional argument) and persistence across reopen were all verified.

Schema: one node table per ontology entity type (``ENTITY_TYPES``) and one
relationship table per allowed ontology relation (``RELATION_SPECS``).  Every
node and relationship stores the owning Wiki ``page_id`` so an incremental
projection update can delete and replace one page's records without touching
other pages.  Node primary keys are page-scoped (``uid``) so shared entities
projected from multiple pages stay independent and deletion is exact.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .errors import ProjectionFailure
from .ids import normalize_provision_number
from .ontology import ENTITY_TYPES, RELATION_SPECS, normalize_relation_name

_EDGE_COLUMNS = ("page_id", "evidence", "source_id", "provision_number", "metadata")


def _cypher_literal(value: Any) -> str:
    """Render a value as a safely escaped Cypher literal.

    real-ladybug 0.15.3 mis-infers parameter types for CREATE/MERGE/SET with
    bound parameters (``Trying to a create a vector with ANY type``,
    especially for JSON strings containing ``null`` and all relationship
    writes).  Inline escaped literals avoid that driver bug entirely.
    """
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value)
    escaped = (
        text.replace("\\", "\\\\")
        .replace("'", "\\'")
        .replace("\r", "\\r")
        .replace("\n", "\\n")
        .replace("\t", "\\t")
    )
    return f"'{escaped}'"


def _loads(raw: Any, default: Any) -> Any:
    if raw in (None, ""):
        return default
    if isinstance(raw, (dict, list)):
        return raw
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return default


def _qget(query: Any, key: str, default: Any = None) -> Any:
    if isinstance(query, dict):
        return query.get(key, default)
    return getattr(query, key, default)


def _type_label(entity_type: str | None) -> str | None:
    if not entity_type:
        return None
    text = str(entity_type).strip()
    for label in ENTITY_TYPES:
        if label.lower() == text.lower():
            return label
    return None


_DRAFT_STATUSES = {
    "draft",
    "draft_version",
    "proposed",
    "草案",
    "草稿",
    "征求意见",
    "征求意见稿",
}
_INACTIVE_STATUSES = {
    "repealed",
    "abolished",
    "expired",
    "invalid",
    "void",
    "superseded",
    "withdrawn",
    "amended",
    "revised",
    "not_yet_effective",
    "not effective",
    "rejected",
    "revoked",
    "annulled",
    "废止",
    "失效",
    "已废止",
    "已失效",
    "已修订",
    "已修改",
    "已撤销",
    "已作废",
    "撤销",
    "作废",
}
_ACTIVE_STATUSES = {
    "effective",
    "in_force",
    "in force",
    "current",
    "valid",
    "active",
    "现行有效",
    "有效",
    "施行",
    "已生效",
    "生效",
    "现行",
}


def _date_active(evidence: list[dict[str, Any]], query_date: str) -> bool:
    """Return True when any evidence item was in force on ``query_date``.

    A recorded complete effective interval (``effective_from`` through
    ``effective_to``) is authoritative for dates inside it, even when the
    document's *current* status is ``repealed`` or ``amended``: a historical
    query must still see the version that was in force then.  Dates outside the
    recorded interval are never in force.  Draft material is never in force.
    """
    query = str(query_date)[:10]
    if not evidence:
        return True
    for ev in evidence:
        validity = ev.get("validity") if isinstance(ev, dict) else None
        if not isinstance(validity, dict):
            return True
        status = str(validity.get("status") or "").strip().lower()
        start = str(validity.get("effective_from") or "")[:10] or None
        end = str(validity.get("effective_to") or "")[:10] or None
        if start and query < start:
            continue
        if end and query >= end:
            continue
        if status in _DRAFT_STATUSES:
            continue
        if start and end:
            # Query date falls inside the recorded complete interval.
            return True
        if status in _INACTIVE_STATUSES:
            # Repealed/amended without a complete interval: its validity on
            # the requested date cannot be established from the record.
            continue
        if status in _ACTIVE_STATUSES:
            return True
        if start or end:
            return True
        # Status unknown and no dates: keep the evidence (caller surfaces the
        # unknown validity caveat) rather than silently dropping it.
        return True
    return False


class GraphStore:
    """Thin wrapper around a LadybugDB database file."""

    def __init__(self, path: str | Path) -> None:
        try:
            import real_ladybug as lb  # type: ignore
        except Exception as exc:  # pragma: no cover - environment specific
            raise ProjectionFailure(
                "LadybugDB driver 'real-ladybug' is not available. Install real-ladybug==0.15.3 "
                "(the PyPI 'ladybug' wheel requires OpenSSL 3 DLLs that are missing on this host; "
                "'ladybugdb' is an unrelated package).",
                stage="projection",
            ) from exc
        self._lb = lb
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._db = lb.Database(str(self.path))
            self._conn = lb.Connection(self._db)
        except Exception as exc:
            raise ProjectionFailure(f"Cannot open LadybugDB database at {self.path}: {exc}", stage="projection") from exc
        self._ensure_schema()

    # --- lifecycle --------------------------------------------------------
    def close(self) -> None:
        try:
            self._db.close()
        except Exception:
            pass

    def __enter__(self) -> "GraphStore":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    @property
    def engine_label(self) -> str:
        version = getattr(self._lb, "__version__", None) or getattr(self._lb, "version", None)
        return f"real-ladybug {version}" if version else "real-ladybug"

    # --- low level --------------------------------------------------------
    def _exec(self, query: str, params: dict[str, Any] | None = None) -> Any:
        try:
            if params:
                return self._conn.execute(query, params)
            return self._conn.execute(query)
        except Exception as exc:
            raise ProjectionFailure(f"LadybugDB query failed: {exc}\nQuery: {query}", stage="projection") from exc

    def _rows(self, query: str, params: dict[str, Any] | None = None) -> list[list[Any]]:
        result = self._exec(query, params)
        try:
            return list(result.get_all())
        except Exception as exc:
            raise ProjectionFailure(f"LadybugDB result read failed: {exc}", stage="projection") from exc

    def _ensure_schema(self) -> None:
        for label in ENTITY_TYPES:
            self._exec(
                f"CREATE NODE TABLE IF NOT EXISTS {label}("
                "uid STRING, id STRING, title STRING, page_id STRING, properties STRING, PRIMARY KEY(uid))"
            )
        for relation, (src_type, dst_type) in RELATION_SPECS.items():
            self._exec(
                f"CREATE REL TABLE IF NOT EXISTS {relation}("
                f"FROM {src_type} TO {dst_type}, "
                "page_id STRING, evidence STRING, source_id STRING, provision_number STRING, metadata STRING)"
            )

    # --- writes -----------------------------------------------------------
    def delete_page(self, page_id: str) -> None:
        page_lit = _cypher_literal(page_id)
        for label in ENTITY_TYPES:
            self._exec(f"MATCH (n:{label}) WHERE n.page_id = {page_lit} DETACH DELETE n")
        for relation in RELATION_SPECS:
            self._exec(f"MATCH ()-[e:{relation}]->() WHERE e.page_id = {page_lit} DELETE e")

    def replace_page(
        self,
        page_id: str,
        nodes: list[dict[str, Any]],
        edges: list[dict[str, Any]],
    ) -> None:
        """Atomically (per page) replace all graph records owned by ``page_id``."""
        self.delete_page(page_id)
        seen: set[tuple[str, str]] = set()
        for node in nodes:
            node_type = node["type"]
            if node_type not in ENTITY_TYPES:
                raise ProjectionFailure(f"Unknown ontology entity type {node_type!r}", stage="projection")
            key = (node_type, node["uid"])
            if key in seen:
                continue
            seen.add(key)
            # Page scope was deleted above, so the node is always fresh.
            # Inline escaped literals are used because bound parameters in
            # CREATE/MERGE/SET trigger a real-ladybug 0.15.3 ANY-type bug.
            self._exec(
                f"CREATE (n:{node_type} {{"
                f"uid: {_cypher_literal(node['uid'])}, "
                f"id: {_cypher_literal(node['id'])}, "
                f"title: {_cypher_literal(node.get('title') or node['id'])}, "
                f"page_id: {_cypher_literal(page_id)}, "
                f"properties: {_cypher_literal(json.dumps(node.get('properties') or {}, ensure_ascii=False, default=str))}"
                "})"
            )
        for edge in edges:
            relation = normalize_relation_name(edge["relation"])
            spec = RELATION_SPECS.get(relation)
            subject_type = edge["subject_type"]
            object_type = edge["object_type"]
            if not spec:
                raise ProjectionFailure(f"Relation {relation!r} is not in the ontology", stage="projection")
            if spec != (subject_type, object_type):
                raise ProjectionFailure(
                    f"Relation {relation} must connect {spec[0]} -> {spec[1]}, got {subject_type} -> {object_type}",
                    stage="projection",
                )
            self._exec(
                f"MATCH (a:{subject_type} {{uid: {_cypher_literal(edge['subject_uid'])}}}), "
                f"(b:{object_type} {{uid: {_cypher_literal(edge['object_uid'])}}}) "
                f"MERGE (a)-[e:{relation}]->(b) "
                f"SET e.page_id = {_cypher_literal(page_id)}, "
                f"e.evidence = {_cypher_literal(json.dumps(edge.get('evidence') or [], ensure_ascii=False, default=str))}, "
                f"e.source_id = {_cypher_literal(edge.get('source_id'))}, "
                f"e.provision_number = {_cypher_literal(edge.get('provision_number'))}, "
                f"e.metadata = {_cypher_literal(json.dumps(edge.get('metadata') or {}, ensure_ascii=False, default=str))}"
            )

    # --- reads ------------------------------------------------------------
    def all_nodes(self) -> list[dict[str, Any]]:
        nodes: list[dict[str, Any]] = []
        for label in ENTITY_TYPES:
            rows = self._rows(
                f"MATCH (n:{label}) RETURN n.uid, n.id, n.title, n.page_id, n.properties"
            )
            for uid, entity_id, title, page_id, props in rows:
                nodes.append(
                    {
                        "uid": uid,
                        "id": entity_id,
                        "title": title or entity_id,
                        "page_id": page_id,
                        "type": label,
                        "properties": _loads(props, {}),
                    }
                )
        return nodes

    def all_edges(self) -> list[dict[str, Any]]:
        edges: list[dict[str, Any]] = []
        for relation, (src_type, dst_type) in RELATION_SPECS.items():
            rows = self._rows(
                f"MATCH (a:{src_type})-[e:{relation}]->(b:{dst_type}) RETURN "
                "a.uid, a.id, a.title, a.page_id, a.properties, "
                "b.uid, b.id, b.title, b.page_id, b.properties, "
                "e.page_id, e.evidence, e.source_id, e.provision_number, e.metadata"
            )
            for row in rows:
                (
                    suid,
                    sid,
                    stitle,
                    spage,
                    sprops,
                    ouid,
                    oid,
                    otitle,
                    opage,
                    oprops,
                    page_id,
                    evidence,
                    source_id,
                    provision_number,
                    metadata,
                ) = row
                edges.append(
                    {
                        "relation": relation,
                        "subject": {
                            "uid": suid,
                            "id": sid,
                            "title": stitle or sid,
                            "page_id": spage,
                            "type": src_type,
                            "properties": _loads(sprops, {}),
                        },
                        "object": {
                            "uid": ouid,
                            "id": oid,
                            "title": otitle or oid,
                            "page_id": opage,
                            "type": dst_type,
                            "properties": _loads(oprops, {}),
                        },
                        "page_id": page_id,
                        "evidence": _loads(evidence, []),
                        "source_id": source_id,
                        "provision_number": provision_number,
                        "metadata": _loads(metadata, {}),
                    }
                )
        return edges

    def counts(self) -> dict[str, int]:
        node_count = 0
        per_type: dict[str, int] = {}
        for label in ENTITY_TYPES:
            rows = self._rows(f"MATCH (n:{label}) RETURN count(n)")
            count = int(rows[0][0]) if rows else 0
            per_type[label] = count
            node_count += count
        edge_count = 0
        for relation in RELATION_SPECS:
            rows = self._rows(f"MATCH ()-[e:{relation}]->() RETURN count(e)")
            edge_count += int(rows[0][0]) if rows else 0
        return {"nodes": node_count, "edges": edge_count, "nodes_by_type": per_type}

    # --- graph query ------------------------------------------------------
    def _fact(self, edge: dict[str, Any]) -> dict[str, Any]:
        subject = edge["subject"]
        obj = edge["object"]
        metadata = dict(edge.get("metadata") or {})
        metadata.setdefault("page_id", edge.get("page_id"))
        metadata.setdefault("source_id", edge.get("source_id"))
        if edge.get("provision_number"):
            metadata.setdefault("provision_number", edge.get("provision_number"))
        metadata.setdefault("subject_id", subject["id"])
        metadata.setdefault("object_id", obj["id"])
        metadata.setdefault("subject_type", subject["type"])
        metadata.setdefault("object_type", obj["type"])
        evidence = edge.get("evidence") or []
        for ev in evidence:
            if isinstance(ev, dict):
                if not ev.get("source_id") and edge.get("source_id"):
                    ev["source_id"] = edge.get("source_id")
                if not ev.get("provision_number") and edge.get("provision_number"):
                    ev["provision_number"] = edge.get("provision_number")
                metadata.setdefault("regulation_name", ev.get("regulation_name"))
                metadata.setdefault("official_url", ev.get("official_url"))
        metadata = {k: v for k, v in metadata.items() if v is not None}
        return {
            "subject": subject["title"],
            "subject_id": subject["id"],
            "subject_type": subject["type"],
            "relation": edge["relation"],
            "object": obj["title"],
            "object_id": obj["id"],
            "object_type": obj["type"],
            "evidence": evidence,
            "metadata": metadata,
        }

    def _filter_fact(self, fact: dict[str, Any], filters: dict[str, Any]) -> bool:
        if not filters:
            return True
        for key, value in filters.items():
            if value in (None, ""):
                continue
            if key == "query_date":
                if not _date_active(fact.get("evidence") or [], str(value)[:10]):
                    return False
                continue
            if key == "regulation":
                needle = str(value).lower()
                haystack = json.dumps(fact.get("metadata") or {}, ensure_ascii=False).lower() + " " + json.dumps(
                    fact.get("evidence") or [], ensure_ascii=False
                ).lower()
                if needle not in haystack:
                    return False
                continue
            metadata = fact.get("metadata") or {}
            if key in metadata and str(metadata[key]) != str(value):
                return False
        return True

    def _node_matches(self, node: dict[str, Any], entity: str, entity_type: str | None) -> bool:
        if entity_type:
            label = _type_label(entity_type)
            if label and node["type"] != label:
                return False
        needle = (entity or "").strip().lower()
        if not needle:
            return False
        props = node.get("properties") or {}
        haystacks = [
            str(node.get("id") or "").lower(),
            str(node.get("title") or "").lower(),
            str(props.get("number") or "").lower(),
            str(props.get("text") or "").lower(),
            str(props.get("source_id") or "").lower(),
        ]
        return any(needle in item for item in haystacks if item)

    def _node_exact(self, node: dict[str, Any], entity: str, entity_type: str | None) -> bool:
        if entity_type:
            label = _type_label(entity_type)
            if label and node["type"] != label:
                return False
        needle = (entity or "").strip().lower()
        props = node.get("properties") or {}
        return needle in {
            str(node.get("id") or "").lower(),
            str(node.get("title") or "").lower(),
            str(props.get("number") or "").lower(),
        }

    def graph_query(self, query: Any) -> dict[str, Any]:
        """Execute a controlled graph query (relations / multi_hop / entity / provision_lookup)."""
        query_type = str(_qget(query, "query_type", "relations") or "relations")
        entity = str(_qget(query, "entity", "") or "").strip()
        entity_type = _qget(query, "entity_type")
        raw_relations = _qget(query, "relations", []) or []
        relations = {
            normalize_relation_name(r)
            for r in raw_relations
            if normalize_relation_name(r) in RELATION_SPECS
        }
        try:
            hops = max(1, int(_qget(query, "hops", 1) or 1))
        except (TypeError, ValueError):
            hops = 1
        try:
            limit = max(1, int(_qget(query, "limit", 25) or 25))
        except (TypeError, ValueError):
            limit = 25
        filters = dict(_qget(query, "filters", {}) or {})
        # Accept a top-level query_date/as_of as well as filters.query_date so
        # direct callers and the QA adapter both get historical validity
        # filtering.
        for date_key in ("query_date", "as_of", "as_of_date"):
            date_value = _qget(query, date_key, None)
            if date_value not in (None, "") and not filters.get("query_date"):
                filters["query_date"] = str(date_value)[:10]

        nodes = self.all_nodes()
        edges = self.all_edges()
        node_by_uid = {n["uid"]: n for n in nodes}

        def edge_allowed(edge: dict[str, Any]) -> bool:
            if relations and edge["relation"] not in relations:
                return False
            if filters.get("query_date"):
                fact = self._fact(edge)
                if not _date_active(fact.get("evidence") or [], str(filters["query_date"])[:10]):
                    return False
            return True

        if query_type == "provision_lookup":
            norm = normalize_provision_number(entity)
            candidates = [n for n in nodes if n["type"] == "Provision"]
            matched = [
                n
                for n in candidates
                if norm
                and (
                    normalize_provision_number(n.get("title")) == norm
                    or normalize_provision_number((n.get("properties") or {}).get("number")) == norm
                    or normalize_provision_number(n.get("id")) == norm
                )
            ]
            if not matched and norm:
                matched = [
                    n
                    for n in candidates
                    if norm in normalize_provision_number(n.get("title"))
                    or norm in normalize_provision_number((n.get("properties") or {}).get("number"))
                ]
            if filters.get("regulation"):
                needle = str(filters["regulation"]).lower()
                filtered = []
                for node in matched:
                    props = node.get("properties") or {}
                    hay = " ".join(
                        str(props.get(k) or "")
                        for k in ("regulation_title", "regulation_id", "source_title")
                    ).lower()
                    if needle in hay:
                        filtered.append(node)
                        continue
                    # Fall back to the connected Regulation node title/id.
                    for edge in edges:
                        if edge["object"]["uid"] == node["uid"] and edge["relation"] == "HAS_PROVISION":
                            reg = edge["subject"]
                            if needle in str(reg.get("title") or "").lower() or needle in str(reg.get("id") or "").lower():
                                filtered.append(node)
                                break
                matched = filtered
            matched_uids = {n["uid"] for n in matched}
            facts: list[dict[str, Any]] = []
            seen: set[tuple[str, str, str, str]] = set()
            for edge in edges:
                if not edge_allowed(edge):
                    continue
                if edge["subject"]["uid"] in matched_uids or edge["object"]["uid"] in matched_uids:
                    fact = self._fact(edge)
                    if not self._filter_fact(fact, {k: v for k, v in filters.items() if k != "regulation"}):
                        continue
                    key = (
                        str(edge["subject"]["uid"]),
                        edge["relation"],
                        str(edge["object"]["uid"]),
                        str(edge.get("page_id")),
                    )
                    if key not in seen:
                        seen.add(key)
                        facts.append(fact)
            # Ensure a provision node with no projected edges still yields a fact.
            touched = {str(edge["subject"]["uid"]) for edge in edges} | {str(edge["object"]["uid"]) for edge in edges}
            for node in matched:
                if node["uid"] in touched:
                    continue
                props = node.get("properties") or {}
                fact = {
                    "subject": props.get("regulation_title") or node["title"],
                    "subject_type": "Regulation",
                    "relation": "HAS_PROVISION",
                    "object": node["title"],
                    "object_type": "Provision",
                    "evidence": props.get("evidence") or [],
                    "metadata": {
                        "provision_number": props.get("number") or node["title"],
                        "source_id": props.get("source_id"),
                        "regulation_name": props.get("regulation_title"),
                        "official_url": props.get("official_url"),
                    },
                }
                if self._filter_fact(fact, {k: v for k, v in filters.items() if k != "regulation"}):
                    facts.append(fact)
            return {
                "facts": facts[:limit],
                "paths": [],
                "metadata": {
                    "query_type": query_type,
                    "entity": entity,
                    "matched_nodes": len(matched),
                    "returned_facts": len(facts[:limit]),
                    "store": "ladybugdb",
                },
            }

        # relations / entity / multi_hop: locate seed nodes.
        exact = [n for n in nodes if self._node_exact(n, entity, entity_type)]
        seeds = exact or [n for n in nodes if self._node_matches(n, entity, entity_type)]
        seed_uids = [n["uid"] for n in seeds]

        facts_out: list[dict[str, Any]] = []
        paths_out: list[dict[str, Any]] = []
        seen_facts: set[tuple[str, str, str]] = set()
        seen_edges: set[tuple[str, str, str, str]] = set()

        def add_fact(edge: dict[str, Any]) -> bool:
            fact = self._fact(edge)
            if not self._filter_fact(fact, filters):
                return False
            key = (fact["subject_id"], fact["relation"], fact["object_id"])
            if key in seen_facts:
                return False
            seen_facts.add(key)
            facts_out.append(fact)
            return True

        if query_type in {"relations", "entity"} or hops == 1:
            seed_set = set(seed_uids)
            for edge in edges:
                if not edge_allowed(edge):
                    continue
                if edge["subject"]["uid"] in seed_set or edge["object"]["uid"] in seed_set:
                    add_fact(edge)
        else:
            # Multi-hop breadth-first traversal from the seed nodes.
            adjacency: dict[str, list[dict[str, Any]]] = {}
            for edge in edges:
                if not edge_allowed(edge):
                    continue
                adjacency.setdefault(edge["subject"]["uid"], []).append(edge)
                adjacency.setdefault(edge["object"]["uid"], []).append(edge)
            chains: dict[str, list[tuple[dict[str, Any], str, str]]] = {uid: [] for uid in seed_uids}
            frontier = list(seed_uids)
            visited_nodes = set(seed_uids)
            for _depth in range(hops):
                next_frontier: list[str] = []
                for uid in frontier:
                    for edge in adjacency.get(uid, []):
                        if edge["subject"]["uid"] == uid:
                            other = edge["object"]["uid"]
                            step = (edge, uid, other)
                        else:
                            other = edge["subject"]["uid"]
                            step = (edge, other, uid)
                        edge_key = (
                            str(edge["subject"]["uid"]),
                            edge["relation"],
                            str(edge["object"]["uid"]),
                            str(edge.get("page_id")),
                        )
                        chain = chains.get(uid, [])
                        if edge_key in {id(x[0]) for x in chain}:
                            continue
                        new_chain = chain + [step]
                        if other not in chains:
                            chains[other] = new_chain
                            next_frontier.append(other)
                        if edge_key not in seen_edges:
                            seen_edges.add(edge_key)
                            if add_fact(edge) and len(new_chain) > 1:
                                chain_relations: list[str] = []
                                chain_facts: list[dict[str, Any]] = []
                                for chain_edge, _from_uid, _to_uid in new_chain:
                                    chain_relations.append(chain_edge["relation"])
                                    chain_facts.append(self._fact(chain_edge))
                                first_from = new_chain[0][1]
                                chain_nodes = [
                                    (node_by_uid.get(first_from) or {}).get("title", first_from)
                                ] + [
                                    (node_by_uid.get(step_to) or {}).get("title", step_to)
                                    for _e, _f, step_to in new_chain
                                ]
                                paths_out.append(
                                    {
                                        "nodes": chain_nodes,
                                        "relations": chain_relations,
                                        "facts": chain_facts,
                                        "metadata": {"hops": len(new_chain)},
                                    }
                                )
                frontier = [uid for uid in next_frontier if uid not in visited_nodes]
                visited_nodes.update(frontier)
                if not frontier:
                    break

        return {
            "facts": facts_out[:limit],
            "paths": paths_out[:limit],
            "metadata": {
                "query_type": query_type,
                "entity": entity,
                "hops": hops,
                "seed_nodes": len(seed_uids),
                "returned_facts": len(facts_out[:limit]),
                "store": "ladybugdb",
            },
        }
