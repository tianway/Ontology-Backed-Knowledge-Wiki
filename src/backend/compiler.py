"""Wiki 编译器：来源页面与跨来源概念/流程页面。

设计规则：

* 每个成功解析的已导入文档对应一个来源页面；条款结构化地保留在该法规来源页面内。
* 跨来源的概念/流程/场景页面来自显式实体目录（``data/catalog/entities.yaml``）
  和/或来源元数据中的 ``concepts``/``procedures`` 条目。编译器绝不编造法律文本：
  每条断言都逐字复制自来源条款/分块，并附带证据
  （source_id + 位置 + 摘录）。
* 相互冲突的断言分别保留，并标记 ``status: conflict`` 和 ``conflicts_with``；
  绝不合并为一条陈述。
* 生成的章节包裹在 ``<!-- okw:generated:start:NAME -->`` 块中。
  生成块之外的人工编辑（例如 ``## 备注``）在重新编译时保留。
  输入未变化的页面不会被重写。
* 写入任何内容之前，所有生成的页面都会经过校验。
"""

from __future__ import annotations

import copy
import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError as PydanticValidationError

from . import COMPILER_VERSION, ONTOLOGY_VERSION
from .errors import CompileFailure, WikiValidationError
from .ids import (
    normalize_key,
    normalize_provision_number,
    sha256_text,
    slugify,
    stable_claim_id,
    stable_concept_id,
    stable_procedure_id,
    stable_regulation_id,
    stable_scenario_id,
)
from .ontology import (
    Claim,
    Provision,
    SourceLocation,
    Validity,
    normalize_jurisdiction,
    normalize_validity_status,
)
from .sources import SourceMetadata, SourceStore, utcnow_iso
from .wiki import (
    FrontmatterParseError,
    compute_generated_hash,
    compute_human_hash,
    extract_wikilinks,
    generated_block_markers,
    parse_markdown_text,
    render_markdown_page,
    replace_generated_block,
    validate_wiki,
)

GENERATED_BLOCK_RE = re.compile(
    r"<!--\s*okw:generated:start:([A-Za-z0-9_-]+)\s*-->.*?<!--\s*okw:generated:end:\1\s*-->",
    re.DOTALL,
)


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def _hash(value: Any) -> str:
    return sha256_text(_canonical(value))


# ---------------------------------------------------------------------------
# 目录模型
# ---------------------------------------------------------------------------


class ProvisionRefSpec(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    source_id: str
    provision_number: str | None = None
    provision_numbers: list[str] | None = None

    def numbers(self) -> list[str | None]:
        if self.provision_numbers:
            return list(self.provision_numbers)
        return [self.provision_number]


class ConflictTopicSpec(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    key: str
    topic: str | None = None
    provision_refs: list[ProvisionRefSpec] = Field(default_factory=list)


class ConceptSpec(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    title: str
    aliases: list[str] = Field(default_factory=list)
    summary: str | None = None
    jurisdiction: str | None = None
    source_ids: list[str] = Field(default_factory=list)
    provision_refs: list[ProvisionRefSpec] = Field(default_factory=list)
    related_concepts: list[str] = Field(default_factory=list)
    related_procedures: list[str] = Field(default_factory=list)
    conflict_topics: list[ConflictTopicSpec] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class ProcedureSpec(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    title: str
    summary: str | None = None
    jurisdiction: str | None = None
    source_ids: list[str] = Field(default_factory=list)
    provision_refs: list[ProvisionRefSpec] = Field(default_factory=list)
    steps: list[str] = Field(default_factory=list)
    requirements: list[str] = Field(default_factory=list)
    related_concepts: list[str] = Field(default_factory=list)
    regulation_ids: list[str] = Field(default_factory=list)
    conflict_topics: list[ConflictTopicSpec] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class ScenarioSpec(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    title: str
    description: str | None = None
    facts: list[str] = Field(default_factory=list)
    jurisdiction: str | None = None
    source_ids: list[str] = Field(default_factory=list)
    provision_refs: list[ProvisionRefSpec] = Field(default_factory=list)
    concept_titles: list[str] = Field(default_factory=list)
    procedure_titles: list[str] = Field(default_factory=list)
    regulation_ids: list[str] = Field(default_factory=list)


class Catalog(BaseModel):
    concepts: list[ConceptSpec] = Field(default_factory=list)
    procedures: list[ProcedureSpec] = Field(default_factory=list)
    scenarios: list[ScenarioSpec] = Field(default_factory=list)


def load_catalog(path: Path) -> Catalog:
    if not path.exists():
        return Catalog()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise CompileFailure(f"无法读取实体目录 {path}：{exc}", stage="compile", file=str(path)) from exc
    if not isinstance(raw, dict):
        raise CompileFailure("实体目录必须是 YAML 映射", stage="compile", file=str(path))
    try:
        return Catalog.model_validate(raw)
    except PydanticValidationError as exc:
        raise CompileFailure(
            f"实体目录 {path} 无效：{exc}",
            stage="compile",
            file=str(path),
        ) from exc


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------


def _validity_dict(meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": normalize_validity_status(meta.get("validity_status")),
        "effective_from": meta.get("effective_from"),
        "effective_to": meta.get("effective_to"),
    }


def _validity_text(validity: dict[str, Any]) -> str:
    status = validity.get("status") or "unknown"
    start = validity.get("effective_from") or "unknown"
    end = validity.get("effective_to")
    if end:
        return f"{status}；有效期 {start} 至 {end}"
    return f"{status}；自 {start} 起生效"


def _location_for_storage(location: dict[str, Any] | None, provision_number: str | None) -> dict[str, Any]:
    loc = {k: v for k, v in dict(location or {}).items() if v not in (None, "")}
    if provision_number and not loc.get("provision_number"):
        loc["provision_number"] = provision_number
    if not any(
        loc.get(k) not in (None, "")
        for k in (
            "page",
            "page_end",
            "heading",
            "section",
            "paragraph",
            "provision_number",
            "char_start",
            "char_end",
            "line_start",
            "line_end",
            "description",
        )
    ):
        loc["description"] = "文档"
    return loc


def _location_text(loc: dict[str, Any]) -> str:
    try:
        return SourceLocation.model_validate(loc).location_text()
    except Exception:
        return ", ".join(f"{k}={v}" for k, v in loc.items()) or "文档"


def _slug_page_path(kind: str, title: str) -> str:
    return f"{kind}s/{slugify(title, fallback_prefix=kind[:-1])}.md"


def _link_target(page_path: str) -> str:
    return page_path[:-3] if page_path.endswith(".md") else page_path


def _normalize_meta_concepts(meta: dict[str, Any], kind: str) -> list[dict[str, Any]]:
    items = meta.get(kind) or []
    out: list[dict[str, Any]] = []
    if not isinstance(items, list):
        return out
    for item in items:
        if isinstance(item, str) and item.strip():
            out.append({"title": item.strip()})
        elif isinstance(item, dict):
            title = item.get("title") or item.get("name")
            if title and str(title).strip():
                entry = dict(item)
                entry["title"] = str(title).strip()
                out.append(entry)
    return out


def _refs_from_item(item: dict[str, Any], source_id: str) -> list[ProvisionRefSpec]:
    refs: list[ProvisionRefSpec] = []
    if item.get("provision_refs"):
        for raw in item["provision_refs"]:
            if isinstance(raw, dict):
                payload = dict(raw)
                payload.setdefault("source_id", source_id)
                refs.append(ProvisionRefSpec.model_validate(payload))
            elif isinstance(raw, str):
                refs.append(ProvisionRefSpec(source_id=source_id, provision_number=raw))
    numbers = item.get("provision_numbers")
    if isinstance(numbers, list):
        for number in numbers:
            refs.append(ProvisionRefSpec(source_id=source_id, provision_number=str(number)))
    elif item.get("provision_number"):
        refs.append(ProvisionRefSpec(source_id=source_id, provision_number=str(item["provision_number"])))
    if not refs:
        refs.append(ProvisionRefSpec(source_id=source_id, provision_number=None))
    return refs


def _merge_specs(catalog: Catalog, metas: dict[str, dict[str, Any]]) -> tuple[list[ConceptSpec], list[ProcedureSpec], list[ScenarioSpec]]:
    concepts: dict[str, ConceptSpec] = {}
    procedures: dict[str, ProcedureSpec] = {}

    def merge_refs(existing: list[ProvisionRefSpec], new: list[ProvisionRefSpec]) -> list[ProvisionRefSpec]:
        seen = {(r.source_id, r.provision_number, tuple(r.provision_numbers or [])) for r in existing}
        out = list(existing)
        for ref in new:
            key = (ref.source_id, ref.provision_number, tuple(ref.provision_numbers or []))
            if key not in seen:
                out.append(ref)
                seen.add(key)
        return out

    for spec in catalog.concepts:
        key = normalize_key(spec.title)
        if key in concepts:
            raise CompileFailure(f"目录中存在重复的概念标题：{spec.title!r}", stage="compile")
        concepts[key] = spec.model_copy(deep=True)
    for spec in catalog.procedures:
        key = normalize_key(spec.title)
        if key in procedures:
            raise CompileFailure(f"目录中存在重复的流程标题：{spec.title!r}", stage="compile")
        procedures[key] = spec.model_copy(deep=True)

    for source_id, meta in metas.items():
        for item in _normalize_meta_concepts(meta, "concepts"):
            title = item["title"]
            key = normalize_key(title)
            refs = _refs_from_item(item, source_id)
            if key in concepts:
                spec = concepts[key]
                spec.provision_refs = merge_refs(spec.provision_refs, refs)
                if source_id not in spec.source_ids:
                    spec.source_ids.append(source_id)
                if item.get("summary") and not spec.summary:
                    spec.summary = str(item["summary"])
                for alias in item.get("aliases") or []:
                    if str(alias) not in spec.aliases:
                        spec.aliases.append(str(alias))
                for tag in item.get("tags") or []:
                    if str(tag) not in spec.tags:
                        spec.tags.append(str(tag))
            else:
                concepts[key] = ConceptSpec(
                    title=title,
                    summary=item.get("summary"),
                    aliases=[str(a) for a in (item.get("aliases") or [])],
                    jurisdiction=item.get("jurisdiction"),
                    source_ids=[source_id],
                    provision_refs=refs,
                    related_concepts=[str(x) for x in (item.get("related_concepts") or [])],
                    related_procedures=[str(x) for x in (item.get("related_procedures") or [])],
                    tags=[str(t) for t in (item.get("tags") or [])],
                )
        for item in _normalize_meta_concepts(meta, "procedures"):
            title = item["title"]
            key = normalize_key(title)
            refs = _refs_from_item(item, source_id)
            if key in procedures:
                spec = procedures[key]
                spec.provision_refs = merge_refs(spec.provision_refs, refs)
                if source_id not in spec.source_ids:
                    spec.source_ids.append(source_id)
                if item.get("summary") and not spec.summary:
                    spec.summary = str(item["summary"])
                for step in item.get("steps") or []:
                    if str(step) not in spec.steps:
                        spec.steps.append(str(step))
                for req in item.get("requirements") or []:
                    if str(req) not in spec.requirements:
                        spec.requirements.append(str(req))
                for rel in item.get("related_concepts") or []:
                    if str(rel) not in spec.related_concepts:
                        spec.related_concepts.append(str(rel))
            else:
                procedures[key] = ProcedureSpec(
                    title=title,
                    summary=item.get("summary"),
                    jurisdiction=item.get("jurisdiction"),
                    source_ids=[source_id],
                    provision_refs=refs,
                    steps=[str(s) for s in (item.get("steps") or [])],
                    requirements=[str(r) for r in (item.get("requirements") or [])],
                    related_concepts=[str(c) for c in (item.get("related_concepts") or [])],
                    tags=[str(t) for t in (item.get("tags") or [])],
                )
    return list(concepts.values()), list(procedures.values()), list(catalog.scenarios)


# ---------------------------------------------------------------------------
# 编译器
# ---------------------------------------------------------------------------


@dataclass
class CompileResult:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    skipped_sources: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    reasons: dict[str, str] = field(default_factory=dict)
    summary_path: str | None = None
    compiled_at: str = field(default_factory=utcnow_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "added": self.added,
            "updated": self.updated,
            "unchanged": self.unchanged,
            "removed": self.removed,
            "skipped_sources": self.skipped_sources,
            "warnings": self.warnings,
            "reasons": self.reasons,
            "summary_path": self.summary_path,
            "compiled_at": self.compiled_at,
        }

    def summary_markdown(self) -> str:
        lines = [
            "# Wiki 编译变更摘要",
            "",
            f"编译时间：{self.compiled_at}",
            "",
            f"- 新增：{len(self.added)}",
            f"- 更新：{len(self.updated)}",
            f"- 未变更：{len(self.unchanged)}",
            f"- 删除：{len(self.removed)}",
            f"- 跳过的失败来源：{len(self.skipped_sources)}",
            "",
        ]
        for title, items in (
            ("新增页面", self.added),
            ("更新页面", self.updated),
            ("删除页面", self.removed),
        ):
            lines.append(f"## {title}")
            lines.append("")
            if not items:
                lines.append("无。")
            else:
                for path in items:
                    reason = self.reasons.get(path)
                    lines.append(f"- `{path}`" + (f" — {reason}" if reason else ""))
            lines.append("")
        lines.append("## 跳过的来源")
        lines.append("")
        if not self.skipped_sources:
            lines.append("无。")
        else:
            for item in self.skipped_sources:
                lines.append(
                    f"- `{item.get('source_id')}` ({item.get('title')}) — parse_status="
                    f"{item.get('parse_status')}：{item.get('error') or '失败'}"
                )
        lines.append("")
        if self.warnings:
            lines.append("## 警告")
            lines.append("")
            for warning in self.warnings:
                lines.append(f"- {warning}")
            lines.append("")
        return "\n".join(lines)


class WikiCompiler:
    def __init__(self, settings: Any, *, active_ontology: dict[str, Any] | None = None) -> None:
        self.settings = settings
        self.store = SourceStore(settings)
        self.wiki_dir = settings.wiki_path
        self.active_ontology = active_ontology if active_ontology is not None else self._load_active_ontology()

    def _load_active_ontology(self) -> dict[str, Any]:
        path = getattr(self.settings, "ontologies_path", None)
        if path is None:
            return {}
        active_path = path / "active.json"
        try:
            raw = json.loads(active_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, ValueError):
            return {}
        return raw if isinstance(raw, dict) else {}

    def _ontology_metadata(self) -> dict[str, Any]:
        ontology_id = self.active_ontology.get("ontology_id")
        ontology_version = self.active_ontology.get("version")
        return {
            "scenario_ontology_id": ontology_id if isinstance(ontology_id, str) else None,
            "scenario_ontology_version": ontology_version
            if isinstance(ontology_version, str)
            else None,
        }

    def _ontology_fingerprint(self) -> dict[str, Any]:
        return {
            **self._ontology_metadata(),
            "schema_version": self.active_ontology.get("schema_version"),
            "entity_types": self.active_ontology.get("entity_types", []),
            "relations": self.active_ontology.get("relations", []),
            "core_entity_types": self.active_ontology.get("core_entity_types", []),
        }

    # --- 加载 --------------------------------------------------------------
    def _load_sources(self) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict]], dict[str, list[dict]], dict[str, str], dict[str, list[dict]]]:
        manifest = self.store.load_manifest()
        active_ontology_path = self.settings.ontologies_path / "active.json"
        source_scope: set[str] | None = None
        if active_ontology_path.exists():
            try:
                active_ontology = json.loads(active_ontology_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise CompileFailure(
                    f"无法读取活动本体资料关联：{exc}", stage="ontology"
                ) from exc
            if "source_ids" in active_ontology:
                raw_source_ids = active_ontology["source_ids"]
                if not isinstance(raw_source_ids, list) or not all(
                    isinstance(source_id, str) for source_id in raw_source_ids
                ):
                    raise CompileFailure(
                        "活动本体的 source_ids 必须是字符串数组。", stage="ontology"
                    )
                source_scope = set(raw_source_ids)
        metas: dict[str, dict[str, Any]] = {}
        provisions: dict[str, list[dict]] = {}
        chunks: dict[str, list[dict]] = {}
        texts: dict[str, str] = {}
        skipped: dict[str, list[dict]] = {}
        for source_id, raw_meta in manifest.get("sources", {}).items():
            if source_scope is not None and source_id not in source_scope:
                continue
            meta = self.store.load_source_meta(source_id) or raw_meta
            if meta.get("parse_status") not in {"ok", "partial"}:
                skipped[source_id] = [meta]
                continue
            metas[source_id] = meta
            provisions[source_id] = self.store.load_source_provisions(source_id)
            chunks[source_id] = self.store.load_source_chunks(source_id)
            text = self.store.load_source_text(source_id)
            if text is not None:
                texts[source_id] = text
        return metas, provisions, chunks, texts, skipped

    def _existing_pages(self) -> dict[str, str]:
        pages: dict[str, str] = {}
        if not self.wiki_dir.exists():
            return pages
        for path in sorted(self.wiki_dir.rglob("*.md")):
            rel = path.relative_to(self.wiki_dir).as_posix()
            if any(part.startswith(("_", ".")) for part in rel.split("/")):
                continue
            pages[rel] = path.read_text(encoding="utf-8")
        return pages

    # --- 来源页面构建 ------------------------------------------------------
    def _source_claims(
        self,
        meta: dict[str, Any],
        provisions: list[dict],
        chunks: list[dict],
    ) -> tuple[list[dict], list[dict]]:
        source_id = meta["source_id"]
        title = meta.get("title") or source_id
        validity = _validity_dict(meta)
        prov_records: list[dict] = []
        claims: list[dict] = []
        if provisions:
            for order, raw in enumerate(provisions, start=1):
                number = str(raw.get("number") or "").strip()
                text = str(raw.get("text") or "").strip()
                if not number or not text:
                    continue
                location = _location_for_storage(raw.get("location"), number)
                prov_id = Provision.create_id(
                    str(meta.get("regulation_id") or stable_regulation_id(title, jurisdiction=str(meta.get("jurisdiction") or ""))),
                    number,
                )
                prov_records.append(
                    {
                        "id": prov_id,
                        "regulation_id": str(meta.get("regulation_id") or stable_regulation_id(title, jurisdiction=str(meta.get("jurisdiction") or ""))),
                        "number": number,
                        "heading": raw.get("heading"),
                        "text": text,
                        "order": int(raw.get("order") or order),
                        "source_id": source_id,
                        "location": location,
                    }
                )
                claim_id = stable_claim_id(
                    text,
                    source_id,
                    provision_number=number,
                    location_key=_canonical(location),
                )
                claims.append(
                    {
                        "id": claim_id,
                        "text": text,
                        "status": "supported",
                        "source_id": source_id,
                        "provision_number": number,
                        "provision_id": prov_id,
                        "validity": validity,
                        "evidence": [
                            {
                                "source_id": source_id,
                                "provision_number": number,
                                "location": location,
                                "excerpt": text,
                                "source_title": title,
                                "regulation_name": title,
                                "official_url": meta.get("official_url"),
                            }
                        ],
                    }
                )
        else:
            for idx, chunk in enumerate(chunks):
                text = str(chunk.get("text") or "").strip()
                if not text:
                    continue
                number = chunk.get("provision_number")
                location = _location_for_storage(chunk.get("location"), number)
                claim_id = stable_claim_id(
                    text,
                    source_id,
                    provision_number=number,
                    location_key=_canonical(location),
                )
                claims.append(
                    {
                        "id": claim_id,
                        "text": text,
                        "status": "supported",
                        "source_id": source_id,
                        "provision_number": number,
                        "validity": validity,
                        "evidence": [
                            {
                                "source_id": source_id,
                                "provision_number": number,
                                "location": location,
                                "excerpt": text,
                                "source_title": title,
                                "regulation_name": title,
                                "official_url": meta.get("official_url"),
                            }
                        ],
                    }
                )
        return prov_records, claims

    def _build_source_page(
        self,
        meta: dict[str, Any],
        provisions: list[dict],
        claims: list[dict],
        related_concepts: list[tuple[str, str]],
        related_procedures: list[tuple[str, str]],
        related_scenarios: list[tuple[str, str]],
    ) -> tuple[dict[str, Any], str, dict[str, str], str]:
        source_id = meta["source_id"]
        title = str(meta.get("title") or source_id)
        regulation_id = stable_regulation_id(
            title,
            jurisdiction=str(meta.get("jurisdiction") or ""),
            effective_from=meta.get("effective_from"),
            publication_date=meta.get("publication_date"),
        )
        validity = _validity_dict(meta)
        concept_titles = sorted({t for t, _ in related_concepts})
        procedure_titles = sorted({t for t, _ in related_procedures})
        frontmatter: dict[str, Any] = {
            "id": source_id,
            "type": "source",
            "title": title,
            "ontology_version": ONTOLOGY_VERSION,
            **self._ontology_metadata(),
            "source_id": source_id,
            "regulation_id": regulation_id,
            "regulation_title": title,
            "document_type": meta.get("document_type") or "other",
            "jurisdiction": meta.get("jurisdiction") or "national",
            "issuing_authority": meta.get("issuing_authority"),
            "publication_date": meta.get("publication_date"),
            "effective_from": meta.get("effective_from"),
            "effective_to": meta.get("effective_to"),
            "validity_status": validity["status"],
            "validity": validity,
            "official_url": meta.get("official_url"),
            "local_file": meta.get("local_file"),
            "extracted_text": meta.get("extracted_text"),
            "sha256": meta.get("sha256"),
            "format": meta.get("format"),
            "origin": meta.get("origin"),
            "fetched_at": meta.get("fetched_at"),
            "imported_at": meta.get("imported_at"),
            "parse_status": meta.get("parse_status") or "ok",
            "ocr_status": meta.get("ocr_status") or "not_needed",
            "chunk_count": meta.get("chunk_count", 0),
            "provision_count": len(provisions),
            "concepts": concept_titles,
            "procedures": procedure_titles,
            "generated": True,
            "generated_by": COMPILER_VERSION,
            "provisions": provisions,
            "claims": claims,
            "wikilinks": [target for _, target in related_concepts + related_procedures + related_scenarios],
        }
        input_hash = _hash(
            {
                "kind": "source",
                "ontology_version": ONTOLOGY_VERSION,
                "scenario_ontology": self._ontology_fingerprint(),
                "compiler_version": COMPILER_VERSION,
                "meta": {
                    k: meta.get(k)
                    for k in (
                        "source_id",
                        "title",
                        "document_type",
                        "jurisdiction",
                        "issuing_authority",
                        "publication_date",
                        "effective_from",
                        "effective_to",
                        "validity_status",
                        "official_url",
                        "local_file",
                        "extracted_text",
                        "sha256",
                        "format",
                        "origin",
                        "fetched_at",
                        "imported_at",
                        "parse_status",
                        "ocr_status",
                        "chunk_count",
                    )
                },
                "provisions": provisions,
                "claims": claims,
                "related": frontmatter["wikilinks"],
            }
        )
        frontmatter["input_hash"] = input_hash

        metadata_lines = [
            f"- **发文机关**：{meta.get('issuing_authority') or '未知'}",
            f"- **发布日期**：{meta.get('publication_date') or '未知'}",
            f"- **效力**：{_validity_text(validity)}",
            f"- **官方 URL**：{meta.get('official_url') or '暂无（本地导入）'}",
            f"- **本地快照**：`{meta.get('local_file')}`",
            f"- **SHA-256**：`{meta.get('sha256')}`",
            f"- **解析 / OCR**：{meta.get('parse_status')} / {meta.get('ocr_status')}",
        ]
        if meta.get("rationale"):
            metadata_lines.append(f"- **发现理由**：{meta.get('rationale')}")

        prov_lines: list[str] = []
        if provisions:
            for prov in provisions:
                heading = f" — {prov['heading']}" if prov.get("heading") else ""
                prov_lines.append(f"### {prov['number']}{heading}\n\n{prov['text']}\n")
        else:
            prov_lines.append("_未检测到结构化条款；断言为分块级别。_\n")

        claim_lines: list[str] = []
        for claim in claims:
            loc_text = _location_text(claim["evidence"][0]["location"])
            claim_lines.append(
                f"- `{claim['id']}` {claim['text']} — [[sources/{source_id}|{title}]] ({loc_text})"
            )
        if not claim_lines:
            claim_lines.append("_未提取到断言。_")

        related_lines: list[str] = []
        for label, target in related_concepts + related_procedures + related_scenarios:
            related_lines.append(f"- [[{target}|{label}]]")
        if not related_lines:
            related_lines.append("_暂无跨来源概念或流程页面。_")

        body = "\n\n".join(
            [
                f"# {title}",
                replace_generated_block("", "metadata", "\n".join(metadata_lines)),
                replace_generated_block("", "provisions", "## 条款\n\n" + "\n".join(prov_lines)),
                replace_generated_block("", "claims", "## 断言\n\n" + "\n".join(claim_lines)),
                replace_generated_block("", "related", "## 相关页面\n\n" + "\n".join(related_lines)),
                "## 备注\n\n<!-- 在此填写人工备注；okw:generated 块之外的文本会在重新编译时保留。 -->",
            ]
        )
        blocks = {
            "metadata": "\n".join(metadata_lines),
            "provisions": "## 条款\n\n" + "\n".join(prov_lines),
            "claims": "## 断言\n\n" + "\n".join(claim_lines),
            "related": "## 相关页面\n\n" + "\n".join(related_lines),
        }
        return frontmatter, body, blocks, input_hash

    # --- 概念 / 流程 / 场景构建 ------------------------------------------
    def _collect_claims_for_refs(
        self,
        refs: list[ProvisionRefSpec],
        source_claims: dict[str, list[dict]],
        source_provisions: dict[str, dict[str, dict]],
        source_metas: dict[str, dict[str, Any]],
    ) -> tuple[list[dict], list[str]]:
        claims: list[dict] = []
        seen: set[str] = set()
        source_ids: list[str] = []
        for ref in refs:
            sid = ref.source_id
            if sid not in source_metas:
                raise CompileFailure(
                    f"目录引用了未知或失败的 source_id {sid!r}",
                    stage="compile",
                    field="provision_refs.source_id",
                )
            if sid not in source_ids:
                source_ids.append(sid)
            meta = source_metas[sid]
            for number in ref.numbers():
                if number is None:
                    selected = source_claims.get(sid, [])
                else:
                    norm = normalize_provision_number(number)
                    prov = source_provisions.get(sid, {}).get(norm)
                    if prov is None:
                        raise CompileFailure(
                            f"在来源 {sid!r} 中未找到条款 {number!r}",
                            stage="compile",
                            field="provision_refs.provision_number",
                        )
                    selected = [c for c in source_claims.get(sid, []) if normalize_provision_number(c.get("provision_number")) == norm]
                for claim in selected:
                    if claim["id"] in seen:
                        continue
                    seen.add(claim["id"])
                    enriched = copy.deepcopy(claim)
                    title = str(meta.get("title") or sid)
                    for ev in enriched.get("evidence", []):
                        ev.setdefault("source_title", title)
                        ev.setdefault("regulation_name", title)
                    claims.append(enriched)
        return claims, source_ids

    def _apply_conflicts(
        self,
        claims: list[dict],
        conflict_topics: list[ConflictTopicSpec],
        source_claims: dict[str, list[dict]],
        source_provisions: dict[str, dict[str, dict]],
        source_metas: dict[str, dict[str, Any]],
    ) -> list[dict]:
        """标记相互冲突的断言，但不合并它们。"""
        conflict_summaries: list[dict[str, Any]] = []
        claim_by_id = {claim["id"]: claim for claim in claims}
        for topic in conflict_topics:
            topic_claims, _ = self._collect_claims_for_refs(topic.provision_refs, source_claims, source_provisions, source_metas)
            # 同时把主题相关的断言也加入页面。
            for claim in topic_claims:
                if claim["id"] not in claim_by_id:
                    claims.append(claim)
                    claim_by_id[claim["id"]] = claim
            distinct_texts = {normalize_key(c["text"]) for c in topic_claims}
            if len(distinct_texts) <= 1:
                continue
            ids = [c["id"] for c in topic_claims]
            for claim in topic_claims:
                target = claim_by_id[claim["id"]]
                target["status"] = "conflict"
                target["conflict_group"] = topic.key
                target["conflicts_with"] = [other for other in ids if other != target["id"]]
            conflict_summaries.append({"key": topic.key, "topic": topic.topic or topic.key, "claim_ids": ids})
        return conflict_summaries

    def _claim_groups_by_source(self, claims: list[dict], source_metas: dict[str, dict[str, Any]]) -> list[tuple[dict[str, Any], list[dict]]]:
        grouped: dict[str, list[dict]] = {}
        order: list[str] = []
        for claim in claims:
            sid = claim.get("source_id") or (claim.get("evidence") or [{}])[0].get("source_id") or "unknown"
            if sid not in grouped:
                grouped[sid] = []
                order.append(sid)
            grouped[sid].append(claim)
        return [(source_metas.get(sid, {"source_id": sid, "title": sid}), grouped[sid]) for sid in order]

    def _render_claims_block(
        self,
        claims: list[dict],
        source_metas: dict[str, dict[str, Any]],
        conflicts: list[dict[str, Any]],
    ) -> str:
        lines: list[str] = ["## 断言与证据", ""]
        conflict_claim_ids = {cid for item in conflicts for cid in item["claim_ids"]}
        for meta, source_claims in self._claim_groups_by_source(claims, source_metas):
            sid = str(meta.get("source_id") or "")
            title = str(meta.get("title") or sid)
            validity = _validity_text(_validity_dict(meta))
            lines.append(f"### {title}")
            lines.append("")
            lines.append(f"_效力：{validity} · 来源：[[sources/{sid}|{title}]]_")
            lines.append("")
            normal_claims = [c for c in source_claims if c["id"] not in conflict_claim_ids]
            if not normal_claims:
                lines.append("_该来源暂无无冲突断言。_")
            for claim in normal_claims:
                ev = (claim.get("evidence") or [{}])[0]
                loc_text = _location_text(ev.get("location") or {})
                lines.append(
                    f"- `{claim['id']}` {claim['text']} — [[sources/{sid}|{title}]] ({loc_text})"
                )
            lines.append("")
        if conflicts:
            lines.append("## 冲突断言")
            lines.append("")
            lines.append(
                "以下断言相互冲突，已分别保留；请勿合并为一条陈述。"
            )
            lines.append("")
            for item in conflicts:
                lines.append(f"### 冲突主题：{item['topic']}（`{item['key']}`）")
                lines.append("")
                for cid in item["claim_ids"]:
                    claim = next((c for c in claims if c["id"] == cid), None)
                    if not claim:
                        continue
                    sid = claim.get("source_id") or (claim.get("evidence") or [{}])[0].get("source_id") or ""
                    meta = source_metas.get(str(sid), {})
                    title = str(meta.get("title") or sid)
                    ev = (claim.get("evidence") or [{}])[0]
                    loc_text = _location_text(ev.get("location") or {})
                    validity = _validity_text(_validity_dict(meta)) if meta else "unknown"
                    lines.append(
                        f"- `{claim['id']}` {claim['text']} — [[sources/{sid}|{title}]] ({loc_text})；效力：{validity}"
                    )
                lines.append("")
        if not claims:
            lines.append("_暂无可用的断言。_")
        return "\n".join(lines).rstrip()

    def _build_concept_page(
        self,
        spec: ConceptSpec,
        claims: list[dict],
        conflicts: list[dict[str, Any]],
        related_concepts: list[tuple[str, str]],
        related_procedures: list[tuple[str, str]],
        source_metas: dict[str, dict[str, Any]],
        source_ids: list[str],
        source_input_hashes: dict[str, str],
    ) -> tuple[str, dict[str, Any], str, dict[str, str], str]:
        page_path = _slug_page_path("concept", spec.title)
        concept_id = stable_concept_id(spec.title)
        summary = spec.summary or f"基于 {len(source_ids)} 个来源编译的跨来源概念。"
        jurisdiction = normalize_jurisdiction(spec.jurisdiction, default="both") or "both"
        frontmatter: dict[str, Any] = {
            "id": concept_id,
            "type": "concept",
            "title": spec.title,
            "ontology_version": ONTOLOGY_VERSION,
            **self._ontology_metadata(),
            "summary": summary,
            "jurisdiction": jurisdiction,
            "aliases": list(spec.aliases),
            "tags": list(spec.tags),
            "source_ids": sorted(source_ids),
            "related_concepts": [t for t, _ in related_concepts],
            "related_procedures": [t for t, _ in related_procedures],
            "generated": True,
            "generated_by": COMPILER_VERSION,
            "claims": claims,
            "wikilinks": [f"sources/{sid}" for sid in sorted(source_ids)]
            + [target for _, target in related_concepts + related_procedures],
        }
        input_hash = _hash(
            {
                "kind": "concept",
                "ontology_version": ONTOLOGY_VERSION,
                "scenario_ontology": self._ontology_fingerprint(),
                "compiler_version": COMPILER_VERSION,
                "spec": spec.model_dump(mode="json"),
                "claims": claims,
                "source_ids": sorted(source_ids),
                "source_hashes": {sid: source_input_hashes.get(sid, "") for sid in sorted(source_ids)},
                "related": frontmatter["wikilinks"],
            }
        )
        frontmatter["input_hash"] = input_hash
        claims_block = self._render_claims_block(claims, source_metas, conflicts)
        related_lines = [f"- [[{target}|{label}]]" for label, target in related_concepts + related_procedures]
        if not related_lines:
            related_lines.append("_暂无相关页面。_")
        blocks = {
            "summary": summary,
            "claims": claims_block,
            "related": "## 相关页面\n\n" + "\n".join(related_lines),
        }
        body = "\n\n".join(
            [
                f"# {spec.title}",
                replace_generated_block("", "summary", blocks["summary"]),
                replace_generated_block("", "claims", blocks["claims"]),
                replace_generated_block("", "related", blocks["related"]),
                "## 备注\n\n<!-- 在此填写人工备注；okw:generated 块之外的文本会在重新编译时保留。 -->",
            ]
        )
        return page_path, frontmatter, body, blocks, input_hash

    def _build_procedure_page(
        self,
        spec: ProcedureSpec,
        claims: list[dict],
        conflicts: list[dict[str, Any]],
        related_concepts: list[tuple[str, str]],
        source_metas: dict[str, dict[str, Any]],
        source_ids: list[str],
        source_input_hashes: dict[str, str],
    ) -> tuple[str, dict[str, Any], str, dict[str, str], str]:
        page_path = _slug_page_path("procedure", spec.title)
        procedure_id = stable_procedure_id(spec.title)
        summary = spec.summary or f"基于 {len(source_ids)} 个来源编译的跨来源流程。"
        jurisdiction = normalize_jurisdiction(spec.jurisdiction, default="both") or "both"
        frontmatter: dict[str, Any] = {
            "id": procedure_id,
            "type": "procedure",
            "title": spec.title,
            "ontology_version": ONTOLOGY_VERSION,
            **self._ontology_metadata(),
            "summary": summary,
            "jurisdiction": jurisdiction,
            "source_ids": sorted(source_ids),
            "steps": list(spec.steps),
            "requirements": list(spec.requirements),
            "related_concepts": [t for t, _ in related_concepts],
            "regulation_ids": list(spec.regulation_ids),
            "tags": list(spec.tags),
            "generated": True,
            "generated_by": COMPILER_VERSION,
            "claims": claims,
            "wikilinks": [f"sources/{sid}" for sid in sorted(source_ids)]
            + [target for _, target in related_concepts],
        }
        input_hash = _hash(
            {
                "kind": "procedure",
                "ontology_version": ONTOLOGY_VERSION,
                "scenario_ontology": self._ontology_fingerprint(),
                "compiler_version": COMPILER_VERSION,
                "spec": spec.model_dump(mode="json"),
                "claims": claims,
                "source_ids": sorted(source_ids),
                "source_hashes": {sid: source_input_hashes.get(sid, "") for sid in sorted(source_ids)},
                "related": frontmatter["wikilinks"],
            }
        )
        frontmatter["input_hash"] = input_hash
        steps_lines = [f"{i}. {step}" for i, step in enumerate(spec.steps, start=1)] or ["_未记录步骤。_"]
        req_lines = [f"- {req}" for req in spec.requirements] or ["_未记录要求。_"]
        claims_block = self._render_claims_block(claims, source_metas, conflicts)
        related_lines = [f"- [[{target}|{label}]]" for label, target in related_concepts]
        if not related_lines:
            related_lines.append("_暂无相关页面。_")
        blocks = {
            "summary": summary,
            "steps": "## 步骤\n\n" + "\n".join(steps_lines) + "\n\n## 要求\n\n" + "\n".join(req_lines),
            "claims": claims_block,
            "related": "## 相关页面\n\n" + "\n".join(related_lines),
        }
        body = "\n\n".join(
            [
                f"# {spec.title}",
                replace_generated_block("", "summary", blocks["summary"]),
                replace_generated_block("", "steps", blocks["steps"]),
                replace_generated_block("", "claims", blocks["claims"]),
                replace_generated_block("", "related", blocks["related"]),
                "## 备注\n\n<!-- 在此填写人工备注；okw:generated 块之外的文本会在重新编译时保留。 -->",
            ]
        )
        return page_path, frontmatter, body, blocks, input_hash

    def _build_scenario_page(
        self,
        spec: ScenarioSpec,
        claims: list[dict],
        related_concepts: list[tuple[str, str]],
        related_procedures: list[tuple[str, str]],
        source_metas: dict[str, dict[str, Any]],
        source_ids: list[str],
        source_input_hashes: dict[str, str],
    ) -> tuple[str, dict[str, Any], str, dict[str, str], str]:
        page_path = _slug_page_path("scenario", spec.title)
        scenario_id = stable_scenario_id(spec.title)
        jurisdiction = normalize_jurisdiction(spec.jurisdiction, default="both") or "both"
        frontmatter: dict[str, Any] = {
            "id": scenario_id,
            "type": "scenario",
            "title": spec.title,
            "ontology_version": ONTOLOGY_VERSION,
            **self._ontology_metadata(),
            "description": spec.description or f"基于 {len(source_ids)} 个来源编译的虚构场景。",
            "facts": list(spec.facts),
            "jurisdiction": jurisdiction,
            "concept_titles": [t for t, _ in related_concepts],
            "procedure_titles": [t for t, _ in related_procedures],
            "regulation_ids": list(spec.regulation_ids),
            "source_ids": sorted(source_ids),
            "generated": True,
            "generated_by": COMPILER_VERSION,
            "claims": claims,
            "wikilinks": [f"sources/{sid}" for sid in sorted(source_ids)]
            + [target for _, target in related_concepts + related_procedures],
        }
        input_hash = _hash(
            {
                "kind": "scenario",
                "ontology_version": ONTOLOGY_VERSION,
                "scenario_ontology": self._ontology_fingerprint(),
                "compiler_version": COMPILER_VERSION,
                "spec": spec.model_dump(mode="json"),
                "claims": claims,
                "source_ids": sorted(source_ids),
                "source_hashes": {sid: source_input_hashes.get(sid, "") for sid in sorted(source_ids)},
                "related": frontmatter["wikilinks"],
            }
        )
        frontmatter["input_hash"] = input_hash
        facts_lines = [f"- {fact}" for fact in spec.facts] or ["_未记录事实。_"]
        claims_block = self._render_claims_block(claims, source_metas, [])
        related_lines = [f"- [[{target}|{label}]]" for label, target in related_concepts + related_procedures]
        if not related_lines:
            related_lines.append("_暂无相关页面。_")
        blocks = {
            "description": spec.description or "",
            "facts": "## 事实\n\n" + "\n".join(facts_lines),
            "claims": claims_block,
            "related": "## 相关页面\n\n" + "\n".join(related_lines),
        }
        body = "\n\n".join(
            [
                f"# {spec.title}",
                replace_generated_block("", "description", blocks["description"]),
                replace_generated_block("", "facts", blocks["facts"]),
                replace_generated_block("", "claims", blocks["claims"]),
                replace_generated_block("", "related", blocks["related"]),
                "## 备注\n\n<!-- 在此填写人工备注；okw:generated 块之外的文本会在重新编译时保留。 -->",
            ]
        )
        return page_path, frontmatter, body, blocks, input_hash

    # --- 合并人工编辑 ------------------------------------------------------
    def _merge_page(
        self,
        existing_text: str | None,
        new_frontmatter: dict[str, Any],
        new_body: str,
        blocks: dict[str, str],
    ) -> tuple[str, bool]:
        """将生成内容合并到现有页面，并保留人工编辑。

        返回 (rendered_text, human_edits_preserved)。
        """
        if existing_text is None:
            body = new_body
            frontmatter = dict(new_frontmatter)
            frontmatter["generated_hash"] = compute_generated_hash(frontmatter, body)
            frontmatter["human_hash"] = compute_human_hash(body)
            return render_markdown_page(frontmatter, body), False
        try:
            parsed = parse_markdown_text(existing_text)
        except FrontmatterParseError as exc:
            raise CompileFailure(
                f"无法将生成页面合并到 frontmatter 无效的现有页面：{exc}",
                stage="compile",
            ) from exc
        existing_fm = dict(parsed.frontmatter)
        existing_body = parsed.body
        generated_modified = existing_fm.get("generated_hash") != compute_generated_hash(existing_fm, existing_body)
        stored_human_hash = existing_fm.get("human_hash")
        human_modified = stored_human_hash is not None and stored_human_hash != compute_human_hash(existing_body)
        human_edits = generated_modified or human_modified
        # 保留人工维护的 frontmatter 键及额外字段。
        merged_fm = dict(new_frontmatter)
        for key, value in existing_fm.items():
            if key in {"generated_hash", "human_hash", "input_hash"}:
                continue
            if key not in merged_fm:
                merged_fm[key] = value
            elif key in {"aliases", "tags"} and isinstance(value, list) and isinstance(merged_fm.get(key), list):
                merged_fm[key] = list(dict.fromkeys([*merged_fm[key], *value]))
        if human_edits or existing_fm.get("human_edited"):
            merged_fm["human_edited"] = True
        else:
            merged_fm.pop("human_edited", None)
        merged_body = existing_body
        # 移除不再生成的历史生成块。
        new_names = set(blocks)
        for match in list(GENERATED_BLOCK_RE.finditer(merged_body)):
            name = match.group(1)
            if name not in new_names:
                merged_body = merged_body.replace(match.group(0), "")
        for name, content in blocks.items():
            merged_body = replace_generated_block(merged_body, name, content)
        merged_body = re.sub(r"\n{3,}", "\n\n", merged_body).strip() + "\n"
        merged_fm["generated_hash"] = compute_generated_hash(merged_fm, merged_body)
        merged_fm["human_hash"] = compute_human_hash(merged_body)
        return render_markdown_page(merged_fm, merged_body), human_edits

    # --- 编译 --------------------------------------------------------------
    def compile(self, *, force: bool = False) -> CompileResult:
        result = CompileResult()
        metas, provisions_by_source, chunks_by_source, source_texts, skipped = self._load_sources()
        for sid, entries in skipped.items():
            meta = entries[0]
            result.skipped_sources.append(
                {
                    "source_id": sid,
                    "title": meta.get("title"),
                    "parse_status": meta.get("parse_status"),
                    "error": "; ".join(str(e.get("message")) for e in meta.get("errors", []) if isinstance(e, dict)) or "failed",
                }
            )
        manifest = self.store.load_manifest()
        existing_pages = self._existing_pages()
        catalog = load_catalog(self.settings.catalog_path)
        concept_specs, procedure_specs, scenario_specs = _merge_specs(catalog, metas)

        # 在内存中构建来源级条款与断言。
        source_provisions: dict[str, list[dict]] = {}
        source_claims: dict[str, list[dict]] = {}
        source_provision_index: dict[str, dict[str, dict]] = {}
        for sid, meta in metas.items():
            provs, claims = self._source_claims(meta, provisions_by_source.get(sid, []), chunks_by_source.get(sid, []))
            source_provisions[sid] = provs
            source_claims[sid] = claims
            source_provision_index[sid] = {
                normalize_provision_number(p["number"]): p for p in provs
            }

        # 目标页面：path -> (frontmatter, body, blocks, input_hash, reason, is_generated)
        desired: dict[str, dict[str, Any]] = {}

        # 预先计算概念/流程路径，用于生成相关链接。
        concept_paths: dict[str, str] = {}
        concept_titles_by_key: dict[str, str] = {}
        for spec in concept_specs:
            path = _slug_page_path("concept", spec.title)
            if path in concept_paths.values():
                raise CompileFailure(
                    f"概念页面路径冲突：{spec.title!r}（{path}）；请重命名该概念标题",
                    stage="compile",
                )
            concept_paths[normalize_key(spec.title)] = path
            concept_titles_by_key[normalize_key(spec.title)] = spec.title
        procedure_paths: dict[str, str] = {}
        for spec in procedure_specs:
            path = _slug_page_path("procedure", spec.title)
            if path in procedure_paths.values():
                raise CompileFailure(
                    f"流程页面路径冲突：{spec.title!r}（{path}）；请重命名该流程标题",
                    stage="compile",
                )
            procedure_paths[normalize_key(spec.title)] = path
        scenario_paths: dict[str, str] = {}
        for spec in scenario_specs:
            path = _slug_page_path("scenario", spec.title)
            scenario_paths[normalize_key(spec.title)] = path

        # 将来源映射到相关概念/流程/场景页面。
        related_for_source: dict[str, dict[str, list[tuple[str, str]]]] = {
            sid: {"concepts": [], "procedures": [], "scenarios": []} for sid in metas
        }

        # 构建概念页面。
        for spec in concept_specs:
            claims, ref_source_ids = self._collect_claims_for_refs(
                spec.provision_refs, source_claims, source_provision_index, metas
            )
            conflicts = self._apply_conflicts(claims, spec.conflict_topics, source_claims, source_provision_index, metas)
            source_ids = sorted({*spec.source_ids, *ref_source_ids, *[c.get("source_id") for c in claims if c.get("source_id")]})
            for sid in source_ids:
                if sid not in metas:
                    raise CompileFailure(
                        f"概念 {spec.title!r} 引用了未知的 source_id {sid!r}",
                        stage="compile",
                        field="concept.source_ids",
                    )
            related_concepts: list[tuple[str, str]] = []
            for title in spec.related_concepts:
                key = normalize_key(title)
                if key not in concept_paths:
                    raise CompileFailure(
                        f"概念 {spec.title!r} 引用了未知的相关概念 {title!r}",
                        stage="compile",
                        field="concept.related_concepts",
                    )
                related_concepts.append((concept_titles_by_key[key], _link_target(concept_paths[key])))
            related_procedures: list[tuple[str, str]] = []
            for title in spec.related_procedures:
                key = normalize_key(title)
                if key not in procedure_paths:
                    raise CompileFailure(
                        f"概念 {spec.title!r} 引用了未知的相关流程 {title!r}",
                        stage="compile",
                        field="concept.related_procedures",
                    )
                related_procedures.append((title, _link_target(procedure_paths[key])))
            page_path, fm, body, blocks, input_hash = self._build_concept_page(
                spec,
                claims,
                conflicts,
                related_concepts,
                related_procedures,
                metas,
                source_ids,
                {sid: _hash(metas[sid]) for sid in source_ids},
            )
            desired[page_path] = {
                "frontmatter": fm,
                "body": body,
                "blocks": blocks,
                "input_hash": input_hash,
                "reason": f"概念 {spec.title!r}",
                "generated": True,
            }
            for sid in source_ids:
                if sid in related_for_source:
                    related_for_source[sid]["concepts"].append((spec.title, _link_target(page_path)))

        # 构建流程页面。
        for spec in procedure_specs:
            claims, ref_source_ids = self._collect_claims_for_refs(
                spec.provision_refs, source_claims, source_provision_index, metas
            )
            conflicts = self._apply_conflicts(claims, spec.conflict_topics, source_claims, source_provision_index, metas)
            source_ids = sorted({*spec.source_ids, *ref_source_ids, *[c.get("source_id") for c in claims if c.get("source_id")]})
            for sid in source_ids:
                if sid not in metas:
                    raise CompileFailure(
                        f"流程 {spec.title!r} 引用了未知的 source_id {sid!r}",
                        stage="compile",
                        field="procedure.source_ids",
                    )
            related_concepts: list[tuple[str, str]] = []
            for title in spec.related_concepts:
                key = normalize_key(title)
                if key not in concept_paths:
                    raise CompileFailure(
                        f"流程 {spec.title!r} 引用了未知的相关概念 {title!r}",
                        stage="compile",
                        field="procedure.related_concepts",
                    )
                related_concepts.append((concept_titles_by_key[key], _link_target(concept_paths[key])))
            page_path, fm, body, blocks, input_hash = self._build_procedure_page(
                spec,
                claims,
                conflicts,
                related_concepts,
                metas,
                source_ids,
                {sid: _hash(metas[sid]) for sid in source_ids},
            )
            desired[page_path] = {
                "frontmatter": fm,
                "body": body,
                "blocks": blocks,
                "input_hash": input_hash,
                "reason": f"流程 {spec.title!r}",
                "generated": True,
            }
            for sid in source_ids:
                if sid in related_for_source:
                    related_for_source[sid]["procedures"].append((spec.title, _link_target(page_path)))

        # 构建场景页面。
        for spec in scenario_specs:
            claims, ref_source_ids = self._collect_claims_for_refs(
                spec.provision_refs, source_claims, source_provision_index, metas
            )
            source_ids = sorted({*spec.source_ids, *ref_source_ids, *[c.get("source_id") for c in claims if c.get("source_id")]})
            related_concepts = []
            for title in spec.concept_titles:
                key = normalize_key(title)
                if key not in concept_paths:
                    raise CompileFailure(
                        f"场景 {spec.title!r} 引用了未知的概念 {title!r}",
                        stage="compile",
                        field="scenario.concept_titles",
                    )
                related_concepts.append((concept_titles_by_key[key], _link_target(concept_paths[key])))
            related_procedures = []
            for title in spec.procedure_titles:
                key = normalize_key(title)
                if key not in procedure_paths:
                    raise CompileFailure(
                        f"场景 {spec.title!r} 引用了未知的流程 {title!r}",
                        stage="compile",
                        field="scenario.procedure_titles",
                    )
                related_procedures.append((title, _link_target(procedure_paths[key])))
            page_path, fm, body, blocks, input_hash = self._build_scenario_page(
                spec,
                claims,
                related_concepts,
                related_procedures,
                metas,
                source_ids,
                {sid: _hash(metas[sid]) for sid in source_ids},
            )
            desired[page_path] = {
                "frontmatter": fm,
                "body": body,
                "blocks": blocks,
                "input_hash": input_hash,
                "reason": f"场景 {spec.title!r}",
                "generated": True,
            }
            for sid in source_ids:
                if sid in related_for_source:
                    related_for_source[sid]["scenarios"].append((spec.title, _link_target(page_path)))

        # 构建来源页面。
        for sid, meta in metas.items():
            related = related_for_source.get(sid, {"concepts": [], "procedures": [], "scenarios": []})
            fm, body, blocks, input_hash = self._build_source_page(
                meta,
                source_provisions[sid],
                source_claims[sid],
                related["concepts"],
                related["procedures"],
                related["scenarios"],
            )
            page_path = f"sources/{sid}.md"
            desired[page_path] = {
                "frontmatter": fm,
                "body": body,
                "blocks": blocks,
                "input_hash": input_hash,
                "reason": f"来源 {sid}",
                "generated": True,
            }

        # 判断发生变化的页面并与现有页面合并。
        final_pages: dict[str, str] = dict(existing_pages)
        to_write: dict[str, str] = {}
        to_remove: list[str] = []
        for page_path in sorted(desired):
            item = desired[page_path]
            existing_text = existing_pages.get(page_path)
            if existing_text is not None and not force:
                try:
                    parsed_existing = parse_markdown_text(existing_text)
                except FrontmatterParseError:
                    parsed_existing = None
                if parsed_existing is not None and parsed_existing.frontmatter.get("input_hash") == item["input_hash"]:
                    result.unchanged.append(page_path)
                    continue
            rendered, human_edits = self._merge_page(existing_text, item["frontmatter"], item["body"], item["blocks"])
            if existing_text is None:
                result.added.append(page_path)
                result.reasons[page_path] = item["reason"]
            elif rendered == existing_text:
                result.unchanged.append(page_path)
                continue
            else:
                result.updated.append(page_path)
                reason = item["reason"]
                if human_edits:
                    reason += "（已保留生成块之外的人工编辑）"
                result.reasons[page_path] = reason
            final_pages[page_path] = rendered
            to_write[page_path] = rendered

        # 编译器不再生成的过期页面。
        stale_pages: dict[str, tuple[str, dict[str, Any]]] = {}
        for page_path, text in existing_pages.items():
            if page_path in desired:
                continue
            try:
                parsed_existing = parse_markdown_text(text)
            except FrontmatterParseError:
                continue
            fm = parsed_existing.frontmatter
            if not fm.get("generated") or not str(fm.get("generated_by") or "").startswith("compiler"):
                continue
            stale_pages[page_path] = (text, parsed_existing)

        removable: set[str] = set()
        kept_stale: dict[str, str] = {}
        for page_path, (_text, parsed_existing) in stale_pages.items():
            fm = parsed_existing.frontmatter
            unmodified = (
                fm.get("generated_hash") == compute_generated_hash(fm, parsed_existing.body)
                and fm.get("human_hash") in (None, compute_human_hash(parsed_existing.body))
                and not fm.get("human_edited")
            )
            if unmodified:
                removable.add(page_path)
            else:
                kept_stale[page_path] = "包含生成块之外的人工编辑"

        # 仍被其他保留页面链接的过期页面必须保留，
        # 否则生成的 Wiki 会出现损坏的 Wikilink。
        if removable:
            target_map: dict[str, str] = {}
            for page_path in removable:
                target_map[_link_target(page_path)] = page_path
                target_map[page_path.rsplit("/", 1)[-1][:-3]] = page_path
            changed = True
            while changed:
                changed = False
                for page_path, text in final_pages.items():
                    if page_path in removable:
                        continue
                    try:
                        parsed_page = parse_markdown_text(text)
                    except FrontmatterParseError:
                        continue
                    link_targets = [
                        link.target
                        for link in extract_wikilinks(parsed_page.body, body_start_line=parsed_page.body_start_line)
                    ]
                    for extra in parsed_page.frontmatter.get("wikilinks") or []:
                        if isinstance(extra, str):
                            link_targets.append(extra)
                    for raw_target in link_targets:
                        target = raw_target.split("#", 1)[0].strip().lstrip("/")
                        if target.endswith(".md"):
                            target = target[:-3]
                        stale_target = target_map.get(target)
                        if stale_target and stale_target in removable:
                            removable.discard(stale_target)
                            kept_stale[stale_target] = f"仍被 {page_path} 链接"
                            changed = True

        for page_path in sorted(kept_stale):
            result.warnings.append(
                f"保留过期生成页面 {page_path}，原因：{kept_stale[page_path]}"
            )
        for page_path in sorted(removable):
            final_pages.pop(page_path, None)
            to_remove.append(page_path)
            result.removed.append(page_path)
            result.reasons[page_path] = "不再由当前来源/目录生成"

        # 写入任何内容之前，先校验完整的最终 Wiki。
        validation = validate_wiki(
            None,
            pages_text=final_pages,
            sources_manifest=manifest,
            source_texts=source_texts,
        )
        if not validation.ok:
            raise WikiValidationError(validation.issues)

        # 原子写入发生变化的页面。
        self.wiki_dir.mkdir(parents=True, exist_ok=True)
        for page_path, text in to_write.items():
            target = self.wiki_dir / page_path
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(target.suffix + ".tmp")
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, target)
        for page_path in to_remove:
            target = self.wiki_dir / page_path
            if target.exists():
                target.unlink()

        # 写入人类可读的变更摘要。
        self.settings.manifests_path.mkdir(parents=True, exist_ok=True)
        summary_md = result.summary_markdown()
        summary_path = self.settings.manifests_path / "compile_summary.md"
        summary_path.write_text(summary_md, encoding="utf-8")
        (self.settings.manifests_path / "compile_summary.json").write_text(
            json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        result.summary_path = str(summary_path)
        return result


def compile_wiki(
    settings: Any,
    *,
    force: bool = False,
    active_ontology: dict[str, Any] | None = None,
) -> CompileResult:
    return WikiCompiler(settings, active_ontology=active_ontology).compile(force=force)
