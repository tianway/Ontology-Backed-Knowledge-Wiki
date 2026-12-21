"""场景驱动的候选本体生成、校验、人工审核与生效。

本模块在现有核心本体（:mod:`backend.ontology` 中的八类实体与允许关系）之上
提供一个受控的 POC 工作流：

* 用户提交业务场景，系统通过现有的 OpenAI 兼容 LLM 客户端生成结构化候选
  本体（实体类型、属性、关系）；
* 候选本体保存在 ``data/ontologies/candidates/<ontology_id>.json``，始终以
  ``pending`` 状态存在，生成与编辑都不会触碰活动本体
  （``data/ontologies/active.json``）；
* 候选结构可以自由编辑（包括保存暂时无效的草稿），但批准前会执行结构校验；
  只有校验通过的候选才能被批准并原子写入活动本体；
* 已批准并生效的本体只读，需要调整时应生成新的候选本体。
"""

from __future__ import annotations

import json
import re
import secrets
import shutil
import tempfile
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from . import ONTOLOGY_VERSION
from .config import Settings
from .errors import BackendError, NotFoundError, ValidationFailure
from .llm_client import OpenAICompatibleChatClient, parse_json_response
from .ontology import (
    ENTITY_TYPES,
    RELATION_DESCRIPTIONS,
    RELATION_SPECS,
    is_allowed_relation,
)
from .sources import FileLock, atomic_write_text, utcnow_iso

ONTOLOGY_GENERATION_PROMPT_VERSION = "ontology-gen-v1"
ONTOLOGY_CANDIDATE_SCHEMA_VERSION = "1.0"

PROPERTY_DATA_TYPES: tuple[str, ...] = (
    "string",
    "text",
    "integer",
    "number",
    "boolean",
    "date",
    "datetime",
    "enum",
    "reference",
)

_ENTITY_NAME_RE = re.compile(r"^[A-Z][A-Za-z0-9]{0,63}$")
_PROPERTY_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_RELATION_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")
_ONTOLOGY_ID_RE = re.compile(r"^onto_[a-f0-9]{6,32}$")


class OntologyValidationError(ValidationFailure):
    """候选本体结构校验失败（批准被拒绝）。"""

    code = "ONTOLOGY_VALIDATION_FAILED"

    def __init__(self, issues: list[dict[str, Any]], message: str | None = None) -> None:
        self.issues = list(issues)
        if message is None:
            summary = "；".join(
                str(issue.get("message") or "") for issue in self.issues[:5] if issue.get("message")
            )
            message = f"候选本体结构校验失败（{len(self.issues)} 个问题）：{summary}"
        super().__init__(message, stage="validation", details={"issues": self.issues})


class OntologyReadOnlyError(BackendError):
    """已批准并生效的本体不可再编辑。"""

    code = "ONTOLOGY_READ_ONLY"
    http_status = 409


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


def _as_text(value: Any, default: str = "") -> str:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on", "required"}:
        return True
    if text in {"0", "false", "no", "off", ""}:
        return False
    return default


def _as_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        cleaned = value.strip()
        return [cleaned] if cleaned else []
    if isinstance(value, (list, tuple, set)):
        out: list[str] = []
        for item in value:
            text = _as_text(item)
            if text:
                out.append(text)
        return out
    return []


class OntologyProperty(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    name: str = ""
    label: str = ""
    data_type: str = "string"
    description: str = ""
    required: bool = False
    enum_values: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _coerce_input(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "data_type" not in out and "type" in out:
            out["data_type"] = out.get("type")
        if "enum_values" not in out:
            for alias in ("values", "enum", "options"):
                if alias in out:
                    out["enum_values"] = out.get(alias)
                    break
        return out

    @field_validator("name", "label", "data_type", "description", mode="before")
    @classmethod
    def _clean_text(cls, value: Any) -> str:
        if value is None:
            return ""
        return _as_text(value)

    @field_validator("required", mode="before")
    @classmethod
    def _clean_required(cls, value: Any) -> bool:
        return _as_bool(value, False)

    @field_validator("enum_values", mode="before")
    @classmethod
    def _clean_enum_values(cls, value: Any) -> list[str]:
        return _as_str_list(value)


class OntologyEntityType(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    name: str = ""
    label: str = ""
    description: str = ""
    properties: list[OntologyProperty] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _coerce_input(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if out.get("properties") is None:
            out["properties"] = []
        return out

    @field_validator("name", "label", "description", mode="before")
    @classmethod
    def _clean_text(cls, value: Any) -> str:
        if value is None:
            return ""
        return _as_text(value)


class OntologyRelation(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    name: str = ""
    label: str = ""
    subject_type: str = ""
    object_type: str = ""
    description: str = ""

    @model_validator(mode="before")
    @classmethod
    def _coerce_input(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "subject_type" not in out:
            for alias in ("subject", "source_type", "from_type"):
                if alias in out:
                    out["subject_type"] = out.get(alias)
                    break
        if "object_type" not in out:
            for alias in ("object", "target_type", "to_type"):
                if alias in out:
                    out["object_type"] = out.get(alias)
                    break
        return out

    @field_validator("name", "label", "subject_type", "object_type", "description", mode="before")
    @classmethod
    def _clean_text(cls, value: Any) -> str:
        if value is None:
            return ""
        return _as_text(value)


class OntologyDocument(BaseModel):
    """候选/活动本体的持久化结构。"""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    ontology_id: str = ""
    name: str = ""
    scenario: str = ""
    description: str = ""
    status: Literal["pending", "approved"] = "pending"
    version: str = "0.1.0"
    base_ontology_version: str = ONTOLOGY_VERSION
    schema_version: str = ONTOLOGY_CANDIDATE_SCHEMA_VERSION
    core_entity_types: list[str] = Field(default_factory=list)
    entity_types: list[OntologyEntityType] = Field(default_factory=list)
    relations: list[OntologyRelation] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=utcnow_iso)
    updated_at: str = Field(default_factory=utcnow_iso)
    approved_at: str | None = None
    approved_by: str | None = None
    generated_by: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _coerce_input(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if isinstance(out.get("status"), str):
            out["status"] = out["status"].strip().lower() or "pending"
        if out.get("core_entity_types") is not None:
            out["core_entity_types"] = _as_str_list(out.get("core_entity_types"))
        return out

    @field_validator("ontology_id", "name", "scenario", "description", mode="before")
    @classmethod
    def _clean_text(cls, value: Any) -> str:
        if value is None:
            return ""
        return _as_text(value)


# ---------------------------------------------------------------------------
# 校验（复用核心本体模型）
# ---------------------------------------------------------------------------


def _issue(code: str, message: str, path: str = "") -> dict[str, Any]:
    item: dict[str, Any] = {"code": code, "message": message}
    if path:
        item["path"] = path
    return item


def validate_ontology_candidate(
    candidate: OntologyDocument | dict[str, Any],
) -> list[dict[str, Any]]:
    """校验候选本体结构，返回问题列表（空列表表示有效）。

    校验复用 :mod:`backend.ontology` 的核心实体类型与允许关系：自定义实体
    类型名称不能与核心类型冲突；关系端点必须引用已声明的自定义类型或
    ``core_entity_types`` 中的核心类型；复用核心关系名称时必须满足
    :func:`backend.ontology.is_allowed_relation` 的类型约束。
    """
    doc = candidate if isinstance(candidate, OntologyDocument) else OntologyDocument.model_validate(candidate)
    issues: list[dict[str, Any]] = []

    if not doc.name.strip():
        issues.append(_issue("missing_name", "本体名称不能为空。", "name"))
    if not doc.scenario.strip():
        issues.append(_issue("missing_scenario", "场景描述不能为空。", "scenario"))

    core_types = [str(item).strip() for item in doc.core_entity_types]
    if not core_types:
        issues.append(
            _issue(
                "missing_core_types",
                "至少需要引用一个核心本体实体类型（例如 Scenario、Procedure、Concept）。",
                "core_entity_types",
            )
        )
    seen_core: set[str] = set()
    declared_types: set[str] = set()
    for index, type_name in enumerate(core_types):
        path = f"core_entity_types[{index}]"
        if type_name not in ENTITY_TYPES:
            issues.append(
                _issue(
                    "unknown_core_type",
                    f"未知的核心实体类型 {type_name!r}；允许值：{', '.join(ENTITY_TYPES)}。",
                    path,
                )
            )
            continue
        if type_name in seen_core:
            issues.append(
                _issue("duplicate_core_type", f"核心实体类型 {type_name!r} 重复声明。", path)
            )
            continue
        seen_core.add(type_name)
        declared_types.add(type_name)

    custom_names: set[str] = set()
    if not doc.entity_types:
        issues.append(
            _issue("missing_entity_types", "候选本体至少需要定义一个场景实体类型。", "entity_types")
        )
    for index, entity in enumerate(doc.entity_types):
        base = f"entity_types[{index}]"
        name = entity.name.strip()
        if not name:
            issues.append(
                _issue("missing_entity_type_name", f"实体类型 #{index + 1} 缺少名称。", f"{base}.name")
            )
        else:
            if not _ENTITY_NAME_RE.match(name):
                issues.append(
                    _issue(
                        "invalid_entity_type_name",
                        f"实体类型名称 {name!r} 必须为 PascalCase 标识符"
                        "（字母开头，仅含字母和数字，例如 Applicant）。",
                        f"{base}.name",
                    )
                )
            if name in ENTITY_TYPES:
                issues.append(
                    _issue(
                        "reserved_core_type_name",
                        f"实体类型名称 {name!r} 与核心本体类型冲突；请通过 core_entity_types "
                        "引用核心类型，或为场景类型使用其他名称。",
                        f"{base}.name",
                    )
                )
            if name in custom_names:
                issues.append(
                    _issue("duplicate_entity_type", f"实体类型名称 {name!r} 重复。", f"{base}.name")
                )
            custom_names.add(name)
            if name not in ENTITY_TYPES:
                declared_types.add(name)
        if not entity.label.strip():
            issues.append(
                _issue(
                    "missing_entity_type_label",
                    f"实体类型 {name or index + 1} 缺少中文标签。",
                    f"{base}.label",
                )
            )

        property_names: set[str] = set()
        for prop_index, prop in enumerate(entity.properties):
            pbase = f"{base}.properties[{prop_index}]"
            prop_name = prop.name.strip()
            if not prop_name:
                issues.append(
                    _issue(
                        "missing_property_name",
                        f"实体类型 {name or index + 1} 的属性 #{prop_index + 1} 缺少名称。",
                        f"{pbase}.name",
                    )
                )
            else:
                if not _PROPERTY_NAME_RE.match(prop_name):
                    issues.append(
                        _issue(
                            "invalid_property_name",
                            f"属性名称 {prop_name!r} 必须为 snake_case 标识符"
                            "（小写字母开头，仅含小写字母、数字和下划线）。",
                            f"{pbase}.name",
                        )
                    )
                if prop_name in property_names:
                    issues.append(
                        _issue(
                            "duplicate_property",
                            f"实体类型 {name or index + 1} 中属性名称 {prop_name!r} 重复。",
                            f"{pbase}.name",
                        )
                    )
                property_names.add(prop_name)
            if not prop.label.strip():
                issues.append(
                    _issue(
                        "missing_property_label",
                        f"实体类型 {name or index + 1} 的属性 {prop_name or prop_index + 1} 缺少中文标签。",
                        f"{pbase}.label",
                    )
                )
            data_type = prop.data_type.strip().lower()
            if data_type not in PROPERTY_DATA_TYPES:
                issues.append(
                    _issue(
                        "invalid_property_data_type",
                        f"属性 {prop_name or prop_index + 1} 的数据类型 {prop.data_type!r} 不受支持；"
                        f"允许值：{', '.join(PROPERTY_DATA_TYPES)}。",
                        f"{pbase}.data_type",
                    )
                )
            elif data_type == "enum" and not [v for v in prop.enum_values if str(v).strip()]:
                issues.append(
                    _issue(
                        "missing_enum_values",
                        f"枚举属性 {prop_name or prop_index + 1} 至少需要一个枚举值。",
                        f"{pbase}.enum_values",
                    )
                )

    if not doc.relations:
        issues.append(_issue("missing_relations", "候选本体至少需要定义一个关系。", "relations"))
    seen_relations: set[str] = set()
    for index, relation in enumerate(doc.relations):
        rbase = f"relations[{index}]"
        rel_name = relation.name.strip()
        if not rel_name:
            issues.append(
                _issue("missing_relation_name", f"关系 #{index + 1} 缺少名称。", f"{rbase}.name")
            )
        else:
            if not _RELATION_NAME_RE.match(rel_name):
                issues.append(
                    _issue(
                        "invalid_relation_name",
                        f"关系名称 {rel_name!r} 必须为 UPPER_SNAKE_CASE 标识符"
                        "（大写字母开头，仅含大写字母、数字和下划线，例如 SUBMITS_APPLICATION）。",
                        f"{rbase}.name",
                    )
                )
            if rel_name in seen_relations:
                issues.append(
                    _issue("duplicate_relation", f"关系名称 {rel_name!r} 重复。", f"{rbase}.name")
                )
            seen_relations.add(rel_name)

        subject = relation.subject_type.strip()
        obj = relation.object_type.strip()
        for field_name, type_name in (("subject_type", subject), ("object_type", obj)):
            if not type_name:
                issues.append(
                    _issue(
                        f"missing_{field_name}",
                        f"关系 {rel_name or index + 1} 缺少 {field_name}。",
                        f"{rbase}.{field_name}",
                    )
                )
            elif type_name not in declared_types:
                issues.append(
                    _issue(
                        "unknown_relation_type",
                        f"关系 {rel_name or index + 1} 的 {field_name} 引用未声明的类型 {type_name!r}；"
                        "请先在实体类型或 core_entity_types 中声明。",
                        f"{rbase}.{field_name}",
                    )
                )
        if rel_name and rel_name in RELATION_SPECS and not is_allowed_relation(rel_name, subject, obj):
            expected = RELATION_SPECS[rel_name]
            issues.append(
                _issue(
                    "core_relation_mismatch",
                    f"关系 {rel_name} 属于核心本体关系，要求 ({expected[0]} -> {expected[1]})，"
                    f"实际为 ({subject or '?'} -> {obj or '?'})；"
                    "自定义关系请使用其他名称。",
                    f"{rbase}.name",
                )
            )
    return issues


def candidate_validation_payload(candidate: OntologyDocument) -> dict[str, Any]:
    issues = validate_ontology_candidate(candidate)
    return {"valid": not issues, "issues": issues}


def core_ontology_payload() -> dict[str, Any]:
    return {
        "core_ontology_version": ONTOLOGY_VERSION,
        "core_entity_types": list(ENTITY_TYPES),
        "core_relations": [
            {
                "name": name,
                "subject_type": spec[0],
                "object_type": spec[1],
                "description": RELATION_DESCRIPTIONS.get(name, ""),
            }
            for name, spec in RELATION_SPECS.items()
        ],
    }


# ---------------------------------------------------------------------------
# LLM 生成
# ---------------------------------------------------------------------------


def build_ontology_generation_messages(
    scenario: str,
    *,
    name_hint: str | None = None,
    source_materials: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    core_types = ", ".join(ENTITY_TYPES)
    core_relations = "; ".join(
        f"{name}({spec[0]}->{spec[1]})" for name, spec in RELATION_SPECS.items()
    )
    system = (
        "你是一个资料驱动的本体建模助手。"
        "以用户导入的业务资料为主要依据提取实体类型、属性与关系，业务场景描述只用于辅助理解资料用途。"
        "不得从场景描述臆造资料中没有依据的实体、属性或关系。"
        "供人工审核后再决定是否生效。"
        "只返回一个 JSON 对象，不要包含 Markdown 代码围栏或解释。"
        "实体类型 name 使用 PascalCase 英文标识符（例如 Applicant、Application），label 使用中文；"
        "属性 name 使用 snake_case，data_type 取值："
        + "|".join(PROPERTY_DATA_TYPES)
        + "；关系 name 使用 UPPER_SNAKE_CASE，subject_type/object_type 必须引用已声明的"
        "自定义实体类型或 core_entity_types 中的核心类型；"
        "不要复用核心本体关系名称（如 APPLIES_IN）来表示不同的语义；"
        "候选本体在被人工批准前不会生效。"
    )
    schema = (
        '{"name": "本体名称", "description": "本体说明", '
        '"core_entity_types": ["Scenario", "Procedure", "Concept"], '
        '"entity_types": [{"name": "Applicant", "label": "申请人", "description": "...", '
        '"properties": [{"name": "applicant_type", "label": "申请人类型", "data_type": "string", '
        '"description": "...", "required": true, "enum_values": []}]}], '
        '"relations": [{"name": "SUBMITS_APPLICATION", "label": "提交申请", '
        '"subject_type": "Applicant", "object_type": "Application", "description": "..."}]}'
    )
    materials = source_materials or []
    if not materials:
        raise ValidationFailure(
            "生成场景本体前，必须选择至少一份已导入资料。",
            stage="validation",
            field="source_ids",
        )
    user_parts = ["以下导入资料是本次建模的主要依据："]
    for material in materials:
        user_parts.extend([
            f"\n资料：{material.get('title', '未命名资料')}",
            f"来源编号：{material.get('source_id', '')}",
            f"正文：\n{material.get('text', '')}",
        ])
    user_parts.append(f"\n辅助业务场景描述：{scenario.strip()}")
    if name_hint and name_hint.strip():
        user_parts.append(f"期望本体名称（可选）：{name_hint.strip()}")
    user_parts.append(f"可复用的核心实体类型：{core_types}")
    user_parts.append(f"核心关系（仅在类型匹配时复用）：{core_relations}")
    user_parts.append(f"请返回如下结构的 JSON 对象：\n{schema}")
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n".join(user_parts)},
    ]


def _normalize_generated_candidate(
    parsed: dict[str, Any],
    *,
    scenario: str,
    name_hint: str | None,
    client_info: dict[str, Any],
) -> OntologyDocument:
    if not isinstance(parsed, dict):
        raise ValidationFailure("LLM 响应必须是一个 JSON 对象。", stage="validation")
    raw_entities = parsed.get("entity_types")
    raw_relations = parsed.get("relations")
    if not isinstance(raw_entities, list):
        raise ValidationFailure(
            "LLM 响应缺少 'entity_types' 列表，无法生成候选本体。",
            stage="validation",
            field="entity_types",
        )
    if not isinstance(raw_relations, list):
        raise ValidationFailure(
            "LLM 响应缺少 'relations' 列表，无法生成候选本体。",
            stage="validation",
            field="relations",
        )
    try:
        entity_types = [OntologyEntityType.model_validate(item) for item in raw_entities]
        relations = [OntologyRelation.model_validate(item) for item in raw_relations]
    except Exception as exc:
        raise ValidationFailure(
            f"LLM 响应中的候选本体结构无法解析：{exc}", stage="validation"
        ) from exc

    now = utcnow_iso()
    name = _as_text(parsed.get("name")) or (
        name_hint.strip() if isinstance(name_hint, str) and name_hint.strip() else ""
    )
    if not name:
        name = f"{scenario.strip()[:24]} 场景本体"
    return OntologyDocument(
        ontology_id=f"onto_{secrets.token_hex(6)}",
        name=name,
        scenario=scenario.strip(),
        description=_as_text(parsed.get("description")),
        status="pending",
        core_entity_types=_as_str_list(parsed.get("core_entity_types")),
        entity_types=entity_types,
        relations=relations,
        created_at=now,
        updated_at=now,
        generated_by={
            "provider": client_info.get("provider"),
            "model": client_info.get("model"),
            "base_url": client_info.get("base_url"),
            "prompt_version": ONTOLOGY_GENERATION_PROMPT_VERSION,
        },
    )


# ---------------------------------------------------------------------------
# 持久化：候选与活动本体隔离
# ---------------------------------------------------------------------------


class OntologyStore:
    """本地文件存储：``candidates/<id>.json`` 与 ``active.json`` 相互隔离。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.root = settings.ontologies_path
        self.candidates_dir = self.root / "candidates"
        self.active_path = self.root / "active.json"

    @property
    def lock(self) -> FileLock:
        return FileLock(self.settings.sync_path / "ontology.lock")

    def candidate_path(self, ontology_id: str) -> Path:
        if not isinstance(ontology_id, str) or not _ONTOLOGY_ID_RE.match(ontology_id.strip()):
            raise ValidationFailure(
                f"无效的本体标识符 {ontology_id!r}。",
                stage="validation",
                field="ontology_id",
            )
        return self.candidates_dir / f"{ontology_id.strip()}.json"

    @staticmethod
    def _write_json(path: Path, data: dict[str, Any]) -> None:
        atomic_write_text(
            path,
            json.dumps(data, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
        )

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any] | None:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            raise BackendError(f"无法读取本体文件 {path.name}：{exc}", stage="ontology") from exc
        if not isinstance(raw, dict):
            raise BackendError(f"本体文件 {path.name} 不是 JSON 对象。", stage="ontology")
        return raw

    def list_candidates(self) -> list[OntologyDocument]:
        if not self.candidates_dir.is_dir():
            return []
        docs: list[OntologyDocument] = []
        for path in sorted(self.candidates_dir.glob("*.json")):
            raw = self._read_json(path)
            if raw is None:
                continue
            try:
                docs.append(OntologyDocument.model_validate(raw))
            except Exception:
                # 跳过无法解析的历史文件，避免单个损坏文件阻塞整个列表。
                continue
        docs.sort(key=lambda item: (item.updated_at or "", item.ontology_id), reverse=True)
        return docs

    def get_candidate(self, ontology_id: str) -> OntologyDocument:
        path = self.candidate_path(ontology_id)
        raw = self._read_json(path)
        if raw is None:
            raise NotFoundError(
                f"未找到候选本体 {ontology_id!r}。", stage="ontology", field="ontology_id"
            )
        try:
            return OntologyDocument.model_validate(raw)
        except Exception as exc:
            raise BackendError(
                f"候选本体 {ontology_id!r} 数据损坏：{exc}", stage="ontology"
            ) from exc

    def save_candidate(self, doc: OntologyDocument) -> OntologyDocument:
        path = self.candidate_path(doc.ontology_id)
        self._write_json(path, doc.model_dump(mode="json"))
        return doc

    def get_active(self) -> OntologyDocument | None:
        raw = self._read_json(self.active_path)
        if raw is None:
            return None
        try:
            return OntologyDocument.model_validate(raw)
        except Exception as exc:
            raise BackendError(f"活动本体文件数据损坏：{exc}", stage="ontology") from exc

    def activate(self, doc: OntologyDocument) -> OntologyDocument:
        self._write_json(self.active_path, doc.model_dump(mode="json"))
        return doc


# ---------------------------------------------------------------------------
# 工作流函数
# ---------------------------------------------------------------------------


def _candidate_payload(doc: OntologyDocument, *, active_id: str | None) -> dict[str, Any]:
    payload = doc.model_dump(mode="json")
    payload["validation"] = candidate_validation_payload(doc)
    payload["is_active"] = bool(
        active_id and doc.ontology_id == active_id and doc.status == "approved"
    )
    payload["active_ontology_id"] = active_id
    return payload


def active_ontology_payload(store: OntologyStore) -> dict[str, Any]:
    active = store.get_active()
    return {
        "active": active is not None,
        "ontology": active.model_dump(mode="json") if active is not None else None,
        "active_ontology_id": active.ontology_id if active is not None else None,
        **core_ontology_payload(),
    }


def list_candidates_payload(store: OntologyStore) -> dict[str, Any]:
    active = store.get_active()
    active_id = active.ontology_id if active is not None else None
    return {
        "items": [_candidate_payload(doc, active_id=active_id) for doc in store.list_candidates()],
        "active_ontology_id": active_id,
    }


def get_candidate_payload(store: OntologyStore, ontology_id: str) -> dict[str, Any]:
    active = store.get_active()
    doc = store.get_candidate(ontology_id)
    return _candidate_payload(doc, active_id=active.ontology_id if active is not None else None)


def generate_candidate(
    settings: Settings,
    *,
    scenario: str,
    source_ids: list[str] | None = None,
    name: str | None = None,
    llm_client: Any | None = None,
) -> dict[str, Any]:
    if not isinstance(scenario, str) or not scenario.strip():
        raise ValidationFailure(
            "字段 'scenario' 必须为非空字符串。", stage="validation", field="scenario"
        )
    if name is not None and not isinstance(name, str):
        raise ValidationFailure(
            "字段 'name' 如果提供，必须为字符串。", stage="validation", field="name"
        )
    client = llm_client if llm_client is not None else OpenAICompatibleChatClient(settings)
    source_ids = source_ids or []
    if not source_ids:
        from .sources import SourceStore

        source_ids = [
            source.get("source_id")
            for source in SourceStore(settings).list_sources()
            if isinstance(source.get("source_id"), str)
        ]
    if not isinstance(source_ids, list) or not source_ids or not all(
        isinstance(source_id, str) and source_id.strip() for source_id in source_ids
    ):
        raise ValidationFailure(
            "请选择至少一份已导入资料。", stage="validation", field="source_ids"
        )
    from .sources import SourceStore

    source_store = SourceStore(settings)
    manifest_sources = source_store.load_manifest().get("sources", {})
    source_materials: list[dict[str, str]] = []
    for source_id in dict.fromkeys(source_ids):
        metadata = manifest_sources.get(source_id)
        text = source_store.load_source_text(source_id)
        if not isinstance(metadata, dict) or not isinstance(text, str) or not text.strip():
            raise ValidationFailure(
                f"所选资料 {source_id!r} 不存在或没有可用于建模的正文。",
                stage="validation",
                field="source_ids",
            )
        source_materials.append({
            "source_id": source_id,
            "title": str(metadata.get("title") or source_id),
            "text": text,
        })
    messages = build_ontology_generation_messages(
        scenario, name_hint=name, source_materials=source_materials
    )
    raw_text = client.chat(messages, json_mode=True)
    parsed = parse_json_response(raw_text)
    info = getattr(client, "info", {}) or {}
    if not isinstance(info, dict):
        info = {}
    doc = _normalize_generated_candidate(
        parsed, scenario=scenario, name_hint=name, client_info=info
    )
    store = OntologyStore(settings)
    with store.lock:
        active = store.get_active()
        active_id = active.ontology_id if active is not None else None
        doc = doc.model_copy(update={"source_ids": list(dict.fromkeys(source_ids))})
        store.save_candidate(doc)
    return _candidate_payload(doc, active_id=active_id)


def update_candidate(
    settings: Settings, ontology_id: str, patch: dict[str, Any]
) -> dict[str, Any]:
    if not isinstance(patch, dict):
        raise ValidationFailure("请求体必须是一个 JSON 对象。", stage="validation")
    store = OntologyStore(settings)
    with store.lock:
        doc = store.get_candidate(ontology_id)
        if doc.status == "approved":
            raise OntologyReadOnlyError(
                f"候选本体 {ontology_id!r} 已批准并生效，不能再编辑；请生成新的候选本体进行修改。",
                stage="ontology",
                field="ontology_id",
            )
        updates: dict[str, Any] = {}
        for field_name in ("name", "description", "scenario"):
            if field_name in patch:
                value = patch[field_name]
                if not isinstance(value, str):
                    raise ValidationFailure(
                        f"字段 {field_name!r} 必须为字符串。",
                        stage="validation",
                        field=field_name,
                    )
                updates[field_name] = value.strip()
        if "core_entity_types" in patch:
            raw_core = patch["core_entity_types"]
            if not isinstance(raw_core, list) or not all(isinstance(v, str) for v in raw_core):
                raise ValidationFailure(
                    "字段 'core_entity_types' 必须为字符串数组。",
                    stage="validation",
                    field="core_entity_types",
                )
            updates["core_entity_types"] = [v.strip() for v in raw_core]
        if "entity_types" in patch:
            raw_entities = patch["entity_types"]
            if not isinstance(raw_entities, list):
                raise ValidationFailure(
                    "字段 'entity_types' 必须为数组。",
                    stage="validation",
                    field="entity_types",
                )
            try:
                updates["entity_types"] = [
                    OntologyEntityType.model_validate(item) for item in raw_entities
                ]
            except Exception as exc:
                raise ValidationFailure(
                    f"字段 'entity_types' 结构无效：{exc}",
                    stage="validation",
                    field="entity_types",
                ) from exc
        if "relations" in patch:
            raw_relations = patch["relations"]
            if not isinstance(raw_relations, list):
                raise ValidationFailure(
                    "字段 'relations' 必须为数组。",
                    stage="validation",
                    field="relations",
                )
            try:
                updates["relations"] = [
                    OntologyRelation.model_validate(item) for item in raw_relations
                ]
            except Exception as exc:
                raise ValidationFailure(
                    f"字段 'relations' 结构无效：{exc}",
                    stage="validation",
                    field="relations",
                ) from exc
        if "source_ids" in patch:
            raw_source_ids = patch["source_ids"]
            if not isinstance(raw_source_ids, list) or not all(
                isinstance(source_id, str) and source_id.strip()
                for source_id in raw_source_ids
            ):
                raise ValidationFailure(
                    "字段 'source_ids' 必须为非空字符串数组。",
                    stage="validation",
                    field="source_ids",
                )
            from .sources import SourceStore

            available_ids = {
                source.get("source_id")
                for source in SourceStore(settings).list_sources()
                if isinstance(source.get("source_id"), str)
            }
            normalized_ids = list(dict.fromkeys(source_id.strip() for source_id in raw_source_ids))
            if not normalized_ids or any(source_id not in available_ids for source_id in normalized_ids):
                raise ValidationFailure(
                    "所选资料必须来自当前已导入资料。",
                    stage="validation",
                    field="source_ids",
                )
            updates["source_ids"] = normalized_ids
        updates["updated_at"] = utcnow_iso()
        updated = doc.model_copy(update=updates)
        if updated.status != "pending":
            updated = updated.model_copy(update={"status": "pending"})
        store.save_candidate(updated)
        active = store.get_active()
        return _candidate_payload(
            updated, active_id=active.ontology_id if active is not None else None
        )


def create_update_candidate(
    settings: Settings, source_ontology_id: str | None = None
) -> dict[str, Any]:
    """复制一个已批准场景本体为独立待审核版本。"""
    store = OntologyStore(settings)
    with store.lock:
        source = (
            store.get_candidate(source_ontology_id)
            if source_ontology_id
            else store.get_active()
        )
        if source is None:
            raise NotFoundError(
                "当前没有已批准的场景本体可供更新；请先生成并批准一个场景本体。",
                stage="ontology",
            )
        if source.status != "approved":
            raise ValidationFailure(
                "只有已批准的本体版本可以作为更新草稿的来源。",
                stage="ontology",
                field="ontology_id",
            )

        ontology_id = f"onto_{secrets.token_hex(6)}"
        version_parts = source.version.split(".")
        if len(version_parts) == 3 and all(part.isdigit() for part in version_parts):
            major, minor, patch = (int(part) for part in version_parts)
            next_version = f"{major}.{minor}.{patch + 1}"
        else:
            next_version = "0.1.0"
        now = utcnow_iso()
        generated_by = dict(source.generated_by)
        generated_by.update(
            {
                "source": "active_ontology_revision",
                "supersedes_ontology_id": source.ontology_id,
            }
        )
        draft = source.model_copy(
            update={
                "ontology_id": ontology_id,
                "status": "pending",
                "version": next_version,
                "created_at": now,
                "updated_at": now,
                "approved_at": None,
                "approved_by": None,
                "generated_by": generated_by,
            }
        )
        store.save_candidate(draft)
        active = store.get_active()
        return _candidate_payload(
            draft, active_id=active.ontology_id if active is not None else None
        )


def _restore_file(path: Path, previous: bytes | None) -> None:
    if previous is None:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(previous)


def _restore_directory(path: Path, backup: Path) -> None:
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
    if backup.exists():
        shutil.copytree(backup, path)


def _compile_and_publish_approved_candidate(
    settings: Settings,
    store: OntologyStore,
    approved: OntologyDocument,
    *,
    previous_active: bytes | None,
    previous_candidate: bytes | None,
) -> dict[str, Any]:
    """编译并发布已批准本体，失败时恢复本体与工作区 Wiki。"""
    backup_root = Path(tempfile.mkdtemp(prefix="okw-ontology-apply-"))
    wiki_backup = backup_root / "wiki"
    summary_backups: dict[Path, bytes | None] = {}
    if settings.wiki_path.exists():
        shutil.copytree(settings.wiki_path, wiki_backup)
    for name in ("compile_summary.json", "compile_summary.md"):
        path = settings.manifests_path / name
        summary_backups[path] = path.read_bytes() if path.exists() else None
    active_path = store.active_path
    candidate_path = store.candidate_path(approved.ontology_id)
    try:
        from .compiler import compile_wiki
        from .sync import SyncManager

        compiled = compile_wiki(
            settings,
            force=True,
            active_ontology=approved.model_dump(mode="json"),
        )
        synced = SyncManager(settings).rebuild_worktree(
            revision=f"ONTOLOGY:{approved.ontology_id}:{approved.version}",
            extra_meta={
                "ontology_revision": approved.ontology_id,
                "ontology_version": approved.version,
                "scenario_ontology_id": approved.ontology_id,
                "scenario_ontology_version": approved.version,
            },
            on_published=lambda: store.activate(approved),
        )
        store.activate(approved)
        return {
            "status": "published",
            "ontology_id": approved.ontology_id,
            "ontology_version": approved.version,
            "compile": {"ok": True, **compiled.to_dict()},
            "sync": synced.to_dict(),
        }
    except Exception:
        _restore_file(active_path, previous_active)
        _restore_file(candidate_path, previous_candidate)
        _restore_directory(settings.wiki_path, wiki_backup)
        for path, previous in summary_backups.items():
            _restore_file(path, previous)
        raise
    finally:
        shutil.rmtree(backup_root, ignore_errors=True)


def approve_candidate(
    settings: Settings,
    ontology_id: str,
    *,
    approved_by: str | None = None,
    apply: bool = False,
) -> dict[str, Any]:
    store = OntologyStore(settings)
    with store.lock:
        doc = store.get_candidate(ontology_id)
        issues = validate_ontology_candidate(doc)
        if issues:
            raise OntologyValidationError(issues)
        active_previous = store.active_path.read_bytes() if store.active_path.exists() else None
        candidate_path = store.candidate_path(ontology_id)
        candidate_previous = candidate_path.read_bytes() if candidate_path.exists() else None
        now = utcnow_iso()
        updates: dict[str, Any] = {
            "status": "approved",
            "approved_at": doc.approved_at or now,
            "updated_at": now,
        }
        if isinstance(approved_by, str) and approved_by.strip():
            updates["approved_by"] = approved_by.strip()
        elif not doc.approved_by:
            updates["approved_by"] = "human_reviewer"
        approved = doc.model_copy(update=updates)
        store.save_candidate(approved)
        payload = _candidate_payload(approved, active_id=approved.ontology_id)
        if apply:
            payload["deployment"] = _compile_and_publish_approved_candidate(
                settings,
                store,
                approved,
                previous_active=active_previous,
                previous_candidate=candidate_previous,
            )
        else:
            store.activate(approved)
        return payload
