"""动态本体校验、证据溯源与 Wiki 页面服务。"""

from __future__ import annotations

import copy
import re
from datetime import date, datetime
from typing import Any

from fastapi import HTTPException
from psycopg.types.json import Jsonb

from .errors import NotFoundError, ValidationFailure
from .store import library, save, uid

ALLOWED_KINDS = {'string', 'number', 'boolean', 'date', 'datetime', 'enum', 'text', 'array', 'object'}
CARDINALITIES = {'one-one', 'one-many', 'many-one', 'many-many'}
EDIT = ('owner', 'editor')
REVIEW = ('owner', 'reviewer')
_WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]")
_WS_RE = re.compile(r"\s+")


def _norm_ws(value: str) -> str:
    return _WS_RE.sub('', value or '')


def _property_issues(prop: Any, where: str, *, nested: bool = False) -> list[str]:
    issues: list[str] = []
    if not isinstance(prop, dict):
        return [f'{where}: 属性必须为对象']
    pid = prop.get('id')
    if not isinstance(pid, str) or not pid.strip():
        issues.append(f'{where}.id: 属性标识必须唯一且非空')
    kind = prop.get('kind')
    if kind not in ALLOWED_KINDS:
        issues.append(f'{where}.kind: 不支持属性种类: {kind}')
        return issues
    if 'name' in prop and (not isinstance(prop['name'], str) or not prop['name'].strip()):
        issues.append(f'{where}.name: 属性显示名称不能为空')
    for flag in ('required', 'unique'):
        if flag in prop and not isinstance(prop[flag], bool):
            issues.append(f'{where}.{flag}: 必须为布尔值')
    if kind == 'enum':
        values = prop.get('values')
        if not isinstance(values, list) or not values:
            issues.append(f'{where}.values: 枚举属性需要候选值')
    minimum = prop.get('minimum')
    maximum = prop.get('maximum')
    if minimum is not None and (not isinstance(minimum, (int, float)) or isinstance(minimum, bool)):
        issues.append(f'{where}.minimum: 边界必须为数字')
        minimum = None
    if maximum is not None and (not isinstance(maximum, (int, float)) or isinstance(maximum, bool)):
        issues.append(f'{where}.maximum: 边界必须为数字')
        maximum = None
    if minimum is not None and maximum is not None and minimum > maximum:
        issues.append(f'{where}.minimum: 属性边界无效')
    if 'default' in prop:
        try:
            value = cast_value(prop, prop['default'])
            if kind == 'number':
                if minimum is not None and value < minimum:
                    raise ValueError('低于最小值')
                if maximum is not None and value > maximum:
                    raise ValueError('高于最大值')
        except Exception:
            issues.append(f'{where}.default: 默认值与属性类型或边界不匹配: {pid}')
    if kind == 'array':
        items = prop.get('items')
        if items is not None:
            if not isinstance(items, dict) or items.get('kind') not in ALLOWED_KINDS:
                issues.append(f'{where}.items: 数组元素定义无效')
            else:
                issues.extend(_property_issues(dict(items, id=items.get('id') or 'item'), f'{where}.items', nested=True))
        for bound in ('min_items', 'max_items'):
            value = prop.get(bound)
            if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 0):
                issues.append(f'{where}.{bound}: 必须为非负整数')
        if isinstance(prop.get('min_items'), int) and isinstance(prop.get('max_items'), int):
            if prop['min_items'] > prop['max_items']:
                issues.append(f'{where}.min_items: 数组边界无效')
    if kind == 'object':
        nested_props = prop.get('properties')
        if nested_props is not None:
            if not isinstance(nested_props, list):
                issues.append(f'{where}.properties: 对象属性必须为列表')
            else:
                seen: list[str] = []
                for index, child in enumerate(nested_props):
                    child_where = f'{where}.properties[{index}]'
                    issues.extend(_property_issues(child, child_where, nested=True))
                    if isinstance(child, dict) and isinstance(child.get('id'), str):
                        if child['id'] in seen:
                            issues.append(f'{child_where}.id: 属性标识重复: {child["id"]}')
                        seen.append(child['id'])
    return issues


def validate_schema(schema: Any) -> list[str]:
    """校验动态本体定义，返回问题列表（空列表表示有效）。"""
    issues: list[str] = []
    if not isinstance(schema, dict):
        return ['schema: 本体必须为对象']
    if not isinstance(schema.get('name'), str) or not schema['name'].strip():
        issues.append('name: 需要本体名称')
    types = schema.get('types')
    if not isinstance(types, list) or not types:
        issues.append('types: 至少定义一种实体类型')
        types = []
    relations = schema.get('relations', [])
    if not isinstance(relations, list):
        issues.append('relations: 关系必须为列表')
        relations = []
    type_ids: list[str] = []
    for ti, item in enumerate(types):
        where = f'types[{ti}]'
        if not isinstance(item, dict):
            issues.append(f'{where}: 实体类型必须为对象')
            continue
        tid = item.get('id')
        if not isinstance(tid, str) or not tid.strip():
            issues.append(f'{where}.id: 类型标识必须唯一且非空')
        elif tid in type_ids:
            issues.append(f'{where}.id: 类型标识重复: {tid}')
        else:
            type_ids.append(tid)
        if not isinstance(item.get('name'), str) or not item['name'].strip():
            issues.append(f'{where}.name: 实体类型显示名称不能为空')
        aliases = item.get('aliases')
        if aliases is not None and (
            not isinstance(aliases, list) or any(not isinstance(a, str) or not a.strip() for a in aliases)
        ):
            issues.append(f'{where}.aliases: 别名必须为非空字符串列表')
        props_list = item.get('properties', [])
        if not isinstance(props_list, list):
            issues.append(f'{where}.properties: 类型属性必须为列表')
            continue
        seen_props: list[str] = []
        for pi, prop in enumerate(props_list):
            pwhere = f'{where}.properties[{pi}]'
            issues.extend(_property_issues(prop, pwhere))
            if isinstance(prop, dict) and isinstance(prop.get('id'), str):
                if prop['id'] in seen_props:
                    issues.append(f'{pwhere}.id: 属性标识重复: {prop["id"]}')
                seen_props.append(prop['id'])
    all_relation_ids = [
        r.get('id') for r in relations if isinstance(r, dict) and isinstance(r.get('id'), str)
    ]
    seen_relations: list[str] = []
    for ri, rel in enumerate(relations):
        where = f'relations[{ri}]'
        if not isinstance(rel, dict):
            issues.append(f'{where}: 关系定义必须为对象')
            continue
        rid = rel.get('id')
        if not isinstance(rid, str) or not rid.strip():
            issues.append(f'{where}.id: 关系标识必须唯一且非空')
        elif rid in seen_relations:
            issues.append(f'{where}.id: 关系标识重复: {rid}')
        else:
            seen_relations.append(rid)
        if rel.get('source') not in type_ids:
            issues.append(f'{where}.source: 关系 {rid} 的端点类型不存在')
        if rel.get('target') not in type_ids:
            issues.append(f'{where}.target: 关系 {rid} 的端点类型不存在')
        if rel.get('cardinality', 'many-many') not in CARDINALITIES:
            issues.append(f'{where}.cardinality: 关系基数无效')
        inverse = rel.get('inverse')
        if inverse is not None and inverse not in all_relation_ids:
            issues.append(f'{where}.inverse: 反向关系不存在')
        rel_props = rel.get('properties')
        if rel_props is not None:
            if not isinstance(rel_props, list):
                issues.append(f'{where}.properties: 关系属性必须为列表')
            else:
                seen_rel_props: list[str] = []
                for pi, prop in enumerate(rel_props):
                    pwhere = f'{where}.properties[{pi}]'
                    issues.extend(_property_issues(prop, pwhere))
                    if isinstance(prop, dict) and isinstance(prop.get('id'), str):
                        if prop['id'] in seen_rel_props:
                            issues.append(f'{pwhere}.id: 属性标识重复: {prop["id"]}')
                        seen_rel_props.append(prop['id'])
    return issues


def _require_valid_schema(schema: Any) -> None:
    issues = validate_schema(schema)
    if issues:
        raise ValidationFailure('本体校验失败', stage='validation', details={'issues': issues})


def cast_value(prop: dict, value: Any) -> Any:
    """按动态属性定义校验并转换单个值。"""
    kind = prop.get('kind')
    pid = prop.get('id')
    if kind in ('string', 'text'):
        if not isinstance(value, str):
            raise ValueError(f'属性 {pid} 与 {kind} 不匹配')
        min_len = prop.get('min_length')
        max_len = prop.get('max_length')
        if min_len is not None and len(value) < min_len:
            raise ValueError(f'属性 {pid} 长度不足')
        if max_len is not None and len(value) > max_len:
            raise ValueError(f'属性 {pid} 长度超出上限')
        pattern = prop.get('pattern')
        if isinstance(pattern, str) and re.search(pattern, value) is None:
            raise ValueError(f'属性 {pid} 不符合格式约束')
        return value
    if kind == 'number':
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError(f'属性 {pid} 与 number 不匹配')
        if prop.get('integer'):
            if isinstance(value, float):
                if not value.is_integer():
                    raise ValueError(f'属性 {pid} 需要整数')
                value = int(value)
        minimum = prop.get('minimum')
        maximum = prop.get('maximum')
        if minimum is not None and value < minimum:
            raise ValueError(f'属性 {pid} 低于最小值 {minimum}')
        if maximum is not None and value > maximum:
            raise ValueError(f'属性 {pid} 高于最大值 {maximum}')
        return value
    if kind == 'boolean':
        if not isinstance(value, bool):
            raise ValueError(f'属性 {pid} 与 boolean 不匹配')
        return value
    if kind == 'date':
        if not isinstance(value, str):
            raise ValueError(f'属性 {pid} 与 date 不匹配')
        try:
            date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f'属性 {pid} 不是有效日期: {value}') from exc
        return value
    if kind == 'datetime':
        if not isinstance(value, str):
            raise ValueError(f'属性 {pid} 与 datetime 不匹配')
        try:
            datetime.fromisoformat(value.replace('Z', '+00:00'))
        except ValueError as exc:
            raise ValueError(f'属性 {pid} 不是有效时间: {value}') from exc
        return value
    if kind == 'enum':
        values = prop.get('values') or []
        if value not in values:
            raise ValueError(f'属性 {pid} 不在允许值内: {value}')
        return value
    if kind == 'array':
        if not isinstance(value, list):
            raise ValueError(f'属性 {pid} 与 array 不匹配')
        min_items = prop.get('min_items')
        max_items = prop.get('max_items')
        if min_items is not None and len(value) < min_items:
            raise ValueError(f'属性 {pid} 元素数量不足')
        if max_items is not None and len(value) > max_items:
            raise ValueError(f'属性 {pid} 元素数量超出上限')
        items = prop.get('items')
        if isinstance(items, dict):
            return [cast_value(dict(items, id=items.get('id') or pid), item) for item in value]
        return list(value)
    if kind == 'object':
        if not isinstance(value, dict):
            raise ValueError(f'属性 {pid} 与 object 不匹配')
        nested = prop.get('properties')
        if not isinstance(nested, list):
            return dict(value)
        return _apply_properties(nested, value, pid or 'object')
    raise ValueError(f'属性 {pid} 与 {kind} 不匹配')


def _apply_properties(defs: list[dict], values: dict, owner: str) -> dict:
    props = {
        p['id']: p
        for p in defs
        if isinstance(p, dict) and isinstance(p.get('id'), str)
    }
    if not isinstance(values, dict):
        raise ValueError(f'{owner} 属性必须为对象')
    unknown = [key for key in values if key not in props]
    if unknown:
        raise ValueError(f'{owner} 包含未定义属性: {", ".join(sorted(unknown))}')
    result: dict[str, Any] = {}
    for pid, pdef in props.items():
        if pid in values:
            result[pid] = cast_value(pdef, values[pid])
        elif 'default' in pdef:
            result[pid] = copy.deepcopy(pdef['default'])
        elif pdef.get('required'):
            raise ValueError(f'{owner} 缺少必填属性: {pid}')
    return result


def _find_type(schema: dict, type_id: Any) -> dict | None:
    for item in schema.get('types', []):
        if isinstance(item, dict) and item.get('id') == type_id:
            return item
    return None


def _entities_map(entities: Any) -> dict[str, dict]:
    if isinstance(entities, dict):
        return entities
    return {
        entity['id']: entity
        for entity in (entities or [])
        if isinstance(entity, dict) and isinstance(entity.get('id'), str)
    }


def validate_entity(
    schema: dict,
    entity: Any,
    existing_entities: Any = None,
    *,
    check_schema: bool = True,
) -> dict:
    """按动态本体校验实体，补齐默认值并检查唯一约束。"""
    if check_schema:
        _require_valid_schema(schema)
    if not isinstance(entity, dict):
        raise ValidationFailure('实体必须为对象', stage='validation')
    type_id = entity.get('type') or entity.get('type_id')
    type_def = _find_type(schema, type_id)
    if type_def is None:
        raise ValidationFailure(f'实体类型不存在: {type_id}', stage='validation', field='type')
    eid = entity.get('id')
    if not isinstance(eid, str) or not eid.strip():
        raise ValidationFailure('实体缺少标识', stage='validation', field='id')
    name = entity.get('name')
    if not isinstance(name, str) or not name.strip():
        raise ValidationFailure(f'实体 {eid} 缺少显示名称', stage='validation', field='name')
    existing = list(_entities_map(existing_entities).values())
    for other in existing:
        if other.get('id') == eid:
            raise ValidationFailure(f'实体标识重复: {eid}', stage='validation', field='id')
    prop_defs = [
        p for p in type_def.get('properties', []) if isinstance(p, dict) and isinstance(p.get('id'), str)
    ]
    raw_props = entity.get('properties') if isinstance(entity.get('properties'), dict) else {}
    if entity.get('properties') is not None and not isinstance(entity.get('properties'), dict):
        raise ValidationFailure(f'实体 {eid} 的属性必须为对象', stage='validation', field='properties')
    try:
        properties = _apply_properties(prop_defs, raw_props, f'实体 {eid}')
    except ValueError as exc:
        raise ValidationFailure(str(exc), stage='validation', field='properties') from exc
    for pdef in prop_defs:
        pid = pdef['id']
        if not pdef.get('unique') or pid not in properties:
            continue
        value = properties[pid]
        for other in existing:
            other_type = other.get('type') or other.get('type_id')
            if other_type != type_id:
                continue
            other_props = other.get('properties') if isinstance(other.get('properties'), dict) else {}
            if other_props.get(pid) == value:
                raise ValidationFailure(
                    f'属性 {pid} 的值重复: {value}',
                    stage='validation',
                    field=pid,
                    details={'entity': eid, 'conflict': other.get('id')},
                )
    normalized = copy.deepcopy(entity)
    normalized['id'] = eid
    normalized['type'] = type_id
    normalized['name'] = name.strip()
    normalized['properties'] = properties
    normalized.setdefault('provenance', [])
    return normalized


def _relation_kind(relation: dict, rel_defs: dict[str, dict]) -> str:
    for key in ('kind', 'relation', 'type'):
        value = relation.get(key)
        if isinstance(value, str) and value.strip():
            return value
    value = relation.get('id')
    if isinstance(value, str) and value in rel_defs:
        return value
    return ''


def validate_relation(
    schema: dict,
    relation: Any,
    entities: Any,
    existing_relations: Any = None,
    *,
    check_schema: bool = True,
) -> dict:
    """按动态本体校验关系端点类型、基数和重复约束。"""
    if check_schema:
        _require_valid_schema(schema)
    if not isinstance(relation, dict):
        raise ValidationFailure('关系必须为对象', stage='validation')
    rel_defs = {
        r['id']: r
        for r in schema.get('relations', [])
        if isinstance(r, dict) and isinstance(r.get('id'), str)
    }
    kind = _relation_kind(relation, rel_defs)
    if kind not in rel_defs:
        raise ValidationFailure(f'关系类型不存在: {kind}', stage='validation', field='kind')
    rdef = rel_defs[kind]
    rid = relation.get('id')
    if not isinstance(rid, str) or not rid.strip():
        raise ValidationFailure('关系缺少标识', stage='validation', field='id')
    emap = _entities_map(entities)
    source = relation.get('source')
    target = relation.get('target')
    if source not in emap or target not in emap:
        raise ValidationFailure(
            f'关系端点实体不存在: {source}->{target}', stage='validation', field='source'
        )
    source_type = emap[source].get('type') or emap[source].get('type_id')
    target_type = emap[target].get('type') or emap[target].get('type_id')
    if rdef.get('source') and source_type != rdef.get('source'):
        raise ValidationFailure(
            f'关系 {kind} 起点类型不匹配: {source_type}', stage='validation', field='source'
        )
    if rdef.get('target') and target_type != rdef.get('target'):
        raise ValidationFailure(
            f'关系 {kind} 终点类型不匹配: {target_type}', stage='validation', field='target'
        )
    existing = [r for r in (existing_relations or []) if isinstance(r, dict)]
    for other in existing:
        if other.get('id') == rid:
            continue
        other_kind = other.get('kind') or other.get('relation') or other.get('type')
        if other_kind != kind:
            continue
        if other.get('source') == source and other.get('target') == target:
            raise ValidationFailure(
                f'关系重复: {source}->{target} ({kind})', stage='validation', field='target'
            )
        cardinality = rdef.get('cardinality', 'many-many')
        if cardinality in ('one-one', 'one-many') and other.get('target') == target:
            raise ValidationFailure(
                f'关系 {kind} 的终点基数约束被违反: {target}', stage='validation', field='target'
            )
        if cardinality in ('one-one', 'many-one') and other.get('source') == source:
            raise ValidationFailure(
                f'关系 {kind} 的起点基数约束被违反: {source}', stage='validation', field='source'
            )
    rel_prop_defs = [
        p for p in (rdef.get('properties') or []) if isinstance(p, dict) and isinstance(p.get('id'), str)
    ]
    raw_props = relation.get('properties') if isinstance(relation.get('properties'), dict) else {}
    if relation.get('properties') is not None and not isinstance(relation.get('properties'), dict):
        raise ValidationFailure(f'关系 {rid} 的属性必须为对象', stage='validation', field='properties')
    try:
        properties = _apply_properties(rel_prop_defs, raw_props, f'关系 {rid}')
    except ValueError as exc:
        raise ValidationFailure(str(exc), stage='validation', field='properties') from exc
    normalized = copy.deepcopy(relation)
    normalized['id'] = rid
    normalized['kind'] = kind
    normalized['relation'] = kind
    normalized['source'] = source
    normalized['target'] = target
    if properties or rel_prop_defs or 'properties' in relation:
        normalized['properties'] = properties
    normalized.setdefault('provenance', [])
    return normalized


def validate_provenance(documents: Any, provenance: Any) -> list[dict]:
    """校验证据引用的资料版本、分块和字符区间，返回规范化证据列表。"""
    if provenance is None:
        return []
    if not isinstance(provenance, list):
        raise ValidationFailure('证据必须为列表', stage='validation', field='provenance')
    if isinstance(documents, dict):
        docs = list(documents.values())
    elif isinstance(documents, list):
        docs = documents
    else:
        docs = []
    doc_map: dict[str, dict] = {}
    for doc in docs:
        if not isinstance(doc, dict):
            continue
        for key in ('source_id', 'id', 'document_id'):
            value = doc.get(key)
            if isinstance(value, str) and value:
                doc_map[value] = doc
    normalized_list: list[dict] = []
    for index, raw in enumerate(provenance):
        if not isinstance(raw, dict):
            raise ValidationFailure(f'第 {index + 1} 条证据必须为对象', stage='validation', field='provenance')
        source_id = raw.get('source_id') or raw.get('document_id')
        if not isinstance(source_id, str) or source_id not in doc_map:
            raise ValidationFailure(
                f'证据引用的资料不存在: {source_id}',
                stage='validation',
                field='provenance',
                details={'source_id': source_id},
            )
        doc = doc_map[source_id]
        text = doc.get('text')
        if not isinstance(text, str):
            raise ValidationFailure(f'资料 {source_id} 缺少规范化文本', stage='validation')
        sha = doc.get('sha256') or doc.get('document_sha256')
        claimed_sha = raw.get('document_sha256') or raw.get('sha256')
        if claimed_sha is not None and claimed_sha != sha:
            raise ValidationFailure(
                f'证据绑定的资料版本不一致: {source_id}', stage='validation', field='document_sha256'
            )
        chunks = doc.get('chunks') or []
        chunk_id = raw.get('chunk_id')
        chunk = None
        if chunk_id is not None:
            chunk = next(
                (c for c in chunks if isinstance(c, dict) and c.get('chunk_id') == chunk_id),
                None,
            )
            if chunk is None:
                raise ValidationFailure(
                    f'证据引用的分块不存在: {chunk_id}', stage='validation', field='chunk_id'
                )
        loc = (chunk or {}).get('location') or {}
        char_start = raw.get('char_start')
        char_end = raw.get('char_end')
        if char_start is None and 'char_start' in loc:
            char_start = loc.get('char_start')
        if char_end is None and 'char_end' in loc:
            char_end = loc.get('char_end')
        if (
            not isinstance(char_start, int)
            or isinstance(char_start, bool)
            or not isinstance(char_end, int)
            or isinstance(char_end, bool)
        ):
            raise ValidationFailure('证据缺少有效字符区间', stage='validation', field='char_start')
        if not (0 <= char_start < char_end <= len(text)):
            raise ValidationFailure(
                f'证据字符区间越界: {char_start}-{char_end}', stage='validation', field='char_start'
            )
        if chunk is not None:
            cstart = loc.get('char_start')
            cend = loc.get('char_end')
            if isinstance(cstart, int) and isinstance(cend, int) and not (cstart <= char_start and char_end <= cend):
                raise ValidationFailure(
                    '证据字符区间不属于所引分块', stage='validation', field='char_start'
                )
        quote = raw.get('quote')
        if not isinstance(quote, str) or not quote.strip():
            raise ValidationFailure('证据缺少原文引用', stage='validation', field='quote')
        canonical = text[char_start:char_end]
        if _norm_ws(quote) != _norm_ws(canonical):
            raise ValidationFailure(
                '证据引文与原文区间不一致',
                stage='validation',
                field='quote',
                details={'source_id': source_id, 'char_start': char_start, 'char_end': char_end},
            )
        normalized = copy.deepcopy(raw)
        normalized['source_id'] = source_id
        if sha:
            normalized['document_sha256'] = sha
        normalized['char_start'] = char_start
        normalized['char_end'] = char_end
        normalized['quote'] = canonical
        if chunk_id is not None:
            normalized['chunk_id'] = chunk_id
        for key in (
            'page', 'page_end', 'section_id', 'section_title', 'heading', 'paragraph',
            'paragraph_end', 'line_start', 'line_end', 'ocr',
        ):
            if normalized.get(key) is None and loc.get(key) is not None:
                normalized[key] = loc[key]
        normalized_list.append(normalized)
    return normalized_list


def validate_graph(schema: dict, graph: Any, documents: Any = None) -> dict:
    """校验实体、关系、断言及其证据溯源。"""
    _require_valid_schema(schema)
    if not isinstance(graph, dict):
        raise ValidationFailure('图草稿必须为对象', stage='validation')
    entities = graph.get('entities', [])
    relations = graph.get('relations', [])
    claims = graph.get('claims', [])
    if not isinstance(entities, list) or not isinstance(relations, list) or not isinstance(claims, list):
        raise ValidationFailure('图草稿结构无效', stage='validation')
    normalized_entities: list[dict] = []
    for entity in entities:
        normalized = validate_entity(schema, entity, normalized_entities, check_schema=False)
        if documents is not None:
            evidence = validate_provenance(documents, normalized.get('provenance') or [])
            if not evidence:
                raise ValidationFailure(
                    f'实体 {normalized["id"]} 缺少证据溯源', stage='validation', field='provenance'
                )
            normalized['provenance'] = evidence
        normalized_entities.append(normalized)
    entity_map = {e['id']: e for e in normalized_entities}
    rel_defs = {
        r['id']: r
        for r in schema.get('relations', [])
        if isinstance(r, dict) and isinstance(r.get('id'), str)
    }
    normalized_relations: list[dict] = []
    for relation in relations:
        normalized = validate_relation(
            schema, relation, entity_map, normalized_relations, check_schema=False
        )
        if documents is not None:
            evidence = validate_provenance(documents, normalized.get('provenance') or [])
            if not evidence:
                raise ValidationFailure(
                    f'关系 {normalized["id"]} 缺少证据溯源', stage='validation', field='provenance'
                )
            normalized['provenance'] = evidence
        normalized_relations.append(normalized)
    for relation in normalized_relations:
        rdef = rel_defs.get(relation['kind']) or {}
        inverse = rdef.get('inverse')
        if inverse:
            found = any(
                (r.get('kind') or r.get('relation')) == inverse
                and r.get('source') == relation.get('target')
                and r.get('target') == relation.get('source')
                for r in normalized_relations
            )
            if not found:
                raise ValidationFailure(
                    f'关系 {relation["kind"]} 缺少反向关系 {inverse}',
                    stage='validation',
                    field='inverse',
                )
    normalized_claims: list[dict] = []
    claim_ids: set[str] = set()
    for claim in claims:
        if not isinstance(claim, dict):
            raise ValidationFailure('断言必须为对象', stage='validation')
        cid = claim.get('id')
        if not isinstance(cid, str) or not cid.strip():
            raise ValidationFailure('断言缺少标识', stage='validation', field='id')
        if cid in claim_ids:
            raise ValidationFailure(f'断言标识重复: {cid}', stage='validation', field='id')
        claim_ids.add(cid)
        text = claim.get('text') or claim.get('statement')
        if not isinstance(text, str) or not text.strip():
            raise ValidationFailure(f'断言 {cid} 缺少文本', stage='validation', field='text')
        normalized = copy.deepcopy(claim)
        normalized['id'] = cid
        normalized['text'] = text.strip()
        if documents is not None:
            evidence = validate_provenance(documents, normalized.get('provenance') or [])
            if not evidence:
                raise ValidationFailure(
                    f'断言 {cid} 缺少证据溯源', stage='validation', field='provenance'
                )
            normalized['provenance'] = evidence
        normalized_claims.append(normalized)
    return {
        'entities': normalized_entities,
        'relations': normalized_relations,
        'claims': normalized_claims,
    }


def validate_release_manifest(manifest: Any) -> dict:
    """发布前冻结清单的完整校验（本体、资料、页面、图与证据）。"""
    if not isinstance(manifest, dict):
        raise ValidationFailure('发布清单必须为对象', stage='validation')
    if not isinstance(manifest.get('kb'), str) or not manifest['kb'].strip():
        raise ValidationFailure('发布清单缺少知识库标识', stage='validation', field='kb')
    schema = manifest.get('ontology')
    _require_valid_schema(schema)
    if not isinstance(manifest.get('ontology_version'), str) or not manifest['ontology_version'].strip():
        raise ValidationFailure('发布清单缺少已审核本体版本', stage='validation', field='ontology_version')
    documents = manifest.get('documents') or {}
    if not isinstance(documents, dict):
        raise ValidationFailure('发布清单资料必须为对象', stage='validation', field='documents')
    kb = manifest['kb']
    normalized_documents: dict[str, dict] = {}
    for source_id, doc in documents.items():
        if not isinstance(source_id, str) or not source_id.strip() or not isinstance(doc, dict):
            raise ValidationFailure('发布清单资料条目无效', stage='validation', field='documents')
        if doc.get('kb') not in (None, kb):
            raise ValidationFailure(
                f'资料 {source_id} 属于其他知识库', stage='validation', field='documents'
            )
        doc_source = doc.get('source_id') or doc.get('id')
        if doc_source != source_id:
            raise ValidationFailure(
                f'资料标识不一致: {source_id}', stage='validation', field='source_id'
            )
        sha = doc.get('sha256')
        if not isinstance(sha, str) or not sha:
            raise ValidationFailure(f'资料 {source_id} 缺少摘要', stage='validation', field='sha256')
        object_key = doc.get('object_key')
        if not isinstance(object_key, str) or not object_key:
            raise ValidationFailure(f'资料 {source_id} 缺少对象标识', stage='validation', field='object_key')
        if object_key != sha:
            raise ValidationFailure(f'资料 {source_id} 对象摘要不一致', stage='validation', field='object_key')
        text = doc.get('text')
        if not isinstance(text, str):
            raise ValidationFailure(f'资料 {source_id} 缺少文本', stage='validation', field='text')
        chunks = doc.get('chunks')
        if not isinstance(chunks, list):
            raise ValidationFailure(f'资料 {source_id} 分块无效', stage='validation', field='chunks')
        seen_chunks: set[str] = set()
        for chunk in chunks:
            if not isinstance(chunk, dict):
                raise ValidationFailure(f'资料 {source_id} 分块必须为对象', stage='validation')
            cid = chunk.get('chunk_id')
            if not isinstance(cid, str) or not cid or cid in seen_chunks:
                raise ValidationFailure(f'资料 {source_id} 分块标识无效', stage='validation')
            seen_chunks.add(cid)
            loc = chunk.get('location')
            if not isinstance(loc, dict):
                raise ValidationFailure(f'分块 {cid} 缺少位置', stage='validation')
            cs = loc.get('char_start')
            ce = loc.get('char_end')
            if (
                not isinstance(cs, int)
                or isinstance(cs, bool)
                or not isinstance(ce, int)
                or isinstance(ce, bool)
                or not (0 <= cs < ce <= len(text))
            ):
                raise ValidationFailure(f'分块 {cid} 字符区间无效', stage='validation')
        normalized_documents[source_id] = doc
    pages = manifest.get('pages') or {}
    if not isinstance(pages, dict):
        raise ValidationFailure('发布清单页面必须为对象', stage='validation', field='pages')
    normalized_pages: dict[str, dict] = {}
    for page_id, page in pages.items():
        if not isinstance(page_id, str) or not page_id.strip() or not isinstance(page, dict):
            raise ValidationFailure('发布清单页面条目无效', stage='validation', field='pages')
        if page.get('id') not in (None, page_id) or page.get('page_id') not in (None, page_id):
            raise ValidationFailure(f'页面标识不一致: {page_id}', stage='validation', field='page_id')
        if not isinstance(page.get('title'), str) or not page['title'].strip():
            raise ValidationFailure(f'页面 {page_id} 缺少标题', stage='validation', field='title')
        if not isinstance(page.get('body'), str):
            raise ValidationFailure(f'页面 {page_id} 缺少正文', stage='validation', field='body')
        normalized = copy.deepcopy(page)
        normalized['id'] = page_id
        normalized['page_id'] = page_id
        evidence = validate_provenance(documents, normalized.get('evidence') or [])
        normalized['evidence'] = evidence
        links = normalized.get('links') or []
        if not isinstance(links, list) or any(not isinstance(link, str) for link in links):
            raise ValidationFailure(f'页面 {page_id} 链接无效', stage='validation', field='links')
        for link in links:
            if link not in pages:
                raise ValidationFailure(
                    f'页面 {page_id} 链接指向不存在的页面: {link}', stage='validation', field='links'
                )
        normalized['links'] = list(dict.fromkeys(links))
        normalized_pages[page_id] = normalized
    graph = manifest.get('graph') or {'entities': [], 'relations': [], 'claims': []}
    normalized_graph = validate_graph(schema, graph, documents)
    result = copy.deepcopy(manifest)
    result['documents'] = normalized_documents
    result['pages'] = normalized_pages
    result['graph'] = normalized_graph
    return result


def save_ontology(store, db, kb: str, *, actor: str, schema: dict, revision: int | None = None) -> dict:
    issues = validate_schema(schema)
    if issues:
        raise ValidationFailure('本体校验失败', stage='validation', details={'issues': issues})
    row = library(db, kb, actor, EDIT, revision)
    draft = row['draft'] or {}
    draft['ontology'] = schema
    row['draft'] = draft
    result = save(db, row, actor, 'ontology_draft')
    return {'revision': result['revision'], 'ontology': schema}


def approve_ontology(store, db, kb: str, *, actor: str, revision: int) -> dict:
    if not isinstance(revision, int) or isinstance(revision, bool):
        raise ValidationFailure('需要提供基准修订', stage='validation', field='revision')
    row = library(db, kb, actor, REVIEW, revision)
    draft = row['draft'] or {}
    schema = draft.get('ontology')
    if not isinstance(schema, dict):
        raise ValidationFailure('请先保存本体草稿', stage='validation')
    issues = validate_schema(schema)
    if issues:
        raise ValidationFailure('本体校验失败', stage='validation', details={'issues': issues})
    version = uid()
    db.execute(
        'insert into ontology_versions(kb,version,schema,revision,actor) values(%s,%s,%s,%s,%s)',
        (kb, version, Jsonb(schema), row['revision'], actor),
    )
    draft['ontology_version'] = version
    row['draft'] = draft
    result = save(db, row, actor, 'ontology_approved')
    return {'revision': result['revision'], 'ontology_version': version, 'ontology': schema}


def _extract_links(body: str, links: list[str] | None = None) -> list[str]:
    found: list[str] = []
    for match in _WIKILINK_RE.finditer(body or ''):
        target = match.group(1).strip()
        if target:
            found.append(target)
    if links:
        if not isinstance(links, list) or any(not isinstance(link, str) or not link.strip() for link in links):
            raise ValidationFailure('页面链接必须为字符串列表', stage='validation', field='links')
        found.extend(link.strip() for link in links)
    return list(dict.fromkeys(found))


def _page_with_backlinks(page: dict, pages: dict) -> dict:
    result = copy.deepcopy(page)
    page_id = result.get('id') or result.get('page_id')
    result['backlinks'] = sorted(
        pid
        for pid, other in pages.items()
        if pid != page_id and isinstance(other, dict) and page_id in (other.get('links') or [])
    )
    return result


def _normalize_page_evidence(documents: Any, evidence: Any) -> list[dict]:
    if evidence is None:
        return []
    if isinstance(evidence, dict):
        evidence = [evidence]
    return validate_provenance(documents, evidence)


def create_page(
    store,
    db,
    kb: str,
    *,
    actor: str,
    title: str,
    body: str,
    page_id: str | None = None,
    evidence: Any = None,
    links: list[str] | None = None,
    revision: int | None = None,
) -> dict:
    row = library(db, kb, actor, EDIT, revision)
    draft = row['draft'] or {}
    pages = draft.setdefault('pages', {})
    if not isinstance(pages, dict):
        raise ValidationFailure('页面草稿结构无效', stage='validation')
    pid = page_id or ('page_' + uid()[:12])
    if not isinstance(pid, str) or not pid.strip():
        raise ValidationFailure('页面标识不能为空', stage='validation', field='page_id')
    pid = pid.strip()
    if pid in pages:
        raise HTTPException(409, detail={'message': '页面已存在', 'page_id': pid})
    if not isinstance(title, str) or not title.strip():
        raise ValidationFailure('页面标题不能为空', stage='validation', field='title')
    if not isinstance(body, str):
        raise ValidationFailure('页面正文必须为字符串', stage='validation', field='body')
    normalized_evidence = _normalize_page_evidence(draft.get('documents') or {}, evidence)
    page = {
        'id': pid,
        'page_id': pid,
        'title': title.strip(),
        'body': body,
        'links': _extract_links(body, links),
        'evidence': normalized_evidence,
        'revision': 1,
        'created_by': actor,
        'updated_by': actor,
    }
    pages[pid] = page
    row['draft'] = draft
    result = save(db, row, actor, 'page_created')
    return {'revision': result['revision'], 'page': _page_with_backlinks(page, pages)}


def update_page(
    store,
    db,
    kb: str,
    *,
    actor: str,
    page_id: str,
    title: str | None = None,
    body: str | None = None,
    evidence: Any = None,
    links: list[str] | None = None,
    expected_revision: int | None = None,
    revision: int | None = None,
) -> dict:
    row = library(db, kb, actor, EDIT, revision)
    draft = row['draft'] or {}
    pages = draft.get('pages') or {}
    page = pages.get(page_id)
    if not isinstance(page, dict):
        raise NotFoundError(f'页面不存在: {page_id}', stage='knowledge')
    current = page.get('revision', 1)
    if expected_revision is not None and expected_revision != current:
        raise HTTPException(
            409,
            detail={
                'message': '页面修订已变更，请刷新并重试',
                'revision': current,
                'current_revision': current,
            },
        )
    updated = copy.deepcopy(page)
    if title is not None:
        if not isinstance(title, str) or not title.strip():
            raise ValidationFailure('页面标题不能为空', stage='validation', field='title')
        updated['title'] = title.strip()
    if body is not None:
        if not isinstance(body, str):
            raise ValidationFailure('页面正文必须为字符串', stage='validation', field='body')
        updated['body'] = body
        updated['links'] = _extract_links(body, links)
    elif links is not None:
        updated['links'] = _extract_links(updated.get('body', ''), links)
    if evidence is not None:
        updated['evidence'] = _normalize_page_evidence(draft.get('documents') or {}, evidence)
    updated['revision'] = int(current) + 1
    updated['updated_by'] = actor
    pages[page_id] = updated
    draft['pages'] = pages
    row['draft'] = draft
    result = save(db, row, actor, 'page_updated')
    return {'revision': result['revision'], 'page': _page_with_backlinks(updated, pages)}


def get_page(db, kb: str, page_id: str, actor: str) -> dict:
    row = library(db, kb, actor)
    pages = (row['draft'] or {}).get('pages') or {}
    page = pages.get(page_id)
    if not isinstance(page, dict):
        raise NotFoundError(f'页面不存在: {page_id}', stage='knowledge')
    return _page_with_backlinks(page, pages)


def list_pages(db, kb: str, actor: str) -> list[dict]:
    row = library(db, kb, actor)
    pages = (row['draft'] or {}).get('pages') or {}
    return [
        _page_with_backlinks(page, pages)
        for _, page in sorted(pages.items(), key=lambda item: item[0])
        if isinstance(page, dict)
    ]


def delete_page(store, db, kb: str, *, actor: str, page_id: str, revision: int | None = None) -> dict:
    row = library(db, kb, actor, EDIT, revision)
    draft = row['draft'] or {}
    pages = draft.get('pages') or {}
    if page_id not in pages:
        raise NotFoundError(f'页面不存在: {page_id}', stage='knowledge')
    del pages[page_id]
    draft['pages'] = pages
    row['draft'] = draft
    result = save(db, row, actor, 'page_deleted')
    return {'revision': result['revision'], 'deleted': page_id}
