"""证据约束问答：固定发布版本检索、引用校验与无证据不生成。"""

from __future__ import annotations

import json
import re
from typing import Any

from backend import retrieval
from backend import models
from backend.errors import NotFoundError, ValidationFailure

from . import prompts

_ASCII_TOKEN_RE = re.compile(r'[a-z0-9]{2,}', re.IGNORECASE)
_CJK_RUN_RE = re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff]+')
_NUMBER_RE = re.compile(r'\d+(?:\.\d+)?')
_SENTENCE_SPLIT_RE = re.compile(r'(?<=[。！？；.!?;])\s*|\n+')

_RELATION_QUESTION_CUES = (
    '关系', '关联', '联系', '连接', '相连', '关系网',
    'relation', 'relations', 'relationship', 'related', 'connect', 'connected',
)
_COMPARISON_QUESTION_CUES = (
    '比较', '对比', '区别', '差异', '不同', '相比', 'vs', 'versus',
    'compare', 'comparison', 'difference', 'differences',
)
_TABLE_QUESTION_CUES = (
    '列出', '列举', '列表', '清单', '有哪些', '哪些', '分别',
    'table', 'list', 'enumerate',
)


def _has_question_cue(question: str, cues: tuple[str, ...]) -> bool:
    lowered = (question or '').lower()
    for cue in cues:
        if cue.isascii():
            if re.search(rf'(?<![a-z0-9]){re.escape(cue)}(?![a-z0-9])', lowered):
                return True
        elif cue in lowered:
            return True
    return False


def _text_tokens(text: str) -> list[str]:
    lowered = (text or '').lower()
    tokens: list[str] = []
    for match in _ASCII_TOKEN_RE.finditer(lowered):
        tokens.append(match.group(0))
    for match in _CJK_RUN_RE.finditer(lowered):
        run = match.group(0)
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[index:index + 2] for index in range(len(run) - 1))
    return tokens


def _claim_supported(text: str, cited_texts: list[str]) -> bool:
    combined = '\n'.join(cited_texts or [])
    combined_lower = combined.lower()
    claimed_numbers = _NUMBER_RE.findall(text or '')
    cited_numbers = set(_NUMBER_RE.findall(combined))
    for number in claimed_numbers:
        if number not in cited_numbers:
            return False
    tokens = _text_tokens(text)
    if not tokens:
        return bool(claimed_numbers)
    present = sum(1 for token in tokens if token in combined_lower)
    return (present / len(tokens)) >= 0.34


def _resolve_generator(generator: Any, model: str | None, base_url: str | None):
    if generator is not None:
        return generator, 'injected'
    if not model:
        return None, None
    return lambda messages, _evidence: models.chat(messages, model=model, base_url=base_url), 'configured'


def _insufficient(kb: str, version: str, trace: dict, *, message: str | None = None) -> dict:
    answer_text = message or '未在当前发布版本中找到足够证据。请上传或补充相关资料，确认知识并发布新版本后重试，或换一种更具体的问法。'
    return {
        'kb': kb,
        'version': version,
        'status': 'insufficient_evidence',
        'answer': answer_text,
        'claims': [],
        'citations': [],
        'evidence': [],
        'blocks': [
            {'type': 'summary', 'text': answer_text, 'evidence_ids': []},
            {'type': 'evidence', 'title': '引用证据', 'evidence_ids': []},
        ],
        'notices': [{'code': 'insufficient_evidence', 'message': '当前发布版本没有可支持回答的证据'}],
        'trace': {
            'model_called': False,
            'generator': None,
            'evidence_count': 0,
            'retrieval': trace,
        },
    }


def _valid_evidence_ids(ids: Any, evidence_map: dict[str, dict]) -> list[str]:
    valid: list[str] = []
    for value in ids or []:
        if isinstance(value, str) and value in evidence_map and value not in valid:
            valid.append(value)
    return valid


def _is_graph_question(question: str, graph_result: dict) -> bool:
    edges = graph_result.get('edges') or []
    if not edges:
        return False
    lowered = question.lower()
    mentioned = 0
    for node in graph_result.get('nodes') or []:
        if not isinstance(node, dict) or not node.get('seed'):
            continue
        if any(
            isinstance(name, str) and name.strip() and name.lower() in lowered
            for name in (node.get('id'), node.get('name'))
        ):
            mentioned += 1
    if mentioned >= 2:
        return True
    if _has_question_cue(question, _RELATION_QUESTION_CUES):
        return True
    return any(
        isinstance(edge.get('kind'), str) and edge['kind'].strip() and edge['kind'].lower() in lowered
        for edge in edges
    )


def _evidence_matches_provenance(entry: dict, evidence: dict) -> bool:
    source_id = evidence.get('source_id') or evidence.get('document_id')
    return (
        entry.get('source_id') == source_id
        and entry.get('char_start') == evidence.get('char_start')
        and entry.get('char_end') == evidence.get('char_end')
        and (entry.get('quote') or '') == (evidence.get('quote') or '')
    )


def _next_evidence_id(evidence_map: dict[str, dict]) -> str:
    index = 1
    while f'e{index}' in evidence_map:
        index += 1
    return f'e{index}'


def _graph_path_block(
    db,
    kb: str,
    version: str,
    manifest: dict | None,
    store: Any,
    graph: dict,
    evidence_entries: list[dict],
    evidence_map: dict[str, dict],
) -> dict | None:
    block_edges: list[dict] = []
    referenced: list[str] = []
    displayed_nodes: set[str] = set()
    for edge in graph.get('edges') or []:
        if not isinstance(edge, dict):
            continue
        relation_id = edge.get('relation_id') or edge.get('id')
        matched: list[str] = []
        for evidence in edge.get('provenance') or []:
            if not isinstance(evidence, dict):
                continue
            existing = [
                entry for entry in evidence_entries
                if _evidence_matches_provenance(entry, evidence)
            ]
            relation_matches = [
                entry for entry in existing if entry.get('relation_id') == relation_id
            ]
            selected = relation_matches or existing
            if selected:
                for entry in selected:
                    if entry['id'] not in matched:
                        matched.append(entry['id'])
                continue
            locator = dict(evidence)
            locator['kind'] = 'document'
            locator['relation_id'] = relation_id
            locator['relation'] = edge.get('kind')
            try:
                resolved = retrieval.resolve_evidence(
                    db, kb, version, locator, store=store, manifest=manifest
                )
            except (NotFoundError, ValidationFailure):
                continue
            citation_id = _next_evidence_id(evidence_map)
            entry = dict(resolved)
            entry['id'] = citation_id
            entry['citation_id'] = citation_id
            entry['evidence_id'] = resolved.get('chunk_id') or citation_id
            entry['version'] = version
            entry['kb'] = kb
            entry['text'] = resolved.get('quote')
            entry['score'] = None
            entry['matched_by'] = ['graph']
            entry['relation_id'] = relation_id
            entry['relation'] = edge.get('kind')
            evidence_entries.append(entry)
            evidence_map[citation_id] = entry
            matched.append(citation_id)
        matched = _valid_evidence_ids(matched, evidence_map)
        if not matched:
            continue
        for evidence_id in matched:
            if evidence_id not in referenced:
                referenced.append(evidence_id)
        displayed_nodes.add(edge.get('source'))
        displayed_nodes.add(edge.get('target'))
        block_edges.append(
            {
                'id': edge.get('id'),
                'source': edge.get('source'),
                'target': edge.get('target'),
                'kind': edge.get('kind'),
                'source_name': edge.get('source_name'),
                'target_name': edge.get('target_name'),
                'evidence_ids': matched,
            }
        )
    if not block_edges:
        return None
    nodes = [
        {
            'id': node.get('id'),
            'name': node.get('name'),
            'type': node.get('type'),
            'depth': node.get('depth'),
        }
        for node in (graph.get('nodes') or [])
        if isinstance(node, dict)
        and isinstance(node.get('id'), str)
        and node.get('id') in displayed_nodes
    ]
    return {
        'type': 'graph_path',
        'scope': 'neighborhood',
        'note': '当前展示为命中实体的有界关系邻域，不代表两个实体之间的完整路径。',
        'version': graph.get('version'),
        'nodes': nodes,
        'edges': block_edges,
        'evidence_ids': referenced,
        'truncated': bool(graph.get('truncated')),
    }


def _structured_table_block(
    question: str, claims: list[dict], evidence_map: dict[str, dict]
) -> dict | None:
    if _has_question_cue(question, _COMPARISON_QUESTION_CUES):
        block_type = 'comparison'
    elif _has_question_cue(question, _TABLE_QUESTION_CUES):
        block_type = 'table'
    else:
        return None
    columns = ['对比项' if block_type == 'comparison' else '条目', '内容', '证据']
    rows: list[dict] = []
    referenced: list[str] = []
    used_labels: set[str] = set()
    for index, claim in enumerate(claims or [], start=1):
        if not isinstance(claim, dict):
            continue
        text = claim.get('text')
        ids = _valid_evidence_ids(claim.get('evidence_ids') or [], evidence_map)
        if not isinstance(text, str) or not text.strip() or not ids:
            continue
        first = evidence_map.get(ids[0]) or {}
        label = first.get('title') or first.get('documentTitle')
        if not isinstance(label, str) or not label.strip() or label in used_labels:
            label = f'要点 {index}'
        used_labels.add(label)
        rows.append({'cells': [label, text.strip(), ', '.join(ids)], 'evidence_ids': ids})
        for evidence_id in ids:
            if evidence_id not in referenced:
                referenced.append(evidence_id)
    if not rows:
        return None
    return {
        'type': block_type,
        'title': '对比要点' if block_type == 'comparison' else '资料要点',
        'columns': columns,
        'rows': rows,
        'evidence_ids': referenced,
    }


def _sanitize_blocks(blocks: list[dict], evidence_map: dict[str, dict]) -> list[dict]:
    sanitized: list[dict] = []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        block_type = block.get('type')
        if block_type not in {'summary', 'evidence', 'graph_path', 'comparison', 'table'}:
            continue
        item = dict(block)
        item['evidence_ids'] = _valid_evidence_ids(item.get('evidence_ids') or [], evidence_map)
        if block_type == 'graph_path':
            edges = []
            referenced: list[str] = []
            for edge in item.get('edges') or []:
                if not isinstance(edge, dict):
                    continue
                ids = _valid_evidence_ids(edge.get('evidence_ids') or [], evidence_map)
                if not ids:
                    continue
                edge_item = dict(edge)
                edge_item['evidence_ids'] = ids
                edges.append(edge_item)
                for evidence_id in ids:
                    if evidence_id not in referenced:
                        referenced.append(evidence_id)
            if not edges:
                continue
            node_ids = {edge.get('source') for edge in edges} | {edge.get('target') for edge in edges}
            item['edges'] = edges
            item['nodes'] = [
                dict(node)
                for node in item.get('nodes') or []
                if isinstance(node, dict) and node.get('id') in node_ids
            ]
            item['evidence_ids'] = referenced
            item.setdefault('scope', 'neighborhood')
            if not isinstance(item.get('note'), str):
                item['note'] = '当前展示为命中实体的有界关系邻域，不代表两个实体之间的完整路径。'
        elif block_type in {'comparison', 'table'}:
            columns = [column for column in (item.get('columns') or []) if isinstance(column, str)]
            if not columns:
                continue
            rows = []
            referenced = []
            for row in item.get('rows') or []:
                if not isinstance(row, dict):
                    continue
                ids = _valid_evidence_ids(row.get('evidence_ids') or [], evidence_map)
                if not ids:
                    continue
                cells = [cell if isinstance(cell, str) else str(cell) for cell in (row.get('cells') or [])]
                cells = (cells + [''] * len(columns))[:len(columns)]
                if not cells[-1]:
                    cells[-1] = ', '.join(ids)
                rows.append({'cells': cells, 'evidence_ids': ids})
                for evidence_id in ids:
                    if evidence_id not in referenced:
                        referenced.append(evidence_id)
            if not rows:
                continue
            item['columns'] = columns
            item['rows'] = rows
            item['evidence_ids'] = referenced
        sanitized.append(item)
    return sanitized


def _extractive_claims(question: str, evidence_entries: list[dict]) -> list[dict]:
    question_tokens = _text_tokens(question)
    claims: list[dict] = []
    for entry in evidence_entries[:2]:
        quote = entry.get('quote') or entry.get('text') or ''
        sentences = [part.strip() for part in _SENTENCE_SPLIT_RE.split(quote) if part and part.strip()]
        if not sentences:
            continue
        chosen = None
        for sentence in sentences:
            lowered = sentence.lower()
            if any(token in lowered for token in question_tokens):
                chosen = sentence
                break
        if chosen is None:
            chosen = sentences[0]
        if len(chosen) > 400:
            chosen = chosen[:400]
        claims.append(
            {
                'text': chosen,
                'evidence_ids': [entry['id']],
                'citations': [entry['id']],
            }
        )
    return claims


def _validate_model_claims(
    raw_claims: list[dict], evidence_map: dict[str, dict], notices: list[dict]
) -> list[dict]:
    valid: list[dict] = []
    for raw in raw_claims or []:
        if not isinstance(raw, dict):
            continue
        text = raw.get('text')
        if not isinstance(text, str) or not text.strip():
            notices.append({'code': 'invalid_claim', 'message': '忽略缺少文本的结论'})
            continue
        ids = raw.get('evidence_ids') or []
        if isinstance(ids, str):
            ids = [ids]
        ids = [value for value in ids if isinstance(value, str)]
        if not ids:
            notices.append({'code': 'missing_citation', 'message': '忽略未引用证据的结论', 'claim': text})
            continue
        invalid = [value for value in ids if value not in evidence_map]
        valid_ids = [value for value in ids if value in evidence_map]
        if invalid:
            notices.append(
                {
                    'code': 'invalid_citation',
                    'message': '忽略不存在的证据引用',
                    'evidence_ids': invalid,
                    'claim': text,
                }
            )
        if not valid_ids:
            continue
        cited_texts = []
        for evidence_id in valid_ids:
            entry = evidence_map[evidence_id]
            cited_texts.append(entry.get('quote') or '')
            if entry.get('text'):
                cited_texts.append(entry['text'])
        if not _claim_supported(text, cited_texts):
            notices.append(
                {
                    'code': 'unsupported_claim',
                    'message': '结论缺少证据支持，未作为确定结论',
                    'claim': text,
                    'evidence_ids': valid_ids,
                }
            )
            continue
        valid.append({'text': text.strip(), 'evidence_ids': valid_ids, 'citations': valid_ids})
    return valid


def _citation(entry: dict) -> dict:
    keys = (
        'id', 'citation_id', 'evidence_id', 'kb', 'version', 'kind', 'source_id', 'chunk_id',
        'document_sha256', 'object_key', 'filename', 'format', 'title', 'page_id',
        'page_revision', 'char_start', 'char_end', 'quote', 'page', 'heading', 'paragraph',
        'section_id', 'section_title', 'line_start', 'line_end', 'ocr', 'original_verified', 'locator',
    )
    return {key: entry.get(key) for key in keys if key in entry}


def answer(
    db,
    kb: str,
    frozen: dict,
    question: str,
    limit: int = 5,
    *,
    actor: str | None = None,
    generator: Any = None,
    store: Any = None,
) -> dict:
    """在冻结的发布版本上检索证据并生成带可回原文引用的回答。"""
    if not isinstance(frozen, dict):
        raise ValidationFailure('发布版本无效', stage='qa')
    version = frozen.get('version')
    if not isinstance(version, str) or not version:
        raise ValidationFailure('发布版本缺少版本标识', stage='qa')
    frozen_kb = frozen.get('kb')
    if frozen_kb is not None and frozen_kb != kb:
        raise ValidationFailure('发布版本不属于当前知识库', stage='qa', field='kb')
    if not isinstance(question, str) or not question.strip():
        raise ValidationFailure('问题不能为空', stage='qa', field='question')
    question = question.strip()

    search_result = retrieval.search(db, kb, version, question, limit=limit)
    results = search_result.get('results') or []
    if not results:
        return _insufficient(kb, version, search_result['trace'])

    evidence_entries: list[dict] = []
    notices: list[dict] = []
    for index, result in enumerate(results, start=1):
        try:
            resolved = retrieval.resolve_evidence(db, kb, version, result, store=store)
        except ValidationFailure:
            notices.append({'code': 'evidence_unresolved', 'message': '证据定位无法回原文，已忽略'})
            continue
        citation_id = f'e{index}'
        entry = dict(resolved)
        entry['id'] = citation_id
        entry['citation_id'] = citation_id
        entry['evidence_id'] = resolved.get('chunk_id') or f'e{index}'
        entry['version'] = version
        entry['kb'] = kb
        entry['text'] = resolved.get('quote')
        entry['score'] = result.get('score')
        entry['matched_by'] = result.get('matched_by') or []
        if result.get('entity_id') is not None:
            entry['entity_id'] = result['entity_id']
        if result.get('relation_id') is not None:
            entry['relation_id'] = result['relation_id']
        evidence_entries.append(entry)
    if not evidence_entries:
        response = _insufficient(kb, version, search_result['trace'])
        response['notices'].extend(notices)
        return response

    evidence_map = {entry['id']: entry for entry in evidence_entries}
    manifest = frozen.get('manifest') if isinstance(frozen.get('manifest'), dict) else None
    graph_result = retrieval.graph_query(db, kb, version, question=question, manifest=manifest)
    graph_block = (
        _graph_path_block(
            db, kb, version, manifest, store, graph_result, evidence_entries, evidence_map
        )
        if _is_graph_question(question, graph_result)
        else None
    )
    config = (manifest or {}).get('retrieval') or {}
    generator_fn, generator_label = _resolve_generator(generator, config.get('chat_model'), config.get('chat_base_url'))
    messages = prompts.build_messages(question, evidence_entries)
    model_called = False
    claims: list[dict] = []
    if generator_fn is None:
        claims = _extractive_claims(question, evidence_entries)
        generator_label = 'extractive'
    else:
        model_called = True
        try:
            raw = generator_fn(messages, evidence_entries)
            parsed = prompts.parse_response(raw)
            claims = _validate_model_claims(parsed.get('claims') or [], evidence_map, notices)
        except Exception as exc:
            notices.append({'code': 'model_error', 'message': f'生成器调用失败: {type(exc).__name__}'})
            claims = []
        if not claims:
            claims = _extractive_claims(question, evidence_entries)
            if claims and not any(n.get('code') == 'model_error' for n in notices):
                notices.append({'code': 'fallback_extractive', 'message': '模型结论未通过证据校验，已回退到原文摘录'})

    if not claims:
        response = _insufficient(kb, version, search_result['trace'])
        response['notices'].extend(notices)
        response['trace']['model_called'] = model_called
        response['trace']['generator'] = generator_label
        return response

    answer_text = ' '.join(claim['text'] for claim in claims)
    status = 'answered_with_caveats' if notices else 'answered'
    citations = [_citation(entry) for entry in evidence_entries]
    all_evidence_ids = [entry['id'] for entry in evidence_entries if entry['id'] in evidence_map]
    cited_ids: list[str] = []
    for claim in claims:
        for evidence_id in claim.get('evidence_ids') or []:
            if isinstance(evidence_id, str) and evidence_id in evidence_map and evidence_id not in cited_ids:
                cited_ids.append(evidence_id)
    blocks = [
        {'type': 'summary', 'text': answer_text, 'evidence_ids': cited_ids or all_evidence_ids},
        {'type': 'evidence', 'title': '引用证据', 'evidence_ids': all_evidence_ids},
    ]
    if graph_block is not None:
        blocks.append(graph_block)
    table_block = _structured_table_block(question, claims, evidence_map)
    if table_block is not None:
        blocks.append(table_block)
    blocks = _sanitize_blocks(blocks, evidence_map)
    return {
        'kb': kb,
        'version': version,
        'status': status,
        'answer': answer_text,
        'claims': claims,
        'citations': citations,
        'evidence': evidence_entries,
        'blocks': blocks,
        'notices': notices,
        'trace': {
            'model_called': model_called,
            'generator': generator_label,
            'evidence_count': len(evidence_entries),
            'retrieval': search_result['trace'],
        },
    }
