"""证据约束问答：固定发布版本检索、引用校验与无证据不生成。"""

from __future__ import annotations

import json
import re
from typing import Any

from backend import retrieval
from backend import models
from backend.errors import ValidationFailure

from . import prompts

_ASCII_TOKEN_RE = re.compile(r'[a-z0-9]{2,}', re.IGNORECASE)
_CJK_RUN_RE = re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff]+')
_NUMBER_RE = re.compile(r'\d+(?:\.\d+)?')
_SENTENCE_SPLIT_RE = re.compile(r'(?<=[。！？；.!?;])\s*|\n+')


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
    return {
        'kb': kb,
        'version': version,
        'status': 'insufficient_evidence',
        'answer': message
        or '未在当前发布版本中找到足够证据。请上传或补充相关资料，确认知识并发布新版本后重试，或换一种更具体的问法。',
        'claims': [],
        'citations': [],
        'evidence': [],
        'notices': [{'code': 'insufficient_evidence', 'message': '当前发布版本没有可支持回答的证据'}],
        'trace': {
            'model_called': False,
            'generator': None,
            'evidence_count': 0,
            'retrieval': trace,
        },
    }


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
    config = (frozen.get('manifest') or {}).get('retrieval') or {}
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
    return {
        'kb': kb,
        'version': version,
        'status': status,
        'answer': answer_text,
        'claims': claims,
        'citations': citations,
        'evidence': evidence_entries,
        'notices': notices,
        'trace': {
            'model_called': model_called,
            'generator': generator_label,
            'evidence_count': len(evidence_entries),
            'retrieval': search_result['trace'],
        },
    }
