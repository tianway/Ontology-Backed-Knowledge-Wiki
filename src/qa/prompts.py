"""通用证据问答提示词与结构化响应解析。"""

from __future__ import annotations

import json
import re

SYSTEM_PROMPT = """你是知识库证据问答助手。
规则：
1. 只能使用用户消息中提供的证据回答，不得使用证据之外的知识或猜测。
2. 每个结论都必须引用证据 id（例如 e1），evidence_ids 必须来自提供的证据列表。
3. 若证据不足以回答问题，请在 answer 中说明证据不足，不要编造结论。
4. 只输出 JSON 对象，格式为：
{"answer": "回答文本", "claims": [{"text": "可核验的结论", "evidence_ids": ["e1"]}]}
5. claims 中不得包含证据没有支持的数字、名称或断言。"""

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def format_evidence(evidence: list[dict]) -> list[dict]:
    """只向生成器暴露查询证据及其定位，不暴露整篇资料。"""
    formatted: list[dict] = []
    for item in evidence or []:
        if not isinstance(item, dict):
            continue
        entry = {
            'id': item.get('id') or item.get('citation_id'),
            'version': item.get('version'),
            'kind': item.get('kind'),
            'title': item.get('title'),
            'quote': item.get('quote'),
            'source_id': item.get('source_id'),
            'chunk_id': item.get('chunk_id'),
        }
        for key in (
            'page', 'page_id', 'section_id', 'section_title', 'heading', 'paragraph',
            'char_start', 'char_end', 'line_start', 'line_end',
        ):
            if item.get(key) is not None:
                entry[key] = item[key]
        formatted.append(entry)
    return formatted


def build_messages(question: str, evidence: list[dict]) -> list[dict]:
    payload = {
        'question': question,
        'evidence': format_evidence(evidence),
    }
    return [
        {'role': 'system', 'content': SYSTEM_PROMPT},
        {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)},
    ]


def parse_response(raw: object) -> dict:
    """解析生成器输出；无法解析时保留纯文本且不生成任何引用结论。"""
    if isinstance(raw, dict):
        data = raw
        error = None
    else:
        text = '' if raw is None else str(raw)
        cleaned = _FENCE_RE.sub('', text.strip()).strip()
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                data = parsed
                error = None
            else:
                return {'answer': text.strip(), 'claims': [], 'parse_error': 'response_not_object'}
        except (json.JSONDecodeError, ValueError):
            return {'answer': text.strip(), 'claims': [], 'parse_error': 'invalid_json'}
    answer = data.get('answer')
    answer = answer if isinstance(answer, str) else ('' if answer is None else str(answer))
    claims: list[dict] = []
    raw_claims = data.get('claims')
    if isinstance(raw_claims, list):
        for item in raw_claims:
            if not isinstance(item, dict):
                continue
            text = item.get('text') or item.get('claim') or item.get('statement')
            if not isinstance(text, str) or not text.strip():
                continue
            ids = item.get('evidence_ids')
            if ids is None:
                ids = item.get('citations')
            if isinstance(ids, str):
                ids = [ids]
            if not isinstance(ids, list):
                ids = []
            clean_ids = [value for value in ids if isinstance(value, str)]
            claims.append({'text': text.strip(), 'evidence_ids': clean_ids})
    result = {'answer': answer.strip(), 'claims': claims}
    if error:
        result['parse_error'] = error
    return result
