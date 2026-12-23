"""Optional OpenAI-compatible model adapters with explicit per-task settings."""

from __future__ import annotations

import json
import math
import os
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import urlsplit

from .errors import ConfigurationError, ValidationFailure


class ModelRequestTimeout(ConfigurationError):
    pass


class ChatOutputTruncated(ValidationFailure):
    pass


def _request_json(url: str, payload: dict[str, Any], key: str, timeout: float) -> dict[str, Any]:
    headers = {'Content-Type': 'application/json'}
    if key:
        headers['Authorization'] = f'Bearer {key}'
    request = urllib.request.Request(
        url, data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
        headers=headers, method='POST',
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            value = json.loads(response.read().decode('utf-8'))
    except Exception as exc:
        cause = exc.reason if isinstance(exc, urllib.error.URLError) else exc
        if isinstance(cause, TimeoutError):
            raise ModelRequestTimeout('模型服务响应超时，请重试', stage='model') from exc
        raise ConfigurationError(f'模型服务请求失败: {type(exc).__name__}', stage='model') from exc
    if not isinstance(value, dict):
        raise ValidationFailure('模型服务返回格式无效', stage='model')
    return value


def _setting(task: str, suffix: str, *fallbacks: str) -> str:
    for name in (f'{task}_{suffix}', *fallbacks):
        value = os.getenv(name, '').strip()
        if value:
            return value
    return ''


def model_name(task: str) -> str | None:
    return _setting(task, 'MODEL') or None


def _config(task: str, pinned: str | None = None, base_url: str | None = None) -> tuple[str, str, str, float] | None:
    model = pinned or model_name(task)
    base_url = base_url or _setting(task, 'BASE_URL', 'OPENAI_BASE_URL')
    if not model:
        return None
    key = _setting(task, 'API_KEY', 'OPENAI_API_KEY')
    timeout_text = _setting(task, 'TIMEOUT_SECONDS') or '30'
    try:
        timeout = max(1.0, min(float(timeout_text), 300.0))
    except ValueError:
        raise ValidationFailure(f'{task}_TIMEOUT_SECONDS 必须是数字', stage='model')
    return model, base_url.rstrip('/'), key, timeout


def embedding(text: str, *, model: str | None = None, base_url: str | None = None) -> list[float] | None:
    config = _config('EMBED', model, base_url)
    if config is None:
        return None
    selected_model, base_url, key, timeout = config
    if not base_url:
        raise ConfigurationError('已指定嵌入模型但未配置 EMBED_BASE_URL', stage='model')
    response = _request_json(
        base_url + '/embeddings', {'model': selected_model, 'input': text}, key, timeout,
    )
    data = response.get('data')
    if not isinstance(data, list) or not data or not isinstance(data[0], dict):
        raise ValidationFailure('嵌入模型未返回向量', stage='model')
    vector = data[0].get('embedding')
    if not isinstance(vector, list) or not vector:
        raise ValidationFailure('嵌入向量为空', stage='model')
    try:
        result = [float(item) for item in vector]
    except (TypeError, ValueError) as exc:
        raise ValidationFailure('嵌入向量包含非数字', stage='model') from exc
    if any(not math.isfinite(item) for item in result):
        raise ValidationFailure('嵌入向量包含非有限数值', stage='model')
    return result


def chat(
    messages: list[dict[str, Any]], *, model: str | None = None, base_url: str | None = None,
    structured: bool = False,
) -> str | None:
    config = _config('CHAT', model, base_url)
    if config is None:
        return None
    selected_model, base_url, key, timeout = config
    if not base_url:
        raise ConfigurationError('已指定聊天模型但未配置 CHAT_BASE_URL', stage='model')
    payload = {'model': selected_model, 'messages': messages, 'temperature': 0}
    if structured and urlsplit(base_url).hostname == 'api.deepseek.com':
        payload['thinking'] = {'type': 'disabled'}
    response = _request_json(base_url + '/chat/completions', payload, key, timeout)
    choices = response.get('choices')
    if not isinstance(choices, list) or not choices:
        raise ValidationFailure('聊天模型未返回回答', stage='model')
    choice = choices[0] if isinstance(choices[0], dict) else {}
    if structured and choice.get('finish_reason') == 'length':
        raise ChatOutputTruncated('抽取模型达到输出上限', stage='model')
    message = choice.get('message')
    content = message.get('content') if isinstance(message, dict) else None
    return content if isinstance(content, str) else None


def rerank(query: str, documents: list[str], *, model: str | None = None, base_url: str | None = None) -> list[tuple[int, float]] | None:
    config = _config('RERANK', model, base_url)
    if config is None:
        return None
    model, base_url, key, timeout = config
    if not base_url:
        raise ConfigurationError('已指定重排模型但未配置 RERANK_BASE_URL', stage='model')
    response = _request_json(
        base_url + '/rerank',
        {'model': model, 'query': query, 'documents': documents, 'top_n': len(documents)},
        key,
        timeout,
    )
    results = response.get('results')
    if not isinstance(results, list):
        raise ValidationFailure('重排模型未返回结果列表', stage='model')
    ranked = []
    seen = set()
    for item in results:
        if not isinstance(item, dict):
            raise ValidationFailure('重排结果项无效', stage='model')
        index = item.get('index')
        score = item.get('relevance_score', item.get('score'))
        if (type(index) is not int or not 0 <= index < len(documents) or index in seen
                or type(score) not in (int, float) or not math.isfinite(score)):
            raise ValidationFailure('重排结果索引或分数无效', stage='model')
        seen.add(index)
        ranked.append((index, float(score)))
    return ranked
