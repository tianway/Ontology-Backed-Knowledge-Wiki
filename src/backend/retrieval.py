"""发布版本检索与证据原文定位服务。"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

from psycopg import DataError
from psycopg.types.json import Jsonb

from .errors import NotFoundError, ValidationFailure
from . import models

_ASCII_WORD_RE = re.compile(r"[a-z0-9][a-z0-9_-]+", re.IGNORECASE)
_CJK_RUN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")
_WS_RE = re.compile(r"\s+")


def _norm_ws(value: str) -> str:
    return _WS_RE.sub('', value or '')


def _release_manifest(db, kb: str, version: str) -> dict:
    row = db.execute(
        'select manifest from releases where kb=%s and version=%s', (kb, version)
    ).fetchone()
    if not row:
        raise NotFoundError(f'未找到发布版本: {version}', stage='retrieval')
    manifest = row['manifest']
    if not isinstance(manifest, dict):
        raise ValidationFailure('发布清单无效', stage='retrieval')
    return manifest


def _chunk_records(kb: str, version: str, manifest: dict) -> list[dict]:
    records: list[dict] = []
    documents = manifest.get('documents') or {}
    for source_id, doc in sorted(documents.items()):
        if not isinstance(doc, dict):
            continue
        text = doc.get('text') or ''
        for chunk in doc.get('chunks') or []:
            if not isinstance(chunk, dict):
                continue
            loc = chunk.get('location') or {}
            cs = loc.get('char_start')
            ce = loc.get('char_end')
            if not isinstance(cs, int) or not isinstance(ce, int) or not (0 <= cs < ce <= len(text)):
                continue
            quote = text[cs:ce]
            records.append(
                {
                    'kb': kb,
                    'version': version,
                    'chunk_id': chunk.get('chunk_id'),
                    'kind': 'document',
                    'source_id': source_id,
                    'document_sha256': doc.get('sha256'),
                    'object_key': doc.get('object_key'),
                    'title': doc.get('title'),
                    'format': doc.get('format'),
                    'text': chunk.get('text') or quote,
                    'quote': quote,
                    'char_start': cs,
                    'char_end': ce,
                    'page': loc.get('page'),
                    'page_end': loc.get('page_end'),
                    'heading': loc.get('heading') or chunk.get('heading'),
                    'section_id': loc.get('section_id') or chunk.get('section_id'),
                    'section_title': loc.get('section_title') or chunk.get('section_title'),
                    'paragraph': loc.get('paragraph'),
                    'paragraph_end': loc.get('paragraph_end'),
                    'line_start': loc.get('line_start'),
                    'line_end': loc.get('line_end'),
                    'ocr': bool(loc.get('ocr')),
                    'ordinal': chunk.get('ordinal'),
                    'location': dict(loc),
                }
            )
    pages = manifest.get('pages') or {}
    for page_id, page in sorted(pages.items()):
        if not isinstance(page, dict):
            continue
        title = page.get('title') or page_id
        body = page.get('body') or ''
        quote = body if body else title
        records.append(
            {
                'kb': kb,
                'version': version,
                'chunk_id': f"page:{page_id}:v{page.get('revision', 1)}",
                'kind': 'page',
                'page_id': page_id,
                'page_revision': page.get('revision', 1),
                'title': title,
                'text': (title + '\n' + body).strip(),
                'quote': quote,
                'char_start': 0,
                'char_end': len(quote),
                'location': {
                    'page_id': page_id,
                    'page_revision': page.get('revision', 1),
                    'char_start': 0,
                    'char_end': len(quote),
                },
                'links': page.get('links') or [],
            }
        )
    return records


def _vector_literal(values: list[float] | Any) -> str:
    return '[' + ','.join(str(float(value)) for value in values) + ']'


def _release_embedder(manifest, embedder):
    if embedder is not None:
        return embedder
    config = manifest.get('retrieval') or {}
    model = config.get('embed_model')
    if model:
        return lambda text: models.embedding(text, model=model, base_url=config.get('embed_base_url'))
    return None


def _checked_vector(raw):
    if raw is None:
        raise ValidationFailure('嵌入向量缺失', stage='retrieval')
    try:
        vector = [float(value) for value in raw]
    except (TypeError, ValueError) as exc:
        raise ValidationFailure('嵌入向量包含非数字', stage='retrieval') from exc
    if not any(vector) or any(not math.isfinite(value) for value in vector):
        raise ValidationFailure('嵌入向量无效', stage='retrieval')
    return vector


def index_release(db, kb: str, version: str, manifest: dict | None = None, *, embedder: Any = None, heartbeat: Any = None) -> dict:
    # Make deletion plus replacement atomic, including callers that catch a validation error.
    with db.transaction():
        return _index_release(db, kb, version, manifest, embedder=embedder, heartbeat=heartbeat)


def _index_release(db, kb: str, version: str, manifest: dict | None = None, *, embedder: Any = None, heartbeat: Any = None) -> dict:
    """把发布版本中的资料分块与页面写入只读版本索引。"""
    if manifest is None:
        manifest = _release_manifest(db, kb, version)
    records = _chunk_records(kb, version, manifest)
    db.execute('delete from chunks where kb=%s and version=%s', (kb, version))
    dimensions = None
    checksum = hashlib.sha256()
    embedder = _release_embedder(manifest, embedder)
    for record in records:
        if heartbeat is not None:
            heartbeat()
        embedding = None
        if embedder is not None:
            vector = _checked_vector(embedder(record['text']))
            if dimensions is not None and dimensions != len(vector):
                raise ValidationFailure('同一发布版本的嵌入维度不一致', stage='retrieval')
            dimensions = len(vector)
            embedding = _vector_literal(vector)
            if heartbeat is not None:
                heartbeat()
        indexed_text = ' '.join(
            token for token, _weight in _query_tokens(
                '\n'.join((record.get('title') or '', record.get('heading') or '', record.get('text') or ''))
            )
        )
        checksum.update(json.dumps([record, indexed_text, embedding], sort_keys=True).encode())
        db.execute(
            """insert into chunks(kb,version,id,evidence,terms,embedding)
               values(%s,%s,%s,%s,to_tsvector('simple',%s),%s::vector)""",
            (kb, version, record['chunk_id'], Jsonb(record), indexed_text, embedding),
        )
    return {
        'kb': kb,
        'version': version,
        'chunks': len(records),
        'index_digest': checksum.hexdigest(),
        'dimensions': dimensions,
        'documents': len(manifest.get('documents') or {}),
        'pages': len(manifest.get('pages') or {}),
    }


def _query_tokens(query: str) -> list[tuple[str, float]]:
    text = query.strip().lower()
    if not text:
        return []
    weights: dict[str, float] = {}
    for match in _ASCII_WORD_RE.finditer(text):
        token = match.group(0)
        if len(token) >= 2:
            weights[token] = max(weights.get(token, 0.0), 1.5)
    for match in _CJK_RUN_RE.finditer(text):
        run = match.group(0)
        if len(run) == 1:
            weights[run] = max(weights.get(run, 0.0), 0.5)
            continue
        weights[run] = max(weights.get(run, 0.0), 1.5)
        for index in range(len(run) - 1):
            bigram = run[index:index + 2]
            weights[bigram] = max(weights.get(bigram, 0.0), 1.0)
    return sorted(weights.items(), key=lambda item: (-item[1], item[0]))


def _score_text(text: str, title: str | None, heading: str | None, tokens: list[tuple[str, float]], phrase: str) -> float:
    lowered = (text or '').lower()
    score = 0.0
    for token, weight in tokens:
        if token in lowered:
            score += weight
    if phrase and phrase in lowered:
        score += 4.0
    title_lower = (title or '').lower()
    heading_lower = (heading or '').lower()
    for token, _ in tokens:
        if token in title_lower:
            score += 1.5
            break
    for token, _ in tokens:
        if token in heading_lower:
            score += 0.5
            break
    return score


def _document_meta(manifest: dict, source_id: Any) -> dict:
    doc = (manifest.get('documents') or {}).get(source_id)
    return doc if isinstance(doc, dict) else {}


def _evidence_result(
    kb: str,
    version: str,
    manifest: dict,
    evidence: dict,
    *,
    kind: str,
    score: float,
    matched_by: list[str],
    extra: dict | None = None,
) -> dict:
    source_id = evidence.get('source_id') or evidence.get('document_id')
    doc = _document_meta(manifest, source_id)
    location = {
        key: evidence.get(key)
        for key in (
            'page', 'page_end', 'section_id', 'section_title', 'heading', 'paragraph',
            'paragraph_end', 'line_start', 'line_end', 'ocr',
        )
        if evidence.get(key) is not None
    }
    location['char_start'] = evidence.get('char_start')
    location['char_end'] = evidence.get('char_end')
    result = {
        'id': extra.get('id') if extra else evidence.get('chunk_id'),
        'kb': kb,
        'version': version,
        'kind': kind,
        'chunk_id': evidence.get('chunk_id'),
        'source_id': source_id,
        'document_sha256': evidence.get('document_sha256') or doc.get('sha256'),
        'object_key': doc.get('object_key'),
        'title': doc.get('title') or evidence.get('title'),
        'format': doc.get('format'),
        'text': evidence.get('quote'),
        'quote': evidence.get('quote'),
        'char_start': evidence.get('char_start'),
        'char_end': evidence.get('char_end'),
        'page': evidence.get('page'),
        'heading': evidence.get('heading'),
        'section_id': evidence.get('section_id'),
        'section_title': evidence.get('section_title'),
        'paragraph': evidence.get('paragraph'),
        'line_start': evidence.get('line_start'),
        'line_end': evidence.get('line_end'),
        'location': location,
        'score': score,
        'matched_by': matched_by,
    }
    if extra:
        result.update(extra)
    return result


def _graph_results(
    kb: str,
    version: str,
    manifest: dict,
    tokens: list[tuple[str, float]],
    phrase: str,
    query: str,
) -> list[dict]:
    graph = manifest.get('graph') or {}
    entities = [e for e in (graph.get('entities') or []) if isinstance(e, dict)]
    relations = [r for r in (graph.get('relations') or []) if isinstance(r, dict)]
    entity_map = {e.get('id'): e for e in entities if isinstance(e.get('id'), str)}
    results: list[dict] = []
    for entity in entities:
        props = entity.get('properties') if isinstance(entity.get('properties'), dict) else {}
        haystack = ' '.join(
            str(part)
            for part in (
                entity.get('id'),
                entity.get('type') or entity.get('type_id'),
                entity.get('name'),
                json.dumps(props, ensure_ascii=False),
            )
            if part
        )
        score = _score_text(haystack, entity.get('name'), None, tokens, phrase)
        if score <= 0:
            continue
        provenance = entity.get('provenance') or []
        for index, evidence in enumerate(provenance):
            if not isinstance(evidence, dict):
                continue
            results.append(
                _evidence_result(
                    kb,
                    version,
                    manifest,
                    evidence,
                    kind='entity',
                    score=score,
                    matched_by=['graph'],
                    extra={
                        'id': f"entity:{entity.get('id')}:{index}",
                        'entity_id': entity.get('id'),
                        'entity_type': entity.get('type') or entity.get('type_id'),
                        'entity_name': entity.get('name'),
                        'entity_properties': props,
                    },
                )
            )
    for relation in relations:
        kind = relation.get('kind') or relation.get('relation') or relation.get('type') or relation.get('id')
        source_entity = entity_map.get(relation.get('source')) or {}
        target_entity = entity_map.get(relation.get('target')) or {}
        props = relation.get('properties') if isinstance(relation.get('properties'), dict) else {}
        haystack = ' '.join(
            str(part)
            for part in (
                relation.get('id'),
                kind,
                source_entity.get('name'),
                source_entity.get('id'),
                target_entity.get('name'),
                target_entity.get('id'),
                json.dumps(props, ensure_ascii=False),
            )
            if part
        )
        score = _score_text(haystack, None, None, tokens, phrase)
        if score <= 0:
            continue
        provenance = relation.get('provenance') or []
        if not provenance:
            provenance = []
            for endpoint in (source_entity, target_entity):
                for evidence in endpoint.get('provenance') or []:
                    if isinstance(evidence, dict):
                        provenance.append(evidence)
        for index, evidence in enumerate(provenance):
            if not isinstance(evidence, dict):
                continue
            results.append(
                _evidence_result(
                    kb,
                    version,
                    manifest,
                    evidence,
                    kind='relation',
                    score=score,
                    matched_by=['graph'],
                    extra={
                        'id': f"relation:{relation.get('id')}:{index}",
                        'relation_id': relation.get('id'),
                        'relation': kind,
                        'source_entity': relation.get('source'),
                        'target_entity': relation.get('target'),
                        'relation_info': {
                            'id': relation.get('id'),
                            'kind': kind,
                            'source': relation.get('source'),
                            'target': relation.get('target'),
                            'source_name': source_entity.get('name'),
                            'target_name': target_entity.get('name'),
                        },
                    },
                )
            )
    return results


def search(
    db,
    kb: str,
    version: str,
    query: str,
    limit: int = 5,
    *,
    mode: str = 'hybrid',
    embedder: Any = None,
) -> dict:
    """在指定 KB 的单个发布版本内执行全文/关系混合检索。"""
    if mode not in {'hybrid', 'fulltext', 'graph', 'vector'}:
        raise ValidationFailure(f'不支持的检索模式: {mode}', stage='retrieval')
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise ValidationFailure('检索条数必须为正整数', stage='retrieval')
    if not isinstance(query, str):
        raise ValidationFailure('查询必须为字符串', stage='retrieval')
    manifest = _release_manifest(db, kb, version)
    tokens = _query_tokens(query)
    phrase = query.strip().lower()
    if not tokens:
        return {
            'kb': kb,
            'version': version,
            'query': query,
            'results': [],
            'trace': {
                'mode': mode,
                'candidate_count': 0,
                'returned': 0,
                'methods': {},
                'index_source': 'chunks',
            },
        }

    results: list[dict] = []
    methods: dict[str, int] = {}
    index_source = 'chunks'
    if mode in ('hybrid', 'fulltext', 'vector'):
        sql_tokens = ' OR '.join(token for token, _weight in tokens)
        vector_embedder = _release_embedder(manifest, embedder)
        query_vector = []
        if mode in ('hybrid', 'vector') and vector_embedder and (manifest.get('documents') or manifest.get('pages')):
            query_vector = _checked_vector(vector_embedder(query))
        rows_by_id: dict[str, dict] = {}
        if mode in ('hybrid', 'fulltext'):
            fts_rows = db.execute(
                '''select id,evidence,ts_rank_cd(terms,websearch_to_tsquery('simple',%s)) as score
                   from chunks where kb=%s and version=%s
                     and terms @@ websearch_to_tsquery('simple',%s)
                   order by score desc,id limit %s''',
                (sql_tokens, kb, version, sql_tokens, max(limit * 8, 40)),
            ).fetchall()
            for row in fts_rows:
                evidence = dict(row['evidence'])
                evidence.update(kb=kb, version=version, _fts_score=float(row['score']), _vector_score=None)
                rows_by_id[row['id']] = evidence
        if query_vector:
            try:
                vector_rows = db.execute(
                    '''select id,evidence,embedding <=> %s::vector as distance
                       from chunks where kb=%s and version=%s and embedding is not null
                       order by embedding <=> %s::vector,id limit %s''',
                    (_vector_literal(query_vector), kb, version, _vector_literal(query_vector), max(limit * 8, 40)),
                ).fetchall()
            except DataError as exc:
                raise ValidationFailure('查询嵌入维度与发布索引不匹配', stage='retrieval') from exc
            for row in vector_rows:
                evidence = dict(row['evidence'])
                if evidence.get('chunk_id') in rows_by_id:
                    record = rows_by_id[evidence['chunk_id']]
                else:
                    record = evidence
                    record.update(kb=kb, version=version, _fts_score=0.0)
                    rows_by_id[row['id']] = record
                record['_vector_score'] = max(0.0, 1.0 - float(row['distance']))
        for record in rows_by_id.values():
            text = record.get('text') or record.get('quote') or ''
            score = float(record.get('_fts_score') or 0)
            matched_by: list[str] = []
            if score > 0:
                matched_by.append('fulltext')
            similarity = record.get('_vector_score')
            if isinstance(similarity, (int, float)) and similarity > 0:
                score += float(similarity)
                if similarity > 0.05:
                    matched_by.append('vector')
            if score <= 0:
                continue
            result = {
                'id': record.get('chunk_id'),
                'kb': kb,
                'version': version,
                'kind': record.get('kind', 'document'),
                'chunk_id': record.get('chunk_id'),
                'source_id': record.get('source_id'),
                'document_sha256': record.get('document_sha256'),
                'object_key': record.get('object_key'),
                'title': record.get('title'),
                'format': record.get('format'),
                'text': record.get('text'),
                'quote': record.get('quote'),
                'char_start': record.get('char_start'),
                'char_end': record.get('char_end'),
                'page': record.get('page'),
                'heading': record.get('heading'),
                'section_id': record.get('section_id'),
                'section_title': record.get('section_title'),
                'paragraph': record.get('paragraph'),
                'line_start': record.get('line_start'),
                'line_end': record.get('line_end'),
                'location': record.get('location') or {},
                'score': round(score, 6),
                'matched_by': matched_by,
            }
            if record.get('kind') == 'page':
                result['page_id'] = record.get('page_id')
                result['page_revision'] = record.get('page_revision')
            results.append(result)
            for method in matched_by:
                methods[method] = methods.get(method, 0) + 1

    if mode in ('hybrid', 'graph'):
        graph_results = _graph_results(kb, version, manifest, tokens, phrase, query)
        for result in graph_results:
            methods['graph'] = methods.get('graph', 0) + 1
        results.extend(graph_results)

    merged: dict[tuple, dict] = {}
    for result in results:
        key = (
            result.get('kind'),
            result.get('entity_id') or result.get('relation_id') or result.get('page_id') or result.get('chunk_id'),
            result.get('char_start'),
            result.get('char_end'),
            result.get('source_id'),
        )
        existing = merged.get(key)
        if existing is None:
            merged[key] = result
        else:
            if result.get('score', 0) > existing.get('score', 0):
                existing['score'] = result.get('score', 0)
            for method in result.get('matched_by') or []:
                if method not in existing['matched_by']:
                    existing['matched_by'].append(method)
    ordered = sorted(
        merged.values(),
        key=lambda item: (
            -float(item.get('score') or 0),
            str(item.get('kind') or ''),
            str(item.get('source_id') or ''),
            int(item.get('char_start') or 0),
        ),
    )
    rerank_model = (manifest.get('retrieval') or {}).get('rerank_model')
    if mode == 'hybrid' and rerank_model:
        documents = [item for item in ordered if item['kind'] == 'document'][:max(limit * 8, 40)]
        if documents:
            ranked = models.rerank(query, [item['text'] for item in documents], model=rerank_model,
                                   base_url=(manifest.get('retrieval') or {}).get('rerank_base_url'))
            for index, score in ranked or []:
                item = documents[index]
                item['score'] = round(item['score'] + score, 6)
                item['matched_by'].append('rerank')
            methods['rerank'] = len(ranked or [])
            ordered.sort(key=lambda item: -item['score'])
    trimmed = ordered[:limit]
    return {
        'kb': kb,
        'version': version,
        'query': query,
        'results': trimmed,
        'trace': {
            'mode': mode,
            'candidate_count': len(ordered),
            'returned': len(trimmed),
            'methods': methods,
            'index_source': index_source,
        },
    }


def resolve_evidence(
    db,
    kb: str,
    version: str,
    locator: dict,
    *,
    store: Any = None,
) -> dict:
    """将证据定位解析回发布版本绑定的原文精确字符区间。"""
    if not isinstance(locator, dict):
        raise ValidationFailure('证据定位必须为对象', stage='retrieval')
    manifest = _release_manifest(db, kb, version)
    kind = locator.get('kind')
    page_id = locator.get('page_id')
    if kind == 'page' or (page_id and not (locator.get('source_id') or locator.get('document_id'))):
        pages = manifest.get('pages') or {}
        page = pages.get(page_id)
        if not isinstance(page, dict):
            raise NotFoundError(f'发布版本中不存在页面: {page_id}', stage='retrieval')
        body = page.get('body') or ''
        title = page.get('title') or page_id
        cs = locator.get('char_start')
        ce = locator.get('char_end')
        if isinstance(cs, int) and not isinstance(cs, bool) and isinstance(ce, int) and not isinstance(ce, bool):
            if not (0 <= cs < ce <= len(body)):
                raise ValidationFailure('页面证据字符区间越界', stage='retrieval')
            quote = body[cs:ce]
            claimed = locator.get('quote')
            if isinstance(claimed, str) and _norm_ws(claimed) != _norm_ws(quote):
                raise ValidationFailure('页面证据引文与正文不一致', stage='retrieval')
        else:
            cs, ce = 0, len(body)
            quote = body
        return {
            'kb': kb,
            'version': version,
            'kind': 'page',
            'page_id': page_id,
            'page_revision': page.get('revision', 1),
            'title': title,
            'body': body,
            'quote': quote,
            'char_start': cs,
            'char_end': ce,
            'links': page.get('links') or [],
            'evidence': page.get('evidence') or [],
            'original_verified': False,
            'locator': {
                'kind': 'page',
                'page_id': page_id,
                'page_revision': page.get('revision', 1),
                'char_start': cs,
                'char_end': ce,
            },
        }

    source_id = locator.get('source_id') or locator.get('document_id')
    documents = manifest.get('documents') or {}
    doc = documents.get(source_id)
    if not isinstance(doc, dict):
        raise ValidationFailure(
            f'发布版本 {version} 中不存在资料: {source_id}', stage='retrieval', field='source_id'
        )
    text = doc.get('text')
    if not isinstance(text, str):
        raise ValidationFailure(f'资料 {source_id} 缺少文本', stage='retrieval')
    sha = doc.get('sha256')
    claimed_sha = locator.get('document_sha256') or locator.get('sha256')
    if claimed_sha is not None and claimed_sha != sha:
        raise ValidationFailure(
            f'证据绑定的资料版本与发布版本不一致: {source_id}', stage='retrieval', field='document_sha256'
        )
    chunk_id = locator.get('chunk_id')
    chunk = None
    if chunk_id is not None:
        chunk = next(
            (
                item
                for item in (doc.get('chunks') or [])
                if isinstance(item, dict) and item.get('chunk_id') == chunk_id
            ),
            None,
        )
        if chunk is None:
            raise ValidationFailure(
                f'发布版本中不存在分块: {chunk_id}', stage='retrieval', field='chunk_id'
            )
    loc = (chunk or {}).get('location') or {}
    cs = locator.get('char_start')
    ce = locator.get('char_end')
    if cs is None and isinstance(loc.get('char_start'), int):
        cs = loc['char_start']
    if ce is None and isinstance(loc.get('char_end'), int):
        ce = loc['char_end']
    if (
        not isinstance(cs, int)
        or isinstance(cs, bool)
        or not isinstance(ce, int)
        or isinstance(ce, bool)
        or not (0 <= cs < ce <= len(text))
    ):
        raise ValidationFailure('证据字符区间无效', stage='retrieval', field='char_start')
    if chunk is not None:
        cstart = loc.get('char_start')
        cend = loc.get('char_end')
        if isinstance(cstart, int) and isinstance(cend, int) and not (cstart <= cs and ce <= cend):
            raise ValidationFailure('证据字符区间不属于所引分块', stage='retrieval', field='char_start')
    canonical = text[cs:ce]
    claimed_quote = locator.get('quote')
    if claimed_quote is not None:
        if not isinstance(claimed_quote, str) or _norm_ws(claimed_quote) != _norm_ws(canonical):
            raise ValidationFailure('证据引文与原文区间不一致', stage='retrieval', field='quote')
    original_verified = False
    if store is not None:
        raw = store.read(kb, doc.get('object_key'))
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValidationFailure('资料原件摘要与发布版本不一致', stage='retrieval')
        original_verified = True
    resolved_location = {
        'char_start': cs,
        'char_end': ce,
    }
    for key in (
        'page', 'page_end', 'section_id', 'section_title', 'heading', 'paragraph',
        'paragraph_end', 'line_start', 'line_end', 'ocr',
    ):
        value = locator.get(key)
        if value is None:
            value = loc.get(key)
        if value is not None:
            resolved_location[key] = value
    result = {
        'kb': kb,
        'version': version,
        'kind': 'document',
        'source_id': source_id,
        'chunk_id': chunk_id,
        'document_sha256': sha,
        'object_key': doc.get('object_key'),
        'filename': doc.get('filename'),
        'format': doc.get('format'),
        'title': doc.get('title'),
        'char_start': cs,
        'char_end': ce,
        'quote': canonical,
        'location': resolved_location,
        'original_verified': original_verified,
        'locator': {
            'kb': kb,
            'version': version,
            'kind': 'document',
            'source_id': source_id,
            'chunk_id': chunk_id,
            'document_sha256': sha,
            'char_start': cs,
            'char_end': ce,
        },
    }
    for key in (
        'page', 'page_end', 'section_id', 'section_title', 'heading', 'paragraph',
        'paragraph_end', 'line_start', 'line_end', 'ocr',
    ):
        result[key] = resolved_location.get(key)
    for key in ('entity_id', 'relation_id', 'relation', 'entity_name', 'entity_type'):
        if locator.get(key) is not None:
            result[key] = locator[key]
    return result
