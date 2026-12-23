import hmac
import json
import os
from typing import Annotated, Literal
from fastapi import FastAPI, Depends, Header, HTTPException, File, Form, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, StringConstraints, Field
from psycopg.types.json import Jsonb
from . import ingest, knowledge, models, retrieval
from .errors import BackendError, NotFoundError, ValidationFailure, safe_error_message
from .store import (
    Store, library, uid, save, release, conflict,
    job_view, claim_job, heartbeat_job, fail_job, retry_job, process_job,
    complete_job, cancel_job,
)
from .document_jobs import enqueue, queue_extraction
from .parsing import estimate_page_count

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
EDIT = ('owner', 'editor')
REVIEW = ('owner', 'reviewer')
STAFF = (*EDIT, 'reviewer')


class Library(BaseModel):
    name: Name


class Member(BaseModel):
    actor: Name
    role: Literal['editor', 'reviewer', 'reader', 'remove']


class Login(BaseModel):
    account: Name
    password: Annotated[str, StringConstraints(min_length=1, max_length=1024)]


class Query(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
    limit: int = Field(default=5, ge=1, le=20)


class GraphQuery(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)] | None = None
    entity_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)] | None = None
    max_depth: int = Field(default=2, ge=0, le=6)
    max_nodes: int = Field(default=50, ge=1, le=200)
    max_edges: int = Field(default=100, ge=1, le=500)
    relation_types: list[Name] | None = None


def require_revision(body):
    revision = body.get('revision') if isinstance(body, dict) else None
    if not isinstance(revision, int) or isinstance(revision, bool):
        raise HTTPException(422, '需要提供基准修订')
    return revision


def draft_references_source(draft, source_id):
    def contains_reference(value):
        if isinstance(value, dict):
            if (value.get('source_id') or value.get('document_id')) == source_id:
                return True
            return any(contains_reference(child) for child in value.values())
        if isinstance(value, list):
            return any(contains_reference(child) for child in value)
        return False

    graph = (draft or {}).get('graph') or {}
    pages = (draft or {}).get('pages') or {}
    return contains_reference(pages) or contains_reference(graph)


def schema_affected(old, new, draft):
    old = old if isinstance(old, dict) else {}
    new = new if isinstance(new, dict) else {}
    old_types = {t.get('id'): t for t in old.get('types', []) if isinstance(t, dict) and isinstance(t.get('id'), str)}
    new_types = {t.get('id'): t for t in new.get('types', []) if isinstance(t, dict) and isinstance(t.get('id'), str)}
    removed_types = set(old_types) - set(new_types)
    changed_types = {tid for tid in set(old_types) & set(new_types) if old_types[tid] != new_types[tid]}
    old_rels = {r.get('id') for r in old.get('relations', []) if isinstance(r, dict) and isinstance(r.get('id'), str)}
    new_rels = {r.get('id') for r in new.get('relations', []) if isinstance(r, dict) and isinstance(r.get('id'), str)}
    removed_rels = old_rels - new_rels
    changed_rels = {rid for rid in old_rels & new_rels
                    if next((r for r in old.get('relations', []) if isinstance(r, dict) and r.get('id') == rid), None)
                    != next((r for r in new.get('relations', []) if isinstance(r, dict) and r.get('id') == rid), None)}
    graph = draft.get('graph') if isinstance(draft, dict) else {}
    graph = graph if isinstance(graph, dict) else {}
    affected_entities = []
    entity_ids = set()
    for entity in graph.get('entities', []):
        if not isinstance(entity, dict):
            continue
        tid = entity.get('type') or entity.get('type_id') or entity.get('kind')
        if tid in removed_types or tid in changed_types:
            eid = entity.get('id')
            affected_entities.append(eid)
            if isinstance(eid, str):
                entity_ids.add(eid)
    affected_relations = []
    for rel in graph.get('relations', []):
        if not isinstance(rel, dict):
            continue
        kind = rel.get('kind') or rel.get('relation') or rel.get('type') or rel.get('id')
        if kind in removed_rels or kind in changed_rels or rel.get('source') in entity_ids or rel.get('target') in entity_ids:
            affected_relations.append(rel.get('id') or f"{rel.get('source')}->{rel.get('target')}")
    affected_pages = []
    changed_tokens = {x for x in [*removed_types, *changed_types, *removed_rels, *changed_rels, *entity_ids] if x}
    pages = draft.get('pages') if isinstance(draft, dict) else {}
    if isinstance(pages, dict):
        for page_id, page in pages.items():
            text = json.dumps(page, ensure_ascii=False, default=str)
            if any(str(token) in text for token in changed_tokens):
                affected_pages.append(page_id)
    return {'entities': affected_entities, 'relations': affected_relations, 'pages': affected_pages}


def resolve_page_evidence(documents, evidence):
    if evidence is None:
        return None
    items = [evidence] if isinstance(evidence, dict) else evidence
    if not isinstance(items, list):
        return evidence
    resolved = []
    for item in items:
        if not isinstance(item, dict):
            resolved.append(item)
            continue
        entry = dict(item)
        if entry.get('char_start') is None or entry.get('char_end') is None:
            source_id = entry.get('source_id') or entry.get('document_id')
            doc = documents.get(source_id) if isinstance(documents, dict) else None
            quote = entry.get('quote')
            if isinstance(doc, dict) and isinstance(quote, str) and quote:
                text = doc.get('text') or ''
                start = text.find(quote)
                if start >= 0:
                    end = start + len(quote)
                    entry['source_id'] = source_id
                    entry['char_start'] = start
                    entry['char_end'] = end
                    if doc.get('sha256') and not entry.get('document_sha256'):
                        entry['document_sha256'] = doc['sha256']
                    for chunk in doc.get('chunks') or []:
                        loc = chunk.get('location') or {}
                        cs = loc.get('char_start')
                        ce = loc.get('char_end')
                        if isinstance(cs, int) and isinstance(ce, int) and cs <= start and end <= ce:
                            entry['chunk_id'] = chunk.get('chunk_id')
                            break
        resolved.append(entry)
    return resolved


def create_app(store=None, tokens=None, accounts=None, query_suggestions=None):
    app = FastAPI(title='ontology-backed-knowledge-wiki')
    if tokens is None:
        tokens = json.loads(os.environ['WIKI_TOKENS'])
    if not isinstance(tokens, dict) or not tokens or not all(
        isinstance(x, str) and x.strip() for x in [*tokens, *tokens.values()]
    ):
        raise ValueError('请配置 WIKI_TOKENS')
    if accounts is None:
        raw_accounts = os.getenv('WIKI_ACCOUNTS', '').strip()
        accounts = json.loads(raw_accounts) if raw_accounts else {}
    if not isinstance(accounts, dict):
        raise ValueError('WIKI_ACCOUNTS 必须是 JSON 对象')
    for account, credentials in accounts.items():
        if (
            not isinstance(account, str)
            or not account.strip()
            or not isinstance(credentials, dict)
            or not isinstance(credentials.get('password'), str)
            or not credentials['password']
            or not isinstance(credentials.get('token'), str)
            or credentials.get('token') not in tokens
        ):
            raise ValueError('WIKI_ACCOUNTS 中的账户配置无效')
    if query_suggestions is None:
        raw_suggestions = os.getenv('WIKI_QUERY_SUGGESTIONS', '').strip()
        query_suggestions = json.loads(raw_suggestions) if raw_suggestions else []
    if (
        not isinstance(query_suggestions, list)
        or any(not isinstance(question, str) or not question.strip() for question in query_suggestions)
    ):
        raise ValueError('WIKI_QUERY_SUGGESTIONS 必须是非空问题组成的 JSON 数组')
    store = store or Store(os.environ['DATABASE_URL'])
    app.state.store = store
    identities = set(tokens.values())

    @app.exception_handler(BackendError)
    def backend_error(_request, exc: BackendError):
        payload = exc.to_dict()
        payload['detail'] = safe_error_message(exc.message)
        if payload.get('file'):
            payload['file'] = safe_error_message(payload['file'])
        details = payload.get('details')
        if isinstance(details, dict) and 'issues' in details and 'issues' not in payload:
            payload['issues'] = details['issues']
        return JSONResponse(status_code=exc.http_status, content=payload)

    def identify(authorization: str = Header('')):
        if not authorization.startswith('Bearer ') or authorization[7:] not in tokens:
            raise HTTPException(401, '请提供访问令牌')
        return tokens[authorization[7:]]

    def job_payload(job, role='owner'):
        return job_view(job, detail=(role != 'reader'))

    @app.get('/health')
    def health():
        with store.connect() as db:
            db.execute('select 1')
        return {'ok': True}

    @app.post('/api/auth/login')
    def login(body: Login):
        credentials = accounts.get(body.account)
        if not accounts:
            raise HTTPException(503, '登录账户尚未配置')
        if not credentials or not hmac.compare_digest(
            credentials['password'].encode('utf-8'), body.password.encode('utf-8')
        ):
            raise HTTPException(401, '账户或密码错误')
        return {'token': credentials['token']}

    @app.get('/api/status')
    def status(actor=Depends(identify)):
        with store.connect() as db:
            rows = db.execute('''select id,name,state,active,role from libraries join members on id=kb
                where actor=%s order by name,id''', (actor,)).fetchall()
        state = next(
            (s for s in ['building', 'failed', 'published'] if any(r['state'] == s for r in rows)),
            'uninitialized',
        )
        return {'state': state, 'libraries': rows}

    @app.post('/api/kb')
    def create(body: Library, actor=Depends(identify)):
        kb = uid()
        draft = dict(
            ontology=None, ontology_version=None, documents={}, pages={},
            graph=dict(entities=[], relations=[], claims=[]), candidate=None,
        )
        with store.connect() as db:
            db.execute('insert into libraries(id,name,draft) values(%s,%s,%s)', (kb, body.name, Jsonb(draft)))
            db.execute("insert into members values(%s,%s,'owner')", (kb, actor))
        return {'id': kb}

    @app.delete('/api/kb/{kb}')
    def delete_library(kb: str, revision: int | None = None, actor=Depends(identify)):
        with store.connect() as db:
            row = library(db, kb, actor, ['owner'], lock=True)
            if revision is not None and row['revision'] != revision:
                conflict(row['revision'])
            db.execute(
                "update jobs set state='cancelled',lease=null,expires=null "
                "where kb=%s and state in ('queued','building')",
                (kb,),
            )
            db.execute("select set_config('okw.deleting_kb', %s, true)", (kb,))
            db.execute('delete from relations where kb=%s', (kb,))
            db.execute('delete from entities where kb=%s', (kb,))
            db.execute('delete from chunks where kb=%s', (kb,))
            db.execute('delete from artifacts where kb=%s', (kb,))
            db.execute('delete from releases where kb=%s', (kb,))
            db.execute('delete from ontology_candidates where kb=%s', (kb,))
            db.execute('delete from ontology_versions where kb=%s', (kb,))
            db.execute('delete from revisions where kb=%s', (kb,))
            db.execute('delete from jobs where kb=%s', (kb,))
            db.execute('delete from members where kb=%s', (kb,))
            db.execute('delete from libraries where id=%s', (kb,))
        store.delete_library_objects(kb)
        return {'id': kb}

    @app.put('/api/kb/{kb}/members')
    def membership(kb: str, body: Member, actor=Depends(identify)):
        with store.connect() as db:
            library(db, kb, actor, ['owner'])
            if body.actor == actor or body.actor not in identities:
                raise HTTPException(422, '请选择其他有效用户')
            if body.role == 'remove':
                db.execute('delete from members where kb=%s and actor=%s', (kb, body.actor))
            else:
                db.execute(
                    'insert into members values(%s,%s,%s) on conflict(kb,actor) do update set role=excluded.role',
                    (kb, body.actor, body.role),
                )
        return body

    @app.get('/api/kb/{kb}')
    def detail(kb: str, actor=Depends(identify)):
        with store.connect() as db:
            row = library(db, kb, actor)
            draft = row.get('draft') or {}
            documents = draft.get('documents') or {}
            if isinstance(documents, dict):
                for document in documents.values():
                    if not isinstance(document, dict):
                        continue
                    page_count = document.get('page_count')
                    if not isinstance(page_count, int) or page_count <= 0:
                        document['page_count'] = estimate_page_count(str(document.get('text') or ''))
            if row['role'] == 'reader':
                row['published'] = row.pop('draft')
            else:
                row['jobs'] = [
                    {**job_view(job), 'filename': job['manifest'].get('filename')} for job in db.execute(
                        'select * from jobs where kb=%s order by created desc,id', (kb,),
                    ).fetchall()
                ]
                row['revisions'] = db.execute(
                    'select revision,actor,action,created from revisions where kb=%s order by revision desc',
                    (kb,),
                ).fetchall()
                row['ontology_versions'] = db.execute(
                    'select version,revision,actor,created from ontology_versions where kb=%s order by created desc',
                    (kb,),
                ).fetchall()
            row['versions'] = db.execute(
                'select version,digest,created from releases where kb=%s order by created desc',
                (kb,),
            ).fetchall()
            return row

    @app.get('/api/kb/{kb}/query/suggestions')
    def query_suggestions_for_kb(kb: str, actor=Depends(identify)):
        with store.connect() as db:
            library(db, kb, actor)
        return {'questions': query_suggestions}

    @app.post('/api/kb/{kb}/query')
    def ask(kb: str, body: Query, actor=Depends(identify)):
        with store.connect() as db:
            version = library(db, kb, actor)['active']
            if not version:
                return {'version': None, 'answer': '请先导入资料，审核并发布知识版本。', 'evidence': [], 'status': 'uninitialized'}
            frozen = release(db, kb, version)
            try:
                from qa.search import answer
            except ImportError:
                return {'version': version, 'answer': '已绑定发布版本，暂无检索适配器。', 'evidence': [], 'status': 'ok'}
            return answer(db, kb, frozen, body.question, body.limit, actor=actor, store=store)

    @app.get('/api/kb/{kb}/releases/{version}/documents/{source_id}')
    def source_at_version(kb: str, version: str, source_id: str, actor=Depends(identify)):
        with store.connect() as db:
            library(db, kb, actor)
            manifest = release(db, kb, version)['manifest']
            doc = manifest['documents'].get(source_id)
            if not doc:
                raise NotFoundError('该版本没有此资料', stage='retrieval')
            return {'version': version, 'source_id': source_id, 'sha256': doc['sha256'],
                    'title': doc['title'], 'text': doc['text']}

    @app.get('/api/kb/{kb}/graph')
    def published_graph(kb: str, actor=Depends(identify)):
        with store.connect() as db:
            version = library(db, kb, actor)['active']
            graph = release(db, kb, version)['manifest']['graph'] if version else {}
            return {'version': version, **{key: graph.get(key, []) for key in ('entities', 'relations', 'claims')}}

    @app.post('/api/kb/{kb}/graph/query')
    def query_graph(kb: str, body: GraphQuery, actor=Depends(identify)):
        if body.question is None and body.entity_id is None:
            raise HTTPException(422, '需要提供问题或起始实体')
        with store.connect() as db:
            version = library(db, kb, actor)['active']
            if not version:
                return {
                    'kb': kb,
                    'version': None,
                    'status': 'uninitialized',
                    'query': {
                        'question': body.question,
                        'entity_id': body.entity_id,
                        'max_depth': body.max_depth,
                        'max_nodes': body.max_nodes,
                        'max_edges': body.max_edges,
                        'relation_types': body.relation_types,
                    },
                    'seed_entity_ids': [],
                    'nodes': [],
                    'edges': [],
                    'truncated': False,
                    'truncation': {'depth': False, 'nodes': False, 'edges': False},
                }
            release(db, kb, version)
            return retrieval.graph_query(
                db,
                kb,
                version,
                question=body.question,
                entity_id=body.entity_id,
                max_depth=body.max_depth,
                max_nodes=body.max_nodes,
                max_edges=body.max_edges,
                relation_types=body.relation_types,
            )

    @app.post('/api/kb/{kb}/ontology/validate')
    def validate(kb: str, schema: dict, actor=Depends(identify)):
        with store.connect() as db:
            row = library(db, kb, actor, STAFF)
            draft = row['draft']
        issues = knowledge.validate_schema(schema)
        if issues:
            raise HTTPException(422, detail={'valid': False, 'issues': issues})
        return {'valid': True, 'issues': [], 'affected': schema_affected(draft.get('ontology'), schema, draft)}

    @app.put('/api/kb/{kb}/ontology')
    def edit_ontology(kb: str, body: dict, actor=Depends(identify)):
        with store.connect() as db:
            library(db, kb, actor, EDIT)
            revision = require_revision(body)
            schema = body.get('ontology')
            if not isinstance(schema, dict):
                raise HTTPException(422, '本体必须为对象')
            issues = knowledge.validate_schema(schema)
            if issues:
                raise HTTPException(422, detail={'issues': issues})
            row = library(db, kb, actor, EDIT, revision)
            old_schema = (row['draft'] or {}).get('ontology')
            affected = schema_affected(old_schema, schema, row['draft'] or {})
            row['draft']['ontology_version'] = None
            row['draft']['ontology'] = schema
            result = save(db, row, actor, 'ontology_draft')
        return {**result, 'ontology': schema, 'affected': affected}

    @app.post('/api/kb/{kb}/ontology/approve')
    def approve_ontology(kb: str, body: dict, actor=Depends(identify)):
        with store.connect() as db:
            library(db, kb, actor, REVIEW)
            revision = require_revision(body)
            row = library(db, kb, actor, REVIEW, revision)
            schema = (row['draft'] or {}).get('ontology')
            if not schema:
                raise HTTPException(422, '请先保存本体草稿')
            issues = knowledge.validate_schema(schema)
            if issues:
                raise HTTPException(422, detail={'issues': issues})
            version = uid()
            db.execute(
                'insert into ontology_versions(kb,version,schema,revision,actor) values(%s,%s,%s,%s,%s)',
                (kb, version, Jsonb(schema), row['revision'], actor),
            )
            row['draft']['ontology_version'] = version
            result = save(db, row, actor, 'ontology_approved')
        return {**result, 'ontology_version': version}

    @app.get('/api/kb/{kb}/ontology/versions')
    def ontology_versions(kb: str, actor=Depends(identify)):
        with store.connect() as db:
            row = library(db, kb, actor)
            if row['role'] == 'reader':
                raise HTTPException(403, '需要对应的成员权限')
            return db.execute(
                'select version,revision,actor,created,schema from ontology_versions where kb=%s order by created desc',
                (kb,),
            ).fetchall()

    @app.post('/api/kb/{kb}/ontology/candidates/generate')
    def generate_ontology_candidate(kb: str, body: dict, actor=Depends(identify)):
        with store.connect() as db:
            library(db, kb, actor, EDIT)
        if not models.model_name('CHAT'):
            raise HTTPException(503, detail={
                'error_code': 'MODEL_NOT_CONFIGURED',
                'detail': '请先配置 CHAT_MODEL、CHAT_BASE_URL 和模型访问凭据，再生成本体候选。',
            })
        source_ids = body.get('source_ids')
        if not isinstance(source_ids, list) or not source_ids or any(not isinstance(x, str) for x in source_ids):
            raise HTTPException(422, '请指定至少一份资料')
        with store.connect() as db:
            row = library(db, kb, actor, EDIT)
            documents = (row['draft'] or {}).get('documents') or {}
            selected = []
            for source_id in dict.fromkeys(source_ids):
                document = documents.get(source_id)
                if not isinstance(document, dict):
                    raise NotFoundError(f'资料不存在: {source_id}', stage='ontology_generation')
                selected.append({
                    'id': source_id,
                    'title': document.get('title') or source_id,
                    'text': (document.get('text') or '')[:12000],
                })
        messages = [
            {
                'role': 'system',
                'content': (
                    '根据输入资料设计通用、可复用的知识本体 JSON。只返回 JSON 对象，字段为 name、types、relations。'
                    '每个 type 包含稳定 id、name 和 properties 列表。属性 kind 只可为 string、number、boolean、date、datetime、enum、text、array、object。'
                    '关系使用 id、name、source、target、cardinality，可选 inverse。只描述材料中能支持的概念，不要输出实体实例或推断事实。'
                ),
            },
            {'role': 'user', 'content': json.dumps({'documents': selected}, ensure_ascii=False)},
        ]
        raw = models.chat(messages)
        try:
            text = (raw or '').strip()
            if text.startswith("```"):
                text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            proposed = json.loads(text)
        except (json.JSONDecodeError, TypeError) as exc:
            raise HTTPException(502, '模型未返回有效 JSON 本体') from exc
        issues = knowledge.validate_schema(proposed)
        if issues:
            raise HTTPException(422, detail={'error_code': 'INVALID_ONTOLOGY_CANDIDATE', 'issues': issues})
        candidate_id = uid()
        with store.connect() as db:
            library(db, kb, actor, EDIT)
            db.execute(
                'insert into ontology_candidates(kb,id,schema,source_ids,actor) values(%s,%s,%s,%s,%s)',
                (kb, candidate_id, Jsonb(proposed), Jsonb(list(dict.fromkeys(source_ids))), actor),
            )
        return {'id': candidate_id, 'schema': proposed, 'source_ids': list(dict.fromkeys(source_ids)), 'status': 'pending'}

    @app.get('/api/kb/{kb}/ontology/candidates')
    def list_ontology_candidates(kb: str, actor=Depends(identify)):
        with store.connect() as db:
            library(db, kb, actor, STAFF)
            return db.execute(
                'select id,schema,source_ids,status,actor,created,decided_by,decided_at from ontology_candidates where kb=%s order by created desc',
                (kb,),
            ).fetchall()

    @app.post('/api/kb/{kb}/ontology/candidates/{candidate_id}/apply')
    def apply_ontology_candidate(kb: str, candidate_id: str, body: dict, actor=Depends(identify)):
        revision = require_revision(body)
        with store.connect() as db:
            row = library(db, kb, actor, REVIEW, revision)
            candidate = db.execute(
                'select * from ontology_candidates where kb=%s and id=%s for update', (kb, candidate_id),
            ).fetchone()
            if not candidate:
                raise NotFoundError(f'本体候选不存在: {candidate_id}', stage='ontology')
            if candidate['status'] != 'pending':
                raise HTTPException(409, '本体候选已处理')
            proposed = candidate['schema']
            issues = knowledge.validate_schema(proposed)
            if issues:
                raise HTTPException(422, detail={'issues': issues})
            old_schema = (row['draft'] or {}).get('ontology')
            affected = schema_affected(old_schema, proposed, row['draft'] or {})
            row['draft']['ontology_version'] = None
            row['draft']['ontology'] = proposed
            result = save(db, row, actor, 'ontology_candidate_applied')
            db.execute(
                "update ontology_candidates set status='accepted',decided_by=%s,decided_at=now() where kb=%s and id=%s",
                (actor, kb, candidate_id),
            )
        return {**result, 'ontology': proposed, 'affected': affected}

    @app.post('/api/kb/{kb}/ontology/candidates/{candidate_id}/reject')
    def reject_ontology_candidate(kb: str, candidate_id: str, body: dict, actor=Depends(identify)):
        with store.connect() as db:
            library(db, kb, actor, REVIEW)
            result = db.execute(
                "update ontology_candidates set status='rejected',decided_by=%s,decided_at=now() where kb=%s and id=%s and status='pending' returning id,status",
                (actor, kb, candidate_id),
            ).fetchone()
            if not result:
                raise NotFoundError(f'待审核本体候选不存在: {candidate_id}', stage='ontology')
            return result

    @app.post('/api/kb/{kb}/documents')
    async def upload_document(
        kb: str,
        file: UploadFile = File(...),
        title: str | None = Form(None),
        metadata: str | None = Form(None),
        actor=Depends(identify),
    ):
        data = await file.read()
        filename = file.filename or 'upload.txt'
        meta = None
        if metadata is not None and metadata.strip():
            try:
                meta = json.loads(metadata)
            except json.JSONDecodeError:
                raise HTTPException(422, '资料元数据必须为 JSON 对象')
            if not isinstance(meta, dict):
                raise HTTPException(422, '资料元数据必须为对象')
        with store.connect() as db:
            row = library(db, kb, actor, EDIT, lock=True)
            document = ingest.stage_document(store, kb, actor, filename, data, file.content_type, title, meta)
            existing = (row['draft'] or {}).get('documents', {}).get(document['source_id'])
            job = None
            if not existing:
                job = enqueue(db, row, actor, 'parse', {
                    **document, 'object_key': document['object_key'],
                })
        return {
            'revision': row['revision'],
            'document': existing or {
                'id': document['id'], 'source_id': document['source_id'], 'kb': kb,
                'title': document['title'], 'filename': document['filename'],
                'format': document['format'], 'content_type': document['content_type'],
                'sha256': document['sha256'], 'object_key': document['object_key'],
                'size': document['size'], 'metadata': document['metadata'],
                'uploaded_by': actor, 'parse_status': 'queued', 'ocr_status': 'pending',
                'chunks': [], 'sections': [],
            },
            'existing': bool(existing), 'extraction_status': 'queued' if job and (row['draft'] or {}).get('ontology') else 'skipped',
            'job': job_payload(job) if job else None,
        }

    @app.get('/api/kb/{kb}/documents')
    def list_documents(kb: str, actor=Depends(identify)):
        with store.connect() as db:
            return ingest.list_documents(db, kb, actor)

    @app.get('/api/kb/{kb}/documents/{document_id}')
    def get_document(kb: str, document_id: str, actor=Depends(identify)):
        with store.connect() as db:
            return ingest.get_document(db, kb, document_id, actor)

    @app.delete('/api/kb/{kb}/documents/{document_id}')
    def delete_document(kb: str, document_id: str, revision: int | None = None, actor=Depends(identify)):
        object_key = None
        with store.connect() as db:
            row = library(db, kb, actor, EDIT, lock=True)
            if revision is not None and row['revision'] != revision:
                conflict(row['revision'])
            draft = row['draft'] or {}
            documents = draft.get('documents') or {}
            document = documents.get(document_id)
            if not isinstance(document, dict):
                raise NotFoundError(f'资料不存在: {document_id}', stage='ingest')
            if draft_references_source(draft, document_id):
                raise HTTPException(409, '该资料仍被草稿图谱或 Wiki 引用，请先移除引用后再删除')

            db.execute(
                "update jobs set state='cancelled',lease=null,expires=null "
                "where kb=%s and kind in ('parse','extract') and state in ('queued','building') "
                "and (manifest->>'source_id'=%s or manifest->>'object_key'=%s)",
                (kb, document_id, document.get('object_key')),
            )
            documents.pop(document_id)
            draft['documents'] = documents
            result = save(db, row, actor, 'document_deleted')
            db.execute(
                'delete from ontology_candidates where kb=%s and source_ids @> %s::jsonb',
                (kb, Jsonb([document_id])),
            )
            object_key = document.get('object_key')
            shared_in_draft = any(
                item.get('object_key') == object_key for item in documents.values() if isinstance(item, dict)
            )
            published_documents = db.execute(
                "select manifest->'documents' as documents from releases where kb=%s", (kb,)
            ).fetchall()
            shared_in_release = any(
                item.get('object_key') == object_key
                for version in published_documents
                for item in (version['documents'] or {}).values()
                if isinstance(item, dict)
            )
            if shared_in_draft or shared_in_release:
                object_key = None
        if object_key:
            store.delete_object(kb, object_key)
        return result

    @app.get('/api/kb/{kb}/candidates')
    def list_candidates(kb: str, status: str | None = None, actor=Depends(identify)):
        with store.connect() as db:
            library(db, kb, actor, STAFF)
            return ingest.list_candidates(db, kb, actor, status)

    @app.post('/api/kb/{kb}/candidates/extract')
    def extract_candidates(kb: str, body: dict | None = None, actor=Depends(identify)):
        body = body or {}
        revision = body.get('revision')
        if revision is not None and (not isinstance(revision, int) or isinstance(revision, bool)):
            raise HTTPException(422, '基准修订必须为整数')
        with store.connect() as db:
            row = library(db, kb, actor, EDIT, lock=True)
            draft = row['draft'] or {}
            if not isinstance(draft.get('ontology'), dict):
                raise ValidationFailure('请先定义并保存本体', stage='ingest', field='ontology')
            selected = ingest.extraction_inputs(draft, body.get('source_id') or body.get('document_id'))
            jobs = [queue_extraction(db, row, actor, doc) for doc in selected]
            return {'jobs': [job_payload(job) for job in jobs], 'count': len(jobs), 'state': 'queued'}

    @app.post('/api/kb/{kb}/candidates/{candidate_id}/confirm')
    def confirm_candidate(
        kb: str,
        candidate_id: str,
        body: dict | None = None,
        actor=Depends(identify),
    ):
        body = body or {}
        revision = body.get('revision')
        if revision is not None and (not isinstance(revision, int) or isinstance(revision, bool)):
            raise HTTPException(422, '基准修订必须为整数')
        overrides = body.get('overrides')
        if overrides is not None and not isinstance(overrides, dict):
            raise HTTPException(422, '候选修改必须为对象')
        with store.connect() as db:
            row = library(db, kb, actor, EDIT)
            candidates = (row['draft'] or {}).get('candidates') or []
            if not any(isinstance(c, dict) and c.get('id') == candidate_id for c in candidates):
                raise NotFoundError(f'候选不存在: {candidate_id}', stage='ingest')
            return ingest.confirm_candidate(
                store,
                db,
                kb,
                actor=actor,
                candidate_id=candidate_id,
                overrides=overrides,
                revision=revision,
            )

    @app.post('/api/kb/{kb}/candidates/{candidate_id}/reject')
    def reject_candidate(kb: str, candidate_id: str, body: dict, actor=Depends(identify)):
        with store.connect() as db:
            return ingest.reject_candidate(store, db, kb, actor=actor, candidate_id=candidate_id,
                                           revision=require_revision(body), reason=body.get('reason'))

    @app.get('/api/kb/{kb}/pages')
    def list_pages(kb: str, actor=Depends(identify)):
        with store.connect() as db:
            row = library(db, kb, actor)
            if row.get('role') in EDIT:
                draft = row['draft'] or {}
                if ingest.sync_confirmed_wiki_pages(draft, actor):
                    row['draft'] = draft
                    row['revision'] = save(db, row, actor, 'wiki_graph_synced')['revision']
            return {'revision': row['revision'], 'pages': knowledge.list_pages(db, kb, actor)}

    @app.get('/api/kb/{kb}/pages/{page_id}')
    def get_page(kb: str, page_id: str, actor=Depends(identify)):
        with store.connect() as db:
            return knowledge.get_page(db, kb, page_id, actor)

    @app.put('/api/kb/{kb}/pages')
    def save_pages(kb: str, body: dict, actor=Depends(identify)):
        with store.connect() as db:
            library(db, kb, actor, EDIT)
            revision = require_revision(body)
            pages_map = body.get('pages')
            if not isinstance(pages_map, dict):
                raise HTTPException(422, '页面必须为对象映射')
            row = library(db, kb, actor, EDIT, revision)
            current = (row['draft'] or {}).get('pages') or {}
            if not isinstance(current, dict):
                raise HTTPException(422, '页面草稿结构无效')
            documents = (row['draft'] or {}).get('documents') or {}
            rev = revision
            for page_id, page in pages_map.items():
                if not isinstance(page_id, str) or not page_id.strip():
                    raise HTTPException(422, '页面标识不能为空')
                if not isinstance(page, dict):
                    raise HTTPException(422, '页面必须为对象')
                title = page.get('title')
                body_text = page.get('body')
                evidence = resolve_page_evidence(documents, page.get('evidence'))
                links = page.get('links')
                if page_id in current:
                    expected = page.get('revision')
                    old_page = current[page_id]
                    def evidence_signature(items):
                        return [
                            (item.get('source_id') or item.get('document_id'),
                             item.get('document_sha256'), item.get('chunk_id'),
                             item.get('char_start'), item.get('char_end'), item.get('quote'))
                            for item in items or [] if isinstance(item, dict)
                        ]
                    if (title == old_page.get('title') and body_text == old_page.get('body')
                            and evidence_signature(evidence) == evidence_signature(old_page.get('evidence'))
                            and (links is None or links == old_page.get('links', []))):
                        continue
                    if expected is not None and (not isinstance(expected, int) or isinstance(expected, bool)):
                        raise HTTPException(422, '页面修订必须为整数')
                    result = knowledge.update_page(
                        store,
                        db,
                        kb,
                        actor=actor,
                        page_id=page_id,
                        title=title,
                        body=body_text,
                        evidence=evidence,
                        links=links,
                        expected_revision=expected,
                        revision=rev,
                    )
                else:
                    result = knowledge.create_page(
                        store,
                        db,
                        kb,
                        actor=actor,
                        page_id=page_id,
                        title=title,
                        body=body_text,
                        evidence=evidence,
                        links=links,
                        revision=rev,
                    )
                rev = result['revision']
            for page_id in list(current):
                if page_id not in pages_map:
                    result = knowledge.delete_page(
                        store, db, kb, actor=actor, page_id=page_id, revision=rev
                    )
                    rev = result['revision']
            return {'revision': rev, 'pages': knowledge.list_pages(db, kb, actor)}

    @app.post('/api/kb/{kb}/publish')
    def publish(kb: str, body: dict, actor=Depends(identify)):
        with store.connect() as db:
            row = library(db, kb, actor, REVIEW, lock=True)
            revision = require_revision(body)
            key = body.get('idempotency_key') or body.get('request_key') or body.get('key')
            if not isinstance(key, str) or not key.strip():
                raise HTTPException(422, '需要提供幂等键')
            key = key.strip()
            existing = db.execute('select * from jobs where kb=%s and request_key=%s', (kb, key)).fetchone()
            if existing:
                if existing['kind'] != 'publish':
                    raise HTTPException(409, '幂等键已用于资料任务')
                frozen_revision = (existing['manifest'] or {}).get('revision')
                if frozen_revision is not None and frozen_revision != revision:
                    raise HTTPException(
                        409,
                        detail={
                            'message': '幂等键已用于其他修订',
                            'revision': frozen_revision,
                            'current_revision': row['revision'],
                        },
                    )
                data = job_payload(existing, 'owner')
                data.update({
                    'revision': frozen_revision,
                    'ontology_version': (existing['manifest'] or {}).get('ontology_version'),
                })
                return data
            if row['revision'] != revision:
                conflict(row['revision'])
            draft = row['draft'] or {}
            schema = draft.get('ontology')
            if not isinstance(schema, dict):
                raise HTTPException(422, '请先定义并审核本体')
            issues = knowledge.validate_schema(schema)
            if issues:
                raise HTTPException(422, detail={'issues': issues})
            ontology_version = draft.get('ontology_version')
            if not ontology_version:
                raise HTTPException(422, '请先审核本体草稿')
            approved = db.execute(
                'select schema from ontology_versions where kb=%s and version=%s',
                (kb, ontology_version),
            ).fetchone()
            if not approved:
                raise HTTPException(422, '本体版本不存在，请重新审核')
            if approved['schema'] != schema:
                raise HTTPException(422, '本体草稿已变更，请先重新审核')
            epoch = row['epoch'] + 1
            manifest = {
                'kb': kb,
                'revision': row['revision'],
                'epoch': epoch,
                'ontology_version': ontology_version,
                'ontology': approved['schema'],
                'documents': draft.get('documents') or {},
                'pages': draft.get('pages') or {},
                'graph': draft.get('graph') or {'entities': [], 'relations': [], 'claims': []},
                'retrieval': {
                    'chat_base_url': os.getenv('CHAT_BASE_URL'),
                    'embed_base_url': os.getenv('EMBED_BASE_URL'),
                    'rerank_base_url': os.getenv('RERANK_BASE_URL'),
                    'prompt_version': 'evidence-v1',
                    'strategy': 'hybrid-v1',
                    'chat_model': models.model_name('CHAT'),
                    'embed_model': models.model_name('EMBED'),
                    'rerank_model': models.model_name('RERANK'),
                },
            }
            job_id = uid()
            db.execute(
                '''insert into jobs(kb,id,actor,manifest,epoch,request_key,state,attempts)
                   values(%s,%s,%s,%s,%s,%s,'queued',0)''',
                (kb, job_id, actor, Jsonb(manifest), epoch, key),
            )
            db.execute("update libraries set epoch=%s, state='building' where id=%s", (epoch, kb))
            job = db.execute('select * from jobs where kb=%s and id=%s', (kb, job_id)).fetchone()
            data = job_payload(job, 'owner')
            data.update({'revision': row['revision'], 'ontology_version': ontology_version})
            return data

    @app.get('/api/kb/{kb}/jobs')
    def list_jobs(kb: str, actor=Depends(identify)):
        with store.connect() as db:
            row = library(db, kb, actor)
            jobs = db.execute(
                'select * from jobs where kb=%s order by created desc,id', (kb,),
            ).fetchall()
            return [job_payload(job, row['role']) for job in jobs]

    @app.get('/api/kb/{kb}/jobs/{job_id}')
    @app.get('/api/kb/{kb}/job/{job_id}')
    @app.get('/api/kb/{kb}/status/job/{job_id}')
    @app.get('/api/kb/{kb}/publish/{job_id}')
    def get_job(kb: str, job_id: str, actor=Depends(identify)):
        with store.connect() as db:
            row = library(db, kb, actor)
            job = db.execute('select * from jobs where kb=%s and id=%s', (kb, job_id)).fetchone()
            if not job:
                raise HTTPException(404, '未找到发布任务')
            return job_payload(job, row['role'])

    @app.get('/api/status/job/{job_id}')
    def get_job_global(job_id: str, actor=Depends(identify)):
        with store.connect() as db:
            row = db.execute(
                '''select j.*,m.role from jobs j join members m on m.kb=j.kb
                   where j.id=%s and m.actor=%s''',
                (job_id, actor),
            ).fetchone()
            if not row:
                raise HTTPException(404, '未找到发布任务')
            return job_payload(row, row['role'])

    @app.post('/api/kb/{kb}/jobs/{job_id}/retry')
    @app.post('/api/kb/{kb}/job/{job_id}/retry')
    @app.post('/api/kb/{kb}/publish/{job_id}/retry')
    def retry(kb: str, job_id: str, actor=Depends(identify)):
        with store.connect() as db:
            row = library(db, kb, actor, STAFF)
            job = db.execute(
                'select * from jobs where kb=%s and id=%s for update', (kb, job_id),
            ).fetchone()
            if not job:
                raise HTTPException(404, '未找到任务')
            required = REVIEW if job['kind'] == 'publish' else EDIT
            if row['role'] not in required:
                raise HTTPException(403, '需要对应的成员权限')
            job = retry_job(db, kb, job_id, actor)
            return job_payload(job, 'owner')

    @app.post('/api/kb/{kb}/jobs/{job_id}/cancel')
    def cancel(kb: str, job_id: str, actor=Depends(identify)):
        with store.connect() as db:
            library(db, kb, actor, EDIT)
            job = db.execute('select actor,kind from jobs where kb=%s and id=%s', (kb, job_id)).fetchone()
            if not job or job['kind'] == 'publish':
                raise HTTPException(404, '资料任务不存在')
            if job['actor'] != actor:
                library(db, kb, actor, ['owner'])
            return job_payload(cancel_job(db, kb, job_id))

    @app.post('/api/kb/{kb}/jobs/{job_id}/claim')
    def claim(kb: str, job_id: str, body: dict | None = None, actor=Depends(identify)):
        with store.connect() as db:
            library(db, kb, actor, STAFF)
            lease_seconds = (body or {}).get('lease_seconds', 30)
            if not isinstance(lease_seconds, int) or isinstance(lease_seconds, bool) or not 1 <= lease_seconds <= 3600:
                raise HTTPException(422, '租约时长无效')
            job, lease = claim_job(db, kb, job_id, lease_seconds)
            return {**job_payload(job, 'owner'), 'lease': lease}

    @app.post('/api/kb/{kb}/jobs/{job_id}/heartbeat')
    def heartbeat(kb: str, job_id: str, body: dict, actor=Depends(identify)):
        with store.connect() as db:
            library(db, kb, actor, STAFF)
            lease = body.get('lease')
            if not isinstance(lease, str) or not lease:
                raise HTTPException(422, '需要提供租约')
            lease_seconds = body.get('lease_seconds', 30)
            if not isinstance(lease_seconds, int) or isinstance(lease_seconds, bool) or not 1 <= lease_seconds <= 3600:
                raise HTTPException(422, '租约时长无效')
            job = heartbeat_job(db, kb, job_id, lease, lease_seconds)
            return job_payload(job, 'owner')

    @app.post('/api/kb/{kb}/jobs/{job_id}/complete')
    def complete(kb: str, job_id: str, body: dict, actor=Depends(identify)):
        with store.connect() as db:
            library(db, kb, actor, STAFF)
            lease = body.get('lease')
            if not isinstance(lease, str) or not lease:
                raise HTTPException(422, '需要提供租约')
        job, switched = complete_job(store, kb, job_id, lease)
        return {**job_payload(job, 'owner'), 'switched': switched}

    @app.post('/api/kb/{kb}/jobs/{job_id}/process')
    @app.post('/api/kb/{kb}/jobs/{job_id}/run')
    @app.post('/api/kb/{kb}/jobs/{job_id}/build')
    def process(kb: str, job_id: str, body: dict | None = None, actor=Depends(identify)):
        with store.connect() as db:
            library(db, kb, actor, STAFF)
            lease_seconds = (body or {}).get('lease_seconds', 30)
            if not isinstance(lease_seconds, int) or isinstance(lease_seconds, bool) or not 1 <= lease_seconds <= 3600:
                raise HTTPException(422, '租约时长无效')
        job, switched = process_job(store, kb, job_id, lease_seconds)
        return {**job_payload(job, 'owner'), 'switched': switched}

    @app.post('/api/kb/{kb}/jobs/{job_id}/fail')
    def fail(kb: str, job_id: str, body: dict, actor=Depends(identify)):
        with store.connect() as db:
            library(db, kb, actor, STAFF)
            lease = body.get('lease')
            if not isinstance(lease, str) or not lease:
                raise HTTPException(422, '需要提供租约')
            error = body.get('error') or '构建失败'
            job = fail_job(db, kb, job_id, lease, str(error))
            return job_payload(job, 'owner')

    @app.get('/api/kb/{kb}/releases')
    def releases(kb: str, actor=Depends(identify)):
        with store.connect() as db:
            row = library(db, kb, actor)
            rows = db.execute(
                '''select version,r.digest,manifest,created,a.digest as artifact_digest from releases r
                   left join artifacts a using(kb,version) where kb=%s order by created desc,version''',
                (kb,),
            ).fetchall()
            result = []
            for item in rows:
                manifest = item['manifest'] or {}
                active = item['version'] == row['active']
                result.append({
                    'id': item['version'],
                    'version': item['version'],
                    'digest': item['digest'],
                    'manifest_digest': item['digest'],
                    'artifact_digest': item['artifact_digest'],
                    'created': item['created'],
                    'active': active,
                    'is_active': active,
                    'status': 'active' if active else 'inactive',
                    'ontology_version': manifest.get('ontology_version'),
                    'revision': manifest.get('revision'),
                    'retrieval': manifest.get('retrieval'),
                })
            return result

    @app.post('/api/kb/{kb}/rollback')
    def rollback(kb: str, body: dict, actor=Depends(identify)):
        version = body.get('version') or body.get('release') or body.get('release_id') or body.get('id')
        if not isinstance(version, str) or not version.strip():
            raise HTTPException(422, '需要提供发布版本')
        with store.connect() as db:
            library(db, kb, actor, REVIEW)
            found = db.execute(
                'select version from releases where kb=%s and version=%s', (kb, version),
            ).fetchone()
            if not found:
                raise HTTPException(404, '未找到发布版本')
            row = db.execute(
                "update libraries set active=%s, state='published', epoch=epoch+1 where id=%s returning *",
                (version, kb),
            ).fetchone()
        return {'active': row['active'], 'version': row['active'], 'state': row['state'], 'epoch': row['epoch']}

    return app
