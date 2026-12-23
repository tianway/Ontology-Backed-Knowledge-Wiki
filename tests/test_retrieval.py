"""检索与证据问答服务测试：版本绑定、跨库隔离、原文定位与空证据不生成。"""

from __future__ import annotations

import hashlib
import json
from uuid import uuid4

import pytest
from psycopg.types.json import Jsonb


@pytest.fixture
def store(postgres, tmp_path, monkeypatch):
    from backend.store import Store

    for key in ('CHAT_MODEL', 'EMBED_MODEL', 'RERANK_MODEL', 'WIKI_BUCKET', 'CHAT_BASE_URL'):
        monkeypatch.delenv(key, raising=False)
    return Store(postgres, tmp_path, schema='t_' + uuid4().hex)


def make_kb(store, name='kb'):
    from backend.store import uid

    kb = uid()
    draft = dict(
        ontology=None,
        ontology_version=None,
        documents={},
        pages={},
        graph=dict(entities=[], relations=[], claims=[]),
        candidate=None,
    )
    with store.connect() as db:
        db.execute('insert into libraries(id,name,draft) values(%s,%s,%s)', (kb, name, Jsonb(draft)))
        db.execute("insert into members values(%s,'one','owner')", (kb,))
        db.execute("insert into members values(%s,'two','editor')", (kb,))
        db.execute("insert into members values(%s,'three','reader')", (kb,))
    return kb


def ontology():
    return {
        'name': '通用本体',
        'types': [
            {
                'id': 'item',
                'name': 'Item',
                'properties': [
                    {'id': 'code', 'name': 'Code', 'kind': 'string', 'required': True, 'unique': True},
                    {'id': 'qty', 'name': 'Qty', 'kind': 'number', 'default': 1},
                ],
            },
            {
                'id': 'group',
                'name': 'Group',
                'properties': [{'id': 'code', 'name': 'Code', 'kind': 'string', 'required': True, 'unique': True}],
            },
        ],
        'relations': [
            {
                'id': 'owns',
                'name': 'Owns',
                'source': 'group',
                'target': 'item',
                'cardinality': 'one-many',
                'inverse': 'owned_by',
            },
            {
                'id': 'owned_by',
                'name': 'Owned By',
                'source': 'item',
                'target': 'group',
                'cardinality': 'many-one',
                'inverse': 'owns',
            },
        ],
    }


DOC_ALPHA = """# 资料一

Item: R-1
code: W-1
qty: 5
说明: Record 数量 5，Alpha record contains value Q7，编号 A-100。

Group: G-1
code: T-1

owns relation: G-1 owns R-1
"""

DOC_BETA = """# 资料二

Item: Gadget
code: G-2
qty: 7
说明: Gadget 共 7 件，Beta 项目使用光缆，编号 B-200。

Group: G-1
code: T-2

owns relation: Group owns Gadget
"""


def setup_ontology(store, kb, actor='one'):
    from backend import knowledge

    with store.connect() as db:
        result = knowledge.save_ontology(store, db, kb, actor=actor, schema=ontology())
        return knowledge.approve_ontology(store, db, kb, actor=actor, revision=result['revision'])


def evidence_for(doc, needle):
    text = doc['text']
    start = text.index(needle)
    end = start + len(needle)
    chunk = next(
        c
        for c in doc['chunks']
        if c['location'].get('char_start', 0) <= start and end <= c['location'].get('char_end', len(text))
    )
    loc = chunk['location']
    evidence = {
        'source_id': doc['source_id'],
        'document_sha256': doc['sha256'],
        'chunk_id': chunk['chunk_id'],
        'char_start': start,
        'char_end': end,
        'quote': text[start:end],
    }
    for key in ('page', 'section_id', 'section_title', 'heading', 'paragraph', 'line_start', 'line_end'):
        if key in loc:
            evidence[key] = loc[key]
    return evidence


def upload(store, kb, filename, text, actor='one'):
    from backend import ingest

    with store.connect() as db:
        return ingest.create_document(
            store, db, kb, actor=actor, filename=filename, data=text.encode('utf-8')
        )['document']


def confirm_all(store, kb, doc, actor='one'):
    from backend import ingest

    with store.connect() as db:
        extracted = ingest.extract_candidates(store, db, kb, actor=actor, source_id=doc['source_id'])
    confirmed = {}
    for cand in extracted['candidates']:
        if cand['kind'] == 'entity':
            with store.connect() as db:
                result = ingest.confirm_candidate(store, db, kb, actor=actor, candidate_id=cand['id'])
            confirmed[cand['id']] = result['entity']['id']
    for cand in extracted['candidates']:
        if cand['kind'] == 'relation':
            with store.connect() as db:
                ingest.confirm_candidate(store, db, kb, actor=actor, candidate_id=cand['id'])
    return confirmed


def publish(store, kb, actor='one', key=None):
    from backend import knowledge, retrieval
    from backend.store import digest, library, uid

    key = key or 'k-' + uuid4().hex
    with store.connect() as db:
        row = library(db, kb, actor)
        draft = row['draft']
        manifest = {
            'kb': kb,
            'revision': row['revision'],
            'epoch': (row.get('epoch') or 0) + 1,
            'ontology_version': draft.get('ontology_version'),
            'ontology': draft.get('ontology'),
            'documents': draft.get('documents') or {},
            'pages': draft.get('pages') or {},
            'graph': draft.get('graph') or {'entities': [], 'relations': [], 'claims': []},
            'retrieval': {},
        }
        normalized = knowledge.validate_release_manifest(manifest)
        manifest['graph'] = normalized['graph']
        version = 'rel_' + uid()[:8]
        db.execute(
            '''insert into jobs(kb,id,actor,manifest,epoch,request_key,state,attempts)
               values(%s,%s,%s,%s,%s,%s,'published',1)''',
            (kb, version, actor, Jsonb(manifest), manifest['epoch'], key),
        )
        db.execute(
            'insert into releases(kb,version,manifest,digest) values(%s,%s,%s,%s)',
            (kb, version, Jsonb(manifest), digest(manifest)),
        )
        for entity in manifest['graph']['entities']:
            db.execute(
                'insert into entities(kb,version,id,data) values(%s,%s,%s,%s)',
                (kb, version, entity['id'], Jsonb(entity)),
            )
        for rel in manifest['graph']['relations']:
            db.execute(
                'insert into relations(kb,version,source,target,kind,data) values(%s,%s,%s,%s,%s,%s)',
                (kb, version, rel['source'], rel['target'], rel['kind'], Jsonb(rel)),
            )
        db.execute(
            "update libraries set active=%s,state='published',epoch=%s where id=%s",
            (version, manifest['epoch'], kb),
        )
        retrieval.index_release(db, kb, version, manifest)
    return version, manifest


def frozen_release(store, kb, version):
    from backend.store import release

    with store.connect() as db:
        return release(db, kb, version)


def test_index_and_search_evidence_resolves_to_original(store):
    from backend import retrieval

    kb = make_kb(store)
    setup_ontology(store, kb)
    doc = upload(store, kb, 'alpha.md', DOC_ALPHA)
    confirm_all(store, kb, doc)
    version, manifest = publish(store, kb)

    with store.connect() as db:
        found = retrieval.search(db, kb, version, 'Alpha record', limit=5)
    assert found['kb'] == kb and found['version'] == version
    assert found['results']
    top = found['results'][0]
    assert top['version'] == version
    assert top['source_id'] == doc['source_id']
    assert 'R-1' in top['quote']
    assert 0 <= top['char_start'] < top['char_end'] <= len(doc['text'])

    with store.connect() as db:
        resolved = retrieval.resolve_evidence(db, kb, version, top, store=store)
    assert resolved['version'] == version and resolved['kb'] == kb
    assert resolved['source_id'] == doc['source_id']
    assert resolved['document_sha256'] == doc['sha256']
    assert resolved['object_key'] == doc['object_key']
    assert resolved['char_start'] == top['char_start'] and resolved['char_end'] == top['char_end']
    assert resolved['quote'] == doc['text'][resolved['char_start']:resolved['char_end']]
    assert resolved['original_verified'] is True
    assert resolved['locator']['source_id'] == doc['source_id']
    assert resolved['page'] is None or isinstance(resolved['page'], int)

    # 引用定位能回原文并校验对象摘要。
    with store.connect() as db:
        raw = store.read(kb, resolved['object_key'])
    assert hashlib.sha256(raw).hexdigest() == resolved['document_sha256']

    # 篡改引用无法通过证据校验。
    from backend.errors import ValidationFailure

    tampered = dict(top, quote='完全不同的原文')
    with store.connect() as db:
        with pytest.raises(ValidationFailure):
            retrieval.resolve_evidence(db, kb, version, tampered, store=store)


def test_hybrid_graph_search_and_wiki_page_evidence(store):
    from backend import knowledge, retrieval

    kb = make_kb(store)
    setup_ontology(store, kb)
    doc = upload(store, kb, 'alpha.md', DOC_ALPHA)
    confirm_all(store, kb, doc)
    ev = evidence_for(doc, 'Item: R-1')
    with store.connect() as db:
        knowledge.create_page(
            store,
            db,
            kb,
            actor='one',
            page_id='wiki-alpha',
            title='Alpha Wiki',
            body='SpecialWikiToken 页面正文，引用 [[wiki-alpha]]。',
            evidence=[ev],
        )
    version, manifest = publish(store, kb)

    with store.connect() as db:
        hybrid = retrieval.search(db, kb, version, 'R-1 数量', limit=10)
    kinds = {r['kind'] for r in hybrid['results']}
    assert 'document' in kinds
    assert 'entity' in kinds
    assert all(r['version'] == version for r in hybrid['results'])
    entity_results = [r for r in hybrid['results'] if r['kind'] == 'entity']
    assert any('graph' in r['matched_by'] for r in entity_results)
    with store.connect() as db:
        resolved_entity = retrieval.resolve_evidence(db, kb, version, entity_results[0], store=store)
    assert resolved_entity['source_id'] == doc['source_id']
    assert resolved_entity['quote'] == doc['text'][resolved_entity['char_start']:resolved_entity['char_end']]

    with store.connect() as db:
        graph_only = retrieval.search(db, kb, version, 'owns', limit=10, mode='graph')
    assert any(r['kind'] == 'relation' for r in graph_only['results'])
    assert all('graph' in r['matched_by'] for r in graph_only['results'])

    with store.connect() as db:
        page_hits = retrieval.search(db, kb, version, 'SpecialWikiToken', limit=5)
    page_results = [r for r in page_hits['results'] if r['kind'] == 'page']
    assert page_results
    assert page_results[0]['page_id'] == 'wiki-alpha'
    with store.connect() as db:
        resolved_page = retrieval.resolve_evidence(db, kb, version, page_results[0], store=store)
    assert resolved_page['kind'] == 'page'
    assert resolved_page['page_id'] == 'wiki-alpha'
    assert 'SpecialWikiToken' in resolved_page['quote']
    assert resolved_page['version'] == version


def test_version_isolation_and_rollback_binding(store):
    from backend import retrieval
    from backend.errors import ValidationFailure

    kb = make_kb(store)
    setup_ontology(store, kb)
    doc_alpha = upload(store, kb, 'alpha.md', DOC_ALPHA)
    v1, _ = publish(store, kb)
    doc_beta = upload(store, kb, 'beta.md', DOC_BETA)
    v2, _ = publish(store, kb)

    with store.connect() as db:
        old_beta = retrieval.search(db, kb, v1, 'Beta 光缆', limit=5)
        new_beta = retrieval.search(db, kb, v2, 'Beta 光缆', limit=5)
        old_alpha = retrieval.search(db, kb, v1, 'Alpha record', limit=5)
    assert old_beta['results'] == []
    assert new_beta['results']
    assert all(r['version'] == v2 for r in new_beta['results'])
    assert old_alpha['results']
    assert all(r['version'] == v1 for r in old_alpha['results'])
    assert all(r['source_id'] == doc_alpha['source_id'] for r in old_alpha['results'])

    # 用 v1 的发布清单解析 v2 才有的资料定位必须失败。
    beta_result = new_beta['results'][0]
    with store.connect() as db:
        with pytest.raises(ValidationFailure):
            retrieval.resolve_evidence(db, kb, v1, beta_result, store=store)

    # 回滚只切换活动指针；旧版本内容和证据定位保持不变。
    with store.connect() as db:
        db.execute("update libraries set active=%s where id=%s", (v1, kb))
        active = db.execute('select active from libraries where id=%s', (kb,)).fetchone()['active']
    assert active == v1
    frozen_v1 = frozen_release(store, kb, v1)
    with store.connect() as db:
        still_old = retrieval.search(db, kb, frozen_v1['version'], 'Alpha record', limit=5)
        still_new = retrieval.search(db, kb, v2, 'Beta 光缆', limit=5)
    assert all(r['version'] == v1 for r in still_old['results'])
    assert still_new['results'] and all(r['version'] == v2 for r in still_new['results'])
    assert doc_beta['source_id'] not in {r['source_id'] for r in still_old['results']}


def test_cross_kb_isolation_in_retrieval_and_resolution(store):
    from backend import retrieval
    from backend.errors import NotFoundError

    kb_a = make_kb(store, 'A')
    kb_b = make_kb(store, 'B')
    setup_ontology(store, kb_a)
    setup_ontology(store, kb_b)
    doc_a = upload(store, kb_a, 'alpha.md', DOC_ALPHA)
    assert doc_a['source_id'].startswith('src_')
    upload(store, kb_b, 'beta.md', DOC_BETA)
    version_a, _ = publish(store, kb_a)
    version_b, _ = publish(store, kb_b)

    with store.connect() as db:
        res_a = retrieval.search(db, kb_a, version_a, 'Alpha record', limit=5)
        res_b = retrieval.search(db, kb_b, version_b, 'Alpha record', limit=5)
        assert res_a['results']
        assert res_b['results'] == []
        with pytest.raises(NotFoundError):
            retrieval.search(db, kb_b, version_a, 'Alpha record', limit=5)
        with pytest.raises(NotFoundError):
            retrieval.resolve_evidence(db, kb_b, version_a, res_a['results'][0], store=store)
        leaked = db.execute(
            'select count(*) as c from chunks where kb=%s and version=%s', (kb_b, version_a)
        ).fetchone()['c']
    assert leaked == 0
    assert all(r['kb'] == kb_a for r in res_a['results'])


def test_qa_empty_release_and_no_evidence_do_not_call_model(store, monkeypatch):
    from qa.search import answer

    calls = []

    def generator(messages, evidence):
        calls.append((messages, evidence))
        return {'answer': 'x', 'claims': []}

    kb = make_kb(store)
    setup_ontology(store, kb)
    version, _ = publish(store, kb)
    frozen = frozen_release(store, kb, version)
    with store.connect() as db:
        empty = answer(db, kb, frozen, '任意问题', 5, generator=generator, store=store)
    assert calls == []
    assert empty['version'] == version and empty['kb'] == kb
    assert empty['status'] == 'insufficient_evidence'
    assert empty['evidence'] == [] and empty['citations'] == []
    assert empty['answer']
    assert empty['trace']['model_called'] is False

    # 有资料但问题无证据时同样不调用模型。
    upload(store, kb, 'alpha.md', DOC_ALPHA)
    version2, _ = publish(store, kb)
    frozen2 = frozen_release(store, kb, version2)
    with store.connect() as db:
        miss = answer(db, kb, frozen2, 'zzz-unknown-token', 5, generator=generator, store=store)
    assert calls == []
    assert miss['status'] == 'insufficient_evidence'
    assert miss['evidence'] == []
    assert miss['trace']['model_called'] is False


def test_qa_generator_grounding_citations_and_evidence_only_prompt(store):
    from qa import prompts
    from qa.search import answer

    kb = make_kb(store)
    setup_ontology(store, kb)
    doc_alpha = upload(store, kb, 'alpha.md', DOC_ALPHA)
    doc_beta = upload(store, kb, 'beta.md', DOC_BETA)
    version, _ = publish(store, kb)
    frozen = frozen_release(store, kb, version)

    captured = {}

    def generator(messages, evidence):
        captured['messages'] = messages
        captured['evidence'] = evidence
        assert evidence and evidence[0]['id'] == 'e1'
        return {
            'answer': '模型回答',
            'claims': [
                {'text': 'Record 数量 5', 'evidence_ids': ['e1']},
                {'text': 'Record 数量 999', 'evidence_ids': ['e1']},
                {'text': '虚构引用', 'evidence_ids': ['e999']},
            ],
        }

    with store.connect() as db:
        result = answer(db, kb, frozen, 'Record 数量', 5, generator=generator, store=store)
    assert result['version'] == version and result['kb'] == kb
    assert result['status'] == 'answered_with_caveats'
    assert result['trace']['model_called'] is True
    assert [c['text'] for c in result['claims']] == ['Record 数量 5']
    assert result['claims'][0]['evidence_ids'] == ['e1']
    assert result['citations']
    citation = result['citations'][0]
    assert citation['version'] == version
    assert citation['source_id'] == doc_alpha['source_id']
    assert citation['quote'] == doc_alpha['text'][citation['char_start']:citation['char_end']]
    assert result['evidence'][0]['id'] == 'e1'
    assert result['evidence'][0]['version'] == version
    assert result['evidence'][0]['locator']['source_id'] == doc_alpha['source_id']
    notices = json.dumps(result['notices'], ensure_ascii=False)
    assert 'unsupported_claim' in notices and 'invalid_citation' in notices

    # 提示词只包含查询证据，不泄露未检索资料内容。
    codeized = json.dumps(captured['messages'], ensure_ascii=False)
    assert 'Alpha record contains value Q7' in codeized
    assert 'Beta 项目使用光缆' not in codeized
    assert doc_beta['source_id'] not in codeized
    assert 'evidence_ids' in prompts.SYSTEM_PROMPT or 'evidence_ids' in codeized

    # 无模型时使用确定性抽取式回答，仍绑定版本并带可回原文引用。
    with store.connect() as db:
        extractive = answer(db, kb, frozen, 'Alpha record', 5, generator=None, store=store)
    assert extractive['status'] in ('answered', 'answered_with_caveats')
    assert extractive['trace']['model_called'] is False
    assert extractive['claims'] and extractive['citations']
    assert extractive['citations'][0]['version'] == version
    assert extractive['citations'][0]['source_id'] == doc_alpha['source_id']
    assert extractive['evidence'][0]['version'] == version


def test_bounded_graph_query_returns_evidence_and_truncation(store):
    from backend import retrieval

    kb = make_kb(store)
    setup_ontology(store, kb)
    doc = upload(store, kb, 'alpha.md', DOC_ALPHA)
    confirm_all(store, kb, doc)
    version, manifest = publish(store, kb)
    graph = manifest['graph']
    by_name = {entity['name']: entity for entity in graph['entities']}
    assert 'G-1' in by_name and 'R-1' in by_name

    with store.connect() as db:
        found = retrieval.graph_query(
            db, kb, version, question='G-1 owns R-1', max_depth=2, max_nodes=10, max_edges=10
        )
    assert found['version'] == version and found['kb'] == kb
    assert {node['name'] for node in found['nodes']} >= {'G-1', 'R-1'}
    assert found['truncated'] is False
    edge = next(item for item in found['edges'] if item['kind'] == 'owns')
    assert edge['source'] == by_name['G-1']['id']
    assert edge['target'] == by_name['R-1']['id']
    assert edge['provenance']
    evidence = edge['provenance'][0]
    assert evidence['source_id'] == doc['source_id']
    assert evidence['document_id'] == doc['source_id']
    assert evidence['quote'] and 'owns' in evidence['quote']
    assert evidence['char_start'] < evidence['char_end']
    assert evidence['location']['char_start'] == evidence['char_start']
    assert evidence['location']['char_end'] == evidence['char_end']

    with store.connect() as db:
        filtered = retrieval.graph_query(
            db, kb, version, question='G-1 owns R-1', relation_types=['not_exists']
        )
    assert filtered['edges'] == []

    with store.connect() as db:
        shallow = retrieval.graph_query(
            db, kb, version, entity_id=by_name['G-1']['id'], max_depth=0
        )
    assert {node['id'] for node in shallow['nodes']} == {by_name['G-1']['id']}
    assert shallow['edges'] == []
    assert shallow['truncated'] is True and shallow['truncation']['depth'] is True

    with store.connect() as db:
        small = retrieval.graph_query(
            db, kb, version, entity_id=by_name['G-1']['id'], max_depth=2, max_nodes=1
        )
    assert len(small['nodes']) == 1
    assert small['edges'] == []
    assert small['truncated'] is True and small['truncation']['nodes'] is True

    # 关系自身没有证据时，不拿端点实体的证据冒充关系证据。
    custom_manifest = dict(manifest)
    custom_manifest['graph'] = {
        'entities': manifest['graph']['entities'],
        'relations': [dict(relation, provenance=[]) for relation in manifest['graph']['relations']],
        'claims': [],
    }
    with store.connect() as db:
        no_relation_evidence = retrieval.graph_query(
            db, kb, version, entity_id=by_name['G-1']['id'], manifest=custom_manifest
        )
    assert no_relation_evidence['edges']
    assert all(edge['provenance'] == [] for edge in no_relation_evidence['edges'])


def test_graph_query_api_is_active_release_bound_and_permissioned(store):
    from fastapi.testclient import TestClient

    from backend.api import create_app

    kb = make_kb(store)
    setup_ontology(store, kb)
    doc = upload(store, kb, 'alpha.md', DOC_ALPHA)
    confirm_all(store, kb, doc)
    version, _ = publish(store, kb)
    app = create_app(store, {'owner': 'one', 'reader': 'three', 'outsider': 'e'})

    with TestClient(app, headers={'Authorization': 'Bearer owner'}) as owner:
        response = owner.post(
            f'/api/kb/{kb}/graph/query',
            json={'question': 'G-1 owns R-1', 'max_depth': 2, 'max_nodes': 10, 'max_edges': 10},
        )
        assert response.status_code == 200, response.text
        data = response.json()
        assert data['version'] == version
        assert data['edges']
        assert owner.post(f'/api/kb/{kb}/graph/query', json={}).status_code == 422

        # 发布后修改草稿图，图查询仍只读取活动发布版本。
        with store.connect() as db:
            row = db.execute('select draft from libraries where id=%s', (kb,)).fetchone()
            draft = row['draft']
            draft['graph']['entities'].append(
                {'id': 'draft-only', 'type': 'item', 'name': 'DraftOnly', 'properties': {}, 'provenance': []}
            )
            db.execute('update libraries set draft=%s where id=%s', (Jsonb(draft), kb))
        draft_response = owner.post(
            f'/api/kb/{kb}/graph/query', json={'entity_id': 'draft-only'}
        )
        assert draft_response.status_code == 200
        assert draft_response.json()['nodes'] == []

    with TestClient(app, headers={'Authorization': 'Bearer reader'}) as reader:
        assert reader.post(
            f'/api/kb/{kb}/graph/query', json={'question': 'G-1 owns R-1'}
        ).status_code == 200
    with TestClient(app, headers={'Authorization': 'Bearer outsider'}) as outsider:
        assert outsider.post(
            f'/api/kb/{kb}/graph/query', json={'question': 'G-1 owns R-1'}
        ).status_code == 404


def test_qa_blocks_reference_existing_evidence_and_add_graph_path(store):
    from qa import search as qa_search
    from qa.search import answer

    kb = make_kb(store)
    setup_ontology(store, kb)
    doc = upload(store, kb, 'alpha.md', DOC_ALPHA)
    confirm_all(store, kb, doc)
    version, _ = publish(store, kb)
    frozen = frozen_release(store, kb, version)

    with store.connect() as db:
        result = answer(db, kb, frozen, 'G-1 owns R-1', 5, store=store)
    assert result['status'] in {'answered', 'answered_with_caveats'}
    evidence_ids = {entry['id'] for entry in result['evidence']}
    assert [block['type'] for block in result['blocks']][:2] == ['summary', 'evidence']
    assert 'graph_path' in [block['type'] for block in result['blocks']]
    for block in result['blocks']:
        assert set(block.get('evidence_ids') or []) <= evidence_ids
        for edge in block.get('edges') or []:
            assert edge['evidence_ids']
            assert set(edge['evidence_ids']) <= evidence_ids
    graph_block = next(block for block in result['blocks'] if block['type'] == 'graph_path')
    assert graph_block['version'] == version
    assert graph_block['scope'] == 'neighborhood' and graph_block['note']
    assert graph_block['edges']
    assert result['answer'] and result['claims'] and result['citations'] and result['evidence']

    # 只提到一个实体的常见关系问题也能展示关系邻域；limit=1 时由关系 provenance 补齐证据。
    with store.connect() as db:
        related = answer(db, kb, frozen, 'G-1 的关系', 1, store=store)
    related_graph = next(
        block for block in related['blocks'] if block['type'] == 'graph_path'
    )
    related_ids = {entry['id'] for entry in related['evidence']}
    assert related_graph['edges']
    for edge in related_graph['edges']:
        assert edge['evidence_ids']
        assert set(edge['evidence_ids']) <= related_ids
        for evidence_id in edge['evidence_ids']:
            entry = next(item for item in related['evidence'] if item['id'] == evidence_id)
            assert entry['version'] == version
            assert entry['source_id'] == doc['source_id']

    with store.connect() as db:
        ordinary = answer(db, kb, frozen, 'G-1 的数量', 5, store=store)
    assert 'graph_path' not in [block['type'] for block in ordinary['blocks']]

    sanitized = qa_search._sanitize_blocks(
        [
            {
                'type': 'graph_path',
                'nodes': [{'id': 'a'}, {'id': 'b'}],
                'edges': [
                    {'source': 'a', 'target': 'b', 'evidence_ids': []},
                    {'source': 'a', 'target': 'b', 'evidence_ids': ['e1']},
                ],
            }
        ],
        {'e1': {'id': 'e1'}},
    )
    assert len(sanitized[0]['edges']) == 1

    with store.connect() as db:
        normal = answer(db, kb, frozen, 'Alpha record', 5, store=store)
    assert [block['type'] for block in normal['blocks']] == ['summary', 'evidence']
    normal_ids = {entry['id'] for entry in normal['evidence']}
    assert set(normal['blocks'][0]['evidence_ids']) <= normal_ids

    with store.connect() as db:
        empty = answer(db, kb, frozen, 'zzz-unknown-token', 5, store=store)
    assert empty['status'] == 'insufficient_evidence'
    assert [block['type'] for block in empty['blocks']] == ['summary', 'evidence']
    assert all(block['evidence_ids'] == [] for block in empty['blocks'])


def test_qa_comparison_and_table_blocks_use_validated_claims(store):
    from qa.search import answer

    kb = make_kb(store)
    setup_ontology(store, kb)
    upload(store, kb, 'alpha.md', DOC_ALPHA)
    upload(store, kb, 'beta.md', DOC_BETA)
    version, _ = publish(store, kb)
    frozen = frozen_release(store, kb, version)

    def generator(messages, evidence):
        claims = []
        for item in evidence[:2]:
            quote = item.get('quote') or item.get('text') or ''
            if quote:
                claims.append({'text': quote[:120], 'evidence_ids': [item['id']]})
        claims.append({'text': '虚构结论', 'evidence_ids': ['e999']})
        return {'answer': '模型回答', 'claims': claims}

    with store.connect() as db:
        compared = answer(
            db, kb, frozen, '对比 Alpha 和 Beta 的说明', 5, generator=generator, store=store
        )
    comparison = next(
        block for block in compared['blocks'] if block['type'] == 'comparison'
    )
    compared_ids = {entry['id'] for entry in compared['evidence']}
    assert comparison['columns'] == ['对比项', '内容', '证据']
    assert comparison['rows']
    for row in comparison['rows']:
        assert row['evidence_ids']
        assert set(row['evidence_ids']) <= compared_ids
        assert len(row['cells']) == len(comparison['columns'])
        assert set(comparison['evidence_ids']) <= compared_ids

    with store.connect() as db:
        listed = answer(
            db, kb, frozen, '列出 Alpha 和 Beta 的说明', 5, generator=generator, store=store
        )
    table = next(block for block in listed['blocks'] if block['type'] == 'table')
    listed_ids = {entry['id'] for entry in listed['evidence']}
    assert table['columns'] == ['条目', '内容', '证据']
    assert table['rows']
    for row in table['rows']:
        assert row['evidence_ids']
        assert set(row['evidence_ids']) <= listed_ids

    with store.connect() as db:
        empty = answer(
            db, kb, frozen, '对比 zzz-unknown-token', 5, generator=generator, store=store
        )
    assert empty['status'] == 'insufficient_evidence'
    assert not any(block['type'] in {'comparison', 'table'} for block in empty['blocks'])


def test_optional_vector_index_and_search(store):
    from backend import retrieval

    kb = make_kb(store)
    setup_ontology(store, kb)
    upload(store, kb, 'alpha.md', DOC_ALPHA)
    version, manifest = publish(store, kb)

    def embed(text):
        return [1.0, 0.0, 0.0]

    with store.connect() as db:
        indexed = retrieval.index_release(db, kb, version, manifest, embedder=embed)
        assert indexed['chunks'] > 0
        vector_hits = retrieval.search(db, kb, version, 'zzz-nonmatch', limit=5, mode='vector', embedder=embed)
    assert vector_hits['results']
    assert any('vector' in result['matched_by'] for result in vector_hits['results'])
    assert all(result['version'] == version for result in vector_hits['results'])
    # 重新索引应保持幂等，不产生重复分块。
    with store.connect() as db:
        retrieval.index_release(db, kb, version, manifest, embedder=embed)
        count = db.execute(
            'select count(*) as c from chunks where kb=%s and version=%s', (kb, version)
        ).fetchone()['c']
    assert count == indexed['chunks']


def test_prompts_are_generic_and_include_only_evidence():
    from qa import prompts

    evidence = [
        {
            'id': 'e1',
            'title': '示例标题',
            'quote': '证据原文内容',
            'source_id': 'src_x',
            'chunk_id': 'chk_x',
            'version': 'rel_x',
            'location': {'page': 1, 'char_start': 0, 'char_end': 6},
        }
    ]
    messages = prompts.build_messages('问题是什么？', evidence)
    assert messages[0]['role'] == 'system'
    assert messages[1]['role'] == 'user'
    assert 'e1' in messages[1]['content']
    assert '证据原文内容' in messages[1]['content']
    assert '问题是什么？' in messages[1]['content']
    parsed = prompts.parse_response('```json\n{"answer":"答","claims":[{"text":"t","evidence_ids":["e1"]}]}\n```')
    assert parsed['answer'] == '答' and parsed['claims'][0]['evidence_ids'] == ['e1']
    parsed_plain = prompts.parse_response('不是 JSON 的文本')
    assert parsed_plain['answer'] == '不是 JSON 的文本'
    assert parsed_plain['claims'] == []


def test_release_embedding_mismatch_aborts_index_without_partial_rows(store):
    from backend import retrieval
    from backend.errors import ValidationFailure
    kb = make_kb(store)
    setup_ontology(store, kb)
    upload(store, kb, 'dimension.txt', DOC_ALPHA)
    version, manifest = publish(store, kb)
    manifest['pages'] = {'extra': {'title': 'Extra', 'body': 'forces second vector'}}
    original_count = len(manifest['documents'][next(iter(manifest['documents']))]['chunks'])
    calls = iter(([1.0, 0.0], [1.0, 0.0, 0.0]))
    with store.connect() as db, pytest.raises(ValidationFailure):
        retrieval.index_release(db, kb, version, manifest, embedder=lambda _text: next(calls))
    with store.connect() as db:
        assert db.execute('select count(*) as n from chunks where kb=%s and version=%s', (kb, version)).fetchone()['n'] == original_count
