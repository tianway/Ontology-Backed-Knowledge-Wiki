"""同一公开 KB API/service 下两套动态本体的发布、问答、原文证据与回滚集成测试。"""

from __future__ import annotations

from contextlib import contextmanager

from fastapi.testclient import TestClient

from backend import retrieval, worker

TOKEN_A = 'a'
TOKEN_B = 'b'
TOKEN_READER = 'c'

DOC_A_V1 = """# Manual

Record: R-7
code: A-100
score: 12.5
status: active

Collection: Col-1
code: NP-1

contained_in: Record Col-1

RecordV1Marker 原厂维护周期为 90 天。
"""

DOC_A_V2 = """# Addendum

RecordV2Marker 备件库存为 7 套。
"""

DOC_B_V1 = """# Entries

Entry: EntryA
code: B-200
joined: 2024-03-01
level: 4

Group: G-1
code: T-9

belongs_to: EntryA GroupA

GroupV1Marker EntryA works with GroupA on project Z.
"""


def schema_records():
    return {
        'name': '资产与场地动态本体',
        'types': [
            {
                'id': 'record',
                'name': 'Record',
                'properties': [
                    {'id': 'code', 'name': 'code', 'kind': 'string', 'required': True, 'unique': True},
                    {'id': 'score', 'name': 'score', 'kind': 'number', 'minimum': 0, 'maximum': 100},
                    {'id': 'status', 'name': 'status', 'kind': 'enum', 'values': ['active', 'idle'], 'default': 'idle'},
                    {'id': 'tags', 'name': 'tags', 'kind': 'array', 'items': {'kind': 'string'}, 'max_items': 5},
                ],
            },
            {
                'id': 'collection',
                'name': 'Collection',
                'properties': [
                    {'id': 'code', 'name': 'code', 'kind': 'string', 'required': True, 'unique': True},
                ],
            },
        ],
        'relations': [
            {
                'id': 'contained_in',
                'name': 'contained_in',
                'source': 'record',
                'target': 'collection',
                'cardinality': 'many-one',
            },
        ],
    }


def schema_entries():
    return {
        'name': '人员与组织动态本体',
        'types': [
            {
                'id': 'entry',
                'name': 'Entry',
                'properties': [
                    {'id': 'code', 'name': 'code', 'kind': 'string', 'required': True, 'unique': True},
                    {'id': 'joined', 'name': 'joined', 'kind': 'date'},
                    {'id': 'level', 'name': 'level', 'kind': 'number', 'minimum': 1, 'maximum': 10},
                    {'id': 'active', 'name': 'active', 'kind': 'boolean', 'default': True},
                    {'id': 'profile', 'name': 'profile', 'kind': 'object'},
                ],
            },
            {
                'id': 'group',
                'name': 'Group',
                'properties': [
                    {'id': 'code', 'name': 'code', 'kind': 'string', 'required': True, 'unique': True},
                ],
            },
        ],
        'relations': [
            {
                'id': 'belongs_to',
                'name': 'belongs_to',
                'source': 'entry',
                'target': 'group',
                'cardinality': 'many-one',
                'inverse': 'has_entry',
            },
            {
                'id': 'has_entry',
                'name': 'has_entry',
                'source': 'group',
                'target': 'entry',
                'cardinality': 'one-many',
                'inverse': 'belongs_to',
            },
        ],
    }


@contextmanager
def as_user(app, token):
    with TestClient(app, headers={'Authorization': f'Bearer {token}'}) as client:
        yield client


def create_kb(client, name):
    response = client.post('/api/kb', json={'name': name})
    assert response.status_code == 200, response.text
    return response.json()['id']


def approve_ontology(client, kb, schema):
    current = client.get(f'/api/kb/{kb}').json()['revision']
    validated = client.post(f'/api/kb/{kb}/ontology/validate', json=schema)
    assert validated.status_code == 200, validated.text
    saved = client.put(f'/api/kb/{kb}/ontology', json={'revision': current, 'ontology': schema})
    assert saved.status_code == 200, saved.text
    approved = client.post(
        f'/api/kb/{kb}/ontology/approve',
        json={'revision': saved.json()['revision']},
    )
    assert approved.status_code == 200, approved.text
    return approved.json()


def upload(client, kb, filename, content, title):
    response = client.post(
        f'/api/kb/{kb}/documents',
        files={'file': (filename, content.encode('utf-8'), 'text/markdown')},
        data={'title': title},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    from backend import worker
    while worker.run_once(client.app.state.store) is not None:
        pass
    payload['document'] = client.get(f"/api/kb/{kb}/documents/{payload['document']['source_id']}").json()
    detail = client.get(f'/api/kb/{kb}').json()
    payload['extracted'] = len(client.get(f'/api/kb/{kb}/candidates').json()) if detail['draft'].get('ontology') else 0
    return payload


def confirm_all_candidates(client, kb):
    candidates = client.get(f'/api/kb/{kb}/candidates').json()
    pending = [c for c in candidates if c['status'] == 'pending']
    assert pending, '上传后应生成待确认候选'
    entities = [c for c in pending if c['kind'] == 'entity']
    relations = [c for c in pending if c['kind'] == 'relation']
    assert entities and relations, '应同时抽取实体与关系候选'
    revision = client.get(f'/api/kb/{kb}').json()['revision']
    for candidate in [*entities, *relations]:
        response = client.post(
            f'/api/kb/{kb}/candidates/{candidate["id"]}/confirm',
            json={'revision': revision},
        )
        assert response.status_code == 200, response.text
        revision = response.json()['revision']
    return revision


def save_page(client, kb, page_id, title, body, evidence):
    current = client.get(f'/api/kb/{kb}/pages').json()
    existing = next((item for item in current['pages'] if item['id'] == page_id), None)
    page = {'id': page_id, 'title': title, 'body': body, 'evidence': evidence}
    if existing is not None:
        page['revision'] = existing['revision']
    pages = {item['id']: item for item in current['pages']}
    pages[page_id] = page
    response = client.put(
        f'/api/kb/{kb}/pages',
        json={'revision': current['revision'], 'pages': pages},
    )
    assert response.status_code == 200, response.text
    return response.json()


def publish_with_worker(app, client, kb, key):
    revision = client.get(f'/api/kb/{kb}').json()['revision']
    response = client.post(
        f'/api/kb/{kb}/publish',
        json={'revision': revision, 'idempotency_key': key},
    )
    assert response.status_code == 200, response.text
    job = response.json()
    processed = worker.run_once(app.state.store)
    assert processed is not None, '应领取并处理发布任务'
    assert processed['id'] == job['id']
    assert processed['state'] == 'published', processed.get('error')
    return job['id']


def query(client, kb, question, limit=5):
    response = client.post(f'/api/kb/{kb}/query', json={'question': question, 'limit': limit})
    assert response.status_code == 200, response.text
    return response.json()


def resolve_document_evidence(app, kb, version, citation):
    with app.state.store.connect() as db:
        return retrieval.resolve_evidence(db, kb, version, citation, store=app.state.store)


def assert_document_citation_resolves(app, kb, version, answer, expected_text, source_id):
    citations = [c for c in answer['citations'] if c.get('kind') == 'document']
    assert citations, answer
    citation = next(c for c in citations if c.get('source_id') == source_id)
    assert citation['version'] == version
    assert citation['chunk_id'] and citation['chunk_id'].startswith('chk_')
    assert expected_text in citation['quote']
    assert citation['char_start'] < citation['char_end']
    assert citation['original_verified'] is True
    resolved = resolve_document_evidence(app, kb, version, citation)
    assert resolved['original_verified'] is True
    assert resolved['quote'] == citation['quote']
    assert resolved['source_id'] == source_id
    assert resolved['version'] == version
    return citation, resolved


def test_two_dynamic_schemas_release_query_evidence_rollback_and_isolation(app):
    with as_user(app, TOKEN_A) as owner_a, as_user(app, TOKEN_B) as owner_b, \
            as_user(app, TOKEN_READER) as reader:
        kb_a = create_kb(owner_a, 'Records')
        kb_b = create_kb(owner_b, 'Entries')

        # 两套完全不同的动态本体，由同一公开 API 校验、保存与审核。
        schema_a = schema_records()
        schema_b = schema_entries()
        approved_a = approve_ontology(owner_a, kb_a, schema_a)
        approved_b = approve_ontology(owner_b, kb_b, schema_b)
        assert approved_a['ontology_version'] != approved_b['ontology_version']
        assert owner_a.get(f'/api/kb/{kb_a}').json()['draft']['ontology'] == schema_a
        assert owner_b.get(f'/api/kb/{kb_b}').json()['draft']['ontology'] == schema_b

        # 只读成员加入两个库，用于确认查询不会跨库混入。
        assert owner_a.put(f'/api/kb/{kb_a}/members', json={'actor': 'three', 'role': 'reader'}).status_code == 200
        assert owner_b.put(f'/api/kb/{kb_b}/members', json={'actor': 'three', 'role': 'reader'}).status_code == 200

        # KB 隔离：跨库读写均不可见。
        assert owner_b.get(f'/api/kb/{kb_a}').status_code == 404
        assert owner_a.get(f'/api/kb/{kb_b}').status_code == 404
        assert owner_b.put(
            f'/api/kb/{kb_a}/ontology',
            json={'revision': 0, 'ontology': schema_b},
        ).status_code == 404
        assert owner_b.post(f'/api/kb/{kb_a}/query', json={'question': 'RecordV1Marker'}).status_code == 404
        assert owner_a.post(f'/api/kb/{kb_b}/query', json={'question': 'GroupV1Marker'}).status_code == 404
        assert owner_b.get(f'/api/kb/{kb_a}/documents').status_code == 404
        assert owner_b.get(f'/api/kb/{kb_b}/documents').json() == []

        # KB A：上传、候选人工确认、Wiki 页面证据，发布 v1。
        uploaded_a1 = upload(owner_a, kb_a, 'manual.md', DOC_A_V1, '设备手册')
        doc_a1 = uploaded_a1['document']
        assert uploaded_a1['extracted'] > 0
        confirm_all_candidates(owner_a, kb_a)
        detail_a = owner_a.get(f'/api/kb/{kb_a}').json()
        graph_a = detail_a['draft']['graph']
        assert len(graph_a['entities']) == 2
        assert len(graph_a['relations']) == 1
        entity_types_a = {e['type'] for e in graph_a['entities']}
        assert entity_types_a == {'record', 'collection'}
        record = next(e for e in graph_a['entities'] if e['type'] == 'record')
        assert record['properties']['code'] == 'A-100'
        assert record['properties']['score'] == 12.5
        assert record['properties']['status'] == 'active'
        assert graph_a['relations'][0]['kind'] == 'contained_in'

        save_page(owner_a, kb_a, 'manual', '设备手册', '发布版本中的原始维护手册。', [])

        save_page(
            owner_a,
            kb_a,
            'runbook',
            '维护指南',
            'WikiV1Note 维护指南 [[manual]]',
            [{'document_id': doc_a1['source_id'], 'quote': 'RecordV1Marker 原厂维护周期为 90 天。'}],
        )
        version_a1 = publish_with_worker(app, owner_a, kb_a, 'records-v1')

        # KB B：另一套 schema 的实体、关系与反向关系、发布 v1。
        uploaded_b1 = upload(owner_b, kb_b, 'entries.md', DOC_B_V1, '人员目录')
        doc_b1 = uploaded_b1['document']
        confirm_all_candidates(owner_b, kb_b)
        detail_b = owner_b.get(f'/api/kb/{kb_b}').json()
        graph_b = detail_b['draft']['graph']
        assert {e['type'] for e in graph_b['entities']} == {'entry', 'group'}
        entry = next(e for e in graph_b['entities'] if e['type'] == 'entry')
        assert entry['properties']['code'] == 'B-200'
        assert entry['properties']['joined'] == '2024-03-01'
        assert entry['properties']['level'] == 4
        assert entry['properties']['active'] is True
        relation_kinds_b = {r['kind'] for r in graph_b['relations']}
        assert relation_kinds_b == {'belongs_to', 'has_entry'}
        version_b1 = publish_with_worker(app, owner_b, kb_b, 'entries-v1')

        # 查询：两库各自绑定自己的发布版本，证据可回到原件精确字符区间。
        answer_a1 = query(owner_a, kb_a, 'RecordV1Marker')
        assert answer_a1['version'] == version_a1
        assert answer_a1['status'] in {'answered', 'answered_with_caveats'}
        citation_a1, resolved_a1 = assert_document_citation_resolves(
            app, kb_a, version_a1, answer_a1, 'RecordV1Marker', doc_a1['source_id']
        )
        document_a = owner_a.get(f'/api/kb/{kb_a}/documents/{doc_a1["source_id"]}').json()
        assert document_a['text'][citation_a1['char_start']:citation_a1['char_end']] == citation_a1['quote']
        assert resolved_a1['locator']['source_id'] == doc_a1['source_id']

        answer_b1 = query(owner_b, kb_b, 'GroupV1Marker')
        assert answer_b1['version'] == version_b1
        assert answer_b1['status'] in {'answered', 'answered_with_caveats'}
        citation_b1, _ = assert_document_citation_resolves(
            app, kb_b, version_b1, answer_b1, 'GroupV1Marker', doc_b1['source_id']
        )
        # KB B 的动态图属性查询返回可回原文的实体证据。
        answer_b_graph = query(owner_b, kb_b, 'B-200')
        assert answer_b_graph['status'] in {'answered', 'answered_with_caveats'}
        assert any(e.get('source_id') == doc_b1['source_id'] for e in answer_b_graph['evidence'])

        # 只读成员在各自库中查询也只看到本库证据，跨库仍为 404。
        reader_answer_a = query(reader, kb_a, 'RecordV1Marker')
        reader_answer_b = query(reader, kb_b, 'GroupV1Marker')
        assert reader_answer_a['version'] == version_a1
        assert reader_answer_b['version'] == version_b1
        assert {c.get('source_id') for c in reader_answer_a['citations'] if c.get('source_id')} == {doc_a1['source_id']}
        assert {c.get('source_id') for c in reader_answer_b['citations'] if c.get('source_id')} == {doc_b1['source_id']}
        with as_user(app, 'd') as outsider:
            assert outsider.post(f'/api/kb/{kb_a}/query', json={'question': 'RecordV1Marker'}).status_code == 404
            assert outsider.post(f'/api/kb/{kb_b}/query', json={'question': 'GroupV1Marker'}).status_code == 404
        assert citation_b1['source_id'] != citation_a1['source_id']

        # Wiki 页面证据可解析回发布版本页面，并关联原始资料证据。
        answer_page = query(owner_a, kb_a, 'WikiV1Note')
        assert answer_page['version'] == version_a1
        page_citations = [c for c in answer_page['citations'] if c.get('kind') == 'page']
        assert page_citations, answer_page
        page_citation = page_citations[0]
        assert page_citation['page_id'] == 'runbook'
        assert page_citation['page_revision'] == 1
        with app.state.store.connect() as db:
            resolved_page = retrieval.resolve_evidence(db, kb_a, version_a1, page_citation, store=app.state.store)
        assert resolved_page['kind'] == 'page'
        assert 'WikiV1Note' in resolved_page['quote']
        page_evidence = resolved_page['evidence'][0]
        assert page_evidence['source_id'] == doc_a1['source_id']
        resolved_page_evidence = resolve_document_evidence(
            app, kb_a, version_a1, {**page_evidence, 'kind': 'document'}
        )
        assert resolved_page_evidence['original_verified'] is True
        assert 'RecordV1Marker' in resolved_page_evidence['quote']
        assert_document_citation_resolves(
            app,
            kb_a,
            version_a1,
            {
                'citations': [
                    {
                        **page_evidence,
                        'kind': 'document',
                        'version': version_a1,
                        'original_verified': True,
                    }
                ]
            },
            'RecordV1Marker',
            doc_a1['source_id'],
        )

        # KB A 发布 v2：新增资料并更新页面；v2 不包含旧页面正文。
        uploaded_a2 = upload(owner_a, kb_a, 'addendum.md', DOC_A_V2, '补充资料')
        doc_a2 = uploaded_a2['document']
        save_page(owner_a, kb_a, 'manual', '设备手册', '发布版本中的原始维护手册。', [])

        save_page(
            owner_a,
            kb_a,
            'runbook',
            '维护指南',
            'WikiV2Note 新版维护指南。',
            [{'document_id': doc_a2['source_id'], 'quote': 'RecordV2Marker 备件库存为 7 套。'}],
        )
        version_a2 = publish_with_worker(app, owner_a, kb_a, 'records-v2')
        assert version_a2 != version_a1

        answer_a2 = query(owner_a, kb_a, 'RecordV2Marker')
        assert answer_a2['version'] == version_a2
        citation_a2, _ = assert_document_citation_resolves(
            app, kb_a, version_a2, answer_a2, 'RecordV2Marker', doc_a2['source_id']
        )
        assert citation_a2['source_id'] != citation_a1['source_id']
        answer_page_v2 = query(owner_a, kb_a, 'WikiV2Note', limit=20)
        assert answer_page_v2['version'] == version_a2
        assert any(c.get('kind') == 'page' and c.get('page_revision') == 2 for c in answer_page_v2['citations'])
        # v2 中旧页面正文已不存在，旧版本服务不会泄漏到新版本。
        assert query(owner_a, kb_a, 'WikiV1Note')['status'] == 'insufficient_evidence'

        # 发布列表保留两个不可变版本，仅 v2 激活。
        releases = owner_a.get(f'/api/kb/{kb_a}/releases').json()
        by_version = {r['version']: r for r in releases}
        assert set(by_version) == {version_a1, version_a2}
        assert by_version[version_a2]['active'] is True
        assert by_version[version_a1]['active'] is False
        assert by_version[version_a1]['digest'] != by_version[version_a2]['digest']

        # 回滚到 v1：旧版本继续服务旧资料与旧页面证据，新版本内容不可见。
        rolled = owner_a.post(f'/api/kb/{kb_a}/rollback', json={'version': version_a1})
        assert rolled.status_code == 200, rolled.text
        assert rolled.json()['active'] == version_a1
        assert owner_a.get(f'/api/kb/{kb_a}').json()['active'] == version_a1

        old_answer = query(owner_a, kb_a, 'RecordV1Marker')
        assert old_answer['version'] == version_a1
        assert_document_citation_resolves(
            app, kb_a, version_a1, old_answer, 'RecordV1Marker', doc_a1['source_id']
        )
        old_page = query(owner_a, kb_a, 'WikiV1Note')
        assert old_page['version'] == version_a1
        assert any(c.get('kind') == 'page' and c.get('page_revision') == 1 for c in old_page['citations'])
        new_after_rollback = query(owner_a, kb_a, 'RecordV2Marker')
        assert new_after_rollback['version'] == version_a1
        assert new_after_rollback['status'] == 'insufficient_evidence'
        assert query(owner_a, kb_a, 'WikiV2Note')['status'] == 'insufficient_evidence'

        # 回滚 KB A 不影响 KB B 的激活版本、证据与数据隔离。
        assert owner_b.get(f'/api/kb/{kb_b}').json()['active'] == version_b1
        answer_b_again = query(owner_b, kb_b, 'GroupV1Marker')
        assert answer_b_again['version'] == version_b1
        assert {c.get('source_id') for c in answer_b_again['citations'] if c.get('source_id')} == {doc_b1['source_id']}
        assert owner_a.get(f'/api/kb/{kb_b}/releases').status_code == 404

        # 重新切回 v2 后旧版本查询仍被版本边界拒绝，证明按发布版本检索。
        restored = owner_a.post(f'/api/kb/{kb_a}/rollback', json={'version': version_a2})
        assert restored.status_code == 200 and restored.json()['active'] == version_a2
        restored_answer = query(owner_a, kb_a, 'RecordV2Marker')
        assert restored_answer['version'] == version_a2
        assert query(owner_a, kb_a, 'RecordV1Marker')['version'] == version_a2
