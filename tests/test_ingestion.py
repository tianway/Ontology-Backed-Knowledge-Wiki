"""端到端服务测试：通用资料导入、动态本体候选审核、Wiki 与 KB 隔离。"""

from __future__ import annotations

import io
import json
from uuid import uuid4

import pytest
from psycopg.types.json import Jsonb


@pytest.fixture
def store(postgres, tmp_path, monkeypatch):
    from backend.store import Store

    for key in ('CHAT_MODEL', 'EMBED_MODEL', 'RERANK_MODEL', 'WIKI_BUCKET'):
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
        'name': '通用资料本体',
        'types': [
            {
                'id': 'item',
                'name': 'Item',
                'properties': [
                    {'id': 'code', 'name': 'Code', 'kind': 'string', 'required': True, 'unique': True},
                    {'id': 'label', 'name': 'Label', 'kind': 'text'},
                    {'id': 'qty', 'name': 'Qty', 'kind': 'number', 'minimum': 0, 'maximum': 100, 'default': 1},
                    {'id': 'active', 'name': 'Active', 'kind': 'boolean', 'default': True},
                    {'id': 'start', 'name': 'Start', 'kind': 'date'},
                    {'id': 'stamp', 'name': 'Stamp', 'kind': 'datetime'},
                    {'id': 'level', 'name': 'Level', 'kind': 'enum', 'values': ['low', 'high']},
                    {
                        'id': 'tags',
                        'name': 'Tags',
                        'kind': 'array',
                        'items': {'id': 'tag', 'name': 'Tag', 'kind': 'string'},
                    },
                    {
                        'id': 'meta',
                        'name': 'Meta',
                        'kind': 'object',
                        'properties': [{'id': 'note', 'name': 'Note', 'kind': 'string', 'required': True}],
                    },
                ],
            },
            {
                'id': 'group',
                'name': 'Group',
                'properties': [
                    {'id': 'code', 'name': 'Code', 'kind': 'string', 'required': True, 'unique': True},
                    {'id': 'label', 'name': 'Label', 'kind': 'text'},
                ],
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


SAMPLE_MARKDOWN = """# 资料

Item: R-1
code: W-1
qty: 5
level: high
tags: a, b
meta: {"note": "ok"}

Group: G-1
code: T-1

owns relation: G-1 owns R-1
"""


def setup_ontology(store, kb, actor='one'):
    from backend import knowledge

    with store.connect() as db:
        result = knowledge.save_ontology(store, db, kb, actor=actor, schema=ontology())
        approved = knowledge.approve_ontology(store, db, kb, actor=actor, revision=result['revision'])
    return approved


def docx_bytes(text):
    from docx import Document

    document = Document()
    document.add_heading('资料标题', level=1)
    document.add_paragraph(text)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def pdf_bytes(lines):
    import pymupdf

    document = pymupdf.open()
    page = document.new_page()
    y = 72
    for line in lines:
        page.insert_text((72, y), line, fontsize=12)
        y += 20
    data = document.tobytes()
    document.close()
    return data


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


def test_upload_parse_formats_and_original_locations(store):
    from backend import ingest

    kb = make_kb(store)
    setup_ontology(store, kb)

    samples = [
        ('notes.txt', '第一段说明。\n\n第二段内容。'.encode('utf-8'), 'txt'),
        ('notes.md', SAMPLE_MARKDOWN.encode('utf-8'), 'markdown'),
        ('notes.docx', docx_bytes('文档段落包含可定位文本。'), 'docx'),
        ('notes.pdf', pdf_bytes(['PDF first line text.', 'Second line.']), 'pdf'),
    ]
    for filename, data, expected_format in samples:
        with store.connect() as db:
            result = ingest.create_document(
                store,
                db,
                kb,
                actor='two',
                filename=filename,
                data=data,
                content_type=None,
                title=filename,
                metadata={'origin': 'test'},
            )
        doc = result['document']
        assert doc['format'] == expected_format
        assert doc['parse_status'] == 'ok'
        assert doc['sha256'] == __import__('hashlib').sha256(data).hexdigest()
        assert store.read(kb, doc['object_key']) == data
        assert doc['text'] and doc['chunks']
        assert doc['sections']
        assert 'provisions' not in doc
        assert all('id' in section and 'title' in section for section in doc['sections'])
        for chunk in doc['chunks']:
            assert chunk['chunk_id'].startswith('chk_')
            loc = chunk['location']
            assert 0 <= loc['char_start'] < loc['char_end'] <= len(doc['text'])
            assert doc['text'][loc['char_start']:loc['char_end']].strip()
        if expected_format == 'markdown':
            assert any(c['heading'] for c in doc['chunks'])
        if expected_format == 'pdf':
            assert any(c['location'].get('page') == 1 for c in doc['chunks'])
        if expected_format == 'docx':
            assert any(c['heading'] for c in doc['chunks'])
        # 重复上传相同内容应幂等。
        with store.connect() as db:
            again = ingest.create_document(store, db, kb, actor='two', filename=filename, data=data)
        assert again['document']['source_id'] == doc['source_id']
        assert again['revision'] == result['revision']

    with store.connect() as db:
        listed = ingest.list_documents(db, kb, 'three')
    assert listed == []  # Reader roles cannot inspect unpublished draft documents.


def test_upload_rejects_unsupported_and_empty(store):
    from backend import ingest
    from backend.errors import ParseFailure

    kb = make_kb(store)
    setup_ontology(store, kb)
    with store.connect() as db:
        with pytest.raises(ParseFailure):
            ingest.create_document(store, db, kb, actor='one', filename='bad.html', data=b'<html>x</html>')
    with store.connect() as db:
        with pytest.raises(ParseFailure):
            ingest.create_document(store, db, kb, actor='one', filename='empty.txt', data=b'   \n\n ')


def test_candidates_pending_edit_reject_confirm_and_provenance(store):
    from backend import ingest, knowledge
    from backend.errors import ValidationFailure

    kb = make_kb(store)
    setup_ontology(store, kb)
    with store.connect() as db:
        doc = ingest.create_document(
            store, db, kb, actor='two', filename='inventory.md', data=SAMPLE_MARKDOWN.encode('utf-8')
        )['document']
        assert doc['page_count'] >= 1
    with store.connect() as db:
        extracted = ingest.extract_candidates(store, db, kb, actor='two', source_id=doc['source_id'])
    candidates = extracted['candidates']
    assert candidates
    with store.connect() as db:
        state = knowledge.list_pages(db, kb, 'one')
        from backend.store import library

        draft = library(db, kb, 'one')['draft']
    assert state == []
    assert draft['graph']['entities'] == []
    assert draft['graph']['relations'] == []

    item_cand = next(c for c in candidates if c['kind'] == 'entity' and c['type'] == 'item')
    group_cand = next(c for c in candidates if c['kind'] == 'entity' and c['type'] == 'group')
    relation_cand = next(c for c in candidates if c['kind'] == 'relation')
    assert item_cand['properties']['code'] == 'W-1'
    assert item_cand['properties']['qty'] == 5
    assert item_cand['properties']['level'] == 'high'
    assert item_cand['properties']['tags'] == ['a', 'b']
    assert item_cand['properties']['meta'] == {'note': 'ok'}
    assert 'Item: R-1' in item_cand['provenance'][0]['quote']

    # 修改候选并验证证据必须匹配原文。
    with store.connect() as db:
        updated = ingest.update_candidate(
            store, db, kb, actor='two', candidate_id=item_cand['id'], changes={'name': 'Record A'}
        )
    assert updated['candidate']['name'] == 'Record A'
    bad_evidence = dict(item_cand['provenance'][0], quote='被篡改的原文')
    with store.connect() as db:
        with pytest.raises(ValidationFailure):
            ingest.update_candidate(
                store, db, kb, actor='two', candidate_id=item_cand['id'], changes={'provenance': [bad_evidence]}
            )

    # 确认实体，默认值补齐，证据和字符区间进入已确认图。
    with store.connect() as db:
        confirmed_item = ingest.confirm_candidate(store, db, kb, actor='two', candidate_id=item_cand['id'])
    entity = confirmed_item['entity']
    assert entity['properties']['active'] is True
    assert entity['properties']['qty'] == 5
    assert 'Item: R-1' in entity['provenance'][0]['quote']
    assert entity['provenance'][0]['document_sha256'] == doc['sha256']
    with store.connect() as db:
        generated_pages = knowledge.list_pages(db, kb, 'two')
    generated_document = next(page for page in generated_pages if page.get('generated_by') == 'candidate_review')
    assert generated_document['title'] == 'inventory · 知识整理'
    assert 'Record A' in generated_document['body']
    assert '类型' not in generated_document['body']
    assert generated_document['evidence'][0]['source_id'] == doc['source_id']

    # 端点未确认时不能确认关系。
    with store.connect() as db:
        with pytest.raises(ValidationFailure):
            ingest.confirm_candidate(store, db, kb, actor='two', candidate_id=relation_cand['id'])

    with store.connect() as db:
        ingest.confirm_candidate(store, db, kb, actor='two', candidate_id=group_cand['id'])
    with store.connect() as db:
        confirmed_rel = ingest.confirm_candidate(store, db, kb, actor='two', candidate_id=relation_cand['id'])
    assert confirmed_rel['relation']['kind'] == 'owns'
    assert confirmed_rel['inverse']['kind'] == 'owned_by'
    assert confirmed_rel['inverse']['source'] == confirmed_rel['relation']['target']
    assert confirmed_rel['inverse']['target'] == confirmed_rel['relation']['source']
    with store.connect() as db:
        updated_pages = knowledge.list_pages(db, kb, 'two')
    updated_document = next(page for page in updated_pages if page.get('generated_by') == 'candidate_review')
    assert 'Record A' in updated_document['body'] and 'Owns' in updated_document['body']
    assert 'G-1' in updated_document['body']
    assert len([page for page in updated_pages if page.get('generated_by') == 'candidate_review']) == 1

    # 拒绝候选不进入图。
    def rejectable(document, schema):
        return [
            {
                'kind': 'entity',
                'type': 'item',
                'name': 'Temp',
                'properties': {'code': 'TMP-1'},
                'provenance': [evidence_for(document, 'R-1')],
            }
        ]

    with store.connect() as db:
        pending = ingest.extract_candidates(
            store, db, kb, actor='two', source_id=doc['source_id'], extractor=rejectable
        )['candidates'][0]
        rejected = ingest.reject_candidate(store, db, kb, actor='two', candidate_id=pending['id'])
    assert rejected['candidate']['status'] == 'rejected'
    with store.connect() as db:
        from backend.store import library

        graph_after = library(db, kb, 'one')['draft']['graph']
    assert all(e['name'] != 'Temp' for e in graph_after['entities'])

    # 属性约束：边界、枚举、日期、必填、对象与唯一。
    with store.connect() as db:
        from backend.store import library

        draft = library(db, kb, 'one')['draft']
    with store.connect() as db:
        with pytest.raises(ValidationFailure):
            ingest.update_candidate(store, db, kb, actor='two', candidate_id=group_cand['id'], changes={'properties': {}})
    with store.connect() as db:
        with pytest.raises(ValidationFailure):
            knowledge.validate_entity(
                ontology(), {'id': 'x', 'type': 'item', 'name': 'x', 'properties': {'code': 'X', 'qty': 101}}
            )
        with pytest.raises(ValidationFailure):
            knowledge.validate_entity(
                ontology(), {'id': 'x', 'type': 'item', 'name': 'x', 'properties': {'code': 'X', 'level': 'mid'}}
            )
        with pytest.raises(ValidationFailure):
            knowledge.validate_entity(
                ontology(), {'id': 'x', 'type': 'item', 'name': 'x', 'properties': {'code': 'X', 'start': '2026-13-01'}}
            )
        with pytest.raises(ValidationFailure):
            knowledge.validate_entity(
                ontology(), {'id': 'x', 'type': 'item', 'name': 'x', 'properties': {'code': 'X', 'meta': {}}}
            )
        all_kinds = knowledge.validate_entity(
            ontology(),
            {
                'id': 'all',
                'type': 'item',
                'name': 'AllKinds',
                'properties': {
                    'code': 'ALL-1',
                    'label': '文本',
                    'qty': 2,
                    'active': False,
                    'start': '2026-01-02',
                    'stamp': '2026-01-02T03:04:05Z',
                    'level': 'low',
                    'tags': ['a'],
                    'meta': {'note': 'n'},
                },
            },
        )
        assert all_kinds['properties']['start'] == '2026-01-02'
        assert all_kinds['properties']['active'] is False
        # 唯一约束：同类型相同唯一属性值被拒绝。
        existing = draft['graph']['entities']
        with pytest.raises(ValidationFailure):
            knowledge.validate_entity(
                ontology(),
                {'id': 'dup', 'type': 'item', 'name': 'dup', 'properties': {'code': 'W-1'}},
                existing_entities=existing,
            )

    # 关系端点类型约束。
    with store.connect() as db:
        from backend.store import library

        draft = library(db, kb, 'one')['draft']
    with pytest.raises(ValidationFailure):
        knowledge.validate_relation(
            ontology(),
            {'id': 'r1', 'kind': 'owns', 'source': entity['id'], 'target': entity['id']},
            {e['id']: e for e in draft['graph']['entities']},
            draft['graph']['relations'],
        )
    graph_entities = {
        'h1': {'id': 'h1', 'type': 'group'},
        'h2': {'id': 'h2', 'type': 'group'},
        'i1': {'id': 'i1', 'type': 'item'},
        'i2': {'id': 'i2', 'type': 'item'},
    }
    existing_rel = [{'id': 'r1', 'kind': 'owns', 'source': 'h1', 'target': 'i1'}]
    knowledge.validate_relation(
        ontology(),
        {'id': 'r2', 'kind': 'owns', 'source': 'h1', 'target': 'i2'},
        graph_entities,
        existing_rel,
    )
    with pytest.raises(ValidationFailure):
        knowledge.validate_relation(
            ontology(),
            {'id': 'r3', 'kind': 'owns', 'source': 'h2', 'target': 'i1'},
            graph_entities,
            existing_rel,
        )

    # 注入式抽取器同样需要满足证据校验，且不支持跨库资料。
    def fake_extractor(document, schema):
        return [
            {
                'kind': 'entity',
                'type': 'item',
                'name': 'Another',
                'properties': {'code': 'W-2'},
                'provenance': [evidence_for(document, 'R-1')],
            }
        ]

    with store.connect() as db:
        extra = ingest.extract_candidates(
            store, db, kb, actor='two', source_id=doc['source_id'], extractor=fake_extractor
        )
    assert extra['candidates'][0]['properties']['code'] == 'W-2'


def test_wiki_pages_revision_links_evidence_and_permissions(store):
    from fastapi import HTTPException
    from backend import ingest, knowledge
    from backend.errors import NotFoundError, ValidationFailure

    kb = make_kb(store)
    setup_ontology(store, kb)
    with store.connect() as db:
        doc = ingest.create_document(
            store, db, kb, actor='two', filename='inventory.md', data=SAMPLE_MARKDOWN.encode('utf-8')
        )['document']
    ev = evidence_for(doc, 'Item: R-1')
    with store.connect() as db:
        page_a = knowledge.create_page(
            store,
            db,
            kb,
            actor='two',
            page_id='items',
            title='条目',
            body='# 条目\n\n参见 [[groups]] 与 [[groups|负责人]]。',
            evidence=[ev],
        )['page']
    assert page_a['revision'] == 1
    assert set(page_a['links']) == {'groups'}

    with store.connect() as db:
        page_b = knowledge.create_page(
            store,
            db,
            kb,
            actor='two',
            page_id='groups',
            title='持有方',
            body='持有方说明，引用 [[items]]。',
        )['page']
    with store.connect() as db:
        from backend.errors import NotFoundError
        with pytest.raises(NotFoundError):
            knowledge.get_page(db, kb, 'items', 'three')
        listed = knowledge.list_pages(db, kb, 'three')
    assert listed == []
    assert page_b['backlinks'] == ['items']

    # 页面修订冲突。
    with store.connect() as db:
        with pytest.raises(HTTPException) as exc:
            knowledge.update_page(
                store, db, kb, actor='two', page_id='items', body='新正文', expected_revision=99
            )
        assert exc.value.status_code == 409
    with store.connect() as db:
        updated = knowledge.update_page(
            store, db, kb, actor='two', page_id='items', body='新正文 [[groups]]', expected_revision=1
        )['page']
    assert updated['revision'] == 2
    assert updated['evidence'][0]['quote'] == 'Item: R-1'

    # 证据篡改被拒绝。
    bad = dict(ev, quote='不存在的原文')
    with store.connect() as db:
        with pytest.raises(ValidationFailure):
            knowledge.create_page(
                store, db, kb, actor='two', page_id='bad', title='bad', body='x', evidence=[bad]
            )

    # 权限：读者只读；编辑者可写。
    with store.connect() as db:
        with pytest.raises(HTTPException) as exc:
            knowledge.create_page(store, db, kb, actor='three', page_id='r', title='r', body='r')
        assert exc.value.status_code == 403
    with store.connect() as db:
        with pytest.raises(NotFoundError):
            knowledge.get_page(db, kb, 'missing', 'one')


def test_kb_isolation_for_documents_candidates_and_pages(store):
    from backend import ingest, knowledge
    from backend.errors import NotFoundError, ParseFailure, ValidationFailure

    kb_a = make_kb(store, 'A')
    kb_b = make_kb(store, 'B')
    setup_ontology(store, kb_a)
    setup_ontology(store, kb_b)
    with store.connect() as db:
        doc_a = ingest.create_document(
            store, db, kb_a, actor='one', filename='a.md', data=SAMPLE_MARKDOWN.encode('utf-8')
        )['document']
        with pytest.raises(ParseFailure):
            ingest.create_document(
                store, db, kb_b, actor='one', filename='a2.md', data=b''
            )
    with store.connect() as db:
        assert ingest.list_documents(db, kb_b, 'one') == []
        with pytest.raises(NotFoundError):
            ingest.get_document(db, kb_b, doc_a['source_id'], 'one')
        with pytest.raises(ValidationFailure):
            ingest.extract_candidates(store, db, kb_b, actor='one', source_id=doc_a['source_id'])
    with store.connect() as db:
        knowledge.create_page(store, db, kb_a, actor='one', page_id='only_a', title='A', body='A')
        assert knowledge.list_pages(db, kb_b, 'one') == []
        with pytest.raises(NotFoundError):
            knowledge.get_page(db, kb_b, 'only_a', 'one')
    # 同一内容在不同 KB 中拥有独立对象前缀与独立文档标识。
    with store.connect() as db:
        doc_b = ingest.create_document(
            store, db, kb_b, actor='one', filename='a.md', data=SAMPLE_MARKDOWN.encode('utf-8')
        )['document']
    assert doc_b['source_id'] != doc_a['source_id']
    assert doc_b['object_key'] == doc_a['object_key']  # 内容寻址相同，但存储路径按 KB 隔离
    assert store.read(kb_a, doc_a['object_key']) == store.read(kb_b, doc_b['object_key'])


def test_dynamic_schema_and_release_manifest_validation(store):
    from backend import ingest, knowledge
    from backend.errors import ValidationFailure

    issues = knowledge.validate_schema({'name': 'x', 'types': [{'id': 't', 'name': 'T', 'properties': [{'id': 'p', 'name': 'P', 'kind': 'bad'}]}]})
    assert any('kind' in issue for issue in issues)
    issues = knowledge.validate_schema(
        {
            'name': 'x',
            'types': [{'id': 't', 'name': 'T', 'properties': [{'id': 'p', 'name': 'P', 'kind': 'enum', 'values': []}]}],
        }
    )
    assert any('values' in issue or '枚举' in issue for issue in issues)
    issues = knowledge.validate_schema(
        {
            'name': 'x',
            'types': [{'id': 't', 'name': 'T'}],
            'relations': [{'id': 'r', 'name': 'R', 'source': 't', 'target': 'missing'}],
        }
    )
    assert any('target' in issue for issue in issues)

    kb = make_kb(store)
    approved = setup_ontology(store, kb)
    with store.connect() as db:
        doc = ingest.create_document(
            store, db, kb, actor='one', filename='inventory.md', data=SAMPLE_MARKDOWN.encode('utf-8')
        )['document']
        extracted = ingest.extract_candidates(store, db, kb, actor='one', source_id=doc['source_id'])
    item_cand = next(c for c in extracted['candidates'] if c['kind'] == 'entity' and c['type'] == 'item')
    group_cand = next(c for c in extracted['candidates'] if c['kind'] == 'entity' and c['type'] == 'group')
    relation_cand = next(c for c in extracted['candidates'] if c['kind'] == 'relation')
    with store.connect() as db:
        ingest.confirm_candidate(store, db, kb, actor='one', candidate_id=item_cand['id'])
        ingest.confirm_candidate(store, db, kb, actor='one', candidate_id=group_cand['id'])
        ingest.confirm_candidate(store, db, kb, actor='one', candidate_id=relation_cand['id'])
        from backend.store import library

        draft = library(db, kb, 'one')['draft']
    manifest = {
        'kb': kb,
        'revision': 1,
        'epoch': 1,
        'ontology_version': approved['ontology_version'],
        'ontology': draft['ontology'],
        'documents': draft['documents'],
        'pages': {},
        'graph': draft['graph'],
        'retrieval': {},
    }
    normalized = knowledge.validate_release_manifest(manifest)
    assert len(normalized['graph']['entities']) == 2
    assert len(normalized['graph']['relations']) == 2

    tampered = json.loads(json.dumps(manifest))
    tampered['graph']['entities'][0]['provenance'][0]['quote'] = '被改写的引用'
    with pytest.raises(ValidationFailure):
        knowledge.validate_release_manifest(tampered)

    tampered2 = json.loads(json.dumps(manifest))
    tampered2['graph']['entities'][0]['properties']['qty'] = 999
    with pytest.raises(ValidationFailure):
        knowledge.validate_release_manifest(tampered2)


def test_model_extraction_binds_dynamic_schema_and_verbatim_evidence(store, monkeypatch):
    from backend import ingest, models

    ontology_schema = {'name': 'Custom', 'types': [
        {'id': 'notebook', 'name': 'Notebook', 'properties': [
            {'id': 'capacity', 'name': 'Capacity', 'kind': 'number', 'required': True},
        ]},
        {'id': 'shelf', 'name': 'Shelf'},
    ], 'relations': [
        {'id': 'stored_on', 'name': 'Stored on', 'source': 'notebook', 'target': 'shelf', 'cardinality': 'many-one'},
    ]}
    from backend import knowledge
    with store.connect() as db:
        kb = make_kb(store)
        row = knowledge.library(db, kb, 'one')
        row['draft']['ontology'] = ontology_schema
        knowledge.save(db, row, 'one', 'test_ontology')
        doc_result = ingest.create_document(store, db, kb, actor='one', filename='notes.txt',
                                            data=b'Notebook: N-7 capacity: 42. Shelf: S-2.')
    monkeypatch.setenv('CHAT_MODEL', 'mock-chat')
    monkeypatch.setenv('CHAT_BASE_URL', 'https://models.invalid/v1')
    chunks = doc_result['document']['chunks']
    text = doc_result['document']['text']
    quote = 'Notebook: N-7 capacity: 42.'
    from backend import models
    from unittest.mock import patch
    response = json.dumps([
        {'id': 'n1', 'kind': 'entity', 'type': 'notebook', 'name': 'N-7', 'properties': {'capacity': 42},
         'provenance': [{'chunk_id': chunks[0]['chunk_id'], 'quote': quote}]},
    ])
    with patch.object(models, 'chat', return_value=response):
        with store.connect() as db:
            result = ingest.extract_candidates(store, db, kb, actor='one', source_id=doc_result['document']['source_id'])
    candidate = result['candidates'][0]
    assert candidate['type'] == 'notebook'
    assert candidate['properties'] == {'capacity': 42}
    assert text[candidate['provenance'][0]['char_start']:candidate['provenance'][0]['char_end']] == quote


def test_model_extraction_rejects_forged_quote(store, monkeypatch):
    from unittest.mock import patch
    from backend.errors import ValidationFailure
    from backend import ingest, knowledge, models
    from backend.errors import ValidationFailure
    schema = {'name': 'Custom', 'types': [{'id': 'record', 'name': 'Record'}], 'relations': []}
    with store.connect() as db:
        kb = make_kb(store)
        row = knowledge.library(db, kb, 'one')
        row['draft']['ontology'] = schema
        knowledge.save(db, row, 'one', 'test_ontology')
        document = ingest.create_document(store, db, kb, actor='one', filename='notes.txt', data=b'Record: R-9.')['document']
    monkeypatch.setenv('CHAT_MODEL', 'mock-chat')
    monkeypatch.setenv('CHAT_BASE_URL', 'https://models.invalid/v1')
    with patch.object(models, 'chat', return_value=json.dumps([
        {'id': 'r', 'kind': 'entity', 'type': 'record', 'name': 'R-9', 'properties': {},
         'provenance': [{'chunk_id': document['chunks'][0]['chunk_id'], 'quote': 'invented quote'}]},
    ])):
        with store.connect() as db, pytest.raises(ValidationFailure):
            ingest.extract_candidates(store, db, kb, actor='one', source_id=document['source_id'])


def test_model_extraction_recovers_from_incomplete_deepseek_batches(monkeypatch):
    from backend import ingest, models

    monkeypatch.setenv('CHAT_MODEL', 'deepseek-flash')
    monkeypatch.setenv('CHAT_BASE_URL', 'https://api.deepseek.com/v1')
    lines = [f'Record {i}.' for i in range(5)]
    doc = {'source_id': 'source', 'sha256': 'digest', 'text': '\n'.join(lines), 'chunks': []}
    offset = 0
    for i, line in enumerate(lines):
        doc['chunks'].append({'chunk_id': str(i), 'location': {'char_start': offset, 'char_end': offset + len(line)}})
        offset += len(line) + 1
    draft = {'ontology': {'types': [], 'relations': []}, 'documents': {'source': doc}}
    batches = []

    def complete(request, *, timeout):
        payload = json.loads(request.data)
        if payload.get('thinking') != {'type': 'disabled'}:
            raise TimeoutError
        chunks = json.loads(payload['messages'][1]['content'])['chunks']
        batches.append(len(chunks))
        if [chunk['chunk_id'] for chunk in chunks] == ['0', '1']:
            raise TimeoutError
        if len(chunks) == 4:
            response = {'finish_reason': 'length', 'message': {'content': '['}}
        else:
            items = [
                {'id': chunk['chunk_id'], 'kind': 'claim', 'text': chunk['text'],
                 'provenance': [{'chunk_id': chunk['chunk_id'], 'quote': chunk['text']}]}
                for chunk in chunks
            ]
            if len(chunks) == 2:
                items[0]['provenance'][0]['quote'] = 'invented quote'
            response = {'finish_reason': 'stop', 'message': {'content': json.dumps(items)}}
        return io.BytesIO(json.dumps({'choices': [response]}).encode())

    monkeypatch.setattr(models.urllib.request, 'urlopen', complete)
    proposals = ingest.propose_candidates('kb', draft, [doc])
    assert batches == [4, 2, 1, 1, 2, 1, 1, 1]
    assert [p['provenance'][0]['quote'] for p in proposals] == lines
