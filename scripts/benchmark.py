#!/usr/bin/env python3
"""可重复的 PostgreSQL/pgvector 知识库检索基准。

默认启动临时 pgserver 与随机 schema，生成至少 10,000 实体、50,000 关系、
10,000 chunk 的合成数据，测量带权限与 release 过滤的两跳关系查询、全文
搜索和向量 topK，并输出 P50/P95、并发结果与 Recall@10。

用法示例：
    python scripts/benchmark.py --entities 10000 --relations 50000 --chunks 10000
    python scripts/benchmark.py --database-url postgresql://... --json-out bench.json
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import platform
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

from psycopg import sql
from psycopg.types.json import Jsonb

from backend.store import Store

MIN_ENTITIES = 10_000
MIN_RELATIONS = 50_000
MIN_CHUNKS = 10_000
TOPIC_COUNT = 20
TOPIC_RELEVANT = 12
VECTOR_QUERIES = 20
FTS_QUERIES = TOPIC_COUNT

TWO_HOP_SQL = """
SELECT r1.source, r1.target AS mid, r2.target AS dst, r2.kind
FROM relations r1
JOIN relations r2
  ON r2.kb = r1.kb AND r2.version = r1.version AND r2.source = r1.target
JOIN members m ON m.kb = r1.kb AND m.actor = %s
JOIN releases rel ON rel.kb = r1.kb AND rel.version = r1.version
JOIN libraries l ON l.id = r1.kb AND l.active = r1.version
WHERE r1.kb = %s AND r1.version = %s AND r1.source = %s
ORDER BY r1.target, r2.target
LIMIT 50
"""

FTS_SQL = """
SELECT c.id, ts_rank_cd(c.terms, q) AS rank
FROM chunks c
JOIN members m ON m.kb = c.kb AND m.actor = %s
JOIN releases rel ON rel.kb = c.kb AND rel.version = c.version
JOIN libraries l ON l.id = c.kb AND l.active = c.version
CROSS JOIN plainto_tsquery('simple', %s) q
WHERE c.kb = %s AND c.version = %s AND c.terms @@ q
ORDER BY rank DESC, c.id
LIMIT 10
"""

VECTOR_SQL = """
SELECT c.id, c.embedding <=> %s::vector AS distance
FROM chunks c
JOIN members m ON m.kb = c.kb AND m.actor = %s
JOIN releases rel ON rel.kb = c.kb AND rel.version = c.version
JOIN libraries l ON l.id = c.kb AND l.active = c.version
WHERE c.kb = %s AND c.version = %s AND c.embedding IS NOT NULL
ORDER BY c.embedding <=> %s::vector
LIMIT 10
"""


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (pct / 100.0)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def summarize(latencies_ms: list[float]) -> dict:
    return {
        'samples': len(latencies_ms),
        'p50_ms': round(percentile(latencies_ms, 50), 3),
        'p95_ms': round(percentile(latencies_ms, 95), 3),
        'mean_ms': round(statistics.fmean(latencies_ms), 3) if latencies_ms else 0.0,
        'min_ms': round(min(latencies_ms), 3) if latencies_ms else 0.0,
        'max_ms': round(max(latencies_ms), 3) if latencies_ms else 0.0,
    }


def machine_info() -> dict:
    info = {
        'platform': platform.platform(),
        'system': platform.system(),
        'release': platform.release(),
        'machine': platform.machine(),
        'processor': platform.processor() or 'unknown',
        'cpu_count': os.cpu_count(),
        'python': platform.python_version(),
        'numpy': np.__version__,
    }
    try:
        import psycopg

        info['psycopg'] = psycopg.__version__
    except Exception:
        pass
    try:
        import pgserver

        info['pgserver'] = getattr(pgserver, '__version__', 'unknown')
    except Exception:
        pass
    try:
        if os.name == 'nt':
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ('dwLength', ctypes.c_ulong),
                    ('dwMemoryLoad', ctypes.c_ulong),
                    ('ullTotalPhys', ctypes.c_ulonglong),
                    ('ullAvailPhys', ctypes.c_ulonglong),
                    ('ullTotalPageFile', ctypes.c_ulonglong),
                    ('ullAvailPageFile', ctypes.c_ulonglong),
                    ('ullTotalVirtual', ctypes.c_ulonglong),
                    ('ullAvailVirtual', ctypes.c_ulonglong),
                    ('ullAvailExtendedVirtual', ctypes.c_ulonglong),
                ]

            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                info['total_memory_gb'] = round(status.ullTotalPhys / (1024 ** 3), 2)
        else:
            meminfo = Path('/proc/meminfo').read_text(encoding='utf-8')
            for line in meminfo.splitlines():
                if line.startswith('MemTotal:'):
                    kb = int(line.split()[1])
                    info['total_memory_gb'] = round(kb / (1024 ** 2), 2)
                    break
    except Exception:
        pass
    return info


def db_versions(db) -> dict:
    row = db.execute('select version() as version').fetchone()
    vector = db.execute(
        "select extversion from pg_extension where extname = 'vector'"
    ).fetchone()
    settings = db.execute(
        "select current_setting('max_connections') as max_connections, "
        "current_setting('shared_buffers') as shared_buffers, "
        "current_setting('work_mem') as work_mem"
    ).fetchone()
    return {
        'postgres': row['version'],
        'pgvector': vector['extversion'] if vector else None,
        'settings': dict(settings) if settings else {},
    }


def build_dataset(store: Store, entities: int, relations: int, chunks: int, dim: int, seed: int) -> dict:
    np_rng = np.random.default_rng(seed)

    kb1, kb2 = 'bench_kb_a', 'bench_kb_b'
    v1, v2, w1 = 'rel_a_v1', 'rel_a_v2', 'rel_b_v1'
    kb1_v1_e = int(entities * 0.6)
    kb1_v2_e = int(entities * 0.2)
    kb2_e = entities - kb1_v1_e - kb1_v2_e
    kb1_v1_r = int(relations * 0.6)
    kb1_v2_r = int(relations * 0.2)
    kb2_r = relations - kb1_v1_r - kb1_v2_r
    kb1_v1_c = int(chunks * 0.6)
    kb1_v2_c = int(chunks * 0.2)
    kb2_c = chunks - kb1_v1_c - kb1_v2_c

    buckets = [
        (kb1, v1, kb1_v1_e, kb1_v1_r, kb1_v1_c),
        (kb1, v2, kb1_v2_e, kb1_v2_r, kb1_v2_c),
        (kb2, w1, kb2_e, kb2_r, kb2_c),
    ]

    entity_ids: dict[tuple[str, str], list[str]] = {}
    relation_degree: dict[str, int] = {}
    embedding_by_chunk: dict[str, np.ndarray] = {}
    topic_ground_truth: dict[str, list[str]] = {}

    with store.connect() as db:
        db.execute(
            "insert into libraries(id,name,revision,draft,active,epoch,state) values(%s,%s,0,%s,%s,1,'published')",
            (kb1, 'Bench A', Jsonb({}), v2),
        )
        db.execute(
            "insert into libraries(id,name,revision,draft,active,epoch,state) values(%s,%s,0,%s,%s,1,'published')",
            (kb2, 'Bench B', Jsonb({}), w1),
        )
        db.execute("insert into members(kb,actor,role) values(%s,%s,'owner')", (kb1, 'bench_alice'))
        db.execute("insert into members(kb,actor,role) values(%s,%s,'owner')", (kb2, 'bench_bob'))
        for kb, version in ((kb1, v1), (kb1, v2), (kb2, w1)):
            db.execute(
                '''insert into jobs(kb,id,actor,manifest,epoch,request_key,state,attempts)
                   values(%s,%s,'bench',%s,1,%s,'published',1)''',
                (kb, version, Jsonb({}), f'key-{version}'),
            )
            db.execute(
                'insert into releases(kb,version,manifest,digest) values(%s,%s,%s,%s)',
                (kb, version, Jsonb({}), f'digest-{version}'),
            )

        for kb, version, count_e, count_r, count_c in buckets:
            ids = [f'e_{kb}_{version}_{i}' for i in range(count_e)]
            entity_ids[(kb, version)] = ids
            entity_rows = [
                (kb, version, eid, Jsonb({'id': eid, 'type': 'node', 'name': f'Entity {i}', 'props': {'rank': i % 100}}))
                for i, eid in enumerate(ids)
            ]
            with db.cursor() as cur:
                cur.executemany(
                    'insert into entities(kb,version,id,data) values(%s,%s,%s,%s)',
                    entity_rows,
                )
            rel_rows = []
            for i in range(count_r):
                source_index = i % count_e
                repeat = i // count_e
                source = ids[source_index]
                target = ids[(source_index * 37 + 7 + repeat * 13) % count_e]
                rel_rows.append((kb, version, source, target, 'related'))
                relation_degree[source] = relation_degree.get(source, 0) + 1
            with db.cursor() as cur:
                cur.executemany(
                    "insert into relations(kb,version,source,target,kind,data) values(%s,%s,%s,%s,%s,'{}'::jsonb)",
                    rel_rows,
                )

            chunk_rows = []
            for i in range(count_c):
                cid = f'c_{kb}_{version}_{i}'
                topic = None
                if kb == kb1 and version == v2 and i < TOPIC_COUNT * TOPIC_RELEVANT:
                    topic = f'topic{i // TOPIC_RELEVANT:03d}'
                    topic_ground_truth.setdefault(topic, []).append(cid)
                elif kb == kb1 and version == v1 and i < TOPIC_COUNT * 4:
                    topic = f'topic{i // 4:03d}'
                elif kb == kb2 and version == w1 and i < TOPIC_COUNT * 4:
                    topic = f'topic{i // 4:03d}'
                token_part = topic or f'filler{i % 17:02d}'
                text = (
                    f'chunk {cid} {token_part} synthetic sample text number {i} '
                    'lorem ipsum dolor sit amet consectetur'
                )
                vector = np_rng.normal(size=dim).astype(np.float64)
                norm = np.linalg.norm(vector)
                if norm:
                    vector = vector / norm
                embedding_by_chunk[cid] = vector
                literal = '[' + ','.join(f'{float(value):.6f}' for value in vector) + ']'
                chunk_rows.append((kb, version, cid, Jsonb({'chunk_id': cid, 'text': text}), text, literal))
            with db.cursor() as cur:
                cur.executemany(
                    '''insert into chunks(kb,version,id,evidence,terms,embedding)
                       values(%s,%s,%s,%s,to_tsvector('simple',%s),%s::vector)''',
                    chunk_rows,
                )
        db.execute('analyze entities')
        db.execute('analyze relations')
        db.execute('analyze chunks')

    authorized_chunks = [
        f'c_{kb1}_{v2}_{i}' for i in range(kb1_v2_c)
    ]
    degrees = list(relation_degree.values())
    chunk_lengths = [
        len(f'chunk c_{kb}_{version}_{i} topic synthetic sample text number {i} lorem ipsum dolor sit amet consectetur')
        for kb, version, _, _, count_c in buckets
        for i in range(min(count_c, 50))
    ]
    distribution = {
        'seed': seed,
        'embedding_dim': dim,
        'kbs': {
            kb1: {
                'members': ['bench_alice'],
                'active_release': v2,
                'releases': {
                    v1: {'entities': kb1_v1_e, 'relations': kb1_v1_r, 'chunks': kb1_v1_c},
                    v2: {'entities': kb1_v2_e, 'relations': kb1_v2_r, 'chunks': kb1_v2_c},
                },
            },
            kb2: {
                'members': ['bench_bob'],
                'active_release': w1,
                'releases': {w1: {'entities': kb2_e, 'relations': kb2_r, 'chunks': kb2_c}},
            },
        },
        'totals': {'entities': entities, 'relations': relations, 'chunks': chunks},
        'relation_out_degree': {
            'min': min(degrees) if degrees else 0,
            'p50': percentile([float(x) for x in degrees], 50),
            'p95': percentile([float(x) for x in degrees], 95),
            'max': max(degrees) if degrees else 0,
        },
        'chunk_text_length_sample': {
            'min': min(chunk_lengths) if chunk_lengths else 0,
            'p50': percentile([float(x) for x in chunk_lengths], 50),
            'max': max(chunk_lengths) if chunk_lengths else 0,
        },
        'fts_topics': {
            'queries': TOPIC_COUNT,
            'relevant_per_topic_authorized': TOPIC_RELEVANT,
            'unauthorized_same_token_per_topic': 8,
        },
        'vector_queries': VECTOR_QUERIES,
    }
    return {
        'kb1': kb1,
        'kb2': kb2,
        'v1': v1,
        'v2': v2,
        'w1': w1,
        'seed_entity': entity_ids[(kb1, v2)][0],
        'authorized_chunks': authorized_chunks,
        'topic_ground_truth': topic_ground_truth,
        'embedding_by_chunk': embedding_by_chunk,
        'distribution': distribution,
    }


def make_queries(data: dict) -> dict:
    topics = sorted(data['topic_ground_truth'])
    fts_queries = [{'token': topic, 'relevant': data['topic_ground_truth'][topic]} for topic in topics]
    vector_queries = []
    rng = np.random.default_rng(20261222)
    authorized = data['authorized_chunks']
    for index in range(VECTOR_QUERIES):
        base_id = authorized[(index * 97) % len(authorized)]
        base = data['embedding_by_chunk'][base_id]
        query = base + rng.normal(scale=0.05, size=base.shape)
        query = query / np.linalg.norm(query)
        distances = []
        for cid in authorized:
            vec = data['embedding_by_chunk'][cid]
            similarity = float(np.dot(query, vec) / (np.linalg.norm(query) * np.linalg.norm(vec)))
            distances.append((cid, 1.0 - similarity))
        distances.sort(key=lambda item: (item[1], item[0]))
        ground_truth = [cid for cid, _ in distances[:10]]
        literal = '[' + ','.join(f'{float(value):.6f}' for value in query) + ']'
        vector_queries.append({'vector': literal, 'ground_truth': ground_truth})
    return {'two_hop': {'actor': 'bench_alice', 'kb': data['kb1'], 'version': data['v2'], 'seed': data['seed_entity']},
            'fts': fts_queries, 'vector': vector_queries}


def execute_two_hop(db, params):
    return db.execute(TWO_HOP_SQL, (params['actor'], params['kb'], params['version'], params['seed'])).fetchall()


def execute_fts(db, actor, kb, version, token):
    return db.execute(FTS_SQL, (actor, token, kb, version)).fetchall()


def execute_vector(db, actor, kb, version, literal):
    return db.execute(VECTOR_SQL, (literal, actor, kb, version, literal)).fetchall()


def run_benchmarks(store: Store, data: dict, queries: dict, iterations: int, threads: int, top_k: int = 10) -> dict:
    kb1, v2 = data['kb1'], data['v2']
    actor = 'bench_alice'
    two_hop_params = queries['two_hop']
    fts_queries = queries['fts']
    vector_queries = queries['vector']
    results: dict = {'queries': {
        'two_hop_sql': ' '.join(TWO_HOP_SQL.split()),
        'fts_sql': ' '.join(FTS_SQL.split()),
        'vector_sql': ' '.join(VECTOR_SQL.split()),
        'iterations': iterations,
        'threads': threads,
        'top_k': top_k,
    }}

    # 权限与过滤正确性检查（不进入延迟统计）。
    with store.connect() as db:
        db.commit()
        db.autocommit = True
        authorized_rows = execute_two_hop(db, two_hop_params)
        bob_rows = db.execute(
            TWO_HOP_SQL, ('bench_bob', kb1, v2, data['seed_entity'])
        ).fetchall()
        wrong_release_rows = db.execute(
            TWO_HOP_SQL, ('bench_alice', kb1, data['v1'], data['seed_entity'])
        ).fetchall()
        fts_first = execute_fts(db, actor, kb1, v2, fts_queries[0]['token'])
        vector_first = execute_vector(db, actor, kb1, v2, vector_queries[0]['vector'])
        results['filter_checks'] = {
            'two_hop_authorized_rows': len(authorized_rows),
            'two_hop_other_actor_rows': len(bob_rows),
            'two_hop_other_release_rows': len(wrong_release_rows),
            'fts_returned_ids_all_authorized': all(
                row['id'] in set(data['authorized_chunks']) for row in fts_first
            ),
            'vector_returned_ids_all_authorized': all(
                row['id'] in set(data['authorized_chunks']) for row in vector_first
            ),
        }

    def single_thread_latencies():
        out = {}
        with store.connect() as db:
            db.commit()
            db.autocommit = True
            for _ in range(5):
                execute_two_hop(db, two_hop_params)
                execute_fts(db, actor, kb1, v2, fts_queries[0]['token'])
                execute_vector(db, actor, kb1, v2, vector_queries[0]['vector'])
            two_lat = []
            for index in range(iterations):
                start = time.perf_counter_ns()
                rows = execute_two_hop(db, two_hop_params)
                two_lat.append((time.perf_counter_ns() - start) / 1e6)
            fts_lat = []
            fts_hits = []
            for index in range(iterations):
                query = fts_queries[index % len(fts_queries)]
                start = time.perf_counter_ns()
                rows = execute_fts(db, actor, kb1, v2, query['token'])
                fts_lat.append((time.perf_counter_ns() - start) / 1e6)
                returned = {row['id'] for row in rows}
                relevant = set(query['relevant'])
                fts_hits.append(len(returned & relevant) / len(relevant))
            vector_lat = []
            vector_hits = []
            for index in range(iterations):
                query = vector_queries[index % len(vector_queries)]
                start = time.perf_counter_ns()
                rows = execute_vector(db, actor, kb1, v2, query['vector'])
                vector_lat.append((time.perf_counter_ns() - start) / 1e6)
                returned = [row['id'] for row in rows]
                truth = set(query['ground_truth'])
                vector_hits.append(len(set(returned[:top_k]) & truth) / len(truth))
            out['two_hop'] = {
                'latency': summarize(two_lat),
                'rows': len(authorized_rows),
                'recall_at_10': None,
            }
            out['fts'] = {
                'latency': summarize(fts_lat),
                'recall_at_10': round(statistics.fmean(fts_hits), 4) if fts_hits else 0.0,
            }
            out['vector'] = {
                'latency': summarize(vector_lat),
                'recall_at_10': round(statistics.fmean(vector_hits), 4) if vector_hits else 0.0,
            }
        return out

    results['single_thread'] = single_thread_latencies()

    local = threading.local()
    connections: list = []
    lock = threading.Lock()

    def get_connection():
        conn = getattr(local, 'conn', None)
        if conn is None:
            conn = store.connect()
            conn.commit()
            conn.autocommit = True
            local.conn = conn
            with lock:
                connections.append(conn)
        return conn

    def concurrent_task(kind: str, index: int):
        conn = get_connection()
        if kind == 'two_hop':
            start = time.perf_counter_ns()
            rows = execute_two_hop(conn, two_hop_params)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            return kind, elapsed, None
        if kind == 'fts':
            query = fts_queries[index % len(fts_queries)]
            start = time.perf_counter_ns()
            rows = execute_fts(conn, actor, kb1, v2, query['token'])
            elapsed = (time.perf_counter_ns() - start) / 1e6
            returned = {row['id'] for row in rows}
            return kind, elapsed, len(returned & set(query['relevant'])) / len(query['relevant'])
        query = vector_queries[index % len(vector_queries)]
        start = time.perf_counter_ns()
        rows = execute_vector(conn, actor, kb1, v2, query['vector'])
        elapsed = (time.perf_counter_ns() - start) / 1e6
        returned = [row['id'] for row in rows]
        return kind, elapsed, len(set(returned[:top_k]) & set(query['ground_truth'])) / len(query['ground_truth'])

    def concurrent_scenario():
        out = {}
        for kind in ('two_hop', 'fts', 'vector'):
            with ThreadPoolExecutor(max_workers=threads) as pool:
                values = list(pool.map(lambda idx, kind=kind: concurrent_task(kind, idx), range(iterations)))
            lat = [item[1] for item in values]
            recalls = [item[2] for item in values if item[2] is not None]
            entry = {'latency': summarize(lat)}
            if recalls:
                entry['recall_at_10'] = round(statistics.fmean(recalls), 4)
            out[kind] = entry
        return out

    try:
        results['concurrent'] = concurrent_scenario()
    finally:
        for conn in connections:
            try:
                conn.close()
            except Exception:
                pass
        if hasattr(local, 'conn'):
            local.conn = None

    # 可选 HNSW 实验：产品 schema 默认无向量索引，先测精确扫描，再临时建索引。
    hnsw_info = {'attempted': True, 'created': False}
    try:
        with store.connect() as db:
            db.execute(
                'create index if not exists bench_chunks_hnsw '
                'on chunks using hnsw (embedding vector_cosine_ops)'
            )
            db.execute('analyze chunks')
        hnsw_info['created'] = True
        with store.connect() as db:
            db.commit()
            db.autocommit = True
            db.execute('set hnsw.ef_search = 40')
            plan = db.execute(
                'explain (format json) ' + VECTOR_SQL,
                (vector_queries[0]['vector'], actor, kb1, v2, vector_queries[0]['vector']),
            ).fetchall()
            hnsw_info['plan'] = plan[0]['QUERY PLAN'] if plan else None
            hnsw_lat = []
            hnsw_hits = []
            returned_counts = []
            for index in range(iterations):
                query = vector_queries[index % len(vector_queries)]
                start = time.perf_counter_ns()
                rows = execute_vector(db, actor, kb1, v2, query['vector'])
                hnsw_lat.append((time.perf_counter_ns() - start) / 1e6)
                returned = [row['id'] for row in rows]
                returned_counts.append(len(returned))
                hnsw_hits.append(len(set(returned[:top_k]) & set(query['ground_truth'])) / len(query['ground_truth']))
        hnsw_info['latency'] = summarize(hnsw_lat)
        hnsw_info['recall_at_10'] = round(statistics.fmean(hnsw_hits), 4) if hnsw_hits else 0.0
        hnsw_info['returned_count'] = {
            'min': min(returned_counts) if returned_counts else 0,
            'max': max(returned_counts) if returned_counts else 0,
            'p50': percentile([float(x) for x in returned_counts], 50),
        }
    except Exception as exc:
        hnsw_info['error'] = f'{type(exc).__name__}: {exc}'
    results['vector_hnsw_experiment'] = hnsw_info
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='PostgreSQL/pgvector knowledge retrieval benchmark')
    parser.add_argument('--database-url', default=os.getenv('DATABASE_URL'))
    parser.add_argument('--entities', type=int, default=MIN_ENTITIES)
    parser.add_argument('--relations', type=int, default=MIN_RELATIONS)
    parser.add_argument('--chunks', type=int, default=MIN_CHUNKS)
    parser.add_argument('--dim', type=int, default=64)
    parser.add_argument('--iterations', type=int, default=60)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--seed', type=int, default=20261222)
    parser.add_argument('--json-out', default=None)
    parser.add_argument('--keep-schema', action='store_true')
    args = parser.parse_args(argv)
    if args.entities < MIN_ENTITIES or args.relations < MIN_RELATIONS or args.chunks < MIN_CHUNKS:
        parser.error(f'需要至少 {MIN_ENTITIES} entities, {MIN_RELATIONS} relations, {MIN_CHUNKS} chunks')
    if args.iterations < 1 or args.threads < 1:
        parser.error('iterations 与 threads 必须为正整数')

    started = time.time()
    server = None
    temp_root = None
    url = args.database_url
    if not url:
        import pgserver

        temp_root = ROOT / '.runtime' / ('bench_' + uuid4().hex)
        temp_root.parent.mkdir(parents=True, exist_ok=True)
        server = pgserver.get_server(temp_root, cleanup_mode='delete')
        url = server.get_uri()
    schema = 'bench_' + uuid4().hex[:10]
    object_root = ROOT / '.runtime' / ('bench_objects_' + uuid4().hex)
    store = Store(url, root=object_root, schema=schema)
    report: dict = {
        'command': ' '.join([sys.executable, *sys.argv]),
        'started_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(started)),
        'schema': schema,
        'database_url_source': 'argument/env' if args.database_url else 'temporary pgserver',
        'machine': machine_info(),
    }
    try:
        with store.connect() as db:
            report['database'] = db_versions(db)
        build_started = time.perf_counter()
        data = build_dataset(store, args.entities, args.relations, args.chunks, args.dim, args.seed)
        report['setup_seconds'] = round(time.perf_counter() - build_started, 3)
        report['data_distribution'] = data['distribution']
        queries = make_queries(data)
        report['results'] = run_benchmarks(store, data, queries, args.iterations, args.threads)
        report['elapsed_seconds'] = round(time.time() - started, 3)
    finally:
        if not args.keep_schema:
            try:
                import psycopg

                with psycopg.connect(url, autocommit=True) as db:
                    db.execute(sql.SQL('drop schema if exists {} cascade').format(sql.Identifier(schema)))
            except Exception as exc:
                report.setdefault('cleanup_errors', []).append(f'{type(exc).__name__}: {exc}')
        if server is not None:
            try:
                server.cleanup()
            except Exception as exc:
                report.setdefault('cleanup_errors', []).append(f'{type(exc).__name__}: {exc}')
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.json_out:
        Path(args.json_out).write_text(text + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
