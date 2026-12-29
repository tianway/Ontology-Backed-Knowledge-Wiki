# 技术选型验证报告

本文记录数据库与检索方案的实测依据、适用范围及后续组件引入门槛。核心决策的背景见 [ADR 0001](adr/0001-postgres-source-of-truth.md)，系统架构见 [架构与运维](ARCHITECTURE.md)。

## 结论摘要

- **当前选型**：PostgreSQL 16+ 作为事务事实源，使用 pgvector 与全文 GIN 索引构建可重建的版本化检索视图；资料原件与构建产物保存在 S3 兼容对象存储；关系表优先实现有限深度图查询；API 与 Worker 共用 Python 领域模块并分进程运行。
- **实测结论**：在 10,000 实体、50,000 关系、10,000 chunk 的合成规模下，带权限与发布版本过滤的两跳关系查询、全文搜索与精确向量 topK 均在本机毫秒级完成；单线程 P95 分别为 0.710 ms、1.496 ms、1.837 ms，8 线程并发 P95 分别为 5.345 ms、8.236 ms、10.069 ms，明显低于目标线（图查询 P95 < 300 ms、含嵌入检索 P95 < 800 ms）。因此当前不因延迟原因引入 Neo4j、OpenSearch 或 Milvus。
- **适用范围**：上述数据仅代表本机临时 PostgreSQL、合成数据与所列命令，不能替代真实中文语料召回评测或生产容量评估。目标检索 Recall@10 ≥ 0.85 需在审核语料上另行验证。

## 实测环境与复现

数据来自 `.runtime/benchmark_result.json`（运行日期 2026-12-22）。

| 项目 | 实际值 |
| --- | --- |
| 操作系统 | Windows 10（10.0.19045），AMD64 |
| 处理器 | AMD64 Family 25 Model 33 Stepping 2，12 个逻辑 CPU |
| 内存 | 15.93 GB |
| Python / NumPy / psycopg | 3.12.5 / 2.5.5 / 3.3.10 |
| PostgreSQL | 16.2（x86_64-pc-mingw64，64 位） |
| pgvector | 0.6.2 |
| 数据库来源 | `pgserver` 启动的本地临时 PostgreSQL，随机 schema，测试后删除 schema 与临时数据目录 |
| 数据库参数 | `max_connections=100`，`shared_buffers=128MB`，`work_mem=4MB`（临时实例默认值） |

Docker Desktop Engine 当时未启动，Compose 容器集成未验证；对象层开发依赖已安装 moto/S3 API，真实 MinIO 部署与持久故障恢复尚未测量；无生产服务器指标。

在仓库根目录执行以下可复跑命令（使用项目虚拟环境时可将 `python` 换为 `.venv/Scripts/python.exe`）：

```bash
PYTHONPATH=src python scripts/benchmark.py \
  --entities 10000 --relations 50000 --chunks 10000 \
  --iterations 60 --threads 8 --seed 20261222 \
  --json-out .runtime/benchmark_result.json
```

本次运行：建库与灌数 `setup_seconds=4.248`，进程总耗时 `elapsed_seconds=10.098`；脚本每次生成随机 schema 与临时对象目录，本次 schema 为 `bench_c2f8f7bf59`。脚本默认启动临时 `pgserver` 与随机 schema，结束后清理；传入 `--database-url` 可对已有 PostgreSQL 运行，`--keep-schema` 可保留现场。

## 数据分布与过滤正确性

- 总计：10,000 实体、50,000 关系、10,000 chunk；随机种子 `20261222`；向量维度 64。
- KB A（`bench_kb_a`）：仅成员 `bench_alice`。旧版本 `rel_a_v1` 含 6,000 实体 / 30,000 关系 / 6,000 chunk（非激活，用于验证发布版本过滤）；激活版本 `rel_a_v2` 含 2,000 实体 / 10,000 关系 / 2,000 chunk。
- KB B（`bench_kb_b`）：仅成员 `bench_bob`，激活版本 `rel_b_v1`，含 2,000 实体 / 10,000 关系 / 2,000 chunk（用于验证跨库权限过滤）。
- 关系出度：min=5，P50=5，P95=5，max=5（每个实体固定 5 条出边）。
- chunk 文本长度抽样：min=105，P50=107，max=107 字符；文本为合成 token 与固定填充词，向量为 64 维归一化随机向量。
- 全文搜索：20 个主题，每个主题在 KB A 激活版本中有 12 条授权相关 chunk，另有 8 条同 token 但无权限或非激活版本的 chunk（KB A v1 4 条、KB B 4 条）；topK=10。
- 向量搜索：20 个查询，对授权 chunk 的向量加噪声生成，ground truth 为授权范围内余弦距离精确 top-10；topK=10。

| 过滤检查 | 结果 |
| --- | --- |
| 两跳查询，授权 actor + 激活发布版本 | 返回 25 行（固定种子实体可达结果） |
| 两跳查询，其他 actor（`bench_bob`）访问 KB A | 0 行 |
| 两跳查询，非激活发布版本（`rel_a_v1`） | 0 行 |
| 全文搜索返回 ID 全部属于授权集合 | true |
| 向量搜索返回 ID 全部属于授权集合 | true |

## 延迟与召回

每类 60 个样本，预热 5 轮，topK=10。

| 查询 | 模式 | P50 (ms) | P95 (ms) | mean (ms) | min / max (ms) | Recall@10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 两跳关系（权限 + 发布版本过滤） | 单线程 | 0.306 | 0.710 | 0.357 | 0.286 / 0.960 | 不适用（精确查询，按行数与过滤校验） |
| 全文搜索（`ts_rank_cd` + 过滤） | 单线程 | 1.178 | 1.496 | 1.238 | 1.137 / 2.382 | 0.8333 |
| 向量精确 topK（无 ANN 索引） | 单线程 | 1.516 | 1.837 | 1.569 | 1.463 / 2.406 | 1.0000 |
| 两跳关系 | 8 线程并发 | 1.258 | 5.345 | 1.609 | 0.419 / 5.485 | 不适用 |
| 全文搜索 | 8 线程并发 | 2.172 | 8.236 | 2.952 | 1.338 / 10.083 | 0.8333 |
| 向量精确 topK | 8 线程并发 | 2.765 | 10.069 | 3.630 | 1.828 / 11.329 | 1.0000 |

说明：

- 并发场景为每种查询单独用 8 个线程执行 60 次，线程内记录单次 SQL 耗时；不含混合查询并发、连接池排队与 API 层开销。
- 全文 Recall@10 为 0.8333 是 topK=10 的结构上限：每个主题有 12 条相关 chunk，10/12=0.8333，返回结果已命中全部可容纳的相关项，并非漏检。中文分词质量需真实语料与标注集评估。
- 两跳查询是确定性可达性查询，不计算 Recall@10，改为校验返回行数、授权过滤、发布版本过滤与跨库隔离。
- 向量精确扫描在 2,000 条授权 chunk 上计算，Recall@10=1.0 符合精确扫描预期；未启用 ANN 近似索引。

### HNSW 实验与限制

脚本尝试在 `chunks.embedding` 上创建 `hnsw (embedding vector_cosine_ops)` 索引，实测失败：

```text
InternalError_: column does not have dimensions
```

原因是 `schema.sql` 中 `embedding vector` 未声明固定维度，pgvector 0.6.2 无法直接为该无维度列建立 HNSW/IVFFlat 索引。因此本次没有 HNSW 延迟或召回数据，全部向量结果来自精确顺序扫描。若后续启用 ANN，需先确定固定嵌入维度（如 `vector(768)`）或使用带类型转换的表达式索引，并单独验证过滤条件下的召回与延迟。

其他限制：

- 所有数据为合成数据：英文/ASCII token 全文、64 维随机归一化向量、固定出度 5；不代表真实中文文档长度分布、真实嵌入模型、高节点度或深链图。
- 仅测试 2 跳且每跳固定 5 条出边；未测试长链、多跳、高扇出或全库扫描压力。
- 单机本地临时 PostgreSQL 默认 `shared_buffers=128MB`、`work_mem=4MB`；未测试冷缓存、持久化大数据量、并发写入、VACUUM/索引维护或故障恢复。
- 未测量 API/Worker、HTTP 序列化、对象存储（S3/MinIO）、OCR、嵌入模型调用与重排开销；这些可能显著高于纯 SQL 延迟。
- 未归档普通查询的 `EXPLAIN` 计划；未与 Neo4j/OpenSearch 做同条件对比。
- pgvector 版本为 0.6.2，更新版本在索引与距离计算上的表现可能不同；无生产环境或目标硬件指标。

## 动态本体、发布与旧版本服务验证

`tests/test_dynamic_integration.py` 使用同一套公开知识库 API 与 Worker/检索服务，在两套完全不同的动态本体上完成端到端验证：

- KB A：`record` / `collection` 类型，含 string、number（上下界）、enum、array 属性与 `contained_in`（many-one）关系。
- KB B：`entry` / `group` 类型，含 string、date、number、boolean 默认值、object 属性与 `belongs_to` / `has_entry` 互为反向的关系。
- 流程：上传资料并解析 → 候选人工确认（不自动写入图）→ Wiki 页面证据 → 发布并由 Worker 构建版本与索引 → 查询返回带版本、`source_id`、`chunk_id`、字符区间、引文、`original_verified` 的证据 → 经 `retrieval.resolve_evidence` 回查原件并校验 SHA-256 → 发布 v2 → 回滚 v1 → 再次切回 v2。
- 结果：两库证据与版本互不混入；跨库读写返回 `404`；旧版本服务旧资料与旧页面（`page_revision=1`），新版本内容在旧版本中返回 `insufficient_evidence`；回滚一个库不影响另一个库的激活版本；反向关系在确认时自动生成并通过本体校验。

## 后续组件的引入门槛

| 组件 | 当前是否引入 | 引入条件 |
| --- | --- | --- |
| Neo4j | 否 | 代表性用户图查询在关系表上超过 P95 目标，且需多跳、高扇出遍历；以同一冻结版本与权限数据做对照基准后再评估只读投影 |
| OpenSearch / Milvus | 否 | 审核中文测试集显示 PostgreSQL 召回或排序不达目标，且同条件基准证明独立服务在延迟、召回、成本与过滤正确性上有明确改善；还需解决发布快照、摘要校验、失败清理、回滚与漏召回验证 |
| MinerU | 否（可选 adapter） | 对复杂排版、双栏、表格与公式文档，以用户授权的代表性文档集比较结构化准确率、证据区间准确率、延迟、GPU/内存占用、失败率与单位成本；普通 PDF 路径保持轻量 |

任何独立投影都必须携带发布版本与构建摘要，并保持与 PostgreSQL 相同的事务边界与权限语义。

## 验证命令

```bash
# 动态本体、发布、证据、回滚与隔离集成测试
PYTHONPATH=src python -m pytest -q --tb=short tests/test_dynamic_integration.py -p no:cacheprovider

# 通用标题/段落/字符区间解析测试（TXT/Markdown/DOCX/PDF/OCR）
PYTHONPATH=src python -m pytest -q --tb=short tests/test_parsing.py -p no:cacheprovider

# 全量检查（含类型检查、前端测试与构建）
bash scripts/check.sh
```

## 相关文档

- [ADR 0001：PostgreSQL 作为事实源](adr/0001-postgres-source-of-truth.md)
- [架构与运维](ARCHITECTURE.md)
- [浏览器端到端测试](E2E_TESTING.md)
