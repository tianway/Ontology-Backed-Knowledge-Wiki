# POC 阶段审计报告

> 语料清单基准时间：`2026-12-17T11:12:39Z`（以当前工作区 `data/manifests/imports.json`、`data/sources/` 及 `data/wiki/` 实际文件核验为准；自动化测试与校验结果以主审独立复测确认为准）

## 1. 审计结论概览

当前阶段已完成 86 份官方原件导入解析、前序审计发现的 **6 项缺陷修复及回归测试补齐**、全量自动化测试与前端构建验证，以及临时 Git 仓库下的真实图/向量存储重建验证。**但需明确保留以下真实边界**：

- 自动化测试全部基于 `FakeLLM`、`HashingEmbedder`、`local_hash`、内存后端等离线替身运行，**未接入真实生成式 LLM 与真实语义嵌入模型**；
- **主工作区尚未发布可用索引**（`data/` 与应用代码仍未提交到主分支合并版本，`backend.cli status` 显示 `active_index: {}`、`sync.status: "uninitialized"`）；
- 评测集仍为 40 道待审核占位草稿（`0` 批准、`0` 预期证据），**正式评测尚未执行**；
- **不得据此声称真实法律问答质量已通过验证**。本项目当前尚未达到最终验收或正式评测结论发布条件，需完成主工作区索引发布、真实模型/嵌入配置及人工审核评测后再行终验。

## 2. 数据语料与导入清单验证

基于当前工作区 `data/manifests/imports.json`（`updated_at: 2026-12-17T11:12:39Z`）、`data/sources/` 与 `data/wiki/` 实际核验结果如下：

| 核验维度 | 已验证数据 |
| --- | --- |
| 原件与任务规模 | 86 份官方原件，86 个 `parsed` 任务 |
| 层级分布 | 国家级 42 份，陕西省 44 份 |
| 文档类型 | `administrative_regulation` 20、`law` 17、`regulation` 17、`local_regulation` 14、`administrative_normative_document` 13、`judicial_interpretation` 5 |
| 文件格式 | DOCX 80 份，PDF 6 份 |
| 解析体量 | 4,618 个 chunks（`imports.json` 与 `chunks.json` 汇总一致），4,063 条 provisions（`provisions.json` 汇总） |
| 效力状态分布 | `effective` 66，`unknown` 12，`amended` 5，`repealed` 3 |
| 来源域名分布 | `flk.npc.gov.cn` 53 份，`www.shaanxi.gov.cn` 33 份 |
| 完整性与 Wiki 校验 | 原件重新下载哈希均一致；`PYTHONPATH=src python -m backend.cli validate` 返回 `ok: true`, `page_count: 86`, `issues: []` |
| 语料覆盖边界 | 未见 `data/catalog/`、跨源概念/程序页与独立办事指南 |

## 3. 索引重建、自动化测试与构建状态

### 3.1 临时仓库真实存储重建与主工作区状态

- 临时 Git 仓库真实存储重建：主审在临时 Git 仓库中使用真实 `real-ladybug 0.15.3` 与 `LanceDB 0.42.1` 执行索引重建，耗时 **134.9 秒**。
- 主工作区状态：`PYTHONPATH=src python -m backend.cli doctor` 返回 `ok: true`（含 3 项预期配置告警：`local_hash` 离线嵌入、未配置 `OKW_LLM_BASE_URL`/`OKW_LLM_MODEL`、主工作区未发布索引）；`backend.cli status` 显示 `active_index: {}`、`sync.status: "uninitialized"`。

### 3.2 自动化测试、校验与前端构建（主审独立运行确认）

| 检查项 | 执行命令 | 实测结果 |
| --- | --- | --- |
| 全量 Python 测试 | `python -m pytest -q --tb=short --timeout=300 --disable-warnings` | **273 passed, 36 warnings** |
| QA 测试集 | `pytest tests/qa` | **156 passed, 10 warnings** |
| 后端测试集 | `pytest tests/backend` | **117 passed, 30 warnings** |
| 前端单元测试 | `npm --prefix frontend test` | **28 passed**（`api.test.ts` 17，`App.test.tsx` 11） |
| 前端类型检查 | `npm --prefix frontend run typecheck` | **通过** |
| 前端生产构建 | `npm --prefix frontend run build` | **通过** |
| Wiki 结构与引用校验 | `PYTHONPATH=src python -m backend.cli validate` | **`ok: true`, `page_count: 86`, `issues: []`** |

> **测试边界说明**：上述测试全部使用离线替身（`FakeLLM`、`HashingEmbedder`、`local_hash` 等）验证代码逻辑、管线约束与回归修复，不能等同于真实大模型与真实语义检索环境下的法律问答准确率或可用性验证。

## 4. 已修复缺陷与回归覆盖（原 6 项已知缺陷）

前序审计确认的 6 项缺陷已在当前共享工作区完成修复，并补齐对应自动化回归测试：

1. **法条查询 tuple 解包与法规身份隔离**：修复 `src/qa/grounding.py` / `src/qa/retrieval.py` 中查询锚点（`build_query_anchor` / `evidence_matches_anchor`）的 tuple 解包处理，消除显式中文法规+条号查询触发的 `TypeError`；同时按 `source_ids` 与 `_source_identity` 隔离同名核心法规的不同版本及不同法规的相同条号，避免跨法规或跨版本误匹配（回归测试：`tests/qa/test_query_anchor_regressions.py`）。
2. **源快照发布前完整性核对**：在投影加载（`load_corpus`）与发布前核对原件哈希、分块偏移/覆盖及 `provision_number`、`location.provision_number`、`location.paragraph`/`paragraph_end`，拦截错标或篡改快照并抛出 `ProjectionFailure` 拒绝发布（回归测试：`tests/backend/test_source_snapshot_integrity.py`）。
3. **倒置有效日期拒绝与坏记录恢复**：在 `SourceMetadata`、`Validity` 及本地导入/上传/URL 入口校验并拒绝倒置或相等有效日期（`effective_from >= effective_to`，返回 HTTP `422` `ImportFailure`），不落盘也不污染后续导入；同时支持以相同原件（同 SHA-256）携带更正日期重新上传修复历史坏记录（回归测试：`tests/backend/test_effective_date_validation.py`）。
4. **同步状态与 active index 发布一致性**：修复状态持久化写入失败时的发布一致性，写入失败抛出 `SyncFailure` 并回滚 `active.json` 指针、保留上一可用索引（首次发布失败则不留脏指针），并标记失败状态与 `last_failed_target_revision` 支持重试（回归测试：`tests/backend/test_sync_state_publication_consistency.py`）。
5. **混合回答摘要不泄漏无依据 claim**：当回答同时包含有依据与无依据声明时，保留逐条声明的 `supported=False` / `evidence=[]` / `confidence="insufficient_evidence"` 标记并附带 `unsupported_claim` 提示，同时重写 `answer` 摘要使其仅保留有依据声明内容，输出 `status="answered_with_caveats"` 且 `validity_notice="insufficient_evidence"`（回归测试：`tests/qa/test_partial_answer_grounding.py`）。
6. **评分器反义摘录与位置匹配修复**：`match_expected_evidence` / `_excerpt_matches` / `_location_match` 拒绝反义摘录（如“应当”与“无需”）、纯条号标签、数字不符、不相交字符区间以及以极小偏移（如 `0..2`）替代 `paragraph` 的伪匹配，并正确归类 `citation_error` / `retrieval_miss`（回归测试：`tests/qa/test_expected_evidence_matching_regressions.py`）。

## 5. 当前限制与未完成项

### 5.1 运行环境、模型与发布限制

- **主工作区尚未发布索引**：真实存储重建目前仅在临时 Git 仓库及测试环境中完成；主工作区尚无已发布的 `data/indexes/`，且 `data/` 与源码尚未提交到主分支合并版本。
- **未配置真实生成 LLM**：当前未接入真实生成式大模型，未在真实生成条件下验证答案质量、引用忠实度与冲突/时效推理表现。
- **默认嵌入模型为 `local_hash`**：当前默认配置仍为离线确定性 `local_hash`，不具备真实语义检索能力。
- **离线替身仅验证管线与约束**：`FakeLLM`、`HashingEmbedder`、`local_hash` 等测试替身仅用于验证工程流水线与边界保护，不代表真实法律问答质量已通过。

### 5.2 语料与覆盖限制

- 当前语料仅包含上述 86 份官方原件（含行政法规 20、法律 17、规章/法规 `regulation` 17、地方性法规 14、行政规范性文件 13、司法解释 5），尚未建设 `data/catalog/`、跨源概念/程序页与独立办事指南，对应跨源概念导航与办事指引场景仍缺乏数据支撑。

### 5.3 评测集与正式评测限制

- `evaluation/questions.draft.json` / `.csv` 当前包含 **40 道待审核占位草稿**（其中 `is_cross_document: true` 30 道、单文档 10 道；分类分布：`cross_document` 10、`multi_hop` 8、`fictional_case` 8、`version_comparison` 6、`provision_lookup` 4、`concept` 4），全部为占位预期答案、**`expected_evidence` 为空**、**`review_status` 均为 `pending`（0 批准）**。
- **尚未运行正式评测**，不存在可发布的正式对比评测指标（`wiki_ssot` vs `vector_rag`）或真实法律问答质量达标结论。

## 6. 后续验收前待完成清单

在进入最终验收或发布真实问答结论前，仍需完成以下事项：

1. **主工作区提交与真实索引发布**：按 Git 规范提交经核验的代码与 `data/` 快照（注意排除 `.env`、`data/indexes/`、`data/tmp/`、`data/manifests/.imports.lock`、`data/sync/`），在主工作区执行 `rebuild`/`sync` 完成真实 `real-ladybug` + `LanceDB` 索引发布并核验 `backend.cli status`。
2. **真实生成模型与语义嵌入验证**：配置真实 OpenAI 兼容生成 LLM 与语义嵌入模型（替换 `local_hash`），端到端实测问答、引证、历史时效与冲突检测效果。
3. **语料结构补齐（按需）**：补充 `data/catalog/entities.yaml`、跨源概念/程序页与独立办事指南，验证概念页编译与图谱多跳检索。
4. **评测集人工审核与正式评测**：由人工审核人员补齐 40 道题目的真实 `expected_answer` 与 `expected_evidence` 并批准为 `approved`，随后运行 `qa.cli eval run`（`wiki_ssot` 与 `vector_rag` 对比）并记录实测指标。
