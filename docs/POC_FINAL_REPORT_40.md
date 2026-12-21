# 本体驱动知识库 Wiki POC 最终报告（40 题完整评测版）

> 版本日期：2026-12-19  
> 报告语言：中文  
> 评测运行：run_id `7c83635ba0ec`（正式双方案评测，真实 Magpie + SiliconFlow 调用）  
> 报告范围：完整 40 题正式评测（40 approved，80 行结果）  
> 说明：本报告为**完整 40 题评测版**；另有一份 **20 题精选展示子集版**中文报告 `docs/POC_FINAL_REPORT.md`，用于汇报展示。完整评测结果暴露了当前检索召回与部分引用/推理问题，不能宣称已达到生产或法律问答质量验收标准。结果文件位于被 `.gitignore` 忽略的 `data/tmp/eval/formal_run_revised_low/`，未纳入版本控制。

## 一、项目结论摘要

本项目验证了“**本体驱动的知识 Wiki 作为单一事实来源（SSOT）**”这一技术路线：

1. **Wiki 是唯一事实来源**：91 份国家级及陕西省级官方来源经解析进入 Git 托管的 Markdown Wiki；图数据库和向量库都是可从 Wiki 与来源分块重建的派生投影。
2. **本体化结构**：编译形成 108 个 Wiki 页面（91 来源页 + 7 概念页 + 8 流程页 + 2 场景页），把“概念—流程—来源—条文”的关系显式组织起来。
3. **证据可追溯**：回答展示逐条结论、证据摘录、条号、效力状态、官方链接、Wiki 页面与检索通道，不确定性会显式提示。
4. **完整 40 题评测结果**：
   - Wiki 方案的 answered 为 12、answered_with_caveats 为 15、insufficient_evidence 为 12、conflict 为 1、error 为 0；
   - 向量 RAG 基线的 answered 为 10、answered_with_caveats 为 15、insufficient_evidence 为 15、error 为 0；
   - Wiki 在事实正确性、跨文档覆盖、证据支撑、引文位置、不确定性处理、程序覆盖和情境适配上均高于向量基线，但整体仍有较多 `retrieval_miss`。
5. **主要问题**：完整 40 题中 Wiki 侧有 28 道 `retrieval_miss`（其中大部分是部分覆盖而非完全未命中），需要下一步重点优化检索预算、子问拆解、通道路由与版本保留策略。

## 二、系统架构

```text
官方来源（91 份：国家级 47、陕西省级 44）
        │  解析 / 分块 / 条文抽取 / 效力元数据
        ▼
Git 托管的 Markdown Wiki（唯一事实来源）
  ├─ 91 个来源页
  ├─ 7 个概念页
  ├─ 8 个流程页
  ├─ 2 个场景页
  └─ 本体校验（ontology_version 0.1.0）
        │
        ├──► LadybugDB 图投影（Concept / Procedure / Scenario 等节点与关系）
        └──► LanceDB 向量投影（source chunks + Wiki 证据）
                         │
                         ▼
Wiki-as-SSOT 问答：
  查询规划 → 概念页 / 图谱 / 混合检索（可 rerank）→ 证据选择 → 受证据约束生成 → 逐条引用
                         │
                         ▼
Vector RAG 基线对照：
  原始来源 800/100 分块 → 纯向量检索（不 rerank）→ 相同生成提示词

更新闭环：
  导入白名单来源 → 编译 Wiki → 校验 → 分支/PR 编辑 → 合并到主分支后 sync/rebuild → 新活动索引
  （失败保留旧活动索引；发布前校验来源快照与 chunk 条号/段号一致性）
```

## 三、当前底座与配置

| 项目 | 当前值 |
| --- | --- |
| 官方来源 | 91 份（国家级 47、陕西省级 44；DOCX 80、PDF 9、TXT 2） |
| 原文 chunks / provisions | 5,016 个 source chunks / 4,414 条 provisions |
| Wiki 页面 | 108 页（91 source + 7 concept + 8 procedure + 2 scenario） |
| 活动索引 | `idx-20261219-082148-64bacbb`（revision `64bacbb`） |
| 图/向量引擎 | real-ladybug 0.15.3 / LanceDB 0.42.1 |
| 嵌入模型 | SiliconFlow `BAAI/bge-m3`，1024 维 |
| 重排模型 | SiliconFlow `BAAI/bge-reranker-v2-m3`（仅 Wiki hybrid 阶段启用，fail_closed） |
| 问答生成模型 | Magpie 本机服务上的 `apikl-ai/deepseek-v4.1-flash-1214` |
| 生成参数 | temperature=0.0，max_tokens=8192，reasoning effort=low（正式评测默认） |
| 前端 | React 19 + TypeScript + Vite；问答页、知识 Wiki 浏览/编辑、导入与同步 |

## 四、评测设计

### 4.1 评测题库

- 40 道公安机关工作场景中文题，全部 `approved`；
- 126 条预期证据，27 道按至少两个不同 `source_id` 计算的多来源题；
- 类别分布：provision_lookup 11、concept 1、version_comparison 4、cross_document 8、multi_hop 8、fictional_case 8；
- 本轮按当前资料现状改写了 15 道过绕题面，保留版本对比、历史查询、效力未知、证据不足和高难多跳题，以维持区分度；
- metadata 增加 `scenario_route`（37 个场景路线标签）、`difficulty`（基础 16 / 进阶 19 / 挑战 5）与 `expected_expectation`（可答 32、版本对比可答 4、历史版本可答 1、可答但须标注效力未知 2、证据不足/应拒答边界 1）；
- 用户已复核确认，`reviewer=human-review-confirmed`，`reviewed_at=2026-12-19T12:35:25Z`；评测时数据集 sha256 为 `ece939e4fa9d8eb0d3ded26c354faae9bc890a8c9cafdfa5f4ef67f6deb0a74a`。

### 4.2 评分维度

| 维度 | 含义 |
| --- | --- |
| factual_correctness | 事实正确性（确定性词面匹配评分，不是语义蕴含或法律专业评分） |
| cross_document_coverage | 跨文档覆盖 |
| evidence_support | 结论与实质证据的支撑关系 |
| citation_location | 引用是否带位置/溯源信息 |
| uncertainty_handling | 效力未知、证据不足、冲突等不确定性处理 |
| procedure_coverage | 仅虚构案例题：程序要求覆盖 |
| scenario_fit | 仅虚构案例题：场景适配度 |

错误分类包括：`none`、`retrieval_miss`、`citation_error`、`reasoning_error`、`uncertainty_error`、`model_error` 等。`retrieval_miss` 的口径较严格：预期证据中任意一条未被检索证据覆盖，即记为 `retrieval_miss`，且优先于引用与推理错误统计。

### 4.3 运行环境与配置

- 运行时间：2026-12-19 12:39:05Z 至 13:08:24Z（约 29.3 分钟）；
- 结果行数：80 行（40 题 × 2 方案）；
- 两方案使用同一数据集、同一活动索引、同一生成模型与温度、同一评分器；
- 正式评测生成命令显式/默认使用 `--reasoning-effort low`；
- 报告产物：`evaluation_report.json`、`run_config.json`、`per_question_results.csv`。

## 五、完整 40 题评测结果

### 5.1 方案汇总

| 指标 | Wiki-as-SSOT | 向量 RAG 基线 |
| --- | --- | --- |
| question_count | 40 | 40 |
| answered | 12 | 10 |
| answered_with_caveats | 15 | 15 |
| insufficient_evidence | 12 | 15 |
| conflict | 1 | 0 |
| error | 0 | 0 |
| retrieval_miss | 28 | 33 |
| reasoning_error | 3 | 2 |
| citation_error | 2 | 3 |
| uncertainty_error | 1 | 0 |
| none（无错误） | 6 | 2 |
| factual_correctness | **0.4250** | 0.4053 |
| cross_document_coverage | **0.6021** | 0.5312 |
| evidence_support | **0.8985** | 0.8902 |
| citation_location | **0.5692** | 0.4126 |
| uncertainty_handling | **0.6813** | 0.6312 |
| procedure_coverage（8 道案例题） | **1.0000** | 0.8958 |
| scenario_fit（8 道案例题） | **0.6331** | 0.5589 |
| 平均单题耗时 | 21.94s | 21.94s |

### 5.2 按类别的事实正确性

| 类别 | 题数 | Wiki 事实正确性 | 向量事实正确性 |
| --- | --- | --- | --- |
| provision_lookup | 11 | **0.538** | 0.497 |
| concept | 1 | 0.225 | **0.275** |
| version_comparison | 4 | 0.213 | **0.354** |
| cross_document | 8 | **0.484** | 0.447 |
| multi_hop | 8 | **0.460** | 0.412 |
| fictional_case | 8 | **0.306** | 0.274 |

Wiki 在 provision_lookup、cross_document、multi_hop、fictional_case 上领先；`version_comparison` 和唯一的 `concept` 题表现偏弱。

### 5.3 与上一次正式评测的对比

上一次正式评测 run_id 为 `8b2f34257653`，运行于重建跨来源页面之前的索引（91 页）且 `max_tokens=4096`。本轮 run_id `7c83635ba0ec` 运行于当前 108 页索引，`max_tokens=8192`，题面也经过修订，因此不是严格同条件对比，但可观察到以下变化：

| Wiki-as-SSOT 指标 | 上次（8b2f34257653） | 本次（7c83635ba0ec） |
| --- | --- | --- |
| answered | 3 | **12** |
| answered_with_caveats | 16 | 15 |
| insufficient_evidence | 17 | **12** |
| error | 4 | **0** |
| factual_correctness | 0.3624 | **0.4250** |
| cross_document_coverage | 0.4688 | **0.6021** |
| citation_location | 0.3046 | **0.5692** |
| uncertainty_handling | 0.5188 | **0.6813** |
| procedure_coverage | 0.8542 | **1.0000** |
| scenario_fit | 0.6089 | **0.6331** |

> 注意：`evidence_support` 的统计口径在评测后做过调整（由旧口径改为按实质证据引用计算），因此上次的 0.2866 与本轮的 0.8985 不能直接比较为提升幅度。

向量基线也因提示词、检索与评分口径改进而明显变化：answered 8→10，error 7→0，跨文档覆盖 0.3375→0.5312，引文位置 0.1000→0.4126，程序覆盖 0.3542→0.8958。因此，判定技术路线优势应优先看**同一轮评测内 Wiki 与向量基线的横向对比**。

### 5.4 本次没有模型截断错误

本轮两方案均无 `model_error`/`finish_reason=length` 截断错误；Wiki 的 34 条错误全部为 `retrieval_miss`（28）、`reasoning_error`（3）、`citation_error`（2）、`uncertainty_error`（1），向量基线的 38 条错误为 `retrieval_miss`（33）、`citation_error`（3）、`reasoning_error`（2）。

## 六、`retrieval_miss` 专项分析

### 6.1 分布

Wiki 侧 28 道 `retrieval_miss` 的预期证据覆盖情况：

| 覆盖条数 | 题数 |
| --- | --- |
| 0 条 | 2 |
| 1 条 | 13 |
| 2 条 | 9 |
| 3 条 | 4 |

按预期证据总数看：预期 4 条的有 11 题、3 条的有 7 题、2 条的有 5 题、5 条的有 4 题、7 条的有 1 题。向量基线 33 道 `retrieval_miss` 中，0 覆盖 10 题、1 覆盖 8 题、2 覆盖 13 题、3 覆盖 2 题。

### 6.2 主要原因

1. **判定口径为全有或全无**：预期证据缺任意一条即判 `retrieval_miss`，多数实际是部分覆盖。
2. **预期证据数量多**：40 题共 126 条预期证据，平均 3.15 条/题；当前 `top_k=8`，且跨通道存在同一法条的重复证据，预算偏紧。
3. **路由偏混合检索**：本轮 Wiki 查询中 26/40 只走 `hybrid`，仅 8 道触发 `concept_pages + graph + hybrid`、6 道触发 `graph + hybrid`；多数多跳/跨文件题未充分使用概念页与图谱。
4. **严格匹配与版本过滤**：`match_expected_evidence` 要求来源、条号/位置、摘录等能对上；本次 Wiki 侧共过滤 58 条“查询日期当日不具效力”的旧版/已修改片段，对版本对比题（旧版 + 现行版）容易造成旧版证据缺失。
5. **题面与预期证据不完全对齐**：部分辅助规则（如“期限按工作日计算”）未在题面中显式提问，模型回答可能不引用，但仍按预期证据全量考核。
6. **严格分类优先级**：`retrieval_miss` 在 `citation_error`、`reasoning_error` 之前判定，因此一些“已答出主要结论但引用不全”的题也先被归入 `retrieval_miss`。

## 七、局限性、风险与未完成项

1. **完整 40 题尚未达到质量验收**：Wiki 侧仍有 12 道 `insufficient_evidence`、1 道 `conflict`、28 道 `retrieval_miss`；本报告不能作为“系统已通过法律问答质量验收”的依据。
2. **确定性评分限制**：评分是词面匹配，不是语义蕴含或法律专业实质审核；分数只能作为工程迭代指标。
3. **本轮评测耗时约 29.3 分钟**：虽然已使用 `reasoning effort=low`，但本次 `max_tokens=8192` 且回答更完整、无截断，题面也有修订，耗时略高于上次约 26 分钟；后续需通过只检索评测、并行化或缓存进一步提速。
4. **20 题展示子集的选择性**：`docs/POC_FINAL_REPORT.md` 的 20 题精选展示子集全部落在 answered/answered_with_caveats，仅用于展示；不应替代本报告的完整 40 题结果。
5. **尚未接入真实登录/认证**：当前本地 POC 没有真实登录系统或认证中间件；岗位选择只调整回答组织与措辞，不用于权限控制。
6. **报告文件未提交**：`data/tmp/eval/formal_run_revised_low/` 位于 `.gitignore` 忽略目录；正式发布前需确认报告归档方式。

## 八、下一步建议

1. **优先解决检索召回**：
   - 将 `retrieval_miss` 拆分为完全未命中与部分覆盖，增加检索覆盖率指标；
   - 对 cross_document / multi_hop / fictional_case / version_comparison 提高检索预算（12–16），按 `(source_id, provision_number)` 跨通道去重；
   - 强制补充 `concept_pages + graph` 通道，并放宽概念页匹配与 `concept_top_k`；
   - 版本对比题显式召回旧版与现行版证据，避免旧版被效力过滤；
   - 对多子问题做子问切分与按子问覆盖检索，按组 rerank 保留每组证据。
2. **完善评测流程**：
   - 增加只检索评测命令，快速验证检索改动；
   - 先做检索回归，再跑完整生成评测；
   - 保持完整 40 题结果与 20 题展示子集结果双轨可审计。
3. **产品化后续**：
   - 接入宿主登录/认证与权限体系；
   - 继续扩展概念/流程/场景页覆盖；
   - 针对 version_comparison 与 fictional_case 的薄弱项专项优化。

## 附录 A：40 题类别与场景覆盖

- 类别：provision_lookup 11、concept 1、version_comparison 4、cross_document 8、multi_hop 8、fictional_case 8；
- 场景路线覆盖：行政许可申请与受理、行政许可听证、行政处罚告知与听证、行政处罚追究期限、行政复议申请期限与前置、行政诉讼举证、政府信息公开、行政强制查封扣押、重大行政决策、行政执法监督、涉企保证金与中小企业款项支付、政务数据共享与数据安全、道路交通执法、消费者权益保护等；
- 区分度设计：保留历史查询（eval-012）、版本对比（eval-013～016）、效力未知（eval-033、eval-035）、证据不足/应拒答边界（eval-040）及挑战级多跳题（eval-021、025、028、029、039）。

## 附录 B：运行环境与复现命令

```powershell
cd C:\Users\Administrator\.t3\projects\ontology-backed-knowledge-wiki
$env:PYTHONPATH = "src"

# 环境与索引状态
python -m backend.cli doctor
python -m backend.cli status
python -m backend.cli validate

# 启动后端与前端
python -m backend.cli serve --host 127.0.0.1 --port 8000
npm --prefix frontend run dev

# 校验评测题
python -m qa.cli eval validate --dataset evaluation/questions.approved.json

# 正式双方案评测（默认 reasoning effort=low）
python -m qa.cli eval run --dataset evaluation/questions.approved.json `
  --output data/tmp/eval/formal_run_revised_low `
  --approaches wiki_ssot,vector_rag `
  --today 2026-12-19 `
  --reasoning-effort low
```

## 附录 C：报告文件

- `data/tmp/eval/formal_run_revised_low/evaluation_report.json`
- `data/tmp/eval/formal_run_revised_low/run_config.json`
- `data/tmp/eval/formal_run_revised_low/per_question_results.csv`
- 20 题展示版报告：`docs/POC_FINAL_REPORT.md`
- 演示流程：`docs/DEMO_FLOW.md`
- 历史审计报告：`docs/POC_REPORT.md`
- 评测格式说明：`docs/EVALUATION_FORMAT.md`
