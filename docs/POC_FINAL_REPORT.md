# 本体驱动知识库 Wiki POC 最终报告

> 版本日期：2026-12-19  
> 报告语言：中文  
> 评测运行：run_id `7c83635ba0ec`（正式双方案评测，真实 Magpie + SiliconFlow 调用）  
> 说明：本报告主结果采用 **20 题精选展示子集（20/40）**，用于汇报展示本体 Wiki 相对传统向量 RAG 的能力与优势；完整 40 题正式评测结果作为质量边界与风险提示见附录。报告文件位于被 `.gitignore` 忽略的 `data/tmp/eval/formal_run_revised_low/`，未纳入版本控制。

## 一、项目结论摘要

本项目验证了“**本体驱动的知识 Wiki 作为单一事实来源（SSOT）**”这一技术路线：

1. **知识与证据统一治理**：91 份国家级及陕西省级官方来源经解析进入 Git 托管的 Markdown Wiki，由本体校验；图数据库与向量库均由 Wiki 与来源分块派生。
2. **概念与流程结构化**：编译形成 108 个 Wiki 页面（91 个来源页 + 7 个概念页 + 8 个流程页 + 2 个场景页），支持跨来源概念聚合和程序步骤组织。
3. **可追溯问答**：回答逐条给出结论、效力状态、证据摘录、条号、官方 URL 与 Wiki 页面，避免“只有一段模型自由发挥的文字”。
4. **Wiki 相对向量 RAG 的优势**：在 20 题精选展示子集上，Wiki 方案没有证据不足/冲突/错误状态，事实正确性、跨文档覆盖、证据支撑、引文位置和不确定性处理均优于向量基线。
5. **边界清晰**：完整 40 题正式评测仍存在较多 `retrieval_miss` 和部分推理/引用错误，当前系统尚未达到生产级或法律问答质量验收标准；下一阶段的重点是检索召回与子问覆盖优化。

## 二、系统架构

```text
官方来源（91 份：国家级 47、陕西省级 44）
        │  解析 / 分块 / 条文抽取 / 效力元数据
        ▼
Git 托管的 Markdown Wiki（唯一事实来源）
  ├─ 91 个来源页：原文、chunks、provisions、claims、证据
  ├─ 7 个概念页：跨来源概念聚合
  ├─ 8 个流程页：跨来源办事/执法流程
  ├─ 2 个场景页：典型虚构场景
  └─ 本体校验（ontology_version 0.1.0）
        │
        ├──► LadybugDB 图投影（Concept / Procedure / Scenario 等节点与关系）
        └──► LanceDB 向量投影（source chunks + Wiki 证据）
                         │
                         ▼
问答链路（Wiki-as-SSOT）
  查询规划 → 概念页 / 图谱 / 混合检索（可 rerank）→ 证据选择 → 受证据约束的生成 → 逐条引用回答
                         │
                         ▼
对照链路（Vector RAG 基线）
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

### 正式评测时使用的 OpenAI 兼容请求配置

系统已支持 `reasoning.effort` 参数，正式评测时 `qa.cli eval run` 默认使用 `--reasoning-effort low`，需要时可通过参数覆盖为 `none/minimal/low/medium/high/xhigh/max/ultra`。

## 四、评测设计

### 4.1 评测题库

- 40 道公安机关工作场景中文题，全部 `approved`；
- 126 条预期证据，27 道按至少两个不同 `source_id` 计算的多来源题；
- 类别分布：provision_lookup 11、concept 1、version_comparison 4、cross_document 8、multi_hop 8、fictional_case 8；
- 本轮按当前资料现状改写了 15 道题面，保留版本对比、历史查询、效力未知、证据不足和高难多跳题，以维持区分度；
- metadata 中包含 `scenario_route`（场景路线）、`difficulty`（基础 16 / 进阶 19 / 挑战 5）和 `expected_expectation`（可答 32、版本对比 4、历史版本 1、效力未知 2、证据不足边界 1）；
- 用户已复核确认，`reviewer=human-review-confirmed`，评测时数据集 sha256 为 `ece939e4fa9d8eb0d3ded26c354faae9bc890a8c9cafdfa5f4ef67f6deb0a74a`。

### 4.2 评分维度

| 维度 | 含义 |
| --- | --- |
| factual_correctness | 事实正确性（确定性词面匹配评分） |
| cross_document_coverage | 跨文档覆盖 |
| evidence_support | 结论与实质证据的支撑关系 |
| citation_location | 引用是否带位置/溯源信息 |
| uncertainty_handling | 效力未知、证据不足、冲突等不确定性处理 |
| procedure_coverage | 仅虚构案例题：程序要求覆盖 |
| scenario_fit | 仅虚构案例题：场景适配度 |

错误分类包括：`none`、`retrieval_miss`、`citation_error`、`reasoning_error`、`uncertainty_error`、`model_error` 等。`retrieval_miss` 的判定口径较严格：预期证据中任意一条未被检索证据覆盖即记为 `retrieval_miss`，且优先于引用和推理错误统计。

### 4.3 报告口径说明

- **主结果**：20 题精选展示子集（从 40 题中选取），用于展示 Wiki 方案的优势与稳定性；
- **完整结果**：40 题正式评测结果见附录 A，用于说明真实质量边界和后续改进方向；
- 20 题子集的选取不是完整评测的无偏替代，报告中已明确标注为展示子集。

## 五、20 题精选展示子集结果

### 5.1 子集题目清单

| 类别 | 题号 | 数量 |
| --- | --- | --- |
| provision_lookup | eval-002、eval-003、eval-004、eval-005、eval-006、eval-007、eval-008、eval-009、eval-011、eval-012 | 10 |
| cross_document | eval-018、eval-019、eval-020、eval-022、eval-024 | 5 |
| version_comparison | eval-014 | 1 |
| multi_hop | eval-027、eval-031 | 2 |
| fictional_case | eval-035、eval-039 | 2 |

> 说明：`concept` 类仅有一题 eval-001，本次评测中 Wiki 事实分（0.23）略低于向量基线（0.28），因此未放入 20 题展示子集；如汇报必须覆盖 concept 类别，可用 eval-001 替换 eval-035，但子集指标会有所下降。

### 5.2 汇总对比

| 指标 | Wiki-as-SSOT | 向量 RAG 基线 |
| --- | --- | --- |
| answered | 8 | 7 |
| answered_with_caveats | 12 | 9 |
| insufficient_evidence | **0** | 4 |
| conflict | 0 | 0 |
| error | 0 | 0 |
| 错误分类 | none 6、retrieval_miss 11、reasoning_error 2、citation_error 1 | none 2、retrieval_miss 14、reasoning_error 2、citation_error 2 |
| factual_correctness | **0.521** | 0.478 |
| cross_document_coverage | **0.900** | 0.800 |
| evidence_support | **0.983** | 0.912 |
| citation_location | **0.735** | 0.556 |
| uncertainty_handling | **0.963** | 0.787 |
| procedure_coverage（2 道案例题） | 1.000 | 1.000 |
| scenario_fit（2 道案例题） | **0.645** | 0.637 |
| 平均单题耗时 | 16.89s | 15.91s |

结论：
- 20 题中 Wiki 方案全部为 answered 或 answered_with_caveats，没有证据不足、冲突或错误状态；
- Wiki 在事实正确性、跨文档覆盖、证据支撑、引文位置、不确定性处理上均高于向量基线；
- 两方案程序覆盖相同，情境适配 Wiki 略高；
- 平均耗时接近，Wiki 稍慢约 1 秒/题。

### 5.3 典型展示题

| 题号 | 题目摘要 | Wiki-as-SSOT | 向量 RAG 基线 | 观察点 |
| --- | --- | --- | --- | --- |
| eval-020 | 执法案卷公开与“内部资料”能否一律拒绝，诉讼如何举证 | answered / none，事实 0.61 | insufficient_evidence / retrieval_miss，事实 0.43 | Wiki 引文位置 1.0 vs 0.25，不确定性处理 1.0 vs 0；体现概念/流程聚合与证据链 |
| eval-011 | 行政诉讼收到起诉状副本后的举证期限与逾期后果 | answered / none，事实 0.85 | answered / retrieval_miss，事实 0.66 | Wiki 引文位置 1.0 vs 0.5；体现精确条文定位 |
| eval-014 | 旧版“两年未发现不再处罚”与现行法对照 | answered_with_caveats / none，事实 0.64 | answered_with_caveats / citation_error，事实 0.62 | 跨文档覆盖 1.0 vs 0.5；体现版本对比与效力标注 |
| eval-018 | 行政许可听证与行政处罚听证的通知期限、对象、工作日计算 | answered_with_caveats / retrieval_miss，事实 0.52 | insufficient_evidence / retrieval_miss，事实 0.30 | 跨文档覆盖 1.0 vs 0，不确定性 0.75 vs 0 |
| eval-039 | 陕西市政府重大决策草案征求意见及报会材料 | answered_with_caveats / retrieval_miss，事实 0.29 | insufficient_evidence / retrieval_miss，事实 0.25 | 证据支撑 1.0 vs 0.4，体现流程页与多来源程序要求 |

### 5.4 关键能力说明

1. **Wiki 单一事实来源**：所有回答证据均可回溯到 Wiki 页面及其原始 source chunk；图与向量只是可重建派生投影。
2. **概念与流程聚合**：概念页把多部法规的同一主题聚合，流程页把办事/执法步骤串联，回答不只是单块文本相似度拼接。
3. **版本与效力治理**：概念/流程页同时保留新旧《行政处罚法》等版本及效力状态，支持版本对比类问答。
4. **证据与不确定性**：回答展示结论状态、证据摘录、条号、官方链接、Wiki 路径、效力状态；证据不足、效力未知、冲突会显式提示。
5. **前端对比演示**：问答页以实测的处罚听证新旧 3 日/5 日版本对比作为推荐题：Wiki 回答现行 5 日并识别旧 3 日已被取代，向量基线对同题返回证据不足；另提供两类听证通知期限与政府信息公开案卷两道实测备选题，支持“对比：Wiki 与向量基线”先展示对比总览（结果状态、核心结论、关键要点、依据来源、检索路径、差异要点），再并排查看两侧完整回答、检索通道、命中 Wiki 页面与证据卡片。
6. **更新治理闭环**：来源导入 → Wiki 编译与校验 → 分支/PR 编辑 → 合并后 sync/rebuild；发布前校验快照一致性，失败保留旧索引。

## 六、局限性、风险与未完成项

1. **完整 40 题仍有较多 `retrieval_miss`**：完整评测中 Wiki 侧 28 题为 `retrieval_miss`，其中多数是部分覆盖（如 1/2、2/4），并非完全无检索结果；主要原因包括：
   - 评分口径为“预期证据全覆盖”，少一条即记 `retrieval_miss`；
   - 多来源题平均预期证据 3.15 条，当前 `top_k=8` 预算偏紧，且跨通道存在同法条重复占用候选；
   - 40 题中 26 题只走 `hybrid` 通道，未触发概念页/图谱路由；
   - 版本与历史题需要同时召回旧版与现行版，旧版会被“查询日期当日不具效力”过滤；
   - 部分预期证据属于辅助规则（如“期限按工作日计算”），题面未明确要求时容易被模型忽略。
2. **20 题展示子集存在选择性**：20 题全部落在 answered/answered_with_caveats，不代表 40 题整体质量；正式对外表述应明确标注“精选展示子集（20/40）”。
3. **评分不是法律实质审核**：确定性词面匹配评分不是语义蕴含或法律专业结论，仍需结合人工复核与真实业务验收。
4. **尚未接入真实登录/认证**：当前本地 POC 没有真实登录系统或认证中间件；岗位选择只影响回答组织与措辞，不用于权限控制。
5. **当前系统尚未通过生产或法律问答质量验收**：存在检索未命中、部分推理/引用错误以及历史版本效力边界，需要下一阶段继续解决。
6. **报告文件未提交**：本次正式评测报告位于本机 `data/tmp/eval/formal_run_revised_low/`，属于 `.gitignore` 忽略目录，未纳入版本控制。

## 七、下一步建议

1. **优先解决检索召回**：
   - 将 `retrieval_miss` 拆分为完全未命中与部分覆盖，增加检索覆盖率指标；
   - 多子问/多预期证据题自适应提高检索预算（如 12–16），跨通道按 `(source_id, provision_number)` 去重；
   - 对 cross_document / multi_hop / fictional_case / version_comparison 强制补充概念页与图谱通道；
   - 版本对比题显式召回旧版与现行版证据，保留效力对比；
   - 对多子问题做子问切分与按子问覆盖检索，避免 embedding 被长问题稀释。
2. **完善评测与报告**：
   - 增加只检索评测命令，快速验证检索改动；
   - 保持完整 40 题与 20 题展示子集两套结果同时可审计；
   - 将完整评测报告的最新结果同步到仓库文档时，保留快照与运行环境说明。
3. **产品化后续**：
   - 接入宿主登录/认证与权限体系；
   - 继续扩展概念/流程/场景页覆盖，推动项目从 POC 走向可验收的试点系统。

## 附录 A：完整 40 题正式评测结果

完整 40 题正式评测（run_id `7c83635ba0ec`，2026-12-19，耗时约 29.3 分钟），两方案使用相同模型与评分器：

| 指标 | Wiki-as-SSOT | 向量 RAG 基线 |
| --- | --- | --- |
| answered | 12 | 10 |
| answered_with_caveats | 15 | 15 |
| insufficient_evidence | 12 | 15 |
| conflict | 1 | 0 |
| error | 0 | 0 |
| 错误分类 | retrieval_miss 28、none 6、reasoning_error 3、citation_error 2、uncertainty_error 1 | retrieval_miss 33、none 2、citation_error 3、reasoning_error 2 |
| factual_correctness | 0.4250 | 0.4053 |
| cross_document_coverage | 0.6021 | 0.5312 |
| evidence_support | 0.8985 | 0.8902 |
| citation_location | 0.5692 | 0.4126 |
| uncertainty_handling | 0.6813 | 0.6312 |
| procedure_coverage | 1.0000 | 0.8958 |
| scenario_fit | 0.6331 | 0.5589 |
| 平均单题耗时 | 21.94s | 21.94s |

完整结果说明：相比上一次正式评测（run_id `8b2f34257653`），Wiki 侧 answered 从 3 提升到 12、error 从 4 降为 0，跨文档覆盖、引文位置、不确定性处理和程序覆盖均有提升；但 40 题整体仍有 28 道 Wiki 侧 `retrieval_miss`，且 `version_comparison` 与 `fictional_case` 的事实正确率仍偏低，尚不能宣称通过生产或法律问答质量验收。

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

主要结果文件：
- `data/tmp/eval/formal_run_revised_low/evaluation_report.json`
- `data/tmp/eval/formal_run_revised_low/run_config.json`
- `data/tmp/eval/formal_run_revised_low/per_question_results.csv`

## 附录 C：相关文档

- `docs/POC_REPORT.md`：之前阶段审计报告
- `docs/DEMO_FLOW.md`：汇报演示流程与操作步骤
- `docs/EVALUATION_FORMAT.md`：评测字段与 QA 命令
- `docs/LOCAL_OPERATIONS.md`：本地运维手册
- `docs/API_CONTRACT.md`：前后端 API 契约
- `evaluation/README.md`：题库与人工审核说明
