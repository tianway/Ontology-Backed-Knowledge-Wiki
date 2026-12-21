# 评测数据格式与 QA 命令

本文说明 src/qa 中实现的评测数据结构与命令，不替代 POC 阶段审计报告。

## 数据集文件

qa.eval_data.load_questions 支持 JSON 与 CSV。JSON 可为问题对象数组，也可使用 {"questions": [...]} 包装。CSV 每个字段对应一列；expected_evidence、scenario_facts、expected_sections、metadata 等列表或对象字段以 JSON 字符串保存。

| 字段 | 必需条件 | 说明 |
| --- | --- | --- |
| id | 必需 | 问题唯一标识。 |
| question | 必需 | 非空问题文本。 |
| category | 必需 | provision_lookup、version_comparison、multi_hop、cross_document、fictional_case 或 concept。 |
| expected_answer | 必需 | 经审核的参考答案。 |
| expected_evidence | approved 时必需 | 包含 source_id、regulation_name、provision_number、official_url、location、excerpt 的来源证据。 |
| expected_cross_document_count | 可选 | 跨文档问题预期引用的不同来源数。 |
| expected_uncertainty | 可选 | 预期不确定标志，例如 conflict、unknown_validity、insufficient_evidence、historical 或 none。 |
| query_date | 可选 | 历史查询日期，格式为 YYYY-MM-DD。 |
| is_cross_document | 可选 | 是否为跨文档综合问题。 |
| review_status | 必需 | pending、approved 或 rejected。正式评测只运行 approved 题目。 |
| reviewer、reviewed_at | approved 时必需 | 审核人及审核时间。 |
| notes | 可选 | 人工审核备注。 |
| scenario_facts | 案例题使用 | 尚需核实的案例事实。 |
| expected_sections | 可选 | 案例分析应覆盖的区块，默认要求六个区块。 |
| metadata | 可选 | 自由格式元数据。 |

approved 题目必须包含 expected_evidence、reviewer 和 reviewed_at。pending 与 rejected 题目会被排除在正式评测之外，并在报告中列出。qa 包不会自动生成或预置 approved 题目。

## 当前题库与正式评测状态

evaluation/questions.approved.json与evaluation/questions.approved.csv已存在；当前questions.approved.*与questions.draft.*逐字节一致，均为40道题、40 approved、0 pending、0 rejected、126条expected_evidence。用户于2026-12-19T07:03:06Z在本会话中确认40道评测题已人工审核通过并可作为正式评测集；此后用户又在本次会话中要求基于当前资料现状修订题面并保持区分度：本轮改写15道过绕题面，保留历史查询（eval-012）、效力未知（eval-033、eval-035）、证据不足（eval-040）、版本对比与高难多跳题，并为40题补充metadata.scenario_route、metadata.difficulty、metadata.expected_expectation标注；reviewer=user-directed-revision、reviewed_at=2026-12-19T12:13:13Z，待人工逐题复核后更新审核记录。其中27道题按至少2个不同source_id计算为多来源题（eval032删除不适用陕西来源后，由旧124条证据/28道多来源题更新；评测题类别cross_document为8道，eval validator的cross_document类别结果28不等于独立source计数）。类别分布为provision_lookup 11、concept 1、version_comparison 4、cross_document 8、multi_hop 8、fictional_case 8。JSON与CSV validate均valid且载入后一致，excerpt/source/offset独立核对126条无问题。后续如修改题目、参考答案、证据或语料revision，应重新履行人工审核并更新reviewer/reviewed_at。

正式双方案评测已完成（run_id=8b2f34257653，2026-12-19T07:48:46Z至08:14:45Z，evaluation_today=2026-12-19）。数据集为evaluation/questions.approved.json，canonical dataset_sha256为`6b8aefa522a1a686557155022c96b4b0b151a0ddca6500dccdaa4df3a733c93f`；两方案固定在活动索引idx-20261219-043435-35bbae4、revision 35bbae4a4d7da2a0dfa5bb0b9c39477520856022（评测运行时的索引，91页；其后活动索引已重建为idx-20261219-082148-64bacbb，108页，正式评测尚未在新索引上重跑），生成模型为Magpie本机服务上的apikl-ai/deepseek-v4.1-flash-1214（temperature=0.0，max_tokens=4096），共80行真实结果。报告文件evaluation_report.json、run_config.json和per_question_results.csv仅保存在被.gitignore忽略的`data/tmp/eval/formal_run/`，未纳入版本控制。结果与限制详见evaluation/README.md及docs/POC_REPORT.md第六节。

本机问答生成已通过Magpie本机服务（http://127.0.0.1:3425/v1）配置为模型apikl-ai/deepseek-v4.1-flash-1214；正式评测为真实Magpie与SiliconFlow接口调用，但wiki_ssot状态为answered 3、answered_with_caveats 16、insufficient_evidence 17、error 4，vector_rag为answered 8、answered_with_caveats 13、insufficient_evidence 12、error 7；79条失败为retrieval_miss 63、model_error 11、citation_error 5，其中11条model_error是finish_reason='length'（max_tokens=4096）导致生成截断并按真实失败计入；当前系统不能宣称通过生产或法律问答质量验收。当前活动索引idx-20261219-082148-64bacbb使用SiliconFlow BAAI/bge-m3 1024维嵌入；BAAI/bge-reranker-v2-m3已通过真实POST rerank调用并启用，仅用于Wiki hybrid阶段（正式评测中14道题触发且均status=ok），纯raw source Vector RAG baseline保持不rerank，失败模式为fail_closed。正式评测代码在运行时对原始向量索引嵌入按64条一批调用（单次超过约700条时服务返回HTTP 500或超时），这是评测执行方式，不代表生产检索路径已通过验证。自动化测试和合成fixture不能证明真实法律回答质量。

## 配置与命令

可通过 QA_BACKEND_FACTORY 或 --backend-factory 指定返回共享本体、来源和索引后端的 module:callable。省略时，qa.cli 使用 .env / OKW_* 设置构造 backend.backend:LocalBackend。生成模型配置支持 QA_LLM_BASE_URL、QA_LLM_API_KEY、QA_LLM_MODEL，也接受共享的 OKW_LLM_*；嵌入配置支持 QA_EMBED_BASE_URL、QA_EMBED_API_KEY、QA_EMBED_MODEL 或 OKW_EMBEDDING_*。Embedding/Rerank客户端支持siliconflow provider，相关密钥仅保存在被.gitignore忽略的本机.env中，不得提交或写入文档。SiliconFlow API已恢复可调用：BAAI/bge-m3真实单条Embedding调用返回1024维，已由OKW_EMBEDDING_PROVIDER=siliconflow配置并用于重建活动索引；BAAI/bge-reranker-v2-m3已通过真实POST rerank调用并启用OKW_RERANK_ENABLED=true、OKW_RERANK_PROVIDER=siliconflow，真实Wiki请求trace显示provider/model、candidate_count=16、returned_count=8、status=ok；rerank仅用于Wiki hybrid阶段，纯raw source Vector RAG baseline保持不rerank，失败模式为fail_closed。

Windows PowerShell 示例：

    $env:PYTHONPATH = "src"
    python -m qa.cli eval validate --dataset evaluation/questions.approved.json
    python -m qa.cli eval validate --dataset evaluation/questions.approved.csv
    python -m qa.cli eval validate --dataset evaluation/questions.draft.json
    python -m qa.cli eval validate --dataset evaluation/questions.draft.csv
    python -m qa.cli answer --question "..." --approach wiki --date 2020-06-01
    python -m qa.cli eval run --dataset evaluation/questions.approved.json --output data/tmp/eval/formal_run --approaches wiki_ssot,vector_rag --today 2026-12-19 --reasoning-effort low

answer 支持 --approach {wiki,vector}、--date YYYY-MM-DD、--case、--top-k、--output 和 --reasoning-effort。eval run 支持 --approaches、--judge、--today YYYY-MM-DD 和 --reasoning-effort（默认 low，通过 Magpie 的 reasoning.effort 参数传给 DeepSeek：low 速度更快，适合正式评测批量运行；可用 none/minimal/medium/high/xhigh/max/ultra 覆盖）。

eval run 会写出 evaluation_report.json（配置、语料/索引版本、问题审核筛选、逐题回答/评分/错误/耗时、方案汇总和失败案例）、run_config.json（模型、提示词、分块与检索参数、评分模式、索引信息和语料版本）及 per_question_results.csv（逐题逐方案维度分数、错误类型、耗时和审核信息）。

## 评分维度与错误类型

维度分数范围为 0 到 1，包括 factual_correctness、cross_document_coverage、evidence_support、citation_location、uncertainty_handling；fictional_case 题还包括 procedure_coverage 与 scenario_fit。evidence_support 统计需要证据的 claims 中被 claim.supported 且引用至少一条实质证据（is_substantive）的比例；预期证据覆盖单独记录在 scoring details 的 claims_with_expected_evidence/claims_needing_evidence，并由 citation_location 与 cross_document_coverage 反映。评测后已调整该口径（此前 evidence_support 混用了预期证据覆盖），历史正式评测 run_id=8b2f34257653 的 evidence_support 数值按旧口径生成，不要与新口径直接逐位比较。错误类型包括 none、missing_source_material、retrieval_miss、version_error、citation_error、uncertainty_error、reasoning_error、model_error、scoring_error 和 runtime_error。正式评测使用确定性评分（deterministic，factual_threshold=0.5），逐题factual_method为lexical_overlap，不是语义蕴含或法律专业评分；模型截断（finish_reason='length'）按model_error真实失败计入，不视为成功答案；当前实现默认 max_tokens 为 8192（QA_LLM_MAX_TOKENS/OKW_LLM_MAX_TOKENS），若首次生成仍截断会自动以 2 倍预算重试一次，仍截断才返回带 max_tokens 与 truncated 标记的安全错误。若回答中存在无支持证据的 claim，会附加证据ID修复指令重试一次，修复后无支持 claim 更少才采用。正式评测结果仅保存在被.gitignore忽略的`data/tmp/eval/formal_run/`，未提交；固定快照指标和失败案例见evaluation/README.md与docs/POC_REPORT.md第六节。
