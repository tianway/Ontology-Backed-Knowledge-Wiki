# 评测语料与公安工作场景题库

本文说明当前官方来源快照、已批准中文评测题库和正式双方案评测结果。题目从公安机关的实际工作问题出发；目标岗位保存在metadata.target_user_role中，仅用于评测时模拟岗位。真实问答岗位是回答表达与组织侧重点，不用于权限控制，按优先级解析：有效的已认证request.user profile岗位 > 请求体顶层可选user_role（13个支持token之一，省略、null、空串或未知值按未提供处理） > OKW_USER_ROLE本地开发兜底 > 无岗位；已认证用户没有有效岗位时继续按后续优先级解析。客户端自选岗位是允许的表达侧重点，不影响问题正文、检索参数、法条、证据和引用，也不从自由文本解析岗位。当前本机仍无真实登录系统或认证中间件，request.user profile优先级仅由合成ASGI认证测试覆盖；OKW_USER_ROLE仅作单人本地调试兜底。

## 当前核验状态

- 来源快照：91份国家级及陕西省级资料（国家级47份、陕西省级44份；80 DOCX、9 PDF、2 TXT），5,016个原文chunks、4,414条provisions、91个Wiki来源页；imports.json更新时间2026-12-19T07:13:26Z。master提交64bacbb已包含该91源语料、目录（data/catalog/entities.yaml）与108个Wiki页面（91 source+7 concept+8 procedure+2 scenario）。
- 导入任务：92条jobs，其中91条parsed、1条failed（历史下载失败记录）；91份来源metadata的parse_status均为ok且当前没有index_status字段。jobs的index_status为91条pending、1条failed，是任务历史状态，不是当前发布状态；活动索引以active_index.source_ids/version为准。当前活动索引idx-20261219-082148-64bacbb基于revision 64bacbb9557148cb15570e07d7128a34b4d412d0（短64bacbb，master HEAD），已包含全部91个source_id、108个Wiki页面、5,016个source chunks和4,414条provisions，使用SiliconFlow BAAI/bge-m3 1024维嵌入；代码、目录、Wiki与评测题已提交到 master（数据提交 64bacbb）；其后仅文档与评测结果提交不改变索引内容，当前状态以 python -m backend.cli status 为准。
- 评测题：40道中文工作场景题；27道按至少两个不同source_id计算为多来源题（eval032删除不适用的陕西来源后，由旧28道更新；评测题类别cross_document为8道，eval validator的cross_document类别结果28不等于独立source计数）；类别为provision_lookup 11、concept 1、version_comparison 4、cross_document 8、multi_hop 8、fictional_case 8。
- 证据：126条（由旧124条更新），包含source_id、法规名、官方URL、条号、位置及来源chunk全文摘录；excerpt/source/offset独立核对126条无问题。
- 审核状态：用户于2026-12-19T07:03:06Z在本会话中确认40道评测题已人工审核通过，可作为正式评测集。此后用户又在本次会话中要求基于当前活动索引资料现状修订测评题并保留区分度；本轮改写 15 道过绕题面，保留版本对比、历史查询（eval-012）、效力未知（eval-033、eval-035）、证据不足（eval-040）及高难多跳题，并为 40 题补充 metadata.scenario_route、metadata.difficulty 与 metadata.expected_expectation 标注。40 道题现均为 approved（0 pending、0 rejected），reviewer=user-directed-revision、reviewed_at=2026-12-19T12:13:13Z，notes 记录本次按用户指示修订，待人工逐题复核后更新审核记录。evaluation/questions.approved.json与.csv已存在，且当前与questions.draft.json/.csv逐字节一致（两者均为40 approved、126条证据、27道按至少两个不同source_id计算的多来源题）。JSON与CSV validate均valid且一致。
- 正式评测：已完成，详见下一节；真实报告仅保存在被.gitignore忽略的本机`data/tmp/eval/formal_run/`，未提交。

题库包含一线交通执法场景。呼气阈值、醉驾认定、扣留车辆事由和程序使用了道路交通安全法、GB 19522-2024、醉驾案件意见及公安部令第157号/第146号资料。当前活动索引idx-20261219-082148-64bacbb使用SiliconFlow BAAI/bge-m3 1024维嵌入，已包含91个来源和5,016个source chunks。交通元数据官方效力核验已完成：src_93330b249663道路交通安全法(2021修正) effective_from由2004-05-01更正为2021-04-29、validity_status由amended更正为effective（8章124条）；src_0bec978acd1d第157号令与src_57c043c568a1第146号令由unknown更正为effective；GB 19522-2024保持effective；醉驾意见缺官方效力登记，保留unknown。所有更正均有官方来源，对应source/meta/manifest/Wiki跨文件一致，backend.cli validate为108页、0 issues。

## 正式双方案评测结果

正式评测于2026-12-19完成：run_id=8b2f34257653，2026-12-19T07:48:46Z开始、2026-12-19T08:14:45Z结束，evaluation_today=2026-12-19，共80行结果（40条wiki_ssot、40条vector_rag）。数据集为evaluation/questions.approved.json（40 approved）。报告中的canonical dataset_sha256为`6b8aefa522a1a686557155022c96b4b0b151a0ddca6500dccdaa4df3a733c93f`。两方案固定在同一活动索引idx-20261219-043435-35bbae4、revision 35bbae4a4d7da2a0dfa5bb0b9c39477520856022（评测运行时的索引，91页；其后活动索引已重建为idx-20261219-082148-64bacbb，108页，正式评测尚未在新索引上重跑）、同一生成模型apikl-ai/deepseek-v4.1-flash-1214（Magpie本机服务http://127.0.0.1:3425/v1，temperature=0.0，max_tokens=4096）、同一确定性评分器（factual_threshold=0.5，factual_method=lexical_overlap）下运行，提示词版本分别为qa-wiki-v1与qa-vector-v1。报告来自真实Magpie与SiliconFlow生产API调用，不是假数据、FakeLLM或离线替身；结果文件evaluation_report.json、run_config.json和per_question_results.csv仅在.gitignore忽略的`data/tmp/eval/formal_run/`，未纳入版本控制。

| 方案 | answered | answered_with_caveats | insufficient_evidence | error | retrieval_miss | model_error | citation_error | none | 平均耗时 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wiki_ssot | 3 | 16 | 17 | 4 | 31 | 4 | 5 | 0 | 19,081 ms |
| vector_rag | 8 | 13 | 12 | 7 | 32 | 7 | 0 | 1 | 19,774 ms |

| 平均维度分数 | wiki_ssot | vector_rag | 备注 |
| --- | --- | --- | --- |
| factual_correctness | 0.3624 | 0.3551 | 40题平均 |
| cross_document_coverage | 0.4688 | 0.3375 | 40题平均 |
| evidence_support | 0.2866 | 0.1409 | 40题平均 |
| citation_location | 0.3046 | 0.1000 | 40题平均 |
| uncertainty_handling | 0.5188 | 0.5250 | 40题平均 |
| procedure_coverage | 0.8542 | 0.3542 | 仅8道fictional_case题平均 |
| scenario_fit | 0.6089 | 0.2587 | 仅8道fictional_case题平均 |

失败案例共79条：retrieval_miss 63、model_error 11、citation_error 5；reasoning_error与uncertainty_error均为0。11条model_error均为`finish_reason='length'`（max_tokens=4096）导致的生成截断，部分输出被丢弃，按真实失败计入而非成功。Wiki截断题为eval-001、eval-020、eval-027、eval-039；vector_rag截断题为eval-015、eval-019、eval-033、eval-035、eval-036、eval-038、eval-039。5条citation_error均在wiki_ssot：eval-006、eval-008、eval-011、eval-014、eval-032。

Wiki方案中14道题进入hybrid通道并实际触发SiliconFlow BAAI/bge-reranker-v2-m3重排（candidate_count=16、returned_count=8、fail_closed），14次均返回status=ok；其余26道仅走graph路由，不触发rerank。vector_rag基线使用独立raw-source分块（chunk_size=800、chunk_overlap=100，91份文档共1,081个chunks，cosine_similarity，不混入关键词、不回退hybrid），且从不rerank。正式评测代码在运行时对原始向量索引的嵌入请求按64条一批分批调用，原因是单次输入超过约700条时服务返回HTTP 500或超时；这是本次评测执行方式，不能据此宣称生产检索路径已通过验证，也不应把vector_rag结果表述为已验证的生产检索表现。

可比性只在上述固定题库、索引revision、日期、生成模型和确定性评分条件下成立；两方案检索路径与分块不同（Wiki为graph/hybrid并在hybrid阶段启用rerank，vector_rag为800字原始来源分块且不rerank），差异是整体管线差异而非单一变量消融。评分为确定性词面匹配，不是语义蕴含或法律专业质量结论。正式评测虽有真实API调用完成记录，但11次截断、大量检索未命中与引用失败表明当前系统不能宣称达到生产可用或法律问答质量验收标准。

## 文件

| 文件 | 用途 |
| --- | --- |
| corpus_manifest.template.json | 从当前导入清单生成的来源provenance快照。 |
| questions.approved.json | 已批准规范JSON题库（40 approved；当前与questions.draft.json逐字节一致）。 |
| questions.approved.csv | 已批准CSV题库（与JSON载入后一致；当前与questions.draft.csv逐字节一致）。 |
| questions.draft.json | 规范JSON题库的工作文件名（当前内容同样为40 approved）。 |
| questions.draft.csv | 规范化载入后与JSON一致的CSV题库（当前内容同样为40 approved）。 |

## 审核要求

用户已在2026-12-19T07:03:06Z确认40道题与126条证据人工审核通过，reviewer=human-review-confirmed与reviewed_at=2026-12-19T07:03:06Z已写入题库，notes记录了授权来源；reviewer为审计值，不代表具体个人身份。后续如修改题面、参考答案、有效版本、官方来源、摘录、位置或语料revision，应重新逐题核对并更新reviewer、reviewed_at，不得仅凭旧授权继续复用。通过格式校验或机械核对不能代替法律专业实质审核。

## 本地校验

    $env:PYTHONPATH = "src"
    python -m qa.cli eval validate --dataset evaluation/questions.approved.json
    python -m qa.cli eval validate --dataset evaluation/questions.approved.csv
    python -m qa.cli eval validate --dataset evaluation/questions.draft.json
    python -m qa.cli eval validate --dataset evaluation/questions.draft.csv

## 评分范围

评分包括事实正确性、跨文档覆盖、证据支持、引用位置和不确定性处理；场景题另评分程序覆盖和场景契合度。正式运行使用同一批已批准问题、同一来源和相同生成模型配置；本次正式评测已完成（见上节），结果保存在被忽略的`data/tmp/eval/formal_run/`。本机Magpie真实接口使用模型apikl-ai/deepseek-v4.1-flash-1214，活动索引使用SiliconFlow BAAI/bge-m3 1024维嵌入；BAAI/bge-reranker-v2-m3已启用且仅用于Wiki hybrid阶段（fail_closed），纯raw source Vector RAG baseline不rerank；合成fixture和自动化测试不证明真实法律回答质量，本次正式评测结果也不构成生产或法律质量通过。
