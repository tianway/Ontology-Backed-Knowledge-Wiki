<img src="assets/icon.svg" width="64" height="64" alt="">

# 本体驱动的知识库 Wiki（POC）

这是一个本地运行的概念验证项目。Git 托管的结构化 Markdown Wiki 是唯一事实来源；LadybugDB（real-ladybug）图数据库和 LanceDB 向量库由 Wiki 与来源分块生成。项目面向国家级与陕西省公开法规资料，验证原文可追溯问答、合并后索引更新，以及 Wiki 方案与普通向量 RAG 基线的比较。

## 仓库结构与当前状态（2026-12-19）

| 路径 | 内容 | 当前状态 |
| --- | --- | --- |
| 后端与配置 | FastAPI服务、CLI、本体、Wiki校验编译、官方白名单、资料导入/OCR、图与向量投影、Git同步。 | 全量Python套件494项通过（158 warnings，2026-12-19复跑，含评测失败修复回归）；SiliconFlow Embedding/Rerank专项70项通过；后端Wiki路由专测6项与Wiki编辑API专测10项通过。主审独立复测：倒置有效日期目标17项、同步状态/active pointer目标9项、chunk条号/段号错标专项28项均通过；真实load_corpus(Settings())独立读取91份source_docs、91份source chunk快照和5,016个chunks通过。Wiki结构校验108页、0错误。 |
| src/qa 与 tests/qa | Wiki-as-SSOT、纯向量基线、法规时效、证据关联、比较评测及 CLI | SiliconFlow API已恢复可调用：BAAI/bge-m3真实单条Embedding调用返回1024维，已由OKW_EMBEDDING_PROVIDER=siliconflow配置并用于重建活动索引；BAAI/bge-reranker-v2-m3已通过真实POST rerank调用并启用OKW_RERANK_ENABLED=true、OKW_RERANK_PROVIDER=siliconflow，真实Wiki请求trace显示provider/model、candidate_count=16、returned_count=8、status=ok。Rerank仅用于Wiki hybrid阶段，纯raw source Vector RAG baseline保持不rerank，失败模式为fail_closed。正式双方案评测已完成（run_id=8b2f34257653，2026-12-19）：真实调用Magpie与SiliconFlow接口，80行结果保存在被.gitignore忽略的`data/tmp/eval/formal_run/`，未提交；结果暴露11次截断、63条retrieval_miss与5条citation_error，不能宣称通过生产或法律问答质量验收。SiliconFlow Embedding/Rerank目标测试70项通过；历史条号配对、缺项、摘要支持性、引用评分和岗位上下文测试使用FakeLLM及合成语料，不代表真实法律问答质量。 |
| frontend | React 19、TypeScript、Vite 6 本地问答与导入界面 | 本轮文档更新前复跑：76项测试通过，历史记录中的类型检查与生产构建已通过。Wiki浏览UI已全中文，提供“知识库/Wiki”导航，支持列表与详情加载活动索引页面；真实API列表total=108，详情sources/src_ce59b6f49a9e正文38027字符/83 claims。导入索引状态根据活动索引来源ID判断。 |
| 语料与Wiki | imports.json更新于2026-12-19T07:13:26Z；91份已解析官方来源及91个来源页；国家级47份、陕西省级44份；80 DOCX、9 PDF、2 TXT；5,016个chunks、4,414条provisions；92条导入任务（91条解析成功、1条历史下载失败）。 | master提交64bacbb（完整revision 64bacbb9557148cb15570e07d7128a34b4d412d0）已包含该91源语料与Wiki页面；当前活动索引idx-20261219-082148-64bacbb与该revision对应，包含91个source_id、108个Wiki页面、5,016个source chunks和4,414条provisions，使用SiliconFlow BAAI/bge-m3 1024维嵌入。代码、目录、Wiki与评测题已提交到 master（数据提交 64bacbb）；其后仅文档与评测结果提交不改变索引内容，当前状态以 python -m backend.cli status 为准。注意：91份来源metadata的parse_status均为ok且当前没有index_status字段；jobs中91条parsed、1条failed，其index_status为91条pending、1条failed，仅为任务历史状态。当前发布状态以active_index.source_ids/version为准。 |
| evaluation | 当前语料来源快照及中文评测题 | 40道公安机关工作场景中文题、126条来源证据、27道多来源题（按至少2个不同source_id计算）；40道均为approved（用户于2026-12-19T07:03:06Z在本会话中确认人工审核通过，reviewer=human-review-confirmed为审计值），questions.approved.json/.csv已存在且当前与draft逐字节一致。JSON/CSV validate均valid且一致，excerpt/source/offset独立核对126条无问题。正式双方案评测已完成，报告在被.gitignore忽略的`data/tmp/eval/formal_run/`，未提交；指标与限制见docs/POC_REPORT.md第六节。 |
| docs | API契约、运维说明、POC报告、评测格式和实施简报 | 项目说明文档以中文为默认语言。 |

本地活动索引 idx-20261219-082148-64bacbb 基于 revision 64bacbb9557148cb15570e07d7128a34b4d412d0（短64bacbb，master HEAD）构建，使用real-ladybug 0.15.3、LanceDB 0.42.1和SiliconFlow BAAI/bge-m3 1024维嵌入，包含91个source_id、108个Wiki页面、5,016个source chunks和4,414条provisions。数据提交为64bacbb；代码、目录、Wiki与评测题已提交到 master（数据提交 64bacbb）；其后仅文档与评测结果提交不改变索引内容，当前状态以 python -m backend.cli status 为准。SiliconFlow API已恢复可调用：BAAI/bge-m3真实单条Embedding调用返回1024维，已由OKW_EMBEDDING_PROVIDER=siliconflow配置并用于重建活动索引。BAAI/bge-reranker-v2-m3已通过真实POST rerank调用并启用OKW_RERANK_ENABLED=true、OKW_RERANK_PROVIDER=siliconflow；真实Wiki请求trace显示provider/model、candidate_count=16、returned_count=8、status=ok。Rerank仅用于Wiki hybrid阶段，纯raw source Vector RAG baseline保持不rerank，失败模式为fail_closed。SiliconFlow密钥仅保存在被.gitignore忽略的本机.env中，不得提交或写入文档。交通元数据官方效力核验已完成：src_93330b249663《道路交通安全法》(2021修正) effective_from由2004-05-01更正为2021-04-29、validity_status由amended更正为effective（8章124条）；src_0bec978acd1d第157号令与src_57c043c568a1第146号令均由unknown更正为effective；GB 19522-2024保持effective；醉驾意见缺官方效力登记，保留unknown。所有更正均有官方来源，对应source、meta、manifest与Wiki跨文件一致；backend.cli validate为108页、0 issues；正式双方案评测已于2026-12-19完成，详见下文“评测与正式结果”。

岗位是回答表达与组织侧重点，不用于权限控制。问答接口按优先级解析岗位：有效的已认证 request.user profile 岗位 > 请求体顶层可选字段 user_role（从13个支持token中选择，省略、null、空串或未知值按未提供处理） > OKW_USER_ROLE 本地开发兜底 > 无岗位。客户端自选岗位是允许的表达侧重点，不影响问题正文、检索参数、法条、证据和引用，也不从自由文本解析岗位。前端提供13项中文岗位选择器，默认不指定；选择后作为独立顶层 user_role 字段发送，清空后省略。当前本地POC没有真实登录服务、账号系统或认证中间件，request.user profile 优先级仅由合成ASGI认证测试覆盖；OKW_USER_ROLE仅本地单人调试兜底。评测题正文以口语化自然问法直接描述办事情境，不要求提问者自报岗位；回答岗位可通过顶层可选 user_role 字段单独选择，评测 metadata.target_user_role 仅用于离线模拟，不等于真实登录身份。

真实LadybugDB/LanceDB后端集成测试使用临时目录和临时Git仓库。自动化QA回归仍使用FakeLLM与合成语料。本机实时服务使用活动索引idx-20261219-082148-64bacbb，当前应用运行在localhost:8000、前端运行在localhost:5173；问答生成已通过Magpie本机服务（http://127.0.0.1:3425/v1）配置为模型apikl-ai/deepseek-v4.1-flash-1214，真实query smoke使用该模型成功生成中文回答，但响应状态需按请求准确表述：answered_with_caveats、insufficient_evidence、unknown_validity、unsupported_claim均曾出现，不能称通过法律问答质量验收。启用rerank后的真实问答有一条status=insufficient_evidence，来源中存在unknown validity与unsupported claims，仅说明API/rerank调用链路已测，不能视为回答通过；单问smoke也不是正式评测。纯向量基线使用专用raw-source向量端点，保持不rerank，空结果不回退关键词或hybrid；当前索引上的召回表现尚未作为质量结论。旧版第三十二条历史日期状态仍有unknown边界。40道评测题已由用户于2026-12-19T07:03:06Z在本会话中确认人工审核通过，正式双方案评测已完成（run_id=8b2f34257653，2026-12-19T07:48:46Z至08:14:45Z，真实Magpie+SiliconFlow调用；运行于重建跨来源页面之前的活动索引idx-20261219-043435-35bbae4，尚未在新索引上重跑）；报告保存在被.gitignore忽略的`data/tmp/eval/formal_run/`，未提交。评测结果暴露11次generation截断、63条retrieval_miss和5条citation_error，不能宣称通过生产或法律问答质量验收。当前活动索引包含7个Concept页、8个Procedure页和2个Scenario页（图中Concept 16、Procedure 17、Scenario 2个节点）。

## 快速启动（Windows PowerShell）

需要 Python 3.12 或更高版本、Node.js 20 或更高版本、Git。

1. 安装依赖：python -m pip install -r requirements.txt
2. 复制 .env.example 为 .env，在其中配置 OKW_LLM_* 与 OKW_EMBEDDING_*。不要提交密钥。
3. 设置 $env:PYTHONPATH = "src"。
4. 检查环境：python -m backend.cli doctor；查看活动索引：python -m backend.cli status。
5. 启动服务：python -m backend.cli serve --host 127.0.0.1 --port 8000。
6. 开发前端：进入 frontend，运行 npm install 和 npm run dev，然后访问 http://127.0.0.1:5173。
7. 前端检查：npm --prefix frontend test、npm --prefix frontend run typecheck、npm --prefix frontend run build。

如已构建 frontend/dist，FastAPI 同时提供静态界面与 /api/* 接口。

## 常用流程

| 工作 | 命令 |
| --- | --- |
| 检查环境 | python -m backend.cli doctor |
| 查看同步和活动索引 | python -m backend.cli status |
| 校验 Wiki | python -m backend.cli validate |
| 白名单站点发现 | python -m backend.cli discover --topic "主题" --max-candidates 8 --output data/tmp/candidates.json |
| 下载候选来源 | python -m backend.cli download --candidates data/tmp/candidates.json --compile --no-auto-commit --no-auto-sync |
| 导入单个本地文件 | python -m backend.cli import-file 文件路径 --jurisdiction shaanxi --compile --no-auto-commit --no-auto-sync |
| 编译 Wiki | python -m backend.cli compile，可加 --force |
| 对已合并 revision 重建索引 | python -m backend.cli rebuild --revision HEAD |
| 同步已合并 revision | python -m backend.cli sync --revision HEAD，可加 --rebuild |
| 安装 post-merge hook | python -m backend.cli hook-install --hook post-merge |
| 校验 JSON 评测集 | python -m qa.cli eval validate --dataset evaluation/questions.approved.json（或 evaluation/questions.draft.json） |
| 校验 CSV 评测集 | python -m qa.cli eval validate --dataset evaluation/questions.approved.csv（或 evaluation/questions.draft.csv） |
| 运行已批准评测 | python -m qa.cli eval run --dataset evaluation/questions.approved.json --output out/eval --approaches wiki_ssot,vector_rag --today 2026-12-19 |

完整 Windows 命令、Git 规则和故障恢复流程见 docs/LOCAL_OPERATIONS.md。

## Git 与活动索引

sync 和 rebuild 只接受合并到主分支的 Git revision。提交原始来源、提取文本、chunks、provisions、meta、清单和 data/wiki 后才能从该 revision 构建活动索引。不要提交 .env、data/indexes、data/tmp、.imports.lock 或 data/sync。当前本地分支为 master，数据提交为 64bacbb（完整revision 64bacbb9557148cb15570e07d7128a34b4d412d0，已包含91源语料、目录与108个Wiki页面），无远端；代码、目录、Wiki与评测题已提交到 master（数据提交 64bacbb）；其后仅文档与评测结果提交不改变索引内容，当前状态以 python -m backend.cli status 为准。

## 评测题与人工审核

40道题覆盖 provision_lookup 11、concept 1、version_comparison 4、cross_document 8、multi_hop 8、fictional_case 8。其中27道按至少两个不同source_id计算为多来源题（eval032删除不适用的陕西来源后，由旧28道更新；评测题类别cross_document为8道，eval validator的cross_document类别结果28不等于独立source计数）。题库共126条来源证据（由旧124条更新）。JSON与CSV validate均valid且一致；excerpt/source/offset独立核对126条无问题。

用户已于2026-12-19T07:03:06Z在本会话中确认40道评测题人工审核通过并可作为正式评测集；40道题现均为approved，reviewer=human-review-confirmed（审计值，不代表具体个人身份），reviewed_at=2026-12-19T07:03:06Z，notes记录了该授权。evaluation/questions.approved.json与.csv已存在，当前与questions.draft.json/.csv逐字节一致。后续如修改题目、参考答案、证据或语料revision，仍需重新审核并记录reviewer、reviewed_at。

## 评测与正式结果

正式双方案评测于2026-12-19完成（run_id=8b2f34257653，UTC 07:48:46至08:14:45，总耗时约25.98分钟）。固定快照为：evaluation/questions.approved.json（40 approved，canonical dataset_sha256=`6b8aefa522a1a686557155022c96b4b0b151a0ddca6500dccdaa4df3a733c93f`）、评测运行时的活动索引idx-20261219-043435-35bbae4、revision 35bbae4a4d7da2a0dfa5bb0b9c39477520856022（其后已重建为包含跨来源页面的idx-20261219-082148-64bacbb，尚未在新索引上重跑评测）、evaluation_today=2026-12-19、同一生成模型apikl-ai/deepseek-v4.1-flash-1214（Magpie本机服务）、temperature=0.0、max_tokens=4096、确定性评分器。报告为真实Magpie与SiliconFlow生产API调用结果，保存在被.gitignore忽略的本机`data/tmp/eval/formal_run/`（evaluation_report.json、run_config.json、per_question_results.csv），未提交。

| 方案 | answered | answered_with_caveats | insufficient_evidence | error | 平均耗时 | factual_correctness | cross_document_coverage | evidence_support | citation_location | uncertainty_handling | procedure_coverage | scenario_fit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wiki_ssot | 3 | 16 | 17 | 4 | 19,081 ms | 0.3624 | 0.4688 | 0.2866 | 0.3046 | 0.5188 | 0.8542 | 0.6089 |
| vector_rag | 8 | 13 | 12 | 7 | 19,774 ms | 0.3551 | 0.3375 | 0.1409 | 0.1000 | 0.5250 | 0.3542 | 0.2587 |

procedure_coverage与scenario_fit仅对8道fictional_case题求平均。失败案例共79条：retrieval_miss 63、model_error 11、citation_error 5，reasoning_error与uncertainty_error均为0；11条model_error均为`finish_reason='length'`（max_tokens=4096）导致的生成截断，部分输出被丢弃，按真实失败计入而非成功。Wiki方案中14道进入hybrid通道并触发SiliconFlow BAAI/bge-reranker-v2-m3重排且全部status=ok，其余26道走graph路由不重排；vector_rag基线使用独立raw-source 800/100分块（1,081 chunks）且从不重排。正式评测代码在运行时对原始向量索引嵌入请求按64条一批分批调用（单次超过约700条时服务返回HTTP 500或超时），这是本次评测执行方式，不代表生产检索路径已通过验证。两方案仅在同一固定题库、索引revision、模型和评分条件下可比，检索路径与分块不同，差异不是单一变量消融；评分是确定性词面匹配，不是语义蕴含或法律专业结论。当前系统存在11次截断、63条检索未命中与5条引用失败，不能宣称达到生产可用或法律问答质量验收标准。完整指标、失败题号和限制见docs/POC_REPORT.md第六节。评测之后已针对失败原因实施修复（生成截断重试与默认max_tokens提升至8192、提示词证据摘录截断、检索路由收紧与hybrid补充/回退、概念页相关度过滤、图证据相关度过滤、向量基线条号感知分块与provision_numbers匹配、无证据claim修复重试、evidence_support口径改为按实质证据引用计算）；这些修复尚未在正式评测集上重跑，当前活动索引idx-20261219-082148-64bacbb上的指标仍待复测，历史数字保持不变。另于2026-12-19在当前活动索引上对40道已批准题做了仅检索抽查（不调用生成模型，39题成功）：期望证据匹配均值0.4817，完全覆盖8题、部分覆盖24题、零覆盖7题；该抽查不含生成与评分，不能替代正式双方案评测重跑。

## 文档

- docs/POC_CODING_AGENT_BRIEF.md：中文实施简报与验收要求（默认中文）
- docs/POC_FINAL_REPORT.md：POC 最终报告（中文，20 题精选展示子集版）
- docs/POC_FINAL_REPORT_40.md：POC 最终报告（中文，40 题完整评测版）
- docs/LOCAL_OPERATIONS.md：本地运维、导入、编译、同步和恢复
- docs/POC_REPORT.md：语料、测试、索引与未完成项审计
- docs/API_CONTRACT.md：前后端 API 契约
- docs/EVALUATION_FORMAT.md：评测字段与 QA 命令
- evaluation/README.md：当前题库和人工审核说明
