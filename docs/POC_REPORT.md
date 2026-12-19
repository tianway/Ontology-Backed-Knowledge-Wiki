# POC 阶段审计报告

> 核验日期：2026-12-19。资料清单更新时间：2026-12-19T07:13:26Z。Git分支master，数据提交为64bacbb（完整revision 64bacbb9557148cb15570e07d7128a34b4d412d0），无远端；代码、目录、Wiki与评测题已提交到 master（数据提交 64bacbb）；其后仅文档与评测结果提交不改变索引内容，当前状态以 python -m backend.cli status 为准。正式双方案评测已于2026-12-19完成（run_id=8b2f34257653），结果仅保存在被.gitignore忽略的本机目录`data/tmp/eval/formal_run/`，未提交。

## 一、审计摘要

当前资料清单包含91份已成功解析的官方来源和1条历史失败下载任务。master提交64bacbb已包含该91源语料、目录（data/catalog/entities.yaml）与108个Wiki页面；活动索引idx-20261219-082148-64bacbb与该revision对应并已发布，包含91个source_id、108个Wiki页面、5,016个source chunks和4,414条provisions，使用SiliconFlow BAAI/bge-m3 1024维嵌入。代码、目录、Wiki与评测题已提交到 master（数据提交 64bacbb）；其后仅文档与评测结果提交不改变索引内容，当前状态以 python -m backend.cli status 为准。

- 全量Python套件494项通过、158 warnings（最近代理记录，含date test修复与评测失败修复回归后复跑）；SiliconFlow Embedding/Rerank provider专项70项通过；后端Wiki路由专项测试6项与Wiki编辑API专测10项通过。主审独立复测：倒置有效日期目标17项通过、同步状态/active pointer目标9项通过、chunk条号/段号错标专项28项通过；真实load_corpus(Settings())独立读取并通过91份source_docs、91份source chunk快照和5,016个chunks。前端本轮复跑：76项测试通过（本轮文档更新前复跑验证），类型检查及生产构建通过；Wiki校验通过108页、0个问题。
- 已完成项：倒置日期修复、同步状态/active pointer失败回滚、后端chunk条号/段号错标发布阻断、交通元数据官方效力核验、91源语料提交与活动索引发布均已交付；SiliconFlow Embedding/Rerank已恢复可调用并启用，活动索引已使用BAAI/bge-m3 1024维嵌入重建；Wiki REST接口和前端全中文“知识库/Wiki”浏览页面已实现，当前活动索引真实运行列表total=108；40道评测题已由用户在本会话中确认人工审核通过，正式双方案评测已完成并留下真实报告（见“六、正式双方案评测”）。但正式评测暴露大量检索未命中、引用失败和11次生成截断，当前系统不能宣称已达到生产或法律问答质量验收；仍需完成宿主登录集成及针对失败项的检索与生成质量改进（详见“八、仍需完成”）。
- 交通元数据官方效力核验：src_93330b249663《道路交通安全法》(2021修正) effective_from由2004-05-01更正为2021-04-29、validity_status由amended更正为effective（8章124条）；src_0bec978acd1d第157号令与src_57c043c568a1第146号令均由unknown更正为effective；GB 19522-2024保持effective；醉驾意见缺官方效力登记，保留unknown。所有更正均有官方来源，对应source、meta、manifest与Wiki跨文件一致。
- 评测题库有40道中文公安岗位工作题、126条来源证据和27道按至少两个不同source_id计算的多来源题（eval032删除不适用的陕西来源后，由旧124/28更新；评测题类别cross_document为8道，eval validator的cross_document类别结果28不等于独立source计数）。用户于2026-12-19T07:03:06Z在本会话中确认40道评测题已人工审核通过，可作为正式评测集；40道题现均为approved（reviewer=human-review-confirmed为审计值，不代表具体个人身份），evaluation/questions.approved.json与.csv已存在，当前与questions.draft.json/.csv内容逐字节相同。JSON/CSV validate均valid且一致，excerpt/source/offset独立核对126条无问题。正式双方案评测已完成，结果仅保存在被.gitignore忽略的本机目录`data/tmp/eval/formal_run/`，未提交。
- 评测题正文以口语化自然问法直接描述办事情境，不要求提问者自报岗位；回答岗位可通过顶层可选user_role字段单独选择，评测metadata.target_user_role仅用于离线模拟，不等于真实登录身份。产品岗位是回答表达与组织侧重点，不用于权限控制，按优先级解析：有效的已认证request.user profile岗位 > 查询请求体顶层可选user_role（13个支持token之一，省略、null、空串或未知值按未提供处理） > OKW_USER_ROLE本地开发兜底 > 无岗位；客户端自选岗位是允许的表达侧重点，不影响问题正文、检索参数、法条、证据和引用，也不从自由文本解析岗位。
- 当前本地工作区没有登录服务或认证中间件。request.user profile优先级目前仅由合成ASGI认证测试覆盖，未调用真实登录服务；OKW_USER_ROLE仅供单人本地调试兜底；真实登录集成仍需宿主系统完成。前端提供13项中文岗位选择器，默认不指定；选择后作为独立顶层user_role字段发送，清空后省略。
- 本机实时服务运行在localhost:8000，前端运行在localhost:5173；问答生成已通过Magpie本机服务（http://127.0.0.1:3425/v1）配置为模型apikl-ai/deepseek-v4.1-flash-1214。正式双方案评测已完成，调用的是真实Magpie与SiliconFlow接口，不是假数据或离线替身；评测中Wiki-as-SSOT为answered 3、answered_with_caveats 16、insufficient_evidence 17、error 4，vector_rag为answered 8、answered_with_caveats 13、insufficient_evidence 12、error 7，79条失败案例包括retrieval_miss 63、model_error 11、citation_error 5。当前系统不能宣称通过生产或法律问答质量验收；单问smoke也不是正式评测，仅用于链路冒烟验证。活动索引使用SiliconFlow BAAI/bge-m3 1024维嵌入；BAAI/bge-reranker-v2-m3已通过真实POST rerank调用并启用，正式评测中Wiki hybrid阶段14道题实际触发rerank且均返回status=ok（candidate_count=16、returned_count=8、fail_closed），其余26道Wiki graph路由未触发rerank，纯raw source Vector RAG baseline从不rerank。

## 二、官方语料与导入状态

| 项目 | 实测结果 |
| --- | --- |
| 清单更新时间 | imports.json updated_at=2026-12-19T07:13:26Z |
| 成功解析来源 | 91份，国家级47份，陕西省级44份；来源metadata的parse_status均为ok，当前没有index_status字段 |
| 导入任务 | 92条jobs，其中91条parsed、1条failed；jobs的index_status为91条pending、1条failed（历史字段，不代表当前活动索引） |
| 类型分布 | administrative_regulation 20、law 18、regulation 19、local_regulation 14、administrative_normative_document 13、judicial_interpretation 6、other 1 |
| 格式分布 | DOCX 80份、PDF 9份、TXT 2份 |
| 解析规模 | 5,016个原文chunks、4,414条provisions、91个Wiki来源页 |
| 效力标记 | effective 70、unknown 13、amended 5、repealed 3 |
| Wiki校验 | python -m backend.cli validate 返回108页、0 issues |

新增的5份资料为《道路交通安全法》（2021修正）、公安部第157号令《道路交通安全违法行为处理程序规定》、第146号令《道路交通事故处理程序规定》、GB 19522-2024及两高两部2023年醉驾案件意见。来源清单保留原件、官方发布或政府门户镜像URL、SHA-256和解析元数据。来源metadata为parse_status=ok且没有index_status字段；jobs中91条parsed、1条failed，jobs的index_status为91条pending、1条failed，是任务历史状态。master提交64bacbb已发布91源语料与Wiki页面，当前活动索引idx-20261219-082148-64bacbb包含全部91个source_id；代码、目录、Wiki与评测题已提交到 master（数据提交 64bacbb）；其后仅文档与评测状态提交不改变索引内容。交通元数据官方效力核验已完成：道路交通安全法(2021修正) effective_from由2004-05-01更正为2021-04-29、validity_status由amended更正为effective（8章124条）；第157号令与第146号令均由unknown更正为effective；GB 19522-2024保持effective；醉驾意见缺官方效力登记，保留unknown。所有更正均有官方来源，对应source、meta、manifest与Wiki跨文件一致，backend.cli validate为108页、0 issues。

## 三、活动索引和实际检索边界

活动索引idx-20261219-082148-64bacbb由real-ladybug 0.15.3、LanceDB 0.42.1与SiliconFlow BAAI/bge-m3（1024维）构建，revision为64bacbb9557148cb15570e07d7128a34b4d412d0，包含91份来源、108个Wiki页面、5,016个source chunks和4,414条provisions；91个source_id与108个Wiki页面。

自动化QA回归仍使用FakeLLM和合成语料。本机实时服务运行在localhost:8000，前端运行在localhost:5173；问答生成已通过Magpie本机服务（http://127.0.0.1:3425/v1）配置为模型apikl-ai/deepseek-v4.1-flash-1214，真实query smoke使用该模型成功生成中文回答，但状态需逐请求准确表述：answered_with_caveats、insufficient_evidence、unknown_validity、unsupported_claim均曾出现，不能称通过法律问答质量验收。启用rerank后的真实问答有一条status=insufficient_evidence，来源中存在unknown validity与unsupported claims，仅说明API/rerank调用链路已测，不能视为回答通过；单问smoke不是正式评测。离线链路验证中，对短问“《中华人民共和国行政许可法》第三十二条规定了什么？”，Wiki-as-SSOT（WikiQAEngine）检索通道为provision_lookup和graph，可找到1条原始证据（source_id=src_ce59b6f49a9e、provision_number=第三十二条、chunk_id=chk_4a5e3459a03b，excerpt来自源chunk）；生成质量未验证，不能夸大为回答质量通过。纯向量基线（Vector RAG baseline）使用专用raw-source向量端点，保持不rerank，空结果不回退关键词或hybrid；当前活动索引上的召回表现未作为质量结论。旧版第三十二条历史日期状态仍有unknown边界。SiliconFlow API已恢复可调用：BAAI/bge-m3真实单条Embedding调用返回1024维，已由OKW_EMBEDDING_PROVIDER=siliconflow配置并用于重建活动索引；BAAI/bge-reranker-v2-m3已通过真实POST rerank调用并启用OKW_RERANK_ENABLED=true、OKW_RERANK_PROVIDER=siliconflow，真实Wiki请求trace显示provider/model、candidate_count=16、returned_count=8、status=ok；rerank仅用于Wiki hybrid阶段，失败模式为fail_closed。

GET /api/imports默认返回50项，limit=100返回92条任务：91条来源解析成功（来源metadata parse_status=ok且没有index_status字段）和1条failed记录；jobs status为91 parsed、1 failed，jobs的index_status为91 pending、1 failed。imports.jobs的index_status是任务历史状态，不是当前发布状态；活动索引以active_index.source_ids/version为准，当前已包含全部91个source_id，不能只看job字段判断是否已经发布。

Wiki REST接口GET /api/wiki/pages与GET /api/wiki/page已实现；当前活动索引真实运行列表total=108，详情sources/src_ce59b6f49a9e返回《行政许可法》来源正文38027字符/83 claims。后端Wiki路由专项测试6项与Wiki编辑API专测10项通过；前端Wiki浏览UI已全中文，提供“知识库/Wiki”导航，支持列表与详情加载活动索引页面；本轮文档更新前复跑76项测试通过，类型检查与生产构建通过。

## 四、岗位身份来源

后端问答接口按优先级解析回答表达岗位：1) ASGI认证中间件注入的已认证request.user profile中的有效岗位（role或user_role字段）；2) 请求体顶层可选字段user_role（13个受支持token之一）；3) OKW_USER_ROLE本地开发兜底；4) 无岗位。已认证用户没有有效岗位时，继续按请求体user_role和OKW_USER_ROLE顺序解析。省略、null、空串或未知值按未提供处理；仅读取请求体顶层user_role，嵌套options、查询参数、普通请求头和问题自由文本均不作为岗位来源，也不从自由文本解析岗位。岗位只用于调整答案面向岗位的措辞与组织侧重点，不用于权限控制，不影响问题正文、检索参数、法条、证据和引用。

当前本地POC没有登录页面、账户系统或安装中的认证中间件，也没有真实登录服务；request.user profile优先级目前仅由合成ASGI认证测试覆盖，未调用真实身份服务；实际身份接入需由宿主认证系统完成。OKW_USER_ROLE只用于单人开发时指定默认兜底岗位，不能作为线上鉴权。评测题metadata.target_user_role仅为模拟用户岗位。前端提供13项中文岗位选择器，默认不指定；选择后作为独立顶层user_role字段发送，清空后省略。

## 五、评测题库

40道题按公安机关办公室、窗口、执法办案、法制审核、执法监督、采购、数据共享和交通路检等岗位工作来表述。题面不要求用户自报身份。类别为provision_lookup 11、concept 1、version_comparison 4、cross_document 8、multi_hop 8、fictional_case 8；按至少两个不同source_id计算，27道题为多来源题（eval032删除不适用的陕西来源后，由旧28道更新）。

126条expected_evidence均通过独立核对（由旧124条更新），包含真实source_id、法规名、官方URL、条号或标准来源、位置及原文chunk摘录。excerpt/source/offset独立核对126条无问题；普通条文摘录与chunks.json完全匹配，char位置回指extracted.txt；每题均有target_user_role元数据。两高两部意见等来源的条号采用实际导入条文；GB标准没有条号时引用全文chunk。

JSON与CSV validate均valid且一致。用户已于2026-12-19T07:03:06Z在本会话中确认40道评测题人工审核通过并可作为正式评测集；40道题的review_status均为approved，reviewer=human-review-confirmed（审计值，不代表具体个人身份），reviewed_at=2026-12-19T07:03:06Z，notes记录了该授权。evaluation/questions.approved.json与evaluation/questions.approved.csv已存在，且当前与questions.draft.json/.csv逐字节一致（两者均为40 approved、126条证据、27道按至少两个不同source_id计算的多来源题）。机械核对和CLI格式校验不能替代法律专业实质审核；后续如修改题目、参考答案、证据或语料revision，应重新履行审核记录流程。正式Wiki与Vector RAG对比已完成，详见下一节；本机Magpie真实接口单问smoke不是正式评测且不能证明回答质量通过，活动索引使用SiliconFlow BAAI/bge-m3 1024维嵌入。

## 六、正式双方案评测（2026-12-19）

正式双方案评测已完成。真实报告仅保存在本机被.gitignore忽略的目录`data/tmp/eval/formal_run/`，包含`evaluation_report.json`、`run_config.json`和`per_question_results.csv`；该目录未纳入版本控制，不能表述为原始评测报告已提交。

### 固定快照与运行配置

| 项目 | 实际值 |
| --- | --- |
| run_id | 8b2f34257653 |
| 运行时间（UTC） | 2026-12-19T07:48:46Z 开始，2026-12-19T08:14:45Z 完成；总耗时1,558,736 ms（约25.98分钟） |
| evaluation_today | 2026-12-19 |
| 数据集 | `evaluation/questions.approved.json`；40 approved、0 pending、0 rejected；canonical dataset_sha256=`6b8aefa522a1a686557155022c96b4b0b151a0ddca6500dccdaa4df3a733c93f` |
| 审核授权 | 全部40题review_status=approved，reviewer=human-review-confirmed，reviewed_at=2026-12-19T07:03:06Z；notes记录用户于2026-12-19T07:03:06Z在本会话中确认40道评测题已人工审核通过并可作为正式评测集；reviewer为审计值，不代表具体个人身份 |
| 结果行数 | 80行：40条wiki_ssot、40条vector_rag |
| 活动索引（评测运行时） | idx-20261219-043435-35bbae4，基于revision 35bbae4a4d7da2a0dfa5bb0b9c39477520856022（短35bbae4），built_at=2026-12-19T04:38:42Z；91个source_id、91个Wiki页面、5,016个source chunks、4,414条provisions。其后活动索引已重建为idx-20261219-082148-64bacbb（revision 64bacbb，108个Wiki页面：91 source+7 concept+8 procedure+2 scenario），正式评测尚未在该新索引上重跑 |
| 嵌入模型 | SiliconFlow BAAI/bge-m3，1024维；活动索引与向量基线均使用该嵌入 |
| 重排模型 | SiliconFlow BAAI/bge-reranker-v2-m3；仅Wiki hybrid阶段可启用，fail_closed；vector_rag从不rerank |
| 生成模型 | 两方案均为Magpie本机服务（http://127.0.0.1:3425/v1）上的apikl-ai/deepseek-v4.1-flash-1214，temperature=0.0，max_tokens=4096 |
| 提示词版本 | wiki_ssot=`qa-wiki-v1`，vector_rag=`qa-vector-v1` |
| 评分 | deterministic，factual_threshold=0.5；逐题factual方法为lexical_overlap，不是语义蕴含或人工法律评分 |
| 调用真实性 | 真实调用生产Magpie生成服务与SiliconFlow Embedding/Rerank接口，不是假数据、FakeLLM或离线替身 |

### 方案汇总

| 方案 | answered | answered_with_caveats | insufficient_evidence | error | retrieval_miss | model_error | citation_error | none | 平均耗时 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wiki_ssot | 3 | 16 | 17 | 4 | 31 | 4 | 5 | 0 | 19,081 ms |
| vector_rag | 8 | 13 | 12 | 7 | 32 | 7 | 0 | 1 | 19,774 ms |

平均维度分数（0到1）：

| 维度 | wiki_ssot | vector_rag | 备注 |
| --- | --- | --- | --- |
| factual_correctness | 0.3624 | 0.3551 | 40题平均 |
| cross_document_coverage | 0.4688 | 0.3375 | 40题平均 |
| evidence_support | 0.2866 | 0.1409 | 40题平均 |
| citation_location | 0.3046 | 0.1000 | 40题平均 |
| uncertainty_handling | 0.5188 | 0.5250 | 40题平均 |
| procedure_coverage | 0.8542 | 0.3542 | 仅8道fictional_case题平均 |
| scenario_fit | 0.6089 | 0.2587 | 仅8道fictional_case题平均 |

### 失败案例与限制

- 失败案例共79条：retrieval_miss 63、model_error 11、citation_error 5；reasoning_error与uncertainty_error均为0。其中wiki_ssot 40条均有错误类别（retrieval_miss 31、citation_error 5、model_error 4），vector_rag 39条失败（retrieval_miss 32、model_error 7），另1条vector_rag记录error_category=none。
- 11条model_error均为生成被截断：`finish_reason='length'`（max_tokens=4096）导致未能产出完整JSON答案，部分输出被丢弃，不当作回答，也不计为成功；它们在报告中按真实失败计入。wiki_ssot截断题为eval-001、eval-020、eval-027、eval-039；vector_rag截断题为eval-015、eval-019、eval-033、eval-035、eval-036、eval-038、eval-039。
- 5条citation_error均在wiki_ssot：eval-006（仅0.25的legal claims关联到预期证据）、eval-008、eval-011、eval-014、eval-032（存在无有效支持证据的claims）。
- Wiki检索路由与rerank：14道Wiki题进入hybrid通道（channels_used为hybrid 9道、graph+hybrid 5道）并实际触发rerank，14次均返回status=ok；其余26道仅走graph通道，未触发rerank；vector_rag基线使用专用raw-source向量端点，从不rerank。
- 向量基线配置：独立原始来源分块索引，chunk_size=800、chunk_overlap=100，91份文档共1,081个chunks，cosine_similarity检索，不混入关键词，也不回退hybrid；与Wiki索引的5,016个source chunks（900/100）不是同一分块。
- 评测执行批处理：正式评测代码在运行时对原始向量索引的嵌入请求按64条一批分批调用，原因是单次输入超过约700条时服务返回HTTP 500或超时。这是本次评测代码的执行方式，不能据此宣称生产检索路径已通过验证，也不应把vector_rag结果表述为已验证的生产检索表现。
- 可比性边界：两方案固定在同一已批准题库（含canonical dataset_sha256）、同一活动索引与revision、同一evaluation_today、同一生成模型与温度/max_tokens、同一确定性评分器下，仅在这些固定快照条件下可比；但检索路径本身不同（Wiki为graph/hybrid并在hybrid阶段启用rerank，vector_rag为原始来源800字分块、无rerank、无关键词或hybrid回退），因此差异反映整体管线差异而非单一变量消融。评分为确定性词面匹配，不是语义蕴含或法律专业质量结论。
- 质量结论：正式评测证明真实API调用链路可完成80次双方案运行并产出可审计报告，该次评测存在11次截断、大量检索未命中与引用失败，不能宣称达到生产可用或法律问答质量验收标准；评测后已实施相应修复（见第八节第4条），但尚未在新索引上重跑正式评测。

## 七、测试结果与验证限制

| 检查 | 命令 | 结果 |
| --- | --- | --- |
| 后端代理全套测试 | python -m pytest tests/backend -q --tb=short --timeout=300 | 含于全量Python套件（494 passed） |
| QA代理套件 | python -m pytest tests/qa -q --tb=short --timeout=240 | 含于全量Python套件（494 passed） |
| 倒置有效日期目标（主审独立复测） | 日期有效性回归目标测试 | 17 passed |
| 同步状态/active pointer目标（主审独立复测） | 同步状态/active pointer回滚目标测试 | 9 passed |
| chunk条号/段号错标专项（主审独立复测） | 错标chunk条号/段号发布阻断专项测试 | 28 passed |
| 真实语料读取（主审独立） | load_corpus(Settings()) | 91份source_docs、91份source chunk快照、5,016 chunks，通过 |
| 全量Python套件（最近代理记录） | python -m pytest -q --timeout=300 --disable-warnings --tb=short -p no:cacheprovider | 494 passed、158 warnings（含date test修复与评测失败修复回归后复跑） |
| SiliconFlow provider专项 | Embedding/Rerank目标测试 | 70 passed；真实SiliconFlow Embedding单条调用返回1024维；真实POST rerank调用启用，真实Wiki trace显示provider/model、candidate_count=16、returned_count=8、status=ok |
| 后端Wiki路由与编辑专项 | Wiki pages/page API测试 + Wiki编辑/分支PR API测试 | 6 passed + 10 passed；当前活动索引真实运行列表total=108，详情sources/src_ce59b6f49a9e正文38027字符/83 claims |
| 前端测试 | npm --prefix frontend test | 本轮文档更新前复跑：76 passed；Wiki浏览UI全中文，含“知识库/Wiki”导航 |
| 前端类型检查与构建 | npm --prefix frontend run typecheck；npm --prefix frontend run build | 本轮复跑均通过 |
| Wiki校验 | python -m backend.cli validate | 108页、0 issues |
| JSON评测题 | python -m qa.cli eval validate --dataset evaluation/questions.draft.json | 40 approved、0 pending、0 rejected、126 evidence、27道distinct-source多来源、valid；questions.approved.json与其当前内容一致 |
| CSV评测题 | python -m qa.cli eval validate --dataset evaluation/questions.draft.csv | 40 approved、0 pending、0 rejected、126 evidence、27道distinct-source多来源、valid；questions.approved.csv与其当前内容一致 |
| 正式双方案评测 | python -m qa.cli eval run --dataset evaluation/questions.approved.json --output data/tmp/eval/formal_run --approaches wiki_ssot,vector_rag --today 2026-12-19 | 已完成：run_id=8b2f34257653，80行真实结果；结果目录被.gitignore忽略、未提交；指标与失败见“六、正式双方案评测” |

QA生成回答测试使用FakeLLM、HashingEmbedder及合成语料；request.user profile岗位优先级仅由合成ASGI认证测试覆盖，未调用真实身份服务，本地没有真实登录系统或认证中间件。后端存储集成使用真实LadybugDB/LanceDB、临时Git仓库。当前活动索引使用真实LocalBackend + active LadybugDB/LanceDB + SiliconFlow BAAI/bge-m3（1024维）；本机实时服务运行在localhost:8000，前端运行在localhost:5173，问答生成已通过Magpie本机服务（http://127.0.0.1:3425/v1）配置为模型apikl-ai/deepseek-v4.1-flash-1214，真实query smoke使用该模型成功生成中文回答，但状态需逐请求准确表述：answered_with_caveats、insufficient_evidence、unknown_validity、unsupported_claim均曾出现，不能称通过法律问答质量验收。启用rerank后的真实问答有一条status=insufficient_evidence，来源中存在unknown validity与unsupported claims，仅说明API/rerank调用链路已测，不能视为回答通过；单问smoke不是正式评测。离线链路验证中，对短问“《中华人民共和国行政许可法》第三十二条规定了什么？”，Wiki-as-SSOT（WikiQAEngine）检索通道为provision_lookup和graph，可找到1条原始证据（source_id=src_ce59b6f49a9e、provision_number=第三十二条、chunk_id=chk_4a5e3459a03b，excerpt来自源chunk）；生成质量未验证。纯向量基线（Vector RAG baseline）使用专用raw-source向量端点，保持不rerank，空结果不回退关键词或hybrid。旧版第三十二条历史日期状态仍有unknown边界。自动化测试不等于真实模型或法律专业质量验收；chunk条号/段号错标发布阻断与交通元数据官方效力核验已完成；SiliconFlow API已恢复可调用，BAAI/bge-m3真实单条Embedding调用返回1024维并用于重建活动索引；BAAI/bge-reranker-v2-m3真实POST rerank调用启用（OKW_RERANK_ENABLED=true、OKW_RERANK_PROVIDER=siliconflow），rerank仅用于Wiki hybrid阶段且fail_closed。正式双方案评测已完成（run_id=8b2f34257653，2026-12-19完成），40道题均为approved（用户于2026-12-19T07:03:06Z确认人工审核通过），质量结果未通过验收，详见“六、正式双方案评测”。

## 八、仍需完成

1. 数据提交与活动索引发布已完成（master数据提交64bacbb，活动索引idx-20261219-082148-64bacbb，覆盖91源与108个Wiki页面）；仍需针对交通题做独立检索验证；其后文档与评测状态提交不改变索引内容。
2. 将宿主登录系统的认证中间件接入FastAPI，为request.user注入用户档案并端到端验证岗位读取（当前profile优先级仅由合成ASGI认证测试覆盖）；本地OKW_USER_ROLE只作开发兜底。
3. 40道题与126条证据已由用户在本会话中确认人工审核通过并记录approved状态（reviewer=human-review-confirmed为审计值）；如后续修改题目、参考答案、证据或语料revision，应重新完成人工审核并更新reviewer/reviewed_at，不能仅凭旧授权继续复用。
4. 正式双方案评测已完成（run_id=8b2f34257653），报告仅保存在被.gitignore忽略的`data/tmp/eval/formal_run/`，未提交；结果暴露11次生成截断、63条retrieval_miss与5条citation_error，当前系统尚未通过法律问答质量验收，不能宣称达到生产或法律问答质量。评测运行于重建跨来源页面之前的活动索引idx-20261219-043435-35bbae4（91页）；新索引idx-20261219-082148-64bacbb（108页）尚未重跑对比。评测后已针对检索未命中、citation_error和截断问题实施修复（默认max_tokens=8192与截断后×2重试一次、提示词证据摘录截断至800字符并去重、RELATION_PATTERNS收紧避免口语题误入纯graph路由、graph路由后始终由hybrid补充、fictional_case始终保留hybrid补充、概念页查询相关度过滤、图证据与问题词面相关度过滤、hybrid无结果时回退graph、向量基线按“第X条”边界分块并输出provision_numbers元数据、无支持证据claim的修复重试、evidence_support按实质证据引用计算并将预期证据覆盖保留在claims_with_expected_evidence明细与citation_location/cross_document_coverage中）；修复后全量Python套件494项通过。仍需在同一已批准题库与语料revision（当前活动索引idx-20261219-082148-64bacbb）上重跑正式双方案评测以确认改进幅度；修复后尚未重跑正式评测，第六节历史数字保持不变。2026-12-19在活动索引idx-20261219-082148-64bacbb上对40道已批准题做过一次仅检索（不调用生成模型）抽查：39题成功（eval-014因SiliconFlow Embedding接口返回HTTP 400未完成），期望证据匹配均值0.4817，完全覆盖8题、部分覆盖24题、零覆盖7题（eval-009、eval-010、eval-016、eval-017、eval-019、eval-038、eval-040）；通道分布为仅hybrid 22题、concept_pages+graph+hybrid 15题、graph+hybrid 2题。该抽查只衡量检索命中，不含生成与评分，替代不了正式双方案评测。向量评测代码中的64条批处理仅是本次执行方式，不代表生产检索实现已验证。
5. 已建立data/catalog/entities.yaml并编译出7个Concept、8个Procedure、2个Scenario跨来源页面；活动索引idx-20261219-082148-64bacbb含Concept 16、Procedure 17、Scenario 2个节点。正式评测运行于重建前索引，尚未在新索引上重跑；仍需验证concept/procedure检索与多来源办事页面的问答效果。
