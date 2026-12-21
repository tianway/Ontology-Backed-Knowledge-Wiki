# 前端与后端 API 契约

本文说明本地Web界面使用的FastAPI接口、主要请求和响应字段。默认API前缀为/api，可由VITE_API_PREFIX配置。开发模式通过VITE_API_PROXY_TARGET将请求代理至本地后端。

## 健康状态与活动索引

- GET /health和GET /api/health：健康检查接口。
- GET /api/status：返回service_status、active_index、sync、同步history和config_warnings。
- GET /api/sync/status：返回sync、active_index和同步history。

活动索引元数据包含index_version、wiki_revision、source_ids、图/向量存储引擎、嵌入配置和数量。当前本机活动索引idx-20261219-082148-64bacbb基于revision 64bacbb9557148cb15570e07d7128a34b4d412d0（短64bacbb，master HEAD）构建并已发布，包含91个source_id、108个Wiki页面、5,016个source chunks和4,414条provisions，使用real-ladybug 0.15.3、LanceDB 0.42.1和SiliconFlow BAAI/bge-m3 1024维嵌入。代码、目录、Wiki与评测题已提交到 master（数据提交 64bacbb）；其后仅文档与评测结果提交不改变索引内容，当前状态以 python -m backend.cli status 为准。SiliconFlow API已恢复可调用：BAAI/bge-m3真实单条Embedding调用返回1024维，已由OKW_EMBEDDING_PROVIDER=siliconflow配置并用于重建活动索引；BAAI/bge-reranker-v2-m3已通过真实POST rerank调用并启用OKW_RERANK_ENABLED=true、OKW_RERANK_PROVIDER=siliconflow，真实Wiki请求trace显示provider/model、candidate_count=16、returned_count=8、status=ok。Rerank仅用于Wiki hybrid阶段，纯raw source Vector RAG baseline保持不rerank，失败模式为fail_closed。SiliconFlow密钥保存在被.gitignore忽略的本机.env，不得在文档或接口中暴露。91份来源metadata的parse_status均为ok且没有index_status字段；jobs的index_status是任务历史状态（91 pending、1 failed），当前发布状态以active_index.source_ids/version为准，不能依据index_status判断。交通元数据官方效力核验已完成（道路交通安全法2021修正、第157号令、第146号令更正均有官方来源且跨文件一致，GB 19522-2024保持effective，醉驾意见保留unknown）。

### 登录用户与岗位上下文

POST /api/query 可选顶层字段 user_role，值为13个受支持岗位token之一：police_office_staff、police_case_leader、police_legal_review、frontline_police、traffic_police、public_security_service_window、public_information_officer、government_data_officer、police_procurement、police_training、police_legal_supervision、public_security_licensing、police_case_handler。后端按以下优先级解析回答表达岗位：1) ASGI认证中间件注入的已认证 request.user profile 中的有效岗位（role或user_role字段）；2) 请求体顶层 user_role；3) OKW_USER_ROLE 本地开发兜底；4) 无岗位。已认证用户没有有效岗位时，继续按请求体 user_role、OKW_USER_ROLE 顺序解析。省略、null、空串或未知值按未提供处理；仅读取请求体顶层 user_role，嵌套 options、查询参数、普通请求头和问题自由文本均不作为岗位来源，也不从自由文本解析岗位。岗位仅用于调整回答的措辞与组织侧重点，不是权限控制依据，不改变问题正文、检索参数、法条、证据或引用。当前仓库没有集成登录页面、账户系统或认证中间件，也没有真实登录服务；request.user profile 优先级目前仅由合成ASGI认证测试覆盖。OKW_USER_ROLE仅作单人本地调试兜底，不作为线上鉴权；评测题metadata.target_user_role是模拟岗位，不代表真实登录身份。前端提供13项中文岗位选择器，默认不指定；选择后以独立顶层 user_role 字段发送，清空后省略。

同步状态包括idle、running、succeeded、failed、uninitialized和unknown。图与向量投影均成功后才切换活动索引。成功状态写入失败时恢复旧active.json；首次发布失败时不留下活动指针。同步状态/active pointer失败回滚已有补强测试，主审目标复测9项通过。

## 问答

POST /api/query 接受JSON对象：

    {
      "question": "许可申请材料不齐时怎么办？",
      "mode": "compare",
      "as_of_date": null,
      "is_fictional_case": false,
      "top_k": 8,
      "user_role": "police_legal_review"
    }

mode支持wiki、vector_baseline和compare。顶层可选字段user_role用于指定回答表达岗位，取值与优先级见“登录用户与岗位上下文”，省略时不发送。as_of_date使用YYYY-MM-DD，用于指定历史适用日期；不提供时按当前有效法规检索。对旧版《中华人民共和国行政许可法》第三十二条的历史日期查询，效力状态仍有unknown边界，响应需保留unknown_validity提示。

主要响应字段：

- answer：经证据支持性检查后的摘要。
- status：answered、answered_with_caveats、insufficient_evidence、conflict或error。
- validity_notice：current_effective、historical_as_of_日期、insufficient_evidence、conflict或unknown_validity。
- claims：逐条结论，包含confidence、validity_status、section、requires_verification和evidence。
- evidence：来源ID、法规名、条号、官方URL、位置、原文摘录和效力状态。
- notices、uncertainty_flags、conflicts：不确定性、证据缺口和冲突。
- retrieval_trace、index_metadata：检索方式、索引版本和Wiki revision。
- baseline_comparison：compare模式下的向量基线回答。

零引用、无效引用和无实质证据的声明不能作为确定结论。摘要与claim会执行确定性词面及数字核验，无法核实时回退到受支持内容。该规则不是语义蕴含验证。

本机实时应用当前运行在localhost:8000，前端运行在localhost:5173；问答生成已通过Magpie本机服务（http://127.0.0.1:3425/v1）配置为模型apikl-ai/deepseek-v4.1-flash-1214，真实query smoke使用该模型成功生成中文回答，但状态需逐请求准确表述：answered_with_caveats、insufficient_evidence、unknown_validity、unsupported_claim均曾出现，不能称通过法律问答质量验收。启用rerank后的真实问答有一条status=insufficient_evidence，来源中存在unknown validity与unsupported claims，仅说明API/rerank调用链路已测，不能视为回答通过；单问smoke不是正式评测。活动索引使用SiliconFlow BAAI/bge-m3 1024维嵌入；BAAI/bge-reranker-v2-m3已通过真实POST rerank调用并启用（OKW_RERANK_ENABLED=true、OKW_RERANK_PROVIDER=siliconflow），真实Wiki请求trace显示provider/model、candidate_count=16、returned_count=8、status=ok；rerank仅用于Wiki hybrid阶段，纯raw source Vector RAG baseline保持不rerank，失败模式为fail_closed。自动化QA回归仍使用FakeLLM与合成语料。对许可法第三十二条的离线链路验证中，Wiki-as-SSOT（WikiQAEngine）检索通道为provision_lookup和graph，可找到1条原始证据（source_id=src_ce59b6f49a9e、provision_number=第三十二条、chunk_id=chk_4a5e3459a03b，excerpt来自源chunk）；该离线用例的临时确定性FakeLLM虚构claim未被证据支持，最终status=answered_with_caveats并带unsupported_claim，生成质量未验证。纯向量基线（Vector RAG baseline）使用专用raw-source向量端点，空结果不回退关键词或hybrid；当前活动索引上的召回表现未作为质量结论。旧版第三十二条历史日期状态仍有unknown边界。该smoke与自动化测试不代表真实法律问答质量评测。40道评测题已由用户于2026-12-19T07:03:06Z在本会话中确认人工审核通过并为approved，正式双方案评测已于2026-12-19完成（run_id=8b2f34257653，真实Magpie+SiliconFlow调用，80行结果；wiki_ssot为answered 3、answered_with_caveats 16、insufficient_evidence 17、error 4，vector_rag为answered 8、answered_with_caveats 13、insufficient_evidence 12、error 7；79条失败为retrieval_miss 63、model_error 11、citation_error 5，其中11条为finish_reason='length'截断并按真实失败计入）。报告仅保存在被.gitignore忽略的`data/tmp/eval/formal_run/`，未提交；正式评测中14道Wiki题触发SiliconFlow BAAI/bge-reranker-v2-m3重排且均status=ok，其余26道走graph路由不重排，vector_rag不重排；评测代码对原始向量索引嵌入按64条一批运行时调用，不代表生产检索已验证。当前系统存在大量检索/引用失败与生成截断，不能宣称达到生产或法律问答质量验收标准。

## 本地文件上传与导入

POST /api/import/upload使用multipart/form-data。file必需，支持PDF、DOCX、Markdown和TXT。可选字段包括title、issuing_authority、official_url、publication_date、validity_status、jurisdiction、effective_from、effective_to、document_type和rationale。effective_to不晚于effective_from时，服务在持久化前返回HTTP 422；倒置日期修复已交付，主审独立复测17项目标测试通过，CLI与重试路径同样拒绝倒置或相等日期且不改写清单。

GET /api/imports默认返回50项，limit最大500。当前清单updated_at=2026-12-19T07:13:26Z，有91份解析成功来源和1条历史失败任务（共92条job）。活动索引idx-20261219-082148-64bacbb已包含全部91个source_id、108个Wiki页面、5,016个source chunks和4,414条provisions。91份来源metadata的parse_status均为ok且当前没有index_status字段；jobs中91条parsed、1条failed，jobs的index_status为91条pending、1条failed，是任务历史状态，不是当前发布状态；活动索引以active_index.source_ids/version为准。代码、目录、Wiki与评测题已提交到 master（数据提交 64bacbb）；其后仅文档与评测结果提交不改变索引内容。

POST /api/imports/{job_id}/retry可重试失败任务。任务响应包含job_id、source_id、parse_status、ocr_status、index_status、错误、警告、Wiki路径和版本信息。其中index_status是任务历史状态，不代表当前发布状态；当前91条parsed job的index_status为pending、1条failed job为failed；当前活动索引以active_index.source_ids/version为准。

## Wiki 页面

- GET /api/wiki/pages：列出或搜索活动索引中的Wiki页面，支持query、page_type、limit、offset参数；返回items、total、index_version和wiki_revision。
- GET /api/wiki/page?page_id=<页面ID>：返回指定页面的标题、类型、路径、frontmatter、body、wikilinks、claims、index_version和wiki_revision；page_id为空时返回校验错误。

### Wiki 编辑与分支/PR 规则

- PUT /api/wiki/page：请求体包含page_id、body（仅Markdown正文；frontmatter与okw:generated区块只读）、可选commit_message、sync、expected_sha256。保存只写入工作区；sync=true时提交被编辑页面：配置了Git远端时提交到编辑分支（位于主分支或detached HEAD时自动创建并切换到wiki-edit/<页面>-<时间戳>分支），不会直接提交到主分支，也不会直接发布活动索引（pull_request_required=true）；未检测到Git远端且位于主分支时直接提交主分支，并在auto_sync开启时同步发布活动索引（status=published，pull_request_required=false）。响应包含branch、pull_request_required、commit、sync与warnings。
- POST /api/wiki/page/sync（或POST /api/wiki/page/{page_id}/sync）：页面有未提交修改时按上述规则提交（有远端时提交到编辑分支并返回status=committed，需Pull Request合并；无远端且在主分支时直接提交主分支并发布）；当前分支不是主分支时返回409 WIKI_EDIT_MERGE_REQUIRED；位于主分支且修改已合并时，同步主分支HEAD并发布活动索引（status=published）。

如需浏览源页面，page_id可使用sources/<source_id>形式（也可传source_id或Wiki路径前缀）。当前活动索引真实运行列表total=108，详情sources/src_ce59b6f49a9e返回《行政许可法》来源正文38027字符/83 claims。后端Wiki路由专项测试6项与Wiki编辑API专测10项通过；前端Wiki浏览UI已全中文，提供“知识库/Wiki”导航并支持列表与详情加载活动索引页面，本轮文档更新前复跑76项测试通过，历史记录中的类型检查与生产构建已通过。

## Git同步与重建

- POST /api/sync/run：同步允许发布的已合并Git revision，可指定revision和rebuild。
- POST /api/sync/retry：重试失败同步。
- POST /api/rebuild：对允许发布的合并revision执行全量重建。
- POST /api/ontology/candidates/{ontology_id}/approve：批准候选本体。默认会先按新本体强制编译 Wiki，再从当前工作区全量重建图谱与向量索引，全部成功后才完成本体应用；请求体传 apply: false 时仅执行兼容性的本体激活流程。应用失败时恢复原活动本体、Wiki 工作区和活动索引。

不能通过API参数或main_branch覆盖绕过未合并revision发布限制。错误响应包含error_code、stage、detail和HTTP状态码。

## 场景分析

结构化场景分析使用applicable_basis、key_facts、facts_to_verify、procedure_requirements、available_courses_of_action和concrete_steps六个区块。未核实事实须标明待核实。
