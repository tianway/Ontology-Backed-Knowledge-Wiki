# 本地运维手册（Windows PowerShell）

本文按当前仓库命令和工作区状态说明环境配置、来源导入、Wiki编译、索引同步、故障恢复与问答评测。

## 1. 环境要求

- Python 3.12或更高版本，当前验证版本为3.12.5。
- Node.js 20或更高版本及npm。
- Git。
- Python依赖从requirements.txt安装。

    python -m pip install -r requirements.txt

Windows环境兼容版本见requirements.txt，包括rapidocr-onnxruntime 1.4.4、onnxruntime 1.20.1、real-ladybug 0.15.3、LanceDB 0.42.1和pyarrow 26.0.1。

## 2. 环境配置

在仓库根目录执行：

    Copy-Item .env.example .env
    $env:PYTHONPATH = "src"

按需配置OKW_LLM_*、OKW_EMBEDDING_*、存储路径、服务端口和OCR参数。不要提交.env或密钥。SiliconFlow密钥保存在被.gitignore忽略的本机.env中，不得暴露或提交。SiliconFlow API已恢复可调用：BAAI/bge-m3真实单条Embedding调用返回1024维，已由OKW_EMBEDDING_PROVIDER=siliconflow配置并用于重建活动索引；BAAI/bge-reranker-v2-m3已通过真实POST rerank调用并启用OKW_RERANK_ENABLED=true、OKW_RERANK_PROVIDER=siliconflow。local_hash是离线确定性嵌入，仅适合验证管线，不能替代语义检索模型。

检查环境和活动索引：

    python -m backend.cli doctor
    python -m backend.cli status

当前活动索引idx-20261219-082148-64bacbb基于revision 64bacbb9557148cb15570e07d7128a34b4d412d0（短64bacbb，数据提交）构建并已发布，包含91个source_id、108个Wiki页面、5,016个source chunks和4,414条provisions，使用real-ladybug 0.15.3、LanceDB 0.42.1及SiliconFlow BAAI/bge-m3 1024维嵌入。代码、目录、Wiki与评测题已提交到 master（数据提交 64bacbb）；其后仅文档与评测结果提交不改变索引内容，当前状态以 python -m backend.cli status 为准。91份来源metadata的parse_status均为ok且没有index_status字段；jobs中91条parsed、1条failed，jobs的index_status为91条pending、1条failed，是任务历史状态，活动索引以active_index.source_ids/version为准。SiliconFlow API已恢复可调用：BAAI/bge-m3真实单条Embedding调用返回1024维，已由OKW_EMBEDDING_PROVIDER=siliconflow配置并用于重建活动索引；BAAI/bge-reranker-v2-m3已通过真实POST rerank调用并启用OKW_RERANK_ENABLED=true、OKW_RERANK_PROVIDER=siliconflow，真实Wiki请求trace显示provider/model、candidate_count=16、returned_count=8、status=ok；rerank仅用于Wiki hybrid阶段，纯raw source Vector RAG baseline保持不rerank，失败模式为fail_closed。交通元数据官方效力核验已完成：道路交通安全法(2021修正) effective_from更正为2021-04-29、validity_status由amended更正为effective（8章124条），第157号令与第146号令均由unknown更正为effective，GB 19522-2024保持effective，醉驾意见缺官方效力登记保留unknown；所有更正均有官方来源、跨文件一致，backend.cli validate为108页、0 issues。本机问答生成已通过Magpie本机服务（http://127.0.0.1:3425/v1）配置为模型apikl-ai/deepseek-v4.1-flash-1214，真实query smoke使用该模型成功生成中文回答，但状态需逐请求准确表述：answered_with_caveats、insufficient_evidence、unknown_validity、unsupported_claim均曾出现，不能称通过法律问答质量验收；启用rerank后的真实问答有一条status=insufficient_evidence，来源中存在unknown validity与unsupported claims，仅说明API/rerank调用链路已测，不能视为回答通过。未配置Git远端。正式双方案评测已于2026-12-19完成（run_id=8b2f34257653），结果保存在被.gitignore忽略的`data/tmp/eval/formal_run/`，未提交，详见第9节与docs/POC_REPORT.md第六节。

## 3. 启动后端与前端

启动后端：

    $env:PYTHONPATH = "src"
    python -m backend.cli serve --host 127.0.0.1 --port 8000

开发前端：

    cd frontend
    npm install
    npm run dev

前端测试和生产构建：

    npm test
    npm run typecheck
    npm run build

如果frontend/dist已经构建，FastAPI会在根路径提供静态页面。当前本机实时服务运行在localhost:8000，前端开发服务运行在localhost:5173；前端本轮文档更新前复跑：76项测试通过，历史记录中的类型检查与生产构建已通过；Wiki浏览UI已全中文，提供“知识库/Wiki”导航并支持列表与详情加载活动索引页面。

## 4. 官方来源发现与下载

自动下载只允许config/source_allowlist.yaml中的域名，并会检查重定向目标。配置LLM后可运行：

    $env:PYTHONPATH = "src"
    python -m backend.cli discover --topic "主题" --max-candidates 8 --output data/tmp/candidates.json
    python -m backend.cli download --candidates data/tmp/candidates.json --compile --no-auto-commit --no-auto-sync

也可以下载白名单中的官方URL：

    python -m backend.cli download "https://www.shaanxi.gov.cn/来源文件.pdf" --compile --no-auto-commit --no-auto-sync

下载和解析失败会记录在导入清单中，失败任务可以重试。HTML网页不能作为法规原件直接导入，需导入可追溯的PDF、DOCX、Markdown或TXT原文。

## 5. 本地文件导入

支持PDF、DOCX、Markdown和TXT。扫描PDF可启用OCR，解析结果保留页码、条号和段落位置。

    python -m backend.cli import-file "资料.pdf" --jurisdiction shaanxi --compile --no-auto-commit --no-auto-sync
    python -m backend.cli import-dir "资料目录" --recursive --title-from-stem --compile --no-auto-commit --no-auto-sync

Web界面也提供上传入口。effective_to必须晚于effective_from；倒置或相等日期会在持久化前被拒绝（上传返回HTTP 422，CLI与重试路径同样报错且不改写清单），该修复已交付，主审独立复测17项目标测试通过。相同SHA-256内容会去重；失败任务可通过命令行或API重试。

查看最近导入任务：

    python -m backend.cli imports --limit 100

GET /api/imports默认返回50条，limit上限500。当前导入清单updated_at=2026-12-19T07:13:26Z，共92条job：91条来源解析成功（来源metadata的parse_status=ok且没有index_status字段），另有1条先前下载失败记录；jobs中91条parsed、1条failed，jobs的index_status为91条pending、1条failed。imports.jobs的index_status是任务历史状态，不能据此判断未发布；活动索引以active_index.source_ids/version为准。当前活动索引idx-20261219-082148-64bacbb已包含全部91个source_id、108个Wiki页面、5,016个source chunks和4,414条provisions。

## 6. Wiki编译与校验

    python -m backend.cli compile
    python -m backend.cli validate

编译摘要写入data/manifests/compile_summary.json和compile_summary.md。当前有91份成功解析来源、5,016个chunks、4,414条provisions和91个来源页；data/catalog/entities.yaml已建立并编译出7个Concept、8个Procedure和2个Scenario跨来源页面，活动索引中已有Concept 16、Procedure 17、Scenario 2个节点（对应7个Concept页、8个Procedure页、2个Scenario页）。

## 7. Git规则、同步和全量重建

sync和rebuild只从合并到主分支的Git revision生成活动索引。先提交审核过的代码、data/sources、data/manifests和data/wiki，再同步：

    git add src config tests data/sources data/wiki data/manifests/imports.json data/manifests/import_manifest.md
    git commit -m "更新知识库来源"
    git merge <reviewed-branch>
    python -m backend.cli sync --revision HEAD

全量重建：

    python -m backend.cli rebuild --revision HEAD

不要提交.env、data/indexes、data/tmp、.imports.lock或data/sync。索引是可由合并revision重建的派生投影。数据提交64bacbb已发布91源语料、目录（data/catalog/entities.yaml）与108个Wiki页面及活动索引；其后文档与评测状态提交不改变索引内容。同步失败时应保留旧索引，并可在修复后重试。同步状态/active pointer失败回滚已有补强测试，主审目标复测9项通过；首次发布失败不留下活动指针，成功状态写入失败时恢复旧active.json。

前端“场景本体”页面的“应用本体并重建索引”会执行同样的闭环。它针对当前工作区编译，不要求先提交 Git revision；编译、投影或校验失败时继续保留旧本体和旧索引。

主分支默认自动识别main或master，也可通过OKW_GIT_MAIN_BRANCH指定。OKW_ALLOW_UNMERGED默认关闭，未合并revision不得发布。

Wiki编辑API（PUT /api/wiki/page 与 POST /api/wiki/page/sync）按是否配置Git远端区分：配置了远端时强制走分支/PR流程，不会直接提交到主分支；位于主分支（或detached HEAD）时会自动创建并切换到 wiki-edit/<页面>-<时间戳> 编辑分支，修改只提交到该分支，需通过Pull Request将该分支合并到主分支后，再在主分支上调用 POST /api/wiki/page/sync 或 POST /api/sync/run 发布活动索引。未检测到远端且位于主分支时，修改直接提交到主分支，并在auto_sync开启时同步发布活动索引。任何情况下未合并到主分支的修订版本发布都返回409 WIKI_EDIT_MERGE_REQUIRED，发布校验仍只接受已合并的revision。

## 8. 同步故障排查

1. 运行python -m backend.cli status，检查target_revision、active_revision、错误阶段和can_retry。
2. 运行python -m backend.cli doctor，检查图数据库、向量库、Git分支、白名单和活动索引。
3. 检查原件哈希、chunks.json、provisions.json与Wiki页面条号和位置是否一致。后端chunk条号/段号错标发布阻断已修复，主审独立专项复测28项通过；发布仍会校验chunk条号/段号等来源快照一致性，发现错标会阻断同步并保留旧索引。
4. 修复后通过POST /api/sync/retry或重新运行sync。不要手工把active.json指向未经验证的版本。

## 9. 问答与评测

单题问答：

    $env:PYTHONPATH = "src"
    python -m qa.cli answer --question "许可申请材料不齐怎么办？" --approach wiki
    python -m qa.cli answer --question "某历史日期适用什么规定？" --approach wiki --date 2020-06-01
    python -m qa.cli answer --question "某工作场景如何处理？" --approach wiki --case

校验JSON和CSV评测集：

    python -m qa.cli eval validate --dataset evaluation/questions.draft.json
    python -m qa.cli eval validate --dataset evaluation/questions.draft.csv

题库有40道公安机关岗位日常场景中文题、126条来源证据和27道按至少两个不同source_id计算的多来源题（eval032删除不适用的陕西来源后由旧124/28更新；类别为provision_lookup 11、concept 1、version_comparison 4、cross_document 8、multi_hop 8、fictional_case 8）。用户于2026-12-19T07:03:06Z在本会话中确认40道评测题人工审核通过并可作为正式评测集；40道现均为approved（0 pending、0 rejected），reviewer=human-review-confirmed为审计值，不代表具体个人身份，reviewed_at=2026-12-19T07:03:06Z；evaluation/questions.approved.json/.csv已存在且当前与questions.draft.json/.csv逐字节一致。JSON与CSV validate均valid且一致，excerpt/source/offset独立核对126条无问题；后续如修改题目、参考答案、证据或语料revision，应重新履行人工审核并更新reviewer/reviewed_at。metadata.target_user_role表示离线评测时模拟的岗位。问答岗位是回答表达与组织侧重点，不用于权限控制，按优先级解析：有效的已认证request.user profile岗位 > 请求体顶层可选user_role（13个支持token之一，省略、null、空串或未知值按未提供处理） > OKW_USER_ROLE本地开发兜底 > 无岗位；已认证用户没有有效岗位时继续按后续优先级解析。客户端自选岗位是允许的表达侧重点，不影响问题正文、检索参数、法条、证据和引用，也不从自由文本解析岗位。前端提供13项中文岗位选择器，默认不指定；选择后作为独立顶层user_role字段发送，清空后省略。当前本机仍无真实登录系统或认证中间件，request.user profile优先级仅由合成ASGI认证测试覆盖；OKW_USER_ROLE仅作单人本地调试兜底。

正式双方案评测已于2026-12-19完成（run_id=8b2f34257653，UTC 07:48:46至08:14:45，evaluation_today=2026-12-19；canonical dataset_sha256=`6b8aefa522a1a686557155022c96b4b0b151a0ddca6500dccdaa4df3a733c93f`；评测运行时的活动索引idx-20261219-043435-35bbae4、revision 35bbae4a4d7da2a0dfa5bb0b9c39477520856022（91页；其后活动索引已重建为idx-20261219-082148-64bacbb，108页，尚未在该新索引上重跑评测）；80行结果）。报告仅保存在被.gitignore忽略的`data/tmp/eval/formal_run/`（evaluation_report.json、run_config.json、per_question_results.csv），未提交。结果：wiki_ssot为answered 3、answered_with_caveats 16、insufficient_evidence 17、error 4，平均factual 0.3624、cross_doc 0.4688、evidence 0.2866、citation 0.3046、uncertainty 0.5188、procedure 0.8542、scenario 0.6089；vector_rag为answered 8、answered_with_caveats 13、insufficient_evidence 12、error 7，平均factual 0.3551、cross_doc 0.3375、evidence 0.1409、citation 0.1000、uncertainty 0.5250、procedure 0.3542、scenario 0.2587。79条失败为retrieval_miss 63、model_error 11、citation_error 5，reasoning/uncertainty错误均为0；11条model_error均为finish_reason='length'（max_tokens=4096）导致的生成截断，部分输出被丢弃并按真实失败计入。Wiki方案14道题进入hybrid通道并触发rerank且全部status=ok，其余26道仅走graph不重排；vector_rag从不重排。正式评测代码在运行时对原始向量索引嵌入按64条一批分批调用（单次超过约700条时服务返回HTTP 500或超时），这只是评测执行方式，不能据此宣称生产检索路径已验证。当前系统存在11次截断、63条检索未命中与5条引用失败，不能宣称达到生产可用或法律问答质量验收标准。如需重跑（仅在题目/语料变更并重新审核后），使用：

    python -m qa.cli eval run --dataset evaluation/questions.approved.json --output data/tmp/eval/formal_run --approaches wiki_ssot,vector_rag --today 2026-12-19

本机实时服务当前运行在localhost:8000，前端运行在localhost:5173；问答生成已通过Magpie本机服务（http://127.0.0.1:3425/v1）配置为模型apikl-ai/deepseek-v4.1-flash-1214，真实query smoke使用该模型成功生成中文回答，但状态需逐请求准确表述：answered_with_caveats、insufficient_evidence、unknown_validity、unsupported_claim均曾出现，不能称通过法律问答质量验收；启用rerank后的真实问答有一条status=insufficient_evidence，来源中存在unknown validity与unsupported claims，仅说明API/rerank调用链路已测，不能视为回答通过；单问smoke也不是正式评测。自动化问答回归仍使用FakeLLM和合成语料；正式评测为真实Magpie与SiliconFlow接口调用；活动索引使用SiliconFlow BAAI/bge-m3 1024维嵌入。SiliconFlow API已恢复可调用：BAAI/bge-m3真实单条Embedding调用返回1024维，已由OKW_EMBEDDING_PROVIDER=siliconflow配置并用于重建活动索引；BAAI/bge-reranker-v2-m3已通过真实POST rerank调用并启用OKW_RERANK_ENABLED=true、OKW_RERANK_PROVIDER=siliconflow，真实Wiki请求trace显示provider/model、candidate_count=16、returned_count=8、status=ok；rerank仅用于Wiki hybrid阶段，纯raw source Vector RAG baseline保持不rerank，失败模式为fail_closed。离线链路验证中，Wiki-as-SSOT（WikiQAEngine）检索通道为provision_lookup和graph，可找到1条原始证据（source_id=src_ce59b6f49a9e、provision_number=第三十二条、chunk_id=chk_4a5e3459a03b，excerpt来自源chunk）；生成质量未验证，不能作为质量验收。纯向量基线（Vector RAG baseline）使用专用raw-source向量端点，空结果不回退关键词或hybrid；当前活动索引上的召回表现未作为质量结论。旧版第三十二条历史日期状态仍有unknown边界。

## 10. 当前验证计数与未完成项

- 全量Python套件494项通过、158 warnings（最近代理记录，含date test修复与评测失败修复回归后复跑）；SiliconFlow Embedding/Rerank provider专项70项通过；后端Wiki路由专测6项与Wiki编辑API专测10项通过。主审独立复测：倒置有效日期目标17项、同步状态/active pointer目标9项、chunk条号/段号错标专项28项均通过；真实load_corpus(Settings())独立读取并通过91份source_docs、91份source chunk快照和5,016个chunks。
- 前端本轮文档更新前复跑：76项测试通过；历史记录中的类型检查与生产构建已通过；Wiki浏览UI已全中文，提供“知识库/Wiki”导航并支持列表与详情加载活动索引页面；Wiki校验108页、0 issues；Wiki REST接口真实运行列表total=108，详情sources/src_ce59b6f49a9e返回《行政许可法》来源正文38027字符/83 claims。
- 交通元数据官方效力核验已完成：道路交通安全法(2021修正) effective_from由2004-05-01更正为2021-04-29、validity_status由amended更正为effective（8章124条），第157号令与第146号令由unknown更正为effective，GB 19522-2024保持effective，醉驾意见缺官方效力登记保留unknown；均有官方来源且对应source/meta/manifest/Wiki跨文件一致。
- 正式双方案评测已完成（run_id=8b2f34257653，2026-12-19，真实Magpie+SiliconFlow调用，80行结果；运行于重建跨来源页面之前的活动索引idx-20261219-043435-35bbae4，新索引idx-20261219-082148-64bacbb尚未重跑）；报告仅在被.gitignore忽略的`data/tmp/eval/formal_run/`，未提交。wiki_ssot为answered 3、answered_with_caveats 16、insufficient_evidence 17、error 4；vector_rag为answered 8、answered_with_caveats 13、insufficient_evidence 12、error 7；79条失败为retrieval_miss 63、model_error 11、citation_error 5，11条model_error均为finish_reason='length'（max_tokens=4096）导致的生成截断并按真实失败计入。当前系统不能宣称通过生产或法律问答质量验收；40道评测题40 approved（用户于2026-12-19T07:03:06Z确认人工审核通过，reviewer=human-review-confirmed为审计值）、126条证据、27道按至少两个不同source_id计算的多来源题；request.user profile岗位优先级仅由合成ASGI认证测试覆盖，本地没有真实登录系统或认证中间件。自动化测试与合成fixture不能证明真实法律回答质量；本机Magpie真实接口使用模型apikl-ai/deepseek-v4.1-flash-1214成功生成中文回答，但状态需逐请求准确表述，answered_with_caveats、insufficient_evidence、unknown_validity、unsupported_claim均曾出现，不能写作质量通过；启用rerank后的真实问答有一条status=insufficient_evidence且来源含unknown validity/unsupported claims，仅说明API/rerank调用链路已测。活动索引使用SiliconFlow BAAI/bge-m3 1024维嵌入；BAAI/bge-reranker-v2-m3已通过真实POST rerank调用并启用（OKW_RERANK_ENABLED=true、OKW_RERANK_PROVIDER=siliconflow），正式评测中14道Wiki题触发rerank且均status=ok，其余26道仅走graph路由不重排，rerank仅用于Wiki hybrid阶段且fail_closed；正式评测代码对原始向量索引嵌入按64条一批运行时调用，不代表生产检索路径已验证。
