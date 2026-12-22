# 空知识库首次使用

1. 状态是 uninitialized，打开产品看到“创建知识库”，没有资料、本体、来源站点、候选或预置评测题。
2. 创建知识库。创建者拥有管理权，按需添加成员、审核者和读者。
3. 上传 PDF、DOCX、TXT 或 Markdown。任务持续显示解析状态，文档版本、位置与摘要绑定在一个知识库内。
4. 手工定义或导入本体，验证类型、属性和关系约束并保存草稿，另一审核者确认差异后发布本体版本。
5. 针对选择的文档启动实体关系抽取。AI 结果进入候选区。逐项修改、拒绝或确认后方可加入知识草稿。
6. 生成/编辑有证据链接的 Wiki 页面，保存带基准 revision 的草稿，再由审核者确认差异。
7. 发布任务冻结本体、资料、页面、图和检索设置。只有全校验通过才切换 active version。失败显示诊断并继续服务旧版本。
8. 点击答案引用可跳转到该资料版本的页、段、字符区间。修改知识再发布，审阅并单独回滚历史版本。
9. 空库问答返回先导入与发布的提示且不请求模型。没有相关证据时明确指出缺口。


## Docker Compose 安装

1. 安装 Docker Engine / Docker Desktop 与 Compose v2。
2. 复制 .env.example 为 .env，生成数据库密码、SeaweedFS S3 用户/密码和至少一个独立 WIKI_TOKENS JSON bearer token 映射。格式示例 {"replace-with-random-token":"user-1"} 中的 token 必须替换。
3. 运行 docker compose config --quiet 和 docker compose up --build -d。
4. 打开 http://localhost:8080，以映射 token 登录。新库的创建者自动成为 owner。
5. docker compose ps 检查 postgres、object-store、api、worker 与 frontend。API health 地址为 http://localhost:8000/health。
6. 导入自有资料并编辑本体。没有聊天模型时可手工创建本体，问答仍只基于发布证据。

CHAT_MODEL / CHAT_BASE_URL / CHAT_API_KEY、EMBED_MODEL / EMBED_BASE_URL / EMBED_API_KEY 与 RERANK_MODEL / RERANK_BASE_URL / RERANK_API_KEY 分别可选。密钥不写入发布 manifest。端点、模型名和 Prompt 版本会冻结到发布版本，变更模型配置后应重新发布。空库问答不会调用聊天模型。

本地 Chromium E2E 首次准备执行 pip install -r requirements-dev.txt 和 python -m playwright install chromium。scripts/check.ps1 会运行 pytest、Vitest、TypeScript 检查与 Vite 生产构建。
