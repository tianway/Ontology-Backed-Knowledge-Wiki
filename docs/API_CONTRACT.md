# API 契约

FastAPI 在运行时提供 OpenAPI schema 作为机器可读基准；本文概述人工维护的业务契约。所有 JSON 采用 UTF-8。除 `GET /health` 与 `POST /api/auth/login` 外，所有 `/api` 接口均要求 `Authorization: Bearer <token>`，并在读取资源前校验知识库成员权限。未知标识与无权访问的资源统一返回 `404`，避免标识泄露。表达式中的 `{kb}` 为知识库标识。

术语与角色名称见 [术语表](../GLOSSARY.md)，权限设计理由见 [架构与运维](ARCHITECTURE.md)。

## 权限矩阵

角色常量：`EDIT = (owner, editor)`、`REVIEW = (owner, reviewer)`、`STAFF = (owner, editor, reviewer)`。

| 角色类别 | 权限范围 |
| --- | --- |
| 任意成员（含 `reader`） | 读取知识库详情、资料、Wiki 页面、发布版本、任务与活动版本图谱；问答、图查询与指定版本的原文回查 |
| `owner` | 上述全部权限，外加删除知识库、管理成员 |
| `EDIT`（`owner`、`editor`） | 上传/删除资料、保存本体草稿、生成本体候选、启动候选抽取、确认/拒绝候选、保存 Wiki 页面、取消资料任务、重试资料类任务 |
| `REVIEW`（`owner`、`reviewer`） | 审核本体、应用/拒绝本体候选、发布、回滚、重试发布任务 |
| `STAFF`（上述三者） | 校验本体、查看本体版本与候选列表、任务租约与状态上报接口 |

`reader` 读取知识库详情时，`draft` 字段替换为活动版本的 `published` 快照，不返回草稿、任务与修订历史。

## 认证与知识库管理

| 方法与路径 | 权限 | 说明 |
| --- | --- | --- |
| `GET /health` | 无 | 检查进程与数据库可用性，返回 `{"ok": true}` |
| `POST /api/auth/login` | 无 | `{account, password}`；仅在配置了 `WIKI_ACCOUNTS` 时可用，返回 `{"token": ...}`；未配置返回 `503` |
| `GET /api/status` | 成员 | 列出当前用户可访问的知识库，返回聚合 `state`（`uninitialized` / `building` / `published` / `failed`）与每个库的 `active`、`role` |
| `POST /api/kb` | 已认证 | `{name}` 创建空白独立知识库，创建者成为 `owner`，返回 `{"id": ...}` |
| `DELETE /api/kb/{kb}` | `owner` | 可选查询参数 `revision`；取消未完成任务并删除知识库全部数据及关联对象 |
| `GET /api/kb/{kb}` | 成员 | 返回当前状态、活动版本与版本列表；非 `reader` 另返回 `jobs`、`revisions`、`ontology_versions` |
| `PUT /api/kb/{kb}/members` | `owner` | `{actor, role}`，`role` 为 `editor` / `reviewer` / `reader` / `remove`；不能操作自己或未知用户 |
| `GET /api/kb/{kb}/query/suggestions` | 成员 | 返回 `WIKI_QUERY_SUGGESTIONS` 配置的推荐问题列表 |

## 本体与本体候选

| 方法与路径 | 权限 | 说明 |
| --- | --- | --- |
| `POST /api/kb/{kb}/ontology/validate` | `STAFF` | 提交本体 JSON；通过返回 `{valid: true, issues: [], affected}`，失败返回 `422` 与字段级问题 |
| `PUT /api/kb/{kb}/ontology` | `EDIT` | `{revision, ontology}` 保存草稿；返回新修订与受影响实体、关系、Wiki 页面列表 |
| `POST /api/kb/{kb}/ontology/approve` | `REVIEW` | `{revision}` 生成不可变本体版本，返回 `ontology_version`；不直接更新读者可见内容 |
| `GET /api/kb/{kb}/ontology/versions` | `STAFF` | 列出已审核的本体版本及其修订与创建者 |
| `POST /api/kb/{kb}/ontology/candidates/generate` | `EDIT` | `{source_ids}` 使用聊天模型基于资料生成本体候选；未配置 `CHAT_MODEL` 返回 `503` |
| `GET /api/kb/{kb}/ontology/candidates` | `STAFF` | 列出本体候选与审核状态（`pending` / `accepted` / `rejected`） |
| `POST /api/kb/{kb}/ontology/candidates/{id}/apply` | `REVIEW` | `{revision}` 将候选应用到草稿；已处理的候选返回 `409` |
| `POST /api/kb/{kb}/ontology/candidates/{id}/reject` | `REVIEW` | 拒绝待审核候选，需传入 JSON 请求体（可为空对象 `{}`） |

本体标识与属性标识稳定且独立于显示名称。属性类型支持 `string`、`number`、`boolean`、`date`、`datetime`、`enum`、`text`、`array`、`object`；关系校验端点类型、基数与反向标识，均针对当前知识库 schema。

## 资料、候选与 Wiki 页面

| 方法与路径 | 权限 | 说明 |
| --- | --- | --- |
| `POST /api/kb/{kb}/documents` | `EDIT` | multipart 上传 `file` 及可选 `title`、`metadata`（JSON 字符串）；原件按 SHA-256 定址，重复上传复用已有资料，否则创建 `parse` 任务 |
| `GET /api/kb/{kb}/documents` | 成员 | 列出资料及解析状态 |
| `GET /api/kb/{kb}/documents/{document_id}` | 成员 | 读取单个资料详情 |
| `DELETE /api/kb/{kb}/documents/{document_id}` | `EDIT` | 可选 `revision`；若仍被草稿图谱或 Wiki 引用则返回 `409` |
| `GET /api/kb/{kb}/candidates` | `STAFF` | 可选查询参数 `status` 过滤候选 |
| `POST /api/kb/{kb}/candidates/extract` | `EDIT` | 可选 `{revision, source_id}`；需先保存本体；按所选资料排队幂等抽取任务 |
| `POST /api/kb/{kb}/candidates/{id}/confirm` | `EDIT` | 可选 `{revision, overrides}`；确认后写入草稿图谱，读者搜索需待发布后可见 |
| `POST /api/kb/{kb}/candidates/{id}/reject` | `EDIT` | `{revision, reason?}` 拒绝候选 |
| `GET /api/kb/{kb}/pages` | 成员 | 返回 `{revision, pages}`；`EDIT` 角色读取时可能同步已确认图谱到 Wiki 并自增修订 |
| `GET /api/kb/{kb}/pages/{page_id}` | 成员 | 读取单个页面 |
| `PUT /api/kb/{kb}/pages` | `EDIT` | `{revision, pages}` 按页面标识映射批量保存；更新已有页面需页面内 `revision`，删除映射中缺失的页面；冲突返回 `409` |

资料解析与 OCR 由 Worker 执行。候选抽取快照资料摘要、本体摘要与聊天模型配置，输入更改后结果不会提交；未配置 `CHAT_MODEL` 时使用离线规则抽取。证据引用包含资料标识、SHA-256、页段或字符区间与引文。

## 任务、发布与回滚

| 方法与路径 | 权限 | 说明 |
| --- | --- | --- |
| `GET /api/kb/{kb}/jobs` | 成员 | 列出知识库任务 |
| `GET /api/kb/{kb}/jobs/{job_id}` | 成员 | 查询任务状态与进度；兼容别名 `/api/kb/{kb}/job/{job_id}`、`/status/job/{job_id}`、`/publish/{job_id}` 及全局 `/api/status/job/{job_id}` |
| `POST /api/kb/{kb}/jobs/{job_id}/retry` | `EDIT` 或 `REVIEW` | `publish` 任务需 `REVIEW`，其余需 `EDIT`；按冻结清单重试；兼容上述别名 |
| `POST /api/kb/{kb}/jobs/{job_id}/cancel` | `EDIT` | 仅取消已排队或执行中的资料类任务，且请求者或 `owner` 可操作；发布任务返回 `404` |
| `POST /api/kb/{kb}/publish` | `REVIEW` | `{revision, idempotency_key}`（亦接受 `request_key` / `key`）创建发布任务，返回任务标识与冻结清单摘要；相同键与修订复用任务，不同修订返回 `409` |
| `GET /api/kb/{kb}/releases` | 成员 | 列出不可变发布版本、`digest`、`artifact_digest`、活动标记、本体版本、修订与冻结检索配置 |
| `POST /api/kb/{kb}/rollback` | `REVIEW` | `{version}`（亦接受 `release` / `release_id` / `id`），仅切换活动指针 |

发布任务状态为 `queued`、`building`、`published`、`failed`；资料任务终态还包括 `completed`、`cancelled`。Worker 内部接口 `/jobs/{id}/claim`、`/heartbeat`、`/complete`、`/process`（别名 `/run`、`/build`）、`/fail` 要求 `STAFF` 权限并校验租约。

## 查询、图与原文回查

| 方法与路径 | 权限 | 说明 |
| --- | --- | --- |
| `POST /api/kb/{kb}/query` | 成员 | `{question, limit}`（`limit` 默认 5，范围 1–20）；固定绑定当前活动版本，空库返回 `status: "uninitialized"` 且不调用模型 |
| `GET /api/kb/{kb}/graph` | 成员 | 返回活动版本的 `entities`、`relations`、`claims` 及 `version` |
| `POST /api/kb/{kb}/graph/query` | 成员 | `{question}` 或 `{entity_id}`，可选 `max_depth`（0–6，默认 2）、`max_nodes`（1–200，默认 50）、`max_edges`（1–500，默认 100）、`relation_types`；返回 `version`、`nodes`、`edges`、`seed_entity_ids`、`truncated`、`truncation` |
| `GET /api/kb/{kb}/releases/{version}/documents/{source_id}` | 成员 | 解析指定不可变发布版本中的资料原文，返回 `sha256`、`title`、`text`；未知或无权返回 `404` |

查询响应包含兼容字段 `answer`、`claims`、`citations`、`evidence` 以及受控结构化 `blocks`。P0 块类型为 `summary`、`evidence`、`graph_path`、`comparison`、`table`；块与表格行中的 `evidence_ids` 必须指向同一响应内的证据；客户端应安全忽略未知块类型。`graph_path` 仅展示带有自身可解析来源的边；无足够证据时返回 `insufficient_evidence` 类结果。

## 错误与并发

JSON 错误响应包含 `detail`、稳定 `error_code`、`stage` 及字段或对象信息。

| 状态码 | 含义 |
| --- | --- |
| `401` | 缺少或无效 bearer token、账户密码错误 |
| `403` | 成员角色权限不足 |
| `404` | 知识库或资源不存在、当前用户无权访问 |
| `409` | 修订冲突或幂等键复用于不同修订；响应含 `current_revision` 与 `X-Current-Revision` 头 |
| `422` | 请求结构、本体约束、基准修订或上传内容无效 |
| `502` | 模型未返回有效结构化结果 |
| `503` | 所需模型未配置或登录账户未配置 |

所有乐观并发写入要求基准 `revision`（整数）；前端遇到 `409` 应提示重新加载最新草稿再合并。

## 相关文档

- [术语表](../GLOSSARY.md)
- [架构与运维](ARCHITECTURE.md)
- [首次使用](FIRST_USE.md)
