# ontology-backed-knowledge-wiki

面向团队的自建知识库平台。用户从空库导入自有资料，定义或生成本体，人工审核实体关系与 Wiki 页面，再发布可回滚的知识版本；读者得到的每条回答都可回指活动版本中的精确原文位置。每个知识库独立授权、独立存储、独立版本。

源码与镜像不携带领域资料、预置本体、演示场景、站点白名单或评测集；聊天、嵌入、重排模型默认全部关闭，空库问答不调用模型。

## 快速开始（Docker Compose）

前置条件：Docker Engine / Docker Desktop 与 Compose v2。

```bash
cp .env.example .env
# 编辑 .env：设置随机的 POSTGRES_PASSWORD、OBJECT_ACCESS_KEY、OBJECT_SECRET_KEY
# 以及 JSON 格式的 WIKI_TOKENS（例如 {"replace-with-random-token":"user-1"}）
docker compose config --quiet
docker compose up --build -d
docker compose ps
```

- 工作台：<http://localhost:8080>，使用 `.env` 中配置的 bearer token（或 `WIKI_ACCOUNTS` 账户密码）登录。
- API 同源挂载于 `/api`，健康检查为 <http://localhost:8000/health>。
- 首次安装只创建数据库 schema 和空对象桶，不创建知识库或业务内容。

服务组成：`postgres`（PostgreSQL 16 + pgvector）、`object-store`（SeaweedFS S3）、`bucket-init`（幂等建桶）、`api`、`worker`、`frontend`（Nginx）。数据库与对象桶保存在命名卷，不使用宿主机资料目录。

## 本地开发

前置条件：Python 3.12、Node.js 20+、PostgreSQL 16+（含 pgvector）。

```bash
python -m venv .venv
pip install -r requirements-dev.txt
npm --prefix frontend ci

# 复制 .env.example 为 .env 后设置 DATABASE_URL 与 WIKI_TOKENS
# 未设置 WIKI_BUCKET 时，对象写入本地 .runtime/objects；设置后可接入 S3 兼容存储
python -m backend
python -m backend.worker
npm --prefix frontend run dev
```

开发服务器为 <http://localhost:5173>，`/api` 与 `/health` 代理到 `http://127.0.0.1:8000`，可用 `VITE_API_PROXY_TARGET` 覆盖代理目标。

## 配置说明

完整模板见 [.env.example](.env.example)。

| 变量 | 必填 | 说明 |
| --- | --- | --- |
| `DATABASE_URL` | 本地开发必填 | PostgreSQL 连接串；Compose 中由 `POSTGRES_PASSWORD` 自动生成 |
| `POSTGRES_PASSWORD` | Compose 必填 | 数据库密码，使用长随机值 |
| `OBJECT_ACCESS_KEY` / `OBJECT_SECRET_KEY` | Compose 必填 | SeaweedFS S3 凭据 |
| `WIKI_TOKENS` | 必填 | JSON 对象，将 bearer token 映射到稳定用户标识；不可保留示例值 |
| `WIKI_ACCOUNTS` | 可选 | JSON 对象，账户密码到 `WIKI_TOKENS` 中 token 的映射，启用密码登录 |
| `WIKI_BUCKET` | 可选 | S3 桶名；留空时使用本地文件系统对象存储 |
| `WIKI_QUERY_SUGGESTIONS` | 可选 | JSON 字符串数组，问答页展示的推荐问题 |
| `API_PORT` / `FRONTEND_PORT` | 可选 | Compose 暴露端口，默认 `8000` / `8080` |
| `PIP_INDEX_URL` | 可选 | 镜像构建时的 Python 包索引，默认 `https://pypi.org/simple` |
| `CHAT_*` / `EMBED_*` / `RERANK_*` | 可选 | 各自独立的 OpenAI 兼容模型地址、模型名、密钥与超时，默认关闭 |
| `WORKER_POLL_SECONDS` / `WORKER_LEASE_SECONDS` | 可选 | Worker 轮询间隔（默认 `1.0` 秒）与任务租约（默认 `600` 秒） |

生产环境应将 token 与存储凭据交由组织密钥管理，并在外部终止 TLS；模型配置值在发布时冻结到发布清单，不包括密钥。

## 检查与测试

```bash
# 完整门禁：pytest（含真实浏览器 E2E）、TypeScript 类型检查、Vitest、Vite 生产构建
bash scripts/check.sh          # Git Bash / Linux / macOS
powershell -File scripts/check.ps1   # Windows PowerShell
```

测试使用 `pgserver` 创建隔离临时数据库、`moto` 模拟 S3，不读取用户机器上的既有资料目录。首次运行浏览器 E2E 前需安装 Chromium：`python -m playwright install chromium`。单独运行 E2E 的方法见 [浏览器端到端测试](docs/E2E_TESTING.md)。

## 文档索引

| 文档 | 内容 |
| --- | --- |
| [术语表](GLOSSARY.md) | 全项目统一术语与成员角色定义 |
| [首次使用](docs/FIRST_USE.md) | 从空库到首次发布与问答的操作流程 |
| [架构与运维](docs/ARCHITECTURE.md) | 领域模块、权限矩阵、发布不变量、备份与恢复 |
| [API 契约](docs/API_CONTRACT.md) | 接口路径、角色要求、请求响应与错误码 |
| [浏览器端到端测试](docs/E2E_TESTING.md) | E2E 环境隔离、运行命令与覆盖范围 |
| [技术选型验证报告](docs/TECH_SELECTION.md) | 数据库与检索方案实测数据、限制与引入门槛 |
| [ADR 0001：PostgreSQL 作为事实源](docs/adr/0001-postgres-source-of-truth.md) | 核心存储决策及其验证依据 |
