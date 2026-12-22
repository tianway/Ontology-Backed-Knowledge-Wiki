# ontology-backed-knowledge-wiki

为团队创建知识库的通用知识平台。用户从空库导入自有资料，定义或生成本体，审核实体关系与页面，然后发布可回滚的知识版本。每个知识库独立授权、数据和版本。回答可跳回精确原文位置。

本源码不携带领域资料、现成本体、演示场景、站点白名单或评测集。

## 启动

Docker 部署需要 Docker Engine / Desktop 与 Compose v2。复制 .env.example 为 .env，设置随机 POSTGRES_PASSWORD、OBJECT_ACCESS_KEY、OBJECT_SECRET_KEY 和 JSON 格式的 WIKI_TOKENS bearer token 映射，然后运行 docker compose up --build -d。访问 http://localhost:8080，API 位于同源 /api，健康检查位于 /health。首次安装只创建 schema 和空对象桶，不创建知识库或业务内容。详见 docs/FIRST_USE.md。

本地开发需要 Python 3.12、Node.js 20+、PostgreSQL 16+ 和 pgvector。设置 DATABASE_URL、WIKI_TOKENS 与 S3 参数，分别运行 python -m backend、python -m backend.worker 和 npm --prefix frontend run dev。测试使用隔离临时数据库并用 moto 模拟 S3。

开发测试会用 pgserver 临时创建隔离数据库、moto 临时模拟 S3。不会读取以前留在用户机器上的资料目录。安装依赖：pip install -r requirements-dev.txt、npm --prefix frontend ci。首次浏览器测试前运行 python -m playwright install chromium。scripts/check.ps1 或 scripts/check.sh 可运行完整检查。

CHAT、EMBED、RERANK 模型独立配置且默认为关闭。配置值仅在发布时冻结。生产应把 token 和存储凭据交给组织密钥管理与 TLS 终止服务。

## 内容和发布

知识库创建者可以邀请编辑者、审核者与读者。成员以 Bearer token 认证，每次服务请求会在服务器检查知识库角色。本体 schema、文档、实体、关系、页面和检索记录属于一个知识库。空库问答不调用模型。资料解析生成有来源修订和页段字符定位的片段。AI 识别结果先由人确认。问答固定活动发布版本，回答中的每条引用回指该版本。

发布任务必须完成所有约束与检索一致性校验后才切换活动指针。失败保留旧版。旧版可作为明确目标独立回滚。请勿在线拷贝或复用数据目录。

## 文档

- [产品开发方案](docs/PRODUCT_DEVELOPMENT_PLAN.md)
- [迁移清单](docs/MIGRATION.md)
- [架构与数据管理](docs/ARCHITECTURE.md)
- [空库首次使用](docs/FIRST_USE.md)
- [技术选择](docs/TECH_SELECTION.md)
- [API 契约](docs/API_CONTRACT.md)
- [备份与恢复](docs/ARCHITECTURE.md#备份和迁移)
- [领域词汇](GLOSSARY.md)

发布前检查零业务资料、默认 token 无效、目标 PostgreSQL/pgvector 版本、跨库权限、并发修订、失败回滚、对象与 DB 备份、恢复引用以及前端资源。
