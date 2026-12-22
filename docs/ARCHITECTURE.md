# 产品架构与本地部署

## 领域模块

- Identity：认证适配器映射用户标识，所有 API 按知识库成员权限执行服务端授权。
- Knowledge Base：资料原件和解析修订、Wiki 正文修订及双向链接。PostgreSQL 管理修订和证据定位，S3 保存原件和构建产物。
- Ontology：每个知识库自定义类型、属性、关系和约束。草稿先验证，审核后独立发版。没有预置模式。
- Knowledge Graph：实体、关系、断言引用精确资料版本与字符区间。机器产出候选，由人工确认后进入待发布草稿。
- Publication：审核者确认固定输入修订。任务以清单摘要建立幂等键、租约和构建状态。Worker 生成不可变页面、图、全文和向量视图，校验通过后事务切换活动版本。失败保留旧版本。任一问答只绑定单个版本。
- Retrieval and QA：按授权和活动版本执行 PostgreSQL GIN 全文、pgvector 和有限图查询，再融合排名。发布时完整索引与清单摘要写入 S3，并在资料、图、引用和向量检查完成后原子切换。生成器只收到查询证据，以结构化可验证的 id 引用回答。缺证据可操作提示不调用模型。
- Evaluation：每库保存独立的自有问题集和预期证据。构建镜像不带静态评测数据。

## 运行条件与开发

Python 3.12 API 和独立 Worker 共用领域模块，React/TypeScript/Vite 提供 Web 界面。PostgreSQL 16+ 安装 pgvector。对象使用 S3 API，开发可使用文件系统 adapter。模型的聊天、嵌入、重排配置都为空白且彼此独立。

安装 Python 3.12、Node.js 20+，然后执行 python -m venv .venv、pip install -r requirements-dev.txt 和 npm --prefix frontend ci。复制 .env.example 到 .env，设置 DATABASE_URL 和随机 WIKI_TOKENS JSON token 映射。运行 python -m backend、python -m backend.worker、npm --prefix frontend run dev。开发测试也可安装 pgserver 生成临时 PostgreSQL，不共享用户数据库。

Docker Compose 提供 PostgreSQL 和 SeaweedFS S3 的独立开发运行。生产需用实际审计过的部署镜像、密钥管理、TLS、对象桶备份和独立 Worker 实例。Compose 不导入本地资料目录。

## 备份和迁移

用 pg_dump custom 格式备份数据，并给 S3 bucket 启用版本和生命周期。恢复时创建相同 PostgreSQL 主版本并安装 pgvector，恢复对象版本和数据库后核验每个 SHA-256 内容地址。重建一个候选发布，检查引用与摘要后再切换活动指针。

不从旧 POC 路径自动迁移数据。旧库内容须与演示数据分离后显式上传，并复核摘要及原文定位。新安装不会扫描 Git 历史或旧目录。


## Docker 与恢复操作

Compose 使用 PostgreSQL/pgvector、SeaweedFS S3、API、Worker 和 Nginx 前端服务。数据库与对象桶保存在命名卷。bucket-init 在 SeaweedFS S3 健康后幂等创建配置桶。Worker 通过 PostgreSQL 任务租约领取冻结清单。API 和 Worker 使用相同 token、数据库、对象桶及模型环境变量。

停机备份示例为 docker compose exec -T postgres pg_dump -U wiki -d wiki -Fc > wiki.dump。使用受控 S3 工具同步 SeaweedFS S3 桶和对象版本。恢复到隔离环境后先恢复对象版本与数据库，启动 API，检查健康状态、发布清单、原件 SHA-256 和 artifact digest。S3 对象按知识库前缀和内容 SHA-256 定址，不能只恢复数据库。生产备份需把数据库与对象快照写入访问受控的外部介质，并记录相同备份点。
