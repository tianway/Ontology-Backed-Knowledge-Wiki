"""Ontology-Backed Knowledge Wiki POC 的本地优先后端基础包。

工作包 1-6 与 8 位于本包中：

* :mod:`backend.config` / :mod:`backend.logging_config` -- 引导、环境配置、
  结构化日志（不记录密钥）。
* :mod:`backend.ontology` / :mod:`backend.wiki` -- 八类 Pydantic 本体、
  允许的关系、稳定 ID、Markdown Wiki 契约与校验。
* :mod:`backend.sources` / :mod:`backend.parsing` -- 白名单发现与
  下载、本地导入、带位置信息的 PDF/DOCX/MD/TXT 解析与 OCR。
* :mod:`backend.compiler` -- Wiki 编译器（来源、概念、流程页面）。
* :mod:`backend.projections` / :mod:`backend.graph_store` /
  :mod:`backend.vector_store` -- 可重建的 LadybugDB 图投影与 LanceDB 向量
  投影。
* :mod:`backend.sync` -- 基于修订版本的原子同步，支持失败保留与重试。
* :mod:`backend.backend` -- ``LocalBackend``，实现 :mod:`qa.backend.SharedBackendAdapter`
  所消费的共享问答检索协议。
* :mod:`backend.api` -- 与 ``docs/API_CONTRACT.md`` 匹配的 FastAPI 端点。
* :mod:`backend.cli` -- 可重复执行的命令（``python -m backend.cli``）。

HTTP 契约摘要（规范结构见 ``docs/API_CONTRACT.md``）：

* ``GET  /api/status`` -- 活动索引 + 同步状态 + 同步历史 + 配置警告。
* ``POST /api/query``（别名 ``/api/ask``）-- Wiki 作为唯一事实来源 / 向量基线。
* ``POST /api/import/upload`` -- multipart 本地文件上传 + 导入。
* ``GET  /api/imports``、``POST /api/imports/{job_id}/retry``。
* ``GET  /api/sync/status``、``POST /api/sync/retry``、``POST /api/sync/run``。

CLI 契约摘要：``serve``、``doctor``、``status``、``validate``、
``discover``、``download``、``import-file``、``import-dir``、``imports``、
``import-retry``、``compile``、``rebuild``、``sync``。
"""

from __future__ import annotations

__all__ = [
    "ONTOLOGY_VERSION",
    "WIKI_SCHEMA_VERSION",
    "COMPILER_VERSION",
]

ONTOLOGY_VERSION = "0.1.0"
WIKI_SCHEMA_VERSION = "1.0"
COMPILER_VERSION = "compiler-0.1.0"
