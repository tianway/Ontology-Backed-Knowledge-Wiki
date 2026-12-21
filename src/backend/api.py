"""暴露本地后端契约的 FastAPI 应用。

端点与 ``docs/API_CONTRACT.md`` 及 ``frontend/src/api.ts`` 保持一致：

* ``GET  /api/status``（别名 ``/api/health``）与 ``GET /api/sync/status``
* ``POST /api/query``（别名 ``/api/ask``）
* ``POST /api/import/upload``、``GET /api/imports``、
  ``POST /api/imports/{job_id}/retry``
* ``POST /api/sync/run``、``POST /api/sync/retry``、``POST /api/rebuild``

业务错误会映射为文档规定的 JSON 错误信封。API 测试会注入显式的确定性生成
客户端；生产路径从配置构建真实的 OpenAI 兼容客户端，绝不编造回答内容。
"""

from __future__ import annotations

import os
import re
from contextlib import contextmanager, nullcontext
from datetime import date
from pathlib import Path
from typing import Any, Iterator

from fastapi import Body, FastAPI, File, Form, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from .backend import (
    WIKI_PAGE_LIST_DEFAULT_LIMIT,
    WIKI_PAGE_LIST_MAX_LIMIT,
    LocalBackend,
    normalize_wiki_page_type_filter,
    wiki_page_detail_from_record,
)
from .config import Settings
from .errors import BackendError, ImportFailure, NotFoundError, ValidationFailure
from .llm_client import OpenAICompatibleChatClient
from .ontology_generation import (
    OntologyStore,
    active_ontology_payload,
    approve_candidate,
    create_update_candidate,
    generate_candidate,
    get_candidate_payload,
    list_candidates_payload,
    update_candidate,
)
from .pipeline import pending_owned_dirty_paths, process_import_job
from .sources import ImportJob, SourceService, SourceStore
from .sync import SyncManager, dirty_paths, is_git_repo
from .wiki_edit import (
    edit_wiki_page,
    publish_saved_wiki_page,
    redact_secrets,
)

try:  # QA 包与 backend 位于 src/ 下的同级目录。
    from qa.answer import VectorRAGEngine, WikiQAEngine
    from qa.api_adapter import answer_to_api_payload
    from qa.config import ConfigurationError as QAConfigurationError
    from qa.config import ModelConfig
    from qa.config import QAConfig
    from qa.config import RerankConfig
    from qa.llm import build_generation_client
    from qa.models import QueryOptions, QueryRequest
    from qa.user_role import normalize_user_role, resolve_request_user_role
except Exception as exc:  # pragma: no cover - 导入错误会在运行时明确暴露
    WikiQAEngine = None  # type: ignore[assignment]
    VectorRAGEngine = None  # type: ignore[assignment]
    answer_to_api_payload = None  # type: ignore[assignment]
    QAConfigurationError = RuntimeError  # type: ignore[assignment,misc]
    ModelConfig = None  # type: ignore[assignment]
    QAConfig = None  # type: ignore[assignment]
    RerankConfig = None  # type: ignore[assignment]
    build_generation_client = None  # type: ignore[assignment]
    QueryOptions = None  # type: ignore[assignment]
    QueryRequest = None  # type: ignore[assignment]
    normalize_user_role = None  # type: ignore[assignment]
    resolve_request_user_role = None  # type: ignore[assignment]
    _QA_IMPORT_ERROR: Exception | None = exc
else:
    _QA_IMPORT_ERROR = None


ALLOWED_UPLOAD_EXTENSIONS = {".pdf", ".docx", ".md", ".markdown", ".txt"}


class FileTooLargeError(BackendError):
    code = "FILE_TOO_LARGE"
    http_status = 413


def _parse_bool(value: Any, *, default: bool, field: str) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text == "":
        return default
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    raise ValidationFailure(
        f"字段 {field!r} 必须为布尔值（true/false），实际为 {value!r}",
        stage="validation",
        field=field,
    )


def _parse_date(value: Any, *, field: str) -> date | None:
    if value is None or value == "":
        return None
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value).strip()[:10])
    except ValueError as exc:
        raise ValidationFailure(
            f"字段 {field!r} 必须为 YYYY-MM-DD 格式，实际为 {value!r}",
            stage="validation",
            field=field,
        ) from exc


def _job_payload(job: ImportJob | dict[str, Any], *, extra_metadata: dict[str, Any] | None = None, warnings: list[str] | None = None) -> dict[str, Any]:
    model = job if isinstance(job, ImportJob) else ImportJob.model_validate(job)
    if extra_metadata:
        model = model.model_copy(deep=True)
        meta = dict(model.metadata or {})
        meta.update(extra_metadata)
        model.metadata = meta
    data = model.model_dump(mode="json")
    data["can_retry"] = model.status == "failed"
    if warnings:
        data["warnings"] = list(warnings)
    return data


def _capture_dirty(settings: Settings) -> set[str]:
    try:
        if is_git_repo(settings):
            return dirty_paths(settings)
    except BackendError:
        return set()
    return set()


_WINDOWS_ABS_RE = re.compile(r"^[A-Za-z]:")


def _validate_wiki_page_key(value: Any) -> str:
    """校验客户端提供的 Wiki 页面标识符（绝不接受原始路径）。"""
    if not isinstance(value, str):
        raise ValidationFailure(
            "字段 'page_id' 必须为非空字符串。",
            stage="validation",
            field="page_id",
        )
    key = value.strip()
    if not key:
        raise ValidationFailure(
            "字段 'page_id' 必须为非空字符串。",
            stage="validation",
            field="page_id",
        )
    if "\x00" in key:
        raise ValidationFailure(
            "字段 'page_id' 不得包含 NUL 字节。",
            stage="validation",
            field="page_id",
        )
    normalized = key.replace("\\", "/")
    if normalized.startswith("/") or _WINDOWS_ABS_RE.match(normalized):
        raise ValidationFailure(
            "字段 'page_id' 必须为 Wiki 页面标识符，不能是绝对"
            "文件系统路径。",
            stage="validation",
            field="page_id",
        )
    parts = [part for part in normalized.split("/") if part not in {"", "."}]
    if any(part == ".." for part in parts):
        raise ValidationFailure(
            "字段 'page_id' 不得包含路径穿越片段（'..'）。",
            stage="validation",
            field="page_id",
        )
    return key


def _redact_structure(value: Any, settings: Settings) -> Any:
    if isinstance(value, str):
        return redact_secrets(value, settings)
    if isinstance(value, dict):
        return {
            key: _redact_structure(item, settings) for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact_structure(item, settings) for item in value]
    return value


def _raise_redacted(exc: BackendError, settings: Settings) -> None:
    exc.message = redact_secrets(exc.message, settings)
    if exc.details:
        exc.details = _redact_structure(exc.details, settings)
    raise exc


def _qa_config_from_settings(settings: Settings, override: QAConfig | None) -> QAConfig:
    if _QA_IMPORT_ERROR is not None:
        raise QAConfigurationError(f"无法导入 QA 包：{_QA_IMPORT_ERROR}")
    if override is not None:
        return override
    config = QAConfig.from_env(dict(os.environ))
    config.llm = ModelConfig(
        provider=settings.llm_provider,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key_value,
        model=settings.llm_model,
        model_version=None,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        reasoning_effort=settings.llm_reasoning_effort,
        timeout_seconds=settings.llm_timeout,
    )
    if RerankConfig is not None:
        # Settings 会解析 .env 及 OKW_*/QA_*/RERANK_* 别名；除非显式启用，
        # 否则重排保持禁用。
        config.rerank = RerankConfig.from_settings(settings)
    return config


def create_app(
    settings: Settings | None = None,
    *,
    backend: Any | None = None,
    sync_manager: SyncManager | None = None,
    source_service: SourceService | None = None,
    qa_config: QAConfig | None = None,
    llm_client: Any | None = None,
    ontology_llm_client: Any | None = None,
) -> FastAPI:
    resolved_settings = settings or Settings()
    app = FastAPI(
        title="Ontology-Backed Knowledge Wiki 后端",
        version="0.1.0",
    )
    app.state.settings = resolved_settings
    app.state.backend = backend if backend is not None else LocalBackend(resolved_settings)
    app.state.sync_manager = sync_manager or SyncManager(resolved_settings)
    app.state.source_service = source_service or SourceService(resolved_settings)
    app.state.qa_config = qa_config
    app.state.llm_client = llm_client
    app.state.ontology_llm_client = ontology_llm_client

    cors_origins = resolved_settings.cors_origin_list
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins or ["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # --- 错误处理器 -------------------------------------------------------
    @app.exception_handler(BackendError)
    async def _backend_error_handler(_request: Request, exc: BackendError) -> JSONResponse:
        return JSONResponse(status_code=exc.http_status, content=exc.to_dict())

    @app.exception_handler(FileTooLargeError)
    async def _large_error_handler(_request: Request, exc: FileTooLargeError) -> JSONResponse:
        return JSONResponse(status_code=exc.http_status, content=exc.to_dict())

    @app.exception_handler(QAConfigurationError)
    async def _qa_config_error_handler(_request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={
                "detail": str(exc),
                "error_code": "CONFIGURATION_ERROR",
                "stage": "config",
            },
        )

    @app.exception_handler(RequestValidationError)
    async def _request_validation_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = exc.errors()
        first = errors[0] if errors else {}
        loc = ".".join(str(part) for part in (first.get("loc") or []))
        message = first.get("msg") or "请求校验失败"
        return JSONResponse(
            status_code=422,
            content={
                "detail": f"{loc}: {message}" if loc else message,
                "error_code": "VALIDATION_FAILED",
                "stage": "validation",
                "field": loc or None,
                "details": {"errors": [str(e.get("msg")) for e in errors]},
            },
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_error_handler(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "detail": detail,
                "error_code": f"HTTP_{exc.status_code}",
                "stage": "http",
            },
        )

    # --- 状态 -------------------------------------------------------------
    def _status_payload() -> dict[str, Any]:
        manager: SyncManager = app.state.sync_manager
        st = manager.status()
        active = st.get("active_index") or {}
        sync = st.get("sync") or {}
        return {
            "service_status": "ok",
            "active_index": active,
            "sync": sync,
            "history": st.get("history") or [],
            "config_warnings": resolved_settings.config_warnings(),
        }

    @app.get("/api/status")
    @app.get("/api/health")
    @app.get("/health")
    def get_status() -> dict[str, Any]:
        return _status_payload()

    @app.get("/api/sync/status")
    def get_sync_status() -> dict[str, Any]:
        manager: SyncManager = app.state.sync_manager
        st = manager.status()
        return {
            "sync": st.get("sync") or {},
            "active_index": st.get("active_index") or {},
            "history": st.get("history") or [],
        }

    @app.post("/api/sync/run")
    def post_sync_run(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        manager: SyncManager = app.state.sync_manager
        body = payload or {}
        if not isinstance(body, dict):
            raise ValidationFailure("请求体必须是一个 JSON 对象。", stage="validation")
        revision = body.get("revision")
        if revision is not None and not isinstance(revision, str):
            raise ValidationFailure("字段 'revision' 必须为字符串。", stage="validation", field="revision")
        if isinstance(revision, str) and not revision.strip():
            revision = None
        rebuild = _parse_bool(body.get("rebuild"), default=False, field="rebuild")
        main_branch = body.get("main_branch")
        if main_branch is not None and not isinstance(main_branch, str):
            raise ValidationFailure("字段 'main_branch' 必须为字符串。", stage="validation", field="main_branch")
        result = manager.sync(revision=revision, rebuild=rebuild, main_branch=main_branch or None)
        return {
            "sync": result.sync,
            "active_index": result.active_index,
            "history": result.history,
        }

    @app.post("/api/sync/retry")
    def post_sync_retry() -> dict[str, Any]:
        manager: SyncManager = app.state.sync_manager
        result = manager.retry()
        return {
            "sync": result.sync,
            "active_index": result.active_index,
            "history": result.history,
        }

    @app.post("/api/rebuild")
    def post_rebuild(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        manager: SyncManager = app.state.sync_manager
        body = payload or {}
        revision = body.get("revision") if isinstance(body, dict) else None
        if revision is not None and not isinstance(revision, str):
            raise ValidationFailure("字段 'revision' 必须为字符串。", stage="validation", field="revision")
        result = manager.rebuild(revision=revision or None)
        return {
            "sync": result.sync,
            "active_index": result.active_index,
            "history": result.history,
        }

    # --- 场景驱动的候选本体生成 / 审核 / 激活 -----------------------------
    # 候选本体独立存储在 data/ontologies/candidates/，生成与编辑不会修改
    # data/ontologies/active.json；只有显式批准且结构校验通过的候选才会生效。
    def _resolve_ontology_llm() -> Any:
        if app.state.ontology_llm_client is not None:
            return app.state.ontology_llm_client
        return OpenAICompatibleChatClient(resolved_settings)

    @app.get("/api/ontology/active")
    def get_active_ontology() -> dict[str, Any]:
        store = OntologyStore(resolved_settings)
        return active_ontology_payload(store)

    @app.get("/api/ontology/candidates")
    def get_ontology_candidates() -> dict[str, Any]:
        store = OntologyStore(resolved_settings)
        return list_candidates_payload(store)

    @app.post("/api/ontology/active/draft")
    def post_active_ontology_draft() -> dict[str, Any]:
        try:
            return create_update_candidate(resolved_settings)
        except BackendError as exc:
            _raise_redacted(exc, resolved_settings)

    @app.post("/api/ontology/candidates/{ontology_id}/revise")
    def post_ontology_candidate_revision(ontology_id: str) -> dict[str, Any]:
        try:
            return create_update_candidate(resolved_settings, ontology_id)
        except BackendError as exc:
            _raise_redacted(exc, resolved_settings)

    @app.post("/api/ontology/generate")
    def post_ontology_generate(payload: Any = Body(...)) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValidationFailure("请求体必须是一个 JSON 对象。", stage="validation")
        scenario = payload.get("scenario")
        if not isinstance(scenario, str) or not scenario.strip():
            raise ValidationFailure(
                "字段 'scenario' 必须为非空字符串。", stage="validation", field="scenario"
            )
        name = payload.get("name")
        if name is not None and not isinstance(name, str):
            raise ValidationFailure(
                "字段 'name' 如果提供，必须为字符串。", stage="validation", field="name"
            )
        source_ids = payload.get("source_ids")
        if source_ids is None:
            source_ids = [
                source.get("source_id")
                for source in app.state.source_service.list_sources()
                if isinstance(source, dict) and isinstance(source.get("source_id"), str)
            ]
        if not isinstance(source_ids, list) or not all(isinstance(value, str) for value in source_ids):
            raise ValidationFailure(
                "字段 'source_ids' 必须为字符串数组。",
                stage="validation",
                field="source_ids",
            )
        try:
            return generate_candidate(
                resolved_settings,
                scenario=scenario,
                source_ids=source_ids,
                name=name,
                llm_client=_resolve_ontology_llm(),
            )
        except BackendError as exc:
            _raise_redacted(exc, resolved_settings)

    @app.get("/api/ontology/candidates/{ontology_id}")
    def get_ontology_candidate(ontology_id: str) -> dict[str, Any]:
        store = OntologyStore(resolved_settings)
        return get_candidate_payload(store, ontology_id)

    @app.put("/api/ontology/candidates/{ontology_id}")
    def put_ontology_candidate(
        ontology_id: str, payload: Any = Body(...)
    ) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValidationFailure("请求体必须是一个 JSON 对象。", stage="validation")
        try:
            return update_candidate(resolved_settings, ontology_id, payload)
        except BackendError as exc:
            _raise_redacted(exc, resolved_settings)

    @app.post("/api/ontology/candidates/{ontology_id}/approve")
    def post_ontology_approve(
        ontology_id: str, payload: dict[str, Any] | None = Body(default=None)
    ) -> dict[str, Any]:
        body = payload or {}
        if not isinstance(body, dict):
            raise ValidationFailure("请求体必须是一个 JSON 对象。", stage="validation")
        approved_by = body.get("approved_by")
        if approved_by is not None and not isinstance(approved_by, str):
            raise ValidationFailure(
                "字段 'approved_by' 如果提供，必须为字符串。",
                stage="validation",
                field="approved_by",
            )
        apply = body.get("apply", True)
        if not isinstance(apply, bool):
            raise ValidationFailure(
                "字段 'apply' 必须为布尔值。", stage="validation", field="apply"
            )
        try:
            return approve_candidate(
                resolved_settings,
                ontology_id,
                approved_by=approved_by.strip()
                if isinstance(approved_by, str) and approved_by.strip()
                else None,
                apply=apply,
            )
        except BackendError as exc:
            _raise_redacted(exc, resolved_settings)

    # --- 查询 -------------------------------------------------------------
    @contextmanager
    def _query_backend(app_obj: FastAPI) -> Iterator[Any]:
        backend_obj = app_obj.state.backend
        if isinstance(backend_obj, LocalBackend):
            with backend_obj.pin() as pinned:
                yield pinned
        elif hasattr(backend_obj, "pin") and callable(getattr(backend_obj, "pin")):
            with backend_obj.pin() as pinned:  # type: ignore[attr-defined]
                yield pinned
        else:
            with nullcontext(backend_obj):
                yield backend_obj

    def _resolve_llm() -> Any:
        if app.state.llm_client is not None:
            return app.state.llm_client
        config = _qa_config_from_settings(resolved_settings, app.state.qa_config)
        if build_generation_client is None:
            raise QAConfigurationError("QA 生成客户端不可用。")
        return build_generation_client(config.llm)

    def _answer_query(payload: Any, *, request: Request | None = None) -> dict[str, Any]:
        # 有意将请求体解析为普通 dict：仅读取可选的顶层 `user_role` 字段用于
        # 展示侧重；嵌套的 options、其他请求体键、查询字符串与请求头均被忽略。
        if not isinstance(payload, dict):
            raise ValidationFailure("请求体必须是一个 JSON 对象。", stage="validation")
        question_raw = payload.get("question")
        if not isinstance(question_raw, str) or not question_raw.strip():
            raise ValidationFailure("字段 'question' 必须为非空字符串。", stage="validation", field="question")
        question = question_raw.strip()

        raw_mode = payload.get("mode")
        if raw_mode is None or str(raw_mode).strip() == "":
            raw_approach = payload.get("approach")
            if raw_approach:
                approach_l = str(raw_approach).strip().lower()
                raw_mode = (
                    "vector_baseline"
                    if approach_l in {"vector_rag", "vector", "vector_baseline", "rag_baseline"}
                    else "wiki"
                )
            else:
                raw_mode = "wiki"
        mode_l = str(raw_mode).strip().lower()
        if mode_l in {"wiki", "wiki_ssot", "ssot", "hybrid"}:
            mode = "wiki"
        elif mode_l in {"vector_baseline", "vector_rag", "vector", "baseline", "rag_baseline"}:
            mode = "vector_baseline"
        elif mode_l == "compare":
            mode = "compare"
        else:
            raise ValidationFailure(
                f"不支持的模式 {raw_mode!r}；应为 'wiki'、'vector_baseline' 或 'compare'。",
                stage="validation",
                field="mode",
            )

        options_raw = payload.get("options") if isinstance(payload.get("options"), dict) else {}
        date_value = payload.get("as_of_date")
        if date_value is None:
            date_value = options_raw.get("query_date")
        query_date = _parse_date(date_value, field="as_of_date")

        is_case_raw = payload.get("is_fictional_case")
        if is_case_raw is None:
            is_case_raw = options_raw.get("is_fictional_case")
        is_case = (
            None
            if is_case_raw is None
            else _parse_bool(is_case_raw, default=False, field="is_fictional_case")
        )

        include_comparison = _parse_bool(
            payload.get("include_comparison"), default=False, field="include_comparison"
        )

        config = _qa_config_from_settings(resolved_settings, app.state.qa_config)
        if _QA_IMPORT_ERROR is not None:
            raise QAConfigurationError(f"无法导入 QA 包：{_QA_IMPORT_ERROR}")

        top_k_raw = options_raw.get("top_k", payload.get("top_k"))
        top_k = config.retrieval.top_k
        if top_k_raw is not None:
            try:
                top_k = max(1, int(top_k_raw))
            except (TypeError, ValueError) as exc:
                raise ValidationFailure(
                    f"字段 'top_k' 必须为整数，实际为 {top_k_raw!r}",
                    stage="validation",
                    field="top_k",
                ) from exc
        graph_hops_raw = options_raw.get("graph_hops")
        graph_hops = config.retrieval.graph_hops
        if graph_hops_raw is not None:
            try:
                graph_hops = max(0, int(graph_hops_raw))
            except (TypeError, ValueError) as exc:
                raise ValidationFailure(
                    f"字段 'graph_hops' 必须为整数，实际为 {graph_hops_raw!r}",
                    stage="validation",
                    field="graph_hops",
                ) from exc

        query_request = QueryRequest(
            question=question,
            options=QueryOptions(
                query_date=query_date,
                is_fictional_case=is_case,
                top_k=top_k,
                graph_hops=graph_hops,
            ),
        )

        # 展示岗位优先级：已认证 request.user 的 profile 岗位，
        # 其次是可选的顶层请求体 `user_role`，最后是本地开发的
        # OKW_USER_ROLE 回退值。无效/未知值会被安全忽略。
        # 它按调用传递，绝不存储到应用或引擎上。
        user_role = None
        if resolve_request_user_role is not None:
            requested_role = payload.get("user_role")
            fallback_role = resolved_settings.user_role
            if normalize_user_role is not None:
                fallback_role = normalize_user_role(fallback_role)
            user_role = resolve_request_user_role(
                request,
                requested_role=requested_role,
                fallback_role=fallback_role,
            )

        with _query_backend(app) as qa_backend:
            llm = _resolve_llm()

            def _run_engine(engine: Any) -> Any:
                if user_role is None:
                    return engine.answer(query_request)
                return engine.answer(query_request, user_role=user_role)

            if mode == "wiki":
                wiki_answer = _run_engine(WikiQAEngine(qa_backend, llm, config))
                baseline_comparison = None
                if include_comparison:
                    baseline_answer = _run_engine(
                        VectorRAGEngine(qa_backend, llm, config)
                    )
                    baseline_comparison = answer_to_api_payload(
                        baseline_answer, mode="vector_baseline"
                    )
                result = answer_to_api_payload(
                    wiki_answer,
                    mode="wiki",
                    baseline_comparison=baseline_comparison,
                )
                result["index_metadata"] = {
                    **(result.get("index_metadata") or {}),
                    "approach": "wiki_ssot",
                }
                return result
            if mode == "vector_baseline":
                answer = _run_engine(VectorRAGEngine(qa_backend, llm, config))
                result = answer_to_api_payload(answer, mode="vector_baseline")
                result["index_metadata"] = {
                    **(result.get("index_metadata") or {}),
                    "approach": "vector_rag",
                }
                return result
            # compare：两个引擎读取同一个已固定的快照。
            wiki_answer = _run_engine(WikiQAEngine(qa_backend, llm, config))
            baseline_answer = _run_engine(VectorRAGEngine(qa_backend, llm, config))
            baseline_payload = answer_to_api_payload(baseline_answer, mode="vector_baseline")
            result = answer_to_api_payload(
                wiki_answer,
                mode="compare",
                baseline_comparison=baseline_payload,
            )
            result["baseline"] = baseline_payload
            result["wiki"] = {
                k: v for k, v in result.items() if k not in {"baseline_comparison", "baseline", "wiki"}
            }
            result["index_metadata"] = {
                **(result.get("index_metadata") or {}),
                "approach": "wiki_ssot",
            }
            return result

    @app.post("/api/query")
    @app.post("/api/ask")
    def post_query(request: Request, payload: Any = Body(...)) -> dict[str, Any]:
        return _answer_query(payload, request=request)

    # --- Wiki 页面 --------------------------------------------------------
    # 两个路由都经过 ``_query_backend``，以复用注入的后端（或对 ``LocalBackend``
    # 使用已固定的快照）：不会为每个请求创建后端实例，列表/详情元数据始终
    # 与返回的页面记录来自同一个活动快照。
    @app.get("/api/wiki/pages")
    def get_wiki_pages(
        query: str = Query(default=""),
        page_type: str = Query(default=""),
        limit: int = Query(
            default=WIKI_PAGE_LIST_DEFAULT_LIMIT, ge=1, le=WIKI_PAGE_LIST_MAX_LIMIT
        ),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        normalized_type = normalize_wiki_page_type_filter(page_type)
        text_query = query.strip() if isinstance(query, str) else ""
        with _query_backend(app) as wiki_backend:
            lister = getattr(wiki_backend, "list_wiki_pages", None)
            if not callable(lister):
                raise BackendError(
                    "活动后端不支持列出 Wiki 页面。",
                    stage="wiki",
                )
            return lister(
                query=text_query,
                page_type=normalized_type,
                limit=limit,
                offset=offset,
            )

    @app.get("/api/wiki/page")
    def get_wiki_page(page_id: str = Query(default="")) -> dict[str, Any]:
        key = page_id.strip() if isinstance(page_id, str) else ""
        if not key:
            raise ValidationFailure(
                "字段 'page_id' 必须为非空字符串。",
                stage="validation",
                field="page_id",
            )
        detail: Any = None
        with _query_backend(app) as wiki_backend:
            detail_getter = getattr(wiki_backend, "get_wiki_page_detail", None)
            if callable(detail_getter):
                detail = detail_getter(key)
            else:
                page_getter = getattr(wiki_backend, "get_wiki_page", None)
                if not callable(page_getter):
                    raise BackendError(
                        "活动后端不支持读取 Wiki 页面。",
                        stage="wiki",
                    )
                raw = page_getter(key)
                if raw is not None:
                    if hasattr(raw, "model_dump"):
                        try:
                            raw = raw.model_dump(mode="json")
                        except Exception:
                            raw = raw.model_dump()
                    if isinstance(raw, dict):
                        meta_getter = getattr(wiki_backend, "index_metadata", None)
                        meta = meta_getter() if callable(meta_getter) else {}
                        detail = wiki_page_detail_from_record(
                            raw,
                            meta if isinstance(meta, dict) else {},
                            fallback_page_id=key,
                        )
        if not isinstance(detail, dict):
            raise NotFoundError(
                f"在活动索引中未找到 Wiki 页面 {key!r}。",
                stage="wiki",
                field="page_id",
            )
        return detail

    def _active_wiki_page_detail(key: str) -> dict[str, Any]:
        detail: Any = None
        with _query_backend(app) as wiki_backend:
            detail_getter = getattr(wiki_backend, "get_wiki_page_detail", None)
            if callable(detail_getter):
                detail = detail_getter(key)
            else:
                page_getter = getattr(wiki_backend, "get_wiki_page", None)
                if not callable(page_getter):
                    raise BackendError(
                        "活动后端不支持读取 Wiki 页面。",
                        stage="wiki",
                    )
                raw = page_getter(key)
                if raw is not None:
                    if hasattr(raw, "model_dump"):
                        try:
                            raw = raw.model_dump(mode="json")
                        except Exception:
                            raw = raw.model_dump()
                    if isinstance(raw, dict):
                        meta_getter = getattr(wiki_backend, "index_metadata", None)
                        meta = meta_getter() if callable(meta_getter) else {}
                        detail = wiki_page_detail_from_record(
                            raw,
                            meta if isinstance(meta, dict) else {},
                            fallback_page_id=key,
                        )
        if not isinstance(detail, dict):
            raise NotFoundError(
                f"在活动索引中未找到 Wiki 页面 {key!r}。",
                stage="wiki",
                field="page_id",
            )
        return detail

    def _redacted_page_result(result: dict[str, Any]) -> dict[str, Any]:
        return _redact_structure(result, resolved_settings)

    @app.put("/api/wiki/page")
    def put_wiki_page(payload: Any = Body(...)) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValidationFailure(
                "请求体必须是一个 JSON 对象。", stage="validation"
            )
        key = _validate_wiki_page_key(payload.get("page_id"))
        if "body" not in payload:
            raise ValidationFailure(
                "字段 'body' 为必填项。", stage="validation", field="body"
            )
        body = payload.get("body")
        commit_message = payload.get("commit_message")
        if commit_message is not None and not isinstance(commit_message, str):
            raise ValidationFailure(
                "字段 'commit_message' 必须为字符串。",
                stage="validation",
                field="commit_message",
            )
        sync_requested = _parse_bool(
            payload.get("sync"), default=False, field="sync"
        )
        if "publish" in payload and payload.get("publish") is not None:
            publish_requested = _parse_bool(
                payload.get("publish"), default=False, field="publish"
            )
            if (
                "sync" in payload
                and payload.get("sync") is not None
                and publish_requested != sync_requested
            ):
                raise ValidationFailure(
                    "同时提供 'sync' 与 'publish' 字段时，二者必须一致。",
                    stage="validation",
                    field="publish",
                )
            sync_requested = publish_requested
        frontmatter_input = (
            payload.get("frontmatter") if "frontmatter" in payload else None
        )
        expected_sha256 = payload.get("expected_sha256")
        if expected_sha256 is not None and not isinstance(expected_sha256, str):
            raise ValidationFailure(
                "字段 'expected_sha256' 必须为字符串。",
                stage="validation",
                field="expected_sha256",
            )
        detail = _active_wiki_page_detail(key)
        canonical_id = str(detail.get("page_id") or "").strip()
        rel_path = str(detail.get("path") or "").strip()
        if not canonical_id or not rel_path:
            raise BackendError(
                "活动索引的页面记录缺少页面 id 或路径。",
                stage="wiki",
            )
        try:
            result = edit_wiki_page(
                resolved_settings,
                app.state.sync_manager,
                page_id=key,
                canonical_page_id=canonical_id,
                rel_path=rel_path,
                body=body,
                commit_message=commit_message,
                sync_requested=sync_requested,
                frontmatter_input=frontmatter_input,
                expected_sha256=expected_sha256,
            )
        except BackendError as exc:
            _raise_redacted(exc, resolved_settings)
        return _redacted_page_result(result)

    def _publish_wiki_page_from_payload(
        key: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        commit_message = payload.get("commit_message")
        if commit_message is not None and not isinstance(commit_message, str):
            raise ValidationFailure(
                "字段 'commit_message' 必须为字符串。",
                stage="validation",
                field="commit_message",
            )
        detail = _active_wiki_page_detail(key)
        canonical_id = str(detail.get("page_id") or "").strip()
        rel_path = str(detail.get("path") or "").strip()
        if not canonical_id or not rel_path:
            raise BackendError(
                "活动索引的页面记录缺少页面 id 或路径。",
                stage="wiki",
            )
        try:
            result = publish_saved_wiki_page(
                resolved_settings,
                app.state.sync_manager,
                page_id=key,
                canonical_page_id=canonical_id,
                rel_path=rel_path,
                commit_message=commit_message,
            )
        except BackendError as exc:
            _raise_redacted(exc, resolved_settings)
        return _redacted_page_result(result)

    @app.post("/api/wiki/page/sync")
    def post_wiki_page_sync(
        payload: dict[str, Any] | None = Body(default=None),
    ) -> dict[str, Any]:
        body = payload or {}
        if not isinstance(body, dict):
            raise ValidationFailure(
                "请求体必须是一个 JSON 对象。", stage="validation"
            )
        key = _validate_wiki_page_key(body.get("page_id"))
        return _publish_wiki_page_from_payload(key, body)

    @app.post("/api/wiki/page/{page_id:path}/sync")
    def post_wiki_page_sync_path(
        page_id: str, payload: dict[str, Any] | None = Body(default=None)
    ) -> dict[str, Any]:
        body = payload or {}
        if not isinstance(body, dict):
            raise ValidationFailure(
                "请求体必须是一个 JSON 对象。", stage="validation"
            )
        key = _validate_wiki_page_key(page_id)
        return _publish_wiki_page_from_payload(key, body)

    # --- 导入 -------------------------------------------------------------
    @app.post("/api/import/upload")
    async def post_import_upload(
        file: UploadFile = File(...),
        title: str | None = Form(default=None),
        issuing_authority: str | None = Form(default=None),
        official_url: str | None = Form(default=None),
        publication_date: str | None = Form(default=None),
        validity_status: str | None = Form(default=None),
        jurisdiction: str | None = Form(default=None),
        auto_compile: str | None = Form(default="true"),
        effective_from: str | None = Form(default=None),
        effective_to: str | None = Form(default=None),
        document_type: str | None = Form(default=None),
    ) -> dict[str, Any]:
        filename = Path(file.filename or "").name
        if not filename:
            raise ValidationFailure("上传的文件必须有文件名。", stage="validation", file=filename or None, field="file")
        suffix = Path(filename).suffix.lower()
        if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
            raise ValidationFailure(
                f"不支持的文件扩展名 {suffix or '<none>'}；支持："
                + ", ".join(sorted(ALLOWED_UPLOAD_EXTENSIONS)),
                stage="validation",
                file=filename,
                field="file",
            )
        try:
            data = await file.read()
        except Exception as exc:
            raise ImportFailure(f"无法读取上传的文件：{exc}", stage="upload", file=filename, field="file") from exc
        finally:
            try:
                await file.close()
            except Exception:
                pass
        if not data:
            raise ValidationFailure("上传的文件为空。", stage="validation", file=filename, field="file")
        if len(data) > resolved_settings.max_upload_bytes:
            raise FileTooLargeError(
                f"上传的文件大小为 {len(data)} 字节，超过 {resolved_settings.max_upload_bytes} 字节的限制。",
                stage="validation",
                file=filename,
                field="file",
                details={"max_upload_bytes": resolved_settings.max_upload_bytes},
            )
        compile_flag = _parse_bool(auto_compile, default=True, field="auto_compile")
        metadata: dict[str, Any] = {}
        for key, value in {
            "title": title,
            "issuing_authority": issuing_authority,
            "official_url": official_url,
            "publication_date": publication_date,
            "validity_status": validity_status,
            "jurisdiction": jurisdiction,
            "effective_from": effective_from,
            "effective_to": effective_to,
            "document_type": document_type,
        }.items():
            if value is not None and str(value).strip() != "":
                metadata[key] = value.strip() if isinstance(value, str) else value

        dirty_before = _capture_dirty(resolved_settings)
        service: SourceService = app.state.source_service
        job = service.import_upload(filename, data, metadata or None)
        processed, outcome = process_import_job(
            resolved_settings,
            job,
            auto_compile=compile_flag,
            preexisting_dirty=dirty_before,
            sync_manager=app.state.sync_manager,
        )
        extra_meta: dict[str, Any] = {}
        if outcome.sync and isinstance(outcome.sync.get("active_index"), dict):
            extra_meta["index_version"] = outcome.sync["active_index"].get("index_version")
            extra_meta["wiki_revision"] = outcome.sync["active_index"].get("wiki_revision")
        if outcome.commit and outcome.commit.get("revision"):
            extra_meta.setdefault("commit_revision", outcome.commit.get("revision"))
        return _job_payload(processed, extra_metadata=extra_meta or None, warnings=outcome.warnings or None)

    @app.get("/api/imports")
    def get_imports(limit: int = Query(default=50, ge=1, le=500)) -> dict[str, Any]:
        service: SourceService = app.state.source_service
        jobs = service.list_jobs(limit=limit)
        return {"items": [_job_payload(job) for job in jobs]}

    @app.get("/api/imports/sources")
    def get_imported_sources() -> dict[str, Any]:
        service: SourceService = app.state.source_service
        return {
            "items": [
                {
                    "source_id": source.get("source_id"),
                    "title": source.get("title"),
                    "imported_at": source.get("imported_at"),
                    "parse_status": source.get("parse_status"),
                    "chunk_count": source.get("chunk_count", 0),
                }
                for source in service.list_sources()
                if isinstance(source, dict)
            ]
        }

    @app.post("/api/imports/{job_id}/retry")
    def post_import_retry(job_id: str) -> dict[str, Any]:
        service: SourceService = app.state.source_service
        store = SourceStore(resolved_settings)
        raw = store.get_job(job_id)
        if raw is None:
            raise NotFoundError(f"未找到导入任务 {job_id!r}。", stage="retry", field="job_id")
        existing = ImportJob.model_validate(raw)
        if existing.status != "failed":
            return _job_payload(existing)

        dirty_before = _capture_dirty(resolved_settings)
        owned, changed_elsewhere = pending_owned_dirty_paths(resolved_settings, existing, dirty_before)
        effective_dirty = set(dirty_before) - set(owned)
        if changed_elsewhere:
            # 我们先前生成的文件现在与存储的哈希不一致：
            # 将其视为用户编辑，不自动提交覆盖它们。
            effective_dirty.update(changed_elsewhere)

        retried = service.retry_job(job_id)
        processed, outcome = process_import_job(
            resolved_settings,
            retried,
            auto_compile=True,
            preexisting_dirty=effective_dirty,
            sync_manager=app.state.sync_manager,
        )
        extra_meta: dict[str, Any] = {}
        if outcome.sync and isinstance(outcome.sync.get("active_index"), dict):
            extra_meta["index_version"] = outcome.sync["active_index"].get("index_version")
            extra_meta["wiki_revision"] = outcome.sync["active_index"].get("wiki_revision")
        if outcome.commit and outcome.commit.get("revision"):
            extra_meta.setdefault("commit_revision", outcome.commit.get("revision"))
        warnings = list(outcome.warnings or [])
        if changed_elsewhere:
            warnings.append(
                "自上次失败尝试以来，先前生成的文件已被修改；已跳过自动提交："
                + ", ".join(changed_elsewhere)
            )
        return _job_payload(processed, extra_metadata=extra_meta or None, warnings=warnings or None)

    # --- 静态前端（若已构建） --------------------------------------------
    dist_dir = Path(resolved_settings.repo_root) / "frontend" / "dist"
    if dist_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="frontend")

    # 关闭缓存的图句柄。
    @app.on_event("shutdown")
    def _shutdown_backend() -> None:
        backend_obj = app.state.backend
        close = getattr(backend_obj, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass

    return app


app = create_app()
