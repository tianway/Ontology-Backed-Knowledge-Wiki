"""FastAPI application exposing the local backend contract.

Endpoints align with ``docs/API_CONTRACT.md`` and ``frontend/src/api.ts``:

* ``GET  /api/status`` (aliases ``/api/health``) and ``GET /api/sync/status``
* ``POST /api/query`` (alias ``/api/ask``)
* ``POST /api/import/upload``, ``GET /api/imports``,
  ``POST /api/imports/{job_id}/retry``
* ``POST /api/sync/run``, ``POST /api/sync/retry``, ``POST /api/rebuild``

Business errors are mapped to the documented JSON error envelope.  API tests
inject an explicit deterministic generation client; the production path builds
the real OpenAI-compatible client from configuration and never fabricates
answer content.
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
from .pipeline import pending_owned_dirty_paths, process_import_job
from .sources import ImportJob, SourceService, SourceStore
from .sync import SyncManager, dirty_paths, is_git_repo
from .wiki_edit import (
    edit_wiki_page,
    publish_saved_wiki_page,
    redact_secrets,
)

try:  # QA package lives alongside backend under src/.
    from qa.answer import VectorRAGEngine, WikiQAEngine
    from qa.api_adapter import answer_to_api_payload
    from qa.config import ConfigurationError as QAConfigurationError
    from qa.config import ModelConfig
    from qa.config import QAConfig
    from qa.config import RerankConfig
    from qa.llm import build_generation_client
    from qa.models import QueryOptions, QueryRequest
    from qa.user_role import normalize_user_role, resolve_request_user_role
except Exception as exc:  # pragma: no cover - import error surfaces clearly at runtime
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
        f"Field {field!r} must be a boolean (true/false), got {value!r}",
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
            f"Field {field!r} must be YYYY-MM-DD, got {value!r}",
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
    """Validate a client-supplied Wiki page identifier (never a raw path)."""
    if not isinstance(value, str):
        raise ValidationFailure(
            "Field 'page_id' must be a non-empty string.",
            stage="validation",
            field="page_id",
        )
    key = value.strip()
    if not key:
        raise ValidationFailure(
            "Field 'page_id' must be a non-empty string.",
            stage="validation",
            field="page_id",
        )
    if "\x00" in key:
        raise ValidationFailure(
            "Field 'page_id' must not contain NUL bytes.",
            stage="validation",
            field="page_id",
        )
    normalized = key.replace("\\", "/")
    if normalized.startswith("/") or _WINDOWS_ABS_RE.match(normalized):
        raise ValidationFailure(
            "Field 'page_id' must be a Wiki page identifier, not an absolute "
            "filesystem path.",
            stage="validation",
            field="page_id",
        )
    parts = [part for part in normalized.split("/") if part not in {"", "."}]
    if any(part == ".." for part in parts):
        raise ValidationFailure(
            "Field 'page_id' must not contain path traversal segments ('..').",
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
        raise QAConfigurationError(f"QA package could not be imported: {_QA_IMPORT_ERROR}")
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
        timeout_seconds=settings.llm_timeout,
    )
    if RerankConfig is not None:
        # Settings resolves .env plus OKW_*/QA_*/RERANK_* aliases; rerank stays
        # disabled unless explicitly enabled.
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
) -> FastAPI:
    resolved_settings = settings or Settings()
    app = FastAPI(
        title="Ontology-Backed Knowledge Wiki Backend",
        version="0.1.0",
    )
    app.state.settings = resolved_settings
    app.state.backend = backend if backend is not None else LocalBackend(resolved_settings)
    app.state.sync_manager = sync_manager or SyncManager(resolved_settings)
    app.state.source_service = source_service or SourceService(resolved_settings)
    app.state.qa_config = qa_config
    app.state.llm_client = llm_client

    cors_origins = resolved_settings.cors_origin_list
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins or ["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # --- error handlers ---------------------------------------------------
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
        message = first.get("msg") or "Request validation failed"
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

    # --- status -----------------------------------------------------------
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
            raise ValidationFailure("Request body must be a JSON object.", stage="validation")
        revision = body.get("revision")
        if revision is not None and not isinstance(revision, str):
            raise ValidationFailure("Field 'revision' must be a string.", stage="validation", field="revision")
        if isinstance(revision, str) and not revision.strip():
            revision = None
        rebuild = _parse_bool(body.get("rebuild"), default=False, field="rebuild")
        main_branch = body.get("main_branch")
        if main_branch is not None and not isinstance(main_branch, str):
            raise ValidationFailure("Field 'main_branch' must be a string.", stage="validation", field="main_branch")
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
            raise ValidationFailure("Field 'revision' must be a string.", stage="validation", field="revision")
        result = manager.rebuild(revision=revision or None)
        return {
            "sync": result.sync,
            "active_index": result.active_index,
            "history": result.history,
        }

    # --- queries ----------------------------------------------------------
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
            raise QAConfigurationError("QA generation client is unavailable.")
        return build_generation_client(config.llm)

    def _answer_query(payload: Any, *, request: Request | None = None) -> dict[str, Any]:
        # Request body is parsed as a plain dict on purpose: only the optional
        # top-level `user_role` field is read for presentation focus; nested
        # options, other body keys, query string and headers are ignored.
        if not isinstance(payload, dict):
            raise ValidationFailure("Request body must be a JSON object.", stage="validation")
        question_raw = payload.get("question")
        if not isinstance(question_raw, str) or not question_raw.strip():
            raise ValidationFailure("Field 'question' must be a non-empty string.", stage="validation", field="question")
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
                f"Unsupported mode {raw_mode!r}; expected 'wiki', 'vector_baseline' or 'compare'.",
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
            raise QAConfigurationError(f"QA package could not be imported: {_QA_IMPORT_ERROR}")

        top_k_raw = options_raw.get("top_k", payload.get("top_k"))
        top_k = config.retrieval.top_k
        if top_k_raw is not None:
            try:
                top_k = max(1, int(top_k_raw))
            except (TypeError, ValueError) as exc:
                raise ValidationFailure(
                    f"Field 'top_k' must be an integer, got {top_k_raw!r}",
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
                    f"Field 'graph_hops' must be an integer, got {graph_hops_raw!r}",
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

        # Presentation role priority: authenticated request.user profile role,
        # then optional top-level body `user_role`, then the local-development
        # OKW_USER_ROLE fallback.  Invalid/unknown values are ignored safely.
        # It is passed per call and never stored on the app or engines.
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
            # compare: both engines read the same pinned snapshot.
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

    # --- wiki pages -------------------------------------------------------
    # Both routes go through ``_query_backend`` so the injected backend (or a
    # pinned snapshot for ``LocalBackend``) is reused: no per-request backend
    # instance is created and list/detail metadata always comes from the same
    # active snapshot as the returned page records.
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
                    "The active backend does not support listing Wiki pages.",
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
                "Field 'page_id' must be a non-empty string.",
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
                        "The active backend does not support reading Wiki pages.",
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
                f"Wiki page {key!r} was not found in the active index.",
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
                        "The active backend does not support reading Wiki pages.",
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
                f"Wiki page {key!r} was not found in the active index.",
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
                "Request body must be a JSON object.", stage="validation"
            )
        key = _validate_wiki_page_key(payload.get("page_id"))
        if "body" not in payload:
            raise ValidationFailure(
                "Field 'body' is required.", stage="validation", field="body"
            )
        body = payload.get("body")
        commit_message = payload.get("commit_message")
        if commit_message is not None and not isinstance(commit_message, str):
            raise ValidationFailure(
                "Field 'commit_message' must be a string.",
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
                    "Fields 'sync' and 'publish' must agree when both are provided.",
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
                "Field 'expected_sha256' must be a string.",
                stage="validation",
                field="expected_sha256",
            )
        detail = _active_wiki_page_detail(key)
        canonical_id = str(detail.get("page_id") or "").strip()
        rel_path = str(detail.get("path") or "").strip()
        if not canonical_id or not rel_path:
            raise BackendError(
                "The active index page record is missing its page id or path.",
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
                "Field 'commit_message' must be a string.",
                stage="validation",
                field="commit_message",
            )
        detail = _active_wiki_page_detail(key)
        canonical_id = str(detail.get("page_id") or "").strip()
        rel_path = str(detail.get("path") or "").strip()
        if not canonical_id or not rel_path:
            raise BackendError(
                "The active index page record is missing its page id or path.",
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
                "Request body must be a JSON object.", stage="validation"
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
                "Request body must be a JSON object.", stage="validation"
            )
        key = _validate_wiki_page_key(page_id)
        return _publish_wiki_page_from_payload(key, body)

    # --- imports ----------------------------------------------------------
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
            raise ValidationFailure("Uploaded file must have a filename.", stage="validation", file=filename or None, field="file")
        suffix = Path(filename).suffix.lower()
        if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
            raise ValidationFailure(
                f"Unsupported file extension {suffix or '<none>'}; supported: "
                + ", ".join(sorted(ALLOWED_UPLOAD_EXTENSIONS)),
                stage="validation",
                file=filename,
                field="file",
            )
        try:
            data = await file.read()
        except Exception as exc:
            raise ImportFailure(f"Could not read uploaded file: {exc}", stage="upload", file=filename, field="file") from exc
        finally:
            try:
                await file.close()
            except Exception:
                pass
        if not data:
            raise ValidationFailure("Uploaded file is empty.", stage="validation", file=filename, field="file")
        if len(data) > resolved_settings.max_upload_bytes:
            raise FileTooLargeError(
                f"Uploaded file is {len(data)} bytes, exceeding limit of {resolved_settings.max_upload_bytes} bytes.",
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

    @app.post("/api/imports/{job_id}/retry")
    def post_import_retry(job_id: str) -> dict[str, Any]:
        service: SourceService = app.state.source_service
        store = SourceStore(resolved_settings)
        raw = store.get_job(job_id)
        if raw is None:
            raise NotFoundError(f"Import job {job_id!r} was not found.", stage="retry", field="job_id")
        existing = ImportJob.model_validate(raw)
        if existing.status != "failed":
            return _job_payload(existing)

        dirty_before = _capture_dirty(resolved_settings)
        owned, changed_elsewhere = pending_owned_dirty_paths(resolved_settings, existing, dirty_before)
        effective_dirty = set(dirty_before) - set(owned)
        if changed_elsewhere:
            # Files we previously generated now differ from our stored hashes:
            # treat them as user edits and do not auto-commit over them.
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
                "Previously generated files were modified since the failed attempt; auto-commit skipped for: "
                + ", ".join(changed_elsewhere)
            )
        return _job_payload(processed, extra_metadata=extra_meta or None, warnings=warnings or None)

    # --- static frontend (if built) --------------------------------------
    dist_dir = Path(resolved_settings.repo_root) / "frontend" / "dist"
    if dist_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="frontend")

    # Close cached graph handles on shutdown.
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
