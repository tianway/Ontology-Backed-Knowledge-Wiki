"""Local backend command-line interface.

Commands (see ``backend/__init__.py``): ``serve``, ``doctor``, ``status``,
``validate``, ``discover``, ``download``, ``import-file``, ``import-dir``,
``imports``, ``import-retry``, ``compile``, ``rebuild``, ``sync``,
``hook-install``.

All commands print machine-readable JSON to stdout and return a non-zero exit
code with a structured error envelope on failure.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from .compiler import WikiCompiler, compile_wiki
from .config import Settings
from .errors import BackendError, ConfigurationError, ImportFailure, NotFoundError, ValidationFailure
from .pipeline import (
    clear_pending_artifacts,
    pending_owned_dirty_paths,
    process_import_job,
)
from .sources import (
    Allowlist,
    ImportJob,
    SourceService,
    SourceStore,
    discover_candidates,
    load_candidates_file,
)
from .sync import (
    SyncManager,
    active_index_metadata,
    dirty_paths,
    git_repo_root,
    install_git_hook,
    is_git_repo,
    resolve_main_branch,
)
from .wiki import validate_wiki

_MANAGED_ENV_PREFIXES = (
    "OKW_",
    "QA_",
    "LLM_",
    "OPENAI_",
    "EMBEDDING_",
    "GIT_",
)


def _emit(payload: Any) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n")


def _emit_error(error: BackendError) -> None:
    sys.stderr.write(json.dumps(error.to_dict(), ensure_ascii=False, indent=2, default=str) + "\n")


@contextlib.contextmanager
def _env_scope(env: Mapping[str, str] | None) -> Iterator[None]:
    if env is None:
        yield
        return
    saved = dict(os.environ)
    try:
        for key in list(os.environ):
            if key.startswith(_MANAGED_ENV_PREFIXES):
                os.environ.pop(key, None)
        for key, value in env.items():
            if value is None:
                continue
            text = str(value)
            if text == "":
                continue
            os.environ[str(key)] = text
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)


def _load_settings(env: Mapping[str, str] | None, repo_root: str | None) -> Settings:
    kwargs: dict[str, Any] = {}
    if repo_root:
        kwargs["repo_root"] = Path(repo_root).expanduser()
    if env is not None:
        try:
            return Settings(_env_file=None, **kwargs)
        except Exception as exc:
            raise ConfigurationError(f"Invalid backend configuration: {exc}", stage="config") from exc
    try:
        return Settings(**kwargs)
    except Exception as exc:
        raise ConfigurationError(f"Invalid backend configuration: {exc}", stage="config") from exc


def _job_dict(job: ImportJob, *, warnings: list[str] | None = None, extra_metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    model = job.model_copy(deep=True)
    if extra_metadata:
        model.metadata = {**dict(model.metadata or {}), **extra_metadata}
    data = model.model_dump(mode="json")
    data["can_retry"] = model.status == "failed"
    if warnings:
        data["warnings"] = list(warnings)
    return data


def _capture_dirty(settings: Settings) -> set[str]:
    try:
        return dirty_paths(settings) if is_git_repo(settings) else set()
    except BackendError:
        return set()


def _import_metadata(args: argparse.Namespace) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    for key in (
        "title",
        "issuing_authority",
        "official_url",
        "publication_date",
        "validity_status",
        "jurisdiction",
        "effective_from",
        "effective_to",
        "document_type",
        "rationale",
    ):
        value = getattr(args, key, None)
        if value is not None and str(value).strip() != "":
            meta[key] = str(value).strip()
    return meta


def _pipeline_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "auto_commit": getattr(args, "auto_commit", None),
        "auto_sync": getattr(args, "auto_sync", None),
        "compile_force": bool(getattr(args, "force", False)),
    }


def _process_single_import(
    settings: Settings,
    job: ImportJob,
    *,
    args: argparse.Namespace,
    dirty_before: set[str],
) -> tuple[ImportJob, dict[str, Any]]:
    processed, outcome = process_import_job(
        settings,
        job,
        auto_compile=bool(getattr(args, "compile", False)),
        preexisting_dirty=dirty_before,
        **_pipeline_kwargs(args),
    )
    return processed, {
        "warnings": outcome.warnings,
        "compile": outcome.compile,
        "commit": outcome.commit,
        "sync": outcome.sync,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="backend.cli",
        description="Ontology-Backed Knowledge Wiki local backend CLI",
    )
    parser.add_argument("--repo-root", dest="repo_root", default=None, help="Repository root (default: cwd / OKW_REPO_ROOT)")
    parser.add_argument("--data-dir", dest="data_dir", default=None, help="Data directory relative to repo root")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        # SUPPRESS keeps a global --repo-root when the flag is not repeated.
        p.add_argument("--repo-root", dest="repo_root", default=argparse.SUPPRESS)
        p.add_argument("--data-dir", dest="data_dir", default=argparse.SUPPRESS)

    p_serve = sub.add_parser("serve", help="Run the local FastAPI server")
    add_common(p_serve)
    p_serve.add_argument("--host", default=None)
    p_serve.add_argument("--port", type=int, default=None)

    p_doctor = sub.add_parser("doctor", help="Check runtime dependencies and repository configuration")
    add_common(p_doctor)

    p_status = sub.add_parser("status", help="Show active index and sync state")
    add_common(p_status)

    p_validate = sub.add_parser("validate", help="Validate compiled Wiki pages")
    add_common(p_validate)

    p_discover = sub.add_parser("discover", help="Discover allowlisted official source candidates via LLM")
    add_common(p_discover)
    p_discover.add_argument("--topic", required=True)
    p_discover.add_argument("--max-candidates", type=int, default=10)
    p_discover.add_argument("--output", default=None, help="Write discovery JSON to this path")
    p_discover.add_argument("--download", action="store_true", help="Download/import accepted candidates after discovery")
    p_discover.add_argument("--compile", action="store_true", help="Compile after import (or compile current sources)")
    p_discover.add_argument("--force", action="store_true", help="Force compile all pages")
    p_discover.add_argument("--auto-commit", dest="auto_commit", action=argparse.BooleanOptionalAction, default=None)
    p_discover.add_argument("--auto-sync", dest="auto_sync", action=argparse.BooleanOptionalAction, default=None)

    p_download = sub.add_parser("download", help="Download allowlisted source URLs / candidates file and import them")
    add_common(p_download)
    p_download.add_argument("urls", nargs="*", help="Official allowlisted URLs to download")
    p_download.add_argument("--candidates", default=None, help="Candidates JSON file from 'discover'")
    p_download.add_argument("--title", default=None)
    p_download.add_argument("--issuing-authority", default=None)
    p_download.add_argument("--publication-date", default=None)
    p_download.add_argument("--validity-status", default=None)
    p_download.add_argument("--jurisdiction", default=None)
    p_download.add_argument("--effective-from", default=None)
    p_download.add_argument("--effective-to", default=None)
    p_download.add_argument("--document-type", default=None)
    p_download.add_argument("--compile", action="store_true")
    p_download.add_argument("--force", action="store_true")
    p_download.add_argument("--auto-commit", dest="auto_commit", action=argparse.BooleanOptionalAction, default=None)
    p_download.add_argument("--auto-sync", dest="auto_sync", action=argparse.BooleanOptionalAction, default=None)

    def add_import_meta(p: argparse.ArgumentParser) -> None:
        p.add_argument("--title", default=None)
        p.add_argument("--issuing-authority", default=None)
        p.add_argument("--official-url", default=None)
        p.add_argument("--publication-date", default=None)
        p.add_argument("--validity-status", default=None)
        p.add_argument("--jurisdiction", default=None)
        p.add_argument("--effective-from", default=None)
        p.add_argument("--effective-to", default=None)
        p.add_argument("--document-type", default=None)
        p.add_argument("--rationale", default=None)

    def add_process_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument("--compile", action="store_true", help="Compile Wiki pages after import")
        p.add_argument("--force", action="store_true", help="Force full compile")
        p.add_argument("--auto-commit", dest="auto_commit", action=argparse.BooleanOptionalAction, default=None)
        p.add_argument("--auto-sync", dest="auto_sync", action=argparse.BooleanOptionalAction, default=None)

    p_file = sub.add_parser("import-file", help="Import one local source file")
    add_common(p_file)
    p_file.add_argument("path")
    add_import_meta(p_file)
    add_process_flags(p_file)

    p_dir = sub.add_parser("import-dir", help="Import all supported source files in a directory")
    add_common(p_dir)
    p_dir.add_argument("directory")
    p_dir.add_argument("--recursive", action="store_true")
    p_dir.add_argument("--title-from-stem", action="store_true", default=True)
    add_process_flags(p_dir)

    p_imports = sub.add_parser("imports", help="List recent import jobs")
    add_common(p_imports)
    p_imports.add_argument("--limit", type=int, default=50)

    p_retry = sub.add_parser("import-retry", help="Retry a failed import job (or all failed jobs)")
    add_common(p_retry)
    p_retry.add_argument("job_id", nargs="?", default=None)
    p_retry.add_argument("--limit", type=int, default=50)
    p_retry.add_argument("--compile", action="store_true", default=True)
    p_retry.add_argument("--force", action="store_true")
    p_retry.add_argument("--auto-commit", dest="auto_commit", action=argparse.BooleanOptionalAction, default=None)
    p_retry.add_argument("--auto-sync", dest="auto_sync", action=argparse.BooleanOptionalAction, default=None)

    p_compile = sub.add_parser("compile", help="Compile Wiki pages from imported sources and catalog")
    add_common(p_compile)
    p_compile.add_argument("--force", action="store_true")

    p_rebuild = sub.add_parser("rebuild", help="Full rebuild of graph + vector projections from a merged revision")
    add_common(p_rebuild)
    p_rebuild.add_argument("--revision", default=None, help="Git revision (default: HEAD); must be merged into main")
    p_rebuild.add_argument("--main-branch", default=None)

    p_sync = sub.add_parser("sync", help="Incrementally sync projections from a merged Git revision")
    add_common(p_sync)
    p_sync.add_argument("--revision", default=None, help="Git revision (default: HEAD); must be merged into main")
    p_sync.add_argument("--main-branch", default=None)
    p_sync.add_argument("--rebuild", action="store_true", help="Force a full rebuild instead of incremental update")

    p_hook = sub.add_parser("hook-install", help="Install a Git hook (post-merge) that runs sync HEAD")
    add_common(p_hook)
    p_hook.add_argument("--hook", default="post-merge", choices=["post-merge", "post-rewrite"])
    p_hook.add_argument("--force", action="store_true")

    return parser


# ---------------------------------------------------------------------------
# Command implementations
# ---------------------------------------------------------------------------


def _cmd_serve(args: argparse.Namespace, settings: Settings) -> int:
    try:
        import uvicorn
    except Exception as exc:
        raise ConfigurationError(
            "uvicorn is required for 'serve'; install requirements.txt", stage="serve"
        ) from exc
    from .api import create_app

    app = create_app(settings)
    host = args.host or settings.host
    port = int(args.port or settings.port)
    _emit({"service": "backend.api", "host": host, "port": port, "repo_root": str(settings.repo_root)})
    uvicorn.run(app, host=host, port=port, log_level=str(settings.log_level or "info").lower())
    return 0


def _cmd_doctor(args: argparse.Namespace, settings: Settings) -> int:
    checks: dict[str, dict[str, Any]] = {}
    checks["python"] = {"ok": True, "detail": sys.version.split()[0]}
    for name, module in (("graph_store", "real_ladybug"), ("vector_store", "lancedb")):
        try:
            mod = __import__(module)
            checks[name] = {
                "ok": True,
                "detail": f"{module} {getattr(mod, '__version__', 'unknown')}",
            }
        except Exception as exc:
            checks[name] = {"ok": False, "detail": f"{module} import failed: {exc}"}
    git_ok = False
    git_detail = ""
    try:
        repo = git_repo_root(settings)
        git_ok = True
        git_detail = str(repo)
    except BackendError as exc:
        git_detail = exc.message
    checks["git_repository"] = {"ok": git_ok, "detail": git_detail}
    branch_ok = False
    branch_detail = ""
    if git_ok:
        try:
            branch_detail = resolve_main_branch(settings)
            branch_ok = True
        except BackendError as exc:
            branch_detail = exc.message
    checks["main_branch"] = {"ok": branch_ok, "detail": branch_detail}
    active = active_index_metadata(settings)
    checks["active_index"] = {
        "ok": bool(active),
        "detail": (
            f"{active.get('index_version')} @ {active.get('wiki_revision')}"
            if active
            else "No active index published yet (run 'sync' or 'rebuild')."
        ),
    }
    try:
        allow = Allowlist.load(settings.allowlist_path)
        checks["source_allowlist"] = {"ok": True, "detail": f"{len(allow.entries)} allowlisted domains"}
    except Exception as exc:
        checks["source_allowlist"] = {"ok": False, "detail": f"{type(exc).__name__}: {exc}"}
    warnings = settings.config_warnings()
    critical = ("python", "graph_store", "vector_store", "git_repository")
    ok = all(checks[key]["ok"] for key in critical)
    _emit(
        {
            "ok": ok,
            "checks": checks,
            "active_index": active,
            "config_warnings": warnings,
            "repo_root": str(settings.repo_root),
            "data_path": str(settings.data_path),
        }
    )
    return 0 if ok else 1


def _cmd_status(args: argparse.Namespace, settings: Settings) -> int:
    manager = SyncManager(settings)
    st = manager.status()
    _emit(
        {
            "service_status": "ok",
            "active_index": st.get("active_index") or {},
            "sync": st.get("sync") or {},
            "history": st.get("history") or [],
            "config_warnings": settings.config_warnings(),
        }
    )
    return 0


def _cmd_validate(args: argparse.Namespace, settings: Settings) -> int:
    store = SourceStore(settings)
    manifest = store.load_manifest()
    result = validate_wiki(settings.wiki_path, sources_manifest=manifest)
    payload = result.to_dict()
    payload["wiki_path"] = str(settings.wiki_path)
    _emit(payload)
    return 0 if result.ok else 1


def _cmd_discover(args: argparse.Namespace, settings: Settings) -> int:
    if args.max_candidates < 1:
        raise ValidationFailure("--max-candidates must be >= 1", stage="discover", field="max_candidates")
    result = discover_candidates(
        args.topic, settings, max_candidates=int(args.max_candidates)
    )
    result_dict = result.to_dict()
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result_dict, ensure_ascii=False, indent=2), encoding="utf-8")
    output: dict[str, Any] = {"discovery": result_dict, "candidate_count": len(result.candidates)}
    jobs: list[dict[str, Any]] = []
    compile_info: dict[str, Any] | None = None
    warnings: list[str] = []
    failures = 0
    if args.download:
        service = SourceService(settings)
        dirty_before = _capture_dirty(settings)
        raw_jobs: list[ImportJob] = []
        for cand in result.candidates:
            try:
                job = service.import_url(cand.url, cand.metadata_dict())
                raw_jobs.append(job)
            except BackendError as exc:
                failures += 1
                jobs.append(
                    {
                        "url": cand.url,
                        "title": cand.title,
                        "status": "failed",
                        "error": exc.message,
                        "error_stage": exc.stage or "import",
                        "error_code": exc.code,
                    }
                )
        for job in raw_jobs:
            if args.compile:
                processed, outcome = process_import_job(
                    settings,
                    job,
                    auto_compile=True,
                    preexisting_dirty=dirty_before,
                    compile_force=bool(args.force),
                    auto_commit=args.auto_commit,
                    auto_sync=args.auto_sync,
                )
                warnings.extend(outcome.warnings)
                if processed.status == "failed":
                    failures += 1
                jobs.append(
                    _job_dict(
                        processed,
                        warnings=outcome.warnings,
                        extra_metadata={
                            "compile": outcome.compile,
                            "commit": outcome.commit,
                            "sync": outcome.sync,
                        },
                    )
                )
            else:
                if job.status == "failed":
                    failures += 1
                jobs.append(_job_dict(job))
    elif args.compile:
        try:
            compiled = compile_wiki(settings, force=bool(args.force))
            compile_info = {"ok": True, **compiled.to_dict()}
            warnings.extend(compiled.warnings)
        except BackendError as exc:
            compile_info = {"ok": False, "error": exc.message, "error_code": exc.code}
            failures += 1
    output["jobs"] = jobs
    if compile_info is not None:
        output["compile"] = compile_info
    if warnings:
        output["warnings"] = warnings
    output["failed"] = failures
    _emit(output)
    return 1 if failures else 0


def _cmd_download(args: argparse.Namespace, settings: Settings) -> int:
    targets: list[dict[str, Any]] = []
    if args.candidates:
        candidates = load_candidates_file(args.candidates)
        for cand in candidates:
            meta = cand.metadata_dict()
            targets.append({"url": cand.url, "metadata": meta})
    for url in args.urls:
        meta = _import_metadata(args)
        targets.append({"url": url, "metadata": meta})
    if not targets:
        raise ValidationFailure(
            "No URLs or --candidates file supplied to download.", stage="download", field="urls"
        )

    service = SourceService(settings)
    dirty_before = _capture_dirty(settings)
    warnings: list[str] = []
    entries: list[dict[str, Any]] = []
    failures = 0
    raw_jobs: list[ImportJob] = []
    for target in targets:
        try:
            job = service.import_url(str(target["url"]), target.get("metadata") or None)
            raw_jobs.append(job)
        except BackendError as exc:
            failures += 1
            entries.append(
                {
                    "url": target["url"],
                    "status": "failed",
                    "error": exc.message,
                    "error_stage": exc.stage or "download",
                    "error_code": exc.code,
                }
            )
    for job in raw_jobs:
        if args.compile:
            processed, outcome = process_import_job(
                settings,
                job,
                auto_compile=True,
                preexisting_dirty=dirty_before,
                compile_force=bool(args.force),
                auto_commit=args.auto_commit,
                auto_sync=args.auto_sync,
            )
            warnings.extend(outcome.warnings)
            if processed.status == "failed":
                failures += 1
            entries.append(
                _job_dict(
                    processed,
                    warnings=outcome.warnings,
                    extra_metadata={
                        "compile": outcome.compile,
                        "commit": outcome.commit,
                        "sync": outcome.sync,
                    },
                )
            )
        else:
            if job.status == "failed":
                failures += 1
            entries.append(_job_dict(job))
    payload: dict[str, Any] = {"jobs": entries, "failed": failures}
    if warnings:
        payload["warnings"] = warnings
    _emit(payload)
    return 1 if failures else 0


def _cmd_import_file(args: argparse.Namespace, settings: Settings) -> int:
    service = SourceService(settings)
    dirty_before = _capture_dirty(settings)
    metadata = _import_metadata(args)
    job = service.import_local_file(args.path, metadata or None)
    processed, outcome = process_import_job(
        settings,
        job,
        auto_compile=bool(args.compile),
        preexisting_dirty=dirty_before,
        compile_force=bool(args.force),
        auto_commit=args.auto_commit,
        auto_sync=args.auto_sync,
    )
    _emit(
        {
            "job": _job_dict(
                processed,
                warnings=outcome.warnings,
                extra_metadata={
                    "compile": outcome.compile,
                    "commit": outcome.commit,
                    "sync": outcome.sync,
                },
            ),
            "warnings": outcome.warnings,
        }
    )
    return 1 if processed.status == "failed" else 0


def _cmd_import_dir(args: argparse.Namespace, settings: Settings) -> int:
    root = Path(args.directory)
    if not root.exists() or not root.is_dir():
        raise NotFoundError(f"Import directory not found: {root}", stage="import", field="directory")
    iterator = root.rglob("*") if args.recursive else root.glob("*")
    supported = {".pdf", ".docx", ".md", ".markdown", ".txt"}
    files = sorted(
        p
        for p in iterator
        if p.is_file()
        and p.suffix.lower() in supported
        and not any(part.startswith((".", "_")) for part in p.relative_to(root).parts)
    )
    service = SourceService(settings)
    dirty_before = _capture_dirty(settings)
    jobs_out: list[dict[str, Any]] = []
    warnings: list[str] = []
    failures = 0
    for path in files:
        metadata: dict[str, Any] = {}
        if args.title_from_stem:
            metadata["title"] = path.stem
        try:
            job = service.import_local_file(path, metadata or None)
        except BackendError as exc:
            failures += 1
            jobs_out.append(
                {
                    "filename": path.name,
                    "status": "failed",
                    "error": exc.message,
                    "error_stage": exc.stage or "import",
                    "error_code": exc.code,
                }
            )
            continue
        if args.compile:
            processed, outcome = process_import_job(
                settings,
                job,
                auto_compile=True,
                preexisting_dirty=dirty_before,
                compile_force=bool(args.force),
                auto_commit=args.auto_commit,
                auto_sync=args.auto_sync,
            )
            warnings.extend(outcome.warnings)
            if processed.status == "failed":
                failures += 1
            jobs_out.append(
                _job_dict(
                    processed,
                    warnings=outcome.warnings,
                    extra_metadata={
                        "compile": outcome.compile,
                        "commit": outcome.commit,
                        "sync": outcome.sync,
                    },
                )
            )
        else:
            if job.status == "failed":
                failures += 1
            jobs_out.append(_job_dict(job))
    payload: dict[str, Any] = {
        "directory": str(root),
        "file_count": len(files),
        "jobs": jobs_out,
        "failed": failures,
    }
    if warnings:
        payload["warnings"] = warnings
    _emit(payload)
    return 1 if failures else 0


def _cmd_imports(args: argparse.Namespace, settings: Settings) -> int:
    if args.limit < 1:
        raise ValidationFailure("--limit must be >= 1", stage="validation", field="limit")
    service = SourceService(settings)
    jobs = service.list_jobs(limit=int(args.limit))
    _emit({"items": [_job_dict(job) for job in jobs]})
    return 0


def _cmd_import_retry(args: argparse.Namespace, settings: Settings) -> int:
    service = SourceService(settings)
    store = SourceStore(settings)
    if args.job_id:
        raw = store.get_job(args.job_id)
        if raw is None:
            raise NotFoundError(
                f"Import job {args.job_id!r} was not found.", stage="retry", field="job_id"
            )
        job_ids = [args.job_id]
    else:
        manifest = store.load_manifest()
        job_ids = [
            str(job["job_id"])
            for job in manifest.get("jobs", [])
            if job.get("status") == "failed"
        ][: max(1, int(args.limit))]
    outputs: list[dict[str, Any]] = []
    failures = 0
    warnings: list[str] = []
    for job_id in job_ids:
        raw = store.get_job(job_id)
        if raw is None:
            continue
        existing = ImportJob.model_validate(raw)
        if existing.status != "failed":
            outputs.append(_job_dict(existing))
            continue
        dirty_before = _capture_dirty(settings)
        owned, changed_elsewhere = pending_owned_dirty_paths(settings, existing, dirty_before)
        effective_dirty = set(dirty_before) - set(owned)
        if changed_elsewhere:
            effective_dirty.update(changed_elsewhere)
        retried = service.retry_job(job_id)
        processed, outcome = process_import_job(
            settings,
            retried,
            auto_compile=bool(args.compile),
            preexisting_dirty=effective_dirty,
            compile_force=bool(args.force),
            auto_commit=args.auto_commit,
            auto_sync=args.auto_sync,
        )
        warnings.extend(outcome.warnings)
        if changed_elsewhere:
            warnings.append(
                "Previously generated files were modified since the failed attempt: "
                + ", ".join(changed_elsewhere)
            )
        if processed.status == "failed":
            failures += 1
        outputs.append(
            _job_dict(
                processed,
                warnings=outcome.warnings,
                extra_metadata={
                    "compile": outcome.compile,
                    "commit": outcome.commit,
                    "sync": outcome.sync,
                },
            )
        )
    payload: dict[str, Any] = {"items": outputs, "failed": failures}
    if warnings:
        payload["warnings"] = warnings
    _emit(payload)
    return 1 if failures else 0


def _cmd_compile(args: argparse.Namespace, settings: Settings) -> int:
    result = WikiCompiler(settings).compile(force=bool(args.force))
    payload = {"ok": True, **result.to_dict()}
    _emit(payload)
    return 0


def _cmd_sync(args: argparse.Namespace, settings: Settings) -> int:
    manager = SyncManager(settings)
    result = manager.sync(
        revision=args.revision,
        rebuild=bool(getattr(args, "rebuild", False)),
        main_branch=args.main_branch,
    )
    _emit(result.to_dict())
    return 0


def _cmd_rebuild(args: argparse.Namespace, settings: Settings) -> int:
    manager = SyncManager(settings)
    result = manager.rebuild(revision=args.revision, main_branch=args.main_branch)
    _emit(result.to_dict())
    return 0


def _cmd_hook_install(args: argparse.Namespace, settings: Settings) -> int:
    path = install_git_hook(settings, hook=args.hook, force=bool(args.force))
    _emit(
        {
            "installed": str(path),
            "hook": args.hook,
            "force": bool(args.force),
            "revision": "HEAD",
        }
    )
    return 0


_COMMANDS = {
    "serve": _cmd_serve,
    "doctor": _cmd_doctor,
    "status": _cmd_status,
    "validate": _cmd_validate,
    "discover": _cmd_discover,
    "download": _cmd_download,
    "import-file": _cmd_import_file,
    "import-dir": _cmd_import_dir,
    "imports": _cmd_imports,
    "import-retry": _cmd_import_retry,
    "compile": _cmd_compile,
    "sync": _cmd_sync,
    "rebuild": _cmd_rebuild,
    "hook-install": _cmd_hook_install,
}


def main(argv: Sequence[str] | None = None, *, env: Mapping[str, str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    handler = _COMMANDS.get(args.command)
    if handler is None:
        parser.error(f"unknown command: {args.command}")
    try:
        with _env_scope(env):
            settings = _load_settings(env, getattr(args, "repo_root", None))
            data_dir_override = getattr(args, "data_dir", None)
            if data_dir_override:
                settings = settings.model_copy(update={"data_dir": Path(data_dir_override)})
            return int(handler(args, settings))
    except BackendError as exc:
        _emit_error(exc)
        return 1
    except Exception as exc:
        _emit_error(
            BackendError(
                f"{type(exc).__name__}: {exc}",
                stage=str(getattr(args, "command", "cli")),
            )
        )
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
