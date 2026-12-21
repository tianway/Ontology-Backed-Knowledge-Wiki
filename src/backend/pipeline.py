"""导入 -> 编译 -> 定向 Git 提交 -> 原子投影同步流水线。

供 HTTP 导入/重试端点与 CLI 批处理命令共用。关键不变量：

* 只有已提交的内容才能发布；投影同步读取的是 Git 修订版本快照，
  绝不读取工作区。
* 自动提交只暂存本次导入/编译生成的路径（来源快照、编译出的 Wiki
  页面、清单）。这些路径下预先存在的脏或已暂存用户修改会导致跳过
  自动提交/同步，而不是把它们一并卷入。
* 失败会记录在导入任务上，带有可操作的阶段/错误，并且可以重试。
  失败尝试不会提交生成文件；其内容哈希记录在任务上，使重试能够
  识别自己的产物，同时不忽略之后的用户修改。
"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .compiler import CompileResult, WikiCompiler
from .config import Settings
from .errors import BackendError, NotFoundError
from .sources import ImportJob, SourceStore, atomic_write_text, utcnow_iso
from .sync import (
    SyncManager,
    commit_paths,
    dirty_paths,
    is_git_repo,
    resolve_main_branch,
    run_git,
    git_repo_root,
)

PENDING_KEY = "_okw_pending_files"


@dataclass
class PipelineOutcome:
    job: ImportJob
    compile: dict[str, Any] | None = None
    commit: dict[str, Any] | None = None
    sync: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)
    stage: str = "done"


def _sha256_file(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _repo_rel(settings: Settings, path: Path) -> str:
    repo = git_repo_root(settings)
    try:
        return path.resolve().relative_to(repo.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _data_rel(settings: Settings, *parts: str) -> str:
    rel = _repo_rel(settings, settings.data_path)
    return "/".join([rel.rstrip("/"), *[str(p).strip("/") for p in parts if str(p).strip("/")]])


def _candidate_generated_paths(
    settings: Settings, job: ImportJob, result: CompileResult | None
) -> list[str]:
    """属于本次导入/编译的仓库相对生成路径。"""
    data_rel = _repo_rel(settings, settings.data_path).rstrip("/")
    paths: list[str] = []
    if job.source_id:
        paths.append(f"{data_rel}/sources/{job.source_id}")
    manifest_files = (
        settings.imports_manifest_path,
        settings.manifests_path / "import_manifest.md",
        settings.manifests_path / "compile_summary.md",
        settings.manifests_path / "compile_summary.json",
    )
    for path in manifest_files:
        paths.append(_repo_rel(settings, path))
    if job.source_id:
        paths.append(f"{data_rel}/wiki/sources/{job.source_id}.md")
    if result is not None:
        for page in [*result.added, *result.updated, *result.removed]:
            paths.append(f"{data_rel}/wiki/{str(page).replace(chr(92), '/').lstrip('/')}")
    # 去重并保持顺序。
    return list(dict.fromkeys(p for p in paths if p))


_PENDING_LOCK = threading.RLock()


def _pending_store_path(settings: Settings) -> Path:
    return settings.sync_path / "pending_artifacts.json"


def _read_pending_store(settings: Settings) -> dict[str, Any]:
    path = _pending_store_path(settings)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_pending_store(settings: Settings, data: dict[str, Any]) -> None:
    path = _pending_store_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2, default=str))


def store_pending_artifacts(settings: Settings, job_id: str, hashes: dict[str, str]) -> None:
    with _PENDING_LOCK:
        data = _read_pending_store(settings)
        if hashes:
            data[job_id] = hashes
        else:
            data.pop(job_id, None)
        _write_pending_store(settings, data)


def clear_pending_artifacts(settings: Settings, job_id: str) -> None:
    store_pending_artifacts(settings, job_id, {})


def collect_pending_generated(
    settings: Settings, job: ImportJob, result: CompileResult | None = None
) -> dict[str, str]:
    """记录失败尝试后仍未提交的生成文件哈希。"""
    hashes: dict[str, str] = {}
    if not is_git_repo(settings):
        return hashes
    try:
        rels = _candidate_generated_paths(settings, job, result)
    except BackendError:
        return hashes
    repo = git_repo_root(settings)
    roots = [repo / rel for rel in rels]
    files: list[Path] = []
    for root in roots:
        if root.is_file():
            files.append(root)
        elif root.is_dir():
            for path in sorted(root.rglob("*")):
                if path.is_file() and not path.name.endswith(".lock"):
                    files.append(path)
    for path in files:
        try:
            rel = path.resolve().relative_to(repo.resolve()).as_posix()
        except ValueError:
            continue
        digest = _sha256_file(path)
        if digest:
            hashes[rel] = digest
    return hashes


def pending_owned_dirty_paths(
    settings: Settings, job: ImportJob, current_dirty: set[str]
) -> tuple[set[str], list[str]]:
    """返回 (本任务先前失败尝试创建且未改动的路径, 警告)。"""
    with _PENDING_LOCK:
        store = _read_pending_store(settings)
        stored = store.get(job.job_id)
    if not isinstance(stored, dict):
        # 旧版/回退的元数据形式。
        stored = (job.metadata or {}).get(PENDING_KEY)
    if not isinstance(stored, dict) or not is_git_repo(settings):
        return set(), []
    repo = git_repo_root(settings)
    owned: set[str] = set()
    changed_by_others: list[str] = []
    for rel, expected in stored.items():
        rel_posix = str(rel).replace("\\", "/")
        if not isinstance(expected, str):
            continue
        path = repo / rel_posix
        actual = _sha256_file(path) if path.is_file() else None
        if actual is not None and actual == expected:
            if rel_posix in current_dirty:
                owned.add(rel_posix)
        elif rel_posix in current_dirty:
            changed_by_others.append(rel_posix)
    return owned, changed_by_others


def _record_job(store: SourceStore, job: ImportJob) -> ImportJob:
    job.updated_at = utcnow_iso()
    return store.record_job(job)


def _merge_metadata(job: ImportJob, updates: dict[str, Any]) -> ImportJob:
    copy = job.model_copy(deep=True)
    meta = dict(copy.metadata or {})
    meta.update(updates)
    copy.metadata = meta
    return copy


def _current_branch(settings: Settings) -> str | None:
    try:
        repo = git_repo_root(settings)
    except BackendError:
        return None
    proc = run_git(repo, "symbolic-ref", "--quiet", "--short", "HEAD")
    if proc.returncode != 0:
        return None
    branch = (proc.stdout or b"").decode("utf-8", errors="replace").strip()
    return branch or None


def _active_revision(settings: Settings) -> str | None:
    from .sync import active_index_metadata

    meta = active_index_metadata(settings)
    return str(meta.get("wiki_revision") or "") or None


def process_import_job(
    settings: Settings,
    job: ImportJob,
    *,
    auto_compile: bool = True,
    compile_force: bool = False,
    auto_commit: bool | None = None,
    auto_sync: bool | None = None,
    preexisting_dirty: set[str] | None = None,
    sync_manager: SyncManager | None = None,
) -> tuple[ImportJob, PipelineOutcome]:
    """编译并选择性提交/发布单个导入来源任务。"""
    store = SourceStore(settings)
    current = job.model_copy(deep=True)
    outcome = PipelineOutcome(job=current)
    # 从当前尝试中移除归属元数据；调用方可能在调用我们之前
    # 已经用它计算过 preexisting_dirty。
    meta = dict(current.metadata or {})
    prior_pending = meta.pop(PENDING_KEY, None)
    current.metadata = meta
    dirty_before = set(preexisting_dirty or set())

    def fail(stage: str, message: str, *, compile_dict: dict[str, Any] | None = None) -> tuple[ImportJob, PipelineOutcome]:
        current.status = "failed"
        current.index_status = "failed"
        current.error = message
        current.error_stage = stage
        current.updated_at = utcnow_iso()
        if compile_dict is not None:
            outcome.compile = compile_dict
        recorded = _record_job(store, current)
        pending = collect_pending_generated(settings, recorded, None)
        store_pending_artifacts(settings, recorded.job_id, pending)
        outcome.job = recorded
        outcome.stage = stage
        return recorded, outcome

    if current.status == "failed" and current.error_stage not in {"sync", "compile", "validation", "git", "commit"}:
        # SourceService 记录的解析/下载失败：保留其错误并
        # 标记为未尝试建立索引；保留重试元数据。
        current.index_status = "failed"
        recorded = _record_job(store, current)
        pending = collect_pending_generated(settings, recorded, None)
        store_pending_artifacts(settings, recorded.job_id, pending)
        outcome.job = recorded
        outcome.stage = "parse"
        return recorded, outcome

    if current.parse_status not in {"ok", "partial"}:
        current.status = "failed"
        current.index_status = "failed"
        if not current.error:
            current.error = f"来源未能成功解析（parse_status={current.parse_status!r}）"
        current.error_stage = current.error_stage or "parse"
        recorded = _record_job(store, current)
        pending = collect_pending_generated(settings, recorded, None)
        store_pending_artifacts(settings, recorded.job_id, pending)
        outcome.job = recorded
        outcome.stage = "parse"
        return recorded, outcome

    if not auto_compile:
        current.status = "parsed"
        current.index_status = "pending"
        current.error = None
        current.error_stage = None
        recorded = _record_job(store, current)
        clear_pending_artifacts(settings, recorded.job_id)
        outcome.job = recorded
        outcome.warnings.append("已禁用 auto_compile；来源已导入但未编译")
        outcome.stage = "imported"
        return recorded, outcome

    # --- 编译 ----------------------------------------------------------
    try:
        compile_result = WikiCompiler(settings).compile(force=compile_force)
    except BackendError as exc:
        compile_info = {"ok": False, "error": exc.message, "error_code": exc.code}
        outcome.warnings.append(exc.message)
        return fail(exc.stage or "compile", exc.message, compile_dict=compile_info)
    except Exception as exc:  # 防御性处理：保留清晰错误，使任务可重试
        return fail("compile", f"{type(exc).__name__}: {exc}")

    compile_dict = compile_result.to_dict()
    compile_dict["ok"] = True
    outcome.compile = compile_dict
    outcome.warnings.extend(compile_result.warnings or [])

    if current.source_id:
        wiki_rel = store.wiki_page_rel(current.source_id)
        if (settings.wiki_path / wiki_rel).exists():
            current.wiki_page = store.wiki_page_display(current.source_id)
    current.error = None
    current.error_stage = None
    current = _merge_metadata(
        current,
        {
            PENDING_KEY: {},
            "compile": {
                "summary_path": compile_result.summary_path,
                "added": list(compile_result.added),
                "updated": list(compile_result.updated),
                "removed": list(compile_result.removed),
            },
        },
    )

    commit_enabled = settings.auto_commit if auto_commit is None else auto_commit
    sync_enabled = settings.auto_sync if auto_sync is None else auto_sync

    git_repo = False
    try:
        git_repo = is_git_repo(settings)
    except BackendError:
        git_repo = False

    if not git_repo:
        current.status = "parsed"
        current.index_status = "pending"
        recorded = _record_job(store, current)
        pending = collect_pending_generated(settings, recorded, compile_result)
        store_pending_artifacts(settings, recorded.job_id, pending)
        outcome.warnings.append("不是 Git 仓库：已跳过自动提交/自动同步；来源仅在本地编译。")
        outcome.job = recorded
        outcome.stage = "compiled"
        return recorded, outcome

    generated_paths = _candidate_generated_paths(settings, current, compile_result)

    if not commit_enabled:
        current.status = "parsed"
        current.index_status = "pending"
        recorded = _record_job(store, current)
        pending = collect_pending_generated(settings, recorded, compile_result)
        store_pending_artifacts(settings, recorded.job_id, pending)
        outcome.warnings.append("已禁用 auto_commit：编译文件未提交也未发布。")
        outcome.job = recorded
        outcome.stage = "compiled"
        return recorded, outcome

    # 判断本分支上的新提交是否可发布。
    main_branch: str | None = None
    try:
        main_branch = resolve_main_branch(settings)
    except BackendError as exc:
        outcome.warnings.append(f"无法解析主分支：{exc.message}")
    branch = _current_branch(settings)
    on_main = bool(main_branch and branch == main_branch)
    can_publish = bool(on_main and sync_enabled)

    # 拒绝把生成路径下预先存在的用户修改一并卷入。
    from .sync import _paths_intersect

    conflicts = _paths_intersect(generated_paths, dirty_before)
    if conflicts:
        current.status = "parsed"
        current.index_status = "pending"
        recorded = _record_job(store, current)
        pending = collect_pending_generated(settings, recorded, compile_result)
        store_pending_artifacts(settings, recorded.job_id, pending)
        outcome.warnings.append(
            "由于预先存在的未提交修改涉及生成路径，已跳过自动提交/自动同步："
            + ", ".join(conflicts)
        )
        outcome.job = recorded
        outcome.stage = "compiled"
        return recorded, outcome

    if can_publish:
        current.status = "indexed"
        current.index_status = "succeeded"
    else:
        current.status = "parsed"
        current.index_status = "pending"
        if not on_main:
            outcome.warnings.append(
                f"当前分支 {branch!r} 不是主分支 {main_branch!r}；"
                "已跳过自动同步，因为只有已合并的修订版本才能发布。"
            )
        elif not sync_enabled:
            outcome.warnings.append("已禁用 auto_sync：编译文件已提交但未发布。")

    # 在同一个提交中记录乐观的最终状态，使发布后
    # 工作区保持干净；任何发布失败之后都会被改写为
    # 失败的任务记录。
    recorded = _record_job(store, current)
    current = recorded
    outcome.job = recorded

    try:
        commit_result = commit_paths(
            settings,
            generated_paths,
            f"导入来源 {current.source_id or current.filename} ({current.filename})",
            preexisting_dirty=dirty_before,
        )
    except BackendError as exc:
        outcome.warnings.append(exc.message)
        return fail("commit", exc.message)
    outcome.commit = commit_result

    if not commit_result.get("committed"):
        reason = commit_result.get("skipped_reason") or "no_changes"
        if reason == "preexisting_dirty_paths":
            outcome.warnings.append(
                "由于预先存在的修改涉及生成路径，已跳过自动提交："
                + ", ".join(commit_result.get("conflicts") or [])
            )
            current.status = "parsed"
            current.index_status = "pending"
            recorded = _record_job(store, current)
            pending = collect_pending_generated(settings, recorded, compile_result)
            store_pending_artifacts(settings, recorded.job_id, pending)
            outcome.job = recorded
            outcome.stage = "compiled"
            return recorded, outcome
        # 无变更：重复/未变化的导入。仅在要求发布且活动索引
        # 尚未位于 HEAD 时才发布 HEAD。
        head = str(commit_result.get("revision") or "")
        if can_publish and head:
            active_rev = _active_revision(settings)
            if active_rev != head:
                try:
                    manager = sync_manager or SyncManager(settings)
                    sync_result = manager.sync(revision=head)
                    outcome.sync = sync_result.to_dict()
                    current.status = "indexed"
                    current.index_status = "succeeded"
                except BackendError as exc:
                    return fail("sync", exc.message)
            else:
                current.status = "indexed"
                current.index_status = "succeeded"
        else:
            current.status = "parsed"
            current.index_status = "pending"
        recorded = _record_job(store, current)
        clear_pending_artifacts(settings, recorded.job_id)
        outcome.job = recorded
        outcome.stage = "indexed" if current.status == "indexed" else "compiled"
        return recorded, outcome

    revision = str(commit_result.get("revision") or "")
    clear_pending_artifacts(settings, current.job_id)
    if not can_publish:
        outcome.stage = "committed"
        # 清单已包含 parsed/pending，并在同一提交中提交。
        # 确保解析任务记录是最新的，且不遗留脏状态。
        outcome.job = current
        return current, outcome

    try:
        manager = sync_manager or SyncManager(settings)
        sync_result = manager.sync(revision=revision)
    except BackendError as exc:
        # 投影/发布失败；先前活动索引保持不变。
        failed, failed_outcome = fail("sync", exc.message)
        # 尝试干净地记录失败状态，以免之后的重新尝试
        # 被我们自己的清单修改阻塞。
        if is_git_repo(settings) and current.source_id:
            try:
                commit_paths(
                    settings,
                    [
                        _repo_rel(settings, settings.imports_manifest_path),
                        _repo_rel(settings, settings.manifests_path / "import_manifest.md"),
                    ],
                    f"同步失败后记录失败的导入任务 {current.job_id}",
                    preexisting_dirty=dirty_before,
                )
            except BackendError:
                pass
        failed_outcome.sync = {"status": "failed", "error": exc.message}
        failed_outcome.compile = outcome.compile
        failed_outcome.commit = outcome.commit
        failed_outcome.warnings.extend(outcome.warnings)
        return failed, failed_outcome

    outcome.sync = sync_result.to_dict()
    outcome.job = current
    outcome.stage = "indexed"
    # 上面提交的任务记录已经是 indexed/succeeded；不再进行
    # 清单写入，保持工作区干净。
    return current, outcome
