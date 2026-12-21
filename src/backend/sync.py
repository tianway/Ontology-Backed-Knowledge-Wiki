"""Git 修订版本快照与原子投影发布。

Git 中的 Wiki/来源树是事实来源。图索引和向量索引是*派生*投影。因此一次同步会：

1. 解析一个明确的 Git 修订版本，并验证它已合并到本地配置的集成分支
   （请求覆盖永远不能把发布范围扩大到该分支之外，``allow_unmerged``
   也不是发布绕过手段）；
2. 将已提交 ``data`` 树的隔离快照提取到临时目录（绝不读取工作区修改）；
3. 在暂存目录中构建图 + 向量投影；若存在当前活动索引，则从它的副本播种
   增量更新；
4. 校验暂存文件，并将其原子发布到 ``data/indexes/versions/<index_version>``，
   随后原子替换 ``data/indexes/active.json``；
5. 在 ``data/sync/state.json`` 中记录状态、目标/活动修订版本、耗时、错误
   与重试信息，同时任何失败都保持先前活动索引不变。

仅使用标准库、现有后端模块和 Git CLI。
"""

from __future__ import annotations

import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterator, Mapping

from .config import Settings
from .errors import (
    BackendError,
    ConfigurationError,
    ProjectionFailure,
    SyncFailure,
    ValidationFailure,
    WikiValidationError,
)
from .projections import IndexProjector, make_index_version
from .sources import FileLock, atomic_write_bytes, atomic_write_text

GIT_TIMEOUT_SECONDS = 120.0
SYNC_HISTORY_LIMIT = 50


def utcnow_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _short(text: Any, limit: int = 4000) -> str | None:
    if text is None:
        return None
    value = str(text).strip()
    if not value:
        return None
    if len(value) > limit:
        return value[: limit - 3] + "..."
    return value


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=2, default=str)
    atomic_write_text(path, text)


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Git 辅助函数
# ---------------------------------------------------------------------------


def _git_env() -> dict[str, str]:
    env = dict(os.environ)
    # 后端/CLI 同步调用绝不交互式提示，并强制使用 UTF-8，
    # 以便提交信息和路径在 Windows 上往返一致。
    env.setdefault("GIT_TERMINAL_PROMPT", "0")
    env.setdefault("LC_ALL", "C.UTF-8")
    return env


def run_git(
    repo_root: str | Path,
    *args: str,
    check: bool = False,
    input_bytes: bytes | None = None,
    timeout: float = GIT_TIMEOUT_SECONDS,
) -> subprocess.CompletedProcess[bytes]:
    cmd = ["git", "-C", str(Path(repo_root).expanduser())]
    cmd.extend(args)
    try:
        proc = subprocess.run(
            cmd,
            input=input_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            env=_git_env(),
            check=False,
        )
    except FileNotFoundError as exc:
        raise ConfigurationError(
            "PATH 上找不到 Git 可执行文件；按修订版本固定的同步需要 Git。",
            stage="git",
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise SyncFailure(
            f"Git 命令在 {timeout}s 后超时：git {' '.join(args)}", stage="git"
        ) from exc
    if check and proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        stdout = proc.stdout.decode("utf-8", errors="replace").strip()
        raise SyncFailure(
            f"git {' '.join(args)} 失败：{stderr or stdout or f'退出码 {proc.returncode}'}",
            stage="git",
        )
    return proc


def _decode(data: bytes | None) -> str:
    return (data or b"").decode("utf-8", errors="replace").strip()


def git_repo_root(settings: Settings) -> Path:
    """返回包含 ``settings.repo_root`` 的 Git 顶层目录。"""
    proc = run_git(settings.repo_root, "rev-parse", "--show-toplevel")
    if proc.returncode != 0:
        raise SyncFailure(
            f"{settings.repo_root} 不在 Git 仓库内：{_decode(proc.stderr)}",
            stage="git",
        )
    return Path(_decode(proc.stdout)).resolve()


def is_git_repo(settings: Settings) -> bool:
    try:
        proc = run_git(settings.repo_root, "rev-parse", "--show-toplevel")
    except BackendError:
        return False
    return proc.returncode == 0


def git_head(settings: Settings) -> str:
    repo = git_repo_root(settings)
    proc = run_git(repo, "rev-parse", "--verify", "HEAD^{commit}")
    if proc.returncode != 0:
        raise SyncFailure(
            f"无法在 {repo} 中解析 HEAD：{_decode(proc.stderr)}", stage="git"
        )
    return _decode(proc.stdout)


class RevisionResolutionError(SyncFailure):
    """请求的修订版本字符串无法解析为提交。"""

    code = "REVISION_NOT_FOUND"
    http_status = 422


def resolve_commit(settings: Settings, revision: str) -> str:
    repo = git_repo_root(settings)
    ref = (revision or "").strip()
    if not ref:
        raise RevisionResolutionError("必须提供明确的 Git 修订版本。", stage="git")
    # 禁止看起来像选项的修订版本；修订版本仍由 git 校验。
    if ref.startswith("-"):
        raise RevisionResolutionError(
            f"无效的修订版本 {ref!r}：修订版本不能以 '-' 开头。", stage="git"
        )
    proc = run_git(repo, "rev-parse", "--verify", f"{ref}^{{commit}}")
    if proc.returncode != 0:
        raise RevisionResolutionError(
            f"无法解析 Git 修订版本 {ref!r}：{_decode(proc.stderr) or '未知修订版本'}",
            stage="git",
        )
    return _decode(proc.stdout)


class MainBranchOverrideError(SyncFailure):
    """调用方提供的主分支试图偏离受信任的本地配置。"""

    code = "MAIN_BRANCH_OVERRIDE_NOT_ALLOWED"
    http_status = 422


def _trusted_main_branch(settings: Settings) -> str:
    """仅从本地配置解析发布用集成分支。

    Git 请求、API 负载和 CLI 标志从不决定发布分支：只有
    ``OKW_GIT_MAIN_BRANCH`` 或仓库本地/远程的 ``main``/``master``
    回退才决定。
    """
    repo = git_repo_root(settings)
    configured = (settings.git_main_branch or "").strip()
    if configured:
        # 在传给 git 之前拒绝类似选项的值。
        if configured.startswith("-"):
            raise SyncFailure(
                f"配置的主分支 {configured!r} 无效。", stage="git"
            )
        proc = run_git(repo, "rev-parse", "--verify", f"{configured}^{{commit}}")
        if proc.returncode != 0:
            raise SyncFailure(
                f"无法解析配置的主分支 {configured!r}：{_decode(proc.stderr)}",
                stage="git",
            )
        return configured
    for candidate in ("main", "master"):
        proc = run_git(repo, "rev-parse", "--verify", f"refs/heads/{candidate}")
        if proc.returncode == 0:
            return candidate
    for candidate in ("main", "master"):
        proc = run_git(repo, "rev-parse", "--verify", f"refs/remotes/origin/{candidate}")
        if proc.returncode == 0:
            return f"origin/{candidate}"
    raise SyncFailure(
        "无法确定主分支（没有本地 'main' 或 'master'）。请将 "
        "OKW_GIT_MAIN_BRANCH 设置为集成分支名称。",
        stage="git",
    )


def resolve_main_branch(settings: Settings, override: str | None = None) -> str:
    """返回受信任的主分支，并拒绝任何不匹配的覆盖值。"""
    branch = _trusted_main_branch(settings)
    if override is not None:
        cleaned = str(override).strip()
        if cleaned and cleaned != branch:
            raise MainBranchOverrideError(
                f"不允许 main_branch 覆盖值 {cleaned!r}；发布只接受"
                f"本地配置的集成分支 {branch!r}。",
                stage="git",
                details={"requested_main_branch": cleaned, "trusted_main_branch": branch},
            )
    return branch


def main_branch_commit(settings: Settings, main_branch: str | None = None) -> str:
    repo = git_repo_root(settings)
    branch = resolve_main_branch(settings, main_branch)
    proc = run_git(repo, "rev-parse", "--verify", f"{branch}^{{commit}}")
    if proc.returncode != 0:
        raise SyncFailure(
            f"无法解析主分支 {branch!r}：{_decode(proc.stderr)}", stage="git"
        )
    return _decode(proc.stdout)


def is_ancestor(settings: Settings, commit: str, descendant_ref: str) -> bool:
    repo = git_repo_root(settings)
    proc = run_git(repo, "merge-base", "--is-ancestor", commit, descendant_ref)
    if proc.returncode == 0:
        return True
    if proc.returncode == 1:
        return False
    raise SyncFailure(
        f"git merge-base --is-ancestor 失败：{_decode(proc.stderr)}", stage="git"
    )


def verify_merged_revision(
    settings: Settings, revision: str, main_branch: str | None = None
) -> tuple[str, str]:
    """解析 ``revision`` 并确保其已合并到主分支。"""
    sha = resolve_commit(settings, revision)
    branch = resolve_main_branch(settings, main_branch)
    # ``allow_unmerged`` 绝不授权将未合并的修订版本发布到
    # 活动指针：每次发布都会对照受信任的
    # 集成分支进行检查。
    if not is_ancestor(settings, sha, branch):
        main_sha = main_branch_commit(settings, branch)
        message = (
            f"修订版本 {sha[:12]} 未合并到主分支 {branch!r} "
            f"（当前顶端 {main_sha[:12]}）。只有已合并的修订版本才能发布。"
        )
        if settings.allow_unmerged:
            message += (
                " OKW_ALLOW_UNMERGED 不能绕过未合并修订版本的发布限制。"
            )
        raise RevisionNotMergedError(
            message,
            revision=sha,
            main_branch=branch,
            main_revision=main_sha,
        )
    return sha, branch


class RevisionNotMergedError(SyncFailure):
    """请求的修订版本存在，但尚未合并到主分支。"""

    code = "REVISION_NOT_MERGED"
    http_status = 409

    def __init__(
        self,
        message: str,
        *,
        revision: str | None = None,
        main_branch: str | None = None,
        main_revision: str | None = None,
    ) -> None:
        details: dict[str, Any] = {}
        if revision:
            details["revision"] = revision
        if main_branch:
            details["main_branch"] = main_branch
        if main_revision:
            details["main_revision"] = main_revision
        super().__init__(message, stage="git", details=details)


# ---------------------------------------------------------------------------
# 隔离的已提交快照
# ---------------------------------------------------------------------------


@dataclass
class RevisionSnapshot:
    revision: str            # 完整提交 SHA
    main_branch: str
    root: Path
    settings: Settings      # 以快照目录为根重新定位的 Settings
    data_rel: str           # 相对于 Git 根的数据路径（POSIX）

    @property
    def data_path(self) -> Path:
        return self.root / Path(self.data_rel)


def _relative_to_repo(path: Path, repo_top: Path, *, label: str) -> str:
    resolved_path = path.resolve()
    resolved_top = repo_top.resolve()
    try:
        rel = resolved_path.relative_to(resolved_top)
    except ValueError as exc:
        raise SyncFailure(
            f"{label} {resolved_path} 在 Git 仓库 {resolved_top} 之外；"
            "只能投影已提交的仓库内容。",
            stage="git",
        ) from exc
    return rel.as_posix().rstrip("/")


def _extract_committed_paths(repo_top: Path, revision: str, paths: list[str], dest_root: Path) -> None:
    """将 ``revision`` 中的特定已提交路径提取到 ``dest_root``。

    不读取工作区或暂存区的任何内容。
    """
    clean_paths = [p for p in dict.fromkeys(paths) if p]
    if not clean_paths:
        return
    archive_paths: list[str] = []
    for rel in clean_paths:
        probe = run_git(repo_top, "ls-tree", "-r", "--name-only", revision, "--", rel)
        if probe.returncode != 0:
            raise SyncFailure(
                f"无法检查修订版本 {revision[:12]} 的路径 {rel!r}：{_decode(probe.stderr)}",
                stage="git",
            )
        if _decode(probe.stdout):
            archive_paths.append(rel)

    if archive_paths:
        proc = run_git(
            repo_top,
            "archive",
            "--format=tar",
            revision,
            "--",
            *archive_paths,
        )
        if proc.returncode != 0:
            raise SyncFailure(
                f"对 {revision[:12]} 执行 git archive 失败：{_decode(proc.stderr)}",
                stage="git",
            )
        try:
            with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:") as tf:
                root_resolved = dest_root.resolve()
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    name = member.name.replace("\\", "/")
                    pure = PurePosixPath(name)
                    if pure.is_absolute() or ".." in pure.parts:
                        raise SyncFailure(
                            f"拒绝来自 git archive 的不安全路径：{member.name!r}", stage="git"
                        )
                    target = (dest_root / Path(*pure.parts)).resolve()
                    try:
                        target.relative_to(root_resolved)
                    except ValueError as exc:
                        raise SyncFailure(
                            f"拒绝逃逸快照目录的路径：{member.name!r}",
                            stage="git",
                        ) from exc
                    target.parent.mkdir(parents=True, exist_ok=True)
                    src = tf.extractfile(member)
                    if src is None:
                        continue
                    with src, open(target, "wb") as out:
                        shutil.copyfileobj(src, out)
        except tarfile.TarError as exc:
            raise SyncFailure(f"来自 git 的归档无效：{exc}", stage="git") from exc


def create_snapshot(
    settings: Settings,
    revision: str,
    *,
    main_branch: str | None = None,
    verify_merge: bool = True,
) -> RevisionSnapshot:
    """在 ``revision`` 处创建已提交内容的隔离快照。

    调用方完成后必须调用 :func:`cleanup_snapshot`。
    """
    repo_top = git_repo_root(settings)
    if verify_merge:
        sha, branch = verify_merged_revision(settings, revision, main_branch=main_branch)
    else:
        sha = resolve_commit(settings, revision)
        branch = resolve_main_branch(settings, main_branch)

    data_rel = _relative_to_repo(Path(settings.data_path), repo_top, label="数据目录")
    paths = [data_rel]

    catalog_rel: str | None = None
    catalog_path = settings.catalog_file
    if catalog_path is not None:
        catalog_rel = _relative_to_repo(Path(settings.catalog_path), repo_top, label="目录文件")
        # 仅当目录位于 data/ 之外时才包含它（否则
        # 目录归档已经包含它）。如果它在已提交树中被忽略/未跟踪，
        # 则不会被提取。
        if not (catalog_rel == data_rel or catalog_rel.startswith(data_rel + "/")):
            paths.append(catalog_rel)

    snap_root = Path(tempfile.mkdtemp(prefix="okw-snapshot-"))
    try:
        _extract_committed_paths(repo_top, sha, paths, snap_root)
        # 确保预期目录存在，使空仓库仍能
        # 以确定的方式被投影和校验。
        (snap_root / data_rel).mkdir(parents=True, exist_ok=True)

        updates: dict[str, Any] = {
            "repo_root": snap_root,
            "data_dir": Path(data_rel),
        }
        if catalog_rel is not None:
            updates["catalog_file"] = Path(catalog_rel)
        else:
            # 默认目录位于 data/catalog/entities.yaml，它
            # 已经位于快照数据目录内。
            updates["catalog_file"] = None
        # 防止原仓库中任何意外的绝对白名单路径把
        # 工作区状态带入快照处理。快照进行投影时
        # 只需要数据路径。
        updates["allowlist_file"] = None
        snap_settings = settings.model_copy(update=updates)
        return RevisionSnapshot(
            revision=sha,
            main_branch=branch,
            root=snap_root,
            settings=snap_settings,
            data_rel=data_rel,
        )
    except BaseException:
        cleanup_snapshot_root(snap_root)
        raise


def cleanup_snapshot_root(root: Path) -> None:
    shutil.rmtree(root, ignore_errors=True)


def cleanup_snapshot(snapshot: RevisionSnapshot) -> None:
    cleanup_snapshot_root(snapshot.root)


# ---------------------------------------------------------------------------
# 同步状态 / 历史
# ---------------------------------------------------------------------------


def _default_state() -> dict[str, Any]:
    return {
        "sync": {
            "run_id": None,
            "status": "uninitialized",
            "target_revision": None,
            "active_revision": None,
            "index_version": None,
            "started_at": None,
            "finished_at": None,
            "error_summary": None,
            "can_retry": False,
            "previous_index_preserved": True,
            "attempts": 0,
            "mode": None,
            "rebuild": False,
            "main_branch": None,
            "last_failed_target_revision": None,
        },
        "history": [],
    }


class SyncStateStore:
    """``data/sync/state.json`` 下的持久化同步状态与运行历史。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.path = settings.sync_state_path

    def load(self) -> dict[str, Any]:
        data = _read_json(self.path, None)
        base = _default_state()
        if not isinstance(data, dict):
            return base
        sync = data.get("sync")
        if isinstance(sync, dict):
            merged = dict(base["sync"])
            merged.update(sync)
            base["sync"] = merged
        history = data.get("history")
        if isinstance(history, list):
            base["history"] = [h for h in history if isinstance(h, dict)][-SYNC_HISTORY_LIMIT:]
        return base

    def save(self, state: Mapping[str, Any]) -> None:
        payload = {
            "sync": dict(state.get("sync") or {}),
            "history": list(state.get("history") or [])[-SYNC_HISTORY_LIMIT:],
        }
        _write_json(self.path, payload)


# ---------------------------------------------------------------------------
# 活动索引指针
# ---------------------------------------------------------------------------


def _active_pointer(settings: Settings) -> dict[str, Any]:
    data = _read_json(settings.active_pointer_path, {})
    return data if isinstance(data, dict) else {}


def active_index_reference(
    settings: Settings,
) -> tuple[dict[str, Any], Path | None]:
    """通过*单次*指针读取解析活动元数据与目录。

    并发发布会原子替换 ``active.json``。同时需要元数据和快照目录的
    调用方必须使用此辅助函数，这样两次读取之间发生的切换绝不会把
    一个版本的元数据与另一版本的文件混在一起。
    """
    pointer = _active_pointer(settings)
    if not pointer:
        return {}, None
    version = pointer.get("index_version")
    relative = pointer.get("relative_path") or (
        f"versions/{version}" if version else None
    )
    if not relative:
        return {}, None
    candidate = (settings.indexes_path / Path(str(relative))).resolve()
    try:
        candidate.relative_to(settings.indexes_path.resolve())
    except ValueError:
        return {}, None
    if not candidate.is_dir():
        return {}, None
    meta = _read_json(candidate / "meta.json", None)
    if isinstance(meta, dict):
        merged = dict(meta)
    else:
        merged = dict(pointer)
    # 指针元数据是活动身份的发布权威。
    for key in (
        "index_version",
        "wiki_revision",
        "relative_path",
        "published_at",
        "active_since",
        "sync_run_id",
        "sync_mode",
        "requested_mode",
        "recovery",
        "fallback_from",
        "fallback_reason",
    ):
        if pointer.get(key) is not None:
            merged.setdefault(key, pointer[key])
    if not merged.get("wiki_revision") and pointer.get("wiki_revision"):
        merged["wiki_revision"] = pointer["wiki_revision"]
    merged["relative_path"] = relative
    return merged, candidate


def active_index_metadata(settings: Settings) -> dict[str, Any]:
    """返回当前活动索引的元数据；若不存在则返回 ``{}``。"""
    return active_index_reference(settings)[0]


def active_index_dir(settings: Settings) -> Path | None:
    return active_index_reference(settings)[1]


# ---------------------------------------------------------------------------
# 同步结果
# ---------------------------------------------------------------------------


@dataclass
class SyncResult:
    sync: dict[str, Any]
    active_index: dict[str, Any]
    history: list[dict[str, Any]]
    meta: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sync": dict(self.sync),
            "active_index": dict(self.active_index),
            "history": list(self.history),
        }


# ---------------------------------------------------------------------------
# 原子同步管理器
# ---------------------------------------------------------------------------


class SyncManager:
    """从已合并的 Git 修订版本构建投影并原子发布。"""

    def __init__(
        self,
        settings: Settings,
        *,
        projector_factory: Callable[..., Any] | None = None,
        snapshot_factory: Callable[..., RevisionSnapshot] | None = None,
    ) -> None:
        self.settings = settings
        self.state_store = SyncStateStore(settings)
        self.projector_factory = projector_factory or IndexProjector
        self.snapshot_factory = snapshot_factory or create_snapshot
        self._lock_path = settings.indexes_path / ".sync.lock"
        self._thread_lock = threading.RLock()

    # --- 状态 -----------------------------------------------------------
    def status(self) -> dict[str, Any]:
        active = active_index_metadata(self.settings)
        state = self.state_store.load()
        sync = dict(state["sync"])
        if active:
            if sync.get("status") == "uninitialized" or not sync.get("status"):
                sync["status"] = "idle"
            if not sync.get("active_revision"):
                sync["active_revision"] = active.get("wiki_revision")
            if not sync.get("index_version"):
                sync["index_version"] = active.get("index_version")
            if sync.get("status") != "running":
                sync["active_revision"] = active.get("wiki_revision")
                sync["index_version"] = active.get("index_version")
        return {
            "sync": sync,
            "active_index": active,
            "history": state["history"],
        }

    # --- 公共操作 ------------------------------------------------
    def sync(
        self,
        revision: str | None = None,
        *,
        rebuild: bool = False,
        main_branch: str | None = None,
    ) -> SyncResult:
        with self._thread_lock:
            # 在改动同步状态或发布任何内容之前，先对照本地配置的
            # 集成分支校验调用方覆盖值。
            cleaned_branch: str | None = None
            if main_branch is not None:
                cleaned_branch = str(main_branch).strip() or None
                if cleaned_branch is not None:
                    resolve_main_branch(self.settings, cleaned_branch)
            with FileLock(self._lock_path):
                return self._sync_locked(
                    revision=revision, rebuild=rebuild, main_branch=cleaned_branch
                )

    def rebuild(
        self, revision: str | None = None, *, main_branch: str | None = None
    ) -> SyncResult:
        return self.sync(revision=revision, rebuild=True, main_branch=main_branch)

    def rebuild_worktree(
        self,
        *,
        revision: str = "WORKTREE",
        extra_meta: dict[str, Any] | None = None,
        on_published: Callable[[], None] | None = None,
    ) -> SyncResult:
        """从当前工作区重建并原子发布索引。

        本体应用先编译当前工作区，再通过此入口投影未提交的 Wiki 页面。
        普通同步继续只接受已合并的 Git revision。
        """
        with self._thread_lock:
            with FileLock(self._lock_path):
                return self._rebuild_worktree_locked(
                    revision=revision,
                    extra_meta=extra_meta,
                    on_published=on_published,
                )

    def retry(self, *, rebuild: bool = False) -> SyncResult:
        with self._thread_lock:
            with FileLock(self._lock_path):
                state = self.state_store.load()
                sync = state["sync"]
                target = (
                    sync.get("last_failed_target_revision")
                    or sync.get("target_revision")
                    or "HEAD"
                )
                if sync.get("status") != "failed":
                    # 没有失败；确定性地发布当前主分支顶端。
                    target = "HEAD"
                return self._sync_locked(
                    revision=target,
                    rebuild=rebuild or bool(sync.get("rebuild")),
                    main_branch=None,
                )

    # --- 内部实现 --------------------------------------------------------
    def _record_start(
        self,
        *,
        target: str,
        active_meta: dict[str, Any],
        rebuild: bool,
        main_branch: str | None,
        previous: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        state = self.state_store.load()
        prev_sync = state["sync"]
        same_target = (
            prev_sync.get("target_revision") == target
            or prev_sync.get("last_failed_target_revision") == target
        )
        attempts = int(prev_sync.get("attempts") or 0) + 1 if same_target else 1
        run_id = f"sync-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"
        sync = {
            "run_id": run_id,
            "status": "running",
            "target_revision": target,
            "active_revision": active_meta.get("wiki_revision") if active_meta else None,
            "index_version": active_meta.get("index_version") if active_meta else None,
            "started_at": utcnow_iso(),
            "finished_at": None,
            "error_summary": None,
            "can_retry": False,
            "previous_index_preserved": bool(active_meta),
            "attempts": attempts,
            "mode": "rebuild" if rebuild else "incremental",
            "requested_mode": "rebuild" if rebuild else "incremental",
            "rebuild": bool(rebuild),
            "fallback_from": None,
            "fallback_reason": None,
            "recovery": None,
            "main_branch": main_branch,
            "last_failed_target_revision": prev_sync.get("last_failed_target_revision"),
            "requested_revision": target,
        }
        state["sync"] = sync
        self.state_store.save(state)
        return state, sync

    def _record_failure(
        self,
        state: dict[str, Any],
        sync: dict[str, Any],
        *,
        error: BaseException,
        target: str,
        active_before: dict[str, Any],
        previous_preserved: bool,
    ) -> SyncResult:
        # 刷新活动元数据：它必须仍是先前的活动索引。
        active_after = active_index_metadata(self.settings)
        finished = utcnow_iso()
        failed_sync = dict(sync)
        same_active_index = bool(
            active_before
            and active_after
            and active_after.get("index_version") == active_before.get("index_version")
            and active_after.get("wiki_revision") == active_before.get("wiki_revision")
        )
        failed_sync.update(
            {
                "status": "failed",
                "target_revision": target,
                "active_revision": active_after.get("wiki_revision") if active_after else None,
                "index_version": active_after.get("index_version") if active_after else None,
                "finished_at": finished,
                "error_summary": _short(f"{type(error).__name__}: {error}") or str(error),
                "can_retry": True,
                "previous_index_preserved": bool(previous_preserved and same_active_index),
                "last_failed_target_revision": target,
                "error_code": getattr(error, "code", "SYNC_FAILED"),
                "error_stage": getattr(error, "stage", None) or "sync",
            }
        )
        if active_before and not active_after:
            # 原子发布下不应发生；这里显式标记。
            failed_sync["previous_index_preserved"] = False
        state = dict(state)
        history = list(state.get("history") or [])
        history.append(dict(failed_sync))
        history = history[-SYNC_HISTORY_LIMIT:]
        state["sync"] = failed_sync
        state["history"] = history
        self.state_store.save(state)
        return SyncResult(
            sync=failed_sync, active_index=active_after, history=history, meta=None
        )

    def _record_success(
        self,
        state: dict[str, Any],
        sync: dict[str, Any],
        *,
        target: str,
        meta: dict[str, Any],
        active_after: dict[str, Any],
        previous_preserved: bool,
    ) -> SyncResult:
        finished = utcnow_iso()
        done = dict(sync)
        done.update(
            {
                "status": "succeeded",
                "target_revision": target,
                "active_revision": active_after.get("wiki_revision") or target,
                "index_version": active_after.get("index_version") or meta.get("index_version"),
                "finished_at": finished,
                "error_summary": None,
                "can_retry": False,
                "previous_index_preserved": bool(previous_preserved),
                "last_failed_target_revision": None,
                "error_code": None,
                "error_stage": None,
            }
        )
        history = list(state.get("history") or [])
        history.append(dict(done))
        history = history[-SYNC_HISTORY_LIMIT:]
        state = {"sync": done, "history": history}
        self.state_store.save(state)
        return SyncResult(
            sync=done, active_index=active_after, history=history, meta=meta
        )

    def _unique_version(self, sha: str) -> str:
        base = make_index_version(sha)
        candidate = base
        versions = self.settings.versions_path
        counter = 2
        while (versions / candidate).exists():
            candidate = f"{base}-{counter}"
            counter += 1
        return candidate

    def _create_staging_root(self) -> Path:
        """在与索引同一卷上创建一个尽可能短的暂存根目录。

        LanceDB 会把临时事务文件持久化在很长的
        ``vectors/*.lance/_transactions/...`` 路径下。在 Windows 上，将
        投影暂存目录嵌套在 ``data/indexes/.staging/<version>`` 之下，
        再加上 Projector 自己的隐藏同级暂存目录，在 pytest 临时目录树中
        会超过旧版 MAX_PATH（约 260）。像 ``%TEMP%/okw-xxxxxxxx`` 这样的
        短根目录能让所有派生路径都远低于该限制。
        """
        indexes = self.settings.indexes_path
        indexes.mkdir(parents=True, exist_ok=True)
        versions = self.settings.versions_path
        try:
            probe = versions if versions.exists() else indexes
            probe_stat = os.stat(probe)
        except OSError:
            probe_stat = None

        def _same_volume(path: Path) -> bool:
            try:
                stat = os.stat(path)
            except OSError:
                return False
            if probe_stat is None:
                return True
            if os.name == "nt":
                return os.path.splitdrive(str(path.resolve()))[0].lower() == os.path.splitdrive(
                    str(probe.resolve())
                )[0].lower()
            return stat.st_dev == probe_stat.st_dev

        bases: list[Path] = []
        temp_base = Path(tempfile.gettempdir())
        if temp_base.is_dir() and _same_volume(temp_base):
            bases.append(temp_base)
        if os.name == "nt":
            drive_root = Path(str(indexes.resolve().anchor))
            if drive_root.is_dir() and _same_volume(drive_root):
                bases.append(drive_root)
        # 最后兜底仍保持同卷，即使路径比理想情况更长。
        bases.append(indexes)
        for base in bases:
            try:
                return Path(tempfile.mkdtemp(prefix="okw-", dir=str(base)))
            except OSError:
                continue
        raise SyncFailure(
            f"无法在 {indexes} 附近的索引卷上创建暂存目录。",
            stage="projection",
        )

    @staticmethod
    def _publish_staged_dir(src: Path, dst: Path) -> None:
        """将已校验的暂存目录移入 ``versions/<version>``。

        当源与目标位于同一卷时 ``os.replace`` 是原子的。如果短暂存根目录
        落在另一文件系统上，则回退为完整复制再删除临时源；绝不留下一半的
        目标目录。
        """
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            raise SyncFailure(
                f"目标索引版本目录已存在：{dst}", stage="publish"
            )
        try:
            os.replace(src, dst)
            return
        except OSError as first_exc:
            # 跨设备移动会抛出 EXDEV/Windows 错误 17；有些 Windows
            # 过滤驱动还会以权限错误拒绝目录重命名。复制
            # 已校验的目录树可以保持完整性。
            try:
                shutil.copytree(src, dst)
            except Exception:
                shutil.rmtree(dst, ignore_errors=True)
                raise first_exc
            shutil.rmtree(src, ignore_errors=True)

    def _sync_locked(
        self,
        *,
        revision: str | None,
        rebuild: bool,
        main_branch: str | None,
    ) -> SyncResult:
        settings = self.settings
        active_before = active_index_metadata(settings)
        active_dir = active_index_dir(settings)
        requested = revision or "HEAD"

        # 尽早解析出具体提交 SHA，以便失败状态在可能时记录它；
        # 若解析失败仍记录原始目标。
        target_for_state = requested
        state, sync = self._record_start(
            target=requested,
            active_meta=active_before,
            rebuild=rebuild,
            main_branch=main_branch,
            previous=active_before,
        )
        snapshot: RevisionSnapshot | None = None
        staging_dir: Path | None = None
        staging_root: Path | None = None
        moved_dir: Path | None = None
        published = False
        try:
            try:
                # 校验合并状态并创建隔离快照。
                snapshot = self.snapshot_factory(
                    settings,
                    requested,
                    main_branch=main_branch,
                    verify_merge=True,
                )
                target = snapshot.revision
                target_for_state = target
                if sync.get("target_revision") != target:
                    sync["target_revision"] = target
                    state["sync"] = sync
                    self.state_store.save(state)
                self._validate_snapshot_paths(snapshot)
            except SyncFailure as exc:
                # 预检/归档失败保留旧活动索引，并持久化为
                # failed 状态/can_retry。
                result = self._record_failure(
                    state,
                    sync,
                    error=exc,
                    target=target_for_state,
                    active_before=active_before,
                    previous_preserved=bool(active_dir),
                )
                exc.details = {
                    **getattr(exc, "details", {}),
                    "sync": result.sync,
                    "active_index": result.active_index,
                }
                raise

            version = self._unique_version(target)
            staging_root = self._create_staging_root()
            staging_dir = staging_root / "idx"
            requested_incremental = bool(active_dir) and not rebuild
            incremental = requested_incremental
            if incremental:
                try:
                    shutil.copytree(active_dir, staging_dir)
                except (OSError, shutil.Error) as exc:
                    # 运行中的 LocalBackend / 固定的 QA 读取器在 Windows 上可能
                    # 保持旧的 active graph.lbug 或 LanceDB 文件打开，导致
                    # 复制该目录失败（WinError 32/33）。此时保持
                    # 旧版本不变，改为从已提交快照发布一个隔离的全量
                    # 重建，并记录真实模式和回退原因。
                    if staging_dir.exists():
                        shutil.rmtree(staging_dir, ignore_errors=True)
                    staging_dir.mkdir(parents=True, exist_ok=True)
                    incremental = False
                    fallback_reason = f"{type(exc).__name__}: {exc}"
                    sync["requested_mode"] = "incremental"
                    sync["mode"] = "rebuild"
                    sync["rebuild"] = True
                    sync["fallback_from"] = "incremental"
                    sync["fallback_reason"] = _short(fallback_reason, 1000)
                    sync["recovery"] = "isolated_full_rebuild"
                    state["sync"] = sync
                    self.state_store.save(state)
            else:
                staging_dir.mkdir(parents=True, exist_ok=True)

            # 在暂存目录中基于隔离快照进行构建。
            try:
                meta = self._build_staged(
                    snapshot=snapshot,
                    staging_dir=staging_dir,
                    version=version,
                    incremental=incremental,
                )
                self._validate_staged(staging_dir, meta)
            except Exception as exc:
                if isinstance(exc, BackendError):
                    error: BaseException = exc
                else:
                    error = ProjectionFailure(
                        f"投影构建失败：{exc}", stage="projection"
                    )
                    error.__cause__ = exc
                result = self._record_failure(
                    state,
                    sync,
                    error=error,
                    target=target,
                    active_before=active_before,
                    previous_preserved=bool(active_dir),
                )
                if isinstance(error, BackendError):
                    error.details = {
                        **getattr(error, "details", {}),
                        "sync": result.sync,
                        "active_index": result.active_index,
                    }
                raise error

            # 原子发布暂存版本目录，然后仅在全部成功之后
            # 原子切换活动指针。
            settings.versions_path.mkdir(parents=True, exist_ok=True)
            final_dir = settings.versions_path / version
            actual_mode = "incremental" if incremental else "rebuild"
            self._publish_staged_dir(staging_dir, final_dir)
            moved_dir = final_dir
            staging_dir = None

            published_at = utcnow_iso()
            pointer = dict(meta)
            pointer.update(
                {
                    "index_version": version,
                    "wiki_revision": target,
                    "relative_path": f"versions/{version}",
                    "published_at": published_at,
                    "active_since": published_at,
                    "sync_run_id": sync.get("run_id"),
                    "sync_mode": actual_mode,
                    "requested_mode": "incremental" if requested_incremental else "rebuild",
                    "recovery": sync.get("recovery"),
                    "fallback_from": sync.get("fallback_from"),
                    "fallback_reason": sync.get("fallback_reason"),
                }
            )
            try:
                previous_pointer_bytes = settings.active_pointer_path.read_bytes()
            except OSError:
                previous_pointer_bytes = None
            pointer_existed = settings.active_pointer_path.exists()
            _write_json(settings.active_pointer_path, pointer)
            published = True
            try:
                active_after = active_index_metadata(settings)
                result = self._record_success(
                    state,
                    sync,
                    target=target,
                    meta=meta,
                    active_after=active_after,
                    previous_preserved=bool(active_before),
                )
            except BaseException:
                # 成功状态无法持久化：将活动指针回滚到先前的完整索引，
                # 使状态与实际提供服务的索引保持一致，并让失败路径
                # 清理未提交的版本目录。
                restored = False
                try:
                    if previous_pointer_bytes is not None:
                        atomic_write_bytes(
                            settings.active_pointer_path,
                            previous_pointer_bytes,
                        )
                        restored = True
                    elif not pointer_existed:
                        try:
                            settings.active_pointer_path.unlink()
                        except FileNotFoundError:
                            pass
                        restored = not settings.active_pointer_path.exists()
                except OSError:
                    restored = False
                if restored:
                    published = False
                raise
            return result
        except SyncFailure as exc:
            # 若来自预检/构建处理函数则已记录；对意外的抛出点
            # （例如发布指针失败）做防护。
            if not self._is_recorded_failure(state, sync):
                try:
                    result = self._record_failure(
                        state,
                        sync,
                        error=exc,
                        target=target_for_state,
                        active_before=active_before,
                        previous_preserved=bool(active_dir),
                    )
                    exc.details = {
                        **getattr(exc, "details", {}),
                        "sync": result.sync,
                        "active_index": result.active_index,
                    }
                except Exception:
                    pass
            raise
        except BackendError as exc:
            # 投影构建失败会以其具体的后端错误类型抛出
            # （例如 ProjectionFailure，而不是包装成 SyncFailure）。
            if not self._is_recorded_failure(state, sync):
                try:
                    result = self._record_failure(
                        state,
                        sync,
                        error=exc,
                        target=target_for_state,
                        active_before=active_before,
                        previous_preserved=bool(active_dir),
                    )
                    exc.details = {
                        **getattr(exc, "details", {}),
                        "sync": result.sync,
                        "active_index": result.active_index,
                    }
                except Exception:
                    pass
            raise
        except Exception as exc:
            err = SyncFailure(f"同步失败：{exc}", stage="sync")
            err.__cause__ = exc
            if not self._is_recorded_failure(state, sync):
                try:
                    result = self._record_failure(
                        state,
                        sync,
                        error=err,
                        target=target_for_state,
                        active_before=active_before,
                        previous_preserved=bool(active_dir),
                    )
                    err.details = {
                        "sync": result.sync,
                        "active_index": result.active_index,
                    }
                except Exception:
                    pass
            raise err from exc
        finally:
            if snapshot is not None:
                cleanup_snapshot(snapshot)
            if staging_dir is not None and staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            if staging_root is not None and staging_root.exists():
                shutil.rmtree(staging_root, ignore_errors=True)
            if moved_dir is not None and not published:
                # 发布未完成：旧活动指针仍在原处。
                # 删除未提交的版本目录，以免它
                # 被误认为已发布的索引。
                shutil.rmtree(moved_dir, ignore_errors=True)

    def _is_recorded_failure(self, state: dict[str, Any], sync: dict[str, Any]) -> bool:
        current = self.state_store.load()["sync"]
        return bool(
            current.get("status") == "failed"
            and current.get("run_id") == sync.get("run_id")
        )

    def _validate_snapshot_paths(self, snapshot: RevisionSnapshot) -> None:
        data_rel = snapshot.data_rel
        if not data_rel or data_rel.startswith(".."):
            raise SyncFailure("快照数据路径无效。", stage="git")
        for required in (
            snapshot.settings.wiki_path,
            snapshot.settings.sources_path,
            snapshot.settings.manifests_path,
        ):
            resolved = required.resolve()
            try:
                resolved.relative_to(snapshot.root.resolve())
            except ValueError as exc:
                raise SyncFailure(
                    f"快照路径 {resolved} 逃逸出隔离快照根目录。", stage="git"
                ) from exc

    def _build_staged(
        self,
        *,
        snapshot: RevisionSnapshot,
        staging_dir: Path,
        version: str,
        incremental: bool,
    ) -> dict[str, Any]:
        snap_settings = snapshot.settings
        kwargs: dict[str, Any] = {
            "wiki_dir": snap_settings.wiki_path,
            "sources_dir": snap_settings.sources_path,
            "manifest_path": snap_settings.imports_manifest_path,
            "wiki_revision": snapshot.revision,
            "index_version": version,
        }
        try:
            projector = self.projector_factory(snap_settings, staging_dir, **kwargs)
        except TypeError:
            # 允许仅接受位置参数 settings/index_dir 的
            # 轻量测试/投影器工厂。
            projector = self.projector_factory(snap_settings, staging_dir)
        if incremental:
            meta = projector.update(
                wiki_revision=snapshot.revision,
                index_version=version,
            )
        else:
            meta = projector.rebuild(
                wiki_revision=snapshot.revision,
                index_version=version,
            )
        if not isinstance(meta, dict):
            meta = _read_json(staging_dir / "meta.json", {})
        if not isinstance(meta, dict) or not meta:
            raise ProjectionFailure(
                "投影完成但未生成索引元数据。", stage="projection"
            )
        return meta

    def _build_worktree_staged(
        self,
        *,
        staging_dir: Path,
        revision: str,
        version: str,
        extra_meta: dict[str, Any] | None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "wiki_dir": self.settings.wiki_path,
            "sources_dir": self.settings.sources_path,
            "manifest_path": self.settings.imports_manifest_path,
            "wiki_revision": revision,
            "index_version": version,
        }
        try:
            projector = self.projector_factory(self.settings, staging_dir, **kwargs)
        except TypeError:
            projector = self.projector_factory(self.settings, staging_dir)
        try:
            meta = projector.rebuild(
                wiki_revision=revision,
                index_version=version,
                extra_meta=extra_meta,
            )
        except TypeError:
            meta = projector.rebuild(
                wiki_revision=revision,
                index_version=version,
            )
        if not isinstance(meta, dict):
            meta = _read_json(staging_dir / "meta.json", {})
        if not isinstance(meta, dict) or not meta:
            raise ProjectionFailure(
                "投影完成但未生成索引元数据。", stage="projection"
            )
        if extra_meta:
            meta.update(extra_meta)
            _write_json(staging_dir / "meta.json", meta)
        return meta

    def _rebuild_worktree_locked(
        self,
        *,
        revision: str,
        extra_meta: dict[str, Any] | None,
        on_published: Callable[[], None] | None,
    ) -> SyncResult:
        settings = self.settings
        active_before = active_index_metadata(settings)
        state, sync = self._record_start(
            target=revision,
            active_meta=active_before,
            rebuild=True,
            main_branch=None,
            previous=active_before,
        )
        staging_root: Path | None = None
        staging_dir: Path | None = None
        moved_dir: Path | None = None
        published = False
        try:
            version = self._unique_version(revision)
            staging_root = self._create_staging_root()
            staging_dir = staging_root / "idx"
            staging_dir.mkdir(parents=True, exist_ok=True)
            meta = self._build_worktree_staged(
                staging_dir=staging_dir,
                revision=revision,
                version=version,
                extra_meta=extra_meta,
            )
            self._validate_staged(staging_dir, meta)

            settings.versions_path.mkdir(parents=True, exist_ok=True)
            final_dir = settings.versions_path / version
            self._publish_staged_dir(staging_dir, final_dir)
            moved_dir = final_dir
            staging_dir = None

            published_at = utcnow_iso()
            pointer = dict(meta)
            pointer.update(
                {
                    "index_version": version,
                    "wiki_revision": revision,
                    "wiki_revision_short": revision[:7],
                    "relative_path": f"versions/{version}",
                    "published_at": published_at,
                    "active_since": published_at,
                    "sync_run_id": sync.get("run_id"),
                    "sync_mode": "rebuild",
                    "requested_mode": "rebuild",
                }
            )
            try:
                previous_pointer_bytes = settings.active_pointer_path.read_bytes()
            except OSError:
                previous_pointer_bytes = None
            pointer_existed = settings.active_pointer_path.exists()
            _write_json(settings.active_pointer_path, pointer)
            published = True
            try:
                if on_published is not None:
                    on_published()
                active_after = active_index_metadata(settings)
                return self._record_success(
                    state,
                    sync,
                    target=revision,
                    meta=meta,
                    active_after=active_after,
                    previous_preserved=bool(active_before),
                )
            except BaseException:
                try:
                    if previous_pointer_bytes is not None:
                        atomic_write_bytes(settings.active_pointer_path, previous_pointer_bytes)
                    elif not pointer_existed:
                        settings.active_pointer_path.unlink(missing_ok=True)
                    published = False
                except OSError:
                    pass
                raise
        except BackendError as exc:
            if not self._is_recorded_failure(state, sync):
                result = self._record_failure(
                    state,
                    sync,
                    error=exc,
                    target=revision,
                    active_before=active_before,
                    previous_preserved=bool(active_before),
                )
                exc.details = {
                    **getattr(exc, "details", {}),
                    "sync": result.sync,
                    "active_index": result.active_index,
                }
            raise
        except Exception as exc:
            error = SyncFailure(f"工作区索引重建失败：{exc}", stage="sync")
            error.__cause__ = exc
            if not self._is_recorded_failure(state, sync):
                result = self._record_failure(
                    state,
                    sync,
                    error=error,
                    target=revision,
                    active_before=active_before,
                    previous_preserved=bool(active_before),
                )
                error.details = {
                    "sync": result.sync,
                    "active_index": result.active_index,
                }
            raise error from exc
        finally:
            if staging_dir is not None and staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            if staging_root is not None and staging_root.exists():
                shutil.rmtree(staging_root, ignore_errors=True)
            if moved_dir is not None and moved_dir.exists() and not published:
                shutil.rmtree(moved_dir, ignore_errors=True)

    def _validate_staged(self, staging_dir: Path, meta: dict[str, Any]) -> None:
        required_files = [
            staging_dir / "meta.json",
            staging_dir / "pages.json",
            staging_dir / "sources.json",
            staging_dir / "graph.lbug",
        ]
        missing = [str(p.name) for p in required_files if not p.exists()]
        if not (staging_dir / "vectors").is_dir():
            missing.append("vectors/")
        if missing:
            raise ProjectionFailure(
                f"暂存投影不完整；缺少：{', '.join(missing)}",
                stage="validation",
            )

        # 发布前验证投影能够打开且可读。
        try:
            from .graph_store import GraphStore
            from .vector_store import VectorStore

            with GraphStore(staging_dir / "graph.lbug") as graph:
                graph.counts()
            dimension = int(meta.get("embedding_dimension") or 0) or None
            if dimension:
                vectors = VectorStore(staging_dir / "vectors", dimension=dimension)
                vectors.counts()
            elif not (staging_dir / "vectors").is_dir():
                raise ProjectionFailure("向量投影目录缺失。", stage="validation")
        except ProjectionFailure:
            raise
        except Exception as exc:
            raise ProjectionFailure(
                f"暂存投影校验失败：{exc}", stage="validation"
            ) from exc


# ---------------------------------------------------------------------------
# 本地 git 钩子 + 定向自动提交辅助函数
# ---------------------------------------------------------------------------


def _git_path(settings: Settings, *args: str) -> Path:
    repo = git_repo_root(settings)
    proc = run_git(repo, "rev-parse", "--git-path", *args)
    if proc.returncode != 0:
        raise SyncFailure(
            f"无法解析 git 路径 {args}：{_decode(proc.stderr)}", stage="git"
        )
    raw = Path(_decode(proc.stdout))
    return raw if raw.is_absolute() else (repo / raw)


HOOK_MARKER = "# okw-managed-hook"


def hook_script(settings: Settings, *, revision: str = "HEAD") -> str:
    repo = git_repo_root(settings)
    repo_posix = repo.as_posix()
    repo_arg = shlex.quote(repo_posix)
    data_dir = settings.data_dir
    if not Path(data_dir).is_absolute():
        # 在仓库内运行时保留相对数据目录设置。
        data_posix = Path(data_dir).as_posix()
    else:
        try:
            data_posix = Path(data_dir).resolve().relative_to(repo.resolve()).as_posix()
        except ValueError:
            data_posix = Path(data_dir).as_posix()
    python_exe = (sys.executable or "python").replace("\\", "/")
    src_root = Path(__file__).resolve().parents[1].as_posix()
    return (
        "#!/bin/sh\n"
        f"{HOOK_MARKER}（由 backend.cli hook-install 安装）\n"
        "# 合并后从已合并的修订版本重建图 + 向量投影。\n"
        "set -eu\n"
        f"REPO_ROOT={repo_arg}\n"
        "cd \"$REPO_ROOT\"\n"
        f"export OKW_REPO_ROOT=\"$REPO_ROOT\"\n"
        f"export OKW_DATA_DIR={shlex.quote(data_posix)}\n"
        # 单个 Windows/POSIX 路径对 Git Bash 和 Python 都有效；
        # 追加继承来的冒号分隔 PYTHONPATH 会破坏
        # Windows 上的 Python，因为那里 os.pathsep 是 ';'。
        f"export PYTHONPATH={shlex.quote(src_root)}\n"
        f"exec {shlex.quote(python_exe)} -m backend.cli sync --revision {shlex.quote(revision)} --repo-root \"$REPO_ROOT\"\n"
    )


def install_git_hook(
    settings: Settings, *, hook: str = "post-merge", force: bool = False
) -> Path:
    if hook not in {"post-merge", "post-rewrite"}:
        raise ValidationFailure(
            f"不支持的钩子 {hook!r}；支持的钩子：post-merge、post-rewrite。",
            stage="git",
            field="hook",
        )
    repo = git_repo_root(settings)
    hooks_dir = _git_path(settings, "hooks")
    hooks_dir.mkdir(parents=True, exist_ok=True)
    target = hooks_dir / hook
    script = hook_script(settings, revision="HEAD")
    if target.exists() and not force:
        existing = target.read_text(encoding="utf-8", errors="replace")
        if HOOK_MARKER not in existing:
            raise ConfigurationError(
                f"拒绝覆盖已存在的非 okw 钩子 {target}；请使用 --force 重新运行以替换。",
                stage="git",
                file=str(target),
            )
    target.write_text(script, encoding="utf-8", newline="\n")
    try:
        target.chmod(0o755)
    except OSError:
        pass
    return target


# ---------------------------------------------------------------------------
# 上传后用于安全定向自动提交的工作区辅助函数
# ---------------------------------------------------------------------------


def dirty_paths(settings: Settings) -> set[str]:
    """返回脏（已暂存、未暂存、未跟踪）的仓库相对 POSIX 路径。"""
    repo = git_repo_root(settings)
    paths: set[str] = set()
    proc = run_git(repo, "status", "--porcelain=v1", "-z", "--untracked-files=all")
    if proc.returncode != 0:
        raise SyncFailure(
            f"git status 失败：{_decode(proc.stderr)}", stage="git"
        )
    tokens = proc.stdout.split(b"\0")
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if not token:
            i += 1
            continue
        text = token.decode("utf-8", errors="replace")
        if len(text) >= 4 and text[2] == " ":
            xy = text[:2]
            rel = text[3:].replace("\\", "/")
            paths.add(rel)
            if "R" in xy or "C" in xy:
                i += 1
                if i < len(tokens) and tokens[i]:
                    paths.add(
                        tokens[i].decode("utf-8", errors="replace").replace("\\", "/")
                    )
        else:
            paths.add(text.replace("\\", "/"))
        i += 1
    return paths


def _paths_intersect(candidate_paths: list[str], dirty: set[str]) -> list[str]:
    hits: set[str] = set()
    for cand in candidate_paths:
        c = cand.replace("\\", "/").strip("/")
        if not c:
            continue
        for d in dirty:
            dd = d.replace("\\", "/").strip("/")
            if dd == c or dd.startswith(c + "/") or c.startswith(dd + "/"):
                hits.add(dd)
    return sorted(hits)


def commit_paths(
    settings: Settings,
    paths: list[str],
    message: str,
    *,
    preexisting_dirty: set[str] | None = None,
) -> dict[str, Any]:
    """仅将 ``paths``（仓库相对路径）提交到当前分支。

    绝不使用 ``git add -A``。相同路径下预先存在的脏/已暂存修改会被拒绝，
    这样上传永远不会把用户的修改一并卷入。
    """
    repo = git_repo_root(settings)
    rel_paths: list[str] = []
    for raw in paths:
        p = Path(raw)
        if p.is_absolute():
            try:
                p = p.resolve().relative_to(repo.resolve())
            except ValueError as exc:
                raise ValidationFailure(
                    f"路径 {raw} 在 Git 仓库之外。", stage="git", field="path"
                ) from exc
        rel = p.as_posix().strip("/")
        if rel and rel not in rel_paths:
            rel_paths.append(rel)
    if not rel_paths:
        return {"committed": False, "revision": git_head(settings), "paths": []}

    dirty = preexisting_dirty if preexisting_dirty is not None else dirty_paths(settings)
    conflicts = _paths_intersect(rel_paths, dirty)
    if conflicts:
        return {
            "committed": False,
            "revision": git_head(settings),
            "paths": rel_paths,
            "skipped_reason": "preexisting_dirty_paths",
            "conflicts": conflicts,
        }

    # 显式合并我们这些路径下的工作区与暂存区修改。
    add = run_git(repo, "add", "-A", "--", *rel_paths)
    if add.returncode != 0:
        raise SyncFailure(
            f"git add 失败：{_decode(add.stderr)}", stage="git"
        )
    cached = run_git(repo, "diff", "--cached", "--name-only", "-z", "--", *rel_paths)
    staged_paths = [
        tok.decode("utf-8", errors="replace").replace("\\", "/")
        for tok in cached.stdout.split(b"\0")
        if tok
    ]
    if not staged_paths:
        return {"committed": False, "revision": git_head(settings), "paths": rel_paths, "skipped_reason": "no_changes"}

    # `git commit --only -- <paths>` 只提交指定路径，把其他
    # 已预暂存的用户修改留在索引中。
    commit = run_git(
        repo,
        "commit",
        "--only",
        "--no-verify",
        "-m",
        message,
        "--",
        *rel_paths,
    )
    if commit.returncode != 0:
        raise ConfigurationError(
            "导入来源的 Git 提交失败（请检查 git user.name/user.email "
            f"配置）：{_decode(commit.stderr) or _decode(commit.stdout)}",
            stage="git",
            file=str(repo),
        )
    sha = git_head(settings)
    return {
        "committed": True,
        "revision": sha,
        "paths": rel_paths,
        "staged_paths": staged_paths,
        "output": _decode(commit.stdout),
    }


@contextmanager
def snapshot_revision(
    settings: Settings, revision: str, *, main_branch: str | None = None
) -> Iterator[RevisionSnapshot]:
    snapshot = create_snapshot(settings, revision, main_branch=main_branch)
    try:
        yield snapshot
    finally:
        cleanup_snapshot(snapshot)
