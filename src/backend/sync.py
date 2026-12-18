"""Git revision snapshotting and atomic projection publication.

The Wiki/source tree in Git is the source of truth.  Graph and vector indexes
are *derived* projections.  A sync run therefore:

1. resolves an explicit Git revision and verifies it is merged into the
   locally configured integration branch (request overrides can never widen
   publication beyond that branch, and ``allow_unmerged`` is not a publication
   bypass);
2. extracts an isolated snapshot of the committed ``data`` tree into a
   temporary directory (working-tree edits are never read);
3. builds the graph + vector projections in a staging directory, seeding an
   incremental update from a copy of the currently active index when present;
4. validates the staged files and atomically publishes them under
   ``data/indexes/versions/<index_version>`` followed by an atomic swap of
   ``data/indexes/active.json``;
5. records state, target/active revisions, timings, errors and retry info in
   ``data/sync/state.json`` while keeping the previous active index untouched
   on any failure.

Only the standard library, existing backend modules and Git CLI are used.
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
# Git helpers
# ---------------------------------------------------------------------------


def _git_env() -> dict[str, str]:
    env = dict(os.environ)
    # Never prompt interactively from a backend/CLI sync call, and force UTF-8
    # so commit messages and paths round-trip on Windows.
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
            "Git executable not found on PATH; Git is required for revision-pinned sync.",
            stage="git",
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise SyncFailure(
            f"Git command timed out after {timeout}s: git {' '.join(args)}", stage="git"
        ) from exc
    if check and proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        stdout = proc.stdout.decode("utf-8", errors="replace").strip()
        raise SyncFailure(
            f"git {' '.join(args)} failed: {stderr or stdout or f'exit {proc.returncode}'}",
            stage="git",
        )
    return proc


def _decode(data: bytes | None) -> str:
    return (data or b"").decode("utf-8", errors="replace").strip()


def git_repo_root(settings: Settings) -> Path:
    """Return the Git top-level directory containing ``settings.repo_root``."""
    proc = run_git(settings.repo_root, "rev-parse", "--show-toplevel")
    if proc.returncode != 0:
        raise SyncFailure(
            f"{settings.repo_root} is not inside a Git repository: {_decode(proc.stderr)}",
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
            f"Cannot resolve HEAD in {repo}: {_decode(proc.stderr)}", stage="git"
        )
    return _decode(proc.stdout)


class RevisionResolutionError(SyncFailure):
    """Requested revision string cannot be resolved to a commit."""

    code = "REVISION_NOT_FOUND"
    http_status = 422


def resolve_commit(settings: Settings, revision: str) -> str:
    repo = git_repo_root(settings)
    ref = (revision or "").strip()
    if not ref:
        raise RevisionResolutionError("An explicit Git revision is required.", stage="git")
    # Disallow option-looking revisions; revisions are still validated by git.
    if ref.startswith("-"):
        raise RevisionResolutionError(
            f"Invalid revision {ref!r}: revisions may not start with '-'.", stage="git"
        )
    proc = run_git(repo, "rev-parse", "--verify", f"{ref}^{{commit}}")
    if proc.returncode != 0:
        raise RevisionResolutionError(
            f"Cannot resolve Git revision {ref!r}: {_decode(proc.stderr) or 'unknown revision'}",
            stage="git",
        )
    return _decode(proc.stdout)


class MainBranchOverrideError(SyncFailure):
    """Caller-supplied main branch tries to differ from the trusted local config."""

    code = "MAIN_BRANCH_OVERRIDE_NOT_ALLOWED"
    http_status = 422


def _trusted_main_branch(settings: Settings) -> str:
    """Resolve the publication integration branch from local configuration only.

    Git requests, API payloads and CLI flags never choose the publication
    branch: only ``OKW_GIT_MAIN_BRANCH`` or the repository's local/remote
    ``main``/``master`` fallback do.
    """
    repo = git_repo_root(settings)
    configured = (settings.git_main_branch or "").strip()
    if configured:
        # Reject option-like values before passing them to git.
        if configured.startswith("-"):
            raise SyncFailure(
                f"Configured main branch {configured!r} is invalid.", stage="git"
            )
        proc = run_git(repo, "rev-parse", "--verify", f"{configured}^{{commit}}")
        if proc.returncode != 0:
            raise SyncFailure(
                f"Configured main branch {configured!r} cannot be resolved: {_decode(proc.stderr)}",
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
        "Cannot determine the main branch (no local 'main' or 'master'). Set "
        "OKW_GIT_MAIN_BRANCH to the integration branch name.",
        stage="git",
    )


def resolve_main_branch(settings: Settings, override: str | None = None) -> str:
    """Return the trusted main branch, rejecting any mismatching override."""
    branch = _trusted_main_branch(settings)
    if override is not None:
        cleaned = str(override).strip()
        if cleaned and cleaned != branch:
            raise MainBranchOverrideError(
                f"main_branch override {cleaned!r} is not allowed; publication only "
                f"accepts the locally configured integration branch {branch!r}.",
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
            f"Cannot resolve main branch {branch!r}: {_decode(proc.stderr)}", stage="git"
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
        f"git merge-base --is-ancestor failed: {_decode(proc.stderr)}", stage="git"
    )


def verify_merged_revision(
    settings: Settings, revision: str, main_branch: str | None = None
) -> tuple[str, str]:
    """Resolve ``revision`` and ensure it is merged into the main branch."""
    sha = resolve_commit(settings, revision)
    branch = resolve_main_branch(settings, main_branch)
    # ``allow_unmerged`` never authorises publishing an unmerged revision to
    # the active pointer: every publication is checked against the trusted
    # integration branch.
    if not is_ancestor(settings, sha, branch):
        main_sha = main_branch_commit(settings, branch)
        message = (
            f"Revision {sha[:12]} is not merged into main branch {branch!r} "
            f"(current tip {main_sha[:12]}). Only merged revisions may be published."
        )
        if settings.allow_unmerged:
            message += (
                " OKW_ALLOW_UNMERGED cannot bypass publication of unmerged revisions."
            )
        raise RevisionNotMergedError(
            message,
            revision=sha,
            main_branch=branch,
            main_revision=main_sha,
        )
    return sha, branch


class RevisionNotMergedError(SyncFailure):
    """Requested revision exists but has not been merged into the main branch."""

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
# Isolated committed snapshot
# ---------------------------------------------------------------------------


@dataclass
class RevisionSnapshot:
    revision: str            # full commit SHA
    main_branch: str
    root: Path
    settings: Settings      # Settings re-rooted at the snapshot directory
    data_rel: str           # data path relative to Git root (POSIX)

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
            f"{label} {resolved_path} is outside the Git repository {resolved_top}; "
            "only committed repository content may be projected.",
            stage="git",
        ) from exc
    return rel.as_posix().rstrip("/")


def _extract_committed_paths(repo_top: Path, revision: str, paths: list[str], dest_root: Path) -> None:
    """Extract specific committed paths from ``revision`` into ``dest_root``.

    Nothing from the working tree or index is consulted.
    """
    clean_paths = [p for p in dict.fromkeys(paths) if p]
    if not clean_paths:
        return
    archive_paths: list[str] = []
    for rel in clean_paths:
        probe = run_git(repo_top, "ls-tree", "-r", "--name-only", revision, "--", rel)
        if probe.returncode != 0:
            raise SyncFailure(
                f"Cannot inspect revision {revision[:12]} path {rel!r}: {_decode(probe.stderr)}",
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
                f"git archive failed for {revision[:12]}: {_decode(proc.stderr)}",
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
                            f"Refusing unsafe path from git archive: {member.name!r}", stage="git"
                        )
                    target = (dest_root / Path(*pure.parts)).resolve()
                    try:
                        target.relative_to(root_resolved)
                    except ValueError as exc:
                        raise SyncFailure(
                            f"Refusing path escaping snapshot directory: {member.name!r}",
                            stage="git",
                        ) from exc
                    target.parent.mkdir(parents=True, exist_ok=True)
                    src = tf.extractfile(member)
                    if src is None:
                        continue
                    with src, open(target, "wb") as out:
                        shutil.copyfileobj(src, out)
        except tarfile.TarError as exc:
            raise SyncFailure(f"Invalid archive from git: {exc}", stage="git") from exc


def create_snapshot(
    settings: Settings,
    revision: str,
    *,
    main_branch: str | None = None,
    verify_merge: bool = True,
) -> RevisionSnapshot:
    """Create an isolated snapshot of committed content at ``revision``.

    The caller must call :func:`cleanup_snapshot` when finished.
    """
    repo_top = git_repo_root(settings)
    if verify_merge:
        sha, branch = verify_merged_revision(settings, revision, main_branch=main_branch)
    else:
        sha = resolve_commit(settings, revision)
        branch = resolve_main_branch(settings, main_branch)

    data_rel = _relative_to_repo(Path(settings.data_path), repo_top, label="Data directory")
    paths = [data_rel]

    catalog_rel: str | None = None
    catalog_path = settings.catalog_file
    if catalog_path is not None:
        catalog_rel = _relative_to_repo(Path(settings.catalog_path), repo_top, label="Catalog file")
        # Only include the catalog when it is outside data/ (otherwise the
        # directory archive already contains it).  If it is ignored/untracked
        # inside the committed tree it simply is not extracted.
        if not (catalog_rel == data_rel or catalog_rel.startswith(data_rel + "/")):
            paths.append(catalog_rel)

    snap_root = Path(tempfile.mkdtemp(prefix="okw-snapshot-"))
    try:
        _extract_committed_paths(repo_top, sha, paths, snap_root)
        # Ensure expected directories exist so empty repositories can still be
        # projected and validated deterministically.
        (snap_root / data_rel).mkdir(parents=True, exist_ok=True)

        updates: dict[str, Any] = {
            "repo_root": snap_root,
            "data_dir": Path(data_rel),
        }
        if catalog_rel is not None:
            updates["catalog_file"] = Path(catalog_rel)
        else:
            # Default catalog lives under data/catalog/entities.yaml, which is
            # already inside the snapshot data directory.
            updates["catalog_file"] = None
        # Prevent any accidental absolute allowlist path from the original
        # repo leaking working-tree state into snapshot processing.  The
        # snapshot only needs data paths for projection.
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
# Sync state / history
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
    """Persistent sync state and run history under ``data/sync/state.json``."""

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
# Active index pointer
# ---------------------------------------------------------------------------


def _active_pointer(settings: Settings) -> dict[str, Any]:
    data = _read_json(settings.active_pointer_path, {})
    return data if isinstance(data, dict) else {}


def active_index_reference(
    settings: Settings,
) -> tuple[dict[str, Any], Path | None]:
    """Resolve active metadata and directory from a *single* pointer read.

    Concurrent publication replaces ``active.json`` atomically.  Callers that
    need both the metadata and the snapshot directory must use this helper so
    a switch between two reads can never mix metadata from one version with
    files from another.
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
    # The pointer metadata is the publication authority for active identity.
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
    """Return metadata for the currently active index, or ``{}`` if none."""
    return active_index_reference(settings)[0]


def active_index_dir(settings: Settings) -> Path | None:
    return active_index_reference(settings)[1]


# ---------------------------------------------------------------------------
# Sync result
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
# Atomic sync manager
# ---------------------------------------------------------------------------


class SyncManager:
    """Builds projections from merged Git revisions and publishes atomically."""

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

    # --- status -----------------------------------------------------------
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

    # --- public operations ------------------------------------------------
    def sync(
        self,
        revision: str | None = None,
        *,
        rebuild: bool = False,
        main_branch: str | None = None,
    ) -> SyncResult:
        with self._thread_lock:
            # Validate caller overrides against locally configured integration
            # branch before touching sync state or publishing anything.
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
                    # Nothing failed; publish current main tip deterministically.
                    target = "HEAD"
                return self._sync_locked(
                    revision=target,
                    rebuild=rebuild or bool(sync.get("rebuild")),
                    main_branch=None,
                )

    # --- internals --------------------------------------------------------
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
        # Refresh active metadata: it must still be the prior active index.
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
            # Should never happen with atomic publishing; make it explicit.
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
        """Create a very short staging root on the same volume as the index.

        LanceDB persists temporary transaction files under long
        ``vectors/*.lance/_transactions/...`` paths.  On Windows, nesting a
        projection staging directory below ``data/indexes/.staging/<version>``
        plus Projector's own hidden sibling staging directory exceeds legacy
        MAX_PATH (~260) in pytest temp trees.  A short root such as
        ``%TEMP%/okw-xxxxxxxx`` keeps every derived path well below that.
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
        # Last resort stays same-volume even if the path is longer than ideal.
        bases.append(indexes)
        for base in bases:
            try:
                return Path(tempfile.mkdtemp(prefix="okw-", dir=str(base)))
            except OSError:
                continue
        raise SyncFailure(
            f"Cannot create a staging directory on the index volume near {indexes}.",
            stage="projection",
        )

    @staticmethod
    def _publish_staged_dir(src: Path, dst: Path) -> None:
        """Move the validated staging directory into ``versions/<version>``.

        ``os.replace`` is atomic when source/destination share a volume.  If a
        short staging root ends up on another filesystem, fall back to a full
        copy then remove the temporary source; never leave a partial target.
        """
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            raise SyncFailure(
                f"Target index version directory already exists: {dst}", stage="publish"
            )
        try:
            os.replace(src, dst)
            return
        except OSError as first_exc:
            # Cross-device moves raise EXDEV/Windows error 17; some Windows
            # filter drivers also reject directory renames with permission
            # errors.  Copying the already-validated tree preserves integrity.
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

        # Resolve a concrete commit SHA early so failure state records it when
        # possible; still record the raw target if resolution fails.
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
                # Validate merge status and create the isolated snapshot.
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
                # Preflight/archive failures keep the old active index and get
                # persisted with failed status/can_retry.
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
                    # A live LocalBackend / pinned QA reader can keep the old
                    # active graph.lbug or LanceDB files open on Windows, so
                    # copying that directory fails (WinError 32/33).  Preserve
                    # the old version untouched and publish an isolated full
                    # rebuild from the committed snapshot instead, recording
                    # the real mode and fallback reason.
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

            # Build in the staging directory against the isolated snapshot.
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
                        f"Projection build failed: {exc}", stage="projection"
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

            # Atomically publish the staged version directory, then atomically
            # swap the active pointer only after everything succeeded.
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
                # The success state could not be persisted: roll the active
                # pointer back to the previous complete index so status and
                # served index stay consistent, and let the failure path clean
                # up the uncommitted version directory.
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
            # Already recorded if it came from preflight/build handlers; guard
            # against unexpected raise points (e.g. publish pointer failure).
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
            # Projection build failures are raised as their concrete backend
            # error type (e.g. ProjectionFailure, not wrapped into SyncFailure).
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
            err = SyncFailure(f"Sync failed: {exc}", stage="sync")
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
                # Publication did not complete: the old active pointer is still
                # in place.  Remove the uncommitted version directory so it
                # cannot be mistaken for a published index.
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
            raise SyncFailure("Snapshot data path is invalid.", stage="git")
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
                    f"Snapshot path {resolved} escapes isolated snapshot root.", stage="git"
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
            # Allow lightweight test/projector factories accepting positional
            # settings/index_dir only.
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
                "Projection finished without producing index metadata.", stage="projection"
            )
        return meta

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
                f"Staged projection is incomplete; missing: {', '.join(missing)}",
                stage="validation",
            )

        # Verify the projections open and are readable before publication.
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
                raise ProjectionFailure("Vector projection directory missing.", stage="validation")
        except ProjectionFailure:
            raise
        except Exception as exc:
            raise ProjectionFailure(
                f"Staged projection failed validation: {exc}", stage="validation"
            ) from exc


# ---------------------------------------------------------------------------
# Local git hook + targeted auto-commit helpers
# ---------------------------------------------------------------------------


def _git_path(settings: Settings, *args: str) -> Path:
    repo = git_repo_root(settings)
    proc = run_git(repo, "rev-parse", "--git-path", *args)
    if proc.returncode != 0:
        raise SyncFailure(
            f"Cannot resolve git path {args}: {_decode(proc.stderr)}", stage="git"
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
        # Preserve the relative data directory setting when running in repo.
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
        f"{HOOK_MARKER} (installed by backend.cli hook-install)\n"
        "# Rebuilds graph + vector projections from the merged revision after a merge.\n"
        "set -eu\n"
        f"REPO_ROOT={repo_arg}\n"
        "cd \"$REPO_ROOT\"\n"
        f"export OKW_REPO_ROOT=\"$REPO_ROOT\"\n"
        f"export OKW_DATA_DIR={shlex.quote(data_posix)}\n"
        # A single Windows/POSIX path is valid for both Git Bash and Python;
        # appending an inherited colon-separated PYTHONPATH breaks Python on
        # Windows where os.pathsep is ';'.
        f"export PYTHONPATH={shlex.quote(src_root)}\n"
        f"exec {shlex.quote(python_exe)} -m backend.cli sync --revision {shlex.quote(revision)} --repo-root \"$REPO_ROOT\"\n"
    )


def install_git_hook(
    settings: Settings, *, hook: str = "post-merge", force: bool = False
) -> Path:
    if hook not in {"post-merge", "post-rewrite"}:
        raise ValidationFailure(
            f"Unsupported hook {hook!r}; supported hooks: post-merge, post-rewrite.",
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
                f"Refusing to overwrite existing non-okw hook {target}; re-run with --force to replace.",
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
# Working tree helpers for safe, targeted auto-commit after uploads
# ---------------------------------------------------------------------------


def dirty_paths(settings: Settings) -> set[str]:
    """Return repo-relative POSIX paths that are dirty (staged, unstaged, untracked)."""
    repo = git_repo_root(settings)
    paths: set[str] = set()
    proc = run_git(repo, "status", "--porcelain=v1", "-z", "--untracked-files=all")
    if proc.returncode != 0:
        raise SyncFailure(
            f"git status failed: {_decode(proc.stderr)}", stage="git"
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
    """Commit only ``paths`` (repo-relative) to the current branch.

    Never uses ``git add -A``.  Pre-existing dirty/staged edits under the same
    paths are refused so an upload can never sweep up user edits.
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
                    f"Path {raw} is outside the Git repository.", stage="git", field="path"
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

    # Combine working-tree and staged changes under our paths explicitly.
    add = run_git(repo, "add", "-A", "--", *rel_paths)
    if add.returncode != 0:
        raise SyncFailure(
            f"git add failed: {_decode(add.stderr)}", stage="git"
        )
    cached = run_git(repo, "diff", "--cached", "--name-only", "-z", "--", *rel_paths)
    staged_paths = [
        tok.decode("utf-8", errors="replace").replace("\\", "/")
        for tok in cached.stdout.split(b"\0")
        if tok
    ]
    if not staged_paths:
        return {"committed": False, "revision": git_head(settings), "paths": rel_paths, "skipped_reason": "no_changes"}

    # `git commit --only -- <paths>` commits only the named pathspec, leaving
    # any other pre-staged user changes in the index.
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
            "Git commit for imported source failed (check git user.name/user.email "
            f"configuration): {_decode(commit.stderr) or _decode(commit.stdout)}",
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
