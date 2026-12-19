"""Safe in-place editing and targeted commit/sync for Wiki Markdown pages.

The Wiki tree under ``data/wiki/`` is the Git source of truth.  Edits made
through the API:

* target only a page that exists in the active published snapshot (resolved
  by the caller against ``LocalBackend``); arbitrary filesystem paths and
  traversal identifiers are rejected;
* replace only the Markdown *body* of the existing page.  The original YAML
  frontmatter block is preserved byte-for-byte, so page metadata and the
  ``claims`` / ``provisions`` frontmatter remain intact;
* keep compiler-owned ``<!-- okw:generated:* -->`` blocks verbatim.  Only
  human-owned text outside generated blocks (for example ``## Notes``) may be
  edited, matching the compiler's merge contract;
* are validated with :func:`backend.wiki.validate_wiki` (the same validator
  used by the compiler and projections) before anything is written;
* are written atomically under a file lock so concurrent edits cannot produce
  a torn page.

Saving, committing and publishing are separate observable steps: a plain
save leaves the change in the working tree; ``sync=True`` (or a later
:func:`publish_saved_wiki_page` call) commits only the edited page path to a
dedicated *edit branch*.  Wiki edits are never committed directly to the main
branch: when the working tree is on the main branch (or a detached HEAD) the
API automatically creates and switches to a ``wiki-edit/...`` branch.  The
edit branch must be reviewed and merged into the trusted main branch through a
Git pull request; only a revision that is already merged into the main branch
can be published to the active index via :class:`backend.sync.SyncManager`.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from .config import Settings
from .errors import (
    BackendError,
    NotFoundError,
    SyncFailure,
    ValidationFailure,
    WikiEditMergeRequiredError,
    WikiValidationError,
)
from .sources import FileLock, SourceStore, atomic_write_text
from .sync import (
    SyncManager,
    _paths_intersect,
    dirty_paths,
    git_head,
    git_repo_root,
    is_git_repo,
    resolve_main_branch,
    run_git,
)
from .wiki import (
    FrontmatterParseError,
    parse_markdown_text,
    validate_wiki,
    wikilink_target,
)

WIKI_EDIT_LOCK_NAME = "wiki-edit.lock"
WIKI_EDIT_BRANCH_PREFIX = "wiki-edit"
MAX_COMMIT_MESSAGE_LENGTH = 200
MAX_EDIT_BODY_BYTES = 4 * 1024 * 1024

_GENERATED_MARKER_RE = re.compile(
    r"<!--\s*okw:generated:(start|end):([A-Za-z0-9_-]+)\s*-->"
)
_URL_CREDENTIAL_RE = re.compile(r"(https?://)([^/@\s:]+):([^/@\s]+)@")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _normalize_data(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _normalize_data(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_data(v) for v in value]
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:
            return value
    return value


def _fingerprint(value: Any) -> str:
    return json.dumps(
        _normalize_data(value),
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )


def _configured_secret_values(settings: Settings) -> list[str]:
    values: list[str] = []
    for getter in (
        "llm_api_key_value",
        "embedding_api_key_value",
        "rerank_api_key_value",
    ):
        raw = getattr(settings, getter, None)
        value = raw() if callable(raw) else raw
        if isinstance(value, str) and len(value.strip()) >= 4:
            values.append(value.strip())
    # Longest first so substrings are redacted deterministically.
    return sorted(set(values), key=len, reverse=True)


def redact_secrets(text: str, settings: Settings) -> str:
    """Remove configured credentials and URL passwords from ``text``."""
    if not isinstance(text, str) or not text:
        return text
    cleaned = text
    for secret in _configured_secret_values(settings):
        cleaned = cleaned.replace(secret, "***")
    cleaned = _URL_CREDENTIAL_RE.sub(r"\1***:***@", cleaned)
    return cleaned


def sanitize_commit_message(
    raw: Any, *, settings: Settings, default: str
) -> str:
    """Normalize a user supplied commit message for safe ``git commit -m``.

    Newlines and control characters are collapsed to single spaces, the text
    is length-capped, and configured secrets are redacted so they never reach
    Git history or API responses.
    """
    if raw is None:
        message = default
    elif not isinstance(raw, str):
        raise ValidationFailure(
            "Field 'commit_message' must be a string.",
            stage="validation",
            field="commit_message",
        )
    else:
        text = raw.replace("\x00", " ")
        text = "".join(ch if (ch.isprintable() or ch == " ") else " " for ch in text)
        message = " ".join(text.split()).strip()
        if not message:
            message = default
    message = redact_secrets(message, settings)
    if len(message) > MAX_COMMIT_MESSAGE_LENGTH:
        message = message[: MAX_COMMIT_MESSAGE_LENGTH - 3].rstrip() + "..."
    return message or default


def parse_generated_blocks_strict(
    body: str,
) -> tuple[list[tuple[str, str]], list[str]]:
    """Parse ``okw:generated`` blocks, returning ordered (name, text) pairs.

    Any unpaired, nested, mismatched or duplicated marker is reported as an
    issue so malformed generated markers can be rejected.
    """
    text = body or ""
    blocks: list[tuple[str, str]] = []
    issues: list[str] = []
    stack: list[tuple[str, int]] = []
    seen: set[str] = set()
    for match in _GENERATED_MARKER_RE.finditer(text):
        kind, name = match.group(1), match.group(2)
        if kind == "start":
            if stack:
                issues.append(
                    f"nested or unclosed generated block {stack[-1][0]!r} before {name!r}"
                )
            stack.append((name, match.start()))
        else:
            if not stack:
                issues.append(f"unexpected generated end marker for {name!r}")
                continue
            start_name, start_pos = stack.pop()
            if start_name != name:
                issues.append(
                    f"mismatched generated block markers: start {start_name!r}, end {name!r}"
                )
                continue
            if name in seen:
                issues.append(f"duplicate generated block {name!r}")
            seen.add(name)
            blocks.append((name, text[start_pos : match.end()]))
    for name, _pos in stack:
        issues.append(f"unterminated generated block {name!r}")
    return blocks, issues


def _validate_body_input(
    body: Any,
    *,
    existing_body: str,
    rel_path: str,
) -> str:
    if not isinstance(body, str):
        raise ValidationFailure(
            "Field 'body' must be a string containing the Markdown page body.",
            stage="validation",
            field="body",
        )
    text = _normalize_newlines(body)
    if "\x00" in text:
        raise ValidationFailure(
            "Field 'body' must not contain NUL bytes.",
            stage="validation",
            field="body",
        )
    if len(text.encode("utf-8")) > MAX_EDIT_BODY_BYTES:
        raise ValidationFailure(
            f"Field 'body' exceeds the maximum size of {MAX_EDIT_BODY_BYTES} bytes.",
            stage="validation",
            field="body",
            details={"max_body_bytes": MAX_EDIT_BODY_BYTES},
        )
    if not text.strip():
        raise ValidationFailure(
            "Field 'body' must not be empty.",
            stage="validation",
            field="body",
        )

    # Frontmatter is read-only through this API.  Reject bodies that try to
    # smuggle a complete YAML frontmatter block into the page body.
    raw_lines = text.split("\n")
    first_non_empty = next(
        (line for line in raw_lines if line.strip() != ""), ""
    )
    if first_non_empty.strip() == "---":
        later = any(line.strip() == "---" for line in raw_lines[raw_lines.index(first_non_empty) + 1 :])
        if later:
            raise ValidationFailure(
                "Field 'body' must contain only the Markdown body, not YAML "
                "frontmatter; the existing page frontmatter is preserved as-is.",
                stage="validation",
                field="body",
                file=rel_path,
            )

    clean_body = text.strip("\n")
    if not clean_body.strip():
        raise ValidationFailure(
            "Field 'body' must not be empty.",
            stage="validation",
            field="body",
        )

    old_blocks, old_issues = parse_generated_blocks_strict(existing_body)
    if old_issues:
        raise ValidationFailure(
            "Existing page contains malformed generated block markers and "
            "cannot be edited safely: " + "; ".join(old_issues),
            stage="validation",
            file=rel_path,
        )
    new_blocks, new_issues = parse_generated_blocks_strict(clean_body)
    if new_issues:
        raise ValidationFailure(
            "Malformed okw:generated block markers in body: "
            + "; ".join(new_issues),
            stage="validation",
            field="body",
            file=rel_path,
            details={"generated_block_issues": new_issues},
        )
    if new_blocks != old_blocks:
        old_names = [name for name, _ in old_blocks]
        new_names = [name for name, _ in new_blocks]
        raise ValidationFailure(
            "Compiler-generated okw:generated blocks are read-only through the "
            "edit API; only text outside generated blocks (for example "
            "## Notes) may be changed.",
            stage="validation",
            field="body",
            file=rel_path,
            details={
                "protected_blocks": old_names,
                "submitted_blocks": new_names,
            },
        )
    return clean_body


def _raw_frontmatter_block(rel_path: str, existing_text: str) -> str:
    lines = existing_text.lstrip("\ufeff").splitlines()
    end_index: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_index = idx
            break
    if end_index is None:
        raise ValidationFailure(
            "Existing page has no closing frontmatter delimiter.",
            stage="validation",
            file=rel_path,
        )
    return "\n".join(lines[: end_index + 1])


def _safe_wiki_relative_path(path_value: Any) -> str:
    text = str(path_value or "").replace("\\", "/")
    if not text or "\x00" in text:
        raise ValidationFailure(
            "Wiki page path from the active snapshot is invalid.",
            stage="wiki",
        )
    pure = PurePosixPath(text)
    if (
        pure.is_absolute()
        or any(part in {"", ".", ".."} for part in pure.parts)
        or pure.suffix.lower() != ".md"
        or any(part.startswith(("_", ".")) for part in pure.parts)
    ):
        raise ValidationFailure(
            f"Refusing unsafe Wiki page path {path_value!r}.",
            stage="wiki",
        )
    return pure.as_posix()


def _resolve_target_path(
    settings: Settings, rel_path: str, *, page_id: str
) -> tuple[Path, str]:
    """Return (absolute target inside wiki dir, repo-relative updated path)."""
    rel = _safe_wiki_relative_path(rel_path)
    wiki_root = settings.wiki_path.resolve()
    target = (wiki_root / Path(*PurePosixPath(rel).parts)).resolve()
    try:
        target.relative_to(wiki_root)
    except ValueError as exc:
        raise ValidationFailure(
            f"Wiki page path {rel_path!r} escapes the Wiki directory.",
            stage="wiki",
            field="page_id",
        ) from exc
    if not target.is_file():
        raise NotFoundError(
            f"Wiki page {page_id!r} exists in the active index but its "
            f"working-tree Markdown file {rel!r} was not found.",
            stage="wiki",
            field="page_id",
        )
    try:
        if is_git_repo(settings):
            repo = git_repo_root(settings).resolve()
            updated_path = target.resolve().relative_to(repo).as_posix()
        else:
            repo = Path(settings.repo_root).expanduser().resolve()
            updated_path = target.resolve().relative_to(repo).as_posix()
    except (BackendError, ValueError):
        if is_git_repo(settings):
            raise ValidationFailure(
                f"Wiki page file {rel!r} is outside the Git repository.",
                stage="wiki",
                field="page_id",
            )
        updated_path = target.as_posix()
    return target, updated_path


def _load_validation_context(settings: Settings) -> tuple[dict[str, Any], dict[str, str]]:
    store = SourceStore(settings)
    manifest = store.load_manifest()
    source_texts: dict[str, str] = {}
    sources = manifest.get("sources") if isinstance(manifest, dict) else None
    if isinstance(sources, dict):
        for source_id in sources:
            try:
                text = store.load_source_text(str(source_id))
            except OSError:
                text = None
            if text is not None:
                source_texts[str(source_id)] = text
    return manifest, source_texts


def _validate_candidate_page(
    settings: Settings,
    rel_path: str,
    candidate_text: str,
) -> dict[str, Any]:
    manifest, source_texts = _load_validation_context(settings)
    result = validate_wiki(
        settings.wiki_path,
        pages_text={rel_path: candidate_text},
        sources_manifest=manifest,
        source_texts=source_texts,
    )
    if not result.ok:
        errors = [issue for issue in result.issues if issue.severity == "error"]
        raise WikiValidationError(errors)
    return {
        "ok": True,
        "page_count": len(result.pages),
        "issues": [issue.to_dict() for issue in result.issues],
    }


def _git_dirty(settings: Settings) -> set[str]:
    try:
        if is_git_repo(settings):
            return dirty_paths(settings)
    except BackendError:
        return set()
    return set()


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


def _head_revision(settings: Settings) -> str | None:
    try:
        if is_git_repo(settings):
            return git_head(settings)
    except BackendError:
        return None
    return None


def _lock(settings: Settings) -> FileLock:
    return FileLock(settings.sync_path / WIKI_EDIT_LOCK_NAME)


def _attach_save_details(
    exc: BackendError, context: dict[str, Any]
) -> BackendError:
    existing = dict(getattr(exc, "details", {}) or {})
    existing.update(context)
    exc.details = existing
    return exc


def _branch_slug(page_rel: str) -> str:
    stem = page_rel[:-3] if page_rel.lower().endswith(".md") else page_rel
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", stem.replace("/", "-")).strip("-._")
    return (slug or "page")[:60]


def _branch_exists(repo: Path, branch: str) -> bool:
    proc = run_git(repo, "show-ref", "--verify", "--quiet", f"refs/heads/{branch}")
    return proc.returncode == 0


def _ensure_edit_branch(
    settings: Settings, *, page_rel: str, warnings: list[str]
) -> str:
    """Return a non-main edit branch, creating and switching to one if needed.

    Wiki edits are never committed directly to the main branch: human Wiki
    edits must go through a Git pull request and only the merged revision may
    be published.
    """
    main_branch = resolve_main_branch(settings)
    current = _current_branch(settings)
    if current and current != main_branch:
        return current
    repo = git_repo_root(settings)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    base = f"{WIKI_EDIT_BRANCH_PREFIX}/{_branch_slug(page_rel)}-{stamp}"
    name = base
    suffix = 2
    while _branch_exists(repo, name):
        name = f"{base}-{suffix}"
        suffix += 1
    proc = run_git(repo, "checkout", "-b", name)
    if proc.returncode != 0:
        stderr = (proc.stderr or b"").decode("utf-8", errors="replace")
        raise SyncFailure(
            f"Cannot create Wiki edit branch {name!r}: {stderr}", stage="git"
        )
    warnings.append(
        f"当前位于主分支 {main_branch!r}；已自动创建并切换到编辑分支 {name!r}。"
        "修改只会提交到该分支，需通过 Pull Request 合并到主分支后才能发布。"
    )
    return name


def _commit_to_edit_branch_locked(
    settings: Settings,
    *,
    page_id: str,
    page_rel: str,
    page_rel_path: str,
    updated_path: str,
    content_sha256: str,
    commit_message: Any,
    default_commit_message: str,
    preexisting_dirty: set[str],
    warnings: list[str],
    saved_context: dict[str, Any],
    allow_existing_dirty_page: bool = False,
) -> dict[str, Any]:
    """Commit only the edited page path to an edit branch (never the main branch).

    Publishing is intentionally not performed here: the edit branch must be
    reviewed and merged into the main branch via a pull request first, and
    only the merged revision may be synced into the active index.
    """
    outcome: dict[str, Any] = {
        "commit": None,
        "sync": None,
        "status": "saved",
        "published": False,
        "branch": None,
        "pull_request_required": False,
    }
    if not is_git_repo(settings):
        warnings.append(
            "Not a Git repository: the page was saved locally but cannot be "
            "committed or published."
        )
        return outcome

    message = sanitize_commit_message(
        commit_message, settings=settings, default=default_commit_message
    )
    head_before = _head_revision(settings)

    if not allow_existing_dirty_page:
        conflicts = _paths_intersect([page_rel], preexisting_dirty)
        if conflicts:
            warning = (
                "Auto-commit/auto-sync skipped because pre-existing uncommitted "
                "edits touch the edited page: " + ", ".join(conflicts)
            )
            warnings.append(warning)
            outcome["commit"] = {
                "committed": False,
                "revision": head_before,
                "paths": [page_rel],
                "message": message,
                "skipped_reason": "preexisting_dirty_paths",
                "conflicts": conflicts,
            }
            return outcome

    if not settings.auto_commit:
        warnings.append(
            "auto_commit disabled: the saved page was not committed or published."
        )
        outcome["commit"] = {
            "committed": False,
            "revision": head_before,
            "paths": [page_rel],
            "message": message,
            "skipped_reason": "auto_commit_disabled",
        }
        return outcome

    try:
        main_branch = resolve_main_branch(settings)
    except BackendError as exc:
        raise SyncFailure(
            "Cannot resolve the main branch; refusing to commit Wiki edits "
            "without a branch/PR workflow: "
            + redact_secrets(exc.message, settings),
            stage="git",
        ) from exc

    try:
        branch = _ensure_edit_branch(
            settings, page_rel=page_rel, warnings=warnings
        )
    except BackendError as exc:
        raise _attach_save_details(
            exc,
            {
                **saved_context,
                "commit": {
                    "committed": False,
                    "revision": head_before,
                    "paths": [page_rel],
                    "message": message,
                },
                "warnings": list(warnings),
            },
        ) from exc

    try:
        commit_result = commit_paths_safe(
            settings,
            [page_rel],
            message,
            preexisting_dirty=(
                preexisting_dirty if not allow_existing_dirty_page else set()
            ),
        )
    except BackendError as exc:
        raise _attach_save_details(
            exc,
            {
                **saved_context,
                "commit": {
                    "committed": False,
                    "revision": head_before,
                    "paths": [page_rel],
                    "message": message,
                    "branch": branch,
                },
                "warnings": list(warnings),
            },
        ) from exc

    if not commit_result.get("committed"):
        reason = commit_result.get("skipped_reason") or "no_changes"
        outcome["commit"] = {
            "committed": False,
            "revision": commit_result.get("revision") or head_before,
            "paths": [page_rel],
            "message": message,
            "skipped_reason": reason,
            "branch": branch,
        }
        if reason == "preexisting_dirty_paths":
            conflicts = commit_result.get("conflicts") or []
            warnings.append(
                "Auto-commit skipped because pre-existing edits touch the edited "
                "page: " + ", ".join(str(c) for c in conflicts)
            )
            return outcome
        warnings.append("No Git changes were recorded for the edited page.")
        return outcome

    revision = str(commit_result.get("revision") or "")
    outcome["commit"] = {
        "committed": True,
        "revision": revision,
        "paths": list(commit_result.get("paths") or [page_rel]),
        "message": message,
        "branch": branch,
    }
    outcome["status"] = "committed"
    outcome["branch"] = branch
    outcome["pull_request_required"] = True
    warnings.append(
        f"修改已提交到编辑分支 {branch!r}（revision {revision}），尚未发布。"
        f"请通过 Pull Request 将该分支合并到主分支 {main_branch!r}，"
        "合并后再从主分支同步/发布（POST /api/sync/run 或 CLI sync --revision HEAD）。"
    )
    return outcome


def commit_paths_safe(
    settings: Settings,
    paths: list[str],
    message: str,
    *,
    preexisting_dirty: set[str] | None = None,
) -> dict[str, Any]:
    """Thin wrapper around the existing targeted commit helper."""
    from .sync import commit_paths

    return commit_paths(
        settings,
        paths,
        message,
        preexisting_dirty=preexisting_dirty,
    )


def _base_response(
    settings: Settings,
    manager: SyncManager,
    *,
    canonical_page_id: str,
    detail: dict[str, Any],
    rel_path: str,
    updated_path: str,
    body: str,
    changed: bool,
    content_sha256: str,
    validation: dict[str, Any],
    protected_blocks: list[str],
) -> dict[str, Any]:
    st = manager.status()
    active = st.get("active_index") or {}
    frontmatter = detail.get("frontmatter") if isinstance(detail.get("frontmatter"), dict) else {}
    return {
        "ok": True,
        "status": "saved",
        "page_id": canonical_page_id,
        "page_type": detail.get("page_type") or frontmatter.get("type"),
        "title": detail.get("title") or frontmatter.get("title"),
        "updated_path": updated_path,
        "page_path": rel_path,
        "changed": changed,
        "published": False,
        "wiki_revision": active.get("wiki_revision"),
        "working_tree_revision": _head_revision(settings),
        "index_version": active.get("index_version"),
        "active_index_version": active.get("index_version"),
        "content_sha256": content_sha256,
        "body_sha256": _sha256_text(body),
        "compile": {
            "ok": True,
            "status": "validated",
            "ran_full_compile": False,
            "validation": validation,
            "protected_generated_blocks": protected_blocks,
        },
        "editable_region": {
            "generated_page": bool(frontmatter.get("generated")),
            "protected_blocks": protected_blocks,
            "rule": (
                "Only Markdown body text outside okw:generated blocks (for "
                "example ## Notes) is editable; frontmatter, claims and "
                "generated blocks are preserved verbatim."
            ),
        },
        "commit": None,
        "sync": None,
        "branch": None,
        "pull_request_required": False,
        "warnings": [],
    }


def edit_wiki_page(
    settings: Settings,
    manager: SyncManager,
    *,
    page_id: str,
    canonical_page_id: str,
    rel_path: str,
    body: Any,
    commit_message: Any = None,
    sync_requested: bool = False,
    frontmatter_input: Any = None,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Apply a body edit to one active-snapshot Wiki page (HTTP-agnostic)."""
    rel = _safe_wiki_relative_path(rel_path)
    if wikilink_target(rel) != canonical_page_id:
        raise ValidationFailure(
            f"Active snapshot page id {canonical_page_id!r} does not match its "
            f"recorded path {rel!r}.",
            stage="wiki",
            field="page_id",
        )
    if expected_sha256 is not None:
        if not isinstance(expected_sha256, str) or not re.fullmatch(
            r"[0-9a-fA-F]{64}", expected_sha256.strip()
        ):
            raise ValidationFailure(
                "Field 'expected_sha256' must be a 64-character hex digest.",
                stage="validation",
                field="expected_sha256",
            )
        expected_sha256 = expected_sha256.strip().lower()

    with _lock(settings):
        target, updated_path = _resolve_target_path(
            settings, rel, page_id=page_id
        )
        try:
            existing_text = _normalize_newlines(target.read_text(encoding="utf-8"))
        except (OSError, UnicodeError) as exc:
            raise BackendError(
                f"Cannot read Wiki page file {rel!r}: {exc}",
                stage="wiki",
                file=rel,
            ) from exc
        try:
            parsed_existing = parse_markdown_text(existing_text, rel)
        except FrontmatterParseError as exc:
            raise ValidationFailure(
                f"Existing working-tree Wiki page {rel!r} has invalid YAML "
                f"frontmatter and cannot be edited safely: {exc}",
                stage="validation",
                file=rel,
            ) from exc

        existing_sha = _sha256_text(existing_text)
        if expected_sha256 is not None and expected_sha256 != existing_sha:
            conflict = ValidationFailure(
                "The Wiki page changed since it was read (expected_sha256 "
                "does not match the current working-tree content).",
                stage="wiki",
                field="expected_sha256",
                file=rel,
                details={
                    "expected_sha256": expected_sha256,
                    "current_sha256": existing_sha,
                },
            )
            conflict.code = "WIKI_EDIT_CONFLICT"
            conflict.http_status = 409
            raise conflict

        if frontmatter_input is not None:
            if not isinstance(frontmatter_input, dict):
                raise ValidationFailure(
                    "Field 'frontmatter' must be a JSON object if provided.",
                    stage="validation",
                    field="frontmatter",
                )
            if _fingerprint(frontmatter_input) != _fingerprint(parsed_existing.frontmatter):
                raise ValidationFailure(
                    "Frontmatter is read-only through the edit API; metadata, "
                    "claims and provisions can only be changed by the compiler "
                    "or by editing the Markdown file directly.",
                    stage="validation",
                    field="frontmatter",
                    file=rel,
                )

        clean_body = _validate_body_input(
            body,
            existing_body=_normalize_newlines(parsed_existing.body),
            rel_path=rel,
        )
        existing_blocks, _ = parse_generated_blocks_strict(
            _normalize_newlines(parsed_existing.body)
        )
        protected_blocks = [name for name, _ in existing_blocks]
        fm_block = _raw_frontmatter_block(rel, existing_text)
        new_text = f"{fm_block}\n\n{clean_body}\n"
        try:
            parsed_new = parse_markdown_text(new_text, rel)
        except FrontmatterParseError as exc:  # pragma: no cover - defensive
            raise ValidationFailure(
                f"Edited page would have invalid frontmatter: {exc}",
                stage="validation",
                field="body",
                file=rel,
            ) from exc
        if _fingerprint(parsed_new.frontmatter) != _fingerprint(
            parsed_existing.frontmatter
        ):  # pragma: no cover - defensive
            raise ValidationFailure(
                "Edited page would change preserved frontmatter; aborting.",
                stage="validation",
                field="body",
                file=rel,
            )

        validation = _validate_candidate_page(settings, rel, new_text)
        changed = new_text != existing_text
        content_sha = _sha256_text(new_text)
        detail = {
            "page_id": canonical_page_id,
            "page_type": str(parsed_existing.frontmatter.get("type", "")).lower()
            or None,
            "title": parsed_existing.frontmatter.get("title"),
            "frontmatter": parsed_existing.frontmatter,
        }
        response = _base_response(
            settings,
            manager,
            canonical_page_id=canonical_page_id,
            detail=detail,
            rel_path=rel,
            updated_path=updated_path,
            body=clean_body,
            changed=changed,
            content_sha256=content_sha,
            validation=validation,
            protected_blocks=protected_blocks,
        )
        warnings: list[str] = response["warnings"]

        dirty_before = _git_dirty(settings)
        if changed:
            atomic_write_text(target, new_text)
        else:
            warnings.append("No changes were made to the Wiki page.")

        if not sync_requested:
            if changed:
                warnings.append(
                    "Saved to the working tree but not committed or published. "
                    "Commit and sync (or call POST /api/wiki/page/sync) to "
                    "update the active index."
                )
            response["warnings"] = warnings
            return response

        if not changed:
            response["warnings"] = warnings
            return response

        saved_context = {
            "saved": True,
            "page_id": canonical_page_id,
            "updated_path": updated_path,
            "page_path": rel,
            "content_sha256": content_sha,
        }
        try:
            outcome = _commit_to_edit_branch_locked(
                settings,
                page_id=canonical_page_id,
                page_rel=updated_path,
                page_rel_path=rel,
                updated_path=updated_path,
                content_sha256=content_sha,
                commit_message=commit_message,
                default_commit_message=f"Update wiki page {canonical_page_id}",
                preexisting_dirty=dirty_before,
                warnings=warnings,
                saved_context=saved_context,
            )
        except BackendError as exc:
            raise _attach_save_details(
                exc,
                {
                    **saved_context,
                    "warnings": list(warnings),
                    "working_tree_revision": _head_revision(settings),
                },
            ) from exc
        response["commit"] = outcome.get("commit")
        response["sync"] = outcome.get("sync")
        response["status"] = outcome.get("status") or "saved"
        response["published"] = bool(outcome.get("published"))
        response["branch"] = outcome.get("branch")
        response["pull_request_required"] = bool(
            outcome.get("pull_request_required")
        )
        _refresh_active_fields(settings, manager, response)
        response["warnings"] = warnings
        return response


def _refresh_active_fields(
    settings: Settings, manager: SyncManager, response: dict[str, Any]
) -> None:
    st = manager.status()
    active = st.get("active_index") or {}
    response["wiki_revision"] = active.get("wiki_revision")
    response["index_version"] = active.get("index_version")
    response["active_index_version"] = active.get("index_version")
    response["working_tree_revision"] = _head_revision(settings)


def _head_page_text(settings: Settings, page_rel: str) -> str | None:
    try:
        repo = git_repo_root(settings)
    except BackendError:
        return None
    proc = run_git(repo, "show", f"HEAD:{page_rel}")
    if proc.returncode != 0:
        return None
    return _normalize_newlines((proc.stdout or b"").decode("utf-8", errors="replace"))


def publish_saved_wiki_page(
    settings: Settings,
    manager: SyncManager,
    *,
    page_id: str,
    canonical_page_id: str,
    rel_path: str,
    commit_message: Any = None,
) -> dict[str, Any]:
    """Validate, commit and sync an already-saved working-tree page edit."""
    rel = _safe_wiki_relative_path(rel_path)
    if wikilink_target(rel) != canonical_page_id:
        raise ValidationFailure(
            f"Active snapshot page id {canonical_page_id!r} does not match its "
            f"recorded path {rel!r}.",
            stage="wiki",
            field="page_id",
        )
    with _lock(settings):
        target, updated_path = _resolve_target_path(
            settings, rel, page_id=page_id
        )
        if not is_git_repo(settings):
            raise SyncFailure(
                "Not a Git repository: saved Wiki page edits cannot be "
                "committed or published.",
                stage="git",
            )
        try:
            existing_text = _normalize_newlines(target.read_text(encoding="utf-8"))
        except (OSError, UnicodeError) as exc:
            raise BackendError(
                f"Cannot read Wiki page file {rel!r}: {exc}",
                stage="wiki",
                file=rel,
            ) from exc
        try:
            parsed = parse_markdown_text(existing_text, rel)
        except FrontmatterParseError as exc:
            raise ValidationFailure(
                f"Wiki page {rel!r} has invalid YAML frontmatter: {exc}",
                stage="validation",
                file=rel,
            ) from exc
        if not parsed.body.strip():
            raise ValidationFailure(
                "Wiki page body must not be empty.",
                stage="validation",
                field="body",
                file=rel,
            )
        body_blocks, body_issues = parse_generated_blocks_strict(
            _normalize_newlines(parsed.body)
        )
        if body_issues:
            raise ValidationFailure(
                "Malformed okw:generated block markers in page body: "
                + "; ".join(body_issues),
                stage="validation",
                field="body",
                file=rel,
            )
        head_text = _head_page_text(settings, updated_path)
        if head_text is not None:
            try:
                parsed_head = parse_markdown_text(head_text, rel)
            except FrontmatterParseError:
                parsed_head = None
            if parsed_head is not None:
                if _fingerprint(parsed_head.frontmatter) != _fingerprint(parsed.frontmatter):
                    raise ValidationFailure(
                        "Frontmatter/claims differ from the committed page; "
                        "frontmatter edits are not allowed through the page "
                        "sync endpoint.",
                        stage="validation",
                        field="frontmatter",
                        file=rel,
                    )
                head_blocks, _ = parse_generated_blocks_strict(
                    _normalize_newlines(parsed_head.body)
                )
                if head_blocks != body_blocks:
                    raise ValidationFailure(
                        "Compiler-generated okw:generated blocks differ from "
                        "the committed page and cannot be changed through the "
                        "edit API.",
                        stage="validation",
                        field="body",
                        file=rel,
                        details={
                            "protected_blocks": [n for n, _ in head_blocks],
                            "submitted_blocks": [n for n, _ in body_blocks],
                        },
                    )

        validation = _validate_candidate_page(settings, rel, existing_text)
        content_sha = _sha256_text(existing_text)
        protected_blocks = [name for name, _ in body_blocks]
        detail = {
            "page_id": canonical_page_id,
            "page_type": str(parsed.frontmatter.get("type", "")).lower() or None,
            "title": parsed.frontmatter.get("title"),
            "frontmatter": parsed.frontmatter,
        }
        response = _base_response(
            settings,
            manager,
            canonical_page_id=canonical_page_id,
            detail=detail,
            rel_path=rel,
            updated_path=updated_path,
            body=parsed.body,
            changed=False,
            content_sha256=content_sha,
            validation=validation,
            protected_blocks=protected_blocks,
        )
        warnings: list[str] = response["warnings"]
        dirty = _git_dirty(settings)
        if not _paths_intersect([updated_path], dirty):
            main_branch = resolve_main_branch(settings)
            branch = _current_branch(settings)
            if branch != main_branch:
                raise WikiEditMergeRequiredError(
                    f"Current branch {branch!r} is not the main branch "
                    f"{main_branch!r}. Wiki edits must be merged into the main "
                    "branch via pull request before publishing; after merging, "
                    "publish the merged revision from the main branch "
                    "(POST /api/wiki/page/sync, POST /api/sync/run or CLI "
                    "sync --revision HEAD).",
                    stage="git",
                    details={"branch": branch, "main_branch": main_branch},
                )
            head = _head_revision(settings)
            warnings.append(
                "No uncommitted changes were found for this Wiki page; "
                "publishing the merged revision from the main branch."
            )
            response["changed"] = False
            response["commit"] = {
                "committed": False,
                "revision": head,
                "paths": [updated_path],
                "skipped_reason": "already_merged",
            }
            try:
                sync_result = manager.sync(revision=head)
            except BackendError as exc:
                warnings.append(
                    "Sync failed; the previous active index was preserved: "
                    + redact_secrets(exc.message, settings)
                )
                raise _attach_save_details(
                    exc,
                    {
                        "saved": False,
                        "page_id": canonical_page_id,
                        "updated_path": updated_path,
                        "page_path": rel,
                        "content_sha256": content_sha,
                        "commit": response["commit"],
                        "warnings": list(warnings),
                    },
                ) from exc
            sync_dict = dict(sync_result.sync or {})
            active = dict(sync_result.active_index or {})
            response["sync"] = sync_dict
            if (
                sync_dict.get("status") == "succeeded"
                and active.get("wiki_revision") == head
            ):
                response["published"] = True
                response["status"] = "published"
            else:
                warnings.append(
                    "Sync finished without switching the active index to the "
                    "merged revision."
                )
            _refresh_active_fields(settings, manager, response)
            response["warnings"] = warnings
            return response
        response["changed"] = True
        saved_context = {
            "saved": True,
            "page_id": canonical_page_id,
            "updated_path": updated_path,
            "page_path": rel,
            "content_sha256": content_sha,
        }
        try:
            outcome = _commit_to_edit_branch_locked(
                settings,
                page_id=canonical_page_id,
                page_rel=updated_path,
                page_rel_path=rel,
                updated_path=updated_path,
                content_sha256=content_sha,
                commit_message=commit_message,
                default_commit_message=f"Update wiki page {canonical_page_id}",
                preexisting_dirty=set(),
                warnings=warnings,
                saved_context=saved_context,
                allow_existing_dirty_page=True,
            )
        except BackendError as exc:
            raise _attach_save_details(
                exc,
                {
                    **saved_context,
                    "warnings": list(warnings),
                    "working_tree_revision": _head_revision(settings),
                },
            ) from exc
        response["commit"] = outcome.get("commit")
        response["sync"] = outcome.get("sync")
        response["status"] = outcome.get("status") or "saved"
        response["published"] = bool(outcome.get("published"))
        response["branch"] = outcome.get("branch")
        response["pull_request_required"] = bool(
            outcome.get("pull_request_required")
        )
        _refresh_active_fields(settings, manager, response)
        response["warnings"] = warnings
        return response
