"""安全地原地编辑 Wiki Markdown 页面，并执行定向提交/同步。

``data/wiki/`` 下的 Wiki 目录树是 Git 中的事实来源。通过 API 进行的编辑：

* 只作用于活动已发布快照中存在的页面（由调用方针对 ``LocalBackend`` 解析）；
  任意文件系统路径和目录穿越标识符都会被拒绝；
* 只替换现有页面的 Markdown *正文*。原始 YAML frontmatter 块逐字节保留，
  因此页面元数据以及 ``claims`` / ``provisions`` frontmatter 保持不变；
* 原样保留编译器拥有的 ``<!-- okw:generated:* -->`` 块。只有生成块之外
  由人工维护的文本（例如 ``## 备注``）可以编辑，与编译器的合并约定一致；
* 在写入任何内容之前，先使用 :func:`backend.wiki.validate_wiki`（与编译器
  和投影使用相同的校验器）进行校验；
* 在文件锁下原子写入，因此并发编辑不会产生撕裂的页面。

保存、提交和发布是三个独立的可观察步骤：普通保存只把修改留在工作区；
``sync=True``（或之后调用 :func:`publish_saved_wiki_page`）会提交被编辑的
页面路径。检测到 Git 远端时，Wiki 编辑绝不直接提交到主分支：当工作区位于
主分支（或游离 HEAD）时，API 会自动创建并切换到 ``wiki-edit/...`` 分支；
编辑分支必须通过 Git Pull Request 审查并合并到可信主分支。未检测到 Git
远端时，位于主分支的编辑会直接提交到主分支，并在 ``auto_sync`` 开启时同步
发布活动索引。只有已经合并到主分支的修订版本，才能通过
:class:`backend.sync.SyncManager` 发布到活动索引。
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
    # 按长度降序处理，使子串脱敏结果确定。
    return sorted(set(values), key=len, reverse=True)


def redact_secrets(text: str, settings: Settings) -> str:
    """从 ``text`` 中移除已配置的凭据和 URL 密码。"""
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
    """规范化用户提供的提交消息，使其可安全用于 ``git commit -m``。

    换行符和控制字符会折叠为单个空格，文本长度会被限制，
    已配置的密钥会被脱敏，从而不会进入 Git 历史或 API 响应。
    """
    if raw is None:
        message = default
    elif not isinstance(raw, str):
        raise ValidationFailure(
            "字段 'commit_message' 必须是字符串。",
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
    """解析 ``okw:generated`` 块，返回有序的 (name, text) 对。

    任何不成对、嵌套、不匹配或重复的标记都会作为问题报告，
    以便拒绝格式错误的生成标记。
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
                    f"生成块 {stack[-1][0]!r} 在 {name!r} 之前嵌套或未闭合"
                )
            stack.append((name, match.start()))
        else:
            if not stack:
                issues.append(f"意外的生成块结束标记：{name!r}")
                continue
            start_name, start_pos = stack.pop()
            if start_name != name:
                issues.append(
                    f"生成块标记不匹配：开始 {start_name!r}，结束 {name!r}"
                )
                continue
            if name in seen:
                issues.append(f"重复的生成块 {name!r}")
            seen.add(name)
            blocks.append((name, text[start_pos : match.end()]))
    for name, _pos in stack:
        issues.append(f"未终止的生成块 {name!r}")
    return blocks, issues


def _validate_body_input(
    body: Any,
    *,
    existing_body: str,
    rel_path: str,
) -> str:
    if not isinstance(body, str):
        raise ValidationFailure(
            "字段 'body' 必须是包含 Markdown 页面正文的字符串。",
            stage="validation",
            field="body",
        )
    text = _normalize_newlines(body)
    if "\x00" in text:
        raise ValidationFailure(
            "字段 'body' 不能包含 NUL 字节。",
            stage="validation",
            field="body",
        )
    if len(text.encode("utf-8")) > MAX_EDIT_BODY_BYTES:
        raise ValidationFailure(
            f"字段 'body' 超过最大大小 {MAX_EDIT_BODY_BYTES} 字节。",
            stage="validation",
            field="body",
            details={"max_body_bytes": MAX_EDIT_BODY_BYTES},
        )
    if not text.strip():
        raise ValidationFailure(
            "字段 'body' 不能为空。",
            stage="validation",
            field="body",
        )

    # frontmatter 通过此 API 只读。拒绝试图将完整 YAML frontmatter 块
    # 夹带进页面正文的请求。
    raw_lines = text.split("\n")
    first_non_empty = next(
        (line for line in raw_lines if line.strip() != ""), ""
    )
    if first_non_empty.strip() == "---":
        later = any(line.strip() == "---" for line in raw_lines[raw_lines.index(first_non_empty) + 1 :])
        if later:
            raise ValidationFailure(
                "字段 'body' 只能包含 Markdown 正文，不能包含 YAML"
                "frontmatter；现有页面的 frontmatter 会原样保留。",
                stage="validation",
                field="body",
                file=rel_path,
            )

    clean_body = text.strip("\n")
    if not clean_body.strip():
        raise ValidationFailure(
            "字段 'body' 不能为空。",
            stage="validation",
            field="body",
        )

    old_blocks, old_issues = parse_generated_blocks_strict(existing_body)
    if old_issues:
        raise ValidationFailure(
            "现有页面包含格式错误的生成块标记，"
            "无法安全编辑：" + "; ".join(old_issues),
            stage="validation",
            file=rel_path,
        )
    new_blocks, new_issues = parse_generated_blocks_strict(clean_body)
    if new_issues:
        raise ValidationFailure(
            "正文中的 okw:generated 块标记格式错误："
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
            "编译器生成的 okw:generated 块通过编辑 API 只读；"
            "只能修改生成块之外的文本（例如 "
            "## 备注）。",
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
            "现有页面缺少闭合的 frontmatter 分隔符。",
            stage="validation",
            file=rel_path,
        )
    return "\n".join(lines[: end_index + 1])


def _safe_wiki_relative_path(path_value: Any) -> str:
    text = str(path_value or "").replace("\\", "/")
    if not text or "\x00" in text:
        raise ValidationFailure(
            "来自活动快照的 Wiki 页面路径无效。",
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
            f"拒绝不安全的 Wiki 页面路径 {path_value!r}。",
            stage="wiki",
        )
    return pure.as_posix()


def _resolve_target_path(
    settings: Settings, rel_path: str, *, page_id: str
) -> tuple[Path, str]:
    """返回（wiki 目录内的绝对目标路径，仓库相对更新路径）。"""
    rel = _safe_wiki_relative_path(rel_path)
    wiki_root = settings.wiki_path.resolve()
    target = (wiki_root / Path(*PurePosixPath(rel).parts)).resolve()
    try:
        target.relative_to(wiki_root)
    except ValueError as exc:
        raise ValidationFailure(
            f"Wiki 页面路径 {rel_path!r} 超出 Wiki 目录。",
            stage="wiki",
            field="page_id",
        ) from exc
    if not target.is_file():
        raise NotFoundError(
            f"Wiki 页面 {page_id!r} 存在于活动索引中，但"
            f"在工作区中未找到其 Markdown 文件 {rel!r}。",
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
                f"Wiki 页面文件 {rel!r} 位于 Git 仓库之外。",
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


def _has_git_remote(settings: Settings) -> bool:
    """返回仓库是否配置了任意 Git 远端。"""
    try:
        repo = git_repo_root(settings)
    except BackendError:
        return False
    proc = run_git(repo, "remote")
    if proc.returncode != 0:
        return False
    return bool((proc.stdout or b"").decode("utf-8", errors="replace").strip())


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
    """返回可提交的编辑分支；必要时创建并切换到该分支。

    配置了 Git 远端时，Wiki 编辑绝不直接提交到主分支：人工 Wiki 编辑必须
    经过 Git Pull Request，只有合并后的修订版本才能发布。未检测到 Git 远端
    时，位于主分支的编辑允许直接提交到主分支，发布校验仍然只接受已合并到
    主分支的修订版本。
    """
    main_branch = resolve_main_branch(settings)
    current = _current_branch(settings)
    if current and current != main_branch:
        return current
    if current == main_branch and not _has_git_remote(settings):
        return main_branch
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
            f"无法创建 Wiki 编辑分支 {name!r}：{stderr}", stage="git"
        )
    warnings.append(
        f"当前位于主分支 {main_branch!r}；已自动创建并切换到编辑分支 {name!r}。"
        "修改只会提交到该分支，需通过 Pull Request 合并到主分支后才能发布。"
    )
    return name


def _commit_to_edit_branch_locked(
    settings: Settings,
    manager: SyncManager,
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
    """仅将被编辑的页面路径提交到当前分支（编辑分支或主分支）。

    配置了 Git 远端时，编辑分支必须先在 Pull Request 中审查并合并到主分支，
    之后才能将合并后的修订版本同步到活动索引。未检测到 Git 远端且位于主
    分支时，提交直接落在主分支，并在 ``auto_sync`` 开启时同步发布活动索引。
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
            "不是 Git 仓库：页面已保存到本地，但无法"
            "提交或发布。"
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
                "由于已存在的未提交编辑涉及被编辑的页面，"
                "已跳过自动提交/自动同步：" + ", ".join(conflicts)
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
            "auto_commit 已禁用：已保存的页面未提交或发布。"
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
            "无法解析主分支；没有分支/PR 流程时拒绝提交 Wiki 编辑："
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
                "由于已存在的编辑涉及被编辑的页面，"
                "已跳过自动提交：" + ", ".join(str(c) for c in conflicts)
            )
            return outcome
        warnings.append("被编辑的页面没有记录任何 Git 变更。")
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
    if branch == main_branch:
        warnings.append(
            f"未检测到 Git 远端：修改已直接提交到主分支 {main_branch!r}"
            f"（revision {revision}）。"
        )
        if not settings.auto_sync:
            warnings.append("auto_sync 已禁用：页面已提交到主分支但未发布。")
            return outcome
        try:
            sync_result = manager.sync(revision=revision)
        except BackendError as exc:
            warnings.append(
                "同步失败；已保留之前的活动索引："
                + redact_secrets(exc.message, settings)
            )
            raise _attach_save_details(
                exc,
                {
                    **saved_context,
                    "commit": outcome["commit"],
                    "warnings": list(warnings),
                },
            ) from exc
        sync_dict = dict(sync_result.sync or {})
        outcome["sync"] = sync_dict
        active = dict(sync_result.active_index or {})
        if (
            sync_dict.get("status") == "succeeded"
            and active.get("wiki_revision") == revision
        ):
            outcome["published"] = True
            outcome["status"] = "published"
        else:
            warnings.append(
                "同步完成，但活动索引未切换到新的主分支修订版本。"
            )
        return outcome
    if _has_git_remote(settings):
        outcome["pull_request_required"] = True
        warnings.append(
            f"修改已提交到编辑分支 {branch!r}（revision {revision}），尚未发布。"
            f"请通过 Pull Request 将该分支合并到主分支 {main_branch!r}，"
            "合并后再从主分支同步/发布（POST /api/sync/run 或 CLI sync --revision HEAD）。"
        )
    else:
        warnings.append(
            f"当前位于非主分支 {branch!r}（revision {revision}），尚未发布。"
            f"请先将该分支合并到主分支 {main_branch!r}，合并后再从主分支同步/发布"
            "（POST /api/sync/run 或 CLI sync --revision HEAD）。"
        )
    return outcome


def commit_paths_safe(
    settings: Settings,
    paths: list[str],
    message: str,
    *,
    preexisting_dirty: set[str] | None = None,
) -> dict[str, Any]:
    """现有定向提交辅助函数的薄封装。"""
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
                "只有 okw:generated 块之外的 Markdown 正文文本（例如 "
                "## 备注）可编辑；frontmatter、断言和"
                "生成块均原样保留。"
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
    """对活动快照中的单个 Wiki 页面应用正文编辑（与 HTTP 无关）。"""
    rel = _safe_wiki_relative_path(rel_path)
    if wikilink_target(rel) != canonical_page_id:
        raise ValidationFailure(
            f"活动快照页面 id {canonical_page_id!r} 与其"
            f"记录的路径 {rel!r} 不匹配。",
            stage="wiki",
            field="page_id",
        )
    if expected_sha256 is not None:
        if not isinstance(expected_sha256, str) or not re.fullmatch(
            r"[0-9a-fA-F]{64}", expected_sha256.strip()
        ):
            raise ValidationFailure(
                "字段 'expected_sha256' 必须是 64 位十六进制摘要。",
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
                f"无法读取 Wiki 页面文件 {rel!r}：{exc}",
                stage="wiki",
                file=rel,
            ) from exc
        try:
            parsed_existing = parse_markdown_text(existing_text, rel)
        except FrontmatterParseError as exc:
            raise ValidationFailure(
                f"现有工作区中的 Wiki 页面 {rel!r} 的 YAML "
                f"frontmatter 无效，无法安全编辑：{exc}",
                stage="validation",
                file=rel,
            ) from exc

        existing_sha = _sha256_text(existing_text)
        if expected_sha256 is not None and expected_sha256 != existing_sha:
            conflict = ValidationFailure(
                "自读取以来 Wiki 页面已发生变化（expected_sha256 "
                "与当前工作区内容不匹配）。",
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
                    "字段 'frontmatter' 如果提供，必须是 JSON 对象。",
                    stage="validation",
                    field="frontmatter",
                )
            if _fingerprint(frontmatter_input) != _fingerprint(parsed_existing.frontmatter):
                raise ValidationFailure(
                    "通过编辑 API，frontmatter 为只读；元数据、"
                    "断言和条款只能由编译器修改，"
                    "或直接编辑 Markdown 文件。",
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
        except FrontmatterParseError as exc:  # pragma: no cover - 防御性检查
            raise ValidationFailure(
                f"编辑后的页面将具有无效的 frontmatter：{exc}",
                stage="validation",
                field="body",
                file=rel,
            ) from exc
        if _fingerprint(parsed_new.frontmatter) != _fingerprint(
            parsed_existing.frontmatter
        ):  # pragma: no cover - 防御性检查
            raise ValidationFailure(
                "编辑后的页面会改变应保留的 frontmatter；已中止。",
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
            warnings.append("Wiki 页面未发生任何变化。")

        if not sync_requested:
            if changed:
                warnings.append(
                    "已保存到工作区，但尚未提交或发布。"
                    "请提交并同步（或调用 POST /api/wiki/page/sync）以"
                    "更新活动索引。"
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
                manager,
                page_id=canonical_page_id,
                page_rel=updated_path,
                page_rel_path=rel,
                updated_path=updated_path,
                content_sha256=content_sha,
                commit_message=commit_message,
                default_commit_message=f"更新 Wiki 页面 {canonical_page_id}",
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
    """校验、提交并同步已保存到工作区的页面编辑。"""
    rel = _safe_wiki_relative_path(rel_path)
    if wikilink_target(rel) != canonical_page_id:
        raise ValidationFailure(
            f"活动快照页面 id {canonical_page_id!r} 与其"
            f"记录的路径 {rel!r} 不匹配。",
            stage="wiki",
            field="page_id",
        )
    with _lock(settings):
        target, updated_path = _resolve_target_path(
            settings, rel, page_id=page_id
        )
        if not is_git_repo(settings):
            raise SyncFailure(
                "不是 Git 仓库：已保存的 Wiki 页面编辑无法"
                "提交或发布。",
                stage="git",
            )
        try:
            existing_text = _normalize_newlines(target.read_text(encoding="utf-8"))
        except (OSError, UnicodeError) as exc:
            raise BackendError(
                f"无法读取 Wiki 页面文件 {rel!r}：{exc}",
                stage="wiki",
                file=rel,
            ) from exc
        try:
            parsed = parse_markdown_text(existing_text, rel)
        except FrontmatterParseError as exc:
            raise ValidationFailure(
                f"Wiki 页面 {rel!r} 的 YAML frontmatter 无效：{exc}",
                stage="validation",
                file=rel,
            ) from exc
        if not parsed.body.strip():
            raise ValidationFailure(
                "Wiki 页面正文不能为空。",
                stage="validation",
                field="body",
                file=rel,
            )
        body_blocks, body_issues = parse_generated_blocks_strict(
            _normalize_newlines(parsed.body)
        )
        if body_issues:
            raise ValidationFailure(
                "页面正文中的 okw:generated 块标记格式错误："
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
                        "frontmatter/断言与已提交页面不一致；"
                        "不允许通过页面同步端点"
                        "修改 frontmatter。",
                        stage="validation",
                        field="frontmatter",
                        file=rel,
                    )
                head_blocks, _ = parse_generated_blocks_strict(
                    _normalize_newlines(parsed_head.body)
                )
                if head_blocks != body_blocks:
                    raise ValidationFailure(
                        "编译器生成的 okw:generated 块与"
                        "已提交页面不一致，无法通过"
                        "编辑 API 修改。",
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
                    f"当前分支 {branch!r} 不是主分支 "
                    f"{main_branch!r}。Wiki 编辑必须在发布前合并到主分支"
                    "（配置了 Git 远端时通过 Pull Request）；合并后，"
                    "请从主分支发布合并后的修订版本"
                    "（POST /api/wiki/page/sync、POST /api/sync/run 或 CLI "
                    "sync --revision HEAD）。",
                    stage="git",
                    details={"branch": branch, "main_branch": main_branch},
                )
            head = _head_revision(settings)
            warnings.append(
                "未发现此 Wiki 页面的未提交变更；"
                "将从主分支发布合并后的修订版本。"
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
                    "同步失败；已保留之前的活动索引："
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
                    "同步完成，但活动索引未切换到"
                    "合并后的修订版本。"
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
                manager,
                page_id=canonical_page_id,
                page_rel=updated_path,
                page_rel_path=rel,
                updated_path=updated_path,
                content_sha256=content_sha,
                commit_message=commit_message,
                default_commit_message=f"更新 Wiki 页面 {canonical_page_id}",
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
