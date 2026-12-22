"""后端、API 与 CLI 共享的类型化错误层级。"""

from __future__ import annotations

import re
from typing import Any


class BackendError(Exception):
    """携带稳定错误码、阶段（stage）和可选来源位置的基类错误。"""

    code = "BACKEND_ERROR"
    http_status = 500

    def __init__(
        self,
        message: str,
        *,
        stage: str | None = None,
        file: str | None = None,
        field: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.stage = stage
        self.file = file
        self.field = field
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "detail": self.message,
            "error_code": self.code,
            "stage": self.stage,
        }
        if self.file:
            payload["file"] = self.file
        if self.field:
            payload["field"] = self.field
        if self.details:
            payload["details"] = self.details
        return payload


class ConfigurationError(BackendError):
    code = "CONFIGURATION_ERROR"
    http_status = 503


class ValidationFailure(BackendError):
    code = "VALIDATION_FAILED"
    http_status = 422


class AllowlistError(BackendError):
    code = "URL_NOT_ALLOWED"
    http_status = 403


class DownloadFailure(BackendError):
    code = "DOWNLOAD_FAILED"
    http_status = 502


class ParseFailure(BackendError):
    code = "PARSE_FAILED"
    http_status = 422


class ImportFailure(BackendError):
    code = "IMPORT_FAILED"
    http_status = 422


class WikiValidationError(ValidationFailure):
    code = "WIKI_VALIDATION_FAILED"

    def __init__(self, issues: list[Any], message: str | None = None) -> None:
        self.issues = list(issues)
        text = message or format_validation_report(self.issues)
        super().__init__(text, stage="validation", details={"issues": [i.to_dict() if hasattr(i, "to_dict") else i for i in self.issues]})

    def issue_dicts(self) -> list[dict[str, Any]]:
        return [i.to_dict() if hasattr(i, "to_dict") else dict(i) for i in self.issues]


class CompileFailure(BackendError):
    code = "COMPILE_FAILED"
    http_status = 422


class ProjectionFailure(BackendError):
    code = "PROJECTION_FAILED"
    http_status = 500


class IncompatibleIndexError(ProjectionFailure):
    code = "INCOMPATIBLE_INDEX"


class SyncFailure(BackendError):
    code = "SYNC_FAILED"
    http_status = 500


class WikiEditMergeRequiredError(SyncFailure):
    code = "WIKI_EDIT_MERGE_REQUIRED"
    http_status = 409


class NotFoundError(BackendError):
    code = "NOT_FOUND"
    http_status = 404


class NoActiveIndexError(NotFoundError):
    code = "NO_ACTIVE_INDEX"


def format_validation_report(issues: list[Any]) -> str:
    lines = []
    for issue in issues:
        if hasattr(issue, "to_dict"):
            data = issue.to_dict()
        else:
            data = dict(issue)
        where = data.get("file") or "<wiki>"
        line = data.get("line")
        if line:
            where = f"{where}:{line}"
        field = data.get("field")
        if field:
            where = f"{where} [{field}]"
        lines.append(f"{where}: {data.get('message') or data.get('msg')}")
    return "\n".join(lines) if lines else "Wiki 校验失败"


_PATH_RE = re.compile(r'(?:[A-Za-z]:[\\/]|/)[^\s,;，。；\'"]+')


def safe_error_message(message):
    text = message.strip() if isinstance(message, str) else str(message)
    text = _PATH_RE.sub('[已隐藏路径]', text)
    return text[:500] or '候选抽取失败'
