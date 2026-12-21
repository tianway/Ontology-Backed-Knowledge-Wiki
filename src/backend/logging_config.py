"""带密钥脱敏的结构化日志。

日志以单行 JSON 对象输出（包含 timestamp、level、logger、event
和结构化字段）。任何名称看似凭据的字段都会被脱敏，看似 Bearer 令牌/API 密钥的
值在序列化前会被掩码。配置对象从不直接被记录。
"""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import datetime, timezone
from typing import Any, TextIO

from .config import Settings

_SECRET_KEY_RE = re.compile(r"(?i)(api[_-]?key|token|secret|password|authorization|credential)")
_SECRET_VALUE_RE = re.compile(
    r"(?i)(bearer\s+[A-Za-z0-9._\-]{8,}|sk-[A-Za-z0-9_\-]{8,}|api[_-]?key\s*[=:]\s*\S+)"
)
_STANDARD_RECORD_ATTRS = {
    "name",
    "msg",
    "args",
    "levelname",
    "levelno",
    "pathname",
    "filename",
    "module",
    "exc_info",
    "exc_text",
    "stack_info",
    "lineno",
    "funcName",
    "created",
    "msecs",
    "relativeCreated",
    "thread",
    "threadName",
    "processName",
    "process",
    "message",
    "asctime",
    "taskName",
}


def redact_value(key: str, value: Any) -> Any:
    if _SECRET_KEY_RE.search(str(key)):
        return "***" if value not in (None, "") else value
    if isinstance(value, str):
        return _SECRET_VALUE_RE.sub("***", value)
    if isinstance(value, dict):
        return {k: redact_value(str(k), v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_value(key, item) for item in value]
    return value


class JsonFormatter(logging.Formatter):
    def __init__(self, *, service: str = "okw-backend") -> None:
        super().__init__()
        self.service = service

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "service": self.service,
            "event": _SECRET_VALUE_RE.sub("***", record.getMessage()),
        }
        fields: dict[str, Any] = {}
        for key, value in record.__dict__.items():
            if key in _STANDARD_RECORD_ATTRS or key.startswith("_"):
                continue
            fields[key] = redact_value(key, value)
        if fields:
            payload["fields"] = fields
        if record.exc_info:
            payload["exception"] = _SECRET_VALUE_RE.sub(
                "***", self.formatException(record.exc_info)
            )
        return json.dumps(payload, ensure_ascii=False, default=str)


class TextFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        message = _SECRET_VALUE_RE.sub("***", record.getMessage())
        fields: dict[str, Any] = {}
        for key, value in record.__dict__.items():
            if key in _STANDARD_RECORD_ATTRS or key.startswith("_"):
                continue
            fields[key] = redact_value(key, value)
        suffix = f" {json.dumps(fields, ensure_ascii=False, default=str)}" if fields else ""
        return f"{datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat()} {record.levelname} {record.name}: {message}{suffix}"


def setup_logging(
    settings: Settings | None = None,
    *,
    level: str | None = None,
    json_output: bool | None = None,
    stream: TextIO | None = None,
) -> logging.Logger:
    """配置 ``backend`` logger（幂等）并返回。"""
    level_name = (level or (settings.log_level if settings else "INFO") or "INFO").upper()
    use_json = json_output if json_output is not None else (settings.log_json if settings else True)
    formatter: logging.Formatter = JsonFormatter() if use_json else TextFormatter()

    logger = logging.getLogger("backend")
    logger.setLevel(getattr(logging, level_name, logging.INFO))
    logger.propagate = False
    # 移除此前由本辅助函数安装的处理器。
    for handler in list(logger.handlers):
        if getattr(handler, "_okw_handler", False):
            logger.removeHandler(handler)
    handler = logging.StreamHandler(stream or sys.stderr)
    handler.setFormatter(formatter)
    handler._okw_handler = True  # type: ignore[attr-defined]
    logger.addHandler(handler)

    if settings and settings.log_file:
        log_path = settings.log_file
        if not log_path.is_absolute():
            log_path = settings.data_path / log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        file_handler._okw_handler = True  # type: ignore[attr-defined]
        logger.addHandler(file_handler)
    return logger


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name if name.startswith("backend") else f"backend.{name}")


def log_event(logger: logging.Logger, level: int, event: str, **fields: Any) -> None:
    safe_fields = {key: redact_value(key, value) for key, value in fields.items()}
    logger.log(level, event, extra=safe_fields)
