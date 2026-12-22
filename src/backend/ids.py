"""共享的文本规范化与稳定标识辅助函数。"""

from __future__ import annotations

import hashlib
import re

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200d\ufeff]")
_SPACE_RUN_RE = re.compile(r"[ \t\u00a0\u3000]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    """规范化换行与空白，同时保留原始措辞和标点。"""
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _ZERO_WIDTH_RE.sub("", text)
    lines = [_SPACE_RUN_RE.sub(" ", line).strip() for line in text.split("\n")]
    normalized = "\n".join(lines)
    normalized = _MULTI_NEWLINE_RE.sub("\n\n", normalized)
    return normalized.strip()


def stable_chunk_id(source_id: str, location_key: str, text: str) -> str:
    """根据来源、位置与文本生成稳定的分块标识。"""
    payload = f"{source_id}\x1f{location_key}\x1f{text}".encode("utf-8")
    return "chk_" + hashlib.sha256(payload).hexdigest()[:12]
