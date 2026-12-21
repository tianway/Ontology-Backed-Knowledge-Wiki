"""稳定标识符辅助函数。

重复导入与重新编译时，相同输入必须产生相同的标识符。所有 ID 都是规范化内容或
稳定元数据的确定性函数；持久化实体不使用随机 UUID。
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path

_WS_RE = re.compile(r"\s+")
_SLUG_RE = re.compile(r"[^a-z0-9]+")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def normalize_whitespace(text: str) -> str:
    return _WS_RE.sub(" ", text or "").strip()


def normalize_key(text: str) -> str:
    """规范化标题/编号以生成稳定键（大小写/全半角折叠）。"""
    normalized = unicodedata.normalize("NFKC", text or "")
    return normalize_whitespace(normalized).lower()


def normalize_text(text: str) -> str:
    """在不改变措辞的前提下规范化换行符与空白。

    保留全角标点；仅规范化 CRLF/CR 与过量的空行，
    从而避免静默改写原始法律文本。
    """
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")
    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + ("\n" if text.strip() else "")


def slugify(text: str, *, fallback_prefix: str = "item", max_length: int = 48) -> str:
    normalized = unicodedata.normalize("NFKC", text or "").lower()
    ascii_text = (
        normalized.replace("ā", "a")
        .replace("á", "a")
        .replace("ǎ", "a")
        .replace("à", "a")
        .replace("é", "e")
        .replace("è", "e")
        .replace("ī", "i")
        .replace("í", "i")
        .replace("ǐ", "i")
        .replace("ì", "i")
        .replace("ō", "o")
        .replace("ó", "o")
        .replace("ǒ", "o")
        .replace("ò", "o")
        .replace("ū", "u")
        .replace("ú", "u")
        .replace("ǔ", "u")
        .replace("ù", "u")
        .replace("ü", "v")
    )
    slug = _SLUG_RE.sub("-", ascii_text).strip("-")
    if slug:
        return slug[:max_length].strip("-") or f"{fallback_prefix}-{sha256_text(text)[:8]}"
    # 非 ASCII 标题（如中文概念）：使用确定性哈希后缀。
    return f"{fallback_prefix}-{sha256_text(normalize_key(text))[:10]}"


def stable_source_id(sha256_hex: str) -> str:
    return f"src_{sha256_hex[:12]}"


def stable_jurisdiction_id(code: str) -> str:
    return f"jur_{slugify(code, fallback_prefix='jurisdiction')}"


def stable_regulation_id(
    title: str,
    *,
    jurisdiction: str = "",
    effective_from: str | None = None,
    publication_date: str | None = None,
) -> str:
    key = "|".join(
        [
            "regulation",
            normalize_key(title),
            normalize_key(jurisdiction),
            str(effective_from or ""),
            str(publication_date or ""),
        ]
    )
    return f"reg_{sha256_text(key)[:12]}"


def stable_provision_id(regulation_id: str, provision_number: str) -> str:
    key = f"provision|{regulation_id}|{normalize_key(provision_number)}"
    return f"prov_{sha256_text(key)[:12]}"


def stable_concept_id(title: str) -> str:
    return f"concept_{sha256_text('concept|' + normalize_key(title))[:12]}"


def stable_procedure_id(title: str) -> str:
    return f"procedure_{sha256_text('procedure|' + normalize_key(title))[:12]}"


def stable_scenario_id(title: str) -> str:
    return f"scenario_{sha256_text('scenario|' + normalize_key(title))[:12]}"


def stable_claim_id(
    statement: str,
    source_id: str,
    *,
    provision_number: str | None = None,
    location_key: str | None = None,
) -> str:
    key = "|".join(
        [
            "claim",
            normalize_key(statement),
            source_id,
            normalize_key(provision_number or ""),
            location_key or "",
        ]
    )
    return f"clm_{sha256_text(key)[:12]}"


def stable_chunk_id(source_id: str, location_key: str, text: str) -> str:
    key = f"{source_id}|{location_key}|{normalize_key(text)}"
    return f"chk_{sha256_text(key)[:12]}"


def stable_wiki_chunk_id(page_id: str, location_key: str, text: str) -> str:
    key = f"{page_id}|{location_key}|{normalize_key(text)}"
    return f"wchk_{sha256_text(key)[:12]}"


def normalize_provision_number(number: str | None) -> str:
    if not number:
        return ""
    text = unicodedata.normalize("NFKC", str(number)).strip().lower()
    text = re.sub(r"[\s\u3000]+", "", text)
    # 规范化常见英文缩写与标点。
    text = text.replace("article", "article").replace(".", "")
    return text


def page_slug_from_id(page_id: str) -> str:
    return page_id.rsplit("/", 1)[-1]
