"""从 Wiki 重建图（LadybugDB）与向量（LanceDB）投影。

Wiki Markdown（加上原始来源分块）是事实来源。两种投影都是派生数据：

* 图投影只包含本体实体类型（``ENTITY_TYPES``）和本体允许的关系
  （``RELATION_SPECS``）；每条记录都归属于某个 Wiki ``page_id``，
  因此按页面删除/替换是精确的；
* 向量投影使用配置的嵌入器（``local_hash`` 确定性回退或
  OpenAI 兼容的嵌入端点）嵌入编译后的 Wiki 页面/分块和原始来源分块；
* 全量重建会生成全新的索引目录；增量更新对比页面记录和来源分块，
  只替换已过期的记录。

索引目录布局（``data/indexes/versions/<index_version>/``）::

    graph.lbug        LadybugDB 数据库
    vectors/          LanceDB 目录（wiki_pages, wiki_chunks, source_chunks）
    pages.json        编译后的 Wiki 页面记录快照
    sources.json      来源元数据 + 提取文本快照
    meta.json         索引元数据 / 修订版本跟踪
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from . import COMPILER_VERSION, ONTOLOGY_VERSION, WIKI_SCHEMA_VERSION
from .embeddings import Embedder, build_embedder
from .errors import ProjectionFailure, WikiValidationError
from .graph_store import GraphStore
from .ids import (
    normalize_key,
    normalize_provision_number,
    normalize_whitespace,
    sha256_bytes,
    sha256_file,
    sha256_text,
    stable_concept_id,
    stable_jurisdiction_id,
    stable_procedure_id,
    stable_regulation_id,
    stable_source_id,
    stable_wiki_chunk_id,
)
from .ontology import (
    ENTITY_TYPES,
    JURISDICTION_NAMES,
    RELATION_SPECS,
    normalize_jurisdiction,
    normalize_relation_name,
    normalize_validity_status,
)
from .vector_store import VectorStore
from .wiki import (
    _cached_source_index,
    _canonical_provision_number,
    has_substantive_authored_text,
    load_wiki_pages,
    split_generated_spans,
)

_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def _sha(value: Any) -> str:
    return sha256_text(_canonical(value))


def _truncate(text: str, limit: int = 160) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def make_index_version(wiki_revision: str | None = None) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    rev = re.sub(r"[^A-Za-z0-9]", "", wiki_revision or "")[:7] or "local"
    return f"idx-{stamp}-{rev}"


def _canonical_page_id(value: Any) -> str:
    """将 Wiki 页面 id/路径规范化为快照形式（不含 ``.md``）。"""
    text = str(value or "").strip().replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    if text.endswith(".md"):
        text = text[:-3]
    return text


def _staging_dir(target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    return target.parent / f".{target.name}.staging-{os.getpid()}-{uuid4().hex[:8]}"


def _replace_retry(src: Path, dst: Path, *, attempts: int = 100) -> None:
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt + 1 >= attempts:
                raise
            time.sleep(0.02)


def _publish_staging(stage: Path, target: Path) -> None:
    """将完整构建好的暂存目录替换进 ``target``，其原子程度足以
    保证失败的构建绝不会替换先前的完整索引。"""
    if not target.exists():
        _replace_retry(stage, target)
        return
    backup = target.parent / f".{target.name}.backup-{os.getpid()}-{uuid4().hex[:8]}"
    _replace_retry(target, backup)
    try:
        _replace_retry(stage, target)
    except BaseException:
        try:
            if not target.exists():
                _replace_retry(backup, target)
        except Exception:
            pass
        raise
    shutil.rmtree(backup, ignore_errors=True)


# ---------------------------------------------------------------------------
# 语料加载
# ---------------------------------------------------------------------------


@dataclass
class Corpus:
    pages: dict[str, dict[str, Any]]
    manifest: dict[str, Any]
    source_docs: list[dict[str, Any]]
    source_meta_by_id: dict[str, dict[str, Any]]
    source_chunks: dict[str, list[dict[str, Any]]]


def _load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _snapshot_failure(sid: str, message: str) -> ProjectionFailure:
    return ProjectionFailure(
        f"来源 {sid!r} 的快照未通过完整性校验：{message}",
        stage="projection",
        details={"source_id": sid, "reason": message},
    )


_WS_TOKEN_RE = re.compile(r"\s+|\S")
_WS_ONLY_RE = re.compile(r"\s+")


def _normalized_text_with_offsets(text: str) -> tuple[str, list[tuple[int, int]]]:
    """像 ``normalize_whitespace`` 一样折叠空白，并将偏移映射回原文。

    仅用于不带显式字符偏移的旧版分块；
    每个规范化字符都记录原始的 ``(start, end)`` 区间。
    """
    chars: list[str] = []
    spans: list[tuple[int, int]] = []
    pending_ws: tuple[int, int] | None = None
    for match in _WS_TOKEN_RE.finditer(text or ""):
        token = match.group(0)
        if _WS_ONLY_RE.fullmatch(token):
            pending_ws = (match.start(), match.end())
            continue
        if pending_ws is not None and chars:
            chars.append(" ")
            spans.append(pending_ws)
        pending_ws = None
        chars.append(token)
        spans.append((match.start(), match.end()))
    return "".join(chars), spans


def _locate_original_snapshot(sid: str, source_dir: Path, meta: dict[str, Any]) -> Path:
    try:
        matches = sorted(path for path in source_dir.glob("original.*") if path.is_file())
    except OSError as exc:
        raise _snapshot_failure(sid, f"无法检查原始来源文件：{exc}") from exc
    if not matches:
        raise _snapshot_failure(sid, f"在 {source_dir} 下缺少原始来源文件")

    local_file = meta.get("local_file")
    if local_file in (None, ""):
        if len(matches) > 1:
            raise _snapshot_failure(
                sid, "找到多个 original.* 文件，且元数据 local_file 未指明其中一个"
            )
        return matches[0]
    if not isinstance(local_file, str):
        raise _snapshot_failure(sid, "元数据 local_file 必须是字符串")
    raw = local_file.strip().replace("\\", "/")
    if not raw:
        raise _snapshot_failure(sid, "元数据 local_file 为空")
    rel = Path(raw)
    try:
        source_resolved = source_dir.resolve()
    except OSError as exc:
        raise _snapshot_failure(sid, f"无法解析来源目录：{exc}") from exc

    if rel.is_absolute():
        candidates = [rel]
    else:
        # SourceStore 记录的 local_file 相对于数据目录
        # （sources/<id>/original.ext）；同时也接受相对于 sources 目录或
        # 相对于来源目录的旧版形式。
        candidates = [
            source_dir.parent.parent / rel,
            source_dir.parent / rel,
            source_dir / rel,
        ]

    resolved: Path | None = None
    escaped = False
    for candidate in candidates:
        try:
            current = candidate.resolve()
        except OSError:
            continue
        if current == source_resolved or source_resolved in current.parents:
            if current.is_file():
                resolved = current
                break
        else:
            escaped = True
    if resolved is None:
        if escaped:
            raise _snapshot_failure(
                sid, f"元数据 local_file {local_file!r} 指向来源目录之外"
            )
        raise _snapshot_failure(
            sid,
            f"元数据 local_file {local_file!r} 未指向 {source_dir} 下存在的原始文件",
        )
    try:
        known = {path.resolve() for path in matches}
    except OSError as exc:
        raise _snapshot_failure(sid, f"无法解析原始来源文件：{exc}") from exc
    if resolved not in known:
        raise _snapshot_failure(
            sid, f"元数据 local_file {local_file!r} 未指向 original.* 快照文件"
        )
    return resolved


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _meta_page_count(meta: dict[str, Any]) -> int:
    value = meta.get("page_count")
    if value in (None, ""):
        metadata = meta.get("metadata")
        if isinstance(metadata, dict):
            value = metadata.get("page_count")
    return value if _is_int(value) and value > 0 else 0


def _parse_provision_records(
    sid: str,
    provisions: list[Any] | None,
    extracted: str,
    page_count: int,
) -> dict[str, list[dict[str, Any]]]:
    """校验 ``provisions.json`` 记录，并按规范编号建立索引。

    这些记录是来源快照的一部分：其编号、字符范围
    和文本必须与提取文本一致，因此分块不可能
    依据伪造的条款记录被“验证”。
    """
    records: dict[str, list[dict[str, Any]]] = {}
    if not provisions:
        return records
    text_index = _cached_source_index(extracted)
    paragraph_count = len(text_index.paragraphs)
    for index, raw in enumerate(provisions):
        if not isinstance(raw, dict):
            raise _snapshot_failure(sid, f"条款记录 #{index} 必须是 JSON 对象")
        number = raw.get("number")
        if not isinstance(number, str) or not number.strip():
            raise _snapshot_failure(sid, f"条款记录 #{index} 的编号无效")
        number = number.strip()
        key = _canonical_provision_number(number)
        if key is None:
            raise _snapshot_failure(
                sid, f"条款记录 #{index} 的编号 {number!r} 无法识别"
            )
        location = raw.get("location")
        if location is None:
            location = {}
        elif not isinstance(location, dict):
            raise _snapshot_failure(
                sid, f"条款记录 #{index} ({number}) 的 location 必须是 JSON 对象"
            )
        loc_prov_raw = location.get("provision_number")
        if loc_prov_raw not in (None, ""):
            if not isinstance(loc_prov_raw, str):
                raise _snapshot_failure(
                    sid,
                    f"条款记录 #{index} ({number}) 的 location.provision_number 必须是字符串",
                )
            loc_key = _canonical_provision_number(loc_prov_raw)
            if loc_key is None or loc_key != key:
                raise _snapshot_failure(
                    sid,
                    f"条款记录 #{index} ({number}) 的 location.provision_number "
                    f"{loc_prov_raw!r} 与其编号冲突",
                )
        char_start = location.get("char_start")
        char_end = location.get("char_end")
        has_start = char_start not in (None, "")
        has_end = char_end not in (None, "")
        if has_start != has_end:
            raise _snapshot_failure(
                sid,
                f"条款记录 #{index} ({number}) 的 location 只提供了 "
                "char_start/char_end 之一",
            )
        if has_start:
            if (
                not _is_int(char_start)
                or not _is_int(char_end)
                or char_start < 0
                or char_end > len(extracted)
                or char_start >= char_end
            ):
                raise _snapshot_failure(
                    sid,
                    f"条款记录 #{index} ({number}) 的字符范围 "
                    f"{char_start}:{char_end} 对提取文本长度 {len(extracted)} 无效",
                )
            text = raw.get("text")
            if isinstance(text, str) and text.strip():
                if normalize_whitespace(extracted[char_start:char_end]) != normalize_whitespace(text):
                    raise _snapshot_failure(
                        sid,
                        f"条款记录 #{index} ({number}) 的文本与提取文本"
                        f"在字符 {char_start}:{char_end} 处不匹配",
                    )
            spans = text_index.spans_for(key)
            if not any(
                span_start <= char_start and char_end <= span_end
                for span_start, span_end in spans
            ):
                raise _snapshot_failure(
                    sid,
                    f"条款记录 #{index} ({number}) 的字符范围 {char_start}:{char_end} "
                    "不属于所引用来源文本中的该条款",
                )
        for field_name in ("paragraph", "paragraph_end", "page", "page_end", "line_start", "line_end"):
            value = location.get(field_name)
            if value not in (None, "") and not _is_int(value):
                raise _snapshot_failure(
                    sid,
                    f"条款记录 #{index} ({number}) 的 location.{field_name} 必须是整数",
                )
        paragraph = location.get("paragraph")
        if paragraph not in (None, "") and has_start:
            if paragraph < 1 or paragraph > paragraph_count:
                raise _snapshot_failure(
                    sid,
                    f"条款记录 #{index} ({number}) 的 location.paragraph {paragraph} 超出"
                    f"所引用来源文本范围（共 {paragraph_count} 段）",
                )
            p_start, p_end, _ = text_index.paragraphs[paragraph - 1]
            if not (p_start <= char_start < p_end):
                raise _snapshot_failure(
                    sid,
                    f"条款记录 #{index} ({number}) 的字符范围 {char_start}:{char_end} "
                    f"不在 location.paragraph {paragraph} 处",
                )
        page = location.get("page")
        if page not in (None, ""):
            if page_count <= 0 or page < 1 or page > page_count:
                raise _snapshot_failure(
                    sid,
                    f"条款记录 #{index} ({number}) 的 location.page {page} 超出"
                    f"所引用来源文本范围（共 {page_count} 页）",
                )
        if has_start:
            records.setdefault(key, []).append(
                {
                    "number": number,
                    "key": key,
                    "location": location,
                    "text": raw.get("text") if isinstance(raw.get("text"), str) else "",
                }
            )
    return records


def _validate_chunk_location_metadata(
    sid: str,
    chunk_index: int,
    raw_chunk: dict[str, Any],
    location: dict[str, Any],
    start: int,
    end: int,
    extracted: str,
    *,
    provision_records: dict[str, list[dict[str, Any]]] | None = None,
    page_count: int = 0,
) -> None:
    """校验分块的条款/段落/页码/行号标签与来源一致。

    仅凭字符偏移还不够：文本/偏移真实的分块不得带着伪造或
    标注错误的 ``provision_number`` / ``location.provision_number`` /
    ``paragraph`` / ``page`` / 行号元数据发布。标签会对照提取文本
    标记、快照的 ``provisions.json`` 记录以及分块自身的
    字符范围进行检查。
    """
    chunk_prov_value = raw_chunk.get("provision_number")
    if chunk_prov_value not in (None, ""):
        if not isinstance(chunk_prov_value, str):
            raise _snapshot_failure(
                sid, f"分块 #{chunk_index} 的 provision_number 必须是字符串"
            )
    chunk_prov_raw = str(chunk_prov_value).strip() if chunk_prov_value not in (None, "") else ""
    loc_prov_value = location.get("provision_number")
    if loc_prov_value not in (None, ""):
        if not isinstance(loc_prov_value, str):
            raise _snapshot_failure(
                sid, f"分块 #{chunk_index} 的 location.provision_number 必须是字符串"
            )
    loc_prov_raw = str(loc_prov_value).strip() if loc_prov_value not in (None, "") else ""
    chunk_key: str | None = None
    loc_key: str | None = None
    if chunk_prov_raw:
        chunk_key = _canonical_provision_number(chunk_prov_raw)
        if chunk_key is None:
            raise _snapshot_failure(
                sid,
                f"分块 #{chunk_index} 的 provision_number {chunk_prov_raw!r} 无法识别",
            )
    if loc_prov_raw:
        loc_key = _canonical_provision_number(loc_prov_raw)
        if loc_key is None:
            raise _snapshot_failure(
                sid,
                f"分块 #{chunk_index} 的 location 中 provision_number {loc_prov_raw!r} 无法识别",
            )
    if chunk_key and loc_key and chunk_key != loc_key:
        raise _snapshot_failure(
            sid,
            f"分块 #{chunk_index} 的 provision_number {chunk_prov_raw!r} 与 "
            f"location.provision_number {loc_prov_raw!r} 冲突",
        )
    effective_key = chunk_key or loc_key
    effective_raw = chunk_prov_raw or loc_prov_raw
    text_index = _cached_source_index(extracted)
    if effective_key:
        spans = text_index.spans_for(effective_key)
        if not spans:
            raise _snapshot_failure(
                sid,
                f"分块 #{chunk_index} 的 provision_number {effective_raw!r} 在"
                "所引用来源文本中不存在",
            )
        if not any(
            span_start <= start and end <= span_end
            for span_start, span_end in spans
        ):
            raise _snapshot_failure(
                sid,
                f"分块 #{chunk_index} 的字符范围 {start}:{end} 不属于条款 "
                f"{effective_raw!r}",
            )

    covering_records: list[dict[str, Any]] = []
    if effective_key and provision_records:
        candidates = provision_records.get(effective_key, [])
        if not candidates:
            raise _snapshot_failure(
                sid,
                f"分块 #{chunk_index} 的 provision_number {effective_raw!r} 在"
                "来源条款快照中不存在",
            )
        covering_records = [
            record
            for record in candidates
            if int(record["location"]["char_start"]) <= start
            and end <= int(record["location"]["char_end"])
        ]
        if not covering_records:
            raise _snapshot_failure(
                sid,
                f"分块 #{chunk_index} 的字符范围 {start}:{end} 不属于条款 "
                f"记录 {effective_raw!r}",
            )

    paragraph_count = len(text_index.paragraphs)
    paragraph_raw = location.get("paragraph")
    paragraph: int | None = None
    if paragraph_raw not in (None, ""):
        if isinstance(paragraph_raw, bool) or not isinstance(paragraph_raw, int):
            raise _snapshot_failure(
                sid, f"分块 #{chunk_index} 的 location.paragraph 必须是整数"
            )
        paragraph = paragraph_raw
        if paragraph < 1 or paragraph > paragraph_count:
            raise _snapshot_failure(
                sid,
                f"分块 #{chunk_index} 的 location.paragraph {paragraph} 超出"
                f"所引用来源文本范围（共 {paragraph_count} 段）",
            )
        p_start, p_end, _ = text_index.paragraphs[paragraph - 1]
        if not (p_start <= start < p_end):
            raise _snapshot_failure(
                sid,
                f"分块 #{chunk_index} 的字符范围 {start}:{end} 不在 "
                f"location.paragraph {paragraph} 处",
            )
        if effective_key and effective_key not in text_index.paragraph_provisions[paragraph - 1]:
            raise _snapshot_failure(
                sid,
                f"分块 #{chunk_index} 的 location.paragraph {paragraph} 不属于"
                f"条款 {effective_raw!r}",
            )

    paragraph_end_raw = location.get("paragraph_end")
    if paragraph_end_raw not in (None, ""):
        if isinstance(paragraph_end_raw, bool) or not isinstance(paragraph_end_raw, int):
            raise _snapshot_failure(
                sid, f"分块 #{chunk_index} 的 location.paragraph_end 必须是整数"
            )
        paragraph_end = paragraph_end_raw
        if paragraph_end < 1 or paragraph_end > paragraph_count:
            raise _snapshot_failure(
                sid,
                f"分块 #{chunk_index} 的 location.paragraph_end {paragraph_end} 超出"
                f"所引用来源文本范围（共 {paragraph_count} 段）",
            )
        if paragraph is not None and paragraph_end < paragraph:
            raise _snapshot_failure(
                sid,
                f"分块 #{chunk_index} 的 location.paragraph_end {paragraph_end} 早于 "
                f"location.paragraph {paragraph}",
            )
        pe_start, pe_end, _ = text_index.paragraphs[paragraph_end - 1]
        if not (pe_start < end <= pe_end):
            raise _snapshot_failure(
                sid,
                f"分块 #{chunk_index} 的字符范围 {start}:{end} 未结束于 "
                f"location.paragraph_end {paragraph_end}",
            )
        if effective_key and effective_key not in text_index.paragraph_provisions[paragraph_end - 1]:
            raise _snapshot_failure(
                sid,
                f"分块 #{chunk_index} 的 location.paragraph_end {paragraph_end} 不属于"
                f"条款 {effective_raw!r}",
            )

    page_raw = location.get("page")
    page: int | None = None
    if page_raw not in (None, ""):
        if not _is_int(page_raw):
            raise _snapshot_failure(
                sid, f"分块 #{chunk_index} 的 location.page 必须是整数"
            )
        page = page_raw
        if page_count <= 0 or page < 1 or page > page_count:
            raise _snapshot_failure(
                sid,
                f"分块 #{chunk_index} 的 location.page {page} 超出"
                f"所引用来源文本范围（共 {page_count} 页）",
            )
    page_end_raw = location.get("page_end")
    page_end: int | None = None
    if page_end_raw not in (None, ""):
        if not _is_int(page_end_raw):
            raise _snapshot_failure(
                sid, f"分块 #{chunk_index} 的 location.page_end 必须是整数"
            )
        page_end = page_end_raw
        if page is None:
            raise _snapshot_failure(
                sid, f"分块 #{chunk_index} 的 location.page_end 需要提供 location.page"
            )
        if page_end < page:
            raise _snapshot_failure(
                sid,
                f"分块 #{chunk_index} 的 location.page_end {page_end} 早于 location.page {page}",
            )
        if page_count <= 0 or page_end < 1 or page_end > page_count:
            raise _snapshot_failure(
                sid,
                f"分块 #{chunk_index} 的 location.page_end {page_end} 超出"
                f"所引用来源文本范围（共 {page_count} 页）",
            )

    line_start_raw = location.get("line_start")
    line_start: int | None = None
    if line_start_raw not in (None, ""):
        if not _is_int(line_start_raw):
            raise _snapshot_failure(
                sid, f"分块 #{chunk_index} 的 location.line_start 必须是整数"
            )
        line_start = line_start_raw
        if line_start < 1:
            raise _snapshot_failure(
                sid,
                f"分块 #{chunk_index} 的 location.line_start {line_start} 超出范围",
            )
    line_end_raw = location.get("line_end")
    line_end: int | None = None
    if line_end_raw not in (None, ""):
        if not _is_int(line_end_raw):
            raise _snapshot_failure(
                sid, f"分块 #{chunk_index} 的 location.line_end 必须是整数"
            )
        line_end = line_end_raw
        if line_start is None:
            raise _snapshot_failure(
                sid, f"分块 #{chunk_index} 的 location.line_end 需要提供 location.line_start"
            )
        if line_end < line_start:
            raise _snapshot_failure(
                sid,
                f"分块 #{chunk_index} 的 location.line_end {line_end} 早于 "
                f"location.line_start {line_start}",
            )

    for record in covering_records:
        rec_location = record["location"]
        rec_number = record["number"]
        rec_start = int(rec_location["char_start"])
        starts_record = start == rec_start
        rec_paragraph = rec_location.get("paragraph")
        if _is_int(rec_paragraph) and paragraph is not None:
            if paragraph < rec_paragraph:
                raise _snapshot_failure(
                    sid,
                    f"分块 #{chunk_index} 的 location.paragraph {paragraph} 早于条款"
                    f"记录 {rec_number!r} 的 paragraph {rec_paragraph}",
                )
            if starts_record and paragraph != rec_paragraph:
                raise _snapshot_failure(
                    sid,
                    f"分块 #{chunk_index} 的 location.paragraph {paragraph} 与"
                    f"条款记录 {rec_number!r} 的 paragraph {rec_paragraph} 冲突",
                )
        rec_page = rec_location.get("page")
        if _is_int(rec_page) and page is not None:
            if page < rec_page:
                raise _snapshot_failure(
                    sid,
                    f"分块 #{chunk_index} 的 location.page {page} 早于条款记录 "
                    f"{rec_number!r} 的 page {rec_page}",
                )
            if starts_record and page != rec_page:
                raise _snapshot_failure(
                    sid,
                    f"分块 #{chunk_index} 的 location.page {page} 与条款"
                    f"记录 {rec_number!r} 的 page {rec_page} 冲突",
                )
        rec_line_start = rec_location.get("line_start")
        rec_line_end = rec_location.get("line_end")
        if _is_int(rec_line_start) and line_start is not None:
            if line_start < rec_line_start:
                raise _snapshot_failure(
                    sid,
                    f"分块 #{chunk_index} 的 location.line_start {line_start} 早于条款"
                    f"记录 {rec_number!r} 的 line_start {rec_line_start}",
                )
            if starts_record and line_start != rec_line_start:
                raise _snapshot_failure(
                    sid,
                    f"分块 #{chunk_index} 的 location.line_start {line_start} 与"
                    f"条款记录 {rec_number!r} 的 line_start {rec_line_start} 冲突",
                )
            if _is_int(rec_line_end) and line_end is not None and line_end > rec_line_end:
                raise _snapshot_failure(
                    sid,
                    f"分块 #{chunk_index} 的 location.line_end {line_end} 超过条款"
                    f"记录 {rec_number!r} 的 line_end {rec_line_end}",
                )


def _validate_source_snapshot(
    sid: str,
    source_dir: Path,
    raw_entry: dict[str, Any],
    meta: dict[str, Any],
    chunks: list[Any],
    extracted: str,
    provisions: list[Any] | None = None,
) -> None:
    """投影前验证来源溯源信息以及分块/提取文本的一致性。

    原始字节以 SHA-256 作为内容地址，因此被篡改的原始文件、
    元数据哈希或清单哈希都是致命错误。分块必须按顺序在记录的字符
    偏移处与快照自身的提取文本（空白规范化后）一致，不得存在未覆盖的
    非空白间隙或尾部文本。校验是只读的，绝不重新解析/重新 OCR 原始文件。
    """
    meta_sid = meta.get("source_id")
    if meta_sid not in (None, ""):
        if str(meta_sid) != sid:
            raise _snapshot_failure(
                sid, f"元数据 source_id {meta_sid!r} 与清单键 {sid!r} 不匹配"
            )
    manifest_sid = raw_entry.get("source_id")
    if manifest_sid not in (None, ""):
        if str(manifest_sid) != sid:
            raise _snapshot_failure(
                sid, f"清单 source_id {manifest_sid!r} 与清单键 {sid!r} 不匹配"
            )

    original_path = _locate_original_snapshot(sid, source_dir, meta)
    try:
        actual_sha = sha256_file(original_path)
    except OSError as exc:
        raise _snapshot_failure(sid, f"无法读取原始来源文件 {original_path}：{exc}") from exc
    meta_sha = meta.get("sha256")
    if not isinstance(meta_sha, str) or not meta_sha.strip():
        raise _snapshot_failure(sid, "来源元数据缺少 sha256")
    meta_sha = meta_sha.strip().lower()
    manifest_sha = raw_entry.get("sha256")
    if not isinstance(manifest_sha, str) or not manifest_sha.strip():
        raise _snapshot_failure(sid, "导入清单条目缺少 sha256")
    manifest_sha = manifest_sha.strip().lower()
    if meta_sha != actual_sha or manifest_sha != actual_sha:
        # 当没有 .gitattributes 规则保护文件时，Windows 上的 Git
        # 检出/归档可能会规范化文本换行。仅对文本原始文件，
        # 接受与 LF/CRLF 等价字节匹配的哈希；内容
        # 变更绝不可能匹配这些候选。
        fmt = str(meta.get("format") or "").lower()
        ext = original_path.suffix.lower()
        if fmt in {"txt", "markdown", "md"} or ext in {".txt", ".md", ".markdown"}:
            try:
                data = original_path.read_bytes()
            except OSError as exc:
                raise _snapshot_failure(
                    sid, f"无法读取原始来源文件 {original_path}：{exc}"
                ) from exc
            lf = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
            candidates: list[bytes] = [lf, lf.replace(b"\n", b"\r\n")]
            for candidate in candidates:
                if candidate == data:
                    continue
                digest = sha256_bytes(candidate)
                if digest == meta_sha and digest == manifest_sha:
                    actual_sha = digest
                    break
    if meta_sha != actual_sha:
        raise _snapshot_failure(
            sid,
            f"原始文件 SHA-256 {actual_sha} 与元数据 sha256 {meta_sha} 不匹配",
        )
    if manifest_sha != actual_sha:
        raise _snapshot_failure(
            sid,
            f"原始文件 SHA-256 {actual_sha} 与导入清单 sha256 {manifest_sha} 不匹配",
        )
    derived_sid = stable_source_id(actual_sha)
    if derived_sid != sid:
        raise _snapshot_failure(
            sid, f"来源 id 与 SHA-256 派生 id {derived_sid} 不匹配"
        )

    chunk_count = len(chunks)
    for label, container in (("来源元数据", meta), ("导入清单", raw_entry)):
        if "chunk_count" not in container:
            raise _snapshot_failure(sid, f"{label} 缺少 chunk_count")
        value = container.get("chunk_count")
        if isinstance(value, bool) or not isinstance(value, int):
            raise _snapshot_failure(sid, f"{label} 的 chunk_count 必须是整数")
        if value != chunk_count:
            raise _snapshot_failure(
                sid,
                f"{label} 的 chunk_count {value} 与 chunks.json 的数量 {chunk_count} 不匹配",
            )

    seen_chunk_ids: set[str] = set()
    ordinals: list[int | None] = []
    prev_start = -1
    covered_until = 0
    norm_ext: str | None = None
    norm_offsets: list[tuple[int, int]] | None = None
    page_count = _meta_page_count(meta)
    provision_records = _parse_provision_records(sid, provisions, extracted, page_count)
    prev_page_end: int | None = None
    prev_line_start: int | None = None
    prev_line_end: int | None = None

    for index, raw_chunk in enumerate(chunks):
        if not isinstance(raw_chunk, dict):
            raise _snapshot_failure(sid, f"分块 #{index} 必须是 JSON 对象")
        chunk_sid = raw_chunk.get("source_id")
        if chunk_sid is not None and str(chunk_sid) != sid:
            raise _snapshot_failure(
                sid, f"分块 #{index} 的 source_id {chunk_sid!r} 与 {sid!r} 不匹配"
            )
        chunk_id = raw_chunk.get("chunk_id")
        if chunk_id is not None:
            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise _snapshot_failure(sid, f"分块 #{index} 的 chunk_id 无效")
            if chunk_id in seen_chunk_ids:
                raise _snapshot_failure(sid, f"分块 #{index} 处出现重复的 chunk_id {chunk_id!r}")
            seen_chunk_ids.add(chunk_id)
        if raw_chunk.get("ordinal") is not None:
            ordinal = raw_chunk.get("ordinal")
            if isinstance(ordinal, bool) or not isinstance(ordinal, int):
                raise _snapshot_failure(sid, f"分块 #{index} 的 ordinal 必须是整数")
            ordinals.append(ordinal)
        else:
            ordinals.append(None)

        text = raw_chunk.get("text")
        if not isinstance(text, str):
            raise _snapshot_failure(sid, f"分块 #{index} 的 text 必须是字符串")
        chunk_norm = normalize_whitespace(text)
        if not chunk_norm:
            raise _snapshot_failure(sid, f"分块 #{index} 的 text 为空")

        location = raw_chunk.get("location")
        if location is None:
            location = {}
        elif not isinstance(location, dict):
            raise _snapshot_failure(sid, f"分块 #{index} 的 location 必须是 JSON 对象")
        char_start = location.get("char_start")
        char_end = location.get("char_end")
        has_start = char_start is not None
        has_end = char_end is not None
        if has_start != has_end:
            raise _snapshot_failure(
                sid, f"分块 #{index} 的 location 只提供了 char_start/char_end 之一"
            )
        if has_start:
            if (
                isinstance(char_start, bool)
                or not isinstance(char_start, int)
                or isinstance(char_end, bool)
                or not isinstance(char_end, int)
            ):
                raise _snapshot_failure(
                    sid, f"分块 #{index} 的 char_start/char_end 必须是整数"
                )
            if char_start < 0 or char_end > len(extracted) or char_start >= char_end:
                raise _snapshot_failure(
                    sid,
                    f"分块 #{index} 的字符范围 {char_start}:{char_end} 对"
                    f"提取文本长度 {len(extracted)} 无效",
                )
            if normalize_whitespace(extracted[char_start:char_end]) != chunk_norm:
                raise _snapshot_failure(
                    sid,
                    f"分块 #{index} 的文本与提取文本在受信任位置"
                    f"字符 {char_start}:{char_end} 处不匹配（分块错位或被篡改）",
                )
            start, end = char_start, char_end
        else:
            # 没有显式偏移的旧版分块：按顺序通过规范化空白定位，
            # 然后执行相同的覆盖检查。
            if norm_ext is None or norm_offsets is None:
                norm_ext, norm_offsets = _normalized_text_with_offsets(extracted)
            search_from = 0
            while True:
                pos = norm_ext.find(chunk_norm, search_from)
                if pos < 0:
                    raise _snapshot_failure(
                        sid,
                        f"分块 #{index} 的文本无法按规范化空白在提取文本中定位",
                    )
                start = norm_offsets[pos][0]
                end = norm_offsets[pos + len(chunk_norm) - 1][1]
                if start > prev_start:
                    break
                search_from = pos + 1
            if normalize_whitespace(extracted[start:end]) != chunk_norm:
                raise _snapshot_failure(
                    sid, f"分块 #{index} 无法在字符 {start}:{end} 处对齐到提取文本"
                )
        _validate_chunk_location_metadata(
            sid,
            index,
            raw_chunk,
            location,
            start,
            end,
            extracted,
            provision_records=provision_records,
            page_count=page_count,
        )

        page_raw = location.get("page")
        if _is_int(page_raw):
            page_end_raw = location.get("page_end")
            effective_page_end = page_end_raw if _is_int(page_end_raw) else page_raw
            if prev_page_end is not None and page_raw < prev_page_end:
                raise _snapshot_failure(
                    sid,
                    f"分块 #{index} 的 location.page {page_raw} 早于前一个分块的 "
                    f"page {prev_page_end}",
                )
            prev_page_end = effective_page_end

        line_start_raw = location.get("line_start")
        if _is_int(line_start_raw):
            line_end_raw = location.get("line_end")
            effective_line_end = line_end_raw if _is_int(line_end_raw) else line_start_raw
            if prev_line_start is not None and line_start_raw < prev_line_start:
                raise _snapshot_failure(
                    sid,
                    f"分块 #{index} 的 location.line_start {line_start_raw} 早于前一个"
                    f"分块的 line_start {prev_line_start}",
                )
            if prev_line_end is not None and effective_line_end < prev_line_end:
                raise _snapshot_failure(
                    sid,
                    f"分块 #{index} 的 location.line_end {effective_line_end} 早于"
                    f"前一个分块的 line_end {prev_line_end}",
                )
            prev_line_start = line_start_raw
            prev_line_end = effective_line_end

        if start <= prev_start:
            raise _snapshot_failure(
                sid,
                f"分块 #{index} 顺序错乱或与前一个分块起点重叠"
                f"（字符 {start} 位于 {prev_start} 之后）",
            )
        if start > covered_until:
            gap = extracted[covered_until:start]
            if normalize_whitespace(gap):
                raise _snapshot_failure(
                    sid,
                    f"字符 {covered_until} 到 {start} 之间的提取文本未被"
                    "任何分块覆盖（存在间隙或缺少分块）",
                )
        if end > covered_until:
            covered_until = end
        prev_start = start

    if covered_until < len(extracted) and normalize_whitespace(extracted[covered_until:]):
        raise _snapshot_failure(
            sid,
            f"字符 {covered_until} 之后的提取文本未被任何分块覆盖"
            "（存在间隙或缺少分块）",
        )
    if any(value is not None for value in ordinals) and any(value is None for value in ordinals):
        raise _snapshot_failure(sid, "分块的 ordinal 序列部分缺失")
    present_ordinals = [value for value in ordinals if value is not None]
    if present_ordinals:
        if present_ordinals != list(range(chunk_count)) and present_ordinals != list(
            range(1, chunk_count + 1)
        ):
            raise _snapshot_failure(
                sid, "分块 ordinal 不连续/未按顺序排列（存在间隙或错位）"
            )


def load_corpus(
    settings: Any,
    *,
    wiki_dir: Path | None = None,
    sources_dir: Path | None = None,
    manifest_path: Path | None = None,
) -> Corpus:
    wiki_dir = Path(wiki_dir or settings.wiki_path)
    sources_dir = Path(sources_dir or settings.sources_path)
    manifest_path = Path(manifest_path) if manifest_path else (sources_dir.parent / "manifests" / "imports.json")
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ProjectionFailure(
                f"导入清单 {manifest_path} 不可读或已损坏：{exc}", stage="projection"
            ) from exc
    else:
        manifest = {"sources": {}}
    if not isinstance(manifest, dict) or not isinstance(manifest.get("sources", {}), dict):
        raise ProjectionFailure("导入清单的 'sources' 结构无效", stage="projection")
    manifest_sources = manifest.get("sources", {})

    source_texts: dict[str, str] = {}
    source_meta_by_id: dict[str, dict[str, Any]] = {}
    source_chunks: dict[str, list[dict[str, Any]]] = {}
    failed_source_ids: set[str] = set()
    for sid in sorted(manifest_sources):
        if not isinstance(manifest_sources[sid], dict):
            raise ProjectionFailure(
                f"{sid!r} 的导入清单条目必须是 JSON 对象", stage="projection"
            )
        raw_entry = manifest_sources[sid]
        source_dir = sources_dir / sid
        meta_path = source_dir / "meta.json"
        if not source_dir.exists():
            raise ProjectionFailure(
                f"{sid!r} 的来源目录在 {source_dir} 处缺失；请在恢复来源快照后重建",
                stage="projection",
            )
        if not meta_path.exists():
            raise ProjectionFailure(
                f"{sid!r} 的来源元数据在 {meta_path} 处缺失；无法发布不完整的索引",
                stage="projection",
            )
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ProjectionFailure(
                f"{sid!r} 的来源元数据不可读：{exc}", stage="projection"
            ) from exc
        if not isinstance(meta, dict):
            raise ProjectionFailure(f"{sid!r} 的来源元数据必须是 JSON 对象", stage="projection")
        meta_sid = meta.get("source_id")
        if meta_sid in (None, ""):
            meta["source_id"] = sid
        elif str(meta_sid) != sid:
            raise _snapshot_failure(
                sid, f"元数据 source_id {meta_sid!r} 与清单键 {sid!r} 不匹配"
            )
        parse_status = str(meta.get("parse_status") or raw_entry.get("parse_status") or "unknown").lower()
        if parse_status == "failed":
            # 解析失败的来源绝不能成为问答来源。
            failed_source_ids.add(sid)
            continue

        extracted = source_dir / "extracted.txt"
        chunks_file = source_dir / "chunks.json"
        if not extracted.exists():
            raise ProjectionFailure(
                f"{sid!r} 的提取文本在 {extracted} 处缺失；无法发布不完整的索引",
                stage="projection",
            )
        if not chunks_file.exists():
            raise ProjectionFailure(
                f"{sid!r} 的分块快照在 {chunks_file} 处缺失；无法发布不完整的索引",
                stage="projection",
            )
        try:
            chunks = json.loads(chunks_file.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ProjectionFailure(
                f"{sid!r} 的分块快照不可读：{exc}", stage="projection"
            ) from exc
        if not isinstance(chunks, list):
            raise ProjectionFailure(f"{sid!r} 的分块快照必须是 JSON 列表", stage="projection")
        try:
            text_value = extracted.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise ProjectionFailure(
                f"{sid!r} 的提取文本不可读：{exc}", stage="projection"
            ) from exc
        provisions_file = source_dir / "provisions.json"
        provisions_value: list[Any] | None = None
        if provisions_file.exists():
            try:
                provisions_value = json.loads(provisions_file.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                raise ProjectionFailure(
                    f"{sid!r} 的条款快照不可读：{exc}", stage="projection"
                ) from exc
            if not isinstance(provisions_value, list):
                raise ProjectionFailure(
                    f"{sid!r} 的条款快照必须是 JSON 列表", stage="projection"
                )
        _validate_source_snapshot(
            sid, source_dir, raw_entry, meta, chunks, text_value, provisions_value
        )
        meta["parse_status"] = parse_status
        source_meta_by_id[sid] = meta
        source_texts[sid] = text_value
        source_chunks[sid] = chunks

    raw_pages = load_wiki_pages(
        wiki_dir,
        sources_manifest=manifest,
        source_texts=source_texts,
        validate=True,
    )
    # 将页面键规范化为规范的 page_id（不含 ``.md``），使快照、
    # project_page_graphs 和增量差异都使用相同标识符。
    pages: dict[str, dict[str, Any]] = {}
    for path_key, record in raw_pages.items():
        fm = record.get("frontmatter") or {}
        if record.get("page_type") == "source":
            sid = str(fm.get("source_id") or fm.get("id") or "")
            if str(fm.get("parse_status") or "").lower() == "failed" or sid in failed_source_ids:
                continue
        page_id = _canonical_page_id(record.get("page_id") or record.get("id") or path_key)
        normalized = dict(record)
        normalized["page_id"] = page_id
        normalized.setdefault("path", path_key)
        pages[page_id] = normalized

    source_docs: list[dict[str, Any]] = []
    for sid in sorted(source_meta_by_id):
        meta = source_meta_by_id[sid]
        validity = {
            "status": normalize_validity_status(meta.get("validity_status")),
            "effective_from": meta.get("effective_from"),
            "effective_to": meta.get("effective_to"),
        }
        doc = {
            "source_id": sid,
            "id": sid,
            "title": meta.get("title") or sid,
            "regulation_name": meta.get("title") or sid,
            "regulation_id": meta.get("regulation_id"),
            "official_url": meta.get("official_url"),
            "issuing_authority": meta.get("issuing_authority"),
            "publication_date": meta.get("publication_date"),
            "jurisdiction": meta.get("jurisdiction"),
            "document_type": meta.get("document_type"),
            "validity_status": validity["status"],
            "effective_from": validity["effective_from"],
            "effective_to": validity["effective_to"],
            "validity": validity,
            "sha256": meta.get("sha256"),
            "local_file": meta.get("local_file"),
            "format": meta.get("format"),
            "origin": meta.get("origin"),
            "parse_status": meta.get("parse_status"),
            "ocr_status": meta.get("ocr_status"),
            "chunk_count": meta.get("chunk_count", len(source_chunks.get(sid, []))),
            "text": source_texts.get(sid),
        }
        doc["chunks_hash"] = _source_chunks_hash(doc, source_chunks.get(sid, []))
        source_docs.append(doc)

    return Corpus(
        pages=pages,
        manifest=manifest,
        source_docs=source_docs,
        source_meta_by_id=source_meta_by_id,
        source_chunks=source_chunks,
    )


def _source_chunks_hash(doc: dict[str, Any], chunks: list[dict[str, Any]]) -> str:
    payload = {
        "source_id": doc["source_id"],
        "title": doc.get("title"),
        "validity": doc.get("validity"),
        "official_url": doc.get("official_url"),
        "chunks": [
            {
                "chunk_id": c.get("chunk_id"),
                "text": c.get("text"),
                "location": c.get("location"),
                "provision_number": c.get("provision_number"),
            }
            for c in chunks
        ],
    }
    return _sha(payload)


# ---------------------------------------------------------------------------
# 图投影
# ---------------------------------------------------------------------------


class _PageGraphBuilder:
    def __init__(self, page_id: str) -> None:
        self.page_id = page_id
        self.nodes: dict[tuple[str, str], dict[str, Any]] = {}
        self.edges: list[dict[str, Any]] = []
        self._edge_keys: set[tuple[str, str, str]] = set()

    def add_node(
        self,
        node_type: str,
        entity_id: str,
        title: str | None = None,
        properties: dict[str, Any] | None = None,
    ) -> str:
        if node_type not in ENTITY_TYPES:
            raise ProjectionFailure(f"未知的本体实体类型 {node_type!r}", stage="projection")
        if not entity_id:
            raise ProjectionFailure(f"页面 {self.page_id} 上 {node_type} 的实体 id 为空", stage="projection")
        key = (node_type, entity_id)
        uid = f"{self.page_id}::{node_type}::{entity_id}"
        if key not in self.nodes:
            self.nodes[key] = {
                "uid": uid,
                "id": entity_id,
                "title": title or entity_id,
                "type": node_type,
                "page_id": self.page_id,
                "properties": dict(properties or {}),
            }
        else:
            existing = self.nodes[key]
            if properties:
                merged = dict(existing.get("properties") or {})
                for prop_key, value in properties.items():
                    if prop_key not in merged or merged[prop_key] in (None, "", [], {}):
                        merged[prop_key] = value
                existing["properties"] = merged
            if (not existing.get("title") or existing["title"] == entity_id) and title and title != entity_id:
                existing["title"] = title
        return uid

    def add_edge(
        self,
        relation: str,
        subject_type: str,
        subject_id: str,
        object_type: str,
        object_id: str,
        *,
        evidence: list[dict[str, Any]] | None = None,
        source_id: str | None = None,
        provision_number: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        relation = normalize_relation_name(relation)
        spec = RELATION_SPECS.get(relation)
        if not spec:
            raise ProjectionFailure(f"本体不允许关系 {relation!r}", stage="projection")
        if spec != (subject_type, object_type):
            raise ProjectionFailure(
                f"关系 {relation} 必须连接 {spec[0]} -> {spec[1]}，实际得到 {subject_type} -> {object_type}",
                stage="projection",
            )
        subject = self.nodes.get((subject_type, subject_id))
        obj = self.nodes.get((object_type, object_id))
        if subject is None or obj is None:
            raise ProjectionFailure(
                f"页面 {self.page_id} 上的边 {relation} 引用了未投影的节点："
                f"{subject_type}/{subject_id} -> {object_type}/{object_id}",
                stage="projection",
            )
        key = (relation, subject["uid"], obj["uid"])
        if key in self._edge_keys:
            return
        self._edge_keys.add(key)
        self.edges.append(
            {
                "relation": relation,
                "subject_type": subject_type,
                "subject_uid": subject["uid"],
                "object_type": object_type,
                "object_uid": obj["uid"],
                "evidence": evidence or [],
                "source_id": source_id,
                "provision_number": provision_number,
                "metadata": metadata or {},
            }
        )

    def as_dict(self) -> dict[str, Any]:
        return {"nodes": list(self.nodes.values()), "edges": list(self.edges)}


def _validity_from_fm(fm: dict[str, Any]) -> dict[str, Any]:
    validity = fm.get("validity") if isinstance(fm.get("validity"), dict) else {}
    return {
        "status": normalize_validity_status(fm.get("validity_status") or validity.get("status")),
        "effective_from": fm.get("effective_from") or validity.get("effective_from"),
        "effective_to": fm.get("effective_to") or validity.get("effective_to"),
    }


def _jurisdiction_codes(raw: Any) -> list[str]:
    jurisdiction = normalize_jurisdiction(raw)
    if jurisdiction == "both":
        return ["national", "shaanxi"]
    if jurisdiction in {"national", "shaanxi"}:
        return [jurisdiction]
    return []


def _source_info_from_pages(pages: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    info: dict[str, dict[str, Any]] = {}
    for record in pages.values():
        if record.get("page_type") != "source":
            continue
        fm = record["frontmatter"]
        sid = str(fm.get("source_id") or fm.get("id") or "")
        if not sid:
            continue
        info[sid] = {
            "source_id": sid,
            "title": fm.get("title") or sid,
            "regulation_name": fm.get("regulation_title") or fm.get("title") or sid,
            "regulation_id": fm.get("regulation_id"),
            "official_url": fm.get("official_url"),
            "validity": _validity_from_fm(fm),
            "issuing_authority": fm.get("issuing_authority"),
            "publication_date": fm.get("publication_date"),
            "jurisdiction": fm.get("jurisdiction"),
        }
    return info


def _source_evidence(
    source_id: str | None,
    source_info: dict[str, dict[str, Any]],
    *,
    location: dict[str, Any] | None = None,
    excerpt: str | None = None,
    provision_number: str | None = None,
    fallback_title: str | None = None,
    fallback_url: str | None = None,
    fallback_validity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    info = source_info.get(source_id or "", {})
    return {
        "source_id": source_id,
        "source_title": info.get("title") or fallback_title or source_id,
        "regulation_name": info.get("regulation_name") or fallback_title or source_id,
        "official_url": info.get("official_url") or fallback_url,
        "provision_number": provision_number,
        "location": dict(location or {"description": "document"}),
        "excerpt": excerpt or "",
        "validity": info.get("validity") or fallback_validity or {"status": "unknown"},
        "wiki_page": f"sources/{source_id}" if source_id else None,
    }


def _claim_evidence(
    claim: dict[str, Any],
    source_info: dict[str, dict[str, Any]],
    page_id: str,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for raw in claim.get("evidence") or []:
        if not isinstance(raw, dict):
            continue
        entry = dict(raw)
        sid = entry.get("source_id") or claim.get("source_id")
        info = source_info.get(str(sid) or "", {})
        entry["source_id"] = sid
        if not entry.get("source_title"):
            entry["source_title"] = info.get("title") or sid
        if not entry.get("regulation_name"):
            entry["regulation_name"] = info.get("regulation_name") or info.get("title") or sid
        if not entry.get("official_url"):
            entry["official_url"] = info.get("official_url")
        if not entry.get("validity"):
            entry["validity"] = claim.get("validity") or info.get("validity") or {"status": "unknown"}
        if not entry.get("wiki_page"):
            entry["wiki_page"] = f"sources/{sid}" if sid else page_id
        if not entry.get("location"):
            entry["location"] = {"description": "document"}
        out.append(entry)
    if not out:
        sid = claim.get("source_id")
        out.append(
            _source_evidence(
                sid,
                source_info,
                location={"description": "document"},
                excerpt=claim.get("text") or "",
                provision_number=claim.get("provision_number"),
            )
        )
    return out


def _add_jurisdiction(builder: _PageGraphBuilder, code: str, evidence: list[dict[str, Any]], source_id: str | None, metadata: dict[str, Any]) -> str:
    jid = stable_jurisdiction_id(code)
    name = JURISDICTION_NAMES.get(code, code)
    builder.add_node("Jurisdiction", jid, name, {"code": code, "name": name})
    return jid


def _add_claim(
    builder: _PageGraphBuilder,
    claim: dict[str, Any],
    about_relation: str,
    about_type: str,
    about_id: str,
    source_info: dict[str, dict[str, Any]],
    page_id: str,
    page_type: str,
) -> None:
    claim_id = str(claim.get("id") or "").strip()
    text = str(claim.get("text") or claim.get("statement") or "").strip()
    if not claim_id or not text:
        return
    evidence = _claim_evidence(claim, source_info, page_id)
    source_id = claim.get("source_id") or (evidence[0].get("source_id") if evidence else None)
    provision_number = claim.get("provision_number")
    builder.add_node(
        "Claim",
        claim_id,
        _truncate(text, 160),
        {
            "text": text,
            "status": claim.get("status") or "supported",
            "source_id": source_id,
            "provision_number": provision_number,
            "provision_id": claim.get("provision_id"),
            "validity": claim.get("validity") or {"status": "unknown"},
            "conflict_group": claim.get("conflict_group"),
            "conflicts_with": claim.get("conflicts_with") or [],
            "evidence": evidence,
            "wiki_page": page_id,
            "page_type": page_type,
        },
    )
    meta: dict[str, Any] = {"claim_id": claim_id, "page_id": page_id}
    if claim.get("conflict_group"):
        meta["conflict_group"] = claim.get("conflict_group")
    builder.add_edge(
        about_relation,
        "Claim",
        claim_id,
        about_type,
        about_id,
        evidence=evidence,
        source_id=source_id,
        provision_number=provision_number,
        metadata=meta,
    )
    provision_id = claim.get("provision_id")
    if provision_id:
        builder.add_node(
            "Provision",
            str(provision_id),
            str(provision_number or provision_id),
            {
                "number": provision_number,
                "provision_id": provision_id,
                "source_id": source_id,
                "stub": True,
            },
        )
        builder.add_edge(
            "SUPPORTED_BY",
            "Claim",
            claim_id,
            "Provision",
            str(provision_id),
            evidence=evidence,
            source_id=source_id,
            provision_number=provision_number,
            metadata=meta,
        )
    for extra_concept_id in claim.get("concept_ids") or []:
        if extra_concept_id and extra_concept_id != about_id:
            builder.add_node("Concept", str(extra_concept_id), str(extra_concept_id), {"stub": True})
            builder.add_edge(
                "ABOUT_CONCEPT",
                "Claim",
                claim_id,
                "Concept",
                str(extra_concept_id),
                evidence=evidence,
                source_id=source_id,
                provision_number=provision_number,
                metadata=meta,
            )
    for extra_procedure_id in claim.get("procedure_ids") or []:
        if extra_procedure_id:
            builder.add_node("Procedure", str(extra_procedure_id), str(extra_procedure_id), {"stub": True})
            builder.add_edge(
                "ABOUT_PROCEDURE",
                "Claim",
                claim_id,
                "Procedure",
                str(extra_procedure_id),
                evidence=evidence,
                source_id=source_id,
                provision_number=provision_number,
                metadata=meta,
            )


def project_page_graphs(pages: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """将编译后的 Wiki 页面投影为本体图节点/边（按页面作用域）。"""
    source_info = _source_info_from_pages(pages)

    concept_lookup: dict[str, dict[str, Any]] = {}
    procedure_lookup: dict[str, dict[str, Any]] = {}
    regulation_lookup: dict[str, dict[str, Any]] = {}
    for record in pages.values():
        fm = record["frontmatter"]
        page_type = record.get("page_type")
        if page_type == "concept" and fm.get("id"):
            entry = {"id": str(fm["id"]), "title": str(fm.get("title") or fm["id"])}
            concept_lookup[normalize_key(entry["title"])] = entry
            for alias in fm.get("aliases") or []:
                concept_lookup.setdefault(normalize_key(str(alias)), entry)
        elif page_type == "procedure" and fm.get("id"):
            entry = {"id": str(fm["id"]), "title": str(fm.get("title") or fm["id"])}
            procedure_lookup[normalize_key(entry["title"])] = entry
        elif page_type == "source":
            reg_id = fm.get("regulation_id")
            if reg_id:
                entry = {"id": str(reg_id), "title": str(fm.get("regulation_title") or fm.get("title") or reg_id)}
                regulation_lookup[str(reg_id)] = entry
                regulation_lookup.setdefault(normalize_key(entry["title"]), entry)

    def resolve_concept(title: str) -> dict[str, Any]:
        return concept_lookup.get(normalize_key(title)) or {"id": stable_concept_id(title), "title": title}

    def resolve_procedure(title: str) -> dict[str, Any]:
        return procedure_lookup.get(normalize_key(title)) or {"id": stable_procedure_id(title), "title": title}

    def resolve_regulation(ref: str) -> dict[str, Any]:
        return regulation_lookup.get(ref) or regulation_lookup.get(normalize_key(ref)) or {"id": ref, "title": ref}

    result: dict[str, dict[str, Any]] = {}
    for page_path, record in sorted(pages.items()):
        page_id = _canonical_page_id(record.get("page_id") or page_path)
        page_type = record["page_type"]
        fm = record["frontmatter"]
        title = str(record.get("title") or page_id)
        builder = _PageGraphBuilder(page_id)
        claims = record.get("claims") or []

        if page_type == "source":
            source_id = str(fm.get("source_id") or fm.get("id") or "")
            regulation_id = str(
                fm.get("regulation_id")
                or stable_regulation_id(
                    title,
                    jurisdiction=str(fm.get("jurisdiction") or ""),
                    effective_from=fm.get("effective_from"),
                    publication_date=fm.get("publication_date"),
                )
            )
            regulation_title = str(fm.get("regulation_title") or title)
            validity = _validity_from_fm(fm)
            jurisdiction = normalize_jurisdiction(fm.get("jurisdiction"))
            doc_evidence = [
                _source_evidence(
                    source_id,
                    source_info,
                    location={"description": "document"},
                    excerpt=title,
                    fallback_title=title,
                    fallback_url=fm.get("official_url"),
                    fallback_validity=validity,
                )
            ]
            builder.add_node(
                "Source",
                source_id,
                title,
                {
                    "source_id": source_id,
                    "title": title,
                    "official_url": fm.get("official_url"),
                    "issuing_authority": fm.get("issuing_authority"),
                    "publication_date": fm.get("publication_date"),
                    "jurisdiction": jurisdiction,
                    "document_type": fm.get("document_type"),
                    "validity": validity,
                    "sha256": fm.get("sha256"),
                    "local_file": fm.get("local_file"),
                    "parse_status": fm.get("parse_status"),
                    "ocr_status": fm.get("ocr_status"),
                    "chunk_count": fm.get("chunk_count"),
                    "wiki_page": page_id,
                },
            )
            builder.add_node(
                "Regulation",
                regulation_id,
                regulation_title,
                {
                    "title": regulation_title,
                    "jurisdiction": jurisdiction,
                    "validity": validity,
                    "issuing_authority": fm.get("issuing_authority"),
                    "publication_date": fm.get("publication_date"),
                    "document_type": fm.get("document_type"),
                    "official_url": fm.get("official_url"),
                    "source_id": source_id,
                    "wiki_page": page_id,
                },
            )
            builder.add_edge(
                "DOCUMENTS",
                "Source",
                source_id,
                "Regulation",
                regulation_id,
                evidence=doc_evidence,
                source_id=source_id,
                metadata={"regulation_name": regulation_title, "source_id": source_id},
            )
            if jurisdiction in {"national", "shaanxi"}:
                jid = _add_jurisdiction(builder, jurisdiction, doc_evidence, source_id, {"regulation_name": regulation_title})
                builder.add_edge(
                    "APPLIES_IN",
                    "Regulation",
                    regulation_id,
                    "Jurisdiction",
                    jid,
                    evidence=doc_evidence,
                    source_id=source_id,
                    metadata={"regulation_name": regulation_title, "source_id": source_id, "jurisdiction": jurisdiction},
                )
            for prov in record.get("provisions") or []:
                prov_id = str(prov.get("id") or "").strip()
                number = str(prov.get("number") or "").strip()
                text = str(prov.get("text") or "")
                if not prov_id:
                    continue
                location = prov.get("location") or {}
                evidence = [
                    _source_evidence(
                        source_id,
                        source_info,
                        location=location,
                        excerpt=text,
                        provision_number=number,
                        fallback_title=regulation_title,
                        fallback_url=fm.get("official_url"),
                        fallback_validity=validity,
                    )
                ]
                builder.add_node(
                    "Provision",
                    prov_id,
                    number or prov_id,
                    {
                        "number": number,
                        "heading": prov.get("heading"),
                        "text": text,
                        "order": prov.get("order"),
                        "regulation_id": regulation_id,
                        "regulation_title": regulation_title,
                        "source_id": source_id,
                        "location": location,
                        "validity": validity,
                        "official_url": fm.get("official_url"),
                        "evidence": evidence,
                        "wiki_page": page_id,
                    },
                )
                builder.add_edge(
                    "HAS_PROVISION",
                    "Regulation",
                    regulation_id,
                    "Provision",
                    prov_id,
                    evidence=evidence,
                    source_id=source_id,
                    provision_number=number,
                    metadata={
                        "regulation_name": regulation_title,
                        "source_id": source_id,
                        "provision_number": number,
                        "page_id": page_id,
                    },
                )
            for claim in claims:
                _add_claim(
                    builder, claim, "ABOUT_REGULATION", "Regulation", regulation_id, source_info, page_id, page_type
                )

        elif page_type == "concept":
            concept_id = str(fm.get("id") or "")
            summary = str(fm.get("summary") or "")
            source_ids = [str(s) for s in (fm.get("source_ids") or []) if s]
            primary_source = source_ids[0] if source_ids else None
            builder.add_node(
                "Concept",
                concept_id,
                title,
                {
                    "summary": summary,
                    "aliases": fm.get("aliases") or [],
                    "jurisdiction": fm.get("jurisdiction"),
                    "source_ids": source_ids,
                    "related_concepts": fm.get("related_concepts") or [],
                    "related_procedures": fm.get("related_procedures") or [],
                    "tags": fm.get("tags") or [],
                    "wiki_page": page_id,
                },
            )
            rel_evidence = (
                [
                    _source_evidence(
                        primary_source,
                        source_info,
                        location={"description": "concept page"},
                        excerpt=summary or title,
                    )
                ]
                if primary_source
                else []
            )
            for rel_title in fm.get("related_concepts") or []:
                target = resolve_concept(str(rel_title))
                builder.add_node("Concept", target["id"], target["title"], {"stub": True})
                builder.add_edge(
                    "RELATED_TO",
                    "Concept",
                    concept_id,
                    "Concept",
                    target["id"],
                    evidence=rel_evidence,
                    source_id=primary_source,
                    metadata={"page_id": page_id},
                )
            for rel_title in fm.get("related_procedures") or []:
                target = resolve_procedure(str(rel_title))
                builder.add_node("Procedure", target["id"], target["title"], {"stub": True})
                builder.add_edge(
                    "RELATED_PROCEDURE",
                    "Concept",
                    concept_id,
                    "Procedure",
                    target["id"],
                    evidence=rel_evidence,
                    source_id=primary_source,
                    metadata={"page_id": page_id},
                )
            for claim in claims:
                _add_claim(builder, claim, "ABOUT_CONCEPT", "Concept", concept_id, source_info, page_id, page_type)
                provision_id = claim.get("provision_id")
                if provision_id:
                    builder.add_node(
                        "Provision",
                        str(provision_id),
                        str(claim.get("provision_number") or provision_id),
                        {"number": claim.get("provision_number"), "provision_id": provision_id, "stub": True},
                    )
                    builder.add_edge(
                        "DEFINES",
                        "Provision",
                        str(provision_id),
                        "Concept",
                        concept_id,
                        evidence=_claim_evidence(claim, source_info, page_id),
                        source_id=claim.get("source_id"),
                        provision_number=claim.get("provision_number"),
                        metadata={"claim_id": claim.get("id"), "page_id": page_id},
                    )

        elif page_type == "procedure":
            procedure_id = str(fm.get("id") or "")
            summary = str(fm.get("summary") or "")
            source_ids = [str(s) for s in (fm.get("source_ids") or []) if s]
            primary_source = source_ids[0] if source_ids else None
            builder.add_node(
                "Procedure",
                procedure_id,
                title,
                {
                    "summary": summary,
                    "steps": fm.get("steps") or [],
                    "requirements": fm.get("requirements") or [],
                    "jurisdiction": fm.get("jurisdiction"),
                    "source_ids": source_ids,
                    "related_concepts": fm.get("related_concepts") or [],
                    "regulation_ids": fm.get("regulation_ids") or [],
                    "tags": fm.get("tags") or [],
                    "wiki_page": page_id,
                },
            )
            rel_evidence = (
                [
                    _source_evidence(
                        primary_source,
                        source_info,
                        location={"description": "procedure page"},
                        excerpt=summary or title,
                    )
                ]
                if primary_source
                else []
            )
            for rel_title in fm.get("related_concepts") or []:
                target = resolve_concept(str(rel_title))
                builder.add_node("Concept", target["id"], target["title"], {"stub": True})
                builder.add_edge(
                    "PROCEDURE_RELATED_CONCEPT",
                    "Procedure",
                    procedure_id,
                    "Concept",
                    target["id"],
                    evidence=rel_evidence,
                    source_id=primary_source,
                    metadata={"page_id": page_id},
                )
            for code in _jurisdiction_codes(fm.get("jurisdiction")):
                jid = _add_jurisdiction(builder, code, rel_evidence, primary_source, {"page_id": page_id})
                builder.add_edge(
                    "PROCEDURE_APPLIES_IN",
                    "Procedure",
                    procedure_id,
                    "Jurisdiction",
                    jid,
                    evidence=rel_evidence,
                    source_id=primary_source,
                    metadata={"page_id": page_id, "jurisdiction": code},
                )
            for ref in fm.get("regulation_ids") or []:
                reg = resolve_regulation(str(ref))
                builder.add_node("Regulation", reg["id"], reg["title"], {"stub": True})
                builder.add_edge(
                    "GOVERNED_BY",
                    "Procedure",
                    procedure_id,
                    "Regulation",
                    reg["id"],
                    evidence=rel_evidence,
                    source_id=primary_source,
                    metadata={"page_id": page_id, "regulation_name": reg["title"]},
                )
            for claim in claims:
                _add_claim(builder, claim, "ABOUT_PROCEDURE", "Procedure", procedure_id, source_info, page_id, page_type)
                provision_id = claim.get("provision_id")
                if provision_id:
                    builder.add_node(
                        "Provision",
                        str(provision_id),
                        str(claim.get("provision_number") or provision_id),
                        {"number": claim.get("provision_number"), "provision_id": provision_id, "stub": True},
                    )
                    builder.add_edge(
                        "GOVERNS",
                        "Provision",
                        str(provision_id),
                        "Procedure",
                        procedure_id,
                        evidence=_claim_evidence(claim, source_info, page_id),
                        source_id=claim.get("source_id"),
                        provision_number=claim.get("provision_number"),
                        metadata={"claim_id": claim.get("id"), "page_id": page_id},
                    )

        elif page_type == "scenario":
            scenario_id = str(fm.get("id") or "")
            description = str(fm.get("description") or "")
            source_ids = [str(s) for s in (fm.get("source_ids") or []) if s]
            primary_source = source_ids[0] if source_ids else None
            builder.add_node(
                "Scenario",
                scenario_id,
                title,
                {
                    "description": description,
                    "facts": fm.get("facts") or [],
                    "jurisdiction": fm.get("jurisdiction"),
                    "source_ids": source_ids,
                    "concept_titles": fm.get("concept_titles") or [],
                    "procedure_titles": fm.get("procedure_titles") or [],
                    "regulation_ids": fm.get("regulation_ids") or [],
                    "wiki_page": page_id,
                },
            )
            rel_evidence = (
                [
                    _source_evidence(
                        primary_source,
                        source_info,
                        location={"description": "scenario page"},
                        excerpt=description or title,
                    )
                ]
                if primary_source
                else []
            )
            for rel_title in fm.get("concept_titles") or []:
                target = resolve_concept(str(rel_title))
                builder.add_node("Concept", target["id"], target["title"], {"stub": True})
                builder.add_edge(
                    "SCENARIO_INVOLVES",
                    "Scenario",
                    scenario_id,
                    "Concept",
                    target["id"],
                    evidence=rel_evidence,
                    source_id=primary_source,
                    metadata={"page_id": page_id},
                )
            for rel_title in fm.get("procedure_titles") or []:
                target = resolve_procedure(str(rel_title))
                builder.add_node("Procedure", target["id"], target["title"], {"stub": True})
                builder.add_edge(
                    "SCENARIO_USES_PROCEDURE",
                    "Scenario",
                    scenario_id,
                    "Procedure",
                    target["id"],
                    evidence=rel_evidence,
                    source_id=primary_source,
                    metadata={"page_id": page_id},
                )
            for ref in fm.get("regulation_ids") or []:
                reg = resolve_regulation(str(ref))
                builder.add_node("Regulation", reg["id"], reg["title"], {"stub": True})
                builder.add_edge(
                    "SCENARIO_GOVERNED_BY",
                    "Scenario",
                    scenario_id,
                    "Regulation",
                    reg["id"],
                    evidence=rel_evidence,
                    source_id=primary_source,
                    metadata={"page_id": page_id, "regulation_name": reg["title"]},
                )
            for code in _jurisdiction_codes(fm.get("jurisdiction")):
                jid = _add_jurisdiction(builder, code, rel_evidence, primary_source, {"page_id": page_id})
                builder.add_edge(
                    "SCENARIO_APPLIES_IN",
                    "Scenario",
                    scenario_id,
                    "Jurisdiction",
                    jid,
                    evidence=rel_evidence,
                    source_id=primary_source,
                    metadata={"page_id": page_id, "jurisdiction": code},
                )
            for claim in claims:
                _add_claim(builder, claim, "ABOUT_SCENARIO", "Scenario", scenario_id, source_info, page_id, page_type)

        result[page_id] = builder.as_dict()
    return result


# ---------------------------------------------------------------------------
# Wiki 分块 / 嵌入行
# ---------------------------------------------------------------------------


def _clean_body(body: str) -> str:
    return _COMMENT_RE.sub("", body or "").strip()


def _paragraphs_with_headings(body: str, default_heading: str) -> list[tuple[str, str]]:
    blocks: list[tuple[str, str]] = []
    current_heading = default_heading
    buffer: list[str] = []

    def flush() -> None:
        nonlocal buffer
        text = "\n".join(buffer).strip()
        if text:
            blocks.append((current_heading, text))
        buffer = []

    for raw_line in body.splitlines():
        line = raw_line.rstrip()
        heading_match = re.match(r"^(#{1,6})\s+(.*)$", line.strip())
        if heading_match:
            flush()
            current_heading = heading_match.group(2).strip() or current_heading
            blocks.append((current_heading, line.strip()))
            continue
        if not line.strip():
            flush()
            continue
        buffer.append(line)
    flush()
    return blocks


def _split_text(text: str, size: int, overlap: int) -> list[str]:
    if len(text) <= size:
        return [text]
    step = max(1, size - max(0, overlap))
    pieces: list[str] = []
    start = 0
    while start < len(text):
        piece = text[start : start + size].strip()
        if piece:
            pieces.append(piece)
        if start + size >= len(text):
            break
        start += step
    return pieces


def chunk_page_text(record: dict[str, Any], *, chunk_size: int = 900, chunk_overlap: int = 100) -> list[dict[str, Any]]:
    """将 Wiki 页面拆分为稳定、可定位的分块。

    编译器拥有的 ``okw:generated`` 块与人工维护正文分别分块，避免把人工编写
    内容与生成内容混入同一分块而无法区分来源。只有当分块完全来自人工维护
    片段、且含标题/注释之外的实质文字时，``authored`` 才为真。
    """
    raw_body = record.get("body") or ""
    title = str(record.get("title") or record.get("page_id"))
    section = record.get("page_type") or "page"
    chunks: list[dict[str, Any]] = []

    def emit(text: str, heading: str, authored: bool) -> None:
        if not text:
            return
        chunks.append(
            {
                "text": text,
                "authored": authored,
                "location": {"heading": heading, "section": section},
            }
        )

    for span_text, authored_span in split_generated_spans(raw_body):
        span_authored = bool(authored_span)
        cleaned = _clean_body(span_text)
        if not cleaned.strip():
            continue
        blocks = _paragraphs_with_headings(cleaned, title)
        current_parts: list[str] = []
        current_len = 0
        current_heading = title

        def flush() -> None:
            nonlocal current_parts, current_len
            if not current_parts:
                return
            text = "\n\n".join(current_parts).strip()
            if text:
                authored = span_authored and has_substantive_authored_text(text)
                emit(text, current_heading, authored)
            current_parts = []
            current_len = 0

        for heading, block in blocks:
            if len(block) > chunk_size:
                flush()
                for piece in _split_text(block, chunk_size, chunk_overlap):
                    authored = span_authored and has_substantive_authored_text(piece)
                    emit(piece, heading, authored)
                continue
            added = len(block) + (2 if current_parts else 0)
            if current_parts and current_len + added > chunk_size:
                flush()
            if not current_parts:
                current_heading = heading
            current_parts.append(block)
            current_len += added
        flush()
    return chunks


def _page_embedding_text(record: dict[str, Any]) -> str:
    fm = record.get("frontmatter") or {}
    parts = [
        str(record.get("title") or ""),
        str(record.get("page_type") or ""),
        str(fm.get("summary") or fm.get("description") or ""),
        " ".join(str(a) for a in (fm.get("aliases") or [])),
        " ".join(str(t) for t in (fm.get("tags") or [])),
        " ".join(str(c.get("text") or "") for c in (record.get("claims") or [])[:12]),
        _clean_body(record.get("body") or ""),
    ]
    return " ".join(p for p in parts if p)[:8000]


def _wiki_rows(
    record: dict[str, Any],
    *,
    chunk_size: int,
    chunk_overlap: int,
    source_info: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
    """返回 (page_row, chunk_rows, embedding_texts)，不含向量。"""
    page_id = record["page_id"]
    page_type = record.get("page_type") or "page"
    fm = record.get("frontmatter") or {}
    title = str(record.get("title") or page_id)
    path = str(record.get("path") or f"{page_id}.md")
    validity = record.get("validity") or _validity_from_fm(fm)
    source_id = fm.get("source_id")
    if not source_id and page_type in {"concept", "procedure", "scenario"}:
        source_ids = [s for s in (fm.get("source_ids") or []) if s]
        if len(source_ids) == 1:
            source_id = source_ids[0]
    info = source_info.get(str(source_id) or "", {})
    embed_text = _page_embedding_text(record)
    page_row = {
        "page_id": page_id,
        "path": path,
        "page_type": page_type,
        "title": title,
        "text": _clean_body(record.get("body") or "")[:4000],
    }
    chunk_rows: list[dict[str, Any]] = []
    embed_texts: list[str] = [embed_text]
    for chunk in chunk_page_text(record, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
        location = chunk["location"]
        chunk_id = stable_wiki_chunk_id(page_id, _canonical(location), chunk["text"])
        authored = bool(chunk.get("authored"))
        chunk_rows.append(
            {
                "chunk_id": chunk_id,
                "page_id": page_id,
                "page_type": page_type,
                "source_id": str(source_id) if source_id else None,
                "source_title": info.get("title") or ((fm.get("regulation_title") or title) if page_type == "source" else title),
                "regulation_name": info.get("regulation_name") or ((fm.get("regulation_title") or title) if page_type == "source" else title),
                "provision_number": None,
                "official_url": info.get("official_url") or fm.get("official_url"),
                "wiki_page": page_id,
                "text": chunk["text"],
                "location": _canonical(location),
                "validity": _canonical(validity),
                "metadata": _canonical(
                    {
                        "channel": "wiki",
                        "page_id": page_id,
                        "page_type": page_type,
                        "title": title,
                        "heading": location.get("heading"),
                        "authored": authored,
                    }
                ),
            }
        )
        embed_texts.append(f"{title}\n\n{chunk['text']}")
    return page_row, chunk_rows, embed_texts


def _source_chunk_rows(
    doc: dict[str, Any],
    chunks: list[dict[str, Any]],
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    source_id = doc["source_id"]
    if str(doc.get("parse_status") or "").lower() == "failed":
        return [], []
    rows: list[dict[str, Any]] = []
    texts: list[str] = []
    validity = doc.get("validity") or {
        "status": normalize_validity_status(doc.get("validity_status")),
        "effective_from": doc.get("effective_from"),
        "effective_to": doc.get("effective_to"),
    }
    for chunk in chunks:
        text = str(chunk.get("text") or "").strip()
        if not text:
            continue
        chunk_id = str(chunk.get("chunk_id") or f"{source_id}-{len(rows)}")
        location = chunk.get("location") or {"description": "document"}
        provision_number = chunk.get("provision_number")
        rows.append(
            {
                "chunk_id": chunk_id,
                "source_id": source_id,
                "source_title": doc.get("title") or source_id,
                "regulation_name": doc.get("regulation_name") or doc.get("title") or source_id,
                "provision_number": provision_number,
                "official_url": doc.get("official_url"),
                "wiki_page": f"sources/{source_id}",
                "text": text,
                "location": _canonical(location),
                "validity": _canonical(validity),
                "metadata": _canonical(
                    {
                        "channel": "source",
                        "source_id": source_id,
                        "ordinal": chunk.get("ordinal"),
                        "heading": chunk.get("heading"),
                        "ocr": bool(chunk.get("ocr")),
                    }
                ),
            }
        )
        texts.append(f"{doc.get('title') or source_id}\n\n{text}")
    return rows, texts


# ---------------------------------------------------------------------------
# 索引投影器
# ---------------------------------------------------------------------------


@dataclass
class IndexProjector:
    settings: Any
    index_dir: Path
    wiki_dir: Path | None = None
    sources_dir: Path | None = None
    manifest_path: Path | None = None
    embedder: Embedder | None = None
    wiki_revision: str = ""
    index_version: str | None = None

    def __post_init__(self) -> None:
        self.index_dir = Path(self.index_dir)
        self.wiki_dir = Path(self.wiki_dir) if self.wiki_dir else self.settings.wiki_path
        self.sources_dir = Path(self.sources_dir) if self.sources_dir else self.settings.sources_path
        self.manifest_path = (
            Path(self.manifest_path)
            if self.manifest_path
            else (self.sources_dir.parent / "manifests" / "imports.json")
        )
        self.embedder = self.embedder or build_embedder(self.settings)

    # --- 辅助函数 ----------------------------------------------------------
    def _embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.embedder.embed(texts)  # type: ignore[union-attr]
        if len(vectors) != len(texts):
            raise ProjectionFailure(
                f"嵌入器为 {len(texts)} 段文本返回了 {len(vectors)} 个向量", stage="projection"
            )
        return vectors

    def _load_corpus(self) -> Corpus:
        try:
            return load_corpus(
                self.settings,
                wiki_dir=self.wiki_dir,
                sources_dir=self.sources_dir,
                manifest_path=self.manifest_path,
            )
        except WikiValidationError:
            raise
        except ProjectionFailure:
            raise
        except Exception as exc:
            raise ProjectionFailure(f"加载用于投影的 Wiki/来源语料失败：{exc}", stage="projection") from exc

    def _base_meta(self, corpus: Corpus, *, index_version: str, wiki_revision: str, built_at: str, graph_engine: str, vector_engine: str) -> dict[str, Any]:
        embedder_info = dict(self.embedder.info)  # type: ignore[union-attr]
        page_types: dict[str, int] = {}
        for record in corpus.pages.values():
            page_types[record.get("page_type") or "unknown"] = page_types.get(record.get("page_type") or "unknown", 0) + 1
        ontology_meta: dict[str, Any] = {}
        active_path = getattr(self.settings, "ontologies_path", None)
        if active_path is not None:
            try:
                raw_active = json.loads((active_path / "active.json").read_text(encoding="utf-8"))
            except (FileNotFoundError, OSError, ValueError):
                raw_active = {}
            if isinstance(raw_active, dict):
                if isinstance(raw_active.get("ontology_id"), str):
                    ontology_meta["scenario_ontology_id"] = raw_active["ontology_id"]
                if isinstance(raw_active.get("version"), str):
                    ontology_meta["scenario_ontology_version"] = raw_active["version"]
        return {
            "index_version": index_version,
            "wiki_revision": wiki_revision or "",
            "wiki_revision_short": (wiki_revision or "")[:7],
            "ontology_version": ONTOLOGY_VERSION,
            "wiki_schema_version": WIKI_SCHEMA_VERSION,
            "compiler_version": COMPILER_VERSION,
            **ontology_meta,
            "built_at": built_at,
            "graph_store": "ladybugdb",
            "vector_store": "lancedb",
            "graph_store_engine": graph_engine,
            "vector_store_engine": vector_engine,
            "embedding": embedder_info,
            "embedding_provider": embedder_info.get("provider") or self.settings.embedding_provider,
            "embedding_model": embedder_info.get("model") or self.settings.embedding_model,
            "embedding_dimension": self.embedder.dimension,  # type: ignore[union-attr]
            "chunk_size": self.settings.chunk_size,
            "chunk_overlap": self.settings.chunk_overlap,
            "chunking": {
                "chunk_size": self.settings.chunk_size,
                "chunk_overlap": self.settings.chunk_overlap,
                "unit": "characters",
                "wiki": "paragraph-pack",
                "source": "parser-blocks",
            },
            "vector_backend": "lancedb",
            "document_count": len(corpus.source_docs),
            "wiki_page_count": len(corpus.pages),
            "page_types": page_types,
            "source_ids": [doc["source_id"] for doc in corpus.source_docs],
        }

    def _write_snapshots(self, corpus: Corpus) -> None:
        pages_list = [corpus.pages[key] for key in sorted(corpus.pages, key=lambda k: corpus.pages[k].get("path") or k)]
        _write_json(self.index_dir / "pages.json", {"pages": pages_list})
        _write_json(self.index_dir / "sources.json", {"sources": corpus.source_docs})

    # --- 全量重建 -----------------------------------------------------
    def rebuild(
        self,
        *,
        wiki_revision: str | None = None,
        index_version: str | None = None,
        extra_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        revision = wiki_revision if wiki_revision is not None else self.wiki_revision
        version = index_version or self.index_version or make_index_version(revision)
        corpus = self._load_corpus()
        source_info = _source_info_from_pages(corpus.pages)
        graph_data = project_page_graphs(corpus.pages)

        # 构建到同级暂存目录，并且仅在所有投影和快照都成功后
        # 才进行替换，因此失败绝不会用部分输出替换
        # 先前的完整索引。
        target = self.index_dir
        stage = _staging_dir(target)
        stage.mkdir(parents=True, exist_ok=True)
        original_dir = self.index_dir
        self.index_dir = stage
        success = False
        try:
            # 图投影。
            with GraphStore(self.index_dir / "graph.lbug") as graph:
                for page_id in sorted(graph_data):
                    graph.replace_page(page_id, graph_data[page_id]["nodes"], graph_data[page_id]["edges"])
                graph_counts = graph.counts()
                graph_engine = graph.engine_label

            # 向量投影。
            vectors = VectorStore(self.index_dir / "vectors", dimension=self.embedder.dimension)  # type: ignore[union-attr]
            vectors.reset()
            page_rows: list[dict[str, Any]] = []
            page_texts: list[str] = []
            chunk_rows: list[dict[str, Any]] = []
            chunk_texts: list[str] = []
            for page_id in sorted(corpus.pages):
                page_row, page_chunks, texts = _wiki_rows(
                    corpus.pages[page_id],
                    chunk_size=self.settings.chunk_size,
                    chunk_overlap=self.settings.chunk_overlap,
                    source_info=source_info,
                )
                page_rows.append(page_row)
                page_texts.append(texts[0])
                chunk_rows.extend(page_chunks)
                chunk_texts.extend(texts[1:])
            page_vectors = self._embed(page_texts)
            for row, vector in zip(page_rows, page_vectors):
                row["vector"] = vector
            chunk_vectors = self._embed(chunk_texts)
            for row, vector in zip(chunk_rows, chunk_vectors):
                row["vector"] = vector
            vectors.add_wiki_pages(page_rows)
            vectors.add_wiki_chunks(chunk_rows)

            source_rows: list[dict[str, Any]] = []
            source_texts: list[str] = []
            for doc in corpus.source_docs:
                rows, texts = _source_chunk_rows(
                    doc,
                    corpus.source_chunks.get(doc["source_id"], []),
                    chunk_size=self.settings.chunk_size,
                    chunk_overlap=self.settings.chunk_overlap,
                )
                source_rows.extend(rows)
                source_texts.extend(texts)
            source_vectors = self._embed(source_texts)
            for row, vector in zip(source_rows, source_vectors):
                row["vector"] = vector
            vectors.add_source_chunks(source_rows)
            vector_counts = vectors.counts()
            vector_engine = vectors.engine_label
            vectors.close()

            self._write_snapshots(corpus)

            meta = self._base_meta(
                corpus,
                index_version=version,
                wiki_revision=revision,
                built_at=utcnow_iso(),
                graph_engine=graph_engine,
                vector_engine=vector_engine,
            )
            meta.update(
                {
                    "wiki_chunk_count": vector_counts.get("wiki_chunks", 0),
                    "source_chunk_count": vector_counts.get("source_chunks", 0),
                    "wiki_page_vector_count": vector_counts.get("wiki_pages", 0),
                    "graph_node_count": graph_counts["nodes"],
                    "graph_edge_count": graph_counts["edges"],
                    "graph_nodes_by_type": graph_counts["nodes_by_type"],
                    "last_update": {
                        "mode": "rebuild",
                        "updated_at": meta["built_at"],
                        "changed_pages": sorted(corpus.pages),
                        "removed_pages": [],
                        "changed_sources": [doc["source_id"] for doc in corpus.source_docs],
                        "removed_sources": [],
                    },
                }
            )
            if extra_meta:
                meta.update(extra_meta)
            _write_json(self.index_dir / "meta.json", meta)
            success = True
        finally:
            self.index_dir = original_dir
            if not success:
                shutil.rmtree(stage, ignore_errors=True)
        try:
            _publish_staging(stage, target)
        except BaseException:
            shutil.rmtree(stage, ignore_errors=True)
            raise
        return meta

    # --- 增量更新 ----------------------------------------------
    def _validate_existing_index(self) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        meta_path = self.index_dir / "meta.json"
        old_meta = _load_json(meta_path, {})
        if not isinstance(old_meta, dict):
            old_meta = {}
        pages_path = self.index_dir / "pages.json"
        sources_path = self.index_dir / "sources.json"
        if not pages_path.exists() or not sources_path.exists():
            raise ProjectionFailure(
                "现有索引缺少 pages.json/sources.json 快照；需要执行全量重建",
                stage="projection",
            )
        try:
            old_pages_raw = json.loads(pages_path.read_text(encoding="utf-8"))
            old_sources_raw = json.loads(sources_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ProjectionFailure(
                f"现有索引快照不可读：{exc}；需要执行全量重建",
                stage="projection",
            ) from exc
        old_pages_list = old_pages_raw.get("pages", []) if isinstance(old_pages_raw, dict) else []
        old_sources_list = old_sources_raw.get("sources", []) if isinstance(old_sources_raw, dict) else []
        old_pages: dict[str, dict[str, Any]] = {}
        for item in old_pages_list:
            if isinstance(item, dict):
                pid = _canonical_page_id(item.get("page_id") or item.get("path"))
                if pid:
                    record = dict(item)
                    record["page_id"] = pid
                    old_pages[pid] = record
        old_sources: dict[str, dict[str, Any]] = {}
        for item in old_sources_list:
            if isinstance(item, dict) and item.get("source_id"):
                old_sources[str(item["source_id"])] = item
        vectors_dir = self.index_dir / "vectors"
        if not vectors_dir.exists():
            raise ProjectionFailure(
                "现有索引缺少向量投影目录；需要执行全量重建",
                stage="projection",
            )
        validator = VectorStore(vectors_dir, dimension=self.embedder.dimension)  # type: ignore[union-attr]
        try:
            missing_tables = validator.missing_tables()
        finally:
            validator.close()
        if missing_tables:
            raise ProjectionFailure(
                "现有向量投影缺少表："
                + ", ".join(missing_tables)
                + "；拒绝发布不完整的索引（请执行全量重建）",
                stage="projection",
            )
        return old_meta, old_pages, old_sources

    def update(
        self,
        *,
        wiki_revision: str | None = None,
        index_version: str | None = None,
        changed_page_ids: list[str] | None = None,
        removed_page_ids: list[str] | None = None,
        changed_source_ids: list[str] | None = None,
        removed_source_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """增量更新索引，删除/替换过期记录。

        若不存在现有索引，则回退到 :meth:`rebuild`。
        """
        meta_path = self.index_dir / "meta.json"
        if not meta_path.exists() or not (self.index_dir / "graph.lbug").exists():
            return self.rebuild(wiki_revision=wiki_revision, index_version=index_version)
        old_meta, old_pages, old_sources = self._validate_existing_index()

        corpus = self._load_corpus()
        source_info = _source_info_from_pages(corpus.pages)
        graph_data = project_page_graphs(corpus.pages)

        old_hashes = {pid: _sha(record) for pid, record in old_pages.items()}
        new_hashes = {pid: _sha(record) for pid, record in corpus.pages.items()}
        diff_changed = {pid for pid in corpus.pages if old_hashes.get(pid) != new_hashes[pid]}
        diff_removed = {pid for pid in old_pages if pid not in corpus.pages}
        changed = set(diff_changed)
        removed = set(diff_removed)
        if changed_page_ids is not None:
            explicit_changed = {_canonical_page_id(pid) for pid in changed_page_ids}
            changed = {pid for pid in explicit_changed if pid in corpus.pages} | changed
        if removed_page_ids is not None:
            explicit_removed = {_canonical_page_id(pid) for pid in removed_page_ids}
            removed = {pid for pid in explicit_removed if pid not in corpus.pages} | removed
        changed -= removed

        old_source_hashes = {sid: str(doc.get("chunks_hash") or "") for sid, doc in old_sources.items()}
        new_source_hashes = {doc["source_id"]: str(doc.get("chunks_hash") or "") for doc in corpus.source_docs}
        diff_changed_sources = {
            sid for sid, digest in new_source_hashes.items() if old_source_hashes.get(sid) != digest
        }
        diff_removed_sources = {sid for sid in old_sources if sid not in new_source_hashes}
        changed_sources = set(diff_changed_sources)
        removed_sources = set(diff_removed_sources)
        if changed_source_ids is not None:
            changed_sources = {sid for sid in changed_source_ids if sid in new_source_hashes} | changed_sources
        if removed_source_ids is not None:
            removed_sources = {sid for sid in removed_source_ids if sid not in new_source_hashes} | removed_sources
        changed_sources -= removed_sources

        # 在暂存副本上工作，使任何失败都保持先前的完整索引
        # 不变，成功后再进行替换。
        target = self.index_dir
        stage = _staging_dir(target)
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
        shutil.copytree(target, stage)
        original_dir = self.index_dir
        self.index_dir = stage
        success = False
        try:
            # 图：仅替换/删除变更和移除的页面。
            with GraphStore(self.index_dir / "graph.lbug") as graph:
                for page_id in sorted(changed):
                    graph.replace_page(page_id, graph_data[page_id]["nodes"], graph_data[page_id]["edges"])
                for page_id in sorted(removed):
                    graph.delete_page(page_id)
                graph_counts = graph.counts()
                graph_engine = graph.engine_label

            # 向量：对比来源分块与 Wiki 行。
            vectors = VectorStore(self.index_dir / "vectors", dimension=self.embedder.dimension)  # type: ignore[union-attr]
            missing_after_copy = vectors.missing_tables()
            if missing_after_copy:
                vectors.close()
                raise ProjectionFailure(
                    "暂存向量投影缺少表："
                    + ", ".join(missing_after_copy)
                    + "；拒绝发布不完整的索引",
                    stage="projection",
                )

            if removed:
                vectors.delete_pages(sorted(removed))
            if changed:
                vectors.delete_pages(sorted(changed))
                page_rows: list[dict[str, Any]] = []
                page_texts: list[str] = []
                chunk_rows: list[dict[str, Any]] = []
                chunk_texts: list[str] = []
                for page_id in sorted(changed):
                    page_row, page_chunks, texts = _wiki_rows(
                        corpus.pages[page_id],
                        chunk_size=self.settings.chunk_size,
                        chunk_overlap=self.settings.chunk_overlap,
                        source_info=source_info,
                    )
                    page_rows.append(page_row)
                    page_texts.append(texts[0])
                    chunk_rows.extend(page_chunks)
                    chunk_texts.extend(texts[1:])
                for row, vector in zip(page_rows, self._embed(page_texts)):
                    row["vector"] = vector
                for row, vector in zip(chunk_rows, self._embed(chunk_texts)):
                    row["vector"] = vector
                vectors.add_wiki_pages(page_rows)
                vectors.add_wiki_chunks(chunk_rows)

            if removed_sources:
                vectors.delete_sources(sorted(removed_sources))
            if changed_sources:
                vectors.delete_sources(sorted(changed_sources))
                docs_by_id = {doc["source_id"]: doc for doc in corpus.source_docs}
                source_rows: list[dict[str, Any]] = []
                source_texts: list[str] = []
                for sid in sorted(changed_sources):
                    rows, texts = _source_chunk_rows(
                        docs_by_id[sid],
                        corpus.source_chunks.get(sid, []),
                        chunk_size=self.settings.chunk_size,
                        chunk_overlap=self.settings.chunk_overlap,
                    )
                    source_rows.extend(rows)
                    source_texts.extend(texts)
                for row, vector in zip(source_rows, self._embed(source_texts)):
                    row["vector"] = vector
                vectors.add_source_chunks(source_rows)

            vector_counts = vectors.counts()
            vector_engine = vectors.engine_label
            vectors.close()
            self._write_snapshots(corpus)

            updated_at = utcnow_iso()
            if wiki_revision is not None:
                revision = wiki_revision
            elif self.wiki_revision:
                revision = self.wiki_revision
            else:
                revision = old_meta.get("wiki_revision") or ""
            version = (
                index_version
                or self.index_version
                or old_meta.get("index_version")
                or make_index_version(revision)
            )
            meta = self._base_meta(
                corpus,
                index_version=version,
                wiki_revision=revision,
                built_at=old_meta.get("built_at") or updated_at,
                graph_engine=graph_engine,
                vector_engine=vector_engine,
            )
            meta.update(
                {
                    "wiki_chunk_count": vector_counts.get("wiki_chunks", 0),
                    "source_chunk_count": vector_counts.get("source_chunks", 0),
                    "wiki_page_vector_count": vector_counts.get("wiki_pages", 0),
                    "graph_node_count": graph_counts["nodes"],
                    "graph_edge_count": graph_counts["edges"],
                    "graph_nodes_by_type": graph_counts["nodes_by_type"],
                    "updated_at": updated_at,
                    "last_update": {
                        "mode": "incremental",
                        "updated_at": updated_at,
                        "changed_pages": sorted(changed),
                        "removed_pages": sorted(removed),
                        "changed_sources": sorted(changed_sources),
                        "removed_sources": sorted(removed_sources),
                    },
                }
            )
            _write_json(self.index_dir / "meta.json", meta)
            success = True
        finally:
            self.index_dir = original_dir
            if not success:
                shutil.rmtree(stage, ignore_errors=True)
        try:
            _publish_staging(stage, target)
        except BaseException:
            shutil.rmtree(stage, ignore_errors=True)
            raise
        return meta


def build_index(
    settings: Any,
    index_dir: str | Path,
    *,
    wiki_revision: str = "",
    index_version: str | None = None,
    embedder: Embedder | None = None,
    wiki_dir: Path | None = None,
    sources_dir: Path | None = None,
    manifest_path: Path | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """将图 + 向量投影全量重建到 ``index_dir``。"""
    projector = IndexProjector(
        settings,
        Path(index_dir),
        wiki_dir=wiki_dir,
        sources_dir=sources_dir,
        manifest_path=manifest_path,
        embedder=embedder,
        wiki_revision=wiki_revision,
        index_version=index_version,
    )
    return projector.rebuild(extra_meta=extra_meta)


def update_index(
    settings: Any,
    index_dir: str | Path,
    *,
    wiki_revision: str | None = None,
    index_version: str | None = None,
    embedder: Embedder | None = None,
    wiki_dir: Path | None = None,
    sources_dir: Path | None = None,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """对现有索引目录执行增量更新。"""
    projector = IndexProjector(
        settings,
        Path(index_dir),
        wiki_dir=wiki_dir,
        sources_dir=sources_dir,
        manifest_path=manifest_path,
        embedder=embedder,
        wiki_revision=wiki_revision or "",
        index_version=index_version,
    )
    return projector.update(wiki_revision=wiki_revision, index_version=index_version)
