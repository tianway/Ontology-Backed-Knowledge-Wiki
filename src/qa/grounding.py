"""问答检索与答案校验共用的来源文本证据支撑辅助方法。

Wiki 与原始来源快照必须在实际条款、段落、字符区间、分块和摘录上保持一致。
这些辅助方法只检查文本和元数据，绝不修改来源数据，也不对检索结果重排。
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Iterable

_CN_DIGITS = {
    "零": 0,
    "〇": 0,
    "○": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000}
_CN_NUM = "0-9０-９零〇○一二两三四五六七八九十百千万"
_CN_PROVISION_RE = re.compile(
    rf"^第\s*([{_CN_NUM}]+)\s*条(?:\s*之\s*([{_CN_NUM}]+))?$"
)
_ARTICLE_PROVISION_RE = re.compile(r"^(?:article|art\.?)\s*([0-9]+)\s*([a-z])?$", re.IGNORECASE)
_PLAIN_PROVISION_RE = re.compile(r"^([0-9]+)(?:\.([0-9]+))?$")
_SOURCE_MARKER_RE = re.compile(
    rf"(?m)^[ \t\u3000]*(?:#{{1,6}}[ \t]*)?"
    rf"(?P<cn>第\s*[{_CN_NUM}]+\s*条(?:\s*之\s*[{_CN_NUM}]+)?)"
    rf"|(?P<en>(?:article|art\.?)\s*[0-9]+[a-z]?)(?![a-z0-9])",
    re.IGNORECASE,
)
_SOURCE_HEADING_RE = re.compile(
    rf"(?m)^[ \t\u3000]*(?:#{{1,6}}[ \t]*)?"
    rf"(?:第\s*[{_CN_NUM}]+\s*[编章节分]|(?:chapter|section|part)\b)",
    re.IGNORECASE,
)
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_ws(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def normalize_match_text(value: Any) -> str:
    return _WHITESPACE_RE.sub(" ", unicodedata.normalize("NFKC", str(value or ""))).strip()


def _cn_numeral_to_int(raw: str) -> int | None:
    text = unicodedata.normalize("NFKC", str(raw or "")).strip()
    if not text:
        return None
    if text.isdigit():
        return int(text)
    total = 0
    section = 0
    number = 0
    saw_digit = False
    for ch in text:
        if ch in _CN_DIGITS:
            number = _CN_DIGITS[ch]
            saw_digit = True
        elif ch in _CN_UNITS:
            unit = _CN_UNITS[ch]
            if number == 0 and (ch == "十" or saw_digit is False):
                number = 1
            section += number * unit
            number = 0
            saw_digit = True
        elif ch in {"万", "萬"}:
            section += number
            if section == 0:
                section = 1
            total += section * 10000
            section = 0
            number = 0
            saw_digit = True
        else:
            return None
    if not saw_digit:
        return None
    return total + section + number


def canonical_provision_number(value: Any) -> str | None:
    """规范化键，使 第一条 / 第1条 / Article 1 / 第九百九十九条 可以相等比较。"""
    if value is None:
        return None
    text = unicodedata.normalize("NFKC", str(value)).strip()
    if not text:
        return None
    match = _CN_PROVISION_RE.match(text)
    if match:
        base = _cn_numeral_to_int(match.group(1))
        if base is None:
            return None
        suffix = ""
        if match.group(2):
            sub = _cn_numeral_to_int(match.group(2))
            if sub is None:
                return None
            suffix = f".{sub}"
        return f"{base}{suffix}"
    match = _ARTICLE_PROVISION_RE.match(text)
    if match:
        return f"{int(match.group(1))}{(match.group(2) or '').lower()}"
    match = _PLAIN_PROVISION_RE.match(text)
    if match:
        return (
            f"{int(match.group(1))}.{int(match.group(2))}"
            if match.group(2)
            else str(int(match.group(1)))
        )
    return None


def excerpt_starts_in_paragraph(excerpt_norm: str, paragraph_norm: str) -> bool:
    """仅当摘录起始于所引用段落内部时才返回 True。

    若所引用段落是跨段摘录的第一段，则允许多段摘录；起始于后续段落的摘录永远不匹配。
    """
    if not excerpt_norm or not paragraph_norm:
        return False
    if excerpt_norm in paragraph_norm or paragraph_norm in excerpt_norm:
        return True
    for index in range(1, len(paragraph_norm)):
        suffix = paragraph_norm[index:]
        if len(suffix) < 4:
            continue
        if excerpt_norm.startswith(suffix):
            return True
    return False


@dataclass(frozen=True)
class GroundingProblem:
    code: str
    message: str


@dataclass
class EvidenceAlignment:
    ok: bool
    problems: list[GroundingProblem] = field(default_factory=list)
    effective_key: str | None = None
    excerpt_original: bool = False
    provision_exists: bool | None = None
    raw_norm: str = ""

    def reasons(self) -> list[str]:
        return [p.code for p in self.problems]


@dataclass
class SourceTextIndex:
    text: str
    raw_norm: str
    paragraphs: list[tuple[int, int, str]]
    paragraph_provisions: list[set[str]]
    provision_spans: dict[str, list[tuple[int, int]]]

    @classmethod
    def build(cls, text: str) -> "SourceTextIndex":
        paragraphs: list[tuple[int, int, str]] = []
        pos = 0
        for match in re.finditer(r"\n\s*\n+", text):
            segment = text[pos : match.start()]
            if segment != "":
                paragraphs.append((pos, match.start(), normalize_match_text(segment)))
            pos = match.end()
        tail = text[pos:]
        if tail != "":
            paragraphs.append((pos, len(text), normalize_match_text(tail)))

        markers: list[tuple[int, str]] = []
        for match in _SOURCE_MARKER_RE.finditer(text):
            raw_key = match.group("cn") or match.group("en")
            key = canonical_provision_number(raw_key)
            if key:
                markers.append((match.start(), key))
        headings = [m.start() for m in _SOURCE_HEADING_RE.finditer(text)]
        boundaries = sorted({start for start, _ in markers} | set(headings))

        provision_spans: dict[str, list[tuple[int, int]]] = {}
        for start, key in markers:
            end = len(text)
            for boundary in boundaries:
                if boundary > start:
                    end = boundary
                    break
            provision_spans.setdefault(key, []).append((start, end))

        paragraph_provisions: list[set[str]] = []
        for p_start, p_end, _ in paragraphs:
            keys: set[str] = set()
            for start, key in markers:
                span_end = len(text)
                for boundary in boundaries:
                    if boundary > start:
                        span_end = boundary
                        break
                if start < p_end and p_start < span_end:
                    keys.add(key)
            paragraph_provisions.append(keys)
        return cls(
            text=text,
            raw_norm=normalize_match_text(text),
            paragraphs=paragraphs,
            paragraph_provisions=paragraph_provisions,
            provision_spans=provision_spans,
        )

    def spans_for(self, key: str | None) -> list[tuple[int, int]]:
        if not key:
            return []
        return self.provision_spans.get(key, [])

    def raw_span(self, start: int, end: int) -> str:
        return self.text[start:end]

    def normalized_span(self, start: int, end: int) -> str:
        return normalize_match_text(self.text[start:end])

    def excerpt_in_provision(self, excerpt_norm: str, key: str) -> bool:
        if not excerpt_norm:
            return False
        return any(
            excerpt_norm in self.normalized_span(start, end)
            for start, end in self.spans_for(key)
        )

    def paragraph_at(self, offset: int) -> int | None:
        for index, (start, end, _) in enumerate(self.paragraphs, start=1):
            if start <= offset < end or (offset == end and start == end):
                return index
        return None

    def paragraph_text(self, paragraph: int) -> str | None:
        if paragraph < 1 or paragraph > len(self.paragraphs):
            return None
        start, end, _ = self.paragraphs[paragraph - 1]
        return self.text[start:end].strip()


@lru_cache(maxsize=64)
def get_source_index(text: str) -> SourceTextIndex:
    return SourceTextIndex.build(text)


def _as_int(value: Any) -> tuple[bool, int | None]:
    """返回 (valid, int_value)。None/空白视为有效且无值。"""
    if value in (None, ""):
        return True, None
    if isinstance(value, bool):
        return False, None
    if isinstance(value, int):
        return True, value
    if isinstance(value, float) and value.is_integer():
        return True, int(value)
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return True, int(value.strip())
    return False, None


def align_evidence_to_source(
    raw_text: str,
    *,
    excerpt: str | None,
    provision_number: Any = None,
    location: dict[str, Any] | None = None,
    check_excerpt: bool = True,
    index: SourceTextIndex | None = None,
) -> EvidenceAlignment:
    """检查条款/位置/摘录是否都指向同一来源文本。

    当 ``check_excerpt`` 为 False 时，摘录被视为 Wiki 衍生上下文；
    只检查所声明条款/位置本身的有效性。
    """
    index = index or get_source_index(raw_text)
    location = dict(location or {})
    problems: list[GroundingProblem] = []
    excerpt_norm = normalize_match_text(excerpt or "")
    excerpt_original = bool(excerpt_norm) and excerpt_norm in index.raw_norm if index.raw_norm else False

    ev_raw = str(provision_number).strip() if provision_number not in (None, "") else ""
    loc_prov_raw = str(location.get("provision_number")).strip() if location.get("provision_number") not in (None, "") else ""
    heading_raw = str(location.get("heading")).strip() if location.get("heading") not in (None, "") else ""

    ev_key = canonical_provision_number(ev_raw) if ev_raw else None
    if ev_raw and ev_key is None:
        problems.append(
            GroundingProblem(
                "invalid_provision_number",
                f"无法识别的 provision_number {ev_raw!r}",
            )
        )
    loc_key = canonical_provision_number(loc_prov_raw) if loc_prov_raw else None
    if loc_prov_raw and loc_key is None:
        problems.append(
            GroundingProblem(
                "invalid_location_provision_number",
                f"无法识别的 location.provision_number {loc_prov_raw!r}",
            )
        )
    heading_key = canonical_provision_number(heading_raw) if heading_raw else None

    if ev_key and loc_key and ev_key != loc_key:
        problems.append(
            GroundingProblem(
                "provision_conflict",
                f"location.provision_number {loc_prov_raw!r} 与 "
                f"provision_number {ev_raw!r} 冲突",
            )
        )
    if heading_key and (ev_key or loc_key) and heading_key not in {k for k in (ev_key, loc_key) if k}:
        problems.append(
            GroundingProblem(
                "heading_provision_conflict",
                f"location.heading {heading_raw!r} 与所声明的条款冲突",
            )
        )
    effective_key = ev_key or loc_key or heading_key

    spans: list[tuple[int, int]] = []
    provision_exists: bool | None = None
    if effective_key:
        spans = index.spans_for(effective_key)
        provision_exists = bool(spans)
        if not spans:
            problems.append(
                GroundingProblem(
                    "provision_not_found",
                    f"provision_number {ev_raw or loc_prov_raw or heading_raw!r} "
                    "在所引用的来源文本中不存在",
                )
            )

    para_valid, para_index = _as_int(location.get("paragraph"))
    if not para_valid:
        problems.append(
            GroundingProblem(
                "invalid_paragraph",
                f"无效的 location.paragraph {location.get('paragraph')!r}",
            )
        )
        para_index = None
    elif para_index is not None:
        if para_index < 1 or para_index > len(index.paragraphs):
            problems.append(
                GroundingProblem(
                    "paragraph_out_of_range",
                    f"location.paragraph {para_index} 超出所引用来源文本的范围"
                    f"（共 {len(index.paragraphs)} 个段落）",
                )
            )
            para_index = None
        elif effective_key and spans and effective_key not in index.paragraph_provisions[para_index - 1]:
            problems.append(
                GroundingProblem(
                    "paragraph_provision_mismatch",
                    f"location.paragraph {para_index} 不属于条款 "
                    f"{ev_raw or loc_prov_raw or heading_raw!r}",
                )
            )

    char_start_valid, char_start = _as_int(location.get("char_start"))
    char_end_valid, char_end = _as_int(location.get("char_end"))
    if not char_start_valid:
        problems.append(
            GroundingProblem(
                "invalid_char_start",
                f"无效的 location.char_start {location.get('char_start')!r}",
            )
        )
        char_start = None
    if not char_end_valid:
        problems.append(
            GroundingProblem(
                "invalid_char_end",
                f"无效的 location.char_end {location.get('char_end')!r}",
            )
        )
        char_end = None
    if char_start is not None and (char_start < 0 or char_start > len(raw_text)):
        problems.append(
            GroundingProblem(
                "char_start_out_of_range",
                f"location.char_start {char_start} 超出来源文本范围",
            )
        )
        char_start = None
    if char_end is not None and (char_end < 0 or char_end > len(raw_text)):
        problems.append(
            GroundingProblem(
                "char_end_out_of_range",
                f"location.char_end {char_end} 超出来源文本范围",
            )
        )
        char_end = None
    if char_start is not None and char_end is not None and char_end < char_start:
        problems.append(
            GroundingProblem(
                "char_range_reversed",
                "location.char_end 不得早于 location.char_start",
            )
        )
        char_end = None

    if check_excerpt and excerpt_norm and excerpt_original:
        if effective_key and spans:
            if not index.excerpt_in_provision(excerpt_norm, effective_key):
                problems.append(
                    GroundingProblem(
                        "excerpt_provision_mismatch",
                        f"在条款 "
                        f"{ev_raw or loc_prov_raw or heading_raw!r} 内未找到该摘录；"
                        "它属于来源文本的其他部分",
                    )
                )
            elif para_index is not None:
                paragraph_norm = index.paragraphs[para_index - 1][2]
                if not excerpt_starts_in_paragraph(excerpt_norm, paragraph_norm):
                    problems.append(
                        GroundingProblem(
                            "excerpt_paragraph_mismatch",
                            f"摘录并非起始于所引用来源文本的 "
                            f"location.paragraph {para_index}",
                        )
                    )
        elif para_index is not None:
            paragraph_norm = index.paragraphs[para_index - 1][2]
            if not excerpt_starts_in_paragraph(excerpt_norm, paragraph_norm):
                problems.append(
                    GroundingProblem(
                        "excerpt_paragraph_mismatch",
                        f"在所引用来源文本的 location.paragraph {para_index} "
                        "处未找到该摘录",
                    )
                )

    if check_excerpt and excerpt_norm and not excerpt_original:
        problems.append(
            GroundingProblem(
                "excerpt_not_found",
                "在所引用的来源文本中未找到该摘录",
            )
        )

    if char_start is not None and char_end is not None:
        span_norm = normalize_match_text(raw_text[char_start:char_end])
        if check_excerpt and excerpt_norm and excerpt_original and excerpt_norm not in span_norm:
            problems.append(
                GroundingProblem(
                    "excerpt_char_range_mismatch",
                    "在所引用的字符区间内未找到该摘录",
                )
            )
        if effective_key and spans and not any(
            char_start < span_end and char_end > span_start
            for span_start, span_end in spans
        ):
            problems.append(
                GroundingProblem(
                    "char_range_provision_mismatch",
                    "location 字符区间不属于条款 "
                    f"{ev_raw or loc_prov_raw or heading_raw!r}",
                )
            )
        if para_index is not None:
            p_start, p_end, _ = index.paragraphs[para_index - 1]
            if not (char_start < p_end and char_end > p_start):
                problems.append(
                    GroundingProblem(
                        "char_range_paragraph_mismatch",
                        "location.paragraph 与所引用的字符区间没有重叠",
                    )
                )

    return EvidenceAlignment(
        ok=not problems,
        problems=problems,
        effective_key=effective_key,
        excerpt_original=excerpt_original,
        provision_exists=provision_exists,
        raw_norm=index.raw_norm,
    )


# ---------------------------------------------------------------------------
# 显式法规 + 条款查询锚定
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QueryAnchor:
    identity: str
    aliases: tuple[str, ...]
    source_ids: frozenset[str]
    provision_keys: frozenset[str]
    label: str


def _norm_title(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = re.sub(r"[《》〈〉\s\"'“”‘’·•.,，。:：;；()（）\[\]【】]", "", text)
    return text.lower()


def _title_core(value: Any) -> str:
    text = _norm_title(value)
    for marker in ("现行", "旧版", "新版", "原版"):
        text = text.replace(marker, "")
    return text


def _title_aliases(title: str) -> set[str]:
    full = _norm_title(title)
    if not full:
        return set()
    aliases = {full}
    if full.startswith("中华人民共和国"):
        rest = full[len("中华人民共和国") :]
        if len(rest) >= 3:
            aliases.add(rest)
    province = re.match(r"^([\u4e00-\u9fff]{2,8}?(?:省|自治区|市))(.+)$", full)
    if province:
        rest = province.group(2)
        if len(rest) >= 4:
            aliases.add(rest)
    return aliases


def _source_identity(source: dict[str, Any]) -> str:
    return _title_core(
        source.get("title") or source.get("regulation_name") or source.get("source_title") or source.get("id")
    )


def _source_sid(source: dict[str, Any]) -> str:
    return str(source.get("id") or source.get("source_id") or "")


def _source_titles(source: dict[str, Any]) -> list[str]:
    values = [
        source.get("title"),
        source.get("regulation_name"),
        source.get("source_title"),
        source.get("regulation_title"),
    ]
    titles: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value in (None, ""):
            continue
        text = str(value).strip()
        if text and text not in seen:
            seen.add(text)
            titles.append(text)
    return titles


def build_query_anchor(
    question: str,
    provision_numbers: Iterable[str],
    *,
    regulation_titles: Iterable[str] = (),
    sources: Iterable[dict[str, Any]] = (),
    historical: bool = False,
) -> QueryAnchor | None:
    """为单法规 + 条文查询构建锚点。

    对于多文档/对比/泛化查询，或没有条文条款的查询返回 None。
    支持带或不带 ``《》`` 的法规全称、合理简称（例如省略 ``中华人民共和国``
    或省级前缀）以及中文条文数字。

    当 ``historical`` 为 True 时，锚点会在带版本标记的快照之间匹配同一法规标识
    （例如 ``示例现行条例`` 与 ``示例旧版条例``），使历史查询仍能解析到
    请求日期当日有效的版本。请求的条文编号仍被严格强制。
    """
    target_keys = frozenset(
        key
        for key in (canonical_provision_number(number) for number in provision_numbers)
        if key
    )
    if not target_keys:
        return None
    source_list = [item for item in sources if isinstance(item, dict)]
    normalized_question = _norm_title(question)
    if not normalized_question:
        return None
    bracketed = [str(item).strip() for item in regulation_titles if str(item).strip()]

    # 别名 -> (标识 -> 来源 id 集合, 标题)
    alias_to_sources: dict[str, dict[str, dict[str, Any]]] = {}
    alias_exact_identities: dict[str, set[str]] = {}
    all_aliases: dict[str, set[str]] = {}
    for source in source_list:
        sid = _source_sid(source)
        titles = _source_titles(source)
        if not titles:
            continue
        identity = _source_identity(source)
        for title in titles:
            aliases = _title_aliases(title)
            all_aliases.setdefault(identity, set()).update(aliases)
            exact = _norm_title(title)
            for alias in aliases:
                alias_to_sources.setdefault(alias, {}).setdefault(identity, {})
                if sid:
                    alias_to_sources[alias][identity][sid] = source
                if alias == exact:
                    alias_exact_identities.setdefault(alias, set()).add(identity)

    def resolve_alias(alias: str) -> dict[str, set[str]]:
        candidates = alias_to_sources.get(alias, {})
        if not candidates:
            return {}
        exact_ids = alias_exact_identities.get(alias, set())
        identities = exact_ids if exact_ids else set(candidates)
        return {identity: set(candidates.get(identity, {})) for identity in identities}

    mention_resolutions: list[tuple[str, dict[str, set[str]]]] = []
    for raw_title in bracketed:
        alias = _norm_title(raw_title)
        if not alias:
            continue
        resolved = resolve_alias(alias)
        if resolved:
            for identity, sids in resolved.items():
                mention_resolutions.append((raw_title, {identity: sids}))
        else:
            unknown = _title_core(raw_title) if historical else alias
            mention_resolutions.append((raw_title, {unknown or alias: set()}))

    # 扫描未加书名号的问题文本（书名号内标题已处理）。
    raw_question = unicodedata.normalize("NFKC", str(question or ""))
    stripped_question = _norm_title(REGULATION_BRACKET_RE.sub(" ", raw_question))
    occurrences: list[tuple[int, int, str]] = []
    covered: list[tuple[int, int]] = []
    for alias in sorted(alias_to_sources, key=len, reverse=True):
        if len(alias) < 3:
            continue
        start = 0
        while True:
            idx = stripped_question.find(alias, start)
            if idx < 0:
                break
            end = idx + len(alias)
            if not any(idx < c_end and end > c_start for c_start, c_end in covered):
                covered.append((idx, end))
                occurrences.append((idx, end, alias))
            start = idx + 1
    # 较长的别名匹配可覆盖先前发现的较短重叠匹配。
    occurrences.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    selected: list[tuple[int, int, str]] = []
    for item in occurrences:
        start, end, _ = item
        if any(
            (start < s_end and end > s_start) and (end - start) < (s_end - s_start)
            for s_start, s_end, _ in selected
        ):
            continue
        selected.append(item)
    for _, _, alias in selected:
        resolved = resolve_alias(alias)
        if resolved:
            for identity, sids in resolved.items():
                mention_resolutions.append((alias, {identity: sids}))

    if not mention_resolutions:
        return None
    distinct_identities: set[str] = set()
    title_label = ""
    for raw_label, mapping in mention_resolutions:
        distinct_identities.update(mapping)
        if not title_label:
            title_label = raw_label
    if len(distinct_identities) != 1:
        # 多法规/对比问题：保持常规行为。
        return None
    identity = next(iter(distinct_identities))
    source_ids: set[str] = set()
    for _raw_label, mapping in mention_resolutions:
        if identity in mapping:
            source_ids.update(mapping[identity])
    if historical:
        # 历史查询解析到该法规的标识族（同一法规的所有带版本标记快照）。
        # 某个快照在查询日期当日是否有效由调用方的效力过滤器决定，而非由标题提及决定。
        for source in source_list:
            if _source_identity(source) == identity:
                sid = _source_sid(source)
                if sid:
                    source_ids.add(sid)
    # 只保留实际属于匹配 source_id 的别名。
    # 仅共享去掉版本后核心标识的其他法规或版本（例如 示例现行条例 与 示例旧版条例）
    # 不得混入。
    alias_set: set[str] = set()
    if source_ids:
        for source in source_list:
            sid = _source_sid(source)
            if sid not in source_ids:
                continue
            for title in _source_titles(source):
                alias_set.update(_title_aliases(title))
    else:
        # 未解析到来源 id（例如没有 id 的旧来源或未知的显式标题）：
        # 回退到规范化标识。
        alias_set.add(identity)
    if not alias_set:
        alias_set = {identity}
    return QueryAnchor(
        identity=identity,
        aliases=tuple(sorted(alias_set)),
        source_ids=frozenset(source_ids),
        provision_keys=target_keys,
        label=title_label or identity,
    )


REGULATION_BRACKET_RE = re.compile(r"《[^》]*》|〈[^〉]*〉")


def evidence_matches_anchor(evidence: Any, anchor: QueryAnchor) -> tuple[bool, str]:
    """针对显式法规+条款锚点返回 (matches, reason)。"""
    source_id = str(getattr(evidence, "source_id", None) or "")
    if anchor.source_ids:
        if source_id not in anchor.source_ids:
            # 仅当不存在来源 id 时才回退到标题匹配。
            if source_id:
                return False, "证据来源与显式请求的法规不匹配"
            title_values = [
                getattr(evidence, "regulation_name", None),
                getattr(evidence, "source_title", None),
            ]
            if not any(
                _norm_title(value) in anchor.aliases
                for value in title_values
                if value
            ):
                return False, "证据来源与显式请求的法规不匹配"
    else:
        title_values = [
            getattr(evidence, "regulation_name", None),
            getattr(evidence, "source_title", None),
        ]
        if not any(value for value in title_values):
            return False, "证据来源与显式请求的法规不匹配"
        if not any(
            _norm_title(value) in anchor.aliases
            for value in title_values
            if value
        ):
            return False, "证据来源与显式请求的法规不匹配"

    provision_raw = getattr(evidence, "provision_number", None)
    location = getattr(evidence, "location", None) or {}
    location_provision = location.get("provision_number") if isinstance(location, dict) else None
    ev_key = canonical_provision_number(provision_raw)
    loc_key = canonical_provision_number(location_provision) if location_provision else None
    if ev_key and loc_key and ev_key != loc_key:
        return False, "证据条款与位置冲突"
    effective_key = ev_key or loc_key
    if not effective_key or effective_key not in anchor.provision_keys:
        return False, "证据条款与显式请求的条文不匹配"
    return True, ""


def filter_evidence_for_anchor(
    evidence: Iterable[Any], anchor: QueryAnchor | None
) -> tuple[list[Any], list[tuple[Any, str]]]:
    items = list(evidence)
    if anchor is None:
        return items, []
    kept: list[Any] = []
    filtered: list[tuple[Any, str]] = []
    for ev in items:
        ok, reason = evidence_matches_anchor(ev, anchor)
        if ok:
            kept.append(ev)
        else:
            filtered.append((ev, reason))
    return kept, filtered


# ---------------------------------------------------------------------------
# 显式法规+条款配对（多法规、多条款）
# ---------------------------------------------------------------------------

_QUERY_PROVISION_RE = re.compile(
    rf"第\s*([{_CN_NUM}]+)\s*条(?:\s*之\s*([{_CN_NUM}]+))?"
)
_QUERY_ARTICLE_RE = re.compile(r"\b(?:article|art\.?)\s*([0-9]+)\s*([a-z])?\b", re.IGNORECASE)
_TITLE_STRIP_RE = re.compile(r"[《》〈〉\s\"'“”‘’·•.,，。:：;；()（）\[\]【】]")
_SENTENCE_SPLIT_RE = re.compile(r"[。？?！!；;\n\r]+")
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:以及|并且|而非|而不是|或者|还是|和|与|及|、|,|，|/|&|\band\b|\bor\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RequiredProvision:
    """一个显式请求的（法规，条款）对。

    多法规问题保持显式配对（例如 ``《A》第一条和《B》第二条`` 变为
    ``[(A, 第一条), (B, 第二条)]``），绝不展开为法规 × 条款的笛卡尔积。
    """

    regulation_label: str
    provision_label: str
    provision_key: str
    anchor: QueryAnchor

    def display(self) -> str:
        return f"《{self.regulation_label}》{self.provision_label}"


def _compact_title_text(text: str) -> tuple[str, list[int]]:
    """像 ``_norm_title`` 一样将 ``text`` 转为小写，同时保留源偏移量。"""
    chars: list[str] = []
    offsets: list[int] = []
    for index, ch in enumerate(text.lower()):
        if _TITLE_STRIP_RE.match(ch):
            continue
        chars.append(ch)
        offsets.append(index)
    return "".join(chars), offsets


def _query_provision_events(question: str) -> list[tuple[int, int, str, str]]:
    """为每次条文提及返回 (start, end, raw_label, canonical_key)。"""
    events: list[tuple[int, int, str, str]] = []
    for match in _QUERY_PROVISION_RE.finditer(question):
        raw = re.sub(r"\s+", " ", match.group(0)).strip()
        key = canonical_provision_number(match.group(0))
        if key:
            events.append((match.start(), match.end(), raw, key))
    for match in _QUERY_ARTICLE_RE.finditer(question):
        key = canonical_provision_number(match.group(0))
        if key:
            raw = re.sub(r"\s+", " ", match.group(0)).strip()
            events.append((match.start(), match.end(), raw, key))
    events.sort(key=lambda item: item[0])
    return events


def _build_regulation_resolver(sources: list[dict[str, Any]]):
    alias_to_sources: dict[str, dict[str, dict[str, Any]]] = {}
    alias_exact_identities: dict[str, set[str]] = {}
    source_by_id: dict[str, dict[str, Any]] = {}
    for source in sources:
        sid = _source_sid(source)
        titles = _source_titles(source)
        if not titles:
            continue
        identity = _source_identity(source)
        if sid:
            source_by_id.setdefault(sid, source)
        for title in titles:
            exact = _norm_title(title)
            for alias in _title_aliases(title):
                alias_to_sources.setdefault(alias, {}).setdefault(identity, {})
                if sid:
                    alias_to_sources[alias][identity][sid] = source
                if alias == exact:
                    alias_exact_identities.setdefault(alias, set()).add(identity)

    def resolve(label: str, *, historical: bool) -> tuple[str, frozenset[str], tuple[str, ...]]:
        alias = _norm_title(label)
        candidates = alias_to_sources.get(alias, {})
        exact_ids = alias_exact_identities.get(alias, set())
        identities = exact_ids if exact_ids else set(candidates)
        if len(identities) == 1:
            identity = next(iter(identities))
            sids: set[str] = set(candidates.get(identity, {}))
            if historical:
                for source in sources:
                    if _source_identity(source) == identity:
                        sid = _source_sid(source)
                        if sid:
                            sids.add(sid)
            alias_set: set[str] = set()
            for sid in sids:
                source = source_by_id.get(sid)
                if source is None:
                    continue
                for title in _source_titles(source):
                    alias_set.update(_title_aliases(title))
            if not alias_set:
                alias_set.add(identity)
            return identity, frozenset(sids), tuple(sorted(alias_set))
        # 未知的显式标题（或未解析/有歧义的简称）：
        # 将请求的标题保留为标识，从而拒绝其他法规而非静默接受。
        unknown = _title_core(label) if historical else alias
        return (unknown or alias), frozenset(), (unknown or alias,)

    return resolve


def build_query_requirements(
    question: str,
    provision_numbers: Iterable[str] = (),
    *,
    regulation_titles: Iterable[str] = (),
    sources: Iterable[dict[str, Any]] = (),
    historical: bool = False,
) -> list[RequiredProvision]:
    """从问题中提取显式（法规，条款）对。

    配对依据显式提及：条款归属于最近的先前法规提及（尽可能限制在同一句子/子句内），
    且每个请求的配对独立匹配。因此，拥有 ``《A》第一条和《B》第二条`` 的模型
    不得用 ``A 第二条`` 来满足 ``B 第二条``。没有显式法规标题或没有条文编号的查询
    返回空列表（常规检索保持不变）。
    """
    source_list = [item for item in sources if isinstance(item, dict)]
    raw_question = unicodedata.normalize("NFKC", str(question or ""))
    if not raw_question.strip():
        return []
    resolve = _build_regulation_resolver(source_list)

    # -- 法规提及（书名号内及已知的未加书名号别名） -------------------------
    mentions: list[tuple[int, int, str]] = []
    bracket_spans: list[tuple[int, int]] = []
    for match in REGULATION_BRACKET_RE.finditer(raw_question):
        label = match.group(0)[1:-1].strip()
        if label:
            mentions.append((match.start(), match.end(), label))
            bracket_spans.append((match.start(), match.end()))
    known_aliases: set[str] = set()
    for source in source_list:
        for title in _source_titles(source):
            known_aliases.update(_title_aliases(title))
    masked_chars = list(raw_question)
    for start, end in bracket_spans:
        for idx in range(start, end):
            masked_chars[idx] = " "
    compacted, offsets = _compact_title_text("".join(masked_chars))
    covered: list[tuple[int, int]] = []
    for alias in sorted(known_aliases, key=len, reverse=True):
        if len(alias) < 3:
            continue
        search_from = 0
        while True:
            idx = compacted.find(alias, search_from)
            if idx < 0:
                break
            end_idx = idx + len(alias)
            if not any(idx < c_end and end_idx > c_start for c_start, c_end in covered):
                covered.append((idx, end_idx))
                start = offsets[idx]
                end = offsets[end_idx - 1] + 1
                label = raw_question[start:end].strip()
                if label:
                    mentions.append((start, end, label))
            search_from = idx + 1
    # 丢弃与书名号内标题重叠的别名匹配。
    mentions = [
        mention
        for mention in mentions
        if not any(
            mention[0] < b_end and mention[1] > b_start and mention[0] != b_start
            for b_start, b_end in bracket_spans
        )
    ]
    mentions.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    if not mentions:
        return []

    # -- 条款提及 -----------------------------------------------------------
    provision_events = _query_provision_events(raw_question)
    if not provision_events:
        # 回退到调用方传入的条款编号（仅限单法规，沿用 build_query_anchor 的旧调用方式）。
        supplied: list[tuple[str, str]] = []
        seen_supplied: set[str] = set()
        for number in provision_numbers:
            key = canonical_provision_number(number)
            raw_label = str(number).strip()
            if key and key not in seen_supplied:
                seen_supplied.add(key)
                supplied.append((raw_label, key))
        if not supplied:
            return []
        if len({_norm_title(label) for _, _, label in mentions}) > 1:
            # 存在多个法规提及但没有位置配对：不猜测笛卡尔积式的指派。
            return []
        start, _end, label = mentions[0]
        identity, source_ids, aliases = resolve(label, historical=historical)
        return [
            RequiredProvision(
                regulation_label=label,
                provision_label=raw_label,
                provision_key=key,
                anchor=QueryAnchor(
                    identity=identity,
                    aliases=aliases,
                    source_ids=source_ids,
                    provision_keys=frozenset({key}),
                    label=label,
                ),
            )
            for raw_label, key in supplied
        ]

    # -- 将每个条款与其法规提及配对 -----------------------------------------
    # 条款归属于最近的法规提及；当一个法规后跟随多个条款
    # （《A》第一条和第九百九十九条）时，它们都属于该法规。
    # 新的法规提及会开启新的配对组，因此《A》第一条和《B》第二条绝不会变成
    # A×{{1,2}} 或 {A,B}×1。
    events: list[tuple[int, str, Any]] = []
    for start, end, label in mentions:
        events.append((start, "regulation", (start, end, label)))
    for start, end, raw_label, key in provision_events:
        events.append((start, "provision", (start, end, raw_label, key)))
    events.sort(key=lambda item: (item[0], 0 if item[1] == "regulation" else 1))

    @dataclass
    class _Pair:
        mention: tuple[int, int, str]
        provision: tuple[int, int, str, str]

    pairs: list[_Pair] = []
    current_mention: tuple[int, int, str] | None = None
    leading_provisions: list[tuple[int, int, str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()

    def _emit(mention: tuple[int, int, str], provision: tuple[int, int, str, str]) -> None:
        pair_key = (_norm_title(mention[2]), provision[3])
        if pair_key in seen_pairs:
            return
        seen_pairs.add(pair_key)
        pairs.append(_Pair(mention=mention, provision=provision))

    for _start, kind, payload in events:
        if kind == "regulation":
            current_mention = payload
            continue
        provision = payload
        if current_mention is None:
            leading_provisions.append(provision)
        else:
            _emit(current_mention, provision)

    if leading_provisions:
        # 在任何法规标题之前提及的条款：仅当问题恰好提及一个不同法规时才可安全配对。
        distinct_labels = {_norm_title(label) for _, _, label in mentions}
        if len(distinct_labels) == 1:
            for provision in leading_provisions:
                _emit(mentions[0], provision)

    requirements: list[RequiredProvision] = []
    for pair in pairs:
        _m_start, _m_end, label = pair.mention
        _p_start, _p_end, raw_label, key = pair.provision
        identity, source_ids, aliases = resolve(label, historical=historical)
        requirements.append(
            RequiredProvision(
                regulation_label=label,
                provision_label=raw_label,
                provision_key=key,
                anchor=QueryAnchor(
                    identity=identity,
                    aliases=aliases,
                    source_ids=source_ids,
                    provision_keys=frozenset({key}),
                    label=label,
                ),
            )
        )
    return requirements


def _is_substantive_evidence(evidence: Any) -> bool:
    checker = getattr(evidence, "is_substantive", None)
    if callable(checker):
        try:
            return bool(checker())
        except Exception:
            return True
    return True


def evidence_matches_requirement(
    evidence: Any, requirement: RequiredProvision
) -> tuple[bool, str]:
    return evidence_matches_anchor(evidence, requirement.anchor)


def filter_evidence_for_requirements(
    evidence: Iterable[Any], requirements: Iterable[RequiredProvision]
) -> tuple[list[Any], list[tuple[Any, str]]]:
    requirement_list = list(requirements)
    items = list(evidence)
    if not requirement_list:
        return items, []
    kept: list[Any] = []
    rejected: list[tuple[Any, str]] = []
    for ev in items:
        reasons: list[str] = []
        matched = False
        for requirement in requirement_list:
            ok, reason = evidence_matches_requirement(ev, requirement)
            if ok:
                matched = True
                break
            reasons.append(reason)
        if matched:
            kept.append(ev)
        else:
            rejected.append((ev, reasons[0] if reasons else "没有匹配所请求法规/条款的结果"))
    return kept, rejected


def uncovered_requirements(
    requirements: Iterable[RequiredProvision],
    evidence: Iterable[Any],
    *,
    substantive_only: bool = True,
) -> list[RequiredProvision]:
    items = list(evidence)
    missing: list[RequiredProvision] = []
    for requirement in requirements:
        covered = False
        for ev in items:
            if substantive_only and not _is_substantive_evidence(ev):
                continue
            if evidence_matches_requirement(ev, requirement)[0]:
                covered = True
                break
        if not covered:
            missing.append(requirement)
    return missing


def requirement_trace_record(requirement: RequiredProvision) -> dict[str, Any]:
    return {
        "regulation": requirement.regulation_label,
        "provision": requirement.provision_label,
        "provision_key": requirement.provision_key,
        "identity": requirement.anchor.identity,
        "aliases": list(requirement.anchor.aliases),
        "source_ids": sorted(requirement.anchor.source_ids),
    }


def requirement_trace_record_key(record: dict[str, Any]) -> tuple[str, str]:
    """已序列化要求的稳定标识（法规 + 条款键）。"""
    return (
        str(record.get("regulation") or "").strip(),
        str(record.get("provision_key") or "").strip(),
    )


def requirement_trace_records(
    requirements: Iterable[RequiredProvision],
) -> list[dict[str, Any]]:
    return [requirement_trace_record(requirement) for requirement in requirements]


def _anchor_from_trace_record(record: dict[str, Any]) -> QueryAnchor | None:
    if not isinstance(record, dict):
        return None
    provision_key = str(record.get("provision_key") or "").strip()
    identity = str(record.get("identity") or "").strip()
    if not provision_key or not identity:
        return None
    aliases = record.get("aliases") or [identity]
    source_ids = record.get("source_ids") or []
    return QueryAnchor(
        identity=identity,
        aliases=tuple(str(alias) for alias in aliases),
        source_ids=frozenset(str(sid) for sid in source_ids),
        provision_keys=frozenset({provision_key}),
        label=str(record.get("regulation") or identity),
    )


def requirement_display_label(record: dict[str, Any]) -> str:
    regulation = str(record.get("regulation") or record.get("identity") or "").strip()
    provision = str(record.get("provision") or "").strip()
    if not provision and record.get("provision_key"):
        provision = f"第{record['provision_key']}条"
    return f"《{regulation}》{provision}" if regulation else provision


def requirement_gap_message(records: Iterable[dict[str, Any]]) -> str:
    labels: list[str] = []
    for record in records:
        label = requirement_display_label(record)
        if label and label not in labels:
            labels.append(label)
    joined = "；".join(labels)
    return (
        "请求的法规/条款证据缺失或在查询日期当日不具效力："
        f"{joined}。针对这些请求条款的回答并不完整。"
    )


def missing_trace_requirements(
    records: Iterable[dict[str, Any]], evidence: Iterable[Any]
) -> list[dict[str, Any]]:
    """返回未被实质性 ``evidence`` 覆盖的追踪要求记录。"""
    items = list(evidence)
    missing: list[dict[str, Any]] = []
    for record in records:
        anchor = _anchor_from_trace_record(record)
        if anchor is None:
            continue
        covered = any(
            evidence_matches_anchor(ev, anchor)[0] and _is_substantive_evidence(ev)
            for ev in items
        )
        if not covered:
            missing.append(record)
    return missing
