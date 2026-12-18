"""Source-text grounding helpers shared by QA retrieval and answer checks.

The Wiki and raw source snapshots must agree on the actual provision, paragraph,
character span, chunk and excerpt.  These helpers only inspect text and metadata;
they never mutate source data or rerank retrieval results.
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
    """Canonical key so 第一条 / 第1条 / Article 1 / 第九百九十九条 compare equal."""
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
    """True only when the excerpt begins inside the referenced paragraph.

    Multi-paragraph excerpts are allowed if the referenced paragraph is their
    first paragraph; an excerpt starting in a later paragraph never matches.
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
    """Return (valid, int_value). None/blank is valid with no value."""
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
    """Check that provision/location/excerpt all point to the same source text.

    When ``check_excerpt`` is False the excerpt is treated as Wiki-derived
    context; only the validity of the stated provision/location is checked.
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
                f"unrecognized provision_number {ev_raw!r}",
            )
        )
    loc_key = canonical_provision_number(loc_prov_raw) if loc_prov_raw else None
    if loc_prov_raw and loc_key is None:
        problems.append(
            GroundingProblem(
                "invalid_location_provision_number",
                f"unrecognized location.provision_number {loc_prov_raw!r}",
            )
        )
    heading_key = canonical_provision_number(heading_raw) if heading_raw else None

    if ev_key and loc_key and ev_key != loc_key:
        problems.append(
            GroundingProblem(
                "provision_conflict",
                f"location.provision_number {loc_prov_raw!r} conflicts with "
                f"provision_number {ev_raw!r}",
            )
        )
    if heading_key and (ev_key or loc_key) and heading_key not in {k for k in (ev_key, loc_key) if k}:
        problems.append(
            GroundingProblem(
                "heading_provision_conflict",
                f"location.heading {heading_raw!r} conflicts with the stated provision",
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
                    "does not exist in the referenced source text",
                )
            )

    para_valid, para_index = _as_int(location.get("paragraph"))
    if not para_valid:
        problems.append(
            GroundingProblem(
                "invalid_paragraph",
                f"invalid location.paragraph {location.get('paragraph')!r}",
            )
        )
        para_index = None
    elif para_index is not None:
        if para_index < 1 or para_index > len(index.paragraphs):
            problems.append(
                GroundingProblem(
                    "paragraph_out_of_range",
                    f"location.paragraph {para_index} is out of range for the referenced "
                    f"source text ({len(index.paragraphs)} paragraphs)",
                )
            )
            para_index = None
        elif effective_key and spans and effective_key not in index.paragraph_provisions[para_index - 1]:
            problems.append(
                GroundingProblem(
                    "paragraph_provision_mismatch",
                    f"location.paragraph {para_index} does not belong to provision "
                    f"{ev_raw or loc_prov_raw or heading_raw!r}",
                )
            )

    char_start_valid, char_start = _as_int(location.get("char_start"))
    char_end_valid, char_end = _as_int(location.get("char_end"))
    if not char_start_valid:
        problems.append(
            GroundingProblem(
                "invalid_char_start",
                f"invalid location.char_start {location.get('char_start')!r}",
            )
        )
        char_start = None
    if not char_end_valid:
        problems.append(
            GroundingProblem(
                "invalid_char_end",
                f"invalid location.char_end {location.get('char_end')!r}",
            )
        )
        char_end = None
    if char_start is not None and (char_start < 0 or char_start > len(raw_text)):
        problems.append(
            GroundingProblem(
                "char_start_out_of_range",
                f"location.char_start {char_start} is out of range for the source text",
            )
        )
        char_start = None
    if char_end is not None and (char_end < 0 or char_end > len(raw_text)):
        problems.append(
            GroundingProblem(
                "char_end_out_of_range",
                f"location.char_end {char_end} is out of range for the source text",
            )
        )
        char_end = None
    if char_start is not None and char_end is not None and char_end < char_start:
        problems.append(
            GroundingProblem(
                "char_range_reversed",
                "location.char_end must not precede location.char_start",
            )
        )
        char_end = None

    if check_excerpt and excerpt_norm and excerpt_original:
        if effective_key and spans:
            if not index.excerpt_in_provision(excerpt_norm, effective_key):
                problems.append(
                    GroundingProblem(
                        "excerpt_provision_mismatch",
                        f"excerpt was not found within provision "
                        f"{ev_raw or loc_prov_raw or heading_raw!r}; it belongs to a "
                        "different part of the source text",
                    )
                )
            elif para_index is not None:
                paragraph_norm = index.paragraphs[para_index - 1][2]
                if not excerpt_starts_in_paragraph(excerpt_norm, paragraph_norm):
                    problems.append(
                        GroundingProblem(
                            "excerpt_paragraph_mismatch",
                            f"excerpt does not start at location.paragraph {para_index} "
                            "in the referenced source text",
                        )
                    )
        elif para_index is not None:
            paragraph_norm = index.paragraphs[para_index - 1][2]
            if not excerpt_starts_in_paragraph(excerpt_norm, paragraph_norm):
                problems.append(
                    GroundingProblem(
                        "excerpt_paragraph_mismatch",
                        f"excerpt was not found at location.paragraph {para_index} "
                        "in the referenced source text",
                    )
                )

    if check_excerpt and excerpt_norm and not excerpt_original:
        problems.append(
            GroundingProblem(
                "excerpt_not_found",
                "excerpt was not found in the referenced source text",
            )
        )

    if char_start is not None and char_end is not None:
        span_norm = normalize_match_text(raw_text[char_start:char_end])
        if check_excerpt and excerpt_norm and excerpt_original and excerpt_norm not in span_norm:
            problems.append(
                GroundingProblem(
                    "excerpt_char_range_mismatch",
                    "excerpt was not found at the referenced character range",
                )
            )
        if effective_key and spans and not any(
            char_start < span_end and char_end > span_start
            for span_start, span_end in spans
        ):
            problems.append(
                GroundingProblem(
                    "char_range_provision_mismatch",
                    "location character range does not belong to provision "
                    f"{ev_raw or loc_prov_raw or heading_raw!r}",
                )
            )
        if para_index is not None:
            p_start, p_end, _ = index.paragraphs[para_index - 1]
            if not (char_start < p_end and char_end > p_start):
                problems.append(
                    GroundingProblem(
                        "char_range_paragraph_mismatch",
                        "location.paragraph does not overlap the referenced character range",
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
# Explicit regulation + provision query anchoring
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
) -> QueryAnchor | None:
    """Build an anchor for an explicit single-regulation + article query.

    Returns None for multi-document/comparison/general queries or queries
    without an article provision.  Supports library full names with or without
    ``《》``, reasonable abbreviations (e.g. dropping ``中华人民共和国`` or a
    provincial prefix) and Chinese article numerals.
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

    # alias -> (identity -> set of source ids, titles)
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
            mention_resolutions.append((raw_title, {alias: set()}))

    # Scan unbracketed question text (bracketed titles already handled).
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
    # Longer alias matches can supersede shorter overlaps discovered earlier.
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
        # Multi-regulation/comparison question: preserve normal behavior.
        return None
    identity = next(iter(distinct_identities))
    source_ids: set[str] = set()
    for _raw_label, mapping in mention_resolutions:
        if identity in mapping:
            source_ids.update(mapping[identity])
    # Only keep aliases that actually belong to the matched source_id(s).
    # Another regulation or version that merely shares the version-stripped
    # core identity (e.g. 示例现行条例 vs 示例旧版条例) must not be mixed in.
    alias_set: set[str] = set()
    if source_ids:
        for source in source_list:
            sid = _source_sid(source)
            if sid not in source_ids:
                continue
            for title in _source_titles(source):
                alias_set.update(_title_aliases(title))
    else:
        # No source id was resolved (for example legacy sources without ids
        # or an unknown explicit title): fall back to the normalized identity.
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
    """Return (matches, reason) for an explicit regulation+provision anchor."""
    source_id = str(getattr(evidence, "source_id", None) or "")
    if anchor.source_ids:
        if source_id not in anchor.source_ids:
            # Fall back to title matching only when no source id is present.
            if source_id:
                return False, "evidence source does not match explicitly requested regulation"
            title_values = [
                getattr(evidence, "regulation_name", None),
                getattr(evidence, "source_title", None),
            ]
            if not any(
                _norm_title(value) in anchor.aliases
                for value in title_values
                if value
            ):
                return False, "evidence source does not match explicitly requested regulation"
    else:
        title_values = [
            getattr(evidence, "regulation_name", None),
            getattr(evidence, "source_title", None),
        ]
        if any(value for value in title_values):
            if not any(
                _norm_title(value) in anchor.aliases
                for value in title_values
                if value
            ):
                return False, "evidence source does not match explicitly requested regulation"

    provision_raw = getattr(evidence, "provision_number", None)
    location = getattr(evidence, "location", None) or {}
    location_provision = location.get("provision_number") if isinstance(location, dict) else None
    ev_key = canonical_provision_number(provision_raw)
    loc_key = canonical_provision_number(location_provision) if location_provision else None
    if ev_key and loc_key and ev_key != loc_key:
        return False, "evidence provision and location conflict"
    effective_key = ev_key or loc_key
    if not effective_key or effective_key not in anchor.provision_keys:
        return False, "evidence provision does not match explicitly requested article"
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
