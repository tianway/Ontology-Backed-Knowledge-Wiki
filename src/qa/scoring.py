"""评测运行使用的确定性评分与错误分类。

每项维度的分数范围为 0..1。所有确定性维度均根据回答中的断言/引用/检索轨迹
以及经审核的预期数据计算得出；不编造任何分数。可选的 judge 模式可使用配置的
模型对事实正确性评分，judge 模式/模型会记录在报告中。
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Literal

from .backend import _as_dict, _first
from .llm import GenerationClient, ModelCallError, ModelOutputError
from .models import (
    Answer,
    AnswerClaim,
    EvaluationEvidenceSpec,
    EvaluationQuestion,
    Evidence,
)

Token = str
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]+")
_CJK_RE = re.compile(r"^[\u4e00-\u9fff]+$")


def tokenize(text: str) -> list[Token]:
    """将中英混合文本切分为词元与中文二元组。"""
    tokens: list[Token] = []
    for match in _TOKEN_RE.finditer(text or ""):
        piece = match.group(0)
        if _CJK_RE.match(piece):
            if len(piece) == 1:
                tokens.append(piece)
            else:
                tokens.extend(piece[i : i + 2] for i in range(len(piece) - 1))
        else:
            tokens.append(piece.lower())
    return tokens


def text_coverage(expected: str, actual: str) -> float:
    expected_tokens = tokenize(expected)
    if not expected_tokens:
        return 1.0 if (actual or "").strip() else 0.0
    actual_tokens = set(tokenize(actual))
    if not actual_tokens:
        return 0.0
    hits = sum(1 for token in expected_tokens if token in actual_tokens)
    return hits / len(expected_tokens)


def _norm_provision(value: str | None) -> str:
    if not value:
        return ""
    return re.sub(r"\s+", "", str(value)).lower()


def _norm_text(value: str | None) -> str:
    if not value:
        return ""
    text = unicodedata.normalize("NFKC", str(value)).lower()
    return re.sub(
        r"[\s\u3000，。；：、,.;:!?！？（）()\[\]【】《》〈〉\"'“”‘’·•…—–\-_/\\|]",
        "",
        text,
    )


def _title_match(expected: str | None, actual: Evidence) -> bool:
    if not expected:
        return False
    expected_norm = _norm_text(expected)
    if not expected_norm:
        return False
    candidates = [
        actual.regulation_name,
        actual.source_title,
        actual.display_title(),
        actual.wiki_page,
    ]
    for candidate in candidates:
        if not candidate:
            continue
        cand_norm = _norm_text(candidate)
        if not cand_norm:
            continue
        if expected_norm in cand_norm or cand_norm in expected_norm:
            return True
    return False


_CJK_NUMERAL_CHARS = frozenset("零〇○一二两三四五六七八九十百千万亿")
_NUMBER_SEPARATORS = ".,:/-"
_KEEP_MATCH_SYMBOLS = frozenset("%‰¥$€£")
_EN_NEGATIONS = frozenset(
    {"not", "no", "non", "never", "without", "nor", "neither", "none", "nothing", "cannot"}
)
_ZH_NEGATION_SUFFIXES: tuple[str, ...] = (
    "不得",
    "不可",
    "不能",
    "不应",
    "不该",
    "不必",
    "不需",
    "无需",
    "无须",
    "不准",
    "不许",
    "不予",
    "未予",
    "未曾",
    "没有",
    "并非",
    "并未",
    "禁止",
    "严禁",
    "免予",
    "免除",
    "不存在",
    "不",
    "没",
    "未",
    "无",
    "非",
    "勿",
    "莫",
    "别",
    "免",
)
_EN_CONTRACTIONS: tuple[tuple[str, str], ...] = (
    ("can't", "can not"),
    ("won't", "will not"),
    ("shan't", "shall not"),
    ("don't", "do not"),
    ("doesn't", "does not"),
    ("didn't", "did not"),
    ("isn't", "is not"),
    ("aren't", "are not"),
    ("wasn't", "was not"),
    ("weren't", "were not"),
    ("hasn't", "has not"),
    ("haven't", "have not"),
    ("hadn't", "had not"),
    ("shouldn't", "should not"),
    ("wouldn't", "would not"),
    ("couldn't", "could not"),
    ("mustn't", "must not"),
    ("needn't", "need not"),
    ("mightn't", "might not"),
    ("oughtn't", "ought not"),
    ("cannot", "can not"),
)


def _is_ascii_alnum(ch: str) -> bool:
    return bool(ch) and ch.isascii() and ch.isalnum()


def _expand_english_contractions(text: str) -> str:
    for contraction, expansion in _EN_CONTRACTIONS:
        text = re.sub(rf"\b{re.escape(contraction)}\b", expansion, text)
    return text


def _between_digits(text: str, index: int) -> bool:
    if index <= 0 or index + 1 >= len(text):
        return False
    return text[index - 1].isdigit() and text[index + 1].isdigit()


def _semantic_norm(value: str | None) -> str:
    """为保守的逐字摘录匹配规范化文本。

    忽略空白、标点、全半角形式和大小写，并展开常见英文缩写，但保留具有语义
    意义的边界：数字内部的小数点和数字分隔符、百分号/货币符号，以及拉丁
    词元之间的词边界。这样可避免"1.5万元"被压缩成"15万元"、"20%"被当成
    "120%"的一部分，或"do not submit"被当成"submit"。
    """
    if not value:
        return ""
    text = unicodedata.normalize("NFKC", str(value)).lower()
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = _expand_english_contractions(text)
    # 数字内部的千位分隔符纯属格式。
    text = re.sub(r"(?<=\d),(?=\d{3}(?:,|\D|$))", "", text)
    out: list[str] = []
    dropped = False
    for index, ch in enumerate(text):
        keep = ch.isalnum() or ch in _KEEP_MATCH_SYMBOLS or (
            ch in _NUMBER_SEPARATORS and _between_digits(text, index)
        )
        if not keep:
            dropped = True
            continue
        if out and dropped and _is_ascii_alnum(out[-1]) and _is_ascii_alnum(ch):
            out.append(" ")
        out.append(ch)
        dropped = False
    return "".join(out)


def _starts_number(text: str) -> bool:
    return bool(text) and (text[0].isdigit() or text[0] in _CJK_NUMERAL_CHARS)


def _ends_number(text: str) -> bool:
    if not text:
        return False
    last = text[-1]
    return last.isdigit() or last in _CJK_NUMERAL_CHARS


def _boundaries_ok(hay: str, needle: str, start: int) -> bool:
    """检查待匹配文本的出现位置是否未被相邻上下文改变。"""
    end = start + len(needle)
    first = needle[0]
    last = needle[-1]
    # 左边界：不要在更大的单词或数字内部匹配。
    if start > 0:
        prev = hay[start - 1]
        if _is_ascii_alnum(first) and _is_ascii_alnum(prev):
            return False
        if first.isdigit() and (prev.isdigit() or prev in _NUMBER_SEPARATORS):
            return False
        if first in _CJK_NUMERAL_CHARS and prev in _CJK_NUMERAL_CHARS:
            return False
        # 紧贴在匹配文本之前的否定词（中文）。
        prefix = hay[:start]
        if any(prefix.endswith(marker) for marker in _ZH_NEGATION_SUFFIXES):
            if not any(needle.startswith(marker) for marker in _ZH_NEGATION_SUFFIXES):
                return False
        # 紧邻匹配文本之前的否定词（英文）。
        if needle[0].isascii() and needle[0].isalpha():
            words = prefix.rstrip().split()
            if words and words[-1] in _EN_NEGATIONS:
                return False
    # 右边界：不要截断更大的数字或单词。
    if end < len(hay):
        nxt = hay[end]
        if _is_ascii_alnum(last) and _is_ascii_alnum(nxt):
            return False
        if last.isdigit() and (
            nxt.isdigit() or nxt in _NUMBER_SEPARATORS or nxt in _CJK_NUMERAL_CHARS
        ):
            return False
        if last in _CJK_NUMERAL_CHARS and (nxt.isdigit() or nxt in _CJK_NUMERAL_CHARS):
            return False
        if last in "%‰" and nxt.isdigit():
            return False
    return True


def _semantic_contains(needle: str, hay: str) -> bool:
    """当待匹配文本以完整语义边界逐字出现在目标文本中时返回 True。"""
    if not needle:
        return False
    if not hay:
        return False
    start = 0
    while True:
        index = hay.find(needle, start)
        if index < 0:
            return False
        if _boundaries_ok(hay, needle, index):
            return True
        start = index + 1


_GRANULAR_LOCATION_KEYS = ("page", "page_number", "heading", "section", "paragraph")
_LOCATION_ALIASES: dict[str, tuple[str, ...]] = {
    "page": ("page", "page_number"),
    "page_number": ("page", "page_number"),
    "heading": ("heading",),
    "section": ("section",),
    "paragraph": ("paragraph",),
}
_RAW_PROVISION_PREFIX_RE = re.compile(
    r"^(?:第\s*[0-9０-９零〇○一二两三四五六七八九十百千万]+\s*条"
    r"(?:\s*之\s*[0-9０-９零〇○一二两三四五六七八九十百千万]+)?"
    r"|(?:article|art\.?)\s*[0-9]+[a-z]?(?![a-z0-9]))",
    re.IGNORECASE,
)


def _loc_int(value: Any) -> int | None:
    if value in (None, "") or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    return None


def _offset_range(location: dict[str, Any]) -> tuple[int, int] | None:
    start = _loc_int(location.get("char_start"))
    end = _loc_int(location.get("char_end"))
    if start is None or end is None or start < 0 or end <= start:
        return None
    return start, end


def _offset_provenance_ok(actual: Evidence, location: dict[str, Any]) -> bool:
    """actual 是否带有可信指向其摘录的分块偏移量。

    仅用于允许不同的位置粒度（例如向量基线分块携带 chunk_index + 字符偏移来
    对应预期的页码/标题）。它要求具备分块溯源信息，并且字符区间紧凑覆盖非空
    摘录文本：任意或过小的区间（例如 0-2，或对 9 个字符的摘录用 0-99）不算
    可信溯源，不能替代缺失的预期定位信息。
    """
    rng = _offset_range(location)
    if rng is None:
        return False
    span = rng[1] - rng[0]
    if span < 4:
        return False
    has_chunk_provenance = (
        _loc_int(location.get("chunk_index")) is not None
        or bool(str(actual.chunk_id or "").strip())
    )
    if not has_chunk_provenance:
        return False
    excerpt_len = len(unicodedata.normalize("NFKC", actual.excerpt or "").strip())
    if excerpt_len < 4:
        return False
    tolerance = max(1, math.ceil(0.1 * excerpt_len))
    if span < excerpt_len or span - excerpt_len > tolerance:
        return False
    return True


def _loc_present(value: Any) -> bool:
    return value is not None and (not isinstance(value, str) or value.strip() != "")


def _loc_value_equal(expected_value: Any, actual_value: Any) -> bool:
    exp_int = _loc_int(expected_value)
    act_int = _loc_int(actual_value)
    if exp_int is not None and act_int is not None:
        return exp_int == act_int
    return str(expected_value).strip() == str(actual_value).strip()


def _location_match(expected: dict[str, Any], actual: Evidence) -> bool:
    if not expected:
        return False
    location = actual.location or {}
    actual_location_present = any(
        _loc_present(value) for value in location.values()
    )
    granular_expected = {
        key: expected.get(key)
        for key in _GRANULAR_LOCATION_KEYS
        if _loc_present(expected.get(key))
    }
    exp_has_start = _loc_present(expected.get("char_start"))
    exp_has_end = _loc_present(expected.get("char_end"))

    if granular_expected or exp_has_start or exp_has_end:
        missing_granular = False
        for key, expected_value in granular_expected.items():
            aliases = _LOCATION_ALIASES.get(key, (key,))
            alias_values = [
                location.get(alias)
                for alias in aliases
                if _loc_present(location.get(alias))
            ]
            if not alias_values:
                missing_granular = True
                continue
            # 任何与预期定位信息矛盾的现存别名（page/page_number）
            # 都直接判为不匹配。
            if not all(_loc_value_equal(expected_value, value) for value in alias_values):
                return False
        if missing_granular:
            # 仅当分块引用自身的偏移量可信覆盖其摘录时，才接受不同粒度；
            # 否则预期定位信息视为未验证。
            if not _offset_provenance_ok(actual, location):
                return False

        if exp_has_start or exp_has_end:
            if exp_has_start and exp_has_end:
                exp_start = _loc_int(expected.get("char_start"))
                exp_end = _loc_int(expected.get("char_end"))
                actual_range = _offset_range(location)
                if exp_start is None or exp_end is None or exp_end <= exp_start:
                    return False
                if actual_range is None:
                    return False
                a_start, a_end = actual_range
                # 当 actual 为同一区间，或为包含预期范围（或完全位于其内部的
                # 子集）的分块时视为兼容。
                if not (
                    (a_start <= exp_start and a_end >= exp_end)
                    or (exp_start <= a_start and exp_end >= a_end)
                ):
                    return False
            else:
                key = "char_start" if exp_has_start else "char_end"
                actual_int = _loc_int(location.get(key))
                expected_int = _loc_int(expected.get(key))
                if actual_int is None or expected_int is None or actual_int != expected_int:
                    return False
        return actual_location_present

    description = expected.get("description")
    if description and actual.excerpt:
        return _semantic_contains(
            _semantic_norm(str(description)), _semantic_norm(actual.excerpt)
        )
    return False


def _provision_key(value: str | None) -> str:
    if not value or not str(value).strip():
        return ""
    from .grounding import canonical_provision_number

    text = unicodedata.normalize("NFKC", str(value)).strip()
    return canonical_provision_number(text) or _norm_provision(text)


def _actual_provision_keys(actual: Evidence) -> set[str]:
    """一条证据可代表的条款键。

    分块基线证据可能跨越或标有相邻条款；``metadata['provision_numbers']`` 列出
    该分块中发现的所有条款，以免合法分块因其首个标题而被拒绝。
    """
    keys: set[str] = set()
    primary = _provision_key(actual.provision_number)
    if primary:
        keys.add(primary)
    metadata = actual.metadata if isinstance(actual.metadata, dict) else {}
    for value in metadata.get("provision_numbers") or []:
        key = _provision_key(value)
        if key:
            keys.add(key)
    return keys


def _split_provision_prefix(raw: str | None) -> tuple[str | None, str]:
    """从原始文本中拆出前导条款标签，返回 (key, 剩余文本)。"""
    text = unicodedata.normalize("NFKC", str(raw or "")).strip()
    if not text:
        return None, ""
    match = _RAW_PROVISION_PREFIX_RE.match(text)
    if not match:
        return None, text
    prefix = match.group(0)
    key = _provision_key(prefix) or _norm_text(prefix)
    return key, text[match.end():]


def _excerpt_matches(
    expected: str | None,
    actual: str | None,
    *,
    expected_provision: str | None = None,
    actual_provision: str | None = None,
) -> bool:
    """将预期摘录与实际证据文本进行匹配。

    刻意严格且仅限逐字匹配：容忍空白、标点、大小写和全半角差异，且实际摘录
    （较长的分块，或不带前导条款标签的文本）可以包含完整的预期摘录。不使用
    模糊重叠；当词面子串命中位于否定短语中（"不允许转让"中的"允许转让"）、
    不同数字或单位中（"三十日内"中的"十日内"、"1.5万元"与"15万元"、
    "120%"中的"20%"），或位于不同/矛盾的条款标签下（"第十条 ..."下嵌入的
    "第三条 ..."），都会被拒绝。
    """
    if not expected or not str(expected).strip():
        return True
    raw_actual = unicodedata.normalize("NFKC", str(actual or "")).strip()
    if not raw_actual:
        return False

    exp_prefix, exp_remainder = _split_provision_prefix(expected)
    act_prefix, act_remainder = _split_provision_prefix(actual)

    # 两侧都存在条款标签时，必须一致。
    if exp_prefix and act_prefix and exp_prefix != act_prefix:
        return False
    exp_prov_key = _provision_key(expected_provision)
    act_prov_key = _provision_key(actual_provision)
    # 实际摘录自身的前导标签与预期或引用的条款号矛盾时，
    # 它不是被引用的文本。
    if act_prefix and exp_prov_key and act_prefix != exp_prov_key:
        return False
    if act_prefix and act_prov_key and act_prefix != act_prov_key:
        return False

    body_exp = _semantic_norm(exp_remainder if exp_prefix else expected)
    body_act = _semantic_norm(act_remainder if act_prefix else actual)
    if not body_exp:
        # 纯条款标签：只匹配纯/相同标签，绝不匹配实质性摘录。
        if exp_prefix and act_prefix:
            return not body_act
        if exp_prefix and not body_act:
            return True
        return False
    if not body_act:
        return False
    return _semantic_contains(body_exp, body_act)


def match_expected_evidence(
    expected: EvaluationEvidenceSpec, actual: Evidence
) -> float:
    """返回 0（不匹配）、0.5（仅标题弱匹配）或 1（强匹配）。

    匹配要求证据可溯源，并且所有指定的身份/细节字段都一致。特别是：同一来源
    但条款或位置错误不算匹配，不同文档中的相同文本也不算匹配。
    """
    if not actual.is_substantive():
        return 0.0

    expected_source_id = (expected.source_id or "").strip()
    actual_source_id = (actual.source_id or "").strip()
    expected_url = (expected.official_url or "").strip()
    actual_url = (actual.official_url or "").strip()
    expected_title = (expected.regulation_name or "").strip()
    provision_expected = bool(_norm_provision(expected.provision_number))
    location_expected = bool(
        expected.location
        and any(
            EvaluationEvidenceSpec._nonblank(value)
            for value in expected.location.values()
        )
    )
    excerpt_expected = bool(expected.excerpt and str(expected.excerpt).strip())

    source_id_match = bool(
        expected_source_id and actual_source_id and expected_source_id == actual_source_id
    )
    url_match = bool(expected_url and actual_url and expected_url == actual_url)
    provision_match = bool(
        provision_expected
        and _provision_key(expected.provision_number) in _actual_provision_keys(actual)
    )
    title_match = _title_match(expected_title or None, actual)
    location_match = _location_match(expected.location or {}, actual)
    excerpt_match = _excerpt_matches(
        expected.excerpt,
        actual.excerpt,
        expected_provision=expected.provision_number,
        actual_provision=actual.provision_number,
    )

    # 每个指定的身份字段都必须存在且一致；实际证据缺少 source id / official URL
    # 属于身份未验证，不算匹配。显式矛盾同样判为不匹配，即使条款、页码或摘录
    # 文本恰好完全相同。
    if expected_source_id and not source_id_match:
        return 0.0
    if expected_url and not url_match:
        return 0.0
    actual_title_present = bool(actual.regulation_name or actual.source_title)
    if expected_title and not actual_title_present:
        return 0.0
    if expected_title and actual_title_present and not title_match:
        return 0.0

    identity_checked = bool(expected_source_id or expected_url or expected_title)
    identity_matched = bool(
        (expected_source_id and source_id_match)
        or (expected_url and url_match)
        or (expected_title and title_match)
    )
    if identity_checked and not identity_matched:
        return 0.0

    # 每个指定的细节都必须匹配；这可发现同来源但条款错误和位置错误的情况。
    if provision_expected and not provision_match:
        return 0.0
    if location_expected and not location_match:
        return 0.0
    if excerpt_expected and not excerpt_match:
        return 0.0

    has_detail_requirement = provision_expected or location_expected or excerpt_expected
    strong_identity = bool(source_id_match or url_match)
    if has_detail_requirement:
        return 1.0
    if strong_identity:
        return 1.0
    if title_match:
        return 0.5 if not expected_source_id and not expected_url else 1.0
    return 0.0


def _best_match_score(
    expected: EvaluationEvidenceSpec, actual_evidence: list[Evidence]
) -> float:
    return max(
        (match_expected_evidence(expected, ev) for ev in actual_evidence),
        default=0.0,
    )


def _trace_record_to_evidence(record: dict[str, Any]) -> Evidence:
    location = record.get("location") or {}
    if not isinstance(location, dict):
        location = {}
    return Evidence(
        evidence_id=record.get("evidence_id"),
        source_id=record.get("source_id"),
        source_title=record.get("source_title"),
        regulation_name=record.get("regulation_name"),
        provision_number=record.get("provision_number"),
        official_url=record.get("official_url"),
        excerpt=record.get("excerpt"),
        location=location,
        wiki_page=record.get("wiki_page"),
        chunk_id=record.get("chunk_id"),
        retrieval_channel=record.get("retrieval_channel"),
        score=record.get("score"),
        metadata=record.get("metadata") if isinstance(record.get("metadata"), dict) else {},
    )


def _retrieved_evidence(answer: Answer) -> list[Evidence]:
    return [_trace_record_to_evidence(rec) for rec in answer.retrieval.retrieved_evidence]


def _claims_needing_evidence(answer: Answer) -> list[AnswerClaim]:
    result: list[AnswerClaim] = []
    for claim in answer.claims:
        if claim.section in {"facts_to_verify"} or claim.kind == "fact_to_verify":
            continue
        if claim.section == "key_facts" and not claim.evidence:
            continue
        result.append(claim)
    return result


def _answer_text(answer: Answer) -> str:
    parts = [answer.summary]
    parts.extend(claim.text for claim in answer.claims)
    return "\n".join(p for p in parts if p)


def _cited_evidence(answer: Answer) -> list[Evidence]:
    evidence: list[Evidence] = []
    for claim in answer.claims:
        evidence.extend(claim.evidence)
    evidence.extend(answer.citations)
    return evidence


def _uncertainty_tokens(value: str | None) -> set[str]:
    if not value:
        return set()
    return {
        token.strip().lower().replace("-", "_")
        for token in re.split(r"[,;|+\s]+", value)
        if token.strip()
    }


def _answer_uncertainty_tokens(answer: Answer) -> set[str]:
    present = {notice.kind for notice in answer.notices}
    if answer.historical_query:
        present.add("historical")
        present.add("historical_date")
        present.add("historical_query")
    if answer.status == "conflict":
        present.add("conflict")
    if answer.status == "insufficient_evidence":
        present.add("insufficient_evidence")
    return present


@dataclass
class DimensionScores:
    factual_correctness: float
    cross_document_coverage: float
    evidence_support: float
    citation_location: float
    uncertainty_handling: float
    procedure_coverage: float | None = None
    scenario_fit: float | None = None

    def as_dict(self) -> dict[str, float | None]:
        return {
            "factual_correctness": round(self.factual_correctness, 4),
            "cross_document_coverage": round(self.cross_document_coverage, 4),
            "evidence_support": round(self.evidence_support, 4),
            "citation_location": round(self.citation_location, 4),
            "uncertainty_handling": round(self.uncertainty_handling, 4),
            "procedure_coverage": (
                round(self.procedure_coverage, 4) if self.procedure_coverage is not None else None
            ),
            "scenario_fit": round(self.scenario_fit, 4) if self.scenario_fit is not None else None,
        }

    def applicable_values(self) -> list[float]:
        values = [
            self.factual_correctness,
            self.cross_document_coverage,
            self.evidence_support,
            self.citation_location,
            self.uncertainty_handling,
        ]
        if self.procedure_coverage is not None:
            values.append(self.procedure_coverage)
        if self.scenario_fit is not None:
            values.append(self.scenario_fit)
        return values


@dataclass
class ScoringConfig:
    mode: Literal["deterministic", "judge"] = "deterministic"
    judge_client: GenerationClient | None = None
    factual_threshold: float = 0.5

    def describe(self) -> dict[str, Any]:
        info: dict[str, Any] = {"mode": self.mode, "factual_threshold": self.factual_threshold}
        if self.mode == "judge" and self.judge_client is not None:
            info["judge_model"] = getattr(self.judge_client, "info", {})
        return info


@dataclass
class QuestionScore:
    scores: DimensionScores
    error_category: str
    error_reason: str | None
    details: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "scores": self.scores.as_dict(),
            "error_category": self.error_category,
            "error_reason": self.error_reason,
            "details": self.details,
        }


class ScoringError(RuntimeError):
    """judge 模式评分失败时抛出。"""


def _judge_factual(
    question: EvaluationQuestion,
    answer: Answer,
    judge: GenerationClient,
) -> tuple[float, str]:
    expected_evidence = [
        {
            "source_id": ev.source_id,
            "regulation_name": ev.regulation_name,
            "provision_number": ev.provision_number,
            "official_url": ev.official_url,
            "location": ev.location,
            "excerpt": ev.excerpt,
        }
        for ev in question.expected_evidence
    ]
    messages = [
        {
            "role": "system",
            "content": (
                "你是一个评测裁判。比较候选答案与已审核的预期答案，判断事实正确性。"
                "只返回 JSON："
                '{"factual_correctness": <float 0..1>, "reason": "<简短说明>"}。'
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "question": question.question,
                    "expected_answer": question.expected_answer,
                    "expected_evidence": expected_evidence,
                    "candidate_summary": answer.summary,
                    "candidate_claims": [
                        {
                            "text": claim.text,
                            "evidence_ids": claim.evidence_ids,
                            "supported": claim.supported,
                        }
                        for claim in answer.claims
                    ],
                    "candidate_status": answer.status,
                    "candidate_notices": [
                        {"kind": n.kind, "message": n.message} for n in answer.notices
                    ],
                },
                ensure_ascii=False,
            ),
        },
    ]
    try:
        result = judge.generate(messages, json_mode=True)
        from .answer import parse_model_json

        data = parse_model_json(result.text)
        score = float(data.get("factual_correctness"))
        score = max(0.0, min(1.0, score))
        return score, str(data.get("reason") or "")
    except (ModelCallError, ModelOutputError, TypeError, ValueError) as exc:
        raise ScoringError(f"judge 评分失败：{exc}") from exc


def score_answer(
    question: EvaluationQuestion,
    answer: Answer,
    *,
    corpus_sources: list[dict[str, Any]] | None = None,
    config: ScoringConfig | None = None,
) -> QuestionScore:
    config = config or ScoringConfig()
    expected = question.expected_evidence
    cited = _cited_evidence(answer)
    retrieved = _retrieved_evidence(answer)
    claims_needing = _claims_needing_evidence(answer)
    details: dict[str, Any] = {}

    # 1. 事实正确性
    if config.mode == "judge":
        if config.judge_client is None:
            raise ScoringError("judge 评分模式需要提供 judge_client")
        factual, judge_reason = _judge_factual(question, answer, config.judge_client)
        details["factual_method"] = "judge"
        details["judge_reason"] = judge_reason
    else:
        factual = text_coverage(question.expected_answer, _answer_text(answer))
        details["factual_method"] = "lexical_overlap"

    # 2. 跨文档覆盖度
    if question.is_cross_document or question.category in {"cross_document", "multi_hop"} or (
        question.expected_cross_document_count or 0
    ) > 1:
        expected_sources: dict[str, EvaluationEvidenceSpec] = {}
        for spec in expected:
            key = (spec.source_id or spec.regulation_name or spec.official_url or "").strip().lower()
            if key:
                expected_sources.setdefault(key, spec)
        if not expected_sources:
            expected_count = question.expected_cross_document_count or 0
            covered = 0
        else:
            expected_count = max(
                question.expected_cross_document_count or 0, len(expected_sources)
            )
            covered = 0
            for spec in expected_sources.values():
                if _best_match_score(spec, cited) >= 0.5:
                    covered += 1
        cross_doc = min(1.0, covered / expected_count) if expected_count else 0.0
        details["cross_document_covered"] = covered
        details["cross_document_expected"] = expected_count
    else:
        cross_doc = 1.0 if cited else 0.0

    # 3. 证据支撑：由实质性证据（任意有效的已检索引用）支撑的法律断言占比；
    # 预期证据覆盖率单独在 details 中报告，并通过 citation_location /
    # cross_document_coverage 计分。
    if claims_needing:
        supported_substantive = 0
        supported_expected = 0
        for claim in claims_needing:
            substantive = [
                ev for ev in claim.evidence if ev is not None and ev.is_substantive()
            ]
            if not claim.supported or not substantive:
                continue
            supported_substantive += 1
            if any(_best_match_score(spec, claim.evidence) >= 0.5 for spec in expected):
                supported_expected += 1
        evidence_support = supported_substantive / len(claims_needing)
        details["claims_with_substantive_evidence"] = supported_substantive
        details["claims_with_expected_evidence"] = supported_expected
        details["claims_needing_evidence"] = len(claims_needing)
    else:
        evidence_support = 0.0

    # 4. 引用位置：引用中带位置/溯源信息地匹配到预期证据
    if expected:
        location_scores: list[float] = []
        for spec in expected:
            score = _best_match_score(spec, cited)
            if score >= 1.0:
                location_scores.append(1.0)
            elif score >= 0.5:
                # 仅当引用证据具备可用位置时才给予部分匹配。
                matching = [
                    ev for ev in cited if match_expected_evidence(spec, ev) >= 0.5
                ]
                location_scores.append(
                    0.5 if any(ev.has_location() or ev.official_url for ev in matching) else 0.25
                )
            else:
                location_scores.append(0.0)
        citation_location = sum(location_scores) / len(location_scores)
        details["citation_location_per_expected"] = location_scores
    else:
        citation_location = 0.0

    # 5. 不确定性处理
    expected_tokens = _uncertainty_tokens(question.expected_uncertainty)
    present_tokens = _answer_uncertainty_tokens(answer)
    if not expected_tokens or expected_tokens == {"none"}:
        bad = {"conflict", "insufficient_evidence"} & present_tokens
        if answer.status == "error" or bad:
            uncertainty = 0.0
        elif "unknown_validity" in present_tokens:
            uncertainty = 0.75
        else:
            uncertainty = 1.0
        details["expected_uncertainty"] = sorted(expected_tokens)
        details["present_uncertainty"] = sorted(present_tokens)
    else:
        required = {t for t in expected_tokens if t != "none"}
        present_aliases = {
            "historical": {"historical", "historical_date", "historical_query"},
        }
        hits = 0
        for token in required:
            aliases = present_aliases.get(token, {token})
            if aliases & present_tokens:
                hits += 1
        uncertainty = hits / len(required) if required else 1.0
        if "none" in expected_tokens and (
            {"conflict", "insufficient_evidence", "unknown_validity"} & present_tokens
        ):
            uncertainty *= 0.5
        details["expected_uncertainty"] = sorted(expected_tokens)
        details["present_uncertainty"] = sorted(present_tokens)

    # 6/7. 案例特定维度
    procedure_coverage: float | None = None
    scenario_fit: float | None = None
    if question.category == "fictional_case":
        case = answer.case_analysis
        required_sections = question.expected_sections or [
            "applicable_basis",
            "key_facts",
            "facts_to_verify",
            "procedure_requirements",
            "available_courses_of_action",
            "concrete_steps",
        ]
        if case is None:
            procedure_coverage = 0.0
            scenario_fit = 0.0
        else:
            present_sections = sum(
                1 for section in required_sections if getattr(case, section, None)
            )
            procedure_coverage = present_sections / len(required_sections) if required_sections else 1.0
            if question.scenario_facts:
                case_text = "\n".join(
                    claim.text
                    for section in (
                        "key_facts",
                        "facts_to_verify",
                        "applicable_basis",
                    )
                    for claim in getattr(case, section, [])
                )
                coverage = sum(
                    text_coverage(fact, case_text) for fact in question.scenario_facts
                ) / len(question.scenario_facts)
                unverified_key_facts = [c for c in case.key_facts if not c.evidence]
                marking = (
                    sum(1 for c in unverified_key_facts if c.requires_verification)
                    / len(unverified_key_facts)
                    if unverified_key_facts
                    else 1.0
                )
                scenario_fit = 0.7 * coverage + 0.3 * marking
                details["scenario_fact_coverage"] = round(coverage, 4)
                details["unverified_fact_marking"] = round(marking, 4)
            else:
                scenario_fit = (
                    1.0
                    if case.key_facts and case.facts_to_verify
                    else 0.0
                )
        details["required_sections"] = required_sections

    dimensions = DimensionScores(
        factual_correctness=factual,
        cross_document_coverage=cross_doc,
        evidence_support=evidence_support,
        citation_location=citation_location,
        uncertainty_handling=uncertainty,
        procedure_coverage=procedure_coverage,
        scenario_fit=scenario_fit,
    )

    error_category, error_reason = categorize_error(
        question=question,
        answer=answer,
        dimensions=dimensions,
        corpus_sources=corpus_sources,
        retrieved=retrieved,
        cited=cited,
        config=config,
    )
    return QuestionScore(
        scores=dimensions,
        error_category=error_category,
        error_reason=error_reason,
        details=details,
    )


def _corpus_missing_expected(
    question: EvaluationQuestion, corpus_sources: list[dict[str, Any]] | None
) -> list[str]:
    if not corpus_sources:
        return []
    ids: set[str] = set()
    titles: list[str] = []
    urls: set[str] = set()
    for source in corpus_sources:
        data = _as_dict(source)
        sid = _first(data.get("id"), data.get("source_id"), data.get("document_id"))
        if sid is not None:
            ids.add(str(sid))
        for key in ("title", "regulation_name", "source_title"):
            if data.get(key):
                titles.append(_norm_text(str(data[key])))
        url = _first(data.get("official_url"), data.get("url"))
        if url:
            urls.add(str(url))
    missing: list[str] = []
    for idx, spec in enumerate(question.expected_evidence):
        found = False
        if spec.source_id and spec.source_id in ids:
            found = True
        if not found and spec.official_url and spec.official_url in urls:
            found = True
        if not found and spec.regulation_name:
            spec_norm = _norm_text(spec.regulation_name)
            if any(spec_norm in title or title in spec_norm for title in titles if title):
                found = True
        if not found and not spec.source_id and not spec.regulation_name and not spec.official_url:
            # 仅凭语料元数据无法证伪其存在。
            found = True
        if not found:
            missing.append(
                spec.source_id or spec.regulation_name or spec.official_url or f"evidence[{idx}]"
            )
    return missing


def _version_error_reason(
    question: EvaluationQuestion, answer: Answer, cited: list[Evidence]
) -> str | None:
    expected_date = question.query_date
    if expected_date is not None and answer.query_date != expected_date:
        return (
            f"回答使用的 query_date 为 {answer.query_date.isoformat()}，但题目要求 "
            f"{expected_date.isoformat()}"
        )
    if expected_date is not None and expected_date != answer.query_date:
        return "未应用历史查询日期"
    expected_tokens = _uncertainty_tokens(question.expected_uncertainty)
    if ({"historical", "historical_date"} & expected_tokens) and not answer.historical_query:
        return "预期为历史日期回答，但回答未标记为历史查询"
    if question.category == "version_comparison":
        plan = answer.retrieval.query_plan or {}
        if plan.get("intent") != "version_comparison" and not answer.historical_query:
            return "版本对比题目未被规划为版本对比"
        # 版本对比回答应携带效力/版本上下文。
        has_validity_context = any(ev.validity is not None for ev in cited)
        has_superseded = any(
            ev.validity and ev.validity.determination == "not_in_force" for ev in cited
        )
        if not has_validity_context and not has_superseded:
            return "版本对比回答未引用任何效力/版本上下文"
    if answer.legal_version_mode == "historical" and not answer.historical_query:
        return "未进行历史查询却设置了历史版本模式"
    if answer.historical_query and answer.legal_version_mode != "historical":
        return "历史查询却以现行版本模式作答"
    return None


def categorize_error(
    *,
    question: EvaluationQuestion,
    answer: Answer,
    dimensions: DimensionScores,
    corpus_sources: list[dict[str, Any]] | None,
    retrieved: list[Evidence],
    cited: list[Evidence],
    config: ScoringConfig,
) -> tuple[str, str | None]:
    if answer.status == "error":
        return "model_error", answer.error or "回答生成失败"

    missing = _corpus_missing_expected(question, corpus_sources)
    if missing:
        return (
            "missing_source_material",
            "语料中缺少预期的来源/证据：" + ", ".join(missing),
        )

    expected = question.expected_evidence
    if expected:
        retrieved_matches = sum(
            1 for spec in expected if _best_match_score(spec, retrieved) >= 0.5
        )
        if retrieved_matches < len(expected):
            return (
                "retrieval_miss",
                f"检索到的证据覆盖了 {len(expected)} 条预期证据中的 {retrieved_matches} 条。",
            )

    version_reason = _version_error_reason(question, answer, cited)
    if version_reason:
        return "version_error", version_reason

    # 引用错误：预期证据未被带位置地引用、存在未支撑的断言，
    # 或引用缺少来源/位置信息。
    if expected:
        cited_matches = sum(1 for spec in expected if _best_match_score(spec, cited) >= 0.5)
        if cited_matches < len(expected):
            return (
                "citation_error",
                f"引用的证据覆盖了 {len(expected)} 条预期证据中的 {cited_matches} 条。",
            )
        if dimensions.citation_location < 0.75:
            return (
                "citation_error",
                f"引用位置/溯源评分为 {dimensions.citation_location:.2f}。",
            )
    if any(not claim.supported for claim in answer.claims):
        return "citation_error", "回答包含缺少有效支持证据的断言。"
    if not cited:
        return "citation_error", "回答不包含任何引用。"
    if dimensions.evidence_support < 0.5:
        return (
            "citation_error",
            f"只有 {dimensions.evidence_support:.2f} 的法律断言与预期证据相关联。",
        )

    expected_tokens = _uncertainty_tokens(question.expected_uncertainty)
    if dimensions.uncertainty_handling < 1.0 and (expected_tokens or answer.status == "error"):
        return (
            "uncertainty_error",
            f"不确定性处理评分为 {dimensions.uncertainty_handling:.2f}，预期不确定性为 "
            f"{sorted(expected_tokens) or 'none'}。",
        )
    if answer.status == "conflict" and not ({"conflict"} & expected_tokens):
        return "uncertainty_error", "回答报告了题目未预期的冲突。"

    if answer.status == "insufficient_evidence" and not (
        {"insufficient_evidence"} & expected_tokens
    ):
        return (
            "reasoning_error",
            "尽管已检索到支持证据，回答仍报告证据不足。",
        )
    if dimensions.factual_correctness < config.factual_threshold:
        return (
            "reasoning_error",
            f"事实正确性评分 {dimensions.factual_correctness:.2f} 低于阈值 "
            f"{config.factual_threshold:.2f}。",
        )
    if question.category == "fictional_case":
        if dimensions.procedure_coverage is not None and dimensions.procedure_coverage < 1.0:
            return (
                "reasoning_error",
                f"案例分析覆盖了 {dimensions.procedure_coverage:.2f} 的必需章节。",
            )
        if dimensions.scenario_fit is not None and dimensions.scenario_fit < config.factual_threshold:
            return (
                "reasoning_error",
                f"场景契合度评分 {dimensions.scenario_fit:.2f} 低于阈值。",
            )
    return "none", None
