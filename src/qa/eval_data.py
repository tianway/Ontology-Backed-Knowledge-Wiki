"""评测数据集格式、校验与审核状态门控。

支持格式：
- JSON：问题对象组成的列表，或 ``{"questions": [...]}``。
- CSV：每行一个问题，列表/对象列以 JSON 编码。

只有 ``review_status == "approved"`` 的问题才能进入正式评测运行。
未审核（``pending``）和被 ``rejected`` 的问题会被排除并报告，绝不静默丢弃。
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable, Literal

from pydantic import ValidationError

from .backend import _parse_date, _parse_datetime
from .models import EvaluationQuestion, is_draft_placeholder_text

CSV_COLUMNS = [
    "id",
    "question",
    "category",
    "expected_answer",
    "expected_evidence",
    "expected_cross_document_count",
    "expected_uncertainty",
    "query_date",
    "is_cross_document",
    "review_status",
    "reviewer",
    "reviewed_at",
    "notes",
    "scenario_facts",
    "expected_sections",
    "metadata",
]

CATEGORIES = (
    "provision_lookup",
    "version_comparison",
    "multi_hop",
    "cross_document",
    "fictional_case",
    "concept",
)


class EvaluationDataError(ValueError):
    """评测数据集无法加载或校验失败时抛出。"""


@dataclass
class DatasetIssue:
    location: str
    message: str


@dataclass
class DatasetValidationReport:
    total: int
    approved: int
    pending: int
    rejected: int
    cross_document: int
    categories: dict[str, int] = field(default_factory=dict)
    issues: list[DatasetIssue] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return not self.issues

    def as_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "approved": self.approved,
            "pending": self.pending,
            "rejected": self.rejected,
            "cross_document": self.cross_document,
            "categories": dict(self.categories),
            "issues": [{"location": i.location, "message": i.message} for i in self.issues],
            "valid": self.valid,
        }


@dataclass
class ApprovedSelection:
    approved: list[EvaluationQuestion]
    excluded_pending: list[EvaluationQuestion]
    excluded_rejected: list[EvaluationQuestion]

    @property
    def excluded(self) -> list[EvaluationQuestion]:
        return self.excluded_pending + self.excluded_rejected

    def summary(self) -> dict[str, Any]:
        return {
            "approved_count": len(self.approved),
            "excluded_pending_count": len(self.excluded_pending),
            "excluded_rejected_count": len(self.excluded_rejected),
            "excluded_pending_ids": [q.id for q in self.excluded_pending],
            "excluded_rejected_ids": [q.id for q in self.excluded_rejected],
        }


def _parse_json_cell(value: Any, *, field_name: str, location: str, default: Any) -> Any:
    if value is None or (isinstance(value, str) and value.strip() == ""):
        return default
    if isinstance(value, (list, dict)):
        return value
    try:
        return json.loads(str(value))
    except json.JSONDecodeError as exc:
        raise EvaluationDataError(
            f"{location}: 列 {field_name!r} 不是合法的 JSON：{exc}"
        ) from exc


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n", ""}:
        return False
    raise ValueError(f"不是布尔值：{value!r}")


def _normalize_question_dict(
    raw: dict[str, Any], *, location: str, source_format: Literal["json", "csv"]
) -> EvaluationQuestion:
    data = dict(raw)
    if source_format == "csv":
        for list_field, default in (
            ("expected_evidence", []),
            ("scenario_facts", []),
            ("expected_sections", []),
            ("metadata", {}),
        ):
            data[list_field] = _parse_json_cell(
                data.get(list_field), field_name=list_field, location=location, default=default
            )
        if data.get("expected_cross_document_count") in ("", None):
            data["expected_cross_document_count"] = None
        else:
            try:
                data["expected_cross_document_count"] = int(data["expected_cross_document_count"])
            except (TypeError, ValueError) as exc:
                raise EvaluationDataError(
                    f"{location}: expected_cross_document_count 必须是整数"
                ) from exc
        try:
            data["is_cross_document"] = _parse_bool(data.get("is_cross_document"))
        except ValueError as exc:
            raise EvaluationDataError(f"{location}: {exc}") from exc
        if data.get("query_date") in ("", None):
            data["query_date"] = None
        else:
            parsed_date = _parse_date(data["query_date"])
            if parsed_date is None:
                raise EvaluationDataError(f"{location}: query_date 不是合法日期")
            data["query_date"] = parsed_date
        if data.get("reviewed_at") in ("", None):
            data["reviewed_at"] = None
        else:
            parsed_dt = _parse_datetime(data["reviewed_at"])
            if parsed_dt is None:
                raise EvaluationDataError(f"{location}: reviewed_at 不是合法日期时间")
            data["reviewed_at"] = parsed_dt
        for optional in ("reviewer", "notes", "expected_uncertainty", "expected_cross_document_count"):
            if data.get(optional) == "":
                data[optional] = None
        data.setdefault("review_status", "pending")
    # 无论来源格式如何，都统一处理可选字段的空值。
    if data.get("query_date") in ("", None):
        data["query_date"] = None
    if data.get("reviewed_at") in ("", None):
        data["reviewed_at"] = None
    if data.get("expected_cross_document_count") in ("", None):
        data["expected_cross_document_count"] = None
    for optional in ("reviewer", "notes", "expected_uncertainty"):
        if data.get(optional) == "":
            data[optional] = None
    if data.get("metadata") in (None, ""):
        data["metadata"] = {}
    if not isinstance(data.get("metadata", {}), dict):
        raise EvaluationDataError(f"{location}: metadata 必须是对象")
    try:
        return EvaluationQuestion.model_validate(data)
    except ValidationError as exc:
        messages = "; ".join(
            f"{'.'.join(str(p) for p in err['loc']) or 'question'}: {err['msg']}"
            for err in exc.errors()
        )
        raise EvaluationDataError(f"{location}: {messages}") from exc


def load_questions(path: str | Path) -> list[EvaluationQuestion]:
    """从 JSON 或 CSV 文件加载并校验评测问题。"""
    path = Path(path)
    if not path.exists():
        raise EvaluationDataError(f"未找到评测数据集：{path}")
    suffix = path.suffix.lower()
    if suffix == ".json":
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise EvaluationDataError(f"{path}: JSON 无效：{exc}") from exc
        if isinstance(raw, dict):
            raw_questions = raw.get("questions")
        else:
            raw_questions = raw
        if not isinstance(raw_questions, list):
            raise EvaluationDataError(
                f"{path}: 应为问题列表，或包含 'questions' 列表的对象"
            )
        questions: list[EvaluationQuestion] = []
        for idx, item in enumerate(raw_questions):
            if not isinstance(item, dict):
                raise EvaluationDataError(f"{path}: 索引 {idx} 处的问题必须是对象")
            questions.append(
                _normalize_question_dict(
                    item, location=f"{path.name}[{idx}]", source_format="json"
                )
            )
        return questions
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise EvaluationDataError(f"{path}: CSV 缺少表头行")
            missing = [
                col
                for col in ("id", "question", "category", "expected_answer")
                if col not in reader.fieldnames
            ]
            if missing:
                raise EvaluationDataError(
                    f"{path}: CSV 缺少必需列：{', '.join(missing)}"
                )
            questions = []
            for row_num, row in enumerate(reader, start=2):
                questions.append(
                    _normalize_question_dict(
                        row, location=f"{path.name}:row {row_num}", source_format="csv"
                    )
                )
        return questions
    raise EvaluationDataError(f"不支持的评测数据集格式：{path.suffix!r}")


def save_questions(path: str | Path, questions: Iterable[EvaluationQuestion]) -> None:
    """将问题写成可审核的 JSON 或 CSV（格式由后缀推断）。"""
    path = Path(path)
    questions = list(questions)
    if path.suffix.lower() == ".json":
        payload = {"questions": [q.model_dump(mode="json") for q in questions]}
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return
    if path.suffix.lower() == ".csv":
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            for question in questions:
                data = question.model_dump(mode="json")
                row: dict[str, Any] = {}
                for col in CSV_COLUMNS:
                    value = data.get(col)
                    if isinstance(value, (list, dict)):
                        row[col] = json.dumps(value, ensure_ascii=False)
                    elif value is None:
                        row[col] = ""
                    else:
                        row[col] = value
                writer.writerow(row)
        return
    raise EvaluationDataError(f"不支持的评测数据集格式：{path.suffix!r}")


def select_approved(questions: Iterable[EvaluationQuestion]) -> ApprovedSelection:
    approved: list[EvaluationQuestion] = []
    pending: list[EvaluationQuestion] = []
    rejected: list[EvaluationQuestion] = []
    for question in questions:
        if question.review_status == "approved":
            approved.append(question)
        elif question.review_status == "rejected":
            rejected.append(question)
        else:
            pending.append(question)
    return ApprovedSelection(approved=approved, excluded_pending=pending, excluded_rejected=rejected)


def validate_questions(questions: Iterable[EvaluationQuestion]) -> DatasetValidationReport:
    questions = list(questions)
    issues: list[DatasetIssue] = []
    seen_ids: set[str] = set()
    categories: dict[str, int] = {}
    cross_doc = 0
    for idx, question in enumerate(questions):
        location = f"question[{idx}] id={question.id!r}"
        if question.id in seen_ids:
            issues.append(DatasetIssue(location=location, message="问题 id 重复"))
        seen_ids.add(question.id)
        categories[question.category] = categories.get(question.category, 0) + 1
        if question.is_cross_document or question.category in {"cross_document", "multi_hop"}:
            cross_doc += 1
        if question.category == "fictional_case":
            if not question.scenario_facts:
                issues.append(
                    DatasetIssue(
                        location=location,
                        message="fictional_case 问题应列出 scenario_facts",
                    )
                )
        if question.review_status == "approved":
            if not question.expected_evidence:
                issues.append(
                    DatasetIssue(
                        location=location,
                        message="已通过审核的问题必须包含 expected_evidence",
                    )
                )
            for ev_idx, spec in enumerate(question.expected_evidence):
                if spec.is_blank():
                    issues.append(
                        DatasetIssue(
                            location=location,
                            message=(
                                f"已通过审核的问题 expected_evidence[{ev_idx}] 为空；"
                                "请提供来源与位置信息"
                            ),
                        )
                    )
                    continue
                if not spec.has_source_identifier():
                    issues.append(
                        DatasetIssue(
                            location=location,
                            message=(
                                f"已通过审核的问题 expected_evidence[{ev_idx}] 必须"
                                "标明来源（source_id、regulation_name 或 official_url）"
                            ),
                        )
                    )
                if not spec.has_traceable_detail():
                    issues.append(
                        DatasetIssue(
                            location=location,
                            message=(
                                f"已通过审核的问题 expected_evidence[{ev_idx}] 必须包含"
                                " provision_number、location 或 excerpt"
                            ),
                        )
                    )
            if is_draft_placeholder_text(question.expected_answer):
                issues.append(
                    DatasetIssue(
                        location=location,
                        message=(
                            "已通过审核的问题不得使用草稿占位 "
                            "expected_answer；请替换为经审核的参考答案"
                        ),
                    )
                )
            if not question.reviewer or not question.reviewer.strip() or not question.reviewed_at:
                issues.append(
                    DatasetIssue(
                        location=location,
                        message="已通过审核的问题必须记录 reviewer 和 reviewed_at",
                    )
                )
    selection = select_approved(questions)
    return DatasetValidationReport(
        total=len(questions),
        approved=len(selection.approved),
        pending=len(selection.excluded_pending),
        rejected=len(selection.excluded_rejected),
        cross_document=cross_doc,
        categories=categories,
        issues=issues,
    )


def approved_for_evaluation(path_or_questions: str | Path | Iterable[EvaluationQuestion]) -> ApprovedSelection:
    if isinstance(path_or_questions, (str, Path)):
        questions = load_questions(path_or_questions)
    else:
        questions = list(path_or_questions)
    report = validate_questions(questions)
    if not report.valid:
        details = "; ".join(f"{i.location}: {i.message}" for i in report.issues)
        raise EvaluationDataError(f"评测数据集校验失败：{details}")
    return select_approved(questions)
