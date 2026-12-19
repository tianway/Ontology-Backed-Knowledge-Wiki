"""Runnable evaluation for Wiki-as-SSOT and the vector RAG baseline."""

from __future__ import annotations

import csv
import hashlib
import json
import time
import uuid
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Literal

from .answer import VectorRAGEngine, WikiQAEngine
from .backend import SharedBackendAdapter
from .eval_data import (
    EvaluationDataError,
    ApprovedSelection,
    load_questions,
    select_approved,
    validate_questions,
)
from .models import (
    Answer,
    EvaluationQuestion,
    QueryOptions,
    QueryRequest,
    utcnow,
)
from .scoring import ScoringConfig, ScoringError, score_answer
from .user_role import normalize_user_role

ApproachName = Literal["wiki_ssot", "vector_rag"]
DEFAULT_APPROACHES: tuple[ApproachName, ...] = ("wiki_ssot", "vector_rag")


class EvaluationConfigurationError(ValueError):
    """Raised when an evaluation run is misconfigured."""


@dataclass
class QuestionResult:
    question_id: str
    category: str
    question: str
    approach: str
    status: str
    error_category: str
    error_reason: str | None
    scores: dict[str, float | None] | None
    runtime_ms: float
    answer: Answer | None = None
    review: dict[str, Any] = field(default_factory=dict)
    expected: dict[str, Any] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "category": self.category,
            "question": self.question,
            "approach": self.approach,
            "status": self.status,
            "error_category": self.error_category,
            "error_reason": self.error_reason,
            "scores": self.scores,
            "runtime_ms": round(self.runtime_ms, 3),
            "review": self.review,
            "expected": self.expected,
            "details": self.details,
            "answer": self.answer.model_dump(mode="json") if self.answer is not None else None,
        }


@dataclass
class ApproachSummary:
    approach: str
    question_count: int = 0
    error_count: int = 0
    error_category_counts: dict[str, int] = field(default_factory=dict)
    average_scores: dict[str, float | None] = field(default_factory=dict)
    total_runtime_ms: float = 0.0
    average_runtime_ms: float = 0.0
    status_counts: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "approach": self.approach,
            "question_count": self.question_count,
            "error_count": self.error_count,
            "error_category_counts": dict(self.error_category_counts),
            "average_scores": dict(self.average_scores),
            "total_runtime_ms": round(self.total_runtime_ms, 3),
            "average_runtime_ms": round(self.average_runtime_ms, 3),
            "status_counts": dict(self.status_counts),
        }


@dataclass
class EvaluationReport:
    report_version: str
    run_id: str
    config: dict[str, Any]
    dataset: dict[str, Any]
    results: list[QuestionResult]
    summaries: dict[str, ApproachSummary]
    failure_cases: list[QuestionResult]
    started_at: datetime
    finished_at: datetime
    runtime_ms: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "report_version": self.report_version,
            "run_id": self.run_id,
            "config": self.config,
            "dataset": self.dataset,
            "summaries": {k: v.as_dict() for k, v in self.summaries.items()},
            "results": [r.as_dict() for r in self.results],
            "failure_cases": [r.as_dict() for r in self.failure_cases],
            "started_at": self.started_at.isoformat(),
            "finished_at": self.finished_at.isoformat(),
            "runtime_ms": round(self.runtime_ms, 3),
        }


def _engine_model_signature(engine: Any) -> dict[str, Any]:
    info = getattr(getattr(engine, "llm", None), "info", {}) or {}
    return {
        "provider": info.get("provider"),
        "model": info.get("model"),
        "model_version": info.get("model_version"),
        "base_url": info.get("base_url"),
        "temperature": info.get("temperature"),
        "max_tokens": info.get("max_tokens"),
    }


def _validate_same_generation_model(engines: dict[str, Any]) -> dict[str, Any]:
    signatures = {name: _engine_model_signature(engine) for name, engine in engines.items()}
    unique = {
        (sig.get("provider"), sig.get("model"), sig.get("base_url"), sig.get("temperature"))
        for sig in signatures.values()
    }
    if len(unique) > 1:
        raise EvaluationConfigurationError(
            "Wiki-as-SSOT and vector RAG baseline must use the same generation model "
            f"configuration; got {signatures}"
        )
    if len(engines) > 1:
        first = next(iter(signatures.values()))
        if not first.get("model"):
            raise EvaluationConfigurationError(
                "Generation client must expose its model identifier for comparable evaluation."
            )
    return signatures


def _retrieval_config_record(engine: Any) -> dict[str, Any]:
    record: dict[str, Any] = {}
    retriever = getattr(engine, "retriever", None)
    if retriever is not None:
        record["retrieval_params"] = getattr(
            getattr(retriever, "config", None), "describe", lambda: {}
        )()
        if hasattr(retriever, "config_description"):
            record["chunking"] = retriever.config_description
        index = getattr(retriever, "index", None)
        if index is not None and hasattr(index, "config_description"):
            record["chunking"] = index.config_description
        auto_index = getattr(retriever, "_auto_index", None)
        if auto_index is not None and hasattr(auto_index, "config_description"):
            record["chunking"] = auto_index.config_description
        record["retriever_class"] = type(retriever).__name__
    if hasattr(engine, "prompt_version"):
        record["prompt_version"] = engine.prompt_version
    if hasattr(engine, "approach_label"):
        record["approach_label"] = engine.approach_label
    return record


def _dataset_hash(questions: list[EvaluationQuestion]) -> str:
    payload = json.dumps(
        [q.model_dump(mode="json") for q in questions], ensure_ascii=False, sort_keys=True
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


_REVISION_METADATA_KEYS = (
    "wiki_revision",
    "wiki_revision_short",
    "index_revision",
    "index_version",
    "source_revision",
    "corpus_revision",
    "git_revision",
    "git_commit",
    "commit",
    "ontology_revision",
    "ontology_version",
    "built_at",
    "published_at",
    "active_since",
    "sync_run_id",
)

_ANSWER_METADATA_EXTRAS = {"approach", "error"}


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _canonical_digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _version_signal(metadata: Any) -> dict[str, Any]:
    """Extract fields that identify one published index/corpus snapshot.

    Known revision fields are preferred so unrelated metadata additions do not
    look like drift.  Older backends without revision-named fields fall back to
    the whole metadata mapping (minus fields the QA layer adds itself).
    """
    if not isinstance(metadata, dict):
        return {}
    revision = {
        key: metadata.get(key)
        for key in _REVISION_METADATA_KEYS
        if key in metadata and metadata.get(key) is not None
    }
    if revision:
        return revision
    return {
        key: value
        for key, value in metadata.items()
        if key not in _ANSWER_METADATA_EXTRAS
    }


def _engine_backend_object(engine: Any) -> Any | None:
    adapter = getattr(engine, "adapter", None)
    if adapter is not None:
        return adapter
    retriever = getattr(engine, "retriever", None)
    if retriever is not None:
        backend = getattr(retriever, "backend", None)
        if backend is not None:
            return backend
    return getattr(engine, "backend", None)


def _read_engine_backend_state(
    engine: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read index metadata plus a version/source fingerprint for one engine."""
    backend_obj = _engine_backend_object(engine)
    if backend_obj is None:
        return {}, {
            "version": {},
            "sources_sha256": _canonical_digest([]),
        }
    adapter = (
        backend_obj
        if isinstance(backend_obj, SharedBackendAdapter)
        else SharedBackendAdapter(backend_obj)
    )
    metadata: dict[str, Any] = {}
    metadata_error: str | None = None
    try:
        raw_metadata = adapter.index_metadata()
        if isinstance(raw_metadata, dict):
            metadata = dict(raw_metadata)
    except Exception as exc:  # pragma: no cover - defensive around shared backend
        metadata_error = f"{type(exc).__name__}: {exc}"

    raw_sources: list[Any] = []
    sources_error: str | None = None
    try:
        raw_sources = list(adapter.list_sources() or [])
    except Exception as exc:  # pragma: no cover - defensive around shared backend
        sources_error = f"{type(exc).__name__}: {exc}"
    source_records = sorted(_canonical_json(item) for item in raw_sources)

    fingerprint: dict[str, Any] = {
        "version": _version_signal(metadata),
        "sources_sha256": _canonical_digest(source_records),
    }
    if metadata_error:
        fingerprint["metadata_error"] = metadata_error
    if sources_error:
        fingerprint["sources_error"] = sources_error
    return metadata, fingerprint


def _collect_backend_slots(
    engine: Any, seen: set[tuple[Any, ...]]
) -> list[tuple[Any, str, Any]]:
    """Find the mutable adapter/backend attributes an engine retrieves through."""
    slots: list[tuple[Any, str, Any]] = []

    def visit(owner: Any, attr: str) -> None:
        if owner is None:
            return
        current_owner, current_attr = owner, attr
        current_obj = getattr(owner, attr, None)
        if current_obj is None:
            return
        while isinstance(current_obj, SharedBackendAdapter):
            wrapper_key = ("wrapper", id(current_obj))
            if wrapper_key in seen:
                return
            seen.add(wrapper_key)
            current_owner, current_attr = current_obj, "backend"
            current_obj = getattr(current_obj, "backend", None)
            if current_obj is None:
                return
        slot_key = ("slot", id(current_owner), current_attr)
        if slot_key in seen:
            return
        seen.add(slot_key)
        slots.append((current_owner, current_attr, current_obj))

    visit(engine, "adapter")
    visit(engine, "backend")
    retriever = getattr(engine, "retriever", None)
    if retriever is not None:
        visit(retriever, "backend")
    return slots


class EvaluationRunner:
    """Runs approved questions against both approaches with one model config."""

    def __init__(
        self,
        wiki_engine: WikiQAEngine,
        vector_engine: VectorRAGEngine,
        *,
        scoring_config: ScoringConfig | None = None,
        today: date | None = None,
        corpus_sources: list[dict[str, Any]] | None = None,
        dataset_path: str | Path | None = None,
    ) -> None:
        self.engines: dict[str, Any] = {
            "wiki_ssot": wiki_engine,
            "vector_rag": vector_engine,
        }
        self.scoring_config = scoring_config or ScoringConfig()
        self.today = today
        self.corpus_sources = corpus_sources
        self.dataset_path = Path(dataset_path) if dataset_path else None

    def _resolve_corpus_sources(self) -> list[dict[str, Any]] | None:
        if self.corpus_sources is not None:
            return self.corpus_sources
        engine = self.engines["wiki_ssot"]
        try:
            sources = engine.adapter.list_sources()
        except Exception:
            return None
        return sources or None

    def run(
        self,
        questions: Iterable[EvaluationQuestion] | str | Path,
        *,
        approaches: Iterable[str] = DEFAULT_APPROACHES,
        dataset_path: str | Path | None = None,
    ) -> EvaluationReport:
        started_at = utcnow()
        started = time.perf_counter()
        if isinstance(questions, (str, Path)):
            path = Path(questions)
            question_list = load_questions(path)
            dataset_path = dataset_path or path
        else:
            question_list = list(questions)
        selected_approaches = list(approaches)
        for approach in selected_approaches:
            if approach not in self.engines:
                raise EvaluationConfigurationError(f"Unknown approach: {approach}")

        model_signatures = _validate_same_generation_model(
            {name: self.engines[name] for name in selected_approaches}
        )

        validation = validate_questions(question_list)
        if not validation.valid:
            details = "; ".join(
                f"{issue.location}: {issue.message}" for issue in validation.issues
            )
            raise EvaluationDataError(f"Evaluation dataset validation failed: {details}")
        selection: ApprovedSelection = select_approved(question_list)
        if not selection.approved:
            raise EvaluationDataError(
                "No approved questions are available for official evaluation; "
                "review and approve questions (review_status='approved' with reviewer "
                "and reviewed_at) before running."
            )

        participating: list[tuple[str, Any]] = [
            (name, self.engines[name]) for name in selected_approaches
        ]
        if self.corpus_sources is None and "wiki_ssot" not in selected_approaches:
            participating.append(("wiki_ssot", self.engines["wiki_ssot"]))

        cleanup_retrievers: list[Any] = []
        seen_retrievers: set[int] = set()
        for _, engine in participating:
            retriever = getattr(engine, "retriever", None)
            if (
                retriever is not None
                and id(retriever) not in seen_retrievers
                and hasattr(retriever, "_auto_index")
            ):
                seen_retrievers.add(id(retriever))
                cleanup_retrievers.append(retriever)
        for retriever in cleanup_retrievers:
            retriever._auto_index = None

        stack = ExitStack()
        saved_slots: list[tuple[Any, str, Any]] = []
        try:
            slots: list[tuple[Any, str, Any]] = []
            seen_slots: set[tuple[Any, ...]] = set()
            engine_slot_ids: dict[str, list[int]] = {}
            for name, engine in participating:
                engine_slots = _collect_backend_slots(engine, seen_slots)
                slots.extend(engine_slots)
                slot_ids = engine_slot_ids.setdefault(name, [])
                for _, _, underlying in engine_slots:
                    if id(underlying) not in slot_ids:
                        slot_ids.append(id(underlying))

            pinned_views: dict[int, Any] = {}
            pinned_flags: dict[int, bool] = {}
            for _, _, underlying in slots:
                uid = id(underlying)
                if uid in pinned_views:
                    continue
                pin_method = getattr(underlying, "pin", None)
                pin_cm: Any = None
                if callable(pin_method):
                    try:
                        pin_cm = pin_method()
                    except NotImplementedError:
                        pin_cm = None
                    except Exception as exc:
                        raise EvaluationConfigurationError(
                            f"Cannot pin index snapshot for {type(underlying).__name__}: {exc}"
                        ) from exc
                if pin_cm is not None:
                    if not (
                        hasattr(pin_cm, "__enter__") and hasattr(pin_cm, "__exit__")
                    ):
                        raise EvaluationConfigurationError(
                            f"Backend {type(underlying).__name__}.pin() must return a "
                            "context manager yielding a pinned backend view."
                        )
                    try:
                        pinned_view = stack.enter_context(pin_cm)
                    except Exception as exc:
                        raise EvaluationConfigurationError(
                            "Cannot acquire pinned index snapshot for "
                            f"{type(underlying).__name__}: {exc}"
                        ) from exc
                    if pinned_view is None:
                        raise EvaluationConfigurationError(
                            f"Backend {type(underlying).__name__}.pin() yielded no "
                            "pinned backend view."
                        )
                    pinned_views[uid] = pinned_view
                    pinned_flags[uid] = True
                else:
                    pinned_views[uid] = underlying
                    pinned_flags[uid] = False

            for owner, attr, underlying in slots:
                view = pinned_views[id(underlying)]
                old = getattr(owner, attr)
                if old is not view:
                    saved_slots.append((owner, attr, old))
                    setattr(owner, attr, view)

            monitored: dict[str, Any] = {}
            for name, engine in participating:
                slot_ids = engine_slot_ids.get(name, [])
                if any(not pinned_flags.get(uid, True) for uid in slot_ids):
                    monitored[name] = engine

            snapshot_metadata: dict[str, dict[str, Any]] = {}
            baseline_fingerprints: dict[str, dict[str, Any]] = {}
            for name, engine in participating:
                metadata, fingerprint = _read_engine_backend_state(engine)
                snapshot_metadata[name] = metadata
                baseline_fingerprints[name] = fingerprint

            unique_fingerprints = {
                _canonical_json(fingerprint)
                for fingerprint in baseline_fingerprints.values()
            }
            if len(unique_fingerprints) > 1:
                versions = {
                    name: fingerprint.get("version")
                    for name, fingerprint in baseline_fingerprints.items()
                }
                raise EvaluationConfigurationError(
                    "Evaluation engines are bound to different index snapshots/revisions "
                    f"and cannot be compared consistently: {versions}. "
                    "Refusing to produce a mixed evaluation report."
                )

            def verify_unpinned_unchanged() -> None:
                for name, engine in monitored.items():
                    _, current_fp = _read_engine_backend_state(engine)
                    baseline_fp = baseline_fingerprints.get(name, {})
                    if _canonical_json(current_fp) != _canonical_json(baseline_fp):
                        raise EvaluationConfigurationError(
                            "Index snapshot/revision drifted during evaluation for "
                            f"{name!r} (before={baseline_fp.get('version')}, "
                            f"now={current_fp.get('version')}); the backend does not "
                            "support pin() so this run would mix corpus revisions. "
                            "Refusing to issue a mixed evaluation report."
                        )

            snapshot_versions = {
                name: _version_signal(snapshot_metadata.get(name, {}))
                for name in selected_approaches
            }

            def verify_answer_snapshot(approach: str, answer: Answer | None) -> None:
                if answer is None:
                    return
                answer_metadata = getattr(answer, "index_metadata", None)
                if not isinstance(answer_metadata, dict) or not answer_metadata:
                    return
                answer_signal = _version_signal(answer_metadata)
                expected = snapshot_versions.get(approach, {})
                if answer_signal != expected:
                    raise EvaluationConfigurationError(
                        f"Answer for approach {approach!r} was produced from a "
                        "different index snapshot/revision than the pinned evaluation "
                        f"snapshot (expected={expected}, got={answer_signal}); "
                        "refusing to issue a mixed evaluation report."
                    )

            verify_unpinned_unchanged()
            corpus_sources = self._resolve_corpus_sources()
            verify_unpinned_unchanged()

            results: list[QuestionResult] = []
            summaries: dict[str, ApproachSummary] = {
                name: ApproachSummary(approach=name) for name in selected_approaches
            }

            for question in selection.approved:
                review = {
                    "review_status": question.review_status,
                    "reviewer": question.reviewer,
                    "reviewed_at": (
                        question.reviewed_at.isoformat() if question.reviewed_at else None
                    ),
                    "notes": question.notes,
                }
                expected = {
                    "expected_answer": question.expected_answer,
                    "expected_evidence": [
                        ev.model_dump(mode="json") for ev in question.expected_evidence
                    ],
                    "expected_cross_document_count": question.expected_cross_document_count,
                    "expected_uncertainty": question.expected_uncertainty,
                    "query_date": (
                        question.query_date.isoformat() if question.query_date else None
                    ),
                    "scenario_facts": question.scenario_facts,
                    "expected_sections": question.expected_sections,
                }
                request = QueryRequest(
                    question=question.question,
                    options=QueryOptions(
                        query_date=question.query_date,
                        is_fictional_case=question.category == "fictional_case",
                        force_version_comparison=question.category == "version_comparison",
                        top_k=self.engines[selected_approaches[0]].config.retrieval.top_k,
                    ),
                )
                # Simulated evaluation persona from the question's metadata is
                # supplied identically to both approaches.  Only the role token
                # is used; expected answers/reference material are never sent.
                simulated_role = normalize_user_role(
                    (question.metadata or {}).get("target_user_role")
                )
                for approach in selected_approaches:
                    verify_unpinned_unchanged()
                    engine = self.engines[approach]
                    started_q = time.perf_counter()
                    answer: Answer | None = None
                    try:
                        if simulated_role is None:
                            # Keep the legacy call shape for engines/wrappers
                            # that do not accept a role keyword.
                            answer = engine.answer(request, today=self.today)
                        else:
                            answer = engine.answer(
                                request, today=self.today, user_role=simulated_role
                            )
                        runtime_ms = (time.perf_counter() - started_q) * 1000
                        try:
                            score = score_answer(
                                question,
                                answer,
                                corpus_sources=corpus_sources,
                                config=self.scoring_config,
                            )
                            scores = score.scores.as_dict()
                            error_category = score.error_category
                            error_reason = score.error_reason
                            details = score.details
                        except ScoringError as exc:
                            scores = None
                            error_category = "scoring_error"
                            error_reason = str(exc)
                            details = {}
                    except Exception as exc:  # pragma: no cover - defensive
                        runtime_ms = (time.perf_counter() - started_q) * 1000
                        scores = None
                        error_category = "runtime_error"
                        error_reason = f"{type(exc).__name__}: {exc}"
                        details = {}
                    verify_unpinned_unchanged()
                    verify_answer_snapshot(approach, answer)
                    result = QuestionResult(
                        question_id=question.id,
                        category=question.category,
                        question=question.question,
                        approach=approach,
                        status=answer.status if answer else "error",
                        error_category=error_category,
                        error_reason=error_reason,
                        scores=scores,
                        runtime_ms=runtime_ms,
                        answer=answer,
                        review=review,
                        expected=expected,
                        details={
                            **details,
                            "simulated_user_role": simulated_role,
                        },
                    )
                    results.append(result)
                    summary = summaries[approach]
                    summary.question_count += 1
                    summary.total_runtime_ms += runtime_ms
                    summary.error_category_counts[error_category] = (
                        summary.error_category_counts.get(error_category, 0) + 1
                    )
                    if error_category != "none":
                        summary.error_count += 1
                    summary.status_counts[result.status] = (
                        summary.status_counts.get(result.status, 0) + 1
                    )

            verify_unpinned_unchanged()

            # Aggregate average scores per approach.
            for approach, summary in summaries.items():
                approach_results = [
                    r for r in results if r.approach == approach and r.scores is not None
                ]
                dimension_names = [
                    "factual_correctness",
                    "cross_document_coverage",
                    "evidence_support",
                    "citation_location",
                    "uncertainty_handling",
                    "procedure_coverage",
                    "scenario_fit",
                ]
                averages: dict[str, float | None] = {}
                for dimension in dimension_names:
                    values = [
                        r.scores[dimension]
                        for r in approach_results
                        if r.scores is not None and r.scores.get(dimension) is not None
                    ]
                    averages[dimension] = (
                        round(sum(values) / len(values), 4) if values else None
                    )
                summary.average_scores = averages
                summary.average_runtime_ms = (
                    summary.total_runtime_ms / summary.question_count
                    if summary.question_count
                    else 0.0
                )

            failure_cases = [r for r in results if r.error_category != "none"]

            dataset_info: dict[str, Any] = {
                "validation": validation.as_dict(),
                "selection": selection.summary(),
                "question_count": len(question_list),
                "approved_question_count": len(selection.approved),
                "dataset_sha256": _dataset_hash(question_list),
                "dataset_path": str(dataset_path) if dataset_path else None,
            }
            from .prompts import describe_prompt

            index_metadata: dict[str, Any] = {}
            for name in selected_approaches:
                metadata = dict(snapshot_metadata.get(name) or {})
                metadata.setdefault("approach", name)
                index_metadata[name] = metadata

            runtime_retrieval_params: dict[str, Any] = {}
            for result in results:
                if (
                    result.answer is not None
                    and result.approach not in runtime_retrieval_params
                ):
                    runtime_retrieval_params[result.approach] = (
                        result.answer.retrieval.retrieval_params
                    )
            retrieval_records: dict[str, Any] = {}
            for name in selected_approaches:
                record = _retrieval_config_record(self.engines[name])
                if name in runtime_retrieval_params:
                    record["runtime_retrieval_params"] = runtime_retrieval_params[name]
                retrieval_records[name] = record
            prompt_versions = {
                name: getattr(self.engines[name], "prompt_version", None)
                for name in selected_approaches
            }
            config_record: dict[str, Any] = {
                "approaches": selected_approaches,
                "generation_model": model_signatures,
                "prompt_versions": prompt_versions,
                "prompts": {
                    name: describe_prompt(str(version))
                    for name, version in prompt_versions.items()
                },
                "retrieval": retrieval_records,
                "scoring": self.scoring_config.describe(),
                "index_metadata": index_metadata,
                "corpus_revision": _extract_corpus_revision(index_metadata),
                "evaluation_today": (self.today or date.today()).isoformat(),
                "corpus_source_count": len(corpus_sources) if corpus_sources else None,
            }
            finished_at = utcnow()
            runtime_ms = (time.perf_counter() - started) * 1000
            return EvaluationReport(
                report_version="1.0",
                run_id=uuid.uuid4().hex[:12],
                config=config_record,
                dataset=dataset_info,
                results=results,
                summaries=summaries,
                failure_cases=failure_cases,
                started_at=started_at,
                finished_at=finished_at,
                runtime_ms=runtime_ms,
            )
        finally:
            try:
                for owner, attr, old in reversed(saved_slots):
                    setattr(owner, attr, old)
            finally:
                try:
                    stack.close()
                finally:
                    for retriever in cleanup_retrievers:
                        try:
                            retriever._auto_index = None
                        except Exception:
                            pass


def _extract_corpus_revision(index_metadata: dict[str, Any]) -> dict[str, Any]:
    keys = {
        "wiki_revision",
        "index_revision",
        "index_version",
        "source_revision",
        "git_revision",
        "git_commit",
        "commit",
        "corpus_revision",
        "ontology_revision",
        "ontology_version",
        "built_at",
        "active_index",
    }
    revision: dict[str, Any] = {}
    for approach, meta in index_metadata.items():
        if isinstance(meta, dict):
            active = meta.get("active_index")
            if isinstance(active, dict):
                for key in keys:
                    if key in active and key not in revision:
                        revision[key] = active[key]
            for key in keys:
                if key in meta and key not in revision:
                    revision[key] = meta[key]
    return revision


def write_report(report: EvaluationReport, output_dir: str | Path) -> dict[str, Path]:
    """Write JSON report, run configuration and per-question CSV."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "evaluation_report.json"
    config_path = out / "run_config.json"
    csv_path = out / "per_question_results.csv"

    report_data = report.as_dict()
    report_path.write_text(
        json.dumps(report_data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    config_path.write_text(
        json.dumps(report_data["config"], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    fieldnames = [
        "question_id",
        "category",
        "approach",
        "status",
        "error_category",
        "error_reason",
        "factual_correctness",
        "cross_document_coverage",
        "evidence_support",
        "citation_location",
        "uncertainty_handling",
        "procedure_coverage",
        "scenario_fit",
        "runtime_ms",
        "review_status",
        "reviewer",
        "reviewed_at",
        "summary",
        "claim_count",
        "citation_count",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in report.results:
            scores = result.scores or {}
            writer.writerow(
                {
                    "question_id": result.question_id,
                    "category": result.category,
                    "approach": result.approach,
                    "status": result.status,
                    "error_category": result.error_category,
                    "error_reason": result.error_reason or "",
                    "factual_correctness": scores.get("factual_correctness"),
                    "cross_document_coverage": scores.get("cross_document_coverage"),
                    "evidence_support": scores.get("evidence_support"),
                    "citation_location": scores.get("citation_location"),
                    "uncertainty_handling": scores.get("uncertainty_handling"),
                    "procedure_coverage": scores.get("procedure_coverage"),
                    "scenario_fit": scores.get("scenario_fit"),
                    "runtime_ms": round(result.runtime_ms, 3),
                    "review_status": result.review.get("review_status"),
                    "reviewer": result.review.get("reviewer") or "",
                    "reviewed_at": result.review.get("reviewed_at") or "",
                    "summary": result.answer.summary if result.answer else "",
                    "claim_count": len(result.answer.claims) if result.answer else 0,
                    "citation_count": len(result.answer.citations) if result.answer else 0,
                }
            )
    return {"report": report_path, "config": config_path, "csv": results_csv_path(csv_path)}


def results_csv_path(path: Path) -> Path:
    return path
