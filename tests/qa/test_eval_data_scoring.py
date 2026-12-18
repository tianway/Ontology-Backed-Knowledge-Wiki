from __future__ import annotations

import csv
import json
from datetime import date

import pytest

from helpers import (
    FakeLLM,
    HashingEmbedder,
    approved_question_dict,
    evidence_ids_from_prompt,
    make_answer,
    make_backend,
)
from qa.answer import VectorRAGEngine, WikiQAEngine
from qa.config import QAConfig
from qa.eval_data import (
    EvaluationDataError,
    approved_for_evaluation,
    load_questions,
    save_questions,
    select_approved,
    validate_questions,
)
from qa.evaluate import (
    EvaluationConfigurationError,
    EvaluationRunner,
    write_report,
)
from qa.llm import ModelCallError
from qa.models import (
    AnswerClaim,
    EvaluationEvidenceSpec,
    EvaluationQuestion,
    Evidence,
    ValidityInfo,
)
from qa.scoring import ScoringConfig, score_answer


def grounded_responder(text: str):
    def responder(messages):
        ids = evidence_ids_from_prompt(messages)
        return {
            "summary": text,
            "claims": [
                {
                    "text": text,
                    "kind": "finding",
                    "section": "general",
                    "evidence_ids": [ids[0]] if ids else [],
                }
            ],
            "uncertainty": {
                "conflict": False,
                "unknown_validity": False,
                "insufficient_evidence": False,
                "notes": [],
            },
        }

    return responder


def make_question(**overrides) -> EvaluationQuestion:
    return EvaluationQuestion.model_validate(approved_question_dict(**overrides))


def old_evidence() -> Evidence:
    return Evidence(
        evidence_id="E1",
        source_id="src-old",
        source_title="示例旧版条例",
        regulation_name="示例旧版条例",
        provision_number="第一条",
        official_url="https://example.invalid/sources/src-old",
        excerpt="示例申请应当在十五个工作日内提出。",
        location={"page": 1, "heading": "第一条"},
        validity=ValidityInfo(
            status="amended",
            effective_from=date(2018, 1, 1),
            effective_to=date(2023, 1, 1),
            as_of=date(2020, 6, 1),
            determination="in_force",
        ),
        retrieval_channel="source_hybrid",
    )


def test_dataset_json_and_csv_roundtrip(tmp_path):
    question = make_question()
    json_path = tmp_path / "questions.json"
    csv_path = tmp_path / "questions.csv"
    save_questions(json_path, [question])
    save_questions(csv_path, [question])
    loaded_json = load_questions(json_path)
    loaded_csv = load_questions(csv_path)
    assert len(loaded_json) == 1 and len(loaded_csv) == 1
    assert loaded_json[0].id == question.id == loaded_csv[0].id
    assert loaded_json[0].expected_evidence[0].source_id == "src-new"
    assert loaded_csv[0].expected_evidence[0].provision_number == "第一条"
    assert loaded_csv[0].review_status == "approved"
    assert loaded_csv[0].reviewer == "test-reviewer"
    assert loaded_csv[0].reviewed_at is not None


def test_dataset_validation_requires_review_metadata_and_expected_evidence(tmp_path):
    bad = approved_question_dict(reviewer=None)
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"questions": [bad]}, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(EvaluationDataError, match="reviewer"):
        load_questions(path)
    bad_evidence = approved_question_dict(expected_evidence=[])
    path2 = tmp_path / "bad2.json"
    path2.write_text(json.dumps({"questions": [bad_evidence]}, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(EvaluationDataError, match="expected_evidence"):
        load_questions(path2)


def test_dataset_validation_reports_duplicates_and_category_coverage():
    questions = [
        make_question(id="q1"),
        make_question(id="q1"),
        make_question(
            id="q2",
            category="fictional_case",
            scenario_facts=[],
            expected_evidence=[{"source_id": "src-new", "regulation_name": "示例现行条例"}],
        ),
    ]
    report = validate_questions(questions)
    assert not report.valid
    assert any("duplicate" in issue.message for issue in report.issues)
    assert any("scenario_facts" in issue.message for issue in report.issues)
    assert report.categories["provision_lookup"] == 2


def test_review_status_gating_excludes_unreviewed_questions(tmp_path):
    pending = approved_question_dict(
        id="q-pending", review_status="pending", reviewer=None, reviewed_at=None
    )
    rejected = approved_question_dict(id="q-rejected", review_status="rejected")
    approved = approved_question_dict(id="q-approved")
    questions = [make_question(**pending), make_question(**rejected), make_question(**approved)]
    selection = select_approved(questions)
    assert [q.id for q in selection.approved] == ["q-approved"]
    assert [q.id for q in selection.excluded_pending] == ["q-pending"]
    assert [q.id for q in selection.excluded_rejected] == ["q-rejected"]
    path = tmp_path / "mixed.json"
    save_questions(path, questions)
    selection2 = approved_for_evaluation(path)
    assert [q.id for q in selection2.approved] == ["q-approved"]


def test_runner_refuses_to_run_without_approved_questions():
    backend = make_backend()
    engine_wiki = WikiQAEngine(backend, FakeLLM(), QAConfig())
    engine_vector = VectorRAGEngine(backend, FakeLLM(), QAConfig(), embedder=HashingEmbedder())
    runner = EvaluationRunner(engine_wiki, engine_vector)
    pending = make_question(
        review_status="pending", reviewer=None, reviewed_at=None
    )
    with pytest.raises(EvaluationDataError, match="No approved questions"):
        runner.run([pending])


def test_scoring_perfect_answer_scores_all_dimensions():
    question = make_question()
    answer = make_answer(summary="示例申请应当在十个工作日内提出。")
    result = score_answer(question, answer, corpus_sources=make_backend().list_sources())
    assert result.error_category == "none"
    assert result.scores.factual_correctness == pytest.approx(1.0)
    assert result.scores.cross_document_coverage == pytest.approx(1.0)
    assert result.scores.evidence_support == pytest.approx(1.0)
    assert result.scores.citation_location == pytest.approx(1.0)
    assert result.scores.uncertainty_handling == pytest.approx(1.0)
    assert result.scores.procedure_coverage is None
    assert result.scores.scenario_fit is None


def test_error_category_missing_source_material():
    question = make_question(
        expected_evidence=[
            {
                "source_id": "src-missing",
                "regulation_name": "不存在的示例条例",
                "provision_number": "第九条",
            }
        ]
    )
    answer = make_answer()
    result = score_answer(question, answer, corpus_sources=make_backend().list_sources())
    assert result.error_category == "missing_source_material"
    assert "src-missing" in (result.error_reason or "")


def test_error_category_retrieval_miss():
    question = make_question(
        question="示例申请期限是多久？",
        expected_answer="示例申请应当在十五个工作日内提出。",
        expected_evidence=[
            {
                "source_id": "src-old",
                "regulation_name": "示例旧版条例",
                "provision_number": "第一条",
                "official_url": "https://example.invalid/sources/src-old",
                "location": {"page": 1, "heading": "第一条"},
            }
        ],
    )
    backend = make_backend()
    engine = WikiQAEngine(backend, FakeLLM(grounded_responder("示例申请应当在十五个工作日内提出。")), QAConfig())
    answer = engine.answer(question_to_request(question), today=date(2026, 12, 17))
    result = score_answer(question, answer, corpus_sources=backend.list_sources())
    assert result.error_category == "retrieval_miss"


def test_error_category_citation_error_when_model_omits_evidence():
    question = make_question()

    def no_citation_responder(messages):
        return {
            "summary": "示例申请应当在十个工作日内提出。",
            "claims": [
                {
                    "text": "示例申请应当在十个工作日内提出。",
                    "section": "general",
                    "evidence_ids": [],
                }
            ],
            "uncertainty": {"insufficient_evidence": False},
        }

    backend = make_backend()
    engine = WikiQAEngine(backend, FakeLLM(no_citation_responder), QAConfig())
    answer = engine.answer(question_to_request(question), today=date(2026, 12, 17))
    result = score_answer(question, answer, corpus_sources=backend.list_sources())
    assert result.error_category == "citation_error"
    assert answer.status == "insufficient_evidence"


def test_error_category_reasoning_error_when_answer_contradicts_expected():
    question = make_question()
    backend = make_backend()
    engine = WikiQAEngine(
        backend,
        FakeLLM(grounded_responder("Completely unrelated answer with no overlap.")),
        QAConfig(),
    )
    answer = engine.answer(question_to_request(question), today=date(2026, 12, 17))
    result = score_answer(question, answer, corpus_sources=backend.list_sources())
    assert result.error_category == "reasoning_error"
    assert result.scores.factual_correctness < 0.5


def test_error_category_version_error_for_wrong_query_date():
    question = make_question(
        category="version_comparison",
        question="2020年6月1日示例旧版条例对申请期限的规定是什么？",
        expected_answer="示例申请应当在十五个工作日内提出。",
        query_date=date(2020, 6, 1),
        expected_evidence=[
            {
                "source_id": "src-old",
                "regulation_name": "示例旧版条例",
                "provision_number": "第一条",
                "official_url": "https://example.invalid/sources/src-old",
                "location": {"page": 1, "heading": "第一条"},
            }
        ],
    )
    old = old_evidence()
    answer = make_answer(
        summary="示例申请应当在十五个工作日内提出。",
        claims=[
            AnswerClaim(
                claim_id="C1",
                text="示例申请应当在十五个工作日内提出。",
                kind="basis",
                section="general",
                evidence=[old],
                evidence_ids=["E1"],
            )
        ],
        citations=[old],
        retrieved=[old],
        query_date=date(2026, 12, 17),
        historical=False,
        query_plan={"intent": "version_comparison"},
    )
    result = score_answer(question, answer, corpus_sources=make_backend().list_sources())
    assert result.error_category == "version_error"


def test_error_category_uncertainty_error_when_expected_conflict_not_reported():
    question = make_question(expected_uncertainty="conflict")
    answer = make_answer()
    result = score_answer(question, answer, corpus_sources=make_backend().list_sources())
    assert result.error_category == "uncertainty_error"
    assert result.scores.uncertainty_handling < 1.0


def test_error_category_model_error_when_model_call_fails():
    question = make_question()
    backend = make_backend()
    engine = WikiQAEngine(
        backend, FakeLLM(lambda messages: ModelCallError("model timeout")), QAConfig()
    )
    answer = engine.answer(question_to_request(question), today=date(2026, 12, 17))
    result = score_answer(question, answer, corpus_sources=backend.list_sources())
    assert result.error_category == "model_error"
    assert "model timeout" in (result.error_reason or "")


def test_case_question_scores_procedure_coverage_and_scenario_fit():
    question = EvaluationQuestion.model_validate(
        approved_question_dict(
            id="q-case",
            category="fictional_case",
            question="如果示例申请逾期了，应当如何办理？",
            expected_answer="示例申请应当在十个工作日内提出。",
            scenario_facts=["示例申请逾期"],
            expected_sections=[
                "applicable_basis",
                "key_facts",
                "facts_to_verify",
                "procedure_requirements",
                "available_courses_of_action",
                "concrete_steps",
            ],
        )
    )
    from helpers import case_responder

    backend = make_backend()
    engine = WikiQAEngine(backend, FakeLLM(case_responder), QAConfig())
    answer = engine.answer(question_to_request(question), today=date(2026, 12, 17))
    result = score_answer(question, answer, corpus_sources=backend.list_sources())
    assert result.scores.procedure_coverage == pytest.approx(1.0)
    assert result.scores.scenario_fit is not None
    assert result.scores.scenario_fit > 0.5


def question_to_request(question: EvaluationQuestion):
    from qa.models import QueryOptions, QueryRequest

    return QueryRequest(
        question=question.question,
        options=QueryOptions(
            query_date=question.query_date,
            is_fictional_case=question.category == "fictional_case",
        ),
    )


def test_comparable_evaluation_run_and_report_outputs(tmp_path):
    backend = make_backend()
    llm = FakeLLM(grounded_responder("示例申请应当在十个工作日内提出。"))
    config = QAConfig()
    wiki_engine = WikiQAEngine(backend, llm, config)
    vector_engine = VectorRAGEngine(backend, llm, config, embedder=HashingEmbedder())
    approved = make_question()
    pending = make_question(
        id="q-pending",
        review_status="pending",
        reviewer=None,
        reviewed_at=None,
    )
    rejected = make_question(id="q-rejected", review_status="rejected")
    dataset_path = tmp_path / "questions.json"
    save_questions(dataset_path, [approved, pending, rejected])
    runner = EvaluationRunner(
        wiki_engine,
        vector_engine,
        today=date(2026, 12, 17),
        dataset_path=dataset_path,
    )
    report = runner.run(load_questions(dataset_path))
    assert set(report.summaries) == {"wiki_ssot", "vector_rag"}
    assert report.dataset["selection"]["approved_count"] == 1
    assert report.dataset["selection"]["excluded_pending_ids"] == ["q-pending"]
    assert report.dataset["selection"]["excluded_rejected_ids"] == ["q-rejected"]
    assert len(report.results) == 2
    assert {r.approach for r in report.results} == {"wiki_ssot", "vector_rag"}
    for result in report.results:
        assert result.error_category == "none"
        assert result.scores is not None
        assert result.answer is not None
        assert result.review["reviewer"] == "test-reviewer"
        assert result.review["reviewed_at"]
        assert result.runtime_ms >= 0
        assert result.answer.model is not None
        assert result.answer.model.model == "fake-generation-model"
    assert report.config["generation_model"]["wiki_ssot"]["model"] == "fake-generation-model"
    assert report.config["generation_model"]["vector_rag"]["model"] == "fake-generation-model"
    assert report.config["prompt_versions"] == {
        "wiki_ssot": "qa-wiki-v1",
        "vector_rag": "qa-vector-v1",
    }
    assert report.config["retrieval"]["vector_rag"]["retrieval_params"]["baseline_chunk_size"] == 800
    assert report.config["retrieval"]["vector_rag"]["chunking"]["embedding"]["model"] == "test-hash-embedding"
    assert report.config["retrieval"]["vector_rag"]["runtime_retrieval_params"]["retrieval_mode"] == "baseline_chunk_index"
    wiki_result = next(r for r in report.results if r.approach == "wiki_ssot")
    assert wiki_result.answer is not None
    assert wiki_result.answer.retrieval.query_plan["intent"] == "provision_lookup"
    assert report.config["retrieval"]["wiki_ssot"]["runtime_retrieval_params"]["graph_hops"] == 2
    assert report.config["prompts"]["wiki_ssot"]["version"] == "qa-wiki-v1"
    assert "Use ONLY the evidence" in report.config["prompts"]["wiki_ssot"]["system_prompt"]
    assert report.config["prompts"]["vector_rag"]["response_schema"]["claims"]
    assert report.config["prompts"]["wiki_ssot"]["user_prompt_template"] == report.config["prompts"]["vector_rag"]["user_prompt_template"]
    assert report.config["corpus_revision"]["index_revision"] == "idx-test-001"
    assert report.config["corpus_revision"]["wiki_revision"] == "rev-test-abc"
    assert report.config["scoring"]["mode"] == "deterministic"
    assert report.failure_cases == []

    paths = write_report(report, tmp_path / "out")
    report_data = json.loads(paths["report"].read_text(encoding="utf-8"))
    assert report_data["report_version"] == "1.0"
    assert len(report_data["results"]) == 2
    assert report_data["summaries"]["wiki_ssot"]["average_scores"]["factual_correctness"] == 1.0
    config_data = json.loads(paths["config"].read_text(encoding="utf-8"))
    assert "generation_model" in config_data
    with paths["csv"].open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert {row["approach"] for row in rows} == {"wiki_ssot", "vector_rag"}
    assert all(row["review_status"] == "approved" for row in rows)


def test_evaluation_rejects_different_generation_models():
    backend = make_backend()
    wiki_engine = WikiQAEngine(backend, FakeLLM(model="model-a"), QAConfig())
    vector_engine = VectorRAGEngine(
        backend, FakeLLM(model="model-b"), QAConfig(), embedder=HashingEmbedder()
    )
    runner = EvaluationRunner(wiki_engine, vector_engine)
    with pytest.raises(EvaluationConfigurationError, match="same generation model"):
        runner.run([make_question()])


def test_evaluation_report_includes_failure_cases():
    backend = make_backend()
    llm = FakeLLM(lambda messages: ModelCallError("endpoint unavailable"))
    wiki_engine = WikiQAEngine(backend, llm, QAConfig())
    vector_engine = VectorRAGEngine(backend, llm, QAConfig(), embedder=HashingEmbedder())
    report = EvaluationRunner(
        wiki_engine, vector_engine, today=date(2026, 12, 17)
    ).run([make_question()])
    assert len(report.failure_cases) == 2
    assert all(r.error_category == "model_error" for r in report.failure_cases)
    assert report.summaries["wiki_ssot"].error_category_counts["model_error"] == 1


def test_judge_scoring_mode_requires_judge_and_uses_configured_judge():
    question = make_question()
    answer = make_answer()
    with pytest.raises(Exception, match="judge_client"):
        score_answer(question, answer, config=ScoringConfig(mode="judge"))

    def judge_responder(messages):
        return {"factual_correctness": 0.9, "reason": "mostly correct"}

    judge = FakeLLM(judge_responder)
    result = score_answer(
        question,
        answer,
        corpus_sources=make_backend().list_sources(),
        config=ScoringConfig(mode="judge", judge_client=judge),
    )
    assert result.scores.factual_correctness == pytest.approx(0.9)
    assert result.details["factual_method"] == "judge"
    assert len(judge.calls) == 1
