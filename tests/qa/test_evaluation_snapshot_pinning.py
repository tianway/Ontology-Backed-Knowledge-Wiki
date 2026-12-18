"""Snapshot-pinning regressions for official evaluation runs.

These tests use the real Git-backed storage/projection stack with synthetic
test fixtures only.  They are not real legal source material.
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

import pytest

_BACKEND_TESTS = Path(__file__).resolve().parents[1] / "backend"
if str(_BACKEND_TESTS) not in sys.path:
    sys.path.insert(0, str(_BACKEND_TESTS))

from helpers import HashingEmbedder, make_question  # noqa: E402
from integration_helpers import (  # noqa: E402
    ScriptedLLM,
    edit_concept_claim,
    git_commit_all,
    prepare_synced_repo,
)

from backend.backend import LocalBackend  # noqa: E402
from backend.compiler import WikiCompiler  # noqa: E402
from backend.sources import SourceService  # noqa: E402
from qa.answer import VectorRAGEngine, WikiQAEngine  # noqa: E402
from qa.backend import SharedBackendAdapter  # noqa: E402
from qa.cli import main as cli_main  # noqa: E402
from qa.config import QAConfig  # noqa: E402
from qa.eval_data import save_questions  # noqa: E402
from qa.evaluate import (  # noqa: E402
    EvaluationConfigurationError,
    EvaluationRunner,
)

QUESTION_TEXT = "What is the Licensing Application requirement?"
NEW_CLAIM_TEXT = "Applicants must submit Form A within 30 working days under this claim."
SECOND_SOURCE_TEXT = (
    b"Second Test Procedure Regulation\n\n"
    b"Article 1 This second synthetic regulation applies to test procedures.\n\n"
    b"Article 2 Applicants shall pay a synthetic fee of 100 yuan.\n"
)


def _approved_question(source_id: str):
    return make_question(
        question=QUESTION_TEXT,
        expected_answer="Applicants shall submit Form A within 15 working days.",
        expected_evidence=[
            {
                "source_id": source_id,
                "provision_number": "Article 2",
                "location": {"page": 1},
            }
        ],
    )


def _syncing_scripted_llm(manager: Any) -> ScriptedLLM:
    llm = ScriptedLLM()
    original_generate = llm.generate
    state = {"synced": False}

    def generate(messages, **kwargs):
        if not state["synced"]:
            state["synced"] = True
            manager.sync()
        return original_generate(messages, **kwargs)

    llm.generate = generate  # type: ignore[method-assign]
    return llm


class _LegacyNoPinBackend:
    """An older backend that exposes retrieval but no snapshot pin()."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        if name == "pin":
            raise AttributeError(name)
        return getattr(self._inner, name)


def _prepare_repo_with_pending_edit(tmp_path: Path) -> dict[str, Any]:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    env = prepare_synced_repo(workspace)
    old_commit = env["commit"]
    edit_concept_claim(workspace)
    new_commit = git_commit_all(workspace, "edit concept claim")
    assert new_commit != old_commit
    env["old_commit"] = old_commit
    env["new_commit"] = new_commit
    return env


@pytest.mark.parametrize("use_embedder", [False, True])
def test_pinned_evaluation_uses_one_snapshot_when_sync_publishes_mid_run(
    tmp_path: Path, use_embedder: bool
):
    env = _prepare_repo_with_pending_edit(tmp_path)
    root = env["root"]
    old_commit = env["old_commit"]
    new_commit = env["new_commit"]

    local_backend = LocalBackend(env["settings"])
    adapter = SharedBackendAdapter(local_backend)
    llm = _syncing_scripted_llm(env["manager"])
    config = QAConfig()
    wiki_engine = WikiQAEngine(adapter, llm, config)
    vector_engine = VectorRAGEngine(
        adapter,
        llm,
        config,
        embedder=HashingEmbedder() if use_embedder else None,
    )
    runner = EvaluationRunner(wiki_engine, vector_engine, today=date(2026, 12, 17))
    report = runner.run([_approved_question(env["source_id"])])

    # The fake generation call published a newer Git revision mid-run.
    active_meta = env["manager"].status()["active_index"]
    assert active_meta["wiki_revision"] == new_commit

    # Both approaches, all report metadata and the config record stay on the
    # single snapshot pinned before the first question ran.
    assert {r.approach for r in report.results} == {"wiki_ssot", "vector_rag"}
    for result in report.results:
        assert result.answer is not None
        assert result.answer.index_metadata["wiki_revision"] == old_commit
        assert result.answer.index_metadata["index_version"].endswith(
            old_commit[:7]
        )
        assert NEW_CLAIM_TEXT not in json.dumps(
            result.answer.model_dump(mode="json"), ensure_ascii=False
        )
    assert report.config["corpus_revision"]["wiki_revision"] == old_commit
    assert all(
        meta["wiki_revision"] == old_commit
        for meta in report.config["index_metadata"].values()
    )
    assert report.config["corpus_source_count"] == 1

    # Pinning state and per-run baseline caches are released/restored.
    assert adapter.backend is local_backend
    assert vector_engine.retriever._auto_index is None
    local_backend.close()


def test_legacy_backend_without_pin_refuses_mixed_revision_evaluation(
    tmp_path: Path,
):
    env = _prepare_repo_with_pending_edit(tmp_path)
    old_commit = env["old_commit"]
    new_commit = env["new_commit"]

    local_backend = LocalBackend(env["settings"])
    legacy = _LegacyNoPinBackend(local_backend)
    adapter = SharedBackendAdapter(legacy)
    llm = _syncing_scripted_llm(env["manager"])
    config = QAConfig()
    wiki_engine = WikiQAEngine(adapter, llm, config)
    vector_engine = VectorRAGEngine(
        adapter, llm, config, embedder=HashingEmbedder()
    )
    runner = EvaluationRunner(wiki_engine, vector_engine, today=date(2026, 12, 17))

    with pytest.raises(EvaluationConfigurationError) as exc_info:
        runner.run([_approved_question(env["source_id"])])
    message = str(exc_info.value)
    assert "drifted" in message
    assert "pin()" in message
    assert "mixed evaluation" in message
    assert old_commit in message
    assert new_commit in message

    active_meta = env["manager"].status()["active_index"]
    assert active_meta["wiki_revision"] == new_commit
    assert adapter.backend is legacy
    assert vector_engine.retriever._auto_index is None
    local_backend.close()


def test_auto_index_is_rebuilt_across_runs_and_cleared_after_failure(
    tmp_path: Path, monkeypatch
):
    env = _prepare_repo_with_pending_edit(tmp_path)
    old_commit = env["old_commit"]
    root = env["root"]
    local_backend = LocalBackend(env["settings"])
    adapter = SharedBackendAdapter(local_backend)
    config = QAConfig()
    question = _approved_question(env["source_id"])

    # First run: stable pinned snapshot, auto_index built from 1 source, then
    # cleared at the end so it cannot leak into a later run.
    llm = ScriptedLLM()
    wiki_engine = WikiQAEngine(adapter, llm, config)
    vector_engine = VectorRAGEngine(
        adapter, llm, config, embedder=HashingEmbedder()
    )
    runner = EvaluationRunner(wiki_engine, vector_engine, today=date(2026, 12, 17))
    first = runner.run([question])
    assert first.config["corpus_revision"]["wiki_revision"] == old_commit
    first_vector = next(r for r in first.results if r.approach == "vector_rag")
    assert first_vector.answer is not None
    assert (
        first_vector.answer.retrieval.retrieval_params["chunking"]["document_count"]
        == 1
    )
    assert vector_engine.retriever._auto_index is None
    assert adapter.backend is local_backend

    # Publish the edited concept plus a second raw source in one new snapshot.
    service = SourceService(env["settings"])
    service.import_upload(
        "second.txt",
        SECOND_SOURCE_TEXT,
        {
            "title": "Second Test Procedure Regulation",
            "validity_status": "effective",
            "jurisdiction": "national",
        },
    )
    WikiCompiler(env["settings"]).compile()
    published_commit = git_commit_all(root, "add second source")
    assert published_commit != old_commit
    env["manager"].sync(revision=published_commit)

    second = runner.run([question], approaches=["vector_rag"])
    assert {r.approach for r in second.results} == {"vector_rag"}
    assert second.config["corpus_revision"]["wiki_revision"] == published_commit
    assert second.config["corpus_source_count"] == 2
    second_vector = next(r for r in second.results if r.approach == "vector_rag")
    assert second_vector.answer is not None
    assert second_vector.answer.index_metadata["wiki_revision"] == published_commit
    assert (
        second_vector.answer.retrieval.retrieval_params["chunking"]["document_count"]
        == 2
    )
    assert vector_engine.retriever._auto_index is None

    # Failure path: vector runs first and builds auto_index; the wiki answer
    # metadata is then detected as a mixed snapshot and the run is refused.
    # The exception must still release the pin, restore adapters and clear the
    # cached baseline index.
    original_wiki_answer = wiki_engine.answer

    def tampered_answer(request, *, today=None):
        answer = original_wiki_answer(request, today=today)
        metadata = dict(answer.index_metadata)
        metadata["wiki_revision"] = "tampered-revision"
        return answer.model_copy(update={"index_metadata": metadata})

    monkeypatch.setattr(wiki_engine, "answer", tampered_answer)
    with pytest.raises(EvaluationConfigurationError) as exc_info:
        runner.run([question], approaches=["vector_rag", "wiki_ssot"])
    assert "different index snapshot" in str(exc_info.value)
    assert adapter.backend is local_backend
    assert vector_engine.retriever._auto_index is None

    monkeypatch.setattr(wiki_engine, "answer", original_wiki_answer)
    recovered = runner.run([question])
    assert recovered.config["corpus_revision"]["wiki_revision"] == published_commit
    local_backend.close()


def test_cli_default_local_backend_eval_uses_pinned_snapshot(
    tmp_path: Path, monkeypatch, capsys
):
    env = _prepare_repo_with_pending_edit(tmp_path)
    root = env["root"]
    old_commit = env["old_commit"]
    new_commit = env["new_commit"]
    monkeypatch.chdir(tmp_path)

    dataset_path = tmp_path / "questions.json"
    save_questions(dataset_path, [_approved_question(env["source_id"])])
    output_dir = tmp_path / "report"

    monkeypatch.setattr(
        "qa.cli.build_generation_client",
        lambda _config: _syncing_scripted_llm(env["manager"]),
    )
    cli_env = {
        "OKW_REPO_ROOT": str(root),
        "OKW_DATA_DIR": "data",
        "OKW_EMBEDDING_PROVIDER": "local_hash",
        "OKW_AUTO_COMMIT": "false",
        "OKW_AUTO_SYNC": "false",
    }
    code = cli_main(
        [
            "eval",
            "run",
            "--dataset",
            str(dataset_path),
            "--output",
            str(output_dir),
            "--today",
            "2026-12-17",
        ],
        env=cli_env,
    )
    captured = capsys.readouterr()
    assert code == 0, captured.err
    out = json.loads(captured.out)
    assert out["failure_count"] >= 0

    active_meta = env["manager"].status()["active_index"]
    assert active_meta["wiki_revision"] == new_commit
    report = json.loads(
        (output_dir / "evaluation_report.json").read_text(encoding="utf-8")
    )
    assert report["config"]["corpus_revision"]["wiki_revision"] == old_commit
    assert all(
        meta["wiki_revision"] == old_commit
        for meta in report["config"]["index_metadata"].values()
    )
    assert {r["approach"] for r in report["results"]} == {"wiki_ssot", "vector_rag"}
    for result in report["results"]:
        assert result["answer"]["index_metadata"]["wiki_revision"] == old_commit
