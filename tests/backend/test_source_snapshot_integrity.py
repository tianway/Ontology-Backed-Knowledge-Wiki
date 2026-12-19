"""Regression tests for source snapshot integrity before projections.

The original snapshot, extracted text and chunks are one provenance unit.
Projection loading must reject any tampered or inconsistent source snapshot
before either graph or vector projections are built/published.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from okw_backend_test_helpers import (
    make_docx,
    make_docx_with_soft_breaks,
    make_pdf,
    make_scanned_pdf,
    make_settings,
    init_git_repo,
    run_git,
    write_md,
    write_txt,
)
from integration_helpers import (
    SOURCE_TEXT,
    ScriptedLLM,
    git_commit_all,
    prepare_synced_repo,
)
from backend.api import create_app
from backend.errors import ProjectionFailure
from backend.projections import load_corpus
from backend.sources import SourceService
from backend.sync import active_index_dir, active_index_metadata


def _import_snapshot(tmp_path: Path, *, data: bytes = SOURCE_TEXT, filename: str = "reg.txt"):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "data").mkdir()
    settings = make_settings(workspace)
    job = SourceService(settings).import_upload(
        filename,
        data,
        {
            "title": "Snapshot Integrity Regulation",
            "validity_status": "effective",
            "jurisdiction": "national",
        },
    )
    assert job.status == "parsed" and job.parse_status == "ok"
    assert job.source_id
    return workspace, settings, job.source_id


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _tree_state(root: Path) -> dict:
    settings = make_settings(root)
    active = active_index_dir(settings)
    files: dict[str, bytes] = {}
    if active is not None:
        for path in sorted(active.rglob("*")):
            if path.is_file():
                files[path.relative_to(active).as_posix()] = path.read_bytes()
    pointer = (
        settings.active_pointer_path.read_bytes()
        if settings.active_pointer_path.exists()
        else b""
    )
    return {
        "meta": active_index_metadata(settings),
        "files": files,
        "pointer": pointer,
    }


def _compare(settings, question: str) -> dict:
    app = create_app(settings, llm_client=ScriptedLLM())
    try:
        with TestClient(app) as client:
            response = client.post("/api/query", json={"question": question, "mode": "compare"})
    finally:
        close_backend = getattr(app.state.backend, "close", None)
        if callable(close_backend):
            close_backend()
    assert response.status_code == 200, response.text
    return response.json()


def test_tampered_chunks_fail_sync_preserve_old_index_and_recover_with_original_text(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    env = prepare_synced_repo(root)
    settings = env["settings"]
    manager = env["manager"]
    source_id = env["source_id"]
    initial_sha = env["commit"]
    question = "Article 2 Applicants shall submit Form A within how many working days?"

    initial_answer = _compare(settings, question)
    initial_text = json.dumps(initial_answer, ensure_ascii=False)
    assert "15 working days" in initial_text
    assert "123456 working days" not in initial_text
    assert initial_answer["index_metadata"]["wiki_revision"] == initial_sha
    active_before = _tree_state(root)

    source_dir = root / "data" / "sources" / source_id
    chunks_path = source_dir / "chunks.json"
    original_path = next(source_dir.glob("original.*"))
    extracted_path = source_dir / "extracted.txt"
    original_before = original_path.read_bytes()
    extracted_before = extracted_path.read_bytes()
    valid_chunks_bytes = chunks_path.read_bytes()

    # Reproduce the severe defect: alter only chunks.json chunk texts while
    # preserving original.* and extracted.txt.
    chunks = json.loads(valid_chunks_bytes.decode("utf-8"))
    altered = 0
    for chunk in chunks:
        if "15 working days" in chunk["text"]:
            chunk["text"] = chunk["text"].replace(
                "15 working days", "123456 working days"
            )
            altered += 1
    assert altered >= 1
    _write_json(chunks_path, chunks)
    assert original_path.read_bytes() == original_before
    assert extracted_path.read_bytes() == extracted_before

    tampered_sha = git_commit_all(root, "tamper chunks only")
    assert tampered_sha != initial_sha
    with pytest.raises(ProjectionFailure) as exc_info:
        manager.sync(revision=tampered_sha)
    assert source_id in str(exc_info.value)
    assert "integrity validation" in str(exc_info.value)

    status = manager.status()
    assert status["sync"]["status"] == "failed"
    assert status["sync"]["previous_index_preserved"] is True
    assert status["sync"]["active_revision"] == initial_sha
    assert status["active_index"]["wiki_revision"] == initial_sha
    assert _tree_state(root) == active_before

    # Downstream compare still serves the old published index and never cites
    # or answers with the fabricated 123456-day evidence.
    stale_answer = _compare(settings, question)
    stale_text = json.dumps(stale_answer, ensure_ascii=False)
    assert stale_answer["index_metadata"]["wiki_revision"] == initial_sha
    assert "15 working days" in stale_text
    assert "123456 working days" not in stale_text

    # Restore the authentic chunk snapshot, commit, and sync the recovered
    # revision.  Original-text answers remain grounded in the real 15 days.
    chunks_path.write_bytes(valid_chunks_bytes)
    recovered_sha = git_commit_all(root, "restore authentic chunks")
    assert recovered_sha != tampered_sha
    assert original_path.read_bytes() == original_before
    assert extracted_path.read_bytes() == extracted_before

    recovered = manager.sync(revision=recovered_sha)
    assert recovered.sync["status"] == "succeeded"
    assert recovered.sync["target_revision"] == recovered_sha
    assert recovered.sync["can_retry"] is False
    assert recovered.active_index["wiki_revision"] == recovered_sha
    assert manager.status()["sync"]["status"] == "succeeded"

    recovered_answer = _compare(settings, question)
    recovered_text = json.dumps(recovered_answer, ensure_ascii=False)
    assert recovered_answer["index_metadata"]["wiki_revision"] == recovered_sha
    assert "15 working days" in recovered_text
    assert "123456 working days" not in recovered_text


def _mutate_original(ws: Path, settings, sid: str) -> None:
    original = next((settings.sources_path / sid).glob("original.*"))
    original.write_bytes(original.read_bytes() + b"tampered")


def _mutate_meta_sha(ws: Path, settings, sid: str) -> None:
    path = settings.sources_path / sid / "meta.json"
    meta = _read_json(path)
    meta["sha256"] = "0" * 64
    _write_json(path, meta)


def _mutate_manifest_sha(ws: Path, settings, sid: str) -> None:
    path = settings.imports_manifest_path
    manifest = _read_json(path)
    manifest["sources"][sid]["sha256"] = "0" * 64
    _write_json(path, manifest)


def _mutate_meta_source_id(ws: Path, settings, sid: str) -> None:
    path = settings.sources_path / sid / "meta.json"
    meta = _read_json(path)
    meta["source_id"] = "src_000000000000"
    _write_json(path, meta)


def _mutate_manifest_source_id(ws: Path, settings, sid: str) -> None:
    path = settings.imports_manifest_path
    manifest = _read_json(path)
    manifest["sources"][sid]["source_id"] = "src_000000000000"
    _write_json(path, manifest)


def _mutate_chunk_source_id(ws: Path, settings, sid: str) -> None:
    path = settings.sources_path / sid / "chunks.json"
    chunks = _read_json(path)
    chunks[0]["source_id"] = "src_000000000000"
    _write_json(path, chunks)


def _mutate_meta_chunk_count(ws: Path, settings, sid: str) -> None:
    path = settings.sources_path / sid / "meta.json"
    meta = _read_json(path)
    meta["chunk_count"] = int(meta["chunk_count"]) + 1
    _write_json(path, meta)


def _mutate_manifest_chunk_count(ws: Path, settings, sid: str) -> None:
    path = settings.imports_manifest_path
    manifest = _read_json(path)
    manifest["sources"][sid]["chunk_count"] = int(manifest["sources"][sid]["chunk_count"]) + 1
    _write_json(path, manifest)


def _mutate_chunk_text(ws: Path, settings, sid: str) -> None:
    path = settings.sources_path / sid / "chunks.json"
    chunks = _read_json(path)
    hit = False
    for chunk in chunks:
        if "15 working days" in chunk["text"]:
            chunk["text"] = chunk["text"].replace("15 working days", "123456 working days")
            hit = True
    assert hit
    _write_json(path, chunks)


def _mutate_chunk_location(ws: Path, settings, sid: str) -> None:
    path = settings.sources_path / sid / "chunks.json"
    chunks = _read_json(path)
    location = chunks[-1]["location"]
    assert "char_start" in location and "char_end" in location
    location["char_end"] = int(location["char_start"]) + 3
    _write_json(path, chunks)


def _mutate_drop_chunk(ws: Path, settings, sid: str) -> None:
    chunks_path = settings.sources_path / sid / "chunks.json"
    chunks = _read_json(chunks_path)
    removed = chunks.pop(1)
    assert removed
    _write_json(chunks_path, chunks)
    new_count = len(chunks)
    for path, writer in (
        (settings.sources_path / sid / "meta.json", lambda data: data.update(chunk_count=new_count)),
        (
            settings.imports_manifest_path,
            lambda data: data["sources"][sid].update(chunk_count=new_count),
        ),
    ):
        payload = _read_json(path)
        writer(payload)
        _write_json(path, payload)


def _mutate_append_extracted_gap(ws: Path, settings, sid: str) -> None:
    path = settings.sources_path / sid / "extracted.txt"
    text = path.read_text(encoding="utf-8")
    path.write_text(text + "\nArticle 99 Fabricated trailing provision.", encoding="utf-8")


def _mutate_missing_original(ws: Path, settings, sid: str) -> None:
    for path in (settings.sources_path / sid).glob("original.*"):
        path.unlink()


def _chunk_with_provision(chunks: list, provision: str) -> dict:
    for chunk in chunks:
        if chunk.get("provision_number") == provision:
            return chunk
    raise AssertionError(f"chunk with provision {provision!r} not found")


def _mutate_chunk_provision_top_only(ws: Path, settings, sid: str) -> None:
    path = settings.sources_path / sid / "chunks.json"
    chunks = _read_json(path)
    chunk = _chunk_with_provision(chunks, "Article 2")
    chunk["provision_number"] = "Article 999"
    _write_json(path, chunks)


def _mutate_chunk_location_provision_only(ws: Path, settings, sid: str) -> None:
    path = settings.sources_path / sid / "chunks.json"
    chunks = _read_json(path)
    chunk = _chunk_with_provision(chunks, "Article 2")
    chunk["location"]["provision_number"] = "Article 999"
    _write_json(path, chunks)


def _mutate_chunk_provision_nonexistent(ws: Path, settings, sid: str) -> None:
    path = settings.sources_path / sid / "chunks.json"
    chunks = _read_json(path)
    chunk = _chunk_with_provision(chunks, "Article 2")
    chunk["provision_number"] = "Article 999"
    chunk["location"]["provision_number"] = "Article 999"
    _write_json(path, chunks)


def _mutate_chunk_provision_other_existing(ws: Path, settings, sid: str) -> None:
    path = settings.sources_path / sid / "chunks.json"
    chunks = _read_json(path)
    chunk = _chunk_with_provision(chunks, "Article 2")
    chunk["provision_number"] = "Article 3"
    chunk["location"]["provision_number"] = "Article 3"
    _write_json(path, chunks)


def _mutate_chunk_paragraph_out_of_range(ws: Path, settings, sid: str) -> None:
    path = settings.sources_path / sid / "chunks.json"
    chunks = _read_json(path)
    chunk = _chunk_with_provision(chunks, "Article 2")
    chunk["location"]["paragraph"] = 999
    _write_json(path, chunks)


def _mutate_chunk_paragraph_wrong_valid(ws: Path, settings, sid: str) -> None:
    path = settings.sources_path / sid / "chunks.json"
    chunks = _read_json(path)
    chunk = _chunk_with_provision(chunks, "Article 2")
    chunk["location"]["paragraph"] = 1
    _write_json(path, chunks)


def _mutate_chunk_paragraph_end_wrong(ws: Path, settings, sid: str) -> None:
    path = settings.sources_path / sid / "chunks.json"
    chunks = _read_json(path)
    chunk = _chunk_with_provision(chunks, "Article 2")
    chunk["location"]["paragraph_end"] = 25
    _write_json(path, chunks)


def _mutate_chunk_line_start_wrong(ws: Path, settings, sid: str) -> None:
    path = settings.sources_path / sid / "chunks.json"
    chunks = _read_json(path)
    chunk = _chunk_with_provision(chunks, "Article 2")
    chunk["location"]["line_start"] = 1
    _write_json(path, chunks)


def _mutate_chunk_line_end_exceeds_record(ws: Path, settings, sid: str) -> None:
    path = settings.sources_path / sid / "chunks.json"
    chunks = _read_json(path)
    chunk = _chunk_with_provision(chunks, "Article 2")
    chunk["location"]["line_end"] = 999
    _write_json(path, chunks)


def _mutate_chunk_provision_type(ws: Path, settings, sid: str) -> None:
    path = settings.sources_path / sid / "chunks.json"
    chunks = _read_json(path)
    chunk = _chunk_with_provision(chunks, "Article 2")
    chunk["provision_number"] = 2
    _write_json(path, chunks)


def test_chunk_label_mutations_are_rejected(tmp_path):
    cases = [
        (_mutate_chunk_provision_top_only, "conflicts with"),
        (_mutate_chunk_location_provision_only, "conflicts with"),
        (_mutate_chunk_provision_nonexistent, "does not exist"),
        (_mutate_chunk_provision_other_existing, "does not belong to provision"),
        (_mutate_chunk_paragraph_out_of_range, "location.paragraph 999 is out of range"),
        (_mutate_chunk_paragraph_wrong_valid, "is not located at location.paragraph"),
        (_mutate_chunk_paragraph_end_wrong, "location.paragraph_end 25 is out of range"),
        (_mutate_chunk_line_start_wrong, "precedes provision record 'Article 2' line_start"),
        (_mutate_chunk_line_end_exceeds_record, "exceeds provision record 'Article 2' line_end"),
        (_mutate_chunk_provision_type, "provision_number must be a string"),
    ]
    for mutator, fragment in cases:
        case_dir = tmp_path / mutator.__name__
        case_dir.mkdir()
        ws, settings, sid = _import_snapshot(case_dir)
        mutator(ws, settings, sid)
        with pytest.raises(ProjectionFailure) as exc_info:
            load_corpus(settings)
        message = str(exc_info.value)
        assert "integrity validation" in message
        assert fragment in message, (mutator.__name__, message)


def test_pdf_chunk_page_mutations_are_rejected(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "data").mkdir()
    settings = make_settings(workspace)
    pdf_path = make_pdf(
        workspace / "docs" / "three_pages.pdf",
        pages=[
            "Regulation\nArticle 1 First page.",
            "Article 2 Second page.",
            "Article 3 Third page.",
        ],
    )
    job = SourceService(settings).import_local_file(pdf_path, {"title": "Three Page PDF Reg"})
    assert job.status == "parsed" and job.parse_status == "ok"
    sid = job.source_id
    assert sid
    load_corpus(settings)

    chunks_path = settings.sources_path / sid / "chunks.json"
    valid_chunks = _read_json(chunks_path)
    article2 = _chunk_with_provision(valid_chunks, "Article 2")
    article2_index = valid_chunks.index(article2)
    assert article2["location"]["page"] == 2

    cases = [
        (
            lambda chunks: chunks[article2_index]["location"].__setitem__("page", 999),
            "location.page 999 is out of range for the referenced source text (3 pages)",
        ),
        (
            lambda chunks: chunks[article2_index]["location"].__setitem__("page", 3),
            "conflicts with provision record 'Article 2' page 2",
        ),
        (
            lambda chunks: chunks[article2_index]["location"].__setitem__("page", 1),
            "precedes provision record 'Article 2' page 2",
        ),
        (
            lambda chunks: chunks[article2_index]["location"].__setitem__("page_end", 1),
            "location.page_end 1 precedes location.page 2",
        ),
        (
            lambda chunks: chunks[0]["location"].__setitem__("page_end", 99),
            "location.page_end 99 is out of range",
        ),
        (
            lambda chunks: chunks[article2_index]["location"].__setitem__("page", "2"),
            "location.page must be an integer",
        ),
    ]
    for mutate, fragment in cases:
        chunks = json.loads(json.dumps(valid_chunks, ensure_ascii=False))
        mutate(chunks)
        _write_json(chunks_path, chunks)
        with pytest.raises(ProjectionFailure) as exc_info:
            load_corpus(settings)
        message = str(exc_info.value)
        assert "integrity validation" in message
        assert fragment in message, (fragment, message)
    _write_json(chunks_path, valid_chunks)
    load_corpus(settings)


def test_provision_record_tampering_is_rejected(tmp_path):
    cases = [
        (
            lambda records: records[1]["location"].__setitem__("provision_number", "Article 9"),
            "location.provision_number 'Article 9' conflicts with its number",
        ),
        (
            lambda records: records[1].__setitem__("number", "Article 9"),
            "location.provision_number 'Article 2' conflicts with its number",
        ),
        (
            lambda records: records[1]["location"].__setitem__(
                "char_start", records[1]["location"]["char_start"] + 1
            ),
            "text does not match extracted text",
        ),
    ]
    for index, (mutator, fragment) in enumerate(cases):
        case_dir = tmp_path / f"prov_case_{index}"
        case_dir.mkdir()
        ws, settings, sid = _import_snapshot(case_dir)
        records_path = settings.sources_path / sid / "provisions.json"
        records = _read_json(records_path)
        mutator(records)
        _write_json(records_path, records)
        with pytest.raises(ProjectionFailure) as exc_info:
            load_corpus(settings)
        message = str(exc_info.value)
        assert "integrity validation" in message
        assert fragment in message, (fragment, message)


def test_newlines_in_txt_markdown_docx_and_legacy_offsets_validate(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "data").mkdir()
    settings = make_settings(workspace)
    service = SourceService(settings)

    wrapped_txt = tmp_path / "docs" / "wrapped.txt"
    wrapped_txt.parent.mkdir(parents=True, exist_ok=True)
    wrapped_txt.write_text(
        "Wrapped Regulation\n\n"
        "Article 1 This paragraph is wrapped\nacross two source lines.\n\n"
        "Article 2 The second paragraph also\nwraps across lines.\n\n"
        "Article 3 Final provision.\n",
        encoding="utf-8",
    )
    wrapped_md = tmp_path / "docs" / "wrapped.md"
    wrapped_md.write_text(
        "# Wrapped Markdown Regulation\n\n"
        "Article 1 This markdown paragraph\nwraps across two lines.\n\n"
        "Article 2 The second markdown paragraph\ncontinues on the next line.\n",
        encoding="utf-8",
    )
    soft_docx = make_docx_with_soft_breaks(
        tmp_path / "docs" / "soft.docx",
        [
            "Article 1 First provision.",
            ["Article 2 Second provision.", "Article 3 Third provision."],
            "Article 4 Final provision.",
        ],
    )
    jobs = {
        "txt": service.import_local_file(wrapped_txt, {"title": "Wrapped TXT"}),
        "markdown": service.import_local_file(wrapped_md, {"title": "Wrapped MD"}),
        "docx": service.import_local_file(soft_docx, {"title": "Soft Break DOCX"}),
    }
    for name, job in jobs.items():
        assert job.status == "parsed" and job.parse_status == "ok", name
        assert job.source_id
    load_corpus(settings)

    # DOCX intra-paragraph soft breaks share one paragraph; relabelling the
    # provision or pointing it at the neighbouring real provision must fail.
    docx_sid = jobs["docx"].source_id
    docx_chunks_path = settings.sources_path / docx_sid / "chunks.json"
    valid_docx_chunks = _read_json(docx_chunks_path)
    docx_chunks = json.loads(json.dumps(valid_docx_chunks, ensure_ascii=False))
    docx_target = next(c for c in docx_chunks if c.get("provision_number") == "Article 2")
    docx_target["provision_number"] = "Article 3"
    docx_target["location"]["provision_number"] = "Article 3"
    _write_json(docx_chunks_path, docx_chunks)
    with pytest.raises(ProjectionFailure) as exc_info:
        load_corpus(settings)
    assert "does not belong to provision" in str(exc_info.value)

    docx_chunks = json.loads(json.dumps(valid_docx_chunks, ensure_ascii=False))
    docx_target = next(c for c in docx_chunks if c.get("provision_number") == "Article 2")
    docx_target["location"]["paragraph"] = 3
    _write_json(docx_chunks_path, docx_chunks)
    with pytest.raises(ProjectionFailure) as exc_info:
        load_corpus(settings)
    assert "is not located at location.paragraph 3" in str(exc_info.value)

    # Legacy chunks without offsets still validate, but mislabelled legacy
    # chunks are rejected.
    legacy_root = tmp_path / "legacy"
    legacy_root.mkdir()
    workspace2, settings2, legacy_sid = _import_snapshot(legacy_root)
    source_dir = settings2.sources_path / legacy_sid
    chunks = _read_json(source_dir / "chunks.json")
    legacy_chunks = []
    for chunk in chunks:
        location = {
            key: value
            for key, value in (chunk.get("location") or {}).items()
            if key not in {"char_start", "char_end"}
        }
        legacy_chunks.append({"text": chunk["text"], "location": location})
    _write_json(source_dir / "chunks.json", legacy_chunks)
    load_corpus(settings2)

    legacy_target = next(
        c for c in legacy_chunks if c["location"].get("provision_number") == "Article 2"
    )
    legacy_target["provision_number"] = "Article 999"
    legacy_target["location"]["provision_number"] = "Article 999"
    legacy_target["location"]["paragraph"] = 999
    _write_json(source_dir / "chunks.json", legacy_chunks)
    with pytest.raises(ProjectionFailure) as exc_info:
        load_corpus(settings2)
    assert "provision_number" in str(exc_info.value)


def test_spaced_chinese_provision_numbers_in_docx_validate(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "data").mkdir()
    settings = make_settings(workspace)
    soft_docx = make_docx_with_soft_breaks(
        tmp_path / "docs" / "spaced.docx",
        [
            ["第 十 二 条 第一项。", "第 4 5 条 第二项。"],
            "第 十 三 条 第三项。",
        ],
    )
    job = SourceService(settings).import_local_file(soft_docx, {"title": "Spaced DOCX"})
    assert job.status == "parsed" and job.parse_status == "ok"
    sid = job.source_id
    assert sid
    load_corpus(settings)

    chunks_path = settings.sources_path / sid / "chunks.json"
    chunks = _read_json(chunks_path)
    target = _chunk_with_provision(chunks, "第45条")
    target["provision_number"] = "第十三条"
    target["location"]["provision_number"] = "第十三条"
    _write_json(chunks_path, chunks)
    with pytest.raises(ProjectionFailure) as exc_info:
        load_corpus(settings)
    assert "does not belong to provision" in str(exc_info.value)


@pytest.mark.parametrize(
    ("mutator", "reason_fragment"),
    [
        (_mutate_original, "SHA-256"),
        (_mutate_meta_sha, "SHA-256"),
        (_mutate_manifest_sha, "SHA-256"),
        (_mutate_meta_source_id, "source_id"),
        (_mutate_manifest_source_id, "source_id"),
        (_mutate_chunk_source_id, "source_id"),
        (_mutate_meta_chunk_count, "chunk_count"),
        (_mutate_manifest_chunk_count, "chunk_count"),
        (_mutate_chunk_text, "trusted location"),
        (_mutate_chunk_location, "trusted location"),
        (_mutate_drop_chunk, "not covered by any chunk"),
        (_mutate_append_extracted_gap, "not covered by any chunk"),
        (_mutate_missing_original, "original source file is missing"),
    ],
)
def test_source_snapshot_integrity_violations_are_rejected(tmp_path, mutator, reason_fragment):
    ws, settings, sid = _import_snapshot(tmp_path)
    mutator(ws, settings, sid)
    with pytest.raises(ProjectionFailure) as exc_info:
        load_corpus(settings)
    message = str(exc_info.value)
    assert "integrity validation" in message
    assert reason_fragment in message


def test_mislabelled_chunk_provision_and_paragraph_fail_sync_and_keep_old_index(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    env = prepare_synced_repo(root)
    settings = env["settings"]
    manager = env["manager"]
    source_id = env["source_id"]
    initial_sha = env["commit"]
    question = "Applicants shall submit Form A within 15 working days"

    initial_answer = _compare(settings, question)
    assert initial_answer["claims"][0]["evidence"][0]["provision_number"] == "Article 2"
    active_before = _tree_state(root)

    chunks_path = root / "data" / "sources" / source_id / "chunks.json"
    chunks = _read_json(chunks_path)
    target = next(c for c in chunks if c.get("provision_number") == "Article 2")
    # Keep authentic text and char offsets, but fabricate article/paragraph labels.
    target["provision_number"] = "Article 999"
    target["location"]["provision_number"] = "Article 999"
    target["location"]["paragraph"] = 999
    _write_json(chunks_path, chunks)

    tampered_sha = git_commit_all(root, "mislabelled chunk labels")
    assert tampered_sha != initial_sha
    with pytest.raises(ProjectionFailure) as exc_info:
        manager.sync(revision=tampered_sha)
    message = str(exc_info.value)
    assert source_id in message
    assert "integrity validation" in message
    assert "provision_number" in message

    status = manager.status()
    assert status["sync"]["status"] == "failed"
    assert status["sync"]["previous_index_preserved"] is True
    assert status["sync"]["active_revision"] == initial_sha
    assert status["active_index"]["wiki_revision"] == initial_sha
    assert _tree_state(root) == active_before

    # The previous complete index still answers with the authentic Article 2.
    stale_answer = _compare(settings, question)
    assert stale_answer["index_metadata"]["wiki_revision"] == initial_sha
    text = json.dumps(stale_answer, ensure_ascii=False)
    assert "Article 999" not in text
    evidence = stale_answer["claims"][0]["evidence"][0]
    assert evidence["provision_number"] == "Article 2"
    assert "paragraph 999" not in str(evidence.get("location") or "")


@pytest.mark.parametrize(
    ("mutator", "fragment"),
    [
        (_mutate_chunk_provision_top_only, "conflicts with"),
        (_mutate_chunk_location_provision_only, "conflicts with"),
        (_mutate_chunk_paragraph_out_of_range, "location.paragraph 999 is out of range"),
        (_mutate_chunk_provision_nonexistent, "does not exist"),
        (_mutate_chunk_provision_other_existing, "does not belong to provision"),
    ],
)
def test_chunk_label_tamper_variants_fail_sync_preserve_index_and_recover(
    tmp_path, mutator, fragment
):
    root = tmp_path / "repo"
    root.mkdir()
    env = prepare_synced_repo(root)
    settings = env["settings"]
    manager = env["manager"]
    source_id = env["source_id"]
    initial_sha = env["commit"]
    question = "Applicants shall submit Form A within 15 working days"

    initial_answer = _compare(settings, question)
    assert initial_answer["claims"][0]["evidence"][0]["provision_number"] == "Article 2"
    active_before = _tree_state(root)

    source_dir = root / "data" / "sources" / source_id
    chunks_path = source_dir / "chunks.json"
    valid_chunks_bytes = chunks_path.read_bytes()
    ws = root
    mutator(ws, settings, source_id)

    tampered_sha = git_commit_all(root, f"tamper labels: {mutator.__name__}")
    assert tampered_sha != initial_sha
    with pytest.raises(ProjectionFailure) as exc_info:
        manager.sync(revision=tampered_sha)
    message = str(exc_info.value)
    assert source_id in message
    assert "integrity validation" in message
    assert fragment in message, (mutator.__name__, message)

    status = manager.status()
    assert status["sync"]["status"] == "failed"
    assert status["sync"]["can_retry"] is True
    assert status["sync"]["previous_index_preserved"] is True
    assert status["sync"]["active_revision"] == initial_sha
    assert status["active_index"]["wiki_revision"] == initial_sha
    assert _tree_state(root) == active_before

    # The old published index remains queryable with the authentic labels.
    stale_answer = _compare(settings, question)
    assert stale_answer["index_metadata"]["wiki_revision"] == initial_sha
    stale_text = json.dumps(stale_answer, ensure_ascii=False)
    assert "Article 999" not in stale_text
    evidence = stale_answer["claims"][0]["evidence"][0]
    assert evidence["provision_number"] == "Article 2"
    assert "paragraph 999" not in str(evidence.get("location") or "")

    # Restoring the authentic chunk snapshot and syncing the fixed revision
    # publishes a new active index and answers with the real Article 2 again.
    chunks_path.write_bytes(valid_chunks_bytes)
    fixed_sha = git_commit_all(root, f"restore labels after {mutator.__name__}")
    assert fixed_sha != tampered_sha
    recovered = manager.sync(revision=fixed_sha)
    assert recovered.sync["status"] == "succeeded"
    assert recovered.sync["target_revision"] == fixed_sha
    assert recovered.sync["can_retry"] is False
    assert recovered.active_index["wiki_revision"] == fixed_sha
    assert manager.status()["sync"]["status"] == "succeeded"

    recovered_answer = _compare(settings, question)
    assert recovered_answer["index_metadata"]["wiki_revision"] == fixed_sha
    recovered_text = json.dumps(recovered_answer, ensure_ascii=False)
    assert "Article 999" not in recovered_text
    recovered_evidence = recovered_answer["claims"][0]["evidence"][0]
    assert recovered_evidence["provision_number"] == "Article 2"
    assert "paragraph 999" not in str(recovered_evidence.get("location") or "")


def test_actual_import_formats_validate(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "data").mkdir()
    settings = make_settings(workspace, ocr_enabled=True)
    service = SourceService(settings)
    jobs = {
        "txt": service.import_local_file(write_txt(workspace / "docs" / "sample.txt"), {"title": "TXT Reg"}),
        "markdown": service.import_local_file(write_md(workspace / "docs" / "sample.md"), {"title": "MD Reg"}),
        "docx": service.import_local_file(make_docx(workspace / "docs" / "sample.docx"), {"title": "DOCX Reg"}),
        "pdf": service.import_local_file(make_pdf(workspace / "docs" / "sample.pdf"), {"title": "PDF Reg"}),
        "ocr": service.import_local_file(
            make_scanned_pdf(workspace / "docs" / "scanned.pdf"), {"title": "OCR Reg"}
        ),
    }
    for name, job in jobs.items():
        assert job.status == "parsed", name
        assert job.parse_status == "ok", name
        assert job.source_id, name
    assert jobs["ocr"].ocr_status == "applied"

    corpus = load_corpus(settings)
    docs = {doc["source_id"]: doc for doc in corpus.source_docs}
    for job in jobs.values():
        assert job.source_id in docs
        chunks = corpus.source_chunks[job.source_id]
        assert len(chunks) == job.chunk_count == docs[job.source_id]["chunk_count"]


def test_legacy_chunks_without_offsets_and_windows_crlf_git_newlines_validate(tmp_path):
    workspace, settings, sid = _import_snapshot(tmp_path)
    source_dir = settings.sources_path / sid
    chunks_path = source_dir / "chunks.json"
    extracted_path = source_dir / "extracted.txt"

    chunks = _read_json(chunks_path)
    # Legacy-style chunks: text + non-offset location only, no ordinals/ids metadata.
    legacy_chunks = []
    for chunk in chunks:
        location = {
            key: value
            for key, value in (chunk.get("location") or {}).items()
            if key not in {"char_start", "char_end"}
        }
        legacy_chunks.append({"text": chunk["text"], "location": location})
    chunks_path.write_text(
        json.dumps(legacy_chunks, ensure_ascii=False, indent=2).replace("\n", "\r\n"),
        encoding="utf-8",
        newline="",
    )

    # Simulate Windows Git CRLF checkout/archive for extracted text (and chunk
    # text line endings); validation must normalize whitespace, not fail.
    extracted = extracted_path.read_text(encoding="utf-8")
    extracted_path.write_bytes(extracted.replace("\n", "\r\n").encode("utf-8"))
    for chunk in legacy_chunks:
        chunk["text"] = chunk["text"].replace("\n", "\r\n")
    chunks_path.write_text(
        json.dumps(legacy_chunks, ensure_ascii=False, indent=2).replace("\n", "\r\n"),
        encoding="utf-8",
        newline="",
    )
    meta_path = source_dir / "meta.json"
    meta_text = meta_path.read_text(encoding="utf-8").replace("\n", "\r\n")
    meta_path.write_bytes(meta_text.encode("utf-8"))

    corpus = load_corpus(settings)
    assert [doc["source_id"] for doc in corpus.source_docs] == [sid]
    assert len(corpus.source_chunks[sid]) == len(chunks)


def test_gitattributes_protects_only_original_snapshot_bytes(tmp_path):
    repo_root = Path(__file__).resolve().parents[2]
    attributes = repo_root / ".gitattributes"
    assert attributes.exists()
    text = attributes.read_text(encoding="utf-8")
    assert "data/sources/*/original.* -text" in text

    root = tmp_path / "repo"
    root.mkdir()
    init_git_repo(root)
    shutil.copy(attributes, root / ".gitattributes")
    run_git(root, "config", "core.autocrlf", "true")
    source_dir = root / "data" / "sources" / "src_test"
    source_dir.mkdir(parents=True)
    original_bytes = b"Line one\r\nLine two\r\n"
    (source_dir / "original.txt").write_bytes(original_bytes)
    (source_dir / "extracted.txt").write_bytes(original_bytes)
    run_git(root, "add", ".gitattributes", "data")
    run_git(root, "commit", "-m", "snapshot with attributes")

    proc = subprocess.run(
        ["git", "-C", str(root), "archive", "--format=tar", "HEAD", "data/sources/src_test/original.txt"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    import io
    import tarfile

    with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:") as archive:
        members = [member for member in archive.getmembers() if member.isfile()]
        assert len(members) == 1
        archived = archive.extractfile(members[0]).read()
    assert archived == original_bytes

    # Parsing the original rule must not mark non-original files.
    checked = subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "check-attr",
            "text",
            "--",
            "data/sources/src_test/original.txt",
            "data/sources/src_test/extracted.txt",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
        text=True,
        encoding="utf-8",
    )
    lines = checked.stdout.splitlines()
    assert any("original.txt: text: unset" in line for line in lines)
    assert any("extracted.txt: text: unspecified" in line for line in lines)
