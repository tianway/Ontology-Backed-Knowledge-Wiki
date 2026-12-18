"""Regression tests for effective-date validation and bad-record recovery.

Synthetic fixtures only; no real legal material or corpus data is modified.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from okw_backend_test_helpers import make_settings
from backend.api import create_app
from backend.compiler import WikiCompiler
from backend.errors import ImportFailure, WikiValidationError
from backend.ontology import Validity
from backend.sources import SourceMetadata, SourceService
from integration_helpers import ScriptedLLM, git_commit_all, prepare_synced_repo


def _workspace(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "data").mkdir()
    settings = make_settings(ws, auto_commit=False, auto_sync=False)
    return ws, settings


@pytest.mark.parametrize(
    ("start", "end"),
    [
        ("2021-01-01", "2020-01-01"),
        ("2021-01-01", "2021-01-01"),
    ],
)
def test_import_rejects_inverted_or_equal_effective_dates_before_persisting(tmp_path, start, end):
    ws, settings = _workspace(tmp_path)
    service = SourceService(settings)
    with pytest.raises(ImportFailure) as exc_info:
        service.import_upload(
            "bad.txt",
            b"Article 1 Synthetic provision.\n",
            {
                "title": "Bad Date Synthetic",
                "validity_status": "effective",
                "effective_from": start,
                "effective_to": end,
            },
        )
    assert exc_info.value.http_status == 422
    assert "effective_to" in (exc_info.value.field or "")
    assert "effective_to" in exc_info.value.message
    # Nothing was persisted to the manifest or source snapshot.
    assert not settings.imports_manifest_path.exists() or (
        json.loads(settings.imports_manifest_path.read_text(encoding="utf-8")).get("sources") == {}
    )
    assert not settings.sources_path.exists() or not any(settings.sources_path.iterdir())


def test_local_file_and_url_entries_share_date_validation(tmp_path):
    ws, settings = _workspace(tmp_path)
    sample = ws / "sample.txt"
    sample.write_text("Article 1 Synthetic provision.\n", encoding="utf-8")
    service = SourceService(settings)
    with pytest.raises(ImportFailure):
        service.import_local_file(
            sample,
            {"effective_from": "2021-01-01", "effective_to": "2020-01-01"},
        )
    with pytest.raises(ImportFailure):
        service.import_url(
            "https://www.gov.cn/sample.txt",
            {"effective_from": "2021-01-01", "effective_to": "2020-01-01"},
        )
    # Transport must not have been called for a rejected date range.
    assert not settings.imports_manifest_path.exists()


def test_one_sided_and_missing_dates_remain_valid(tmp_path):
    ws, settings = _workspace(tmp_path)
    service = SourceService(settings)
    start_only = service.import_upload(
        "start.txt",
        b"Article 1 Start-only synthetic provision.\n",
        {"title": "Start Only", "effective_from": "2020-01-01", "validity_status": "effective"},
    )
    end_only = service.import_upload(
        "end.txt",
        b"Article 1 End-only synthetic provision.\n",
        {"title": "End Only", "effective_to": "2020-01-01"},
    )
    none = service.import_upload(
        "none.txt",
        b"Article 1 No-date synthetic provision.\n",
        {"title": "No Dates"},
    )
    assert all(job.status == "parsed" for job in (start_only, end_only, none))
    result = WikiCompiler(settings).compile()
    assert result.added


def test_source_metadata_and_ontology_validity_reject_equal_or_inverted():
    for end in ("2020-01-01", "2021-01-01"):
        with pytest.raises(ValueError):
            SourceMetadata(
                source_id="src_x",
                title="X",
                format="txt",
                local_file="sources/src_x/original.txt",
                extracted_text="sources/src_x/extracted.txt",
                sha256="0" * 64,
                effective_from="2021-01-01",
                effective_to=end,
                imported_at="2026-01-01T00:00:00Z",
            )
    with pytest.raises(ValueError):
        Validity(status="effective", effective_from="2021-01-01", effective_to="2021-01-01")
    with pytest.raises(ValueError):
        Validity(status="effective", effective_from="2021-01-01", effective_to="2020-01-01")


def test_invalid_api_upload_is_rejected_without_polluting_manifest_and_next_upload_compiles(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    env = prepare_synced_repo(root)
    settings = env["settings"]
    app = create_app(settings, llm_client=ScriptedLLM())
    with TestClient(app) as client:
        before = json.loads(settings.imports_manifest_path.read_text(encoding="utf-8"))
        bad = client.post(
            "/api/import/upload",
            data={
                "title": "Bad Dates",
                "validity_status": "effective",
                "effective_from": "2021-01-01",
                "effective_to": "2020-01-01",
            },
            files={"file": ("bad.txt", b"Article 1 Bad date synthetic text.\n", "text/plain")},
        )
        assert bad.status_code == 422, bad.text
        detail = bad.json()
        assert "effective_to" in json.dumps(detail, ensure_ascii=False)
        after = json.loads(settings.imports_manifest_path.read_text(encoding="utf-8"))
        assert set(after["sources"]) == set(before["sources"])
        assert len(after["jobs"]) == len(before["jobs"])

        good = client.post(
            "/api/import/upload",
            data={
                "title": "Good Dates",
                "validity_status": "effective",
                "effective_from": "2020-01-01",
                "effective_to": "2025-01-01",
            },
            files={"file": ("good.txt", b"Article 1 Good date synthetic text.\n", "text/plain")},
        )
        assert good.status_code == 200, good.text
        payload = good.json()
        assert payload["status"] in {"parsed", "indexed"}, payload
        assert payload["error"] is None
        meta = json.loads(
            (settings.sources_path / payload["source_id"] / "meta.json").read_text(encoding="utf-8")
        )
        assert meta["effective_from"] == "2020-01-01"
        assert meta["effective_to"] == "2025-01-01"
        assert (settings.wiki_path / "sources" / f"{payload['source_id']}.md").exists()
    close = getattr(app.state.backend, "close", None)
    if callable(close):
        close()


def test_historical_bad_date_record_can_be_repaired_by_same_sha_correct_upload(tmp_path):
    ws, settings = _workspace(tmp_path)
    service = SourceService(settings)
    data = b"Article 1 Historical synthetic provision.\n"

    # Simulate a record persisted by the old buggy importer (bypassing new validation).
    bad_meta = SourceMetadata.model_construct(
        source_id="placeholder",
        title="Legacy Bad Synthetic",
        format="txt",
        local_file="placeholder",
        extracted_text="placeholder",
        sha256="0" * 64,
        imported_at="2026-01-01T00:00:00Z",
        effective_from="2021-01-01",
        effective_to="2020-01-01",
        validity_status="effective",
        jurisdiction="national",
    )
    from backend.ids import sha256_bytes, stable_source_id
    from backend.parsing import parse_document

    sid = stable_source_id(sha256_bytes(data))
    directory = settings.sources_path / sid
    directory.mkdir(parents=True, exist_ok=True)
    original = directory / "original.txt"
    original.write_bytes(data)
    parsed = parse_document(original, sid, format="txt")
    meta = bad_meta.model_copy(
        update={
            "source_id": sid,
            "local_file": f"sources/{sid}/original.txt",
            "extracted_text": f"sources/{sid}/extracted.txt",
            "sha256": sha256_bytes(data),
            "chunk_count": len(parsed.chunks),
            "parse_status": "ok",
            "ocr_status": "not_needed",
            "id": sid,
        }
    )
    service.store.save_source(
        meta,
        parsed.text,
        [chunk.to_dict() for chunk in parsed.chunks],
        data,
        ".txt",
        provisions=[p.to_dict() for p in parsed.provisions],
    )
    manifest = service.store.load_manifest()
    manifest["sources"][sid] = meta.model_dump(mode="json")
    service.store.save_manifest(manifest)
    assert not (settings.wiki_path / "sources" / f"{sid}.md").exists()

    # While the bad record exists, compiling fails.
    with pytest.raises(WikiValidationError):
        WikiCompiler(settings).compile()

    # Re-upload same bytes without corrected dates is refused and keeps bad record
    # from silently staying unchanged.
    with pytest.raises(ImportFailure):
        service.import_upload("legacy.txt", data, {"title": "Legacy Bad Synthetic"})

    # Re-upload same SHA with corrected dates is allowed (not blocked as duplicate)
    # and persists the corrected interval.
    repaired = service.import_upload(
        "legacy_fixed.txt",
        data,
        {
            "title": "Legacy Bad Synthetic",
            "validity_status": "effective",
            "effective_from": "2020-01-01",
            "effective_to": "2025-01-01",
        },
    )
    assert repaired.duplicate is False
    assert repaired.parse_status == "ok"
    stored = json.loads((settings.sources_path / sid / "meta.json").read_text(encoding="utf-8"))
    assert stored["effective_from"] == "2020-01-01"
    assert stored["effective_to"] == "2025-01-01"
    manifest_after = service.store.load_manifest()
    assert manifest_after["sources"][sid]["effective_from"] == "2020-01-01"
    assert manifest_after["sources"][sid]["effective_to"] == "2025-01-01"

    # Compilation now succeeds and produces the source page.
    result = WikiCompiler(settings).compile()
    assert f"sources/{sid}.md" in result.added or f"sources/{sid}.md" in result.updated
    assert (settings.wiki_path / "sources" / f"{sid}.md").exists()


def test_valid_existing_record_is_still_protected_from_override_by_duplicate_upload(tmp_path):
    ws, settings = _workspace(tmp_path)
    service = SourceService(settings)
    data = b"Article 1 Valid synthetic provision.\n"
    first = service.import_upload(
        "valid.txt",
        data,
        {
            "title": "Valid Synthetic",
            "validity_status": "effective",
            "effective_from": "2020-01-01",
            "effective_to": "2025-01-01",
        },
    )
    # Different valid override on identical bytes must stay a duplicate and not
    # overwrite the valid record.
    second = service.import_upload(
        "valid2.txt",
        data,
        {
            "title": "Overwrite Attempt",
            "validity_status": "repealed",
            "effective_from": "2019-01-01",
            "effective_to": "2021-01-01",
        },
    )
    assert second.duplicate is True
    stored = json.loads(
        (settings.sources_path / first.source_id / "meta.json").read_text(encoding="utf-8")
    )
    assert stored["title"] == "Valid Synthetic"
    assert stored["effective_from"] == "2020-01-01"
    assert stored["effective_to"] == "2025-01-01"
    assert stored["validity_status"] == "effective"


def test_inverted_dates_do_not_block_other_sources_after_rejection(tmp_path):
    ws, settings = _workspace(tmp_path)
    service = SourceService(settings)
    with pytest.raises(ImportFailure):
        service.import_upload(
            "bad.txt",
            b"Article 1 Bad synthetic.\n",
            {"effective_from": "2021-01-01", "effective_to": "2020-01-01"},
        )
    good = service.import_upload(
        "good.txt",
        b"Article 1 Good synthetic.\n",
        {"title": "Good", "effective_from": "2020-01-01", "validity_status": "effective"},
    )
    assert good.status == "parsed"
    result = WikiCompiler(settings).compile()
    assert result.added
