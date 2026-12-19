"""Additional regressions for effective-date validation across entry points.

Synthetic fixtures only; no real legal material or corpus data is modified.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from okw_backend_test_helpers import make_settings
from backend import cli as backend_cli
from backend.compiler import WikiCompiler
from backend.errors import ImportFailure, WikiValidationError
from backend.ids import sha256_bytes, stable_source_id
from backend.ontology import Regulation, Source
from backend.parsing import parse_document
from backend.sources import HttpResponse, SourceMetadata, SourceService
from backend.wiki import validate_wiki


def _workspace(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "data").mkdir()
    settings = make_settings(ws, auto_commit=False, auto_sync=False)
    return ws, settings


class _StaticTransport:
    def __init__(self, body: bytes):
        self.body = body
        self.calls: list[str] = []

    def request(self, url: str, *, timeout: float, headers: dict[str, str], max_bytes: int) -> HttpResponse:
        self.calls.append(url)
        return HttpResponse(
            status=200,
            headers={"content-type": "text/plain; charset=utf-8"},
            body=self.body,
            url=url,
        )


class _ExplodingTransport:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def request(self, url: str, *, timeout: float, headers: dict[str, str], max_bytes: int) -> HttpResponse:
        self.calls.append(url)
        raise AssertionError("transport must not be called for a rejected date range")


def _seed_legacy_bad_source(
    service: SourceService,
    settings,
    data: bytes,
    *,
    title: str = "Legacy Bad Synthetic",
    effective_from: str = "2021-01-01",
    effective_to: str = "2020-01-01",
) -> tuple[str, SourceMetadata]:
    sid = stable_source_id(sha256_bytes(data))
    directory = settings.sources_path / sid
    directory.mkdir(parents=True, exist_ok=True)
    original = directory / "original.txt"
    original.write_bytes(data)
    parsed = parse_document(original, sid, format="txt")
    meta = SourceMetadata.model_construct(
        source_id=sid,
        title=title,
        format="txt",
        local_file=f"sources/{sid}/original.txt",
        extracted_text=f"sources/{sid}/extracted.txt",
        sha256=sha256_bytes(data),
        imported_at="2026-01-01T00:00:00Z",
        effective_from=effective_from,
        effective_to=effective_to,
        validity_status="effective",
        jurisdiction="national",
        chunk_count=len(parsed.chunks),
        parse_status="ok",
        ocr_status="not_needed",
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
    return sid, meta


def test_cli_import_file_and_download_reject_inverted_dates_before_persisting(tmp_path, capsys):
    ws, settings = _workspace(tmp_path)
    sample = ws / "sample.txt"
    sample.write_text("Article 1 Synthetic CLI provision.\n", encoding="utf-8")
    env = {
        "OKW_REPO_ROOT": str(ws),
        "OKW_DATA_DIR": "data",
        "OKW_AUTO_COMMIT": "false",
        "OKW_AUTO_SYNC": "false",
        "OKW_EMBEDDING_PROVIDER": "local_hash",
        "OKW_OCR_ENABLED": "false",
    }
    code = backend_cli.main(
        [
            "import-file",
            str(sample),
            "--repo-root",
            str(ws),
            "--effective-from",
            "2021-01-01",
            "--effective-to",
            "2020-01-01",
        ],
        env=env,
    )
    captured = capsys.readouterr()
    assert code == 1
    error = json.loads(captured.err)
    assert error["error_code"] == "IMPORT_FAILED"
    assert "effective_to" in error["detail"]
    assert not settings.imports_manifest_path.exists()

    code = backend_cli.main(
        [
            "download",
            "--repo-root",
            str(ws),
            "--effective-from",
            "2021-01-01",
            "--effective-to",
            "2020-01-01",
            "https://www.gov.cn/bad-date.txt",
        ],
        env=env,
    )
    captured = capsys.readouterr()
    assert code == 1
    payload = json.loads(captured.out)
    assert payload["failed"] == 1
    assert payload["jobs"][0]["error_code"] == "IMPORT_FAILED"
    assert "effective_to" in payload["jobs"][0]["error"]
    assert not settings.imports_manifest_path.exists()


def test_malformed_effective_date_rejected_before_persisting(tmp_path):
    ws, settings = _workspace(tmp_path)
    service = SourceService(settings)
    with pytest.raises(ImportFailure) as exc_info:
        service.import_upload(
            "bad-format.txt",
            b"Article 1 Synthetic provision.\n",
            {"effective_from": "not-a-date"},
        )
    assert exc_info.value.field == "metadata.effective_from"
    assert not settings.imports_manifest_path.exists()


def test_retry_rejects_historical_inverted_dates_without_mutating_manifest(tmp_path):
    ws, settings = _workspace(tmp_path)
    transport = _ExplodingTransport()
    service = SourceService(settings, transport=transport)
    data = b"Article 1 Synthetic retry provision.\n"
    sid, _meta = _seed_legacy_bad_source(service, settings, data)
    manifest = service.store.load_manifest()
    bad_meta = manifest["sources"][sid]
    bad_overrides = {
        "title": bad_meta["title"],
        "effective_from": "2021-01-01",
        "effective_to": "2020-01-01",
        "validity_status": "effective",
    }
    manifest["jobs"].append(
        {
            "job_id": "imp-legacy-local",
            "source_id": sid,
            "filename": "legacy.txt",
            "origin": "upload",
            "sha256": sha256_bytes(data),
            "status": "failed",
            "parse_status": "failed",
            "error": "legacy failure",
            "error_stage": "parse",
            "attempts": 1,
            "metadata": {"overrides": dict(bad_overrides)},
        }
    )
    manifest["jobs"].append(
        {
            "job_id": "imp-legacy-url",
            "filename": "legacy-url.txt",
            "origin": "url",
            "url": "https://www.gov.cn/legacy-retry.txt",
            "status": "failed",
            "error": "legacy download failure",
            "error_stage": "download",
            "attempts": 1,
            "metadata": {"candidate": dict(bad_overrides), "overrides": dict(bad_overrides)},
        }
    )
    service.store.save_manifest(manifest)
    before = json.loads(settings.imports_manifest_path.read_text(encoding="utf-8"))
    meta_before = (settings.sources_path / sid / "meta.json").read_text(encoding="utf-8")

    for job_id in ("imp-legacy-local", "imp-legacy-url"):
        with pytest.raises(ImportFailure) as exc_info:
            service.retry_job(job_id)
        assert "effective_to" in exc_info.value.message
    assert transport.calls == []
    assert json.loads(settings.imports_manifest_path.read_text(encoding="utf-8")) == before
    assert (settings.sources_path / sid / "meta.json").read_text(encoding="utf-8") == meta_before


def test_remote_import_historical_bad_record_rejected_consistently_then_repaired(tmp_path):
    ws, settings = _workspace(tmp_path)
    data = b"Article 1 Remote synthetic provision.\n"
    transport = _StaticTransport(data)
    service = SourceService(settings, transport=transport)
    sid, _meta = _seed_legacy_bad_source(service, settings, data)
    jobs_before = len(service.store.load_manifest()["jobs"])

    with pytest.raises(ImportFailure) as exc_info:
        service.import_url("https://www.gov.cn/legacy.txt", {})
    assert exc_info.value.field == "metadata.effective_to"
    assert "effective_to" in exc_info.value.message
    manifest_after_reject = service.store.load_manifest()
    assert len(manifest_after_reject["jobs"]) == jobs_before
    assert manifest_after_reject["sources"][sid]["effective_from"] == "2021-01-01"
    assert manifest_after_reject["sources"][sid]["effective_to"] == "2020-01-01"

    repaired = service.import_url(
        "https://www.gov.cn/legacy.txt",
        {
            "title": "Remote Legacy Repaired",
            "validity_status": "effective",
            "effective_from": "2020-01-01",
            "effective_to": "2025-01-01",
        },
    )
    assert repaired.duplicate is False
    stored = json.loads((settings.sources_path / sid / "meta.json").read_text(encoding="utf-8"))
    assert stored["effective_from"] == "2020-01-01"
    assert stored["effective_to"] == "2025-01-01"


def test_repair_preserves_other_valid_sources_and_manual_wiki_edits(tmp_path):
    ws, settings = _workspace(tmp_path)
    service = SourceService(settings)
    other_data = b"Article 1 Other valid synthetic provision.\n"
    target_data = b"Article 1 Target synthetic provision.\n"
    other = service.import_upload(
        "other.txt",
        other_data,
        {
            "title": "Other Valid Synthetic",
            "validity_status": "effective",
            "effective_from": "2020-01-01",
            "effective_to": "2025-01-01",
        },
    )
    target = service.import_upload(
        "target.txt",
        target_data,
        {
            "title": "Target Synthetic",
            "validity_status": "effective",
            "effective_from": "2020-01-01",
            "effective_to": "2025-01-01",
        },
    )
    WikiCompiler(settings).compile()
    other_page = settings.wiki_path / "sources" / f"{other.source_id}.md"
    target_page = settings.wiki_path / "sources" / f"{target.source_id}.md"
    other_page_before = other_page.read_text(encoding="utf-8")
    manual_note = "Manual reviewer note: preserve this human edit."
    target_page.write_text(
        target_page.read_text(encoding="utf-8") + f"\n## Notes\n\n{manual_note}\n",
        encoding="utf-8",
    )
    other_meta_before = (settings.sources_path / other.source_id / "meta.json").read_text(encoding="utf-8")
    manifest = service.store.load_manifest()
    other_entry_before = dict(manifest["sources"][other.source_id])
    target_meta_path = settings.sources_path / target.source_id / "meta.json"
    target_meta = json.loads(target_meta_path.read_text(encoding="utf-8"))
    target_meta["effective_from"] = "2021-01-01"
    target_meta["effective_to"] = "2020-01-01"
    target_meta_path.write_text(json.dumps(target_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest["sources"][target.source_id]["effective_from"] = "2021-01-01"
    manifest["sources"][target.source_id]["effective_to"] = "2020-01-01"
    service.store.save_manifest(manifest)
    with pytest.raises(WikiValidationError):
        WikiCompiler(settings).compile()

    repaired = service.import_upload(
        "target_fixed.txt",
        target_data,
        {
            "title": "Target Synthetic",
            "validity_status": "effective",
            "effective_from": "2019-01-01",
            "effective_to": "2026-01-01",
        },
    )
    assert repaired.duplicate is False
    assert repaired.source_id == target.source_id
    repaired_meta = json.loads(target_meta_path.read_text(encoding="utf-8"))
    assert repaired_meta["effective_from"] == "2019-01-01"
    assert repaired_meta["effective_to"] == "2026-01-01"
    manifest_after = service.store.load_manifest()
    assert manifest_after["sources"][other.source_id] == other_entry_before
    assert manifest_after["sources"][target.source_id]["effective_from"] == "2019-01-01"
    assert manifest_after["sources"][target.source_id]["effective_to"] == "2026-01-01"
    assert (settings.sources_path / other.source_id / "meta.json").read_text(encoding="utf-8") == other_meta_before

    result = WikiCompiler(settings).compile()
    assert f"sources/{target.source_id}.md" in result.updated
    assert manual_note in target_page.read_text(encoding="utf-8")
    assert "2019-01-01" in target_page.read_text(encoding="utf-8")
    assert other_page.read_text(encoding="utf-8") == other_page_before


def test_repair_detects_invalid_dates_in_meta_json_even_when_manifest_entry_is_valid(tmp_path):
    ws, settings = _workspace(tmp_path)
    service = SourceService(settings)
    data = b"Article 1 Meta-only corruption synthetic provision.\n"
    job = service.import_upload(
        "meta-corrupt.txt",
        data,
        {
            "title": "Meta Corrupt Synthetic",
            "validity_status": "effective",
            "effective_from": "2020-01-01",
            "effective_to": "2025-01-01",
        },
    )
    meta_path = settings.sources_path / job.source_id / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["effective_from"] = "2021-01-01"
    meta["effective_to"] = "2020-01-01"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    with pytest.raises(WikiValidationError):
        WikiCompiler(settings).compile()

    repaired = service.import_upload(
        "meta-corrupt-fixed.txt",
        data,
        {
            "title": "Meta Corrupt Synthetic",
            "validity_status": "effective",
            "effective_from": "2019-01-01",
            "effective_to": "2026-01-01",
        },
    )
    assert repaired.duplicate is False
    stored = json.loads(meta_path.read_text(encoding="utf-8"))
    assert stored["effective_from"] == "2019-01-01"
    assert stored["effective_to"] == "2026-01-01"
    assert WikiCompiler(settings).compile().added


def test_ontology_source_and_regulation_reject_inverted_or_equal_dates():
    for start, end in (("2021-01-01", "2020-01-01"), ("2021-01-01", "2021-01-01")):
        with pytest.raises(ValueError):
            Source(id="src_x", type="Source", title="X", effective_from=start, effective_to=end)
        with pytest.raises(ValueError):
            Regulation(id="reg_x", type="Regulation", title="X", effective_from=start, effective_to=end)
    source = Source(
        id="src_ok",
        type="Source",
        title="X",
        effective_from="2020-01-01",
        validity_status="effective",
    )
    assert source.effective_to is None
    regulation = Regulation(
        id="reg_ok",
        type="Regulation",
        title="X",
        effective_to="2020-01-01",
        validity_status="unknown",
    )
    assert regulation.effective_from is None


def test_wiki_validation_rejects_top_level_inverted_dates_without_validity_block():
    page = (
        "---\n"
        "id: src_bad\n"
        "type: source\n"
        "title: Bad Synthetic\n"
        "effective_from: '2021-01-01'\n"
        "effective_to: '2020-01-01'\n"
        "---\n\n"
        "# Bad Synthetic\n"
    )
    result = validate_wiki(None, pages_text={"sources/src_bad.md": page})
    assert not result.ok
    matching = [i for i in result.issues if i.field == "effective_to" and "later" in i.message]
    assert matching
