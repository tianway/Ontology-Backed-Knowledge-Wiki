from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.errors import AllowlistError, ConfigurationError
from backend.sources import (
    Allowlist,
    Downloader,
    HttpResponse,
    SourceService,
    discover_candidates,
    load_candidates_file,
)
from okw_backend_test_helpers import make_docx, make_pdf, make_scanned_pdf, make_settings, write_md, write_txt

ROOT = Path(__file__).resolve().parents[2]
TXT_BYTES = (
    "Test Administrative Procedure Regulation\n\n"
    "Article 1 This regulation applies to fictional test procedures.\n\n"
    "Article 2 Applicants shall submit Form A within 15 working days.\n"
).encode("utf-8")


class FakeTransport:
    def __init__(self, responses: dict[str, HttpResponse | Exception]):
        self.responses = responses
        self.calls: list[str] = []

    def request(self, url: str, *, timeout: float, headers: dict[str, str], max_bytes: int) -> HttpResponse:
        self.calls.append(url)
        result = self.responses.get(url)
        if result is None:
            return HttpResponse(status=404, headers={}, body=b"not found", url=url)
        if isinstance(result, Exception):
            raise result
        return result


class FakeLLM:
    def __init__(self, content: str):
        self.content = content
        self.calls: list[list[dict[str, str]]] = []
        self.info = {"provider": "fake", "model": "fake-model", "base_url": "http://fake.invalid"}

    def chat(self, messages, *, json_mode: bool = True) -> str:
        self.calls.append(messages)
        return self.content


def test_allowlist_enforces_official_domains_and_url_safety():
    allowlist = Allowlist.load(ROOT / "config" / "source_allowlist.yaml")
    assert allowlist.is_allowed("https://www.gov.cn/zhengce/content/2024-01/01/content.htm")[0]
    assert allowlist.is_allowed("https://flk.npc.gov.cn/detail2.html")[0]
    assert allowlist.is_allowed("https://sft.shaanxi.gov.cn/doc.pdf")[0]
    assert allowlist.match("https://www.shaanxi.gov.cn/a").jurisdiction == "shaanxi"
    assert allowlist.match("https://www.gov.cn/a").jurisdiction == "national"

    disallowed = [
        "https://example.com/a.pdf",
        "https://www.gov.cn.attacker.example/a.pdf",
        "https://evil.gov.cn/a.pdf",
        "https://www.beijing.gov.cn/a.pdf",
        "http://127.0.0.1:8000/a.pdf",
        "http://localhost/a.pdf",
        "ftp://www.gov.cn/a.pdf",
        "https://user:pass@www.gov.cn/a.pdf",
        "javascript:alert(1)",
    ]
    for url in disallowed:
        allowed, reason = allowlist.is_allowed(url)
        assert not allowed, f"{url} should be rejected"
        assert reason
    with pytest.raises(AllowlistError):
        allowlist.check("https://example.com/a.pdf")


def test_downloader_rejects_disallowed_urls_and_redirects(settings):
    allowlist = Allowlist.load(ROOT / "config" / "source_allowlist.yaml")
    transport = FakeTransport({})
    downloader = Downloader(settings, allowlist, transport=transport)
    with pytest.raises(AllowlistError):
        downloader.fetch("https://example.com/doc.pdf")
    assert transport.calls == []

    redirect_transport = FakeTransport(
        {
            "https://www.gov.cn/start.pdf": HttpResponse(
                status=302, headers={"location": "https://evil.example/steal.pdf"}, body=b"", url="https://www.gov.cn/start.pdf"
            )
        }
    )
    downloader2 = Downloader(settings, allowlist, transport=redirect_transport)
    with pytest.raises(AllowlistError) as exc_info:
        downloader2.fetch("https://www.gov.cn/start.pdf")
    assert "Redirect target" in str(exc_info.value)
    assert redirect_transport.calls == ["https://www.gov.cn/start.pdf"]

    ok_transport = FakeTransport(
        {
            "https://www.gov.cn/start.pdf": HttpResponse(
                status=301, headers={"location": "/files/doc.pdf"}, body=b"", url="https://www.gov.cn/start.pdf"
            ),
            "https://www.gov.cn/files/doc.pdf": HttpResponse(
                status=200,
                headers={"content-type": "application/pdf", "content-disposition": 'attachment; filename="doc.pdf"'},
                body=b"%PDF-1.4 sample",
                url="https://www.gov.cn/files/doc.pdf",
            ),
        }
    )
    downloader3 = Downloader(settings, allowlist, transport=ok_transport)
    result = downloader3.fetch("https://www.gov.cn/start.pdf")
    assert result.final_url == "https://www.gov.cn/files/doc.pdf"
    assert result.filename_hint == "doc.pdf"
    assert result.content_type == "application/pdf"
    assert result.body.startswith(b"%PDF")
    assert ok_transport.calls == ["https://www.gov.cn/start.pdf", "https://www.gov.cn/files/doc.pdf"]


def test_downloader_reports_http_errors(settings):
    allowlist = Allowlist.load(ROOT / "config" / "source_allowlist.yaml")
    transport = FakeTransport({})
    downloader = Downloader(settings, allowlist, transport=transport)
    with pytest.raises(Exception) as exc_info:
        downloader.fetch("https://www.gov.cn/missing.pdf")
    assert "404" in str(exc_info.value)


def test_local_import_manifest_traceability_and_duplicate_detection(settings, workspace: Path):
    service = SourceService(settings)
    file_path = workspace / "docs" / "sample.txt"
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_bytes(TXT_BYTES)
    job = service.import_local_file(
        file_path,
        {
            "title": "Test Administrative Procedure Regulation",
            "issuing_authority": "Test Authority",
            "publication_date": "2024年1月2日",
            "validity_status": "现行有效",
            "jurisdiction": "国家",
            "document_type": "administrative_normative_document",
            "official_url": "https://www.gov.cn/test/regulation.txt",
        },
    )
    assert job.status == "parsed"
    assert job.parse_status == "ok"
    assert job.ocr_status == "not_needed"
    assert job.chunk_count == 3
    assert job.duplicate is False
    assert job.source_id.startswith("src_")
    assert job.sha256 and len(job.sha256) == 64

    source_dir = settings.sources_path / job.source_id
    assert (source_dir / "original.txt").read_bytes() == TXT_BYTES
    assert (source_dir / "extracted.txt").exists()
    assert json.loads((source_dir / "chunks.json").read_text(encoding="utf-8"))
    meta = json.loads((source_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["title"] == "Test Administrative Procedure Regulation"
    assert meta["publication_date"] == "2024-01-02"
    assert meta["validity_status"] == "effective"
    assert meta["jurisdiction"] == "national"
    assert meta["official_url"] == "https://www.gov.cn/test/regulation.txt"
    assert meta["imported_at"] and meta["sha256"] == job.sha256
    assert meta["local_file"] == f"sources/{job.source_id}/original.txt"

    manifest = json.loads((settings.imports_manifest_path).read_text(encoding="utf-8"))
    assert job.source_id in manifest["sources"]
    assert manifest["jobs"][0]["job_id"] == job.job_id
    md = (settings.manifests_path / "import_manifest.md").read_text(encoding="utf-8")
    assert job.source_id in md and "Test Administrative Procedure Regulation" in md

    # Re-import identical content: duplicate, same source record, no new source dir.
    job2 = service.import_local_file(file_path, {"title": "Renamed copy"})
    assert job2.duplicate is True
    assert job2.source_id == job.source_id
    manifest2 = json.loads(settings.imports_manifest_path.read_text(encoding="utf-8"))
    assert len(manifest2["sources"]) == 1
    assert len(manifest2["jobs"]) == 2
    assert len(service.list_sources()) == 1


def test_import_markdown_docx_pdf_and_scanned_pdf(settings, workspace: Path):
    service = SourceService(settings)
    md_job = service.import_local_file(write_md(workspace / "docs" / "sample.md"), {"title": "MD Reg"})
    docx_job = service.import_local_file(make_docx(workspace / "docs" / "sample.docx"), {"title": "DOCX Reg"})
    pdf_job = service.import_local_file(make_pdf(workspace / "docs" / "sample.pdf"), {"title": "PDF Reg"})
    scanned_job = service.import_local_file(make_scanned_pdf(workspace / "docs" / "scanned.pdf"), {"title": "Scanned Reg"})
    assert md_job.parse_status == "ok" and md_job.ocr_status == "not_needed"
    assert docx_job.parse_status == "ok" and docx_job.ocr_status == "not_needed"
    assert pdf_job.parse_status == "ok" and pdf_job.ocr_status == "not_needed"
    assert scanned_job.parse_status == "ok" and scanned_job.ocr_status == "applied"
    assert scanned_job.chunk_count > 0
    meta = json.loads((settings.sources_path / scanned_job.source_id / "meta.json").read_text(encoding="utf-8"))
    assert meta["ocr_pages"] == [1]
    assert meta["ocr_engine"].startswith("rapidocr-onnxruntime")


def test_failed_ocr_is_recorded_and_retry_succeeds(workspace: Path):
    scanned = make_scanned_pdf(workspace / "docs" / "scanned.pdf")
    settings_no_ocr = make_settings(workspace, ocr_enabled=False)
    service = SourceService(settings_no_ocr)
    job = service.import_local_file(scanned, {"title": "Scanned Reg"})
    assert job.status == "failed"
    assert job.parse_status == "failed"
    assert job.error_stage == "ocr"
    assert job.error and "OCR" in job.error
    assert job.source_id is not None
    manifest = json.loads(settings_no_ocr.imports_manifest_path.read_text(encoding="utf-8"))
    assert manifest["sources"][job.source_id]["parse_status"] == "failed"
    assert manifest["jobs"][0]["status"] == "failed"

    # Retry with OCR enabled succeeds and keeps the same source id / job id.
    settings_ocr = make_settings(workspace, ocr_enabled=True)
    service2 = SourceService(settings_ocr)
    retried = service2.retry_job(job.job_id)
    assert retried.job_id == job.job_id
    assert retried.status == "parsed"
    assert retried.parse_status == "ok"
    assert retried.ocr_status == "applied"
    assert retried.attempts == 2
    assert retried.history and retried.history[0]["error_stage"] == "ocr"
    manifest2 = json.loads(settings_ocr.imports_manifest_path.read_text(encoding="utf-8"))
    assert len(manifest2["sources"]) == 1
    assert manifest2["sources"][job.source_id]["parse_status"] == "ok"


def test_corrupt_upload_is_recorded_as_failed_job(settings, workspace: Path):
    service = SourceService(settings)
    job = service.import_upload("broken.pdf", b"%PDF-1.4 broken content", {"title": "Broken"})
    assert job.status == "failed"
    assert job.parse_status == "failed"
    assert job.error_stage == "parse"
    assert job.source_id is not None
    assert (settings.sources_path / job.source_id / "original.pdf").exists()


def test_download_import_success_and_duplicate(settings, workspace: Path):
    allowlist = Allowlist.load(ROOT / "config" / "source_allowlist.yaml")
    transport = FakeTransport(
        {
            "https://www.gov.cn/docs/rule.txt": HttpResponse(
                status=200,
                headers={"content-type": "text/plain; charset=utf-8"},
                body=TXT_BYTES,
                url="https://www.gov.cn/docs/rule.txt",
            )
        }
    )
    service = SourceService(settings, allowlist=allowlist, transport=transport)
    job = service.import_url(
        "https://www.gov.cn/docs/rule.txt",
        {
            "title": "Official Test Rule",
            "issuing_authority": "Test Ministry",
            "publication_date": "2024-03-04",
            "validity_status": "effective",
            "document_type": "regulation",
        },
    )
    assert job.status == "parsed"
    assert job.parse_status == "ok"
    assert job.origin == "url"
    assert job.url == "https://www.gov.cn/docs/rule.txt"
    assert job.sha256
    meta = json.loads((settings.sources_path / job.source_id / "meta.json").read_text(encoding="utf-8"))
    assert meta["official_url"] == "https://www.gov.cn/docs/rule.txt"
    assert meta["fetched_at"] and meta["imported_at"]
    assert meta["jurisdiction"] == "national"
    assert meta["origin"] == "url"

    # Same content via local upload is detected as duplicate.
    dup = service.import_upload("copy.txt", TXT_BYTES, {})
    assert dup.duplicate is True
    assert dup.source_id == job.source_id
    assert len(service.list_sources()) == 1


def test_download_failure_is_recorded_and_retry_succeeds(settings, workspace: Path):
    allowlist = Allowlist.load(ROOT / "config" / "source_allowlist.yaml")
    failing_transport = FakeTransport(
        {"https://www.gov.cn/docs/rule.txt": HttpResponse(status=503, headers={}, body=b"", url="https://www.gov.cn/docs/rule.txt")}
    )
    service = SourceService(settings, allowlist=allowlist, transport=failing_transport)
    job = service.import_url("https://www.gov.cn/docs/rule.txt", {"title": "Official Test Rule"})
    assert job.status == "failed"
    assert job.error_stage == "download"
    assert "503" in job.error
    assert job.attempts == 1

    # Retry with a working transport succeeds and preserves history.
    ok_transport = FakeTransport(
        {
            "https://www.gov.cn/docs/rule.txt": HttpResponse(
                status=200, headers={"content-type": "text/plain"}, body=TXT_BYTES, url="https://www.gov.cn/docs/rule.txt"
            )
        }
    )
    service2 = SourceService(settings, allowlist=allowlist, transport=ok_transport)
    retried = service2.retry_job(job.job_id)
    assert retried.job_id == job.job_id
    assert retried.status == "parsed"
    assert retried.attempts == 2
    assert retried.error is None
    assert retried.source_id and retried.source_id.startswith("src_")
    assert retried.history and "503" in retried.history[0]["error"]


def test_download_rejects_html_and_disallowed_direct_url(settings):
    allowlist = Allowlist.load(ROOT / "config" / "source_allowlist.yaml")
    html_transport = FakeTransport(
        {
            "https://www.gov.cn/page.html": HttpResponse(
                status=200,
                headers={"content-type": "text/html; charset=utf-8"},
                body=b"<!DOCTYPE html><html><body>page</body></html>",
                url="https://www.gov.cn/page.html",
            )
        }
    )
    service = SourceService(settings, allowlist=allowlist, transport=html_transport)
    job = service.import_url("https://www.gov.cn/page.html", {"title": "HTML page"})
    assert job.status == "failed"
    assert job.error_stage == "download"
    assert "HTML" in job.error

    transport = FakeTransport({})
    service2 = SourceService(settings, allowlist=allowlist, transport=transport)
    with pytest.raises(AllowlistError):
        service2.import_url("https://example.com/evil.pdf", {})
    assert transport.calls == []


def test_discovery_filters_allowlist_and_normalizes_metadata(settings):
    allowlist = Allowlist.load(ROOT / "config" / "source_allowlist.yaml")
    llm_output = json.dumps(
        {
            "candidates": [
                {
                    "title": "National Test Regulation",
                    "url": "https://www.gov.cn/test/reg.pdf",
                    "issuing_authority": "State Council",
                    "publication_date": "2024年5月6日",
                    "validity_status": "现行有效",
                    "jurisdiction": "国家",
                    "document_type": "行政法规",
                    "rationale": "Official regulation text",
                    "concepts": ["Administrative Licensing"],
                    "procedures": [],
                    "tags": ["licensing"],
                },
                {
                    "title": "Shaanxi Test Procedure",
                    "url": "https://sft.shaanxi.gov.cn/test/guide.docx",
                    "publication_date": "2024-06-01",
                    "validity_status": "effective",
                    "document_type": "procedure_guidance",
                },
                {
                    "title": "Disallowed Site",
                    "url": "https://example.com/not-official.pdf",
                    "validity_status": "effective",
                },
                {
                    "title": "Prefecture Site",
                    "url": "https://www.xian.gov.cn/city-rule.pdf",
                    "jurisdiction": "national",
                },
                {
                    "title": "Bad URL",
                    "url": "not-a-url",
                },
            ]
        },
        ensure_ascii=False,
    )
    fake_llm = FakeLLM(llm_output)
    result = discover_candidates("administrative licensing", settings, allowlist=allowlist, llm_client=fake_llm, max_candidates=5)
    assert len(result.candidates) == 2
    national, shaanxi = result.candidates
    assert national.publication_date == "2024-05-06"
    assert national.validity_status == "effective"
    assert national.jurisdiction == "national"
    assert national.document_type == "administrative_regulation"
    assert shaanxi.jurisdiction == "shaanxi"
    assert len(result.rejected) == 3
    reasons = " ".join(str(item.get("reason")) for item in result.rejected)
    assert "allowlist" in reasons
    assert "invalid candidate" in reasons
    # Prompt includes the allowlist and forbids prefecture/city sources.
    prompt_text = " ".join(m["content"] for m in fake_llm.calls[0])
    assert "www.gov.cn" in prompt_text and "sft.shaanxi.gov.cn" in prompt_text
    assert "Exclude prefecture" in prompt_text


def test_discovery_without_llm_config_raises_clear_error(settings):
    with pytest.raises(ConfigurationError) as exc_info:
        discover_candidates("test topic", settings)
    assert "OKW_LLM_BASE_URL" in str(exc_info.value)


def test_candidates_file_and_batch_download(settings, workspace: Path):
    candidates_file = workspace / "candidates.json"
    candidates_file.write_text(
        json.dumps(
            {
                "candidates": [
                    {
                        "title": "Rule One",
                        "url": "https://www.gov.cn/docs/rule1.txt",
                        "validity_status": "effective",
                    },
                    {
                        "title": "Rule Two",
                        "url": "https://www.gov.cn/docs/rule2.txt",
                        "validity_status": "effective",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    candidates = load_candidates_file(candidates_file)
    assert len(candidates) == 2
    allowlist = Allowlist.load(ROOT / "config" / "source_allowlist.yaml")
    transport = FakeTransport(
        {
            "https://www.gov.cn/docs/rule1.txt": HttpResponse(
                status=200, headers={"content-type": "text/plain"}, body=TXT_BYTES, url="https://www.gov.cn/docs/rule1.txt"
            ),
            "https://www.gov.cn/docs/rule2.txt": HttpResponse(
                status=404, headers={}, body=b"", url="https://www.gov.cn/docs/rule2.txt"
            ),
        }
    )
    service = SourceService(settings, allowlist=allowlist, transport=transport)
    jobs = [service.import_url(c.url, c.metadata_dict()) for c in candidates]
    assert jobs[0].status == "parsed"
    assert jobs[1].status == "failed" and jobs[1].error_stage == "download"
    manifest = json.loads(settings.imports_manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["sources"]) == 1
    assert len(manifest["jobs"]) == 2
    assert len(service.list_jobs()) == 2
