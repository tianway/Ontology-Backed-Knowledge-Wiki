from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

from backend.compiler import compile_wiki
from backend.sources import SourceService
from okw_backend_test_helpers import make_scanned_pdf, make_settings

ROOT = Path(__file__).resolve().parents[2]

_CHILD_SCRIPT = r"""
import sys
import time
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from backend.config import Settings
from backend.sources import SourceService

root = Path(sys.argv[2])
index = int(sys.argv[3])
settings = Settings(
    _env_file=None,
    repo_root=root,
    data_dir=Path("data"),
    llm_base_url=None,
    llm_model=None,
    llm_api_key=None,
    embedding_provider="local_hash",
    auto_commit=False,
    auto_sync=False,
    ocr_enabled=True,
)
(root / f"ready-{index}").write_text("ready", encoding="utf-8")
deadline = time.monotonic() + 20
while not (root / "go").exists():
    if time.monotonic() > deadline:
        raise SystemExit("timed out waiting for start barrier")
    time.sleep(0.005)
job = SourceService(settings).import_upload(
    f"process-{index}.txt",
    f"Process Regulation {index}\n\nArticle 1 Process rule {index} applies.".encode("utf-8"),
    metadata={"title": f"Process Regulation {index}", "jurisdiction": "national"},
)
if job.parse_status != "ok" or job.status != "parsed":
    raise SystemExit(f"unexpected job status: {job}")
print(job.source_id)
"""


def test_six_threads_with_independent_source_services_import_distinct_files(workspace: Path):
    settings = make_settings(workspace, auto_commit=False, auto_sync=False)
    barrier = threading.Barrier(6)
    results: list[tuple[int, str, str]] = []
    errors: list[BaseException] = []
    lock = threading.Lock()

    def worker(index: int) -> None:
        try:
            barrier.wait(timeout=10)
            data = (
                f"Concurrent Regulation {index}\n\n"
                f"Article 1 Concurrent rule {index} applies to synthetic tests.\n"
            ).encode("utf-8")
            job = SourceService(settings).import_upload(
                f"concurrent-{index}.txt",
                data,
                metadata={"title": f"Concurrent Regulation {index}", "jurisdiction": "national"},
            )
            with lock:
                results.append((index, job.source_id or "", job.status))
        except BaseException as exc:  # pragma: no cover - asserted below
            with lock:
                errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not errors, errors
    assert len(results) == 6
    assert all(status == "parsed" for _, _, status in results)
    source_ids = {source_id for _, source_id, _ in results}
    assert len(source_ids) == 6
    manifest = json.loads(settings.imports_manifest_path.read_text(encoding="utf-8"))
    assert set(manifest["sources"]) == source_ids
    assert len(manifest["sources"]) == 6
    assert len(manifest["jobs"]) == 6
    for source_id in source_ids:
        assert (settings.sources_path / source_id / "meta.json").exists()
        assert (settings.sources_path / source_id / "original.txt").exists()


def test_six_processes_with_independent_source_services_share_manifest(workspace: Path):
    settings = make_settings(workspace, auto_commit=False, auto_sync=False)
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", _CHILD_SCRIPT, str(ROOT / "src"), str(workspace), str(i)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for i in range(6)
    ]
    deadline = time.monotonic() + 30
    while True:
        ready = [workspace / f"ready-{i}" for i in range(6)]
        if all(p.exists() for p in ready):
            break
        if time.monotonic() > deadline or all(p.poll() is not None for p in procs):
            break
        time.sleep(0.01)
    (workspace / "go").write_text("go", encoding="utf-8")
    outputs: list[tuple[int, str, str]] = []
    for proc in procs:
        out, err = proc.communicate(timeout=60)
        outputs.append((proc.returncode, out.strip(), err.strip()))
    assert all(code == 0 for code, _, _ in outputs), outputs
    assert len({out for _, out, _ in outputs if out}) == 6, outputs
    manifest = json.loads(settings.imports_manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["sources"]) == 6
    assert len(manifest["jobs"]) == 6


def test_concurrent_same_sha_uploads_create_single_source(workspace: Path):
    settings = make_settings(workspace, auto_commit=False, auto_sync=False)
    data = b"Duplicate Regulation\n\nArticle 1 Same bytes are uploaded concurrently.\n"
    barrier = threading.Barrier(4)
    jobs = []
    errors: list[BaseException] = []
    lock = threading.Lock()

    def worker(index: int) -> None:
        try:
            barrier.wait(timeout=10)
            job = SourceService(settings).import_upload(
                f"same-{index}.txt",
                data,
                metadata={"title": "Duplicate Regulation", "jurisdiction": "national"},
            )
            with lock:
                jobs.append(job)
        except BaseException as exc:  # pragma: no cover
            with lock:
                errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not errors, errors
    assert len(jobs) == 4
    assert len({job.source_id for job in jobs}) == 1
    assert sum(1 for job in jobs if not job.duplicate) == 1
    assert sum(1 for job in jobs if job.duplicate) == 3
    manifest = json.loads(settings.imports_manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["sources"]) == 1
    assert len(manifest["jobs"]) == 4


def test_duplicate_upload_does_not_report_indexed_only_because_wiki_exists(workspace: Path):
    settings = make_settings(workspace)
    data = (
        "Duplicate Wiki Regulation\n\n"
        "Article 1 Applicants must submit a form.\n"
        "Article 2 The authority decides within 5 days.\n"
    ).encode("utf-8")
    service = SourceService(settings)
    job = service.import_upload(
        "duplicate.txt",
        data,
        metadata={"title": "Duplicate Wiki Regulation", "jurisdiction": "national"},
    )
    assert job.source_id and job.status == "parsed"
    compile_wiki(settings, force=True)
    wiki_source_page = settings.wiki_path / "sources" / f"{job.source_id}.md"
    assert wiki_source_page.exists()

    duplicate = SourceService(settings).import_upload(
        "duplicate-copy.txt",
        data,
        metadata={"title": "Duplicate Wiki Regulation", "jurisdiction": "national"},
    )
    assert duplicate.duplicate is True
    assert duplicate.source_id == job.source_id
    assert duplicate.wiki_page is not None
    assert duplicate.status == "parsed"
    assert duplicate.index_status == "pending"
    manifest = json.loads(settings.imports_manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["sources"]) == 1
    assert len(manifest["jobs"]) == 2


def test_concurrent_retries_of_failed_job_are_consistent(workspace: Path):
    scanned = make_scanned_pdf(workspace / "docs" / "scanned.pdf")
    failed_job = SourceService(make_settings(workspace, ocr_enabled=False)).import_local_file(
        scanned, {"title": "Scanned Retry Regulation"}
    )
    assert failed_job.status == "failed" and failed_job.parse_status == "failed"
    assert failed_job.job_id and failed_job.source_id

    good_settings = make_settings(workspace, ocr_enabled=True)
    barrier = threading.Barrier(2)
    results = []
    errors: list[BaseException] = []
    lock = threading.Lock()

    def retry() -> None:
        try:
            barrier.wait(timeout=10)
            job = SourceService(good_settings).retry_job(failed_job.job_id)
            with lock:
                results.append(job)
        except BaseException as exc:  # pragma: no cover
            with lock:
                errors.append(exc)

    threads = [threading.Thread(target=retry) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert not errors, errors
    assert len(results) == 2
    assert all(job.job_id == failed_job.job_id for job in results)
    assert all(job.status == "parsed" and job.parse_status == "ok" for job in results)
    assert all(job.attempts == 2 for job in results)
    manifest = json.loads(good_settings.imports_manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["sources"]) == 1
    assert len(manifest["jobs"]) == 1
    assert manifest["jobs"][0]["job_id"] == failed_job.job_id
    assert manifest["jobs"][0]["attempts"] == 2
    assert manifest["sources"][failed_job.source_id]["parse_status"] == "ok"
