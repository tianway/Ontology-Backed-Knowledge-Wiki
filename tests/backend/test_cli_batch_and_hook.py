"""CLI batch import, discovery/download retry and Git hook integration tests.

The discovery chat client and HTTP transport used here are explicitly
simulated offline test doubles: they exercise allowlist enforcement, download,
import, compile, commit and sync plumbing without network access or inventing
legal material (the source text is a synthetic test fixture).
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from okw_backend_test_helpers import init_git_repo, make_settings, run_git
from integration_helpers import (
    SOURCE2_TEXT,
    SOURCE_TEXT,
    edit_concept_claim,
    prepare_synced_repo,
    source_id_for,
    write_catalog,
)
from backend import cli as backend_cli
from backend import sources as sources_module
from backend.backend import LocalBackend
from backend.sources import HttpResponse
from backend.sync import (
    HOOK_MARKER,
    SyncManager,
    active_index_metadata,
    install_git_hook,
)


def _repo_env(root: Path, **extra: str) -> dict[str, str]:
    env = {
        "OKW_REPO_ROOT": str(root),
        "OKW_DATA_DIR": "data",
        "OKW_AUTO_COMMIT": "true",
        "OKW_AUTO_SYNC": "true",
        "OKW_EMBEDDING_PROVIDER": "local_hash",
        "OKW_OCR_ENABLED": "false",
        "OKW_GIT_MAIN_BRANCH": "main",
        "OKW_LLM_PROVIDER": "openai_compatible",
        "OKW_LLM_BASE_URL": "http://127.0.0.1:9/v1",
        "OKW_LLM_MODEL": "simulated-discovery-model",
    }
    env.update(extra)
    return env


def _commit_base_runtime(root: Path) -> None:
    """Write committed allowlist + catalog for the primary fixture source."""
    init_git_repo(root)
    allowlist = root / "config" / "source_allowlist.yaml"
    allowlist.parent.mkdir(parents=True, exist_ok=True)
    allowlist.write_text(
        "schema_version: 1\n"
        "domains:\n"
        "  - domain: www.gov.cn\n"
        "    jurisdiction: national\n"
        "    name: Simulated Official Site\n",
        encoding="utf-8",
    )
    write_catalog(root, source_id_for(SOURCE_TEXT))
    run_git(
        root,
        "add",
        ".gitignore",
        "config/source_allowlist.yaml",
        "data/catalog/entities.yaml",
    )
    run_git(root, "commit", "-m", "base fixture catalog and allowlist")


def _run_cli(capsys, args: list[str], env: dict[str, str]):
    code = backend_cli.main(args, env=env)
    captured = capsys.readouterr()
    payload = None
    if captured.out.strip():
        payload = json.loads(captured.out)
    error = None
    if captured.err.strip():
        try:
            error = json.loads(captured.err)
        except json.JSONDecodeError:
            error = {"raw": captured.err}
    return code, payload, error


def _extract_hook_json(output: str) -> dict:
    """Extract the sync JSON envelope printed by the Git hook, if present."""
    decoder = json.JSONDecoder()
    position = 0
    while True:
        start = output.find("{", position)
        if start < 0:
            raise AssertionError(f"No JSON hook output found in:\n{output}")
        try:
            obj, _ = decoder.raw_decode(output, start)
        except json.JSONDecodeError:
            position = start + 1
            continue
        if isinstance(obj, dict) and "sync" in obj:
            return obj
        position = start + 1


def test_cli_discover_download_compile_and_retry_batch(tmp_path, monkeypatch, capsys):
    root = tmp_path / "repo"
    root.mkdir()
    _commit_base_runtime(root)
    env = _repo_env(root)

    source_url = "https://www.gov.cn/regs/test-regulation.txt"
    retry_url = "https://www.gov.cn/regs/retry-regulation.txt"
    retry_body = {"value": SOURCE2_TEXT}

    class SimulatedChatClient:
        """Offline deterministic discovery double (not a real model)."""

        calls: list[list[dict[str, str]]] = []

        def __init__(self, settings):
            self.settings = settings

        @property
        def info(self):
            return {
                "provider": "simulated",
                "model": "simulated-discovery-double",
                "base_url": "simulated://discovery",
            }

        def chat(self, messages, *, json_mode: bool = True):
            SimulatedChatClient.calls.append(messages)
            return json.dumps(
                {
                    "candidates": [
                        {
                            "title": "Test Administrative Procedure Regulation",
                            "url": source_url,
                            "issuing_authority": "Test Authority",
                            "publication_date": "2025-01-01",
                            "validity_status": "effective",
                            "jurisdiction": "national",
                            "document_type": "regulation",
                            "rationale": "synthetic fixture candidate",
                        },
                        {
                            "title": "Disallowed candidate",
                            "url": "https://not-official.example.com/fake.txt",
                            "jurisdiction": "national",
                        },
                        {
                            "title": "Duplicate candidate",
                            "url": source_url,
                            "jurisdiction": "national",
                        },
                    ]
                },
                ensure_ascii=False,
            )

    class SimulatedTransport:
        """Offline HTTP transport double; returns fixture bytes, never network."""

        def __init__(self):
            self.calls: list[str] = []
            self.fail_retry = True

        def request(self, url, *, timeout, headers, max_bytes):
            self.calls.append(url)
            if url == retry_url and self.fail_retry:
                return HttpResponse(status=500, headers={}, body=b"", url=url)
            if url == source_url:
                return HttpResponse(
                    status=200,
                    headers={"content-type": "text/plain"},
                    body=SOURCE_TEXT,
                    url=url,
                )
            if url == retry_url:
                return HttpResponse(
                    status=200,
                    headers={"content-type": "text/plain"},
                    body=retry_body["value"],
                    url=url,
                )
            return HttpResponse(status=404, headers={}, body=b"not found", url=url)

    transport = SimulatedTransport()
    monkeypatch.setattr(sources_module, "OpenAICompatibleChatClient", SimulatedChatClient)
    monkeypatch.setattr(sources_module, "UrllibTransport", lambda: transport)

    candidates_file = tmp_path / "candidates.json"
    code, payload, error = _run_cli(
        capsys,
        [
            "discover",
            "--repo-root",
            str(root),
            "--topic",
            "licensing procedure regulation",
            "--max-candidates",
            "3",
            "--output",
            str(candidates_file),
        ],
        env,
    )
    assert code == 0, (payload, error)
    assert SimulatedChatClient.calls
    assert "Allowed official domains" in SimulatedChatClient.calls[0][1]["content"]
    assert transport.calls == []  # discovery alone fetched nothing
    discovery = payload["discovery"]
    assert [c["url"] for c in discovery["candidates"]] == [source_url]
    reasons = [r["reason"] for r in discovery["rejected"]]
    assert any("allowlist" in r.lower() for r in reasons)
    assert any("duplicate" in r.lower() for r in reasons)
    saved = json.loads(candidates_file.read_text(encoding="utf-8"))
    assert saved["candidates"][0]["url"] == source_url

    # Batch download candidates -> import -> compile -> targeted commit -> sync.
    code, payload, error = _run_cli(
        capsys,
        [
            "download",
            "--repo-root",
            str(root),
            "--candidates",
            str(candidates_file),
            "--compile",
        ],
        env,
    )
    assert code == 0, (payload, error)
    assert payload["failed"] == 0
    job = payload["jobs"][0]
    assert job["status"] == "indexed"
    assert job["index_status"] == "succeeded"
    assert transport.calls == [source_url]
    head1 = run_git(root, "rev-parse", "HEAD").strip()
    settings = make_settings(root, embedding_provider="local_hash", ocr_enabled=False)
    active1 = active_index_metadata(settings)
    assert active1["wiki_revision"] == head1
    # Downloaded source snapshot and compiled Wiki pages are committed.
    tracked = run_git(root, "ls-files").splitlines()
    assert any(p.startswith("data/sources/") for p in tracked)
    assert any(p.startswith("data/wiki/") for p in tracked)
    backend = LocalBackend(settings)
    hits = backend.search_wiki_pages("Licensing Application", top_k=3)
    assert hits
    backend.close()

    # Simulated download failure is recorded visibly; retry after transport
    # recovery downloads, compiles, commits and publishes the new source.
    code, payload, error = _run_cli(
        capsys,
        ["download", "--repo-root", str(root), "--compile", retry_url],
        env,
    )
    assert code == 1
    failed_job = payload["jobs"][0]
    assert failed_job["status"] == "failed"
    assert failed_job["error_stage"] == "download"
    assert "HTTP 500" in failed_job["error"]
    failed_job_id = failed_job["job_id"]
    pointer_after_failure = settings.active_pointer_path.read_bytes()

    transport.fail_retry = False
    retry_body["value"] = SOURCE2_TEXT
    code, payload, error = _run_cli(
        capsys,
        ["import-retry", "--repo-root", str(root), failed_job_id, "--compile"],
        env,
    )
    assert code == 0, (payload, error)
    assert payload["failed"] == 0
    retried = payload["items"][0]
    assert retried["job_id"] == failed_job_id
    assert retried["status"] == "indexed"
    assert retried["index_status"] == "succeeded"
    assert retried["attempts"] >= 2
    assert pointer_after_failure != settings.active_pointer_path.read_bytes()
    head2 = run_git(root, "rev-parse", "HEAD").strip()
    active2 = active_index_metadata(settings)
    assert active2["wiki_revision"] == head2
    assert active2["wiki_revision"] != head1
    assert retry_url in transport.calls


def test_cli_import_file_dir_status_validate_doctor_rebuild(tmp_path, capsys):
    root = tmp_path / "repo"
    root.mkdir()
    _commit_base_runtime(root)
    env = _repo_env(root)

    external = tmp_path / "external"
    external.mkdir()
    source_file = external / "manual-regulation.txt"
    source_file.write_bytes(SOURCE_TEXT)

    code, payload, error = _run_cli(
        capsys,
        [
            "import-file",
            str(source_file),
            "--repo-root",
            str(root),
            "--title",
            "Test Administrative Procedure Regulation",
            "--validity-status",
            "effective",
            "--jurisdiction",
            "national",
            "--compile",
        ],
        env,
    )
    assert code == 0, (payload, error)
    job = payload["job"]
    assert job["status"] == "indexed"
    assert job["index_status"] == "succeeded"
    head1 = run_git(root, "rev-parse", "HEAD").strip()
    settings = make_settings(root, embedding_provider="local_hash", ocr_enabled=False)
    assert active_index_metadata(settings)["wiki_revision"] == head1

    code, payload, error = _run_cli(
        capsys, ["status", "--repo-root", str(root)], env
    )
    assert code == 0, (payload, error)
    assert payload["sync"]["status"] == "succeeded"
    assert payload["active_index"]["wiki_revision"] == head1

    code, payload, error = _run_cli(
        capsys, ["validate", "--repo-root", str(root)], env
    )
    assert code == 0, (payload, error)
    assert payload["ok"] is True

    # import-dir batch imports/compiles/commits/syncs a second fixture source.
    batch_dir = tmp_path / "batch"
    batch_dir.mkdir()
    (batch_dir / "second-regulation.txt").write_bytes(SOURCE2_TEXT)
    code, payload, error = _run_cli(
        capsys,
        [
            "import-dir",
            str(batch_dir),
            "--repo-root",
            str(root),
            "--compile",
        ],
        env,
    )
    assert code == 0, (payload, error)
    assert payload["file_count"] == 1
    assert payload["failed"] == 0
    assert payload["jobs"][0]["status"] == "indexed", payload
    head2 = run_git(root, "rev-parse", "HEAD").strip()
    assert head2 != head1
    assert active_index_metadata(settings)["wiki_revision"] == head2

    code, payload, error = _run_cli(
        capsys, ["imports", "--repo-root", str(root)], env
    )
    assert code == 0, (payload, error)
    assert len(payload["items"]) >= 2

    code, payload, error = _run_cli(
        capsys, ["doctor", "--repo-root", str(root)], env
    )
    assert code == 0, (payload, error)
    assert payload["ok"] is True
    assert payload["checks"]["git_repository"]["ok"] is True
    assert payload["checks"]["main_branch"]["detail"] == "main"

    # Standalone compile leaves summary artifacts for human review; it must
    # not be auto-committed by a later import pipeline (covered by safety rules).
    code, payload, error = _run_cli(
        capsys, ["compile", "--repo-root", str(root), "--force"], env
    )
    assert code == 0, (payload, error)
    assert payload["ok"] is True

    # Explicit CLI rebuild and incremental sync from the merged main revision.
    code, payload, error = _run_cli(
        capsys, ["rebuild", "--repo-root", str(root), "--revision", head2], env
    )
    assert code == 0, (payload, error)
    assert payload["sync"]["status"] == "succeeded"
    assert payload["sync"]["mode"] == "rebuild"
    assert payload["active_index"]["wiki_revision"] == head2

    code, payload, error = _run_cli(
        capsys, ["sync", "--repo-root", str(root), "--revision", head2], env
    )
    assert code == 0, (payload, error)
    assert payload["sync"]["status"] == "succeeded"
    assert payload["active_index"]["wiki_revision"] == head2


def test_cli_serve_builds_app_and_passes_host_port(tmp_path, monkeypatch, capsys):
    root = tmp_path / "repo"
    root.mkdir()
    _commit_base_runtime(root)
    env = _repo_env(root)
    calls = {}

    def fake_run(app_obj, **kwargs):
        calls["app"] = app_obj
        calls["kwargs"] = kwargs

    import uvicorn

    monkeypatch.setattr(uvicorn, "run", fake_run)
    code, payload, error = _run_cli(
        capsys,
        [
            "serve",
            "--repo-root",
            str(root),
            "--host",
            "127.0.0.1",
            "--port",
            "8123",
        ],
        env,
    )
    assert code == 0, (payload, error)
    assert payload["service"] == "backend.api"
    assert calls["kwargs"]["host"] == "127.0.0.1"
    assert calls["kwargs"]["port"] == 8123
    assert calls["app"].title == "Ontology-Backed Knowledge Wiki Backend"


def test_cli_hook_install_and_execute_after_merge(tmp_path, capsys):
    root = tmp_path / "repo"
    root.mkdir()
    env_data = prepare_synced_repo(root)
    env = _repo_env(root)
    settings = env_data["settings"]
    manager: SyncManager = env_data["manager"]
    initial_sha = env_data["commit"]

    hook_path = root / ".git" / "hooks" / "post-merge"
    hook_path.parent.mkdir(parents=True, exist_ok=True)
    hook_path.write_text("#!/bin/sh\necho custom-hook\n", encoding="utf-8")

    # Existing non-OKW hook is not overwritten without --force.
    code, payload, error = _run_cli(
        capsys, ["hook-install", "--repo-root", str(root)], env
    )
    assert code == 1
    assert error["error_code"] == "CONFIGURATION_ERROR"
    assert "custom-hook" in hook_path.read_text(encoding="utf-8")

    code, payload, error = _run_cli(
        capsys,
        ["hook-install", "--repo-root", str(root), "--force"],
        env,
    )
    assert code == 0, (payload, error)
    assert Path(payload["installed"]) == hook_path
    script = hook_path.read_text(encoding="utf-8")
    assert HOOK_MARKER in script
    assert "backend.cli sync --revision HEAD" in script
    assert "--main-branch" not in script

    # Merge an edited Wiki claim into main.  Git itself must invoke the
    # installed post-merge hook automatically (no manual shell invocation, so
    # this also works on Windows hosts where bare `sh` is not on PATH).
    run_git(root, "checkout", "-b", "feature/hook-edit")
    edit_concept_claim(root)
    run_git(root, "add", "data/wiki/concepts/licensing-application.md")
    run_git(root, "commit", "-m", "hook claim edit")
    run_git(root, "checkout", "main")

    clean_env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("OKW_", "QA_", "LLM_", "OPENAI_", "EMBEDDING_", "GIT_"))
    }
    merge = subprocess.run(
        ["git", "merge", "--no-ff", "feature/hook-edit", "-m", "merge hook edit"],
        cwd=str(root),
        env=clean_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )
    hook_log = f"{merge.stdout}\n{merge.stderr}"
    assert merge.returncode == 0, hook_log
    merged_sha = run_git(root, "rev-parse", "HEAD").strip()

    # Git captures the hook's JSON sync envelope; persist that hook log next
    # to the test artifacts and verify it matches the recorded sync state.
    hook_log_path = tmp_path / "hook-merge.log"
    hook_log_path.write_text(hook_log, encoding="utf-8")
    result = _extract_hook_json(hook_log)
    assert result["sync"]["status"] == "succeeded"
    assert result["sync"]["target_revision"] == merged_sha
    assert result["active_index"]["wiki_revision"] == merged_sha
    status = manager.status()
    assert status["sync"]["run_id"] == result["sync"]["run_id"]
    assert status["sync"]["status"] == "succeeded"
    assert status["sync"]["target_revision"] == merged_sha
    assert active_index_metadata(settings)["wiki_revision"] == merged_sha

    backend = LocalBackend(settings)
    pages = backend.search_wiki_pages("Licensing Application", top_k=3)
    concept = next(
        p for p in pages if p["page_id"] == "concepts/licensing-application"
    )
    assert "30 working days" in concept["claims"][0]["text"]
    backend.close()
