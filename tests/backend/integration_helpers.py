"""Helpers for the new real-storage backend integration tests.

The LLM client here is an explicit, deterministic *offline test double*: it
echoes retrieved evidence text and cites the supplied evidence IDs.  It is not
a real model and is only used to exercise retrieval/payload plumbing offline.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml

from okw_backend_test_helpers import init_git_repo, make_settings, run_git
from backend.compiler import WikiCompiler
from backend.ids import sha256_bytes, stable_source_id
from backend.sources import SourceService
from backend.sync import SyncManager

SOURCE_TEXT = (
    "Test Administrative Procedure Regulation\n\n"
    "Article 1 This regulation applies to fictional test procedures.\n\n"
    "Article 2 Applicants shall submit Form A within 15 working days.\n\n"
    "Article 3 The competent authority shall decide within 20 working days.\n"
).encode("utf-8")

SOURCE2_TEXT = (
    "Second Test Procedure Regulation\n\n"
    "Article 1 This regulation applies to fictional second procedures.\n\n"
    "Article 2 Applicants shall pay a fee of 100 yuan.\n"
).encode("utf-8")


def source_id_for(data: bytes) -> str:
    return stable_source_id(sha256_bytes(data))


def write_catalog(root: Path, source_id: str, source2_id: str | None = None) -> Path:
    refs = [{"source_id": source_id, "provision_number": "Article 2"}]
    if source2_id:
        refs.append({"source_id": source2_id, "provision_number": "Article 1"})
    catalog = {
        "concepts": [
            {
                "title": "Licensing Application",
                "summary": "Requirements for submitting a licensing application.",
                "jurisdiction": "national",
                "aliases": ["License Request"],
                "provision_refs": refs,
                "related_procedures": ["Licensing Procedure"],
            }
        ],
        "procedures": [
            {
                "title": "Licensing Procedure",
                "summary": "Steps to obtain a licence.",
                "steps": ["Submit Form A", "Wait for the authority decision"],
                "requirements": ["Complete Form A"],
                "related_concepts": ["Licensing Application"],
                "provision_refs": refs,
            }
        ],
        "scenarios": [],
    }
    path = root / "data" / "catalog" / "entities.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(catalog, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def init_repo_with_catalog(
    workspace: Path,
    *,
    source_text: bytes = SOURCE_TEXT,
    source2_text: bytes | None = None,
) -> tuple[Path, str]:
    init_git_repo(workspace)
    sid = source_id_for(source_text)
    sid2 = source_id_for(source2_text) if source2_text else None
    write_catalog(workspace, sid, sid2)
    run_git(workspace, "add", ".gitignore", "data/catalog/entities.yaml")
    run_git(workspace, "commit", "-m", "base catalog")
    return workspace, sid


def git_commit_all(root: Path, message: str) -> str:
    run_git(root, "add", "data")
    # Avoid committing ignored index/sync directories; data/indexes & data/sync
    # are in .gitignore from the conftest helper.
    status = run_git(root, "status", "--porcelain")
    if status.strip():
        run_git(root, "commit", "-m", message)
    return run_git(root, "rev-parse", "HEAD").strip()


def prepare_synced_repo(
    workspace: Path,
    source_text: bytes = SOURCE_TEXT,
    *,
    source2_text: bytes | None = None,
    settings_overrides: dict[str, Any] | None = None,
    commit_message: str = "initial import",
) -> dict[str, Any]:
    """Import/compile/commit/sync one source in a fresh temp Git repo."""
    init_git_repo(workspace)
    sid = source_id_for(source_text)
    sid2 = source_id_for(source2_text) if source2_text else None
    write_catalog(workspace, sid, sid2)
    overrides = {
        "auto_commit": False,
        "auto_sync": False,
        "embedding_provider": "local_hash",
    }
    if settings_overrides:
        overrides.update(settings_overrides)
    settings = make_settings(workspace, **overrides)
    service = SourceService(settings)
    job = service.import_upload(
        "reg.txt",
        source_text,
        {
            "title": "Test Administrative Procedure Regulation",
            "validity_status": "effective",
            "jurisdiction": "national",
        },
    )
    compile_result = WikiCompiler(settings).compile()
    sha = git_commit_all(workspace, commit_message)
    manager = SyncManager(settings)
    sync_result = manager.sync(revision=sha)
    return {
        "root": workspace,
        "settings": settings,
        "source_id": sid,
        "job": job,
        "compile": compile_result,
        "commit": sha,
        "sync": sync_result,
        "manager": manager,
    }


def edit_concept_claim(
    root: Path,
    *,
    old_text: str = "Article 2 Applicants shall submit Form A within 15 working days.",
    new_text: str = "Applicants must submit Form A within 30 working days under this claim.",
) -> Path:
    """Edit only the claim statement (frontmatter text + body bullet), preserving evidence excerpt."""
    page = root / "data" / "wiki" / "concepts" / "licensing-application.md"
    text = page.read_text(encoding="utf-8")
    target = f"  text: {old_text}\n"
    if target not in text:
        raise AssertionError(f"claim text {old_text!r} not found in concept page")
    text = text.replace(target, f"  text: {new_text}\n", 1)
    # Update the human-readable claim bullet in the generated claims block too.
    text, count = re.subn(
        rf"(-\s+`clm_[0-9a-f]+`\s+){re.escape(old_text)}",
        rf"\g<1>{new_text}",
        text,
        count=1,
    )
    page.write_text(text, encoding="utf-8")
    return page


class ScriptedLLM:
    """Deterministic offline test double for the QA generation client.

    It never invents legal facts: it echoes the first retrieved evidence claim
    text/excerpt (preferring a compiled Wiki claim when present) and cites only
    evidence IDs that the prompt supplied.
    """

    def __init__(self) -> None:
        self.calls: list[list[dict[str, str]]] = []

    @property
    def info(self) -> dict[str, Any]:
        return {
            "provider": "simulated",
            "model": "scripted-offline-test-double",
            "temperature": 0.0,
        }

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = True,
    ) -> Any:
        from qa.llm import GenerationResult

        self.calls.append(messages)
        user = messages[-1]["content"] if messages else ""
        ev_ids = re.findall(r"^\[(E\d+)\]$", user, flags=re.MULTILINE)
        compiled_claims = re.findall(r"^  compiled wiki claim: (.*)$", user, flags=re.MULTILINE)
        excerpts = re.findall(r"^  excerpt: (.*)$", user, flags=re.MULTILINE)
        if ev_ids:
            chosen_text = (
                compiled_claims[0].strip()
                if compiled_claims
                else (excerpts[0].strip() if excerpts else "Retrieved evidence available.")
            )
            payload = {
                "summary": f"Offline simulated answer from retrieved evidence: {chosen_text}",
                "claims": [
                    {
                        "text": chosen_text,
                        "kind": "finding",
                        "section": "general",
                        "evidence_ids": [ev_ids[0]],
                        "requires_verification": False,
                    }
                ],
                "uncertainty": {
                    "conflict": False,
                    "unknown_validity": False,
                    "insufficient_evidence": False,
                    "notes": [],
                },
            }
        else:
            payload = {
                "summary": "No evidence was supplied.",
                "claims": [],
                "uncertainty": {
                    "conflict": False,
                    "unknown_validity": False,
                    "insufficient_evidence": True,
                    "notes": [],
                },
            }
        return GenerationResult(
            text=json.dumps(payload, ensure_ascii=False),
            provider="simulated",
            model="scripted-offline-test-double",
            usage={"prompt_tokens": len(user) // 4, "completion_tokens": 20},
            finish_reason="stop",
            latency_ms=1.0,
        )

    def approaches(self) -> list[str]:
        result = []
        for messages in self.calls:
            user = messages[-1]["content"] if messages else ""
            match = re.search(r"^Approach: (.*)$", user, flags=re.MULTILINE)
            result.append(match.group(1) if match else "")
        return result
