from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from okw_backend_test_helpers import make_settings, write_txt
from backend.compiler import WikiCompiler, compile_wiki, load_catalog
from backend.errors import CompileFailure, WikiValidationError
from backend.sources import SourceService, SourceStore
from backend.wiki import load_wiki_pages, parse_markdown_text, validate_wiki

SOURCE_A_TEXT = (
    "National Administrative Licensing Measures\n\n"
    "Article 1 Applicants shall submit Form A to the competent authority.\n\n"
    "Article 2 The competent authority shall decide within 20 working days.\n"
)

SOURCE_B_TEXT = (
    "# Shaanxi Licensing Rules\n\n"
    "## Article 1 Submission\n\n"
    "Applicants shall submit Form B to the provincial authority.\n\n"
    "## Article 2 Decision\n\n"
    "The provincial authority shall decide within 10 working days.\n"
)


def _import_two_sources(settings, workspace: Path):
    service = SourceService(settings)
    path_a = write_txt(workspace / "incoming" / "national.txt", SOURCE_A_TEXT)
    job_a = service.import_local_file(
        path_a,
        {
            "title": "National Administrative Licensing Measures",
            "issuing_authority": "National Authority",
            "publication_date": "2025-01-10",
            "effective_from": "2025-03-01",
            "validity_status": "effective",
            "jurisdiction": "national",
            "document_type": "regulation",
            "concepts": [
                {
                    "title": "Licensing Application",
                    "provision_number": "Article 1",
                    "aliases": ["Application"],
                }
            ],
            "procedures": [
                {
                    "title": "Licensing Procedure",
                    "provision_numbers": ["Article 1", "Article 2"],
                    "steps": ["Submit Form A"],
                }
            ],
        },
    )
    path_b = workspace / "incoming" / "shaanxi.md"
    path_b.write_text(SOURCE_B_TEXT, encoding="utf-8")
    job_b = service.import_local_file(
        path_b,
        {
            "title": "Shaanxi Licensing Rules",
            "issuing_authority": "Shaanxi Provincial Authority",
            "publication_date": "2025-02-15",
            "effective_from": "2025-04-01",
            "validity_status": "effective",
            "jurisdiction": "shaanxi",
            "document_type": "regulation",
        },
    )
    assert job_a.status == "parsed" and job_a.source_id
    assert job_b.status == "parsed" and job_b.source_id
    return job_a.source_id, job_b.source_id


def _write_catalog(settings, source_a: str, source_b: str) -> Path:
    settings.catalog_path.parent.mkdir(parents=True, exist_ok=True)
    catalog = {
        "concepts": [
            {
                "title": "Licensing Application",
                "summary": "Requirements for submitting a licensing application.",
                "jurisdiction": "both",
                "aliases": ["License Request"],
                "provision_refs": [
                    {"source_id": source_a, "provision_number": "Article 1"},
                    {"source_id": source_b, "provision_number": "Article 1"},
                ],
                "related_procedures": ["Licensing Procedure"],
                "conflict_topics": [
                    {
                        "key": "application-form",
                        "topic": "Which application form is required",
                        "provision_refs": [
                            {"source_id": source_a, "provision_number": "Article 1"},
                            {"source_id": source_b, "provision_number": "Article 1"},
                        ],
                    }
                ],
                "tags": ["licensing"],
            }
        ],
        "procedures": [
            {
                "title": "Licensing Procedure",
                "summary": "Steps to obtain a licence.",
                "steps": ["Submit the required application form", "Wait for the decision"],
                "requirements": ["Complete application form"],
                "related_concepts": ["Licensing Application"],
                "provision_refs": [
                    {"source_id": source_a, "provision_number": "Article 2"},
                    {"source_id": source_b, "provision_number": "Article 2"},
                ],
            }
        ],
        "scenarios": [
            {
                "title": "Fictional Licence Scenario",
                "description": "A fictional applicant applies for a licence in Shaanxi.",
                "facts": ["The applicant operates in Shaanxi."],
                "concept_titles": ["Licensing Application"],
                "procedure_titles": ["Licensing Procedure"],
                "provision_refs": [{"source_id": source_a, "provision_number": "Article 1"}],
            }
        ],
    }
    settings.catalog_path.write_text(yaml.safe_dump(catalog, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return settings.catalog_path


def test_compile_source_pages_validate_and_incremental(settings, workspace):
    source_a, source_b = _import_two_sources(settings, workspace)
    compiler = WikiCompiler(settings)

    first = compiler.compile()
    assert first.added, "first compile should add pages"
    assert first.updated == [] and first.removed == []
    assert {f"sources/{source_a}.md", f"sources/{source_b}.md"} <= set(first.added)
    # Metadata concepts/procedures were merged into cross-source pages.
    assert "concepts/licensing-application.md" in first.added
    assert "procedures/licensing-procedure.md" in first.added

    source_page = parse_markdown_text(
        (settings.wiki_path / f"sources/{source_a}.md").read_text(encoding="utf-8")
    )
    fm = source_page.frontmatter
    assert fm["type"] == "source"
    assert fm["id"] == source_a
    assert fm["jurisdiction"] == "national"
    assert fm["validity_status"] == "effective"
    assert len(fm["provisions"]) == 2
    assert len(fm["claims"]) == 2
    assert all(c["id"].startswith("clm_") for c in fm["claims"])
    assert all(c["evidence"][0]["location"] for c in fm["claims"])
    assert "Licensing Application" in fm["concepts"]
    assert "Licensing Procedure" in fm["procedures"]
    # Generated blocks are present and notes section is outside them.
    assert "<!-- okw:generated:start:provisions -->" in source_page.body
    assert "## Notes" in source_page.body

    # The compiled wiki passes full validation on disk.
    validation = validate_wiki(settings.wiki_path, sources_manifest=SourceStore(settings).load_manifest())
    validation.raise_if_invalid()

    # Summary written in both formats.
    summary_md = (settings.manifests_path / "compile_summary.md").read_text(encoding="utf-8")
    assert "Added pages" in summary_md
    assert f"sources/{source_a}.md" in summary_md
    assert (settings.manifests_path / "compile_summary.json").exists()

    # Recompile with no changes: nothing rewritten.
    before = {p: p.read_bytes() for p in settings.wiki_path.rglob("*.md")}
    second = compiler.compile()
    assert second.added == [] and second.updated == [] and second.removed == []
    assert set(second.unchanged) == set(first.added)
    after = {p: p.read_bytes() for p in settings.wiki_path.rglob("*.md")}
    assert before == after


def test_compile_catalog_cross_source_conflicts_and_scenarios(settings, workspace):
    source_a, source_b = _import_two_sources(settings, workspace)
    _write_catalog(settings, source_a, source_b)
    compiler = WikiCompiler(settings)
    result = compiler.compile()
    assert "concepts/licensing-application.md" in result.added
    assert "procedures/licensing-procedure.md" in result.added
    assert "scenarios/fictional-licence-scenario.md" in result.added

    concept = parse_markdown_text(
        (settings.wiki_path / "concepts/licensing-application.md").read_text(encoding="utf-8")
    )
    cfm = concept.frontmatter
    assert cfm["type"] == "concept"
    assert cfm["id"].startswith("concept_")
    assert sorted(cfm["source_ids"]) == sorted([source_a, source_b])
    assert set(cfm["aliases"]) >= {"License Request", "Application"}
    claims = cfm["claims"]
    assert len(claims) == 2
    assert {c["source_id"] for c in claims} == {source_a, source_b}
    assert all(c["status"] == "conflict" for c in claims)
    assert all(c["conflict_group"] == "application-form" for c in claims)
    for claim in claims:
        assert claim["conflicts_with"] == [c["id"] for c in claims if c["id"] != claim["id"]]
        assert claim["evidence"][0]["location"]["provision_number"] == "Article 1"
    # Both distinct statements are preserved separately in the body, not merged.
    assert "Form A" in concept.body and "Form B" in concept.body
    assert "Conflicting claims" in concept.body
    # Concept links to procedure and sources.
    assert "procedures/licensing-procedure" in concept.body
    assert f"sources/{source_a}" in concept.body

    procedure = parse_markdown_text(
        (settings.wiki_path / "procedures/licensing-procedure.md").read_text(encoding="utf-8")
    )
    pfm = procedure.frontmatter
    assert pfm["type"] == "procedure"
    assert pfm["steps"] == ["Submit the required application form", "Wait for the decision", "Submit Form A"]
    assert "requirements" in pfm and pfm["requirements"] == ["Complete application form"]
    assert sorted(pfm["source_ids"]) == sorted([source_a, source_b])
    assert {c["source_id"] for c in pfm["claims"]} == {source_a, source_b}
    assert "concepts/licensing-application" in procedure.body

    scenario = parse_markdown_text(
        (settings.wiki_path / "scenarios/fictional-licence-scenario.md").read_text(encoding="utf-8")
    )
    sfm = scenario.frontmatter
    assert sfm["type"] == "scenario"
    assert sfm["concept_titles"] == ["Licensing Application"]
    assert sfm["procedure_titles"] == ["Licensing Procedure"]
    assert sfm["claims"]
    assert "concepts/licensing-application" in scenario.body

    # Source pages link back to concept/procedure/scenario pages.
    source_a_fm = parse_markdown_text(
        (settings.wiki_path / f"sources/{source_a}.md").read_text(encoding="utf-8")
    ).frontmatter
    assert "concepts/licensing-application" in source_a_fm["wikilinks"]
    assert "procedures/licensing-procedure" in source_a_fm["wikilinks"]
    assert "scenarios/fictional-licence-scenario" in source_a_fm["wikilinks"]

    # Everything validates on disk.
    validate_wiki(settings.wiki_path, sources_manifest=SourceStore(settings).load_manifest()).raise_if_invalid()

    # Incremental recompile is stable.
    second = compiler.compile()
    assert second.added == [] and second.updated == [] and second.removed == []


def test_compile_preserves_human_edits_and_removes_stale_pages(settings, workspace):
    source_a, source_b = _import_two_sources(settings, workspace)
    _write_catalog(settings, source_a, source_b)
    compiler = WikiCompiler(settings)
    compiler.compile()

    concept_path = settings.wiki_path / "concepts/licensing-application.md"
    original = concept_path.read_text(encoding="utf-8")
    # Human adds a note outside generated blocks and edits frontmatter extras.
    edited = original.replace(
        "<!-- Human notes go here; text outside okw:generated blocks is preserved on recompile. -->",
        "Reviewer note: verify the application form with the provincial authority.",
    ).replace("tags:\n- licensing", "tags:\n- licensing\n- reviewed")
    concept_path.write_text(edited, encoding="utf-8")

    # Change the catalog: new summary for the concept, remove the scenario.
    catalog_raw = yaml.safe_load(settings.catalog_path.read_text(encoding="utf-8"))
    catalog_raw["concepts"][0]["summary"] = "Updated summary after human review."
    catalog_raw["scenarios"] = []
    settings.catalog_path.write_text(
        yaml.safe_dump(catalog_raw, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    result = compiler.compile()
    assert "concepts/licensing-application.md" in result.updated
    assert any("human edits" in reason for reason in result.reasons.values())
    updated_text = concept_path.read_text(encoding="utf-8")
    assert "Reviewer note: verify the application form" in updated_text
    assert "Updated summary after human review." in updated_text
    assert "- reviewed" in updated_text
    assert "scenarios/fictional-licence-scenario.md" in result.removed
    assert not (settings.wiki_path / "scenarios/fictional-licence-scenario.md").exists()
    validate_wiki(settings.wiki_path, sources_manifest=SourceStore(settings).load_manifest()).raise_if_invalid()

    # Now edit the stale concept page (removed from catalog) and verify it is kept with a warning.
    catalog_raw["concepts"] = []
    catalog_raw["procedures"] = []
    settings.catalog_path.write_text(
        yaml.safe_dump(catalog_raw, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    # Ensure source metadata no longer drives concept pages either by clearing them.
    store = SourceStore(settings)
    manifest = store.load_manifest()
    for sid in (source_a, source_b):
        meta_path = store.meta_path(sid)
        meta = store.load_source_meta(sid)
        meta["concepts"] = []
        meta["procedures"] = []
        meta_path.write_text(__import__("json").dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest["sources"][sid]["concepts"] = []
        manifest["sources"][sid]["procedures"] = []
    store.save_manifest(manifest)

    # The concept page is kept (human edits), so the procedure page it links to is
    # kept as well instead of leaving a broken Wikilink.
    result = compiler.compile()
    assert "concepts/licensing-application.md" not in result.removed
    assert any("human edits outside generated blocks" in w for w in result.warnings)
    assert concept_path.exists()
    assert any("still linked from" in w for w in result.warnings)
    assert (settings.wiki_path / "procedures/licensing-procedure.md").exists()
    validate_wiki(settings.wiki_path, sources_manifest=SourceStore(settings).load_manifest()).raise_if_invalid()

    # A stale generated page that is neither edited nor linked is removed.
    procedure_path = settings.wiki_path / "procedures/licensing-procedure.md"
    concept_path.unlink()
    result = compiler.compile()
    assert "procedures/licensing-procedure.md" in result.removed
    assert not procedure_path.exists()


def test_compile_fails_before_writing_on_bad_catalog(settings, workspace):
    source_a, source_b = _import_two_sources(settings, workspace)
    settings.catalog_path.parent.mkdir(parents=True, exist_ok=True)
    settings.catalog_path.write_text(
        yaml.safe_dump(
            {
                "concepts": [
                    {
                        "title": "Broken Concept",
                        "provision_refs": [
                            {"source_id": source_a, "provision_number": "Article 999"}
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    compiler = WikiCompiler(settings)
    with pytest.raises(CompileFailure) as excinfo:
        compiler.compile()
    assert "Article 999" in str(excinfo.value)
    assert not settings.wiki_path.exists() or not list(settings.wiki_path.rglob("*.md"))

    # Unknown related concept is also rejected.
    settings.catalog_path.write_text(
        yaml.safe_dump(
            {
                "concepts": [
                    {
                        "title": "Licensing Application",
                        "provision_refs": [
                            {"source_id": source_a, "provision_number": "Article 1"}
                        ],
                        "related_concepts": ["Does Not Exist"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(CompileFailure) as excinfo:
        compiler.compile()
    assert "Does Not Exist" in str(excinfo.value)


def test_compile_validation_failure_does_not_write(settings, workspace, monkeypatch):
    source_a, _ = _import_two_sources(settings, workspace)
    compiler = WikiCompiler(settings)
    compiler.compile()
    before = {p: p.read_bytes() for p in settings.wiki_path.rglob("*.md")}

    # Force a validation failure in the final validation step.
    import backend.compiler as compiler_module
    from backend.wiki import ValidationResult, WikiIssue

    def fake_validate(*args, **kwargs):
        return ValidationResult(
            issues=[WikiIssue(file="concepts/x.md", field="summary", message="simulated invalid page", line=3)],
            pages={},
        )

    monkeypatch.setattr(compiler_module, "validate_wiki", fake_validate)
    settings.catalog_path.parent.mkdir(parents=True, exist_ok=True)
    settings.catalog_path.write_text(
        yaml.safe_dump(
            {
                "concepts": [
                    {
                        "title": "New Concept",
                        "summary": "A new concept that would change pages.",
                        "provision_refs": [{"source_id": source_a, "provision_number": "Article 1"}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(WikiValidationError) as excinfo:
        compiler.compile()
    assert any(issue["file"] == "concepts/x.md" for issue in excinfo.value.issue_dicts())
    after = {p: p.read_bytes() for p in settings.wiki_path.rglob("*.md")}
    assert before == after


def test_compile_skips_failed_sources(settings, workspace):
    service = SourceService(settings)
    bad = workspace / "incoming" / "broken.pdf"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(b"%PDF-1.4 broken content")
    bad_job = service.import_local_file(bad, {"title": "Broken PDF", "issuing_authority": "X", "publication_date": "2025-01-01", "validity_status": "effective", "jurisdiction": "national"})
    assert bad_job.status == "failed"
    good_path = write_txt(workspace / "incoming" / "good.txt", SOURCE_A_TEXT)
    good_job = service.import_local_file(
        good_path,
        {
            "title": "Good Regulation",
            "issuing_authority": "Authority",
            "publication_date": "2025-01-01",
            "validity_status": "effective",
            "jurisdiction": "national",
        },
    )
    assert good_job.status == "parsed"
    result = compile_wiki(settings)
    assert [item["source_id"] for item in result.skipped_sources] == [bad_job.source_id]
    assert f"sources/{good_job.source_id}.md" in result.added
    assert not (settings.wiki_path / f"sources/{bad_job.source_id}.md").exists()
    summary = (settings.manifests_path / "compile_summary.md").read_text(encoding="utf-8")
    assert bad_job.source_id in summary


def test_load_wiki_pages_returns_compiled_records(settings, workspace):
    source_a, _ = _import_two_sources(settings, workspace)
    compile_wiki(settings)
    pages = load_wiki_pages(settings.wiki_path, sources_manifest=SourceStore(settings).load_manifest())
    record = pages[f"sources/{source_a}.md"]
    assert record["page_type"] == "source"
    assert record["id"] == source_a
    assert record["claims"]
    assert record["provisions"]
    assert record["validity"]["status"] == "effective"
    concept_records = [r for r in pages.values() if r["page_type"] == "concept"]
    assert concept_records
    assert concept_records[0]["claims"]


def test_load_catalog_empty_when_missing(tmp_path):
    catalog = load_catalog(tmp_path / "missing.yaml")
    assert catalog.concepts == [] and catalog.procedures == [] and catalog.scenarios == []
