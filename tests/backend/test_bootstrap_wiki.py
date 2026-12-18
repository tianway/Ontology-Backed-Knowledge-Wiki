from __future__ import annotations

import io
import logging
from pathlib import Path

import pytest
from pydantic import ValidationError

from backend import ONTOLOGY_VERSION
from backend.config import Settings
from backend.errors import ConfigurationError, WikiValidationError
from backend.ids import (
    sha256_text,
    stable_claim_id,
    stable_concept_id,
    stable_procedure_id,
    stable_provision_id,
    stable_regulation_id,
    stable_source_id,
)
from backend.logging_config import log_event, setup_logging
from backend.ontology import (
    ALLOWED_RELATIONS,
    ENTITY_MODEL_BY_TYPE,
    ENTITY_TYPES,
    RELATION_SPECS,
    Claim,
    Concept,
    EntityRelation,
    EvidenceRef,
    Jurisdiction,
    Procedure,
    Provision,
    Regulation,
    Scenario,
    Source,
    SourceLocation,
    is_allowed_relation,
)
from backend.wiki import (
    extract_wikilinks,
    load_wiki_pages,
    parse_markdown_text,
    render_markdown_page,
    validate_wiki,
)
from okw_backend_test_helpers import make_settings

ROOT = Path(__file__).resolve().parents[2]


def test_settings_paths_and_clear_configuration_errors(workspace: Path):
    settings = make_settings(workspace)
    assert settings.data_path == (workspace / "data").resolve()
    assert settings.wiki_path.name == "wiki"
    assert settings.sources_path.name == "sources"
    assert settings.indexes_path.name == "indexes"
    assert settings.manifest_path if hasattr(settings, "manifest_path") else True

    warnings = settings.config_warnings()
    assert any("local_hash" in w for w in warnings)
    assert any("LLM endpoint is not configured" in w for w in warnings)
    assert any("No active index" in w for w in warnings)

    # LLM missing config produces a clear actionable error.
    with pytest.raises(ConfigurationError) as exc_info:
        settings.validate_llm()
    message = str(exc_info.value)
    assert "OKW_LLM_BASE_URL" in message and "OKW_LLM_MODEL" in message

    # Remote endpoint without key requires credential.
    remote = make_settings(workspace, llm_base_url="https://llm.example.invalid/v1", llm_model="m")
    with pytest.raises(ConfigurationError) as exc_info:
        remote.validate_llm()
    assert "OKW_LLM_API_KEY" in str(exc_info.value)

    # Localhost endpoint without key is allowed.
    local = make_settings(workspace, llm_base_url="http://127.0.0.1:11434/v1", llm_model="m")
    local.validate_llm()

    # Explicit openai-compatible embeddings require config.
    emb = make_settings(workspace, embedding_provider="openai_compatible")
    with pytest.raises(ConfigurationError) as exc_info:
        emb.validate_embedding()
    assert "OKW_EMBEDDING_BASE_URL" in str(exc_info.value)
    assert "OKW_EMBEDDING_MODEL" in str(exc_info.value)

    # Secrets are not exposed via repr/redacted dump.
    secret = make_settings(workspace, llm_api_key="sk-super-secret-value-123456")
    assert "sk-super-secret" not in repr(secret)
    redacted = secret.redacted_dict()
    assert redacted["llm_api_key"] == "***"
    assert "sk-super-secret" not in str(redacted)


def test_env_example_has_no_secrets_and_documents_required_vars():
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    for name in (
        "OKW_LLM_BASE_URL",
        "OKW_LLM_MODEL",
        "OKW_EMBEDDING_PROVIDER",
        "OKW_DATA_DIR",
        "OKW_GIT_MAIN_BRANCH",
    ):
        assert name in text
    assert "sk-" not in text
    assert "AKIA" not in text


def test_structured_logging_redacts_secrets(workspace: Path):
    stream = io.StringIO()
    logger = setup_logging(make_settings(workspace), level="INFO", json_output=True, stream=stream)
    log_event(
        logger,
        logging.INFO,
        "call with token sk-live-abcdefghijk",
        api_key="sk-live-abcdefghijk",
        authorization="Bearer abcdefghijklmnop",
        source_id="src_abc123",
    )
    output = stream.getvalue()
    assert "sk-live-abcdefghijk" not in output
    assert "abcdefghijklmnop" not in output
    assert "src_abc123" in output
    assert "***" in output


def test_ontology_has_eight_core_types_and_allowed_relations():
    assert set(ENTITY_TYPES) == {
        "Regulation",
        "Provision",
        "Concept",
        "Procedure",
        "Claim",
        "Source",
        "Jurisdiction",
        "Scenario",
    }
    assert set(ENTITY_MODEL_BY_TYPE) == set(ENTITY_TYPES)
    assert ALLOWED_RELATIONS is RELATION_SPECS
    assert is_allowed_relation("HAS_PROVISION", "Regulation", "Provision")
    assert not is_allowed_relation("HAS_PROVISION", "Provision", "Regulation")
    assert not is_allowed_relation("MADE_UP", "Regulation", "Provision")

    source_id = Source.create_id("a" * 64)
    reg = Regulation(
        id=Regulation.create_id("Example Regulation", jurisdiction="national"),
        title="Example Regulation",
        source_id=source_id,
        jurisdiction="national",
    )
    prov = Provision(
        id=Provision.create_id(reg.id, "Article 1"),
        regulation_id=reg.id,
        number="Article 1",
        text="Example text",
        source_id=source_id,
        location=SourceLocation(page=1, paragraph=1),
    )
    concept = Concept(id=Concept.create_id("Example Concept"), title="Example Concept")
    procedure = Procedure(id=Procedure.create_id("Example Procedure"), title="Example Procedure")
    claim = Claim(
        id=Claim.create_id("Example claim", source_id, provision_number="Article 1"),
        text="Example claim",
        evidence=[
            EvidenceRef(
                source_id=source_id,
                provision_number="Article 1",
                location=SourceLocation(page=1, paragraph=1),
                excerpt="Example text",
            )
        ],
    )
    scenario = Scenario(id=Scenario.create_id("Example Scenario"), title="Example Scenario")
    jurisdiction = Jurisdiction(id=Jurisdiction.create_id("national"), code="national", name="国家")
    source = Source(
        id=source_id,
        title="Example Source",
        sha256="a" * 64,
        local_file="sources/x/original.txt",
        extracted_text="sources/x/extracted.txt",
    )
    assert reg.type == "Regulation" and prov.type == "Provision"
    assert concept.type == "Concept" and procedure.type == "Procedure"
    assert claim.type == "Claim" and scenario.type == "Scenario"
    assert source.type == "Source" and jurisdiction.type == "Jurisdiction"

    relation = EntityRelation(
        subject_id=reg.id,
        subject_type="Regulation",
        relation="has_provision",
        object_id=prov.id,
        object_type="Provision",
    )
    assert relation.relation == "HAS_PROVISION"
    with pytest.raises(ValidationError):
        EntityRelation(
            subject_id=prov.id,
            subject_type="Provision",
            relation="HAS_PROVISION",
            object_id=reg.id,
            object_type="Regulation",
        )


def test_stable_ids_are_deterministic():
    sha = sha256_text("same content")
    assert stable_source_id(sha) == stable_source_id(sha)
    assert stable_source_id(sha).startswith("src_")
    assert stable_regulation_id("示例条例", jurisdiction="shaanxi", effective_from="2024-01-01") == stable_regulation_id(
        "示例条例", jurisdiction="shaanxi", effective_from="2024-01-01"
    )
    assert stable_regulation_id("示例条例", jurisdiction="shaanxi") != stable_regulation_id(
        "示例条例", jurisdiction="national"
    )
    reg_id = stable_regulation_id("Example")
    assert stable_provision_id(reg_id, "Article 1") == stable_provision_id(reg_id, "article 1")
    assert stable_concept_id("Administrative Licensing") == stable_concept_id("administrative  licensing")
    assert stable_procedure_id("Filing Procedure") == stable_procedure_id("Filing Procedure")
    assert stable_claim_id("x", "src_a", provision_number="Article 1") == stable_claim_id(
        "x", "src_a", provision_number="Article 1"
    )


def test_claim_requires_source_and_location():
    with pytest.raises(ValidationError):
        Claim(id="clm_abc123", text="Unsupported claim", evidence=[])
    with pytest.raises(ValidationError):
        EvidenceRef(source_id="src_abc123", location=SourceLocation())
    with pytest.raises(ValidationError):
        Claim(
            id="clm_abc123",
            text="Claim",
            evidence=[{"source_id": "src_abc123", "location": {}}],
        )
    valid = Claim(
        id="clm_abc123",
        text="Claim",
        evidence=[
            {
                "source_id": "src_abc123",
                "provision_number": "Article 1",
                "location": {"page": 2, "paragraph": 1, "char_start": 10, "char_end": 40},
            }
        ],
    )
    assert valid.evidence[0].location.page == 2


def test_markdown_roundtrip_and_wikilink_extraction():
    frontmatter = {
        "id": "concept_example",
        "type": "concept",
        "title": "示例概念",
        "ontology_version": ONTOLOGY_VERSION,
        "summary": "A summary",
        "aliases": ["别名"],
        "source_ids": ["src_abcdef123456"],
        "claims": [],
        "wikilinks": ["sources/src_abcdef123456"],
    }
    body = "# 示例概念\n\nSee [[sources/src_abcdef123456|来源]] and [[procedures/example#steps]].\n"
    rendered = render_markdown_page(frontmatter, body)
    parsed = parse_markdown_text(rendered, "concepts/example.md")
    assert parsed.frontmatter["id"] == "concept_example"
    assert parsed.frontmatter["title"] == "示例概念"
    assert "See [[sources/src_abcdef123456|来源]]" in parsed.body
    links = extract_wikilinks(parsed.body, body_start_line=parsed.body_start_line)
    assert [link.target for link in links] == ["sources/src_abcdef123456", "procedures/example"]
    assert links[0].line == parsed.body_start_line + 2
    assert links[1].anchor == "steps"


def _source_frontmatter(source_id: str = "src_abcdef123456") -> dict:
    return {
        "id": source_id,
        "type": "source",
        "title": "Test Regulation",
        "ontology_version": ONTOLOGY_VERSION,
        "source_id": source_id,
        "regulation_id": "reg_abcdef123456",
        "regulation_title": "Test Regulation",
        "document_type": "regulation",
        "jurisdiction": "national",
        "issuing_authority": "Test Authority",
        "publication_date": "2024-01-01",
        "effective_from": "2024-02-01",
        "effective_to": None,
        "validity_status": "effective",
        "official_url": "https://www.gov.cn/test",
        "local_file": f"sources/{source_id}/original.txt",
        "extracted_text": f"sources/{source_id}/extracted.txt",
        "sha256": "a" * 64,
        "fetched_at": "2024-01-02T00:00:00Z",
        "imported_at": "2024-01-02T00:00:00Z",
        "parse_status": "ok",
        "ocr_status": "not_needed",
        "provisions": [
            {
                "id": "prov_abcdef123456",
                "regulation_id": "reg_abcdef123456",
                "number": "Article 1",
                "text": "This regulation applies to test procedures.",
                "order": 1,
                "location": {
                    "provision_number": "Article 1",
                    "paragraph": 1,
                    "char_start": 0,
                    "char_end": 45,
                },
            }
        ],
        "claims": [
            {
                "id": "clm_abcdef123456",
                "text": "This regulation applies to test procedures.",
                "status": "supported",
                "validity": {"status": "effective", "effective_from": "2024-02-01"},
                "evidence": [
                    {
                        "source_id": source_id,
                        "provision_number": "Article 1",
                        "location": {
                            "provision_number": "Article 1",
                            "paragraph": 1,
                            "char_start": 0,
                            "char_end": 45,
                        },
                        "excerpt": "This regulation applies to test procedures.",
                    }
                ],
            }
        ],
        "wikilinks": ["concepts/example"],
    }


def _concept_frontmatter(source_id: str = "src_abcdef123456") -> dict:
    return {
        "id": "concept_example",
        "type": "concept",
        "title": "Example Concept",
        "ontology_version": ONTOLOGY_VERSION,
        "summary": "Example concept summary",
        "jurisdiction": "national",
        "source_ids": [source_id],
        "aliases": [],
        "claims": [
            {
                "id": "clm_concept000001",
                "text": "This regulation applies to test procedures.",
                "status": "supported",
                "evidence": [
                    {
                        "source_id": source_id,
                        "provision_number": "Article 1",
                        "location": {"paragraph": 1, "provision_number": "Article 1"},
                        "excerpt": "This regulation applies to test procedures.",
                    }
                ],
            }
        ],
        "wikilinks": [f"sources/{source_id}"],
    }


def _write_wiki(wiki_dir: Path, pages: dict[str, tuple[dict, str]]) -> None:
    for rel, (fm, body) in pages.items():
        path = wiki_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_markdown_page(fm, body), encoding="utf-8")


def test_valid_wiki_pages_pass_validation(workspace: Path):
    wiki_dir = workspace / "data" / "wiki"
    source_id = "src_abcdef123456"
    _write_wiki(
        wiki_dir,
        {
            f"sources/{source_id}.md": (
                _source_frontmatter(source_id),
                "# Test Regulation\n\n## Provisions\n\n### Article 1\n\n"
                "This regulation applies to test procedures.\n\nSee [[concepts/example]].\n",
            ),
            "concepts/example.md": (
                _concept_frontmatter(source_id),
                "# Example Concept\n\nCompiled from [[sources/src_abcdef123456]].\n",
            ),
        },
    )
    result = validate_wiki(wiki_dir)
    assert result.ok, [i.to_dict() for i in result.issues]
    assert len(result.pages) == 2
    pages = load_wiki_pages(wiki_dir)
    assert set(pages) == {f"sources/{source_id}.md", "concepts/example.md"}
    assert pages[f"sources/{source_id}.md"]["page_id"] == f"sources/{source_id}"
    assert pages[f"sources/{source_id}.md"]["claims"][0]["id"] == "clm_abcdef123456"


def test_invalid_wiki_pages_report_actionable_locations(workspace: Path):
    wiki_dir = workspace / "data" / "wiki"
    source_id = "src_abcdef123456"
    bad_source = _source_frontmatter(source_id)
    bad_source.pop("issuing_authority")
    bad_source["claims"] = [
        {
            "id": "clm_bad00000001",
            "text": "Claim without a location",
            "evidence": [{"source_id": source_id, "location": {}}],
        }
    ]
    concept = _concept_frontmatter(source_id)
    concept["source_ids"] = ["src_missing00000"]
    concept["relations"] = [
        {
            "subject_id": "concept_example",
            "subject_type": "Concept",
            "relation": "HAS_PROVISION",
            "object_id": "prov_abcdef123456",
            "object_type": "Provision",
        }
    ]
    _write_wiki(
        wiki_dir,
        {
            f"sources/{source_id}.md": (bad_source, "Broken link [[concepts/does-not-exist]].\n"),
            "concepts/example.md": (concept, "Body with [[sources/src_missing00000]].\n"),
        },
    )
    result = validate_wiki(wiki_dir)
    assert not result.ok
    issues = [issue.to_dict() for issue in result.issues]
    files_fields = {(i["file"], i.get("field")) for i in issues}
    assert (f"sources/{source_id}.md", "issuing_authority") in files_fields
    assert any(
        i["file"] == f"sources/{source_id}.md"
        and i.get("field", "").startswith("claims[0].evidence[0]")
        and "location" in i["message"]
        for i in issues
    )
    assert any(i["file"] == f"sources/{source_id}.md" and i.get("field") == "wikilink" and i.get("line") for i in issues)
    assert any(i["file"] == "concepts/example.md" and i.get("field") == "source_ids[0]" for i in issues)
    assert any(i["file"] == "concepts/example.md" and i.get("field") == "relations[0]" for i in issues)
    with pytest.raises(WikiValidationError) as exc_info:
        load_wiki_pages(wiki_dir)
    assert f"sources/{source_id}.md" in str(exc_info.value)


def test_invalid_yaml_and_missing_frontmatter_report_line(workspace: Path):
    wiki_dir = workspace / "data" / "wiki"
    wiki_dir.mkdir(parents=True)
    (wiki_dir / "broken.md").write_text("---\nid: [unclosed\ntitle: x\n---\nbody\n", encoding="utf-8")
    (wiki_dir / "no-frontmatter.md").write_text("# Just a heading\n", encoding="utf-8")
    result = validate_wiki(wiki_dir)
    assert not result.ok
    issues = {issue.file: issue for issue in result.issues}
    assert issues["broken.md"].field == "frontmatter"
    assert issues["broken.md"].line is not None
    assert issues["no-frontmatter.md"].field == "frontmatter"
    assert issues["no-frontmatter.md"].line == 1


def test_duplicate_page_ids_are_reported(workspace: Path):
    wiki_dir = workspace / "data" / "wiki"
    fm = _concept_frontmatter("src_abcdef123456")
    _write_wiki(
        wiki_dir,
        {
            "concepts/a.md": (fm, "Body [[sources/src_abcdef123456]]\n"),
            "concepts/b.md": (dict(fm), "Body [[sources/src_abcdef123456]]\n"),
        },
    )
    result = validate_wiki(wiki_dir)
    assert any("duplicate page id" in issue.message for issue in result.issues)
