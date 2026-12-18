from __future__ import annotations

import gc
import json
import shutil
from pathlib import Path

import pytest

from backend.compiler import compile_wiki
from backend.embeddings import LocalHashEmbedder
from backend.errors import ProjectionFailure
from backend.graph_store import GraphStore
from backend.projections import IndexProjector, build_index, load_corpus, project_page_graphs, update_index
from backend.sources import SourceService
from backend.vector_store import VectorStore
from okw_backend_test_helpers import make_settings

SMOKE_TEXT = (
    "Synthetic Regulation\n\n"
    "Article 1 Applicants must submit a form.\n"
    "Article 2 The authority decides within 5 days.\n"
)


def _smoke_metadata() -> dict:
    return {
        "title": "Synthetic smoke fixture",
        "jurisdiction": "national",
        "validity_status": "effective",
        "effective_from": "2024-01-01",
        "document_type": "regulation",
        "concepts": [{"title": "Application form", "provision_number": "Article 1"}],
    }


def _prepare_smoke(workspace: Path, **overrides):
    settings = make_settings(workspace, **overrides)
    fixture = workspace / "fixtures" / "smoke.txt"
    fixture.parent.mkdir(parents=True, exist_ok=True)
    fixture.write_text(SMOKE_TEXT, encoding="utf-8")
    job = SourceService(settings).import_local_file(fixture, _smoke_metadata())
    assert job.status == "parsed" and job.parse_status == "ok"
    result = compile_wiki(settings, force=True)
    assert not result.skipped_sources
    return settings, job, result


def test_real_storage_full_build_query_nochange_update_delete_reopen_rebuild(workspace: Path):
    settings, job, _ = _prepare_smoke(workspace)
    index_dir = settings.indexes_path / "v1"
    embedder = LocalHashEmbedder()
    meta = build_index(settings, index_dir, wiki_revision="test-rev", embedder=embedder)
    assert meta["wiki_revision"] == "test-rev"
    assert meta["wiki_revision_short"] == "test-re"
    assert meta["document_count"] == 1
    assert meta["wiki_page_count"] == 2
    assert meta["graph_store_engine"].startswith("real-ladybug")
    assert meta["vector_store_engine"].startswith("lancedb")
    assert meta["graph_nodes_by_type"]["Concept"] >= 1
    assert meta["graph_nodes_by_type"]["Provision"] >= 2
    assert meta["graph_nodes_by_type"]["Source"] >= 1
    assert meta["graph_nodes_by_type"]["Regulation"] >= 1
    assert meta["source_chunk_count"] >= 3
    assert meta["wiki_chunk_count"] >= 2

    vectors = VectorStore(index_dir / "vectors", dimension=embedder.dimension)
    assert vectors.missing_tables() == []
    counts = vectors.counts()
    assert counts["wiki_pages"] == 2
    assert counts["source_chunks"] >= 3
    query_vector = embedder.embed(["Application form submit a form"])[0]
    page_hits = vectors.search("wiki_pages", query_vector, limit=5)
    assert page_hits and page_hits[0]["page_id"] == "concepts/application-form"
    source_hits = vectors.search("source_chunks", query_vector, limit=5)
    assert source_hits and any("submit a form" in hit["text"].lower() for hit in source_hits)

    with GraphStore(index_dir / "graph.lbug") as graph:
        reopened_counts = graph.counts()
        assert reopened_counts["nodes"] == meta["graph_node_count"]
        assert reopened_counts["edges"] == meta["graph_edge_count"]
        facts = graph.graph_query({"query_type": "relations", "entity": "Application form"})["facts"]
        assert facts
        assert any(fact["object"] == "Application form" or fact["relation"] == "DEFINES" for fact in facts)

    # No-change incremental update must be a true no-op for content and must
    # still record the supplied new Wiki revision.
    meta_nochange = update_index(settings, index_dir, wiki_revision="test-rev-2", embedder=embedder)
    assert meta_nochange["wiki_revision"] == "test-rev-2"
    assert meta_nochange["last_update"]["mode"] == "incremental"
    assert meta_nochange["last_update"]["changed_pages"] == []
    assert meta_nochange["last_update"]["removed_pages"] == []
    assert meta_nochange["last_update"]["changed_sources"] == []
    assert meta_nochange["last_update"]["removed_sources"] == []
    assert meta_nochange["graph_node_count"] == meta["graph_node_count"]
    assert meta_nochange["graph_edge_count"] == meta["graph_edge_count"]

    # Edit an existing Wiki page: incremental update replaces its graph page
    # records and vectors.
    concept_path = settings.wiki_path / "concepts" / "application-form.md"
    original_concept_text = concept_path.read_text(encoding="utf-8")
    concept_path.write_text(
        original_concept_text + "\nHuman note: bring two copies of the application form.\n",
        encoding="utf-8",
    )
    meta_edit = update_index(settings, index_dir, wiki_revision="test-rev-3", embedder=embedder)
    assert meta_edit["last_update"]["changed_pages"] == ["concepts/application-form"]
    assert meta_edit["last_update"]["removed_pages"] == []
    assert meta_edit["last_update"]["changed_sources"] == []
    assert meta_edit["wiki_revision"] == "test-rev-3"
    vectors = VectorStore(index_dir / "vectors", dimension=embedder.dimension)
    edited_row = next(row for row in vectors.rows("wiki_pages") if row["page_id"] == "concepts/application-form")
    assert "bring two copies" in edited_row["text"]
    edit_hits = vectors.search(
        "wiki_pages",
        embedder.embed(["Human note bring two copies of the application form"])[0],
        limit=3,
    )
    assert any(hit["page_id"] == "concepts/application-form" for hit in edit_hits)

    # Add a standalone valid page; the next update adds its graph and vectors.
    extra_path = settings.wiki_path / "concepts" / "extra-application-form.md"
    extra_text = (
        original_concept_text.replace("id: concept_", "id: concept_extra_", 1)
        .replace("title: Application form", "title: Extra Application form", 1)
        .replace("# Application form", "# Extra Application form", 1)
    )
    extra_path.write_text(extra_text, encoding="utf-8")
    meta_add = update_index(settings, index_dir, wiki_revision="test-rev-4", embedder=embedder)
    assert meta_add["last_update"]["changed_pages"] == ["concepts/extra-application-form"]
    assert meta_add["wiki_page_count"] == 3
    with GraphStore(index_dir / "graph.lbug") as graph:
        assert any(node["page_id"] == "concepts/extra-application-form" for node in graph.all_nodes())
        assert any(edge["page_id"] == "concepts/extra-application-form" for edge in graph.all_edges())
    vectors = VectorStore(index_dir / "vectors", dimension=embedder.dimension)
    assert any(row["page_id"] == "concepts/extra-application-form" for row in vectors.rows("wiki_pages"))
    counts_with_extra = vectors.counts()
    assert counts_with_extra["wiki_pages"] == 3

    # Delete the extra page: incremental update removes exactly that page.
    extra_path.unlink()
    meta_delete = update_index(settings, index_dir, wiki_revision="test-rev-5", embedder=embedder)
    assert meta_delete["last_update"]["removed_pages"] == ["concepts/extra-application-form"]
    assert meta_delete["last_update"]["changed_pages"] == []
    assert meta_delete["wiki_page_count"] == 2
    with GraphStore(index_dir / "graph.lbug") as graph:
        assert not any(node["page_id"] == "concepts/extra-application-form" for node in graph.all_nodes())
        assert not any(edge["page_id"] == "concepts/extra-application-form" for edge in graph.all_edges())
    vectors = VectorStore(index_dir / "vectors", dimension=embedder.dimension)
    assert all(row["page_id"] != "concepts/extra-application-form" for row in vectors.rows("wiki_pages"))
    assert vectors.counts()["wiki_pages"] == 2

    # Reopen both stores independently and verify persistence.
    with GraphStore(index_dir / "graph.lbug") as graph:
        assert graph.counts()["nodes"] == meta_delete["graph_node_count"]
        reloaded = graph.graph_query({"query_type": "relations", "entity": "Application form"})["facts"]
        assert reloaded
    reopened_vectors = VectorStore(index_dir / "vectors", dimension=embedder.dimension)
    assert reopened_vectors.missing_tables() == []
    persisted_row = next(
        row for row in reopened_vectors.rows("wiki_pages") if row["page_id"] == "concepts/application-form"
    )
    assert "bring two copies" in persisted_row["text"]
    assert "submit" in persisted_row["text"].lower() or "application form" in persisted_row["text"].lower()

    # Full rebuild from the Wiki into a clean index directory.
    del vectors, reopened_vectors
    gc.collect()
    shutil.rmtree(index_dir)
    rebuilt_dir = settings.indexes_path / "v1"
    rebuilt = build_index(settings, rebuilt_dir, wiki_revision="rebuilt-rev", embedder=embedder)
    assert rebuilt["last_update"]["mode"] == "rebuild"
    assert rebuilt["wiki_revision"] == "rebuilt-rev"
    assert rebuilt["wiki_page_count"] == 2
    assert rebuilt["graph_nodes_by_type"]["Concept"] >= 1
    rebuilt_vectors = VectorStore(rebuilt_dir / "vectors", dimension=embedder.dimension)
    assert rebuilt_vectors.missing_tables() == []
    assert rebuilt_vectors.counts()["wiki_pages"] == 2
    rebuilt_row = next(
        row for row in rebuilt_vectors.rows("wiki_pages") if row["page_id"] == "concepts/application-form"
    )
    assert "bring two copies" in rebuilt_row["text"]
    with GraphStore(rebuilt_dir / "graph.lbug") as graph:
        assert graph.counts()["nodes"] == rebuilt["graph_node_count"]
        assert graph.graph_query({"query_type": "relations", "entity": "Application form"})["facts"]


def test_real_graph_historical_queries_keep_repealed_versions_and_exclude_drafts(workspace: Path):
    settings = make_settings(workspace)
    fixtures = workspace / "fixtures"
    fixtures.mkdir(parents=True, exist_ok=True)
    repealed = fixtures / "repealed.txt"
    repealed.write_text(
        "Repealed Regulation\n\nArticle 1 Old rule applies to widgets.\n",
        encoding="utf-8",
    )
    draft = fixtures / "draft.txt"
    draft.write_text(
        "Draft Regulation\n\nArticle 1 Draft rule is not yet in force.\n",
        encoding="utf-8",
    )
    SourceService(settings).import_local_file(
        repealed,
        {
            "title": "Repealed Regulation",
            "jurisdiction": "national",
            "validity_status": "repealed",
            "effective_from": "2020-01-01",
            "effective_to": "2023-01-01",
            "document_type": "regulation",
            "concepts": [{"title": "Widget", "provision_number": "Article 1"}],
        },
    )
    SourceService(settings).import_local_file(
        draft,
        {
            "title": "Draft Regulation",
            "jurisdiction": "national",
            "validity_status": "draft",
            "effective_from": "2020-01-01",
            "effective_to": "2025-01-01",
            "document_type": "regulation",
            "concepts": [{"title": "Draft Widget", "provision_number": "Article 1"}],
        },
    )
    compile_wiki(settings, force=True)
    index_dir = settings.indexes_path / "v1"
    embedder = LocalHashEmbedder()
    meta = build_index(settings, index_dir, wiki_revision="hist-rev", embedder=embedder)
    assert meta["document_count"] == 2

    with GraphStore(index_dir / "graph.lbug") as graph:
        all_counts = graph.counts()
        assert all_counts["nodes"] > 0 and all_counts["edges"] > 0

        def facts(entity: str, date: str | None, *, top_level: bool = False) -> list[dict]:
            if top_level:
                query = {"query_type": "relations", "entity": entity, "query_date": date}
            else:
                query = {
                    "query_type": "relations",
                    "entity": entity,
                    "filters": {"query_date": date} if date else {},
                }
            return graph.graph_query(query)["facts"]

        # Repealed version remains queryable inside its historical interval.
        assert facts("Repealed Regulation", None)
        assert facts("Repealed Regulation", "2020-01-01")
        assert facts("Repealed Regulation", "2021-06-01")
        assert facts("Repealed Regulation", "2022-12-31")
        assert facts("Repealed Regulation", "2021-06-01", top_level=True)
        # Before effective_from and at/after exclusive effective_to: not in force.
        assert facts("Repealed Regulation", "2019-12-31") == []
        assert facts("Repealed Regulation", "2023-01-01") == []
        assert facts("Repealed Regulation", "2024-01-01") == []
        assert facts("Repealed Regulation", "2024-01-01", top_level=True) == []
        # Draft is never active, even within its recorded interval.
        assert facts("Draft Regulation", "2021-06-01") == []

        historical_lookup = graph.graph_query(
            {
                "query_type": "provision_lookup",
                "entity": "Article 1",
                "filters": {"query_date": "2021-06-01", "regulation": "Repealed Regulation"},
            }
        )["facts"]
        assert historical_lookup
        assert all(
            "Repealed Regulation" in json.dumps(fact, ensure_ascii=False)
            for fact in historical_lookup
        )
        expired_lookup = graph.graph_query(
            {
                "query_type": "provision_lookup",
                "entity": "Article 1",
                "filters": {"query_date": "2024-01-01", "regulation": "Repealed Regulation"},
            }
        )["facts"]
        assert expired_lookup == []


def test_missing_source_file_or_vector_table_never_publishes_incomplete_index(workspace: Path):
    settings, job, _ = _prepare_smoke(workspace)
    index_dir = settings.indexes_path / "v1"
    embedder = LocalHashEmbedder()
    initial = build_index(settings, index_dir, wiki_revision="test-rev", embedder=embedder)
    original_path = next((settings.sources_path / job.source_id).glob("original.*"))
    original_bytes = original_path.read_bytes()

    # 1) Missing source snapshot: update and rebuild both fail and preserve
    #    the previous complete index directory.
    original_path.unlink()
    with pytest.raises(ProjectionFailure):
        update_index(settings, index_dir, wiki_revision="broken-update", embedder=embedder)
    with pytest.raises(ProjectionFailure):
        build_index(settings, index_dir, wiki_revision="broken-rebuild", embedder=embedder)
    meta_after_missing = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta_after_missing["wiki_revision"] == "test-rev"
    assert meta_after_missing["graph_node_count"] == initial["graph_node_count"]
    assert list(index_dir.parent.glob(f".{index_dir.name}.staging-*")) == []
    with GraphStore(index_dir / "graph.lbug") as graph:
        assert graph.counts()["nodes"] == initial["graph_node_count"]
        assert graph.graph_query({"query_type": "relations", "entity": "Application form"})["facts"]
    vectors = VectorStore(index_dir / "vectors", dimension=embedder.dimension)
    assert vectors.missing_tables() == []
    assert vectors.counts()["wiki_pages"] == 2

    # 2) Restore the source but remove one vector table: incremental update
    #    refuses to publish and leaves the old metadata intact; a full rebuild
    #    recovers a complete index from the Wiki/source snapshots.
    original_path.write_bytes(original_bytes)
    stale_vectors = VectorStore(index_dir / "vectors", dimension=embedder.dimension)
    assert stale_vectors.counts()["wiki_chunks"] >= 1
    del stale_vectors, vectors
    gc.collect()
    chunk_table_dir = index_dir / "vectors" / "wiki_chunks.lance"
    assert chunk_table_dir.exists()
    shutil.rmtree(chunk_table_dir)
    with pytest.raises(ProjectionFailure) as exc_info:
        update_index(settings, index_dir, wiki_revision="broken-vectors", embedder=embedder)
    assert "wiki_chunks" in str(exc_info.value)
    meta_after_table_loss = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta_after_table_loss["wiki_revision"] == "test-rev"
    assert list(index_dir.parent.glob(f".{index_dir.name}.staging-*")) == []

    recovered = build_index(settings, index_dir, wiki_revision="recovered-rev", embedder=embedder)
    assert recovered["wiki_revision"] == "recovered-rev"
    assert recovered["wiki_page_count"] == 2
    recovered_vectors = VectorStore(index_dir / "vectors", dimension=embedder.dimension)
    assert recovered_vectors.missing_tables() == []
    assert recovered_vectors.counts()["wiki_pages"] == 2


def test_failed_parse_status_is_never_projected_as_answer_source(workspace: Path):
    settings = make_settings(workspace)
    fixtures = workspace / "fixtures"
    fixtures.mkdir(parents=True, exist_ok=True)
    good_file = fixtures / "good.txt"
    good_file.write_text(
        "Good Regulation\n\nArticle 1 Applicants must submit a form.\n",
        encoding="utf-8",
    )
    good_job = SourceService(settings).import_local_file(
        good_file,
        {
            "title": "Good Regulation",
            "jurisdiction": "national",
            "validity_status": "effective",
            "effective_from": "2024-01-01",
            "document_type": "regulation",
            "concepts": [{"title": "Good Form", "provision_number": "Article 1"}],
        },
    )
    bad_job = SourceService(settings).import_upload(
        "broken.pdf",
        b"%PDF-1.4 broken content",
        {"title": "Broken Regulation", "jurisdiction": "national"},
    )
    assert bad_job.status == "failed" and bad_job.parse_status == "failed"
    assert bad_job.source_id and good_job.source_id and bad_job.source_id != good_job.source_id

    compile_wiki(settings, force=True)
    assert not (settings.wiki_path / "sources" / f"{bad_job.source_id}.md").exists()
    corpus = load_corpus(settings)
    assert [doc["source_id"] for doc in corpus.source_docs] == [good_job.source_id]
    assert all(
        not (record.get("frontmatter") or {}).get("source_id") == bad_job.source_id
        for record in corpus.pages.values()
    )
    assert all(not page_id.endswith(".md") for page_id in corpus.pages)
    graph_data = project_page_graphs(corpus.pages)
    assert all(not page_id.endswith(".md") for page_id in graph_data)

    index_dir = settings.indexes_path / "v1"
    embedder = LocalHashEmbedder()
    meta = build_index(settings, index_dir, wiki_revision="failed-rev", embedder=embedder)
    assert meta["document_count"] == 1
    assert meta["source_ids"] == [good_job.source_id]
    assert meta["wiki_page_count"] == 2  # good source page + its concept page
    with GraphStore(index_dir / "graph.lbug") as graph:
        source_nodes = [node for node in graph.all_nodes() if node["type"] == "Source"]
        assert source_nodes and all(node["id"] != bad_job.source_id for node in source_nodes)
        assert all(node["page_id"] != f"sources/{bad_job.source_id}" for node in graph.all_nodes())
    vectors = VectorStore(index_dir / "vectors", dimension=embedder.dimension)
    source_rows = vectors.rows("source_chunks")
    assert source_rows and all(row["source_id"] == good_job.source_id for row in source_rows)
    assert all(row["page_id"] != f"sources/{bad_job.source_id}" for row in vectors.rows("wiki_pages"))


def test_md_suffixed_snapshot_is_canonicalized_and_update_records_new_revision(workspace: Path):
    settings, job, _ = _prepare_smoke(workspace)
    index_dir = settings.indexes_path / "v1"
    embedder = LocalHashEmbedder()
    initial = build_index(settings, index_dir, wiki_revision="initial-rev", embedder=embedder)
    corpus = load_corpus(settings)
    assert corpus.pages and all(not page_id.endswith(".md") for page_id in corpus.pages)
    assert all(not page_id.endswith(".md") for page_id in project_page_graphs(corpus.pages))

    pages_path = index_dir / "pages.json"
    snapshot = json.loads(pages_path.read_text(encoding="utf-8"))
    for page in snapshot["pages"]:
        page["page_id"] = page["page_id"] + ".md"
    pages_path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")

    updated = update_index(settings, index_dir, wiki_revision="fresh-revision", embedder=embedder)
    assert updated["wiki_revision"] == "fresh-revision"
    assert updated["wiki_revision_short"] == "fresh-r"
    assert updated["last_update"]["changed_pages"] == []
    assert updated["last_update"]["removed_pages"] == []
    assert updated["last_update"]["changed_sources"] == []
    assert updated["last_update"]["removed_sources"] == []
    assert updated["wiki_page_count"] == initial["wiki_page_count"]
    assert updated["graph_node_count"] == initial["graph_node_count"]
    with GraphStore(index_dir / "graph.lbug") as graph:
        assert all(node["page_id"] != "" and not node["page_id"].endswith(".md") for node in graph.all_nodes())

    # Direct IndexProjector users also get the new revision recorded.
    direct = IndexProjector(settings, index_dir, embedder=embedder, wiki_revision="direct-rev").update()
    assert direct["wiki_revision"] == "direct-rev"
    assert direct["last_update"]["changed_pages"] == []
    assert direct["last_update"]["removed_pages"] == []
