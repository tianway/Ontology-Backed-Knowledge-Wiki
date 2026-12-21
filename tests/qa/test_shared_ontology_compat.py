from __future__ import annotations

from datetime import date

from helpers import FakeLLM
from backend.ontology import (
    Claim,
    EvidenceRef,
    Source,
    SourceLocation,
    Validity,
)
from qa.answer import WikiQAEngine
from qa.backend import SharedBackendAdapter, normalize_graph_fact
from qa.config import QAConfig
from qa.models import QueryRequest


def _shared_source() -> Source:
    return Source(
        id="src-ont-1",
        title="示例共享模型条例",
        official_url="https://example.invalid/ont-1",
        validity_status="effective",
        effective_from=date(2024, 1, 1),
        issuing_authority="示例机关",
    )


def _shared_claim() -> Claim:
    return Claim(
        id="clm_shared_1",
        text="示例共享模型申请应当在五个工作日内提出。",
        evidence=[
            EvidenceRef(
                source_id="src-ont-1",
                provision_number="第一条",
                location=SourceLocation(page=2, heading="第一条"),
                excerpt="示例共享模型申请应当在五个工作日内提出。",
            )
        ],
        validity=Validity(status="effective", effective_from=date(2024, 1, 1)),
    )


class OntologyBackedDuck:
    def __init__(self) -> None:
        self.source = _shared_source()
        self.claim = _shared_claim()

    def index_metadata(self):
        return {"index_version": "idx-ont-1", "wiki_revision": "rev-ont-1"}

    def search_wiki_pages(self, query, *, page_types=None, top_k=5):
        return [
            {
                "page_id": "concepts/shared-concept",
                "title": "示例共享模型申请",
                "page_type": "concept",
                "body": "示例共享模型申请的编译概念页面。",
                "claims": [self.claim],
            }
        ]

    def search_source_chunks(self, query, *, top_k=8, filters=None):
        return [
            {
                "chunk_id": "chunk-ont-1",
                "source_id": "src-ont-1",
                "text": "第一条 示例共享模型申请应当在五个工作日内提出。",
                "location": {"page": 2, "heading": "第一条"},
                "provision_number": "第一条",
            }
        ]

    def graph_query(self, query):
        return {
            "facts": [
                {
                    "subject_id": "proc-1",
                    "subject_type": "Procedure",
                    "relation": "GOVERNED_BY",
                    "object_id": "reg-1",
                    "object_type": "Regulation",
                    "evidence": [self.claim.evidence[0]],
                }
            ]
        }

    def list_sources(self):
        return [self.source]

    def get_source(self, source_id):
        return self.source if source_id == "src-ont-1" else None

    def lookup_provision(self, provision_number, regulation=None):
        return [
            {
                "chunk_id": "chunk-ont-1",
                "source_id": "src-ont-1",
                "text": "第一条 示例共享模型申请应当在五个工作日内提出。",
                "location": {"page": 2, "heading": "第一条"},
                "provision_number": provision_number,
            }
        ]


def test_adapter_consumes_shared_ontology_models_and_enriches_citations():
    adapter = SharedBackendAdapter(OntologyBackedDuck())
    engine = WikiQAEngine(adapter, FakeLLM(), QAConfig())
    answer = engine.answer(
        QueryRequest(question="什么是示例共享模型申请？"),
        today=date(2026, 12, 17),
    )
    assert answer.status == "answered"
    assert answer.index_metadata["index_version"] == "idx-ont-1"
    ev = answer.claims[0].evidence[0]
    assert ev.source_id == "src-ont-1"
    assert ev.regulation_name == "示例共享模型条例"
    assert ev.official_url == "https://example.invalid/ont-1"
    assert ev.provision_number == "第一条"
    assert ev.location == {"page": 2, "heading": "第一条"}
    assert ev.validity is not None and ev.validity.determination == "in_force"
    assert ev.metadata.get("issuing_authority") == "示例机关"


def test_adapter_normalizes_entity_relation_style_graph_facts():
    fact = normalize_graph_fact(
        {
            "subject_id": "proc-1",
            "subject_type": "Procedure",
            "relation": "GOVERNED_BY",
            "object_id": "reg-1",
            "object_type": "Regulation",
            "evidence": [
                {
                    "source_id": "src-ont-1",
                    "provision_number": "第一条",
                    "location": {"page": 2},
                    "excerpt": "示例条文",
                }
            ],
        }
    )
    assert fact.subject == "proc-1"
    assert fact.object == "reg-1"
    assert fact.relation == "GOVERNED_BY"
    assert fact.evidence[0].source_id == "src-ont-1"
    assert fact.evidence[0].location == {"page": 2}
