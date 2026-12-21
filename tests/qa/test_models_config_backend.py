from __future__ import annotations

import json
from datetime import date

import pytest

from helpers import make_backend
from qa.backend import SharedBackendAdapter, normalize_chunk, normalize_validity, normalize_wiki_page
from qa.config import ConfigurationError, ModelConfig, QAConfig, RetrievalConfig
from qa.llm import OpenAICompatibleClient, build_generation_client
from qa.models import (
    EvaluationEvidenceSpec,
    EvaluationQuestion,
    Evidence,
    GraphQuery,
    ValidityInfo,
)


def test_model_config_validation_reports_missing_env_vars():
    config = ModelConfig.from_env({})
    with pytest.raises(ConfigurationError) as exc:
        config.validate()
    message = str(exc.value)
    assert "QA_LLM_BASE_URL" in message
    assert "QA_LLM_MODEL" in message
    assert "QA_LLM_API_KEY" in message


def test_model_config_allows_local_endpoint_without_key_and_parses_env():
    config = ModelConfig.from_env(
        {
            "QA_LLM_BASE_URL": "http://localhost:11434/v1",
            "QA_LLM_MODEL": "local-model",
            "QA_LLM_TEMPERATURE": "0.2",
            "QA_LLM_MAX_TOKENS": "512",
        }
    )
    config.validate()
    assert config.temperature == 0.2
    assert config.max_tokens == 512
    described = config.describe()
    assert "api_key" not in described
    client = build_generation_client(config)
    assert client.info["model"] == "local-model"


def test_model_config_parses_reasoning_effort_and_sends_reasoning_payload(monkeypatch):
    config = ModelConfig.from_env(
        {
            "QA_LLM_BASE_URL": "http://localhost:11434/v1",
            "QA_LLM_MODEL": "local-model",
            "QA_LLM_REASONING_EFFORT": "LOW",
        }
    )
    assert config.reasoning_effort == "low"
    assert config.describe()["reasoning_effort"] == "low"

    captured: dict[str, object] = {}

    class _FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(
                {
                    "choices": [
                        {"message": {"content": "{\"summary\": \"ok\"}"}, "finish_reason": "stop"}
                    ],
                    "usage": {},
                }
            ).encode("utf-8")

    def fake_urlopen(request, timeout=None):
        captured["body"] = json.loads(request.data.decode("utf-8"))
        return _FakeResponse()

    monkeypatch.setattr("qa.llm.urllib.request.urlopen", fake_urlopen)
    client = build_generation_client(config)
    client.generate([{"role": "user", "content": "hi"}], json_mode=False)
    assert captured["body"]["reasoning"] == {"effort": "low"}

    with pytest.raises(ConfigurationError, match="推理强度"):
        ModelConfig.from_env({"QA_LLM_REASONING_EFFORT": "turbo"})


def test_model_config_requires_key_for_remote_endpoint():
    config = ModelConfig.from_env(
        {
            "QA_LLM_BASE_URL": "https://api.example.invalid/v1",
            "QA_LLM_MODEL": "remote-model",
        }
    )
    with pytest.raises(ConfigurationError, match="QA_LLM_API_KEY"):
        config.validate()


def test_qa_config_reads_retrieval_and_embedding_env():
    config = QAConfig.from_env(
        {
            "QA_RETRIEVAL_TOP_K": "5",
            "QA_BASELINE_CHUNK_SIZE": "400",
            "QA_BASELINE_CHUNK_OVERLAP": "50",
            "QA_EMBED_BASE_URL": "http://localhost:9000/v1",
            "QA_EMBED_MODEL": "embed-model",
        }
    )
    assert config.retrieval.top_k == 5
    assert config.retrieval.baseline_chunk_size == 400
    assert config.retrieval.baseline_chunk_overlap == 50
    assert config.embedding.model == "embed-model"
    assert config.embedding.base_url == "http://localhost:9000/v1"


def test_openai_client_refuses_invalid_config():
    with pytest.raises(ConfigurationError):
        OpenAICompatibleClient(ModelConfig())


def test_normalize_validity_and_chunk_from_shared_dict_shapes():
    validity = normalize_validity(
        {"validity_status": "effective", "effective_date": "2024年1月1日"}
    )
    assert validity is not None
    assert validity.status == "effective"
    assert validity.effective_from == date(2024, 1, 1)
    chunk = normalize_chunk(
        {
            "id": "c1",
            "document_id": "src-1",
            "content": "示例条文文本",
            "page_number": 3,
            "article": "第二条",
            "title": "示例文件",
            "url": "https://example.invalid/doc",
            "validity_status": "effective",
            "effective_from": "2024-01-01",
        }
    )
    assert chunk.source_id == "src-1"
    assert chunk.text == "示例条文文本"
    assert chunk.location["page_number"] == 3
    assert chunk.provision_number == "第二条"
    assert chunk.official_url == "https://example.invalid/doc"
    assert chunk.validity and chunk.validity.effective_from == date(2024, 1, 1)


def test_normalize_wiki_page_extracts_claims_and_default_evidence():
    page = normalize_wiki_page(
        {
            "id": "concept-1",
            "title": "示例概念",
            "type": "Concept",
            "content": "示例概念正文，参见 [[other-page]]。",
            "frontmatter": {
                "source_id": "src-1",
                "official_url": "https://example.invalid/src-1",
                "provision_number": "第一条",
                "effective_from": "2024-01-01",
                "validity_status": "effective",
            },
        }
    )
    assert page.page_type == "concept"
    assert page.wikilinks == ["other-page"]
    assert page.claims
    assert page.claims[0].evidence
    assert page.claims[0].evidence[0].source_id == "src-1"
    assert page.claims[0].evidence[0].provision_number == "第一条"


class DuckBackend:
    def __init__(self) -> None:
        self.graph_queries: list[object] = []

    def index_metadata(self):
        return {"index_revision": "idx-duck", "wiki_revision": "rev-duck"}

    def search_pages(self, query, page_types=None, top_k=5):
        return [
            {
                "page_id": "concept-duck",
                "title": "示例鸭子概念",
                "type": "concept",
                "body": "示例鸭子概念正文",
                "claims": [
                    {
                        "id": "duck-claim",
                        "text": "示例鸭子概念主张",
                        "evidence": [
                            {
                                "source_id": "src-duck",
                                "regulation_name": "示例鸭子条例",
                                "provision_number": "第一条",
                                "official_url": "https://example.invalid/duck",
                                "excerpt": "示例鸭子概念主张",
                            }
                        ],
                    }
                ],
            }
        ][:top_k]

    def search_chunks(self, query, top_k=8, scope=None, filters=None):
        if scope == "wiki":
            return []
        return [
            {
                "chunk_id": "duck-chunk-1",
                "source_id": "src-duck",
                "text": "示例鸭子条文",
                "location": {"page": 2},
                "source_title": "示例鸭子条例",
                "provision_number": "第一条",
                "official_url": "https://example.invalid/duck",
                "score": 0.8,
            }
        ][:top_k]

    def query_graph(self, query):
        self.graph_queries.append(query)
        return {
            "facts": [
                {
                    "subject": query.entity,
                    "relation": "has_provision",
                    "object": "第一条",
                    "evidence": [
                        {
                            "source_id": "src-duck",
                            "regulation_name": "示例鸭子条例",
                            "provision_number": "第一条",
                            "official_url": "https://example.invalid/duck",
                            "excerpt": "示例鸭子条文",
                        }
                    ],
                }
            ]
        }

    def list_sources(self):
        return [{"id": "src-duck", "title": "示例鸭子条例"}]

    def get_source(self, source_id):
        return {"id": source_id, "title": "示例鸭子条例"} if source_id == "src-duck" else None

    def lookup_provision(self, provision_number, regulation=None):
        return [{"id": "duck-chunk-1", "source_id": "src-duck", "text": "示例鸭子条文"}]


def test_shared_backend_adapter_normalizes_duck_typed_backend():
    adapter = SharedBackendAdapter(DuckBackend())
    assert adapter.index_metadata()["wiki_revision"] == "rev-duck"
    pages = adapter.search_wiki_pages("示例鸭子", page_types=["concept"], top_k=2)
    assert len(pages) == 1
    assert pages[0].page_id == "concept-duck"
    assert pages[0].claims[0].evidence[0].official_url == "https://example.invalid/duck"
    source_chunks = adapter.search_source_chunks("示例鸭子", top_k=3)
    assert len(source_chunks) == 1
    assert source_chunks[0].source_id == "src-duck"
    assert source_chunks[0].location == {"page": 2}
    result = adapter.graph_query(GraphQuery(query_type="relations", entity="示例鸭子条例"))
    assert result.facts
    assert adapter.backend.graph_queries[0].entity == "示例鸭子条例"
    assert adapter.lookup_provision("第一条")[0].source_id == "src-duck"
    assert adapter.get_source("src-duck")["title"] == "示例鸭子条例"


def test_in_memory_backend_graph_multi_hop_and_provision_lookup():
    backend = make_backend()
    result = backend.graph_query(GraphQuery(query_type="multi_hop", entity="示例办理流程", hops=2))
    triples = {(f.subject, f.relation, f.object) for f in result.facts}
    assert ("示例办理流程", "requires", "示例申请表") in triples
    assert ("示例申请表", "filed_with", "示例受理机关") in triples
    chunks = backend.lookup_provision("第一条", regulation="示例现行条例")
    assert len(chunks) == 1
    assert chunks[0].source_id == "src-new"


def test_evaluation_question_model_validation_and_cross_document_count():
    with pytest.raises(Exception):
        EvaluationQuestion(
            id="q1",
            question="示例问题",
            category="provision_lookup",
            expected_answer="示例答案",
            review_status="approved",
        )
    question = EvaluationQuestion(
        id="q2",
        question="跨文档问题",
        category="cross_document",
        expected_answer="示例答案",
        is_cross_document=True,
        expected_evidence=[
            EvaluationEvidenceSpec(source_id="src-a"),
            EvaluationEvidenceSpec(source_id="src-b"),
        ],
        review_status="pending",
    )
    assert question.expected_cross_document_count == 2
    assert question.review_status == "pending"


def test_shared_config_okw_aliases_are_supported():
    config = QAConfig.from_env(
        {
            "OKW_LLM_BASE_URL": "http://localhost:11434/v1",
            "OKW_LLM_MODEL": "okw-model",
            "OKW_EMBEDDING_BASE_URL": "http://localhost:9000/v1",
            "OKW_EMBEDDING_MODEL": "okw-embed",
        }
    )
    assert config.llm.base_url == "http://localhost:11434/v1"
    assert config.llm.model == "okw-model"
    assert config.embedding.base_url == "http://localhost:9000/v1"
    assert config.embedding.model == "okw-embed"
    config.llm.validate()


def test_normalize_wiki_page_applies_frontmatter_conflict_groups():
    page = normalize_wiki_page(
        {
            "id": "concept-conflict",
            "title": "示例冲突页面",
            "type": "concept",
            "body": "示例冲突正文",
            "frontmatter": {
                "claims": [
                    {
                        "id": "c1",
                        "text": "期限为十日",
                        "evidence": [
                            {"source_id": "s1", "provision_number": "第一条", "location": {"page": 1}}
                        ],
                    },
                    {
                        "id": "c2",
                        "text": "期限为二十日",
                        "evidence": [
                            {"source_id": "s2", "provision_number": "第一条", "location": {"page": 1}}
                        ],
                    },
                ],
                "conflicts": [
                    {
                        "id": "deadline",
                        "claim_ids": ["c1", "c2"],
                        "description": "Sources disagree on the deadline.",
                    }
                ],
            },
        }
    )
    assert page.claims[0].conflict_group == "deadline"
    assert page.claims[1].conflict_group == "deadline"
    assert page.claims[0].metadata["conflict_description"] == "Sources disagree on the deadline."
    from qa.retrieval import detect_conflicts

    conflicts = detect_conflicts(page.claims)
    assert len(conflicts) == 1
    assert conflicts[0].description == "Sources disagree on the deadline."


def test_evidence_location_helpers():
    ev = Evidence(
        source_id="s1",
        regulation_name="示例条例",
        provision_number="第三条",
        official_url="https://example.invalid/s1",
        excerpt="示例摘录",
        location={"page": 2, "heading": "第三章"},
    )
    assert ev.display_title() == "示例条例"
    assert "第三条" in ev.location_text()
    assert "page 2" in ev.location_text()
    assert ev.has_location() is True
    assert Evidence(source_id="s1").has_location() is False
