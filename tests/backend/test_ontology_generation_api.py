"""场景驱动候选本体生成、编辑、校验与批准的回归测试。

每个测试使用临时目录与确定性离线 LLM 替身；真实数据目录、活动索引和
已批准本体绝不会被触碰。
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pytest

from okw_backend_test_helpers import make_settings
from backend import ONTOLOGY_VERSION
from backend.api import create_app
from backend.ontology import ENTITY_TYPES, RELATION_SPECS
from backend.ontology_generation import (
    OntologyDocument,
    build_ontology_generation_messages,
    validate_ontology_candidate,
)
from backend.sources import SourceStore


class FakeOntologyLLM:
    """确定性的离线本体生成客户端。"""

    def __init__(self, response: dict[str, Any] | str, *, model: str = "fake-ontology-model") -> None:
        self.response = response
        self.model = model
        self.calls: list[list[dict[str, str]]] = []

    @property
    def info(self) -> dict[str, Any]:
        return {"provider": "fake", "model": self.model, "base_url": "http://fake.invalid/v1"}

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = True,
    ) -> str:
        self.calls.append(messages)
        if isinstance(self.response, str):
            return self.response
        return json.dumps(self.response, ensure_ascii=False)


def sample_generation_payload() -> dict[str, Any]:
    return {
        "name": "居住证办理场景本体",
        "description": "围绕居住证申请业务生成的场景本体。",
        "core_entity_types": ["Scenario", "Procedure", "Concept", "Regulation"],
        "entity_types": [
            {
                "name": "Applicant",
                "label": "申请人",
                "description": "提出居住证申请的个人。",
                "properties": [
                    {
                        "name": "applicant_name",
                        "label": "姓名",
                        "data_type": "string",
                        "description": "",
                        "required": True,
                    },
                    {
                        "name": "residence_years",
                        "label": "居住年限",
                        "data_type": "integer",
                        "description": "",
                        "required": False,
                    },
                ],
            },
            {
                "name": "Application",
                "label": "申请",
                "description": "一次居住证申请记录。",
                "properties": [
                    {
                        "name": "application_status",
                        "label": "申请状态",
                        "data_type": "enum",
                        "description": "",
                        "required": True,
                        "enum_values": ["draft", "submitted", "approved"],
                    }
                ],
            },
            {
                "name": "Material",
                "label": "申请材料",
                "description": "申请所需材料。",
                "properties": [],
            },
        ],
        "relations": [
            {
                "name": "SUBMITS",
                "label": "提交",
                "subject_type": "Applicant",
                "object_type": "Application",
                "description": "申请人提交申请。",
            },
            {
                "name": "REQUIRES_MATERIAL",
                "label": "需要材料",
                "subject_type": "Application",
                "object_type": "Material",
                "description": "申请需要提交材料。",
            },
            {
                "name": "SCENARIO_USES_PROCEDURE",
                "label": "场景涉及流程",
                "subject_type": "Scenario",
                "object_type": "Procedure",
                "description": "复用核心关系。",
            },
        ],
    }


def _make_client(tmp_path: Path, llm: Any | None = None, **settings_overrides: Any):
    settings = make_settings(tmp_path, **settings_overrides)
    source_store = SourceStore(settings)
    source_id = "src_test_ontology_material"
    source_store.extracted_path(source_id).parent.mkdir(parents=True, exist_ok=True)
    source_store.extracted_path(source_id).write_text(
        "申请人提交申请材料，受理机关审核材料完整性并通知补正。",
        encoding="utf-8",
    )
    source_store.meta_path(source_id).write_text(
        json.dumps({
            "source_id": source_id,
            "title": "政务服务办理规范",
            "format": "txt",
            "origin": "local",
            "local_file": f"sources/{source_id}/original.txt",
            "extracted_text": f"sources/{source_id}/extracted.txt",
            "sha256": "test-sha256",
            "imported_at": "2026-12-21T00:00:00Z",
            "parse_status": "failed",
            "ocr_status": "not_needed",
            "errors": [],
            "chunk_count": 0,
            "provision_count": 0,
            "page_count": 0,
        }, ensure_ascii=False),
        encoding="utf-8",
    )
    source_store.save_manifest({
        "schema_version": 1,
        "sources": {
            source_id: {
                "source_id": source_id,
                "title": "政务服务办理规范",
                "parse_status": "failed",
                "chunk_count": 0,
            }
        },
        "jobs": [],
    })
    app = create_app(settings, ontology_llm_client=llm)
    return settings, app, TestClient(app)


def test_generation_prompt_uses_imported_material_as_primary_input():
    messages = build_ontology_generation_messages(
        "窗口办理申请",
        source_materials=[
            {
                "source_id": "src-a",
                "title": "办理规范",
                "text": "受理机关审核申请材料。",
            }
        ],
    )
    assert "导入的业务资料为主要依据" in messages[0]["content"]
    assert "办理规范" in messages[1]["content"]
    assert "受理机关审核申请材料" in messages[1]["content"]
    assert "辅助业务场景描述：窗口办理申请" in messages[1]["content"]


def test_generation_prompt_requires_imported_material():
    with pytest.raises(Exception, match="必须选择至少一份已导入资料"):
        build_ontology_generation_messages("窗口办理申请")


def test_generate_and_edit_leave_active_unchanged_then_approval_activates(tmp_path):
    llm = FakeOntologyLLM(sample_generation_payload())
    settings, app, client = _make_client(tmp_path, llm)
    try:
        initial = client.get("/api/ontology/active")
        assert initial.status_code == 200, initial.text
        initial_body = initial.json()
        assert initial_body["active"] is False
        assert initial_body["ontology"] is None
        assert initial_body["active_ontology_id"] is None
        assert initial_body["core_ontology_version"] == ONTOLOGY_VERSION
        assert initial_body["core_entity_types"] == list(ENTITY_TYPES)
        assert len(initial_body["core_relations"]) == len(RELATION_SPECS)
        active_path = settings.ontologies_path / "active.json"
        assert not active_path.exists()

        scenario = "公安政务服务窗口办理居住证申请"
        generated_response = client.post(
            "/api/ontology/generate",
            json={"scenario": scenario, "name": "居住证办理场景本体"},
        )
        assert generated_response.status_code == 200, generated_response.text
        generated = generated_response.json()
        ontology_id = generated["ontology_id"]
        assert ontology_id.startswith("onto_")
        assert generated["status"] == "pending"
        assert generated["is_active"] is False
        assert generated["validation"] == {"valid": True, "issues": []}
        assert [item["name"] for item in generated["entity_types"]] == [
            "Applicant",
            "Application",
            "Material",
        ]
        assert [item["name"] for item in generated["relations"]] == [
            "SUBMITS",
            "REQUIRES_MATERIAL",
            "SCENARIO_USES_PROCEDURE",
        ]
        assert generated["generated_by"]["model"] == "fake-ontology-model"
        assert generated["generated_by"]["prompt_version"] == "ontology-gen-v1"
        assert generated["source_ids"] == ["src_test_ontology_material"]
        assert llm.calls, "generation should call the configured LLM client"
        assert scenario in llm.calls[0][-1]["content"]
        assert "Applicant" in llm.calls[0][-1]["content"]

        # 生成候选后活动本体仍未改变，候选文件独立保存。
        assert not active_path.exists()
        after_generate = client.get("/api/ontology/active").json()
        assert after_generate["active"] is False
        assert after_generate["ontology"] is None
        candidate_file = settings.ontologies_path / "candidates" / f"{ontology_id}.json"
        assert candidate_file.is_file()
        assert json.loads(candidate_file.read_text(encoding="utf-8"))["status"] == "pending"

        # 编辑候选：新增属性并修改名称，仍然不生效。
        edited_entities = copy.deepcopy(generated["entity_types"])
        edited_entities[0]["label"] = "申请人（人工修订）"
        edited_entities[0]["properties"].append(
            {
                "name": "contact_phone",
                "label": "联系电话",
                "data_type": "string",
                "description": "用于接收办理通知。",
                "required": False,
                "enum_values": [],
            }
        )
        edit_response = client.put(
            f"/api/ontology/candidates/{ontology_id}",
            json={
                "name": "居住证办理场景本体（修订）",
                "scenario": generated["scenario"],
                "description": generated["description"],
                "core_entity_types": generated["core_entity_types"],
                "entity_types": edited_entities,
                "relations": generated["relations"],
                    "source_ids": generated["source_ids"],
            },
        )
        assert edit_response.status_code == 200, edit_response.text
        edited = edit_response.json()
        assert edited["status"] == "pending"
        assert edited["is_active"] is False
        assert edited["name"] == "居住证办理场景本体（修订）"
        assert edited["validation"] == {"valid": True, "issues": []}
        assert any(
            prop["name"] == "contact_phone"
            for prop in edited["entity_types"][0]["properties"]
        )
        assert not active_path.exists()
        assert client.get("/api/ontology/active").json()["active"] is False

        # 显式人工批准后才生效。
        approve_response = client.post(
            f"/api/ontology/candidates/{ontology_id}/approve",
            json={"approved_by": "demo-reviewer"},
        )
        assert approve_response.status_code == 200, approve_response.text
        approved = approve_response.json()
        assert approved["status"] == "approved"
        assert approved["is_active"] is True
        assert approved["approved_by"] == "demo-reviewer"
        assert approved["approved_at"]
        assert approved["validation"] == {"valid": True, "issues": []}
        assert active_path.is_file()

        active = client.get("/api/ontology/active").json()
        assert active["active"] is True
        assert active["active_ontology_id"] == ontology_id
        assert active["ontology"]["ontology_id"] == ontology_id
        assert active["ontology"]["name"] == "居住证办理场景本体（修订）"
        assert active["ontology"]["approved_by"] == "demo-reviewer"
        assert any(
            prop["name"] == "contact_phone"
            for prop in active["ontology"]["entity_types"][0]["properties"]
        )

        listed = client.get("/api/ontology/candidates").json()
        assert listed["active_ontology_id"] == ontology_id
        assert len(listed["items"]) == 1
        assert listed["items"][0]["ontology_id"] == ontology_id
        assert listed["items"][0]["is_active"] is True
        assert listed["items"][0]["status"] == "approved"

        # 已批准并生效的本体只读。
        readonly = client.put(
            f"/api/ontology/candidates/{ontology_id}",
            json={"name": "不应生效的修改"},
        )
        assert readonly.status_code == 409
        assert readonly.json()["error_code"] == "ONTOLOGY_READ_ONLY"
        assert (
            client.get("/api/ontology/active").json()["ontology"]["name"]
            == "居住证办理场景本体（修订）"
        )
    finally:
        app.state.backend.close()


def test_apply_ontology_compiles_and_rebuilds_worktree_index(tmp_path):
    llm = FakeOntologyLLM(sample_generation_payload())
    settings, app, client = _make_client(tmp_path, llm)
    try:
        generated = client.post(
            "/api/ontology/generate", json={"scenario": "需要发布的场景"}
        ).json()
        response = client.post(
            f"/api/ontology/candidates/{generated['ontology_id']}/approve",
            json={"apply": True},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["deployment"]["status"] == "published"
        assert body["deployment"]["compile"]["ok"] is True
        assert body["deployment"]["sync"]["sync"]["status"] == "succeeded"

        active_index = json.loads(
            settings.active_pointer_path.read_text(encoding="utf-8")
        )
        assert active_index["scenario_ontology_id"] == generated["ontology_id"]
        assert active_index["scenario_ontology_version"] == generated["version"]
        assert active_index["ontology_revision"] == generated["ontology_id"]
    finally:
        app.state.backend.close()


def test_invalid_draft_cannot_be_approved_and_active_remains_unchanged(tmp_path):
    llm = FakeOntologyLLM(sample_generation_payload())
    settings, app, client = _make_client(tmp_path, llm)
    try:
        active_path = settings.ontologies_path / "active.json"
        first = client.post(
            "/api/ontology/generate", json={"scenario": "场景 A"}
        ).json()
        first_id = first["ontology_id"]
        first_approve = client.post(
            f"/api/ontology/candidates/{first_id}/approve", json={}
        )
        assert first_approve.status_code == 200, first_approve.text
        active_bytes = active_path.read_bytes()

        second = client.post(
            "/api/ontology/generate", json={"scenario": "场景 B"}
        ).json()
        second_id = second["ontology_id"]
        bad_relations = copy.deepcopy(second["relations"])
        bad_relations.append(
            {
                "name": "ORPHAN_RELATION",
                "label": "孤立关系",
                "subject_type": "Applicant",
                "object_type": "MissingEntity",
                "description": "",
            }
        )
        edited = client.put(
            f"/api/ontology/candidates/{second_id}",
            json={"relations": bad_relations},
        )
        assert edited.status_code == 200, edited.text
        invalid = edited.json()
        assert invalid["status"] == "pending"
        assert invalid["is_active"] is False
        assert invalid["validation"]["valid"] is False
        codes = {issue["code"] for issue in invalid["validation"]["issues"]}
        assert "unknown_relation_type" in codes
        assert active_path.read_bytes() == active_bytes

        rejected = client.post(
            f"/api/ontology/candidates/{second_id}/approve", json={}
        )
        assert rejected.status_code == 422
        rejected_body = rejected.json()
        assert rejected_body["error_code"] == "ONTOLOGY_VALIDATION_FAILED"
        assert any(
            issue["code"] == "unknown_relation_type"
            for issue in rejected_body["details"]["issues"]
        )
        # 活动本体与文件均保持不变，无效候选仍为待审核。
        assert active_path.read_bytes() == active_bytes
        active = client.get("/api/ontology/active").json()
        assert active["ontology"]["ontology_id"] == first_id
        candidate = client.get(f"/api/ontology/candidates/{second_id}").json()
        assert candidate["status"] == "pending"
        assert candidate["is_active"] is False
        assert candidate["validation"]["valid"] is False

        # 修正后可以重新校验并批准生效。
        fixed = client.put(
            f"/api/ontology/candidates/{second_id}",
            json={"relations": second["relations"]},
        )
        assert fixed.status_code == 200, fixed.text
        assert fixed.json()["validation"] == {"valid": True, "issues": []}
        approved = client.post(
            f"/api/ontology/candidates/{second_id}/approve", json={}
        )
        assert approved.status_code == 200, approved.text
        assert approved.json()["is_active"] is True
        assert client.get("/api/ontology/active").json()["ontology"]["ontology_id"] == second_id
    finally:
        app.state.backend.close()


def test_generated_candidate_with_invalid_relation_stays_pending(tmp_path):
    payload = sample_generation_payload()
    payload["relations"].append(
        {
            "name": "BAD_LINK",
            "label": "错误关系",
            "subject_type": "Applicant",
            "object_type": "UnknownThing",
            "description": "",
        }
    )
    llm = FakeOntologyLLM(payload)
    settings, app, client = _make_client(tmp_path, llm)
    try:
        generated = client.post(
            "/api/ontology/generate", json={"scenario": "包含无效关系的场景"}
        )
        assert generated.status_code == 200, generated.text
        body = generated.json()
        assert body["status"] == "pending"
        assert body["validation"]["valid"] is False
        assert any(
            issue["code"] == "unknown_relation_type"
            for issue in body["validation"]["issues"]
        )
        active_path = settings.ontologies_path / "active.json"
        assert not active_path.exists()
        rejected = client.post(
            f"/api/ontology/candidates/{body['ontology_id']}/approve", json={}
        )
        assert rejected.status_code == 422
        assert not active_path.exists()
        assert client.get("/api/ontology/active").json()["active"] is False
    finally:
        app.state.backend.close()


def test_core_relation_must_match_existing_ontology_model(tmp_path):
    payload = sample_generation_payload()
    payload["core_entity_types"].append("Jurisdiction")
    payload["relations"].append(
        {
            "name": "APPLIES_IN",
            "label": "错误复用核心关系",
            "subject_type": "Applicant",
            "object_type": "Jurisdiction",
            "description": "",
        }
    )
    llm = FakeOntologyLLM(payload)
    settings, app, client = _make_client(tmp_path, llm)
    try:
        generated = client.post(
            "/api/ontology/generate", json={"scenario": "核心关系类型不匹配的场景"}
        )
        assert generated.status_code == 200, generated.text
        body = generated.json()
        codes = {issue["code"] for issue in body["validation"]["issues"]}
        assert "core_relation_mismatch" in codes
        rejected = client.post(
            f"/api/ontology/candidates/{body['ontology_id']}/approve", json={}
        )
        assert rejected.status_code == 422
        assert not (settings.ontologies_path / "active.json").exists()
    finally:
        app.state.backend.close()


def test_validate_ontology_candidate_reports_structural_issues():
    doc = OntologyDocument(
        ontology_id="onto_abcdef123456",
        name="",
        scenario="",
        core_entity_types=["UnknownCore", "Concept", "Concept"],
        entity_types=[
            {
                "name": "Regulation",
                "label": "",
                "properties": [
                    {"name": "Bad Name", "label": "", "data_type": "string"},
                    {"name": "status", "label": "状态", "data_type": "enum", "enum_values": []},
                    {"name": "status", "label": "状态2", "data_type": "blob"},
                ],
            },
            {"name": "Regulation", "label": "重复类型", "properties": []},
        ],
        relations=[
            {
                "name": "bad relation",
                "label": "",
                "subject_type": "Regulation",
                "object_type": "MissingType",
            },
            {
                "name": "bad relation",
                "label": "",
                "subject_type": "Regulation",
                "object_type": "Concept",
            },
        ],
    )
    issues = validate_ontology_candidate(doc)
    codes = {issue["code"] for issue in issues}
    assert "missing_name" in codes
    assert "missing_scenario" in codes
    assert "unknown_core_type" in codes
    assert "duplicate_core_type" in codes
    assert "reserved_core_type_name" in codes
    assert "missing_entity_type_label" in codes
    assert "invalid_property_name" in codes
    assert "missing_property_label" in codes
    assert "missing_enum_values" in codes
    assert "duplicate_property" in codes
    assert "invalid_property_data_type" in codes
    assert "duplicate_entity_type" in codes
    assert "invalid_relation_name" in codes
    assert "unknown_relation_type" in codes
    assert "duplicate_relation" in codes


def test_generate_rejects_malformed_llm_response(tmp_path):
    llm = FakeOntologyLLM({"name": "缺少实体与关系"})
    settings, app, client = _make_client(tmp_path, llm)
    try:
        response = client.post(
            "/api/ontology/generate", json={"scenario": "格式错误的场景"}
        )
        assert response.status_code == 422
        assert response.json()["error_code"] == "VALIDATION_FAILED"
        assert "entity_types" in response.json()["detail"]
        assert not (settings.ontologies_path / "candidates").exists()
    finally:
        app.state.backend.close()


def test_generate_requires_llm_configuration(tmp_path):
    settings = make_settings(tmp_path)
    app = create_app(settings)
    client = TestClient(app)
    try:
        response = client.post(
            "/api/ontology/generate", json={"scenario": "未配置 LLM 的场景"}
        )
        assert response.status_code == 503
        assert response.json()["error_code"] == "CONFIGURATION_ERROR"
        assert not (settings.ontologies_path / "active.json").exists()
    finally:
        app.state.backend.close()


def test_candidate_lookup_and_validation_errors(tmp_path):
    llm = FakeOntologyLLM(sample_generation_payload())
    settings, app, client = _make_client(tmp_path, llm)
    try:
        missing = client.get("/api/ontology/candidates/onto_abcdef123456")
        assert missing.status_code == 404
        assert missing.json()["error_code"] == "NOT_FOUND"

        bad_id = client.get("/api/ontology/candidates/not-an-id")
        assert bad_id.status_code == 422
        assert bad_id.json()["field"] == "ontology_id"

        empty_scenario = client.post("/api/ontology/generate", json={"scenario": "  "})
        assert empty_scenario.status_code == 422
        assert empty_scenario.json()["field"] == "scenario"
        assert not llm.calls

        not_object = client.post("/api/ontology/generate", json=["not", "an", "object"])
        assert not_object.status_code == 422
    finally:
        app.state.backend.close()


def test_approved_ontology_can_be_revised_and_approved_versions_can_be_switched(tmp_path):
    llm = FakeOntologyLLM(sample_generation_payload())
    settings, app, client = _make_client(tmp_path, llm)
    try:
        first = client.post(
            "/api/ontology/generate",
            json={"scenario": "居住证办理", "name": "版本一"},
        ).json()
        first_id = first["ontology_id"]
        first_approved = client.post(
            f"/api/ontology/candidates/{first_id}/approve", json={}
        )
        assert first_approved.status_code == 200, first_approved.text

        revision_response = client.post(
            f"/api/ontology/candidates/{first_id}/revise"
        )
        assert revision_response.status_code == 200, revision_response.text
        revision = revision_response.json()
        assert revision["ontology_id"] != first_id
        assert revision["status"] == "pending"
        assert revision["version"] == "0.1.1"
        assert revision["generated_by"]["supersedes_ontology_id"] == first_id
        assert revision["is_active"] is False
        assert client.get("/api/ontology/active").json()["active_ontology_id"] == first_id

        second = client.post(
            "/api/ontology/generate",
            json={"scenario": "案件办理", "name": "版本二"},
        ).json()
        second_approved = client.post(
            f"/api/ontology/candidates/{second['ontology_id']}/approve", json={}
        )
        assert second_approved.status_code == 200, second_approved.text
        switch_back = client.post(f"/api/ontology/candidates/{first_id}/approve", json={})
        assert switch_back.status_code == 200, switch_back.text
        assert client.get("/api/ontology/active").json()["active_ontology_id"] == first_id
        assert len(client.get("/api/ontology/candidates").json()["items"]) == 3
    finally:
        app.state.backend.close()
