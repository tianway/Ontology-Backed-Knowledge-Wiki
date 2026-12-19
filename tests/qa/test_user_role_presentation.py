"""Regressions for user-role presentation hints.

All legal-looking text here is an invented synthetic fixture used only to test
plumbing; it is NOT real legal source material.

Role priority under test:
* a valid role on a host-injected authenticated ASGI ``request.user`` profile;
* otherwise the optional top-level query-body field ``user_role``;
* otherwise the optional single-user local development ``OKW_USER_ROLE``
  fallback;
* otherwise no role hint at all.

Invalid/unknown values are ignored safely; non-top-level body keys, query
parameters, headers and free-text identity claims are never used as a role.
The role only changes answer presentation emphasis in the prompt; it never
changes retrieval, evidence, citations, the user's question, or answer
grounding.  Only the normalized role token/hint is sent to the model - never
names, police numbers, credentials or other profile fields.
"""

from __future__ import annotations

import re
import sys
import tempfile
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from starlette.authentication import (
    AuthCredentials,
    AuthenticationBackend,
    SimpleUser,
    UnauthenticatedUser,
)
from starlette.middleware.authentication import AuthenticationMiddleware

_BACKEND_TESTS = Path(__file__).resolve().parents[1] / "backend"
if str(_BACKEND_TESTS) not in sys.path:
    sys.path.insert(0, str(_BACKEND_TESTS))

from helpers import (  # noqa: E402
    FakeLLM,
    HashingEmbedder,
    make_backend,
    make_question,
)
from okw_backend_test_helpers import make_settings  # noqa: E402

from backend.api import create_app  # noqa: E402
from backend.config import Settings  # noqa: E402
from qa.answer import VectorRAGEngine, WikiQAEngine  # noqa: E402
from qa.config import QAConfig  # noqa: E402
from qa.evaluate import EvaluationRunner  # noqa: E402
from qa.models import QueryRequest  # noqa: E402
from qa.prompts import SYSTEM_PROMPT  # noqa: E402
from qa.user_role import (  # noqa: E402
    ROLE_PRESENTATION_HINTS,
    USER_ROLES,
    normalize_user_role,
    resolve_request_user_role,
    role_presentation_block,
)

QUESTION = "示例申请期限是多久？"


class _SyntheticUser(SimpleUser):
    """Synthetic signed-in user carrying extra profile fields that must not leak."""

    def __init__(self, role: str | None = "traffic_police") -> None:
        super().__init__("synthetic-user-001")
        self.role = role
        self.police_number = "SYNTHETIC-POLICE-NO-0001"
        self.credential = "SYNTHETIC-CREDENTIAL-DO-NOT-SEND"
        self.full_name = "合成测试姓名"
        self.profile = {"role": role, "full_name": "合成测试姓名"}


class _HeaderRoleAuthBackend(AuthenticationBackend):
    """Synthetic host authentication standing in for a real login service."""

    def __init__(self) -> None:
        self.next_user: Any = _SyntheticUser()
        self.authenticated = True

    async def authenticate(self, conn):
        if not self.authenticated:
            return None
        return AuthCredentials(["authenticated"]), self.next_user


def _make_client(
    *,
    settings_role: str | None = None,
    authenticated: bool = True,
    user_role: str | None = "traffic_police",
    llm: FakeLLM | None = None,
    backend: Any | None = None,
):
    tmp = tempfile.TemporaryDirectory()
    root = Path(tmp.name)
    (root / "data").mkdir(exist_ok=True)
    settings = make_settings(root, user_role=settings_role)
    fake_llm = llm or FakeLLM()
    app = create_app(
        settings,
        backend=backend or make_backend(),
        llm_client=fake_llm,
    )
    auth_backend = _HeaderRoleAuthBackend()
    auth_backend.authenticated = authenticated
    if user_role is not None or authenticated:
        auth_backend.next_user = _SyntheticUser(user_role)
    # The host injects the authenticated user through Starlette's standard
    # AuthenticationMiddleware; the app only reads scope["user"].
    app.add_middleware(AuthenticationMiddleware, backend=auth_backend)
    client = TestClient(app)
    return tmp, client, fake_llm, auth_backend


def _prompt_user_content(llm: FakeLLM, index: int = -1) -> str:
    return llm.calls[index][-1]["content"]


def _role_line(content: str) -> str:
    lines = [line for line in content.splitlines() if line.startswith("Answer presentation focus")]
    return lines[0] if lines else ""


def test_supported_roles_are_exactly_the_documented_set():
    assert USER_ROLES == {
        "police_office_staff",
        "police_case_leader",
        "police_legal_review",
        "frontline_police",
        "traffic_police",
        "public_security_service_window",
        "public_information_officer",
        "government_data_officer",
        "police_procurement",
        "police_training",
        "police_legal_supervision",
        "public_security_licensing",
        "police_case_handler",
    }
    assert set(ROLE_PRESENTATION_HINTS) == USER_ROLES
    for role in USER_ROLES:
        assert normalize_user_role(role) == role
        assert normalize_user_role(f"  {role.upper()} ") == role
        block = role_presentation_block(role)
        assert role in block
        assert "applies ONLY to emphasis and wording" in block
    for invalid in (None, "", "   ", "admin", "superuser", "police", 123, ["traffic_police"]):
        assert normalize_user_role(invalid) is None
        assert role_presentation_block(invalid) == ""


def test_role_resolution_priority_and_invalid_values():
    class _Req:
        def __init__(self, scope):
            self.scope = scope

    # Fallback (OKW_USER_ROLE) is used only when no higher-priority role exists.
    assert resolve_request_user_role(_Req({}), fallback_role="traffic_police") == "traffic_police"
    assert resolve_request_user_role(_Req({"user": UnauthenticatedUser()}), fallback_role="traffic_police") == "traffic_police"
    assert resolve_request_user_role(_Req({})) is None
    # Body requested_role sits between the authenticated profile and fallback.
    assert resolve_request_user_role(
        _Req({}), requested_role="police_training", fallback_role="traffic_police"
    ) == "police_training"
    assert resolve_request_user_role(
        _Req({"user": UnauthenticatedUser()}),
        requested_role="police_training",
        fallback_role="traffic_police",
    ) == "police_training"
    # Authenticated profile role wins over the body role and fallback.
    assert resolve_request_user_role(
        _Req({"user": _SyntheticUser("police_training")}),
        requested_role="traffic_police",
        fallback_role="public_security_licensing",
    ) == "police_training"
    # Authenticated profile without a valid role falls back to body, then OKW.
    assert resolve_request_user_role(
        _Req({"user": _SyntheticUser(None)}),
        requested_role="traffic_police",
        fallback_role="public_security_licensing",
    ) == "traffic_police"
    assert resolve_request_user_role(
        _Req({"user": _SyntheticUser("not_a_role")}),
        requested_role="traffic_police",
        fallback_role="public_security_licensing",
    ) == "traffic_police"
    assert resolve_request_user_role(
        _Req({"user": _SyntheticUser(None)}), fallback_role="traffic_police"
    ) == "traffic_police"
    assert resolve_request_user_role(
        _Req({"user": _SyntheticUser("not_a_role")}), fallback_role="traffic_police"
    ) == "traffic_police"
    # Invalid requested values are ignored safely.
    for invalid in ("not_a_role", "", "   ", 123, ["traffic_police"], {"role": "traffic_police"}):
        assert resolve_request_user_role(
            _Req({}), requested_role=invalid, fallback_role="traffic_police"
        ) == "traffic_police"
        assert resolve_request_user_role(_Req({}), requested_role=invalid) is None
    # A mapping user (equivalent server-side profile) works as well.
    assert resolve_request_user_role(
        _Req({"user": {"is_authenticated": True, "role": "police_legal_review"}})
    ) == "police_legal_review"


def test_okw_user_role_setting_is_optional_and_normalized():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "data").mkdir()
        assert Settings(_env_file=None, repo_root=root, data_dir=Path("data")).user_role is None
        explicit = Settings(
            _env_file=None, repo_root=root, data_dir=Path("data"), user_role=" Traffic_Police "
        )
        assert explicit.user_role == "traffic_police"
        env_settings = Settings(
            _env_file=None,
            repo_root=root,
            data_dir=Path("data"),
            **{"OKW_USER_ROLE": "police_training"},
        )
        assert env_settings.user_role == "police_training"
        assert any("OKW_USER_ROLE" in w for w in env_settings.config_warnings())


@pytest.mark.parametrize("path", ["/api/query", "/api/ask"])
def test_authenticated_request_user_role_is_sent_to_model_for_query_and_ask(path):
    tmp, client, llm, _ = _make_client(user_role="police_legal_review")
    try:
        response = client.post(path, json={"question": QUESTION})
    finally:
        tmp.cleanup()
    assert response.status_code == 200, response.text
    content = _prompt_user_content(llm)
    assert "Answer presentation focus (role: police_legal_review;" in content
    assert ROLE_PRESENTATION_HINTS["police_legal_review"] in content
    # Prompt structure and question are unchanged; only the role hint is added.
    assert llm.calls[0][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert f"Question: {QUESTION}" in content
    assert "Evidence (cite these IDs only)" in content
    assert "Produce the JSON answer now." in content
    # Profile details never leave the server.
    for secret in ("synthetic-user-001", "SYNTHETIC-POLICE-NO-0001", "SYNTHETIC-CREDENTIAL-DO-NOT-SEND", "合成测试姓名"):
        assert secret not in content
        assert secret not in response.text


def test_anonymous_without_config_keeps_original_prompt_and_answer():
    tmp, client, llm, _ = _make_client(authenticated=False, user_role=None)
    try:
        response = client.post("/api/query", json={"question": QUESTION})
    finally:
        tmp.cleanup()
    assert response.status_code == 200, response.text
    content = _prompt_user_content(llm)
    assert "Answer presentation focus" not in content
    assert "Approach: wiki_ssot" in content
    query_date_line = re.search(
        r"^Query date: (\d{4}-\d{2}-\d{2}) \(current validity requested\)$",
        content,
        flags=re.MULTILINE,
    )
    assert query_date_line is not None


def test_anonymous_with_okw_user_role_uses_local_dev_fallback():
    tmp, client, llm, _ = _make_client(
        settings_role="public_security_service_window",
        authenticated=False,
        user_role=None,
    )
    try:
        response = client.post("/api/query", json={"question": QUESTION})
    finally:
        tmp.cleanup()
    assert response.status_code == 200, response.text
    content = _prompt_user_content(llm)
    assert "Answer presentation focus (role: public_security_service_window;" in content


def test_authenticated_user_role_overrides_local_dev_fallback():
    tmp, client, llm, _ = _make_client(
        settings_role="public_security_service_window",
        authenticated=True,
        user_role="traffic_police",
    )
    try:
        response = client.post("/api/query", json={"question": QUESTION})
    finally:
        tmp.cleanup()
    assert response.status_code == 200, response.text
    content = _prompt_user_content(llm)
    assert "Answer presentation focus (role: traffic_police;" in content
    assert "public_security_service_window" not in content


@pytest.mark.parametrize("path", ["/api/query", "/api/ask"])
def test_body_user_role_is_used_for_anonymous_requests(path):
    tmp, client, llm, _ = _make_client(authenticated=False, user_role=None)
    try:
        response = client.post(
            path, json={"question": QUESTION, "user_role": "  Police_Training "}
        )
    finally:
        tmp.cleanup()
    assert response.status_code == 200, response.text
    content = _prompt_user_content(llm)
    assert "Answer presentation focus (role: police_training;" in content
    assert ROLE_PRESENTATION_HINTS["police_training"] in content
    assert f"Question: {QUESTION}" in content
    assert llm.calls[0][0] == {"role": "system", "content": SYSTEM_PROMPT}


def test_authenticated_profile_role_overrides_body_user_role():
    tmp, client, llm, _ = _make_client(authenticated=True, user_role="police_case_handler")
    try:
        response = client.post(
            "/api/query",
            json={"question": QUESTION, "user_role": "police_training"},
        )
    finally:
        tmp.cleanup()
    assert response.status_code == 200, response.text
    content = _prompt_user_content(llm)
    assert "Answer presentation focus (role: police_case_handler;" in content
    assert "police_training" not in content


def test_authenticated_profile_without_valid_role_falls_back_to_body_role():
    tmp, client, llm, auth_backend = _make_client(authenticated=True, user_role=None)
    try:
        auth_backend.next_user = _SyntheticUser(None)
        first = client.post(
            "/api/query", json={"question": QUESTION, "user_role": "police_training"}
        )
        auth_backend.next_user = _SyntheticUser("not_a_role")
        second = client.post(
            "/api/ask", json={"question": QUESTION, "user_role": "frontline_police"}
        )
    finally:
        tmp.cleanup()
    assert first.status_code == second.status_code == 200
    first_content = _prompt_user_content(llm, 0)
    second_content = _prompt_user_content(llm, 1)
    assert "Answer presentation focus (role: police_training;" in first_content
    assert "Answer presentation focus (role: frontline_police;" in second_content
    for secret in (
        "synthetic-user-001",
        "SYNTHETIC-POLICE-NO-0001",
        "SYNTHETIC-CREDENTIAL-DO-NOT-SEND",
        "合成测试姓名",
    ):
        for content in (first_content, second_content):
            assert secret not in content
        assert secret not in first.text
        assert secret not in second.text


@pytest.mark.parametrize(
    "value",
    [None, "", "   ", "admin", "not_a_role", 123, ["traffic_police"], {"role": "traffic_police"}, True],
)
def test_invalid_body_user_role_is_safely_ignored(value):
    tmp, client, llm, _ = _make_client(authenticated=False, user_role=None)
    try:
        response = client.post(
            "/api/query", json={"question": QUESTION, "user_role": value}
        )
    finally:
        tmp.cleanup()
    assert response.status_code == 200, response.text
    content = _prompt_user_content(llm)
    assert "Answer presentation focus" not in content
    assert "admin" not in content
    assert "not_a_role" not in content
    assert response.json()["question"] == QUESTION


def test_invalid_body_user_role_falls_back_to_okw_default():
    tmp, client, llm, _ = _make_client(
        settings_role="public_security_service_window",
        authenticated=False,
        user_role=None,
    )
    try:
        response = client.post(
            "/api/query", json={"question": QUESTION, "user_role": "admin"}
        )
    finally:
        tmp.cleanup()
    assert response.status_code == 200, response.text
    content = _prompt_user_content(llm)
    assert "Answer presentation focus (role: public_security_service_window;" in content
    assert "admin" not in content


def test_body_user_role_overrides_okw_fallback():
    tmp, client, llm, _ = _make_client(
        settings_role="public_security_service_window",
        authenticated=False,
        user_role=None,
    )
    try:
        response = client.post(
            "/api/query", json={"question": QUESTION, "user_role": "traffic_police"}
        )
    finally:
        tmp.cleanup()
    assert response.status_code == 200, response.text
    content = _prompt_user_content(llm)
    assert "Answer presentation focus (role: traffic_police;" in content
    assert "public_security_service_window" not in content


def test_body_role_nested_options_query_and_headers_are_not_role_sources():
    tmp, client, llm, _ = _make_client(authenticated=False, user_role=None)
    try:
        response = client.post(
            "/api/query?user_role=police_training&role=police_training",
            json={
                "question": QUESTION,
                "role": "police_training",
                "user": {"is_authenticated": True, "role": "police_training"},
                "options": {
                    "user_role": "police_training",
                    "role": "police_training",
                    "extra": {"user_role": "police_training"},
                },
            },
            headers={
                "X-User-Role": "police_training",
                "X-Role": "police_training",
                "X-Forwarded-User": "police_training",
            },
        )
    finally:
        tmp.cleanup()
    assert response.status_code == 200, response.text
    content = _prompt_user_content(llm)
    assert "Answer presentation focus" not in content
    assert "police_training" not in content


def test_body_user_role_is_consistent_across_wiki_vector_compare_and_ask():
    tmp, client, llm, _ = _make_client(authenticated=False, user_role=None)
    try:
        ask = client.post(
            "/api/ask",
            json={"question": QUESTION, "user_role": "police_case_leader"},
        )
        vector = client.post(
            "/api/query",
            json={
                "question": QUESTION,
                "mode": "vector_baseline",
                "user_role": "police_case_leader",
            },
        )
        compare = client.post(
            "/api/query",
            json={
                "question": QUESTION,
                "mode": "compare",
                "user_role": "police_case_leader",
            },
        )
        include = client.post(
            "/api/query",
            json={
                "question": QUESTION,
                "mode": "wiki",
                "include_comparison": True,
                "user_role": "police_case_leader",
            },
        )
    finally:
        tmp.cleanup()
    assert ask.status_code == vector.status_code == compare.status_code == include.status_code == 200
    # ask (1) + vector (1) + compare (2) + include_comparison (2)
    assert len(llm.calls) == 6
    for call in llm.calls:
        assert call[0] == {"role": "system", "content": SYSTEM_PROMPT}
        assert "Answer presentation focus (role: police_case_leader;" in call[-1]["content"]
    for wiki_call, vector_call in ((llm.calls[2], llm.calls[3]), (llm.calls[4], llm.calls[5])):
        assert _role_line(wiki_call[-1]["content"]) == _role_line(vector_call[-1]["content"])
        assert "Approach: wiki_ssot" in wiki_call[-1]["content"]
        assert "Approach: vector_rag" in vector_call[-1]["content"]


def test_body_role_does_not_change_question_or_retrieval_and_free_text_is_not_parsed():
    self_identified = f"我是一名交警，{QUESTION}"
    tmp, client, llm, _ = _make_client(authenticated=False, user_role=None)
    try:
        plain = client.post("/api/query", json={"question": self_identified})
        with_role = client.post(
            "/api/query",
            json={"question": self_identified, "user_role": "traffic_police"},
        )
    finally:
        tmp.cleanup()
    assert plain.status_code == with_role.status_code == 200
    plain_content = _prompt_user_content(llm, 0)
    role_content = _prompt_user_content(llm, 1)
    # Identity stated only in the free-text question is not parsed as a role.
    assert _role_line(plain_content) == ""
    assert "Answer presentation focus (role: traffic_police;" in role_content
    assert f"Question: {self_identified}" in plain_content
    assert f"Question: {self_identified}" in role_content
    plain_json = plain.json()
    role_json = with_role.json()
    assert plain_json["question"] == role_json["question"] == self_identified
    for key in (
        "answer",
        "status",
        "validity_notice",
        "uncertainty_flags",
        "notices",
        "conflicts",
        "claims",
        "retrieval_trace",
        "prompt_version",
    ):
        assert role_json[key] == plain_json[key], key
    plain_lines = [line for line in plain_content.splitlines() if not line.startswith("Answer presentation focus")]
    role_lines = [line for line in role_content.splitlines() if not line.startswith("Answer presentation focus")]
    assert plain_lines == role_lines


def test_body_roles_do_not_leak_across_sequential_http_requests():
    tmp, client, llm, _ = _make_client(authenticated=False, user_role=None)
    try:
        first = client.post(
            "/api/query", json={"question": QUESTION, "user_role": "traffic_police"}
        )
        second = client.post("/api/query", json={"question": QUESTION})
        third = client.post(
            "/api/query", json={"question": QUESTION, "user_role": "police_procurement"}
        )
        fourth = client.post("/api/ask", json={"question": QUESTION})
    finally:
        tmp.cleanup()
    assert first.status_code == second.status_code == third.status_code == fourth.status_code == 200
    assert "role: traffic_police" in _prompt_user_content(llm, 0)
    assert _role_line(_prompt_user_content(llm, 1)) == ""
    assert "role: police_procurement" in _prompt_user_content(llm, 2)
    assert _role_line(_prompt_user_content(llm, 3)) == ""


def test_role_only_changes_presentation_not_retrieval_evidence_or_question():
    backend = make_backend()
    anon_llm = FakeLLM()
    role_llm = FakeLLM()
    request = QueryRequest(question=QUESTION)
    anon = WikiQAEngine(backend, anon_llm, QAConfig()).answer(request, today=date(2026, 12, 18))
    with_role = WikiQAEngine(backend, role_llm, QAConfig()).answer(
        request, today=date(2026, 12, 18), user_role="traffic_police"
    )
    assert with_role.question == anon.question == QUESTION
    assert with_role.status == anon.status
    assert with_role.summary == anon.summary
    assert with_role.retrieval.retrieval_params == anon.retrieval.retrieval_params
    assert with_role.retrieval.query_plan == anon.retrieval.query_plan
    assert [c.text for c in with_role.claims] == [c.text for c in anon.claims]
    assert [ev.evidence_id for ev in with_role.citations] == [
        ev.evidence_id for ev in anon.citations
    ]
    assert with_role.prompt_version == anon.prompt_version
    # The prompt differs only by the single role-focus line.
    anon_content = _prompt_user_content(anon_llm)
    role_content = _prompt_user_content(role_llm)
    anon_lines = [line for line in anon_content.splitlines() if not line.startswith("Answer presentation focus")]
    role_lines = [line for line in role_content.splitlines() if not line.startswith("Answer presentation focus")]
    assert anon_lines == role_lines
    assert _role_line(role_content)
    assert _role_line(anon_content) == ""


def test_role_passed_identically_to_both_engines_in_compare_and_comparison_modes():
    tmp, client, llm, _ = _make_client(user_role="police_case_leader")
    try:
        compare = client.post(
            "/api/query", json={"question": QUESTION, "mode": "compare"}
        )
        include = client.post(
            "/api/query",
            json={"question": QUESTION, "mode": "wiki", "include_comparison": True},
        )
    finally:
        tmp.cleanup()
    assert compare.status_code == 200, compare.text
    assert include.status_code == 200, include.text
    assert len(llm.calls) == 4
    for call in llm.calls:
        assert call[0] == {"role": "system", "content": SYSTEM_PROMPT}
        assert "Answer presentation focus (role: police_case_leader;" in call[-1]["content"]
    # Same role token for wiki and vector prompts; approaches remain distinct.
    for wiki_call, vector_call in (llm.calls[:2], llm.calls[2:]):
        wiki_line = _role_line(wiki_call[-1]["content"])
        vector_line = _role_line(vector_call[-1]["content"])
        assert wiki_line == vector_line
        assert "Approach: wiki_ssot" in wiki_call[-1]["content"]
        assert "Approach: vector_rag" in vector_call[-1]["content"]
        assert wiki_call[0] == vector_call[0]


def test_role_does_not_leak_across_requests_including_concurrent_requests():
    import threading

    backend = make_backend()
    llm = FakeLLM()
    engine = WikiQAEngine(backend, llm, QAConfig())
    request = QueryRequest(question=QUESTION)

    engine.answer(request, today=date(2026, 12, 18), user_role="traffic_police")
    engine.answer(request, today=date(2026, 12, 18))
    engine.answer(request, today=date(2026, 12, 18), user_role="police_training")
    engine.answer(request, today=date(2026, 12, 18))
    assert "role: traffic_police" in _prompt_user_content(llm, 0)
    assert _role_line(_prompt_user_content(llm, 1)) == ""
    assert "role: police_training" in _prompt_user_content(llm, 2)
    assert _role_line(_prompt_user_content(llm, 3)) == ""
    # Passing a role never mutates engine-level state.
    assert not hasattr(engine, "user_role")

    # Sequential HTTP requests: one authenticated role, one anonymous.
    tmp, client, http_llm, auth_backend = _make_client(
        authenticated=True, user_role="police_legal_supervision"
    )
    try:
        first = client.post("/api/query", json={"question": QUESTION})
        auth_backend.authenticated = False
        second = client.post("/api/query", json={"question": QUESTION})
        auth_backend.authenticated = True
        auth_backend.next_user = _SyntheticUser("frontline_police")
        third = client.post("/api/query", json={"question": QUESTION})
    finally:
        tmp.cleanup()
    assert first.status_code == second.status_code == third.status_code == 200
    assert "role: police_legal_supervision" in _prompt_user_content(http_llm, 0)
    assert _role_line(_prompt_user_content(http_llm, 1)) == ""
    assert "role: frontline_police" in _prompt_user_content(http_llm, 2)

    # Concurrent requests on a shared engine keep their own per-request roles.
    class _BarrierLLM(FakeLLM):
        def __init__(self) -> None:
            super().__init__()
            self._barrier = threading.Barrier(2)
            self._lock = threading.Lock()

        def generate(self, messages, **kwargs):
            if len(messages) and "Answer presentation focus" in messages[-1]["content"]:
                # Wait so both role-bearing requests are in flight together.
                try:
                    self._barrier.wait(timeout=5)
                except threading.BrokenBarrierError:
                    pass
            with self._lock:
                return super().generate(messages, **kwargs)

    barrier_llm = _BarrierLLM()
    shared = WikiQAEngine(backend, barrier_llm, QAConfig())
    errors: list[BaseException] = []

    def worker(role: str) -> None:
        try:
            shared.answer(request, today=date(2026, 12, 18), user_role=role)
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [
        threading.Thread(target=worker, args=("traffic_police",)),
        threading.Thread(target=worker, args=("police_procurement",)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert not errors
    role_lines = [_role_line(call[-1]["content"]) for call in barrier_llm.calls]
    assert any("role: traffic_police" in line for line in role_lines)
    assert any("role: police_procurement" in line for line in role_lines)
    for line in role_lines:
        assert not ("traffic_police" in line and "police_procurement" in line)


def test_vector_engine_accepts_role_without_cross_request_leak():
    backend = make_backend()
    llm = FakeLLM()
    engine = VectorRAGEngine(backend, llm, QAConfig(), embedder=HashingEmbedder())
    request = QueryRequest(question=QUESTION)
    engine.answer(request, today=date(2026, 12, 18), user_role="government_data_officer")
    engine.answer(request, today=date(2026, 12, 18))
    assert "role: government_data_officer" in _prompt_user_content(llm, 0)
    assert _role_line(_prompt_user_content(llm, 1)) == ""


def test_old_callers_without_role_still_work():
    backend = make_backend()
    llm = FakeLLM()
    engine = WikiQAEngine(backend, llm, QAConfig())
    answer = engine.answer(QueryRequest(question=QUESTION), today=date(2026, 12, 18))
    assert answer.status in {"answered", "answered_with_caveats"}
    assert _role_line(_prompt_user_content(llm)) == ""
    assert len(llm.calls[0]) == 2
    assert llm.calls[0][0] == {"role": "system", "content": SYSTEM_PROMPT}


def test_evaluation_supplies_same_simulated_role_to_both_approaches_without_reference_answer():
    backend = make_backend()
    llm = FakeLLM()
    config = QAConfig()
    wiki_engine = WikiQAEngine(backend, llm, config)
    vector_engine = VectorRAGEngine(backend, llm, config, embedder=HashingEmbedder())
    question = make_question(
        metadata={"target_user_role": "public_security_licensing"},
        expected_answer="参考答案-不应发送给模型的期望答案文本。",
    )
    runner = EvaluationRunner(wiki_engine, vector_engine, today=date(2026, 12, 18))
    report = runner.run([question])
    assert {r.approach for r in report.results} == {"wiki_ssot", "vector_rag"}
    assert len(llm.calls) == 2
    role_lines = [_role_line(call[-1]["content"]) for call in llm.calls]
    assert role_lines[0] == role_lines[1]
    assert "role: public_security_licensing" in role_lines[0]
    for call in llm.calls:
        content = call[-1]["content"]
        assert "参考答案-不应发送给模型的期望答案文本" not in content
    for result in report.results:
        assert result.details["simulated_user_role"] == "public_security_licensing"


def test_evaluation_ignores_invalid_role_metadata_and_keeps_legacy_call_shape():
    backend = make_backend()
    llm = FakeLLM()
    config = QAConfig()
    wiki_engine = WikiQAEngine(backend, llm, config)
    vector_engine = VectorRAGEngine(backend, llm, config, embedder=HashingEmbedder())
    question = make_question(metadata={"target_user_role": "not_a_real_role"})
    report = EvaluationRunner(
        wiki_engine, vector_engine, today=date(2026, 12, 18)
    ).run([question])
    assert len(report.results) == 2
    for call in llm.calls:
        assert _role_line(call[-1]["content"]) == ""
    for result in report.results:
        assert result.details["simulated_user_role"] is None
