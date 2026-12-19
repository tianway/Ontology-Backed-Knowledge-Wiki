"""User-role resolution and answer-presentation hints.

A presentation role may come from three sources, in priority order:

* an authenticated ASGI ``request.user`` object injected by the host
  (for example through Starlette's ``AuthenticationMiddleware`` or a custom
  server-side middleware setting ``scope["user"]``) that carries a supported
  role in its profile,
* the optional top-level query-body field ``user_role`` selected by the
  client to express the answer's intended role/emphasis, or
* the optional single-user local development setting ``OKW_USER_ROLE`` used
  as the final fallback.

Only the top-level body field ``user_role`` is consulted; nested options,
other body keys, query parameters and HTTP headers are never used.  Invalid or
unknown role values are ignored safely.  The role only adjusts the
presentation emphasis of a generated answer; it never changes permissions,
legal basis, evidence, retrieval, the user's question, or answer grounding.
The user's free-text question is never parsed for a role.  Only the normalized
role token and its presentation hint are sent to the model - never names,
police numbers, credentials or other profile fields.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

# Presentation emphasis per role.  These hints describe wording/organization
# focus only; they must not imply permissions or alter legal conclusions.
ROLE_PRESENTATION_HINTS: dict[str, str] = {
    "police_office_staff": "综合内勤/办公室岗位：侧重条文要点、办理时限和文书流转的简明梳理。",
    "police_case_leader": "案件负责人岗位：侧重审批把关要点、期限节点、程序合规和风险提示。",
    "police_legal_review": "法制审核岗位：侧重法律依据、程序合法性、证据与文书审查要点。",
    "frontline_police": "一线执法岗位：侧重现场处置步骤、适用条件和注意事项。",
    "traffic_police": "交通警察岗位：侧重道路交通执法程序、现场处置和办理时限。",
    "public_security_service_window": "公安政务服务窗口岗位：侧重一次性告知、材料清单、受理条件和办理流程。",
    "public_information_officer": "政务公开/信息岗位：侧重公开依据、公开范围、答复口径和办理流程。",
    "government_data_officer": "政务数据岗位：侧重数据共享、数据安全与合规要求。",
    "police_procurement": "警务采购岗位：侧重采购程序、合规要求和风险提示。",
    "police_training": "警务培训岗位：侧重教学化归纳、要点清单和案例讲解。",
    "police_legal_supervision": "执法监督岗位：侧重监督依据、程序纠错和责任边界。",
    "public_security_licensing": "公安行政许可岗位：侧重许可条件、受理审查、决定期限和告知义务。",
    "police_case_handler": "案件办理岗位：侧重办理步骤、取证要求、期限节点和文书要求。",
}

USER_ROLES: frozenset[str] = frozenset(ROLE_PRESENTATION_HINTS)


def normalize_user_role(value: Any) -> str | None:
    """Return a supported role token, or ``None`` for blank/unknown values."""
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower()
    if normalized in USER_ROLES:
        return normalized
    return None


def role_presentation_hint(role: Any) -> str | None:
    normalized = normalize_user_role(role)
    if normalized is None:
        return None
    return ROLE_PRESENTATION_HINTS[normalized]


def role_presentation_block(role: Any) -> str:
    """Prompt block for the answer presentation focus, or ``""`` without a role."""
    normalized = normalize_user_role(role)
    if normalized is None:
        return ""
    hint = ROLE_PRESENTATION_HINTS[normalized]
    return (
        "\nAnswer presentation focus (role: "
        f"{normalized}; derived from the server-side profile when available or the "
        "user's requested answer role; applies ONLY to emphasis and wording; do not "
        "change legal basis, evidence, permissions, conclusions, or the user's "
        f"original question): {hint}"
    )


def _is_authenticated(user: Any) -> bool:
    if user is None:
        return False
    if isinstance(user, Mapping):
        value = user.get("is_authenticated", False)
    else:
        value = getattr(user, "is_authenticated", False)
    if callable(value):
        try:
            value = value()
        except Exception:
            return False
    return bool(value)


def _safe_getattr(obj: Any, name: str) -> Any:
    try:
        return getattr(obj, name, None)
    except Exception:
        return None


def _role_from_profile(profile: Any) -> str | None:
    if profile is None:
        return None
    if isinstance(profile, Mapping):
        for key in ("role", "user_role"):
            role = normalize_user_role(profile.get(key))
            if role is not None:
                return role
        return None
    for attr in ("role", "user_role"):
        role = normalize_user_role(_safe_getattr(profile, attr))
        if role is not None:
            return role
    return None


def _role_from_user(user: Any) -> str | None:
    if user is None:
        return None
    if isinstance(user, Mapping):
        for key in ("role", "user_role"):
            role = normalize_user_role(user.get(key))
            if role is not None:
                return role
        for nested_key in ("profile", "claims"):
            role = _role_from_profile(user.get(nested_key))
            if role is not None:
                return role
        return None
    for attr in ("role", "user_role"):
        role = normalize_user_role(_safe_getattr(user, attr))
        if role is not None:
            return role
    for nested_attr in ("profile", "claims"):
        role = _role_from_profile(_safe_getattr(user, nested_attr))
        if role is not None:
            return role
    return None


def role_from_authenticated_user(user: Any) -> tuple[bool, str | None]:
    """Return ``(is_authenticated, normalized_role)`` for a server-side user."""
    if not _is_authenticated(user):
        return False, None
    return True, _role_from_user(user)


def resolve_request_user_role(
    request: Any,
    *,
    requested_role: Any = None,
    fallback_role: Any = None,
) -> str | None:
    """Resolve the presentation role for one ASGI request.

    Priority order:

    1. a valid role carried by an authenticated ``request.user``
       (stored in ``request.scope["user"]`` by the host's authentication
       middleware);
    2. the optional top-level body field ``user_role`` (``requested_role``);
    3. the optional local-development ``fallback_role`` (``OKW_USER_ROLE``).

    Invalid or unknown values are ignored at each step.  Returns ``None`` when
    no source yields a supported role.
    """
    scope = getattr(request, "scope", None)
    user = scope.get("user") if isinstance(scope, Mapping) else None
    _, profile_role = role_from_authenticated_user(user)
    if profile_role is not None:
        return profile_role
    requested = normalize_user_role(requested_role)
    if requested is not None:
        return requested
    return normalize_user_role(fallback_role)
