"""用户岗位解析与答案呈现提示。

呈现岗位有三个来源，按优先级排序：

* 由宿主注入的已认证 ASGI ``request.user`` 对象（例如通过 Starlette 的
  ``AuthenticationMiddleware`` 或设置 ``scope["user"]`` 的自定义服务端中间件），
  其资料中带有受支持的岗位，
* 可选的顶层查询体字段 ``user_role``，由客户端选择以表达答案预期的岗位/侧重点，或
* 可选的单用户本地开发设置 ``OKW_USER_ROLE``，作为最终回退。

只读取顶层请求体字段 ``user_role``；嵌套选项、其他请求体键、查询参数和
HTTP 头一律不使用。无效或未知的岗位值会被安全忽略。岗位只调整生成答案的
呈现侧重点；绝不改变权限、法律依据、证据、检索、用户的问题或答案的证据支撑。
绝不从用户的自由文本问题中解析岗位。只有规范化后的岗位 token 及其呈现提示
会发送给模型——绝不发送姓名、警号、凭据或其他资料字段。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

# 各岗位的呈现侧重点。这些提示只描述措辞/组织方式的侧重；
# 不得暗示权限，也不得改变法律结论。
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
    """返回受支持的岗位 token；对空白/未知值返回 ``None``。"""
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
    """答案呈现侧重点的提示词块；无岗位时返回 ``""``。"""
    normalized = normalize_user_role(role)
    if normalized is None:
        return ""
    hint = ROLE_PRESENTATION_HINTS[normalized]
    return (
        "\n答案呈现侧重（岗位："
        f"{normalized}；如可用则源自服务端资料，否则源自用户请求的答案岗位；"
        "仅适用于侧重点和措辞；不得改变法律依据、证据、权限、结论或用户的"
        f"原始问题）：{hint}"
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
    """为服务端用户返回 ``(is_authenticated, normalized_role)``。"""
    if not _is_authenticated(user):
        return False, None
    return True, _role_from_user(user)


def resolve_request_user_role(
    request: Any,
    *,
    requested_role: Any = None,
    fallback_role: Any = None,
) -> str | None:
    """为单个 ASGI 请求解析呈现岗位。

    优先级顺序：

    1. 已认证的 ``request.user`` 所携带的有效岗位
       （由宿主的认证中间件存入 ``request.scope["user"]``）；
    2. 可选的顶层请求体字段 ``user_role``（``requested_role``）；
    3. 可选的本地开发 ``fallback_role``（``OKW_USER_ROLE``）。

    每一步都会忽略无效或未知的值。当没有任何来源给出受支持的岗位时返回 ``None``。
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
