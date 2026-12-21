"""将 QA 连接到共享后端与 HTTP 契约的集成辅助工具。"""

from __future__ import annotations

import importlib
import inspect
import os
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Mapping

from .backend import SharedBackendAdapter
from .config import ConfigurationError

DEFAULT_BACKEND_FACTORY = "backend.backend:LocalBackend"

_MANAGED_ENV_PREFIXES = (
    "OKW_",
    "QA_",
    "LLM_",
    "OPENAI_",
    "EMBEDDING_",
    "GRAPH_",
    "VECTOR_",
    "OCR_",
    "NEO4J_",
    "GIT_",
    "WIKI_",
    "SOURCES_",
    "OFFICIAL_",
    "API_",
    "VITE_",
    "LOG_",
)


class BackendIntegrationError(RuntimeError):
    """当共享后端无法加载时抛出。"""


@contextmanager
def _patched_environ(env: Mapping[str, str]) -> Iterator[None]:
    """临时应用已解析的环境变量映射，用于加载 Settings。"""
    saved = dict(os.environ)
    try:
        for key in list(os.environ):
            if key.startswith(_MANAGED_ENV_PREFIXES):
                os.environ.pop(key, None)
        for key, value in env.items():
            if value is None:
                continue
            text = str(value)
            if text.strip() == "":
                continue
            os.environ[str(key)] = text
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)


def _build_backend_settings(env: Mapping[str, str]) -> Any:
    """根据显式环境变量映射构建共享后端的 Settings。

    共享后端（``backend.backend:LocalBackend``）接受
    :class:`backend.config.Settings` 实例。该映射会叠加在 CLI 已解析的
    任何 .env 值之上，因此显式覆盖优先生效。
    """
    try:
        from backend.config import Settings
    except ImportError as exc:  # pragma: no cover - 取决于共享后端
        raise BackendIntegrationError(
            "无法导入 "
            f"{DEFAULT_BACKEND_FACTORY} 所需的 backend.config.Settings：{exc}"
        ) from exc
    try:
        with _patched_environ(env):
            # CLI 解析出的环境变量值优先于 `.env`；
            # 允许 Settings 回退读取 `.env`，也支持直接以库方式调用
            # load_configured_backend()。
            return Settings()
    except Exception as exc:
        raise BackendIntegrationError(
            f"无法根据环境变量构建共享后端设置：{exc}"
        ) from exc


def _factory_accepts_settings(factory: Callable[..., Any]) -> bool:
    try:
        signature = inspect.signature(factory)
    except (TypeError, ValueError):
        return False
    return "settings" in signature.parameters


def _invoke_factory(
    factory: Callable[..., Any],
    *,
    settings: Any | None,
    kwargs: dict[str, Any],
) -> Any:
    if kwargs:
        if settings is not None and _factory_accepts_settings(factory):
            return factory(settings=settings, **kwargs)
        return factory(**kwargs)
    try:
        signature = inspect.signature(factory)
    except (TypeError, ValueError):
        return factory(settings) if settings is not None else factory()
    params = list(signature.parameters.values())
    if "settings" in signature.parameters:
        return factory(settings=settings)
    positional_required = [
        p
        for p in params
        if p.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        and p.default is inspect.Parameter.empty
    ]
    has_var_positional = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    if settings is not None and (positional_required or has_var_positional):
        return factory(settings)
    return factory()


def _load_backend_spec(
    spec: str,
    *,
    env: Mapping[str, str],
    local_default: bool,
    kwargs: dict[str, Any],
) -> SharedBackendAdapter:
    factory = _import_factory(spec)
    needs_settings = local_default or _factory_accepts_settings(factory)
    settings = _build_backend_settings(env) if needs_settings else None
    backend = _invoke_factory(factory, settings=settings, kwargs=kwargs)
    return backend if isinstance(backend, SharedBackendAdapter) else SharedBackendAdapter(backend)


def _import_factory(spec: str) -> Callable[..., Any]:
    if ":" not in spec:
        raise BackendIntegrationError(
            f"后端工厂必须为 'module:callable' 形式，实际为 {spec!r}"
        )
    module_name, attr_path = spec.split(":", 1)
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise BackendIntegrationError(f"无法导入后端模块 {module_name!r}：{exc}") from exc
    obj: Any = module
    for part in attr_path.split("."):
        if not hasattr(obj, part):
            raise BackendIntegrationError(
                f"后端工厂 {spec!r} 没有属性 {part!r}"
            )
        obj = getattr(obj, part)
    if not callable(obj):
        raise BackendIntegrationError(f"后端工厂 {spec!r} 不可调用")
    return obj


def load_shared_backend(
    factory_spec: str | None = None,
    *,
    env: dict[str, str] | None = None,
    **kwargs: Any,
) -> SharedBackendAdapter:
    """通过已配置的工厂加载共享的本体/来源/索引后端。

    工厂是通过 ``--backend-factory`` 或 ``QA_BACKEND_FACTORY`` 提供的
    ``module:callable`` 字符串。它必须返回一个对象，暴露共享后端 API
    （页面、来源分块、图查询、来源注册表）。缺少配置时会产生清晰的错误。
    """
    env = dict(os.environ if env is None else env)
    spec = factory_spec or env.get("QA_BACKEND_FACTORY") or env.get("OBKW_BACKEND_FACTORY")
    if not spec:
        raise ConfigurationError(
            "未配置共享后端。请将 QA_BACKEND_FACTORY='module:function' "
            "（或传入 --backend-factory）设置为一个返回共享"
            "本体/来源/索引后端的工厂。"
        )
    return _load_backend_spec(spec, env=env, local_default=False, kwargs=kwargs)


def load_configured_backend(
    factory_spec: str | None = None,
    *,
    env: dict[str, str] | None = None,
    **kwargs: Any,
) -> SharedBackendAdapter:
    """加载显式配置的后端；否则加载本地共享后端。

    若提供了 ``--backend-factory`` / ``QA_BACKEND_FACTORY`` / ``OBKW_BACKEND_FACTORY``
    则使用之；否则以已解析的环境变量（包括 ``.env`` 中的 OKW_* 配置和显式覆盖）
    构建 ``backend.config.Settings``，进而构造 ``backend.backend:LocalBackend``。
    """
    env = dict(os.environ if env is None else env)
    spec = (
        factory_spec
        or env.get("QA_BACKEND_FACTORY")
        or env.get("OBKW_BACKEND_FACTORY")
    )
    if spec:
        return _load_backend_spec(spec, env=env, local_default=False, kwargs=kwargs)
    return _load_backend_spec(
        DEFAULT_BACKEND_FACTORY, env=env, local_default=True, kwargs=kwargs
    )
