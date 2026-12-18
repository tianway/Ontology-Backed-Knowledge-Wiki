"""Integration helpers connecting QA to the shared backend and HTTP contract."""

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
    """Raised when the shared backend cannot be loaded."""


@contextmanager
def _patched_environ(env: Mapping[str, str]) -> Iterator[None]:
    """Temporarily apply a resolved environment mapping for Settings loading."""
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
    """Build the shared backend Settings from an explicit env mapping.

    The shared backend (``backend.backend:LocalBackend``) accepts a
    :class:`backend.config.Settings` instance.  The mapping is applied on top
    of any .env values already resolved by the CLI so explicit overrides win.
    """
    try:
        from backend.config import Settings
    except ImportError as exc:  # pragma: no cover - depends on shared backend
        raise BackendIntegrationError(
            "Cannot import backend.config.Settings required by "
            f"{DEFAULT_BACKEND_FACTORY}: {exc}"
        ) from exc
    try:
        with _patched_environ(env):
            # Environment values resolved by the CLI take precedence over
            # `.env`; letting Settings read `.env` as a fallback also supports
            # direct library callers of load_configured_backend().
            return Settings()
    except Exception as exc:
        raise BackendIntegrationError(
            f"Cannot construct shared backend settings from environment: {exc}"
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
            f"Backend factory must be 'module:callable', got {spec!r}"
        )
    module_name, attr_path = spec.split(":", 1)
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise BackendIntegrationError(f"Cannot import backend module {module_name!r}: {exc}") from exc
    obj: Any = module
    for part in attr_path.split("."):
        if not hasattr(obj, part):
            raise BackendIntegrationError(
                f"Backend factory {spec!r} has no attribute {part!r}"
            )
        obj = getattr(obj, part)
    if not callable(obj):
        raise BackendIntegrationError(f"Backend factory {spec!r} is not callable")
    return obj


def load_shared_backend(
    factory_spec: str | None = None,
    *,
    env: dict[str, str] | None = None,
    **kwargs: Any,
) -> SharedBackendAdapter:
    """Load the shared ontology/source/index backend via a configured factory.

    The factory is a ``module:callable`` string supplied through
    ``--backend-factory`` or ``QA_BACKEND_FACTORY``.  It must return an object
    exposing the shared backend APIs (pages, source chunks, graph query,
    source registry).  Missing configuration produces a clear error.
    """
    env = dict(os.environ if env is None else env)
    spec = factory_spec or env.get("QA_BACKEND_FACTORY") or env.get("OBKW_BACKEND_FACTORY")
    if not spec:
        raise ConfigurationError(
            "No shared backend configured. Set QA_BACKEND_FACTORY='module:function' "
            "(or pass --backend-factory) to a factory returning the shared "
            "ontology/source/index backend."
        )
    return _load_backend_spec(spec, env=env, local_default=False, kwargs=kwargs)


def load_configured_backend(
    factory_spec: str | None = None,
    *,
    env: dict[str, str] | None = None,
    **kwargs: Any,
) -> SharedBackendAdapter:
    """Load an explicitly configured backend, else the local shared backend.

    Uses ``--backend-factory`` / ``QA_BACKEND_FACTORY`` / ``OBKW_BACKEND_FACTORY``
    when provided; otherwise constructs ``backend.backend:LocalBackend`` with
    ``backend.config.Settings`` built from the resolved environment (including
    ``.env`` OKW_* configuration and explicit overrides).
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
