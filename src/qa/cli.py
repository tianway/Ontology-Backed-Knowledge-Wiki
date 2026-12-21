"""QA 与评测的命令行入口（``python -m qa.cli``）。"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path
from typing import Any, Mapping, Sequence

from .answer import VectorRAGEngine, WikiQAEngine
from .api_adapter import answer_to_api_payload
from .config import (
    ConfigurationError,
    QAConfig,
    is_placeholder_config_value,
    normalize_embedding_provider,
)
from .eval_data import EvaluationDataError, load_questions, validate_questions
from .evaluate import (
    DEFAULT_APPROACHES,
    EvaluationConfigurationError,
    EvaluationRunner,
    write_report,
)
from .integration import (
    BackendIntegrationError,
    load_configured_backend,
)
from .llm import (
    ModelCallError,
    build_embedding_client,
    build_generation_client,
)
from .models import QueryOptions, QueryRequest
from .scoring import ScoringConfig, ScoringError

_LLM_EXPLICIT_GROUPS = (
    (
        "QA_LLM_PROVIDER",
        "OKW_LLM_PROVIDER",
        ("QA_LLM_PROVIDER", "OKW_LLM_PROVIDER", "LLM_PROVIDER"),
    ),
    (
        "QA_LLM_BASE_URL",
        "OKW_LLM_BASE_URL",
        ("QA_LLM_BASE_URL", "OKW_LLM_BASE_URL", "LLM_BASE_URL", "OPENAI_BASE_URL"),
    ),
    (
        "QA_LLM_API_KEY",
        "OKW_LLM_API_KEY",
        ("QA_LLM_API_KEY", "OKW_LLM_API_KEY", "LLM_API_KEY", "OPENAI_API_KEY"),
    ),
    (
        "QA_LLM_MODEL",
        "OKW_LLM_MODEL",
        ("QA_LLM_MODEL", "OKW_LLM_MODEL", "LLM_MODEL", "OPENAI_MODEL"),
    ),
    (
        "QA_LLM_MODEL_VERSION",
        "OKW_LLM_MODEL_VERSION",
        ("QA_LLM_MODEL_VERSION", "OKW_LLM_MODEL_VERSION", "LLM_MODEL_VERSION"),
    ),
    (
        "QA_LLM_TEMPERATURE",
        "OKW_LLM_TEMPERATURE",
        ("QA_LLM_TEMPERATURE", "OKW_LLM_TEMPERATURE", "LLM_TEMPERATURE"),
    ),
    (
        "QA_LLM_MAX_TOKENS",
        "OKW_LLM_MAX_TOKENS",
        ("QA_LLM_MAX_TOKENS", "OKW_LLM_MAX_TOKENS", "LLM_MAX_TOKENS"),
    ),
    (
        "QA_LLM_REASONING_EFFORT",
        "OKW_LLM_REASONING_EFFORT",
        (
            "QA_LLM_REASONING_EFFORT",
            "OKW_LLM_REASONING_EFFORT",
            "LLM_REASONING_EFFORT",
            "QA_LLM_EFFORT",
            "OKW_LLM_EFFORT",
            "LLM_EFFORT",
        ),
    ),
    (
        "QA_LLM_TIMEOUT_SECONDS",
        "OKW_LLM_TIMEOUT",
        (
            "QA_LLM_TIMEOUT_SECONDS",
            "QA_LLM_TIMEOUT",
            "OKW_LLM_TIMEOUT",
            "LLM_TIMEOUT",
            "LLM_TIMEOUT_SECONDS",
        ),
    ),
)

_EMBEDDING_EXPLICIT_GROUPS = (
    (
        "QA_EMBED_PROVIDER",
        "OKW_EMBEDDING_PROVIDER",
        (
            "QA_EMBED_PROVIDER",
            "QA_EMBEDDING_PROVIDER",
            "OKW_EMBEDDING_PROVIDER",
            "OKW_EMBED_PROVIDER",
            "EMBEDDING_PROVIDER",
        ),
    ),
    (
        "QA_EMBED_BASE_URL",
        "OKW_EMBEDDING_BASE_URL",
        (
            "QA_EMBED_BASE_URL",
            "QA_EMBEDDING_BASE_URL",
            "OKW_EMBEDDING_BASE_URL",
            "OKW_EMBED_BASE_URL",
            "EMBEDDING_BASE_URL",
        ),
    ),
    (
        "QA_EMBED_API_KEY",
        "OKW_EMBEDDING_API_KEY",
        (
            "QA_EMBED_API_KEY",
            "QA_EMBEDDING_API_KEY",
            "OKW_EMBEDDING_API_KEY",
            "OKW_EMBED_API_KEY",
            "EMBEDDING_API_KEY",
        ),
    ),
    (
        "QA_EMBED_MODEL",
        "OKW_EMBEDDING_MODEL",
        (
            "QA_EMBED_MODEL",
            "QA_EMBEDDING_MODEL",
            "OKW_EMBEDDING_MODEL",
            "OKW_EMBED_MODEL",
            "EMBEDDING_MODEL",
        ),
    ),
    (
        "QA_EMBED_MODEL_VERSION",
        "OKW_EMBEDDING_MODEL_VERSION",
        (
            "QA_EMBED_MODEL_VERSION",
            "QA_EMBEDDING_MODEL_VERSION",
            "OKW_EMBEDDING_MODEL_VERSION",
            "EMBEDDING_MODEL_VERSION",
        ),
    ),
    (
        "QA_EMBED_TEMPERATURE",
        "OKW_EMBEDDING_TEMPERATURE",
        (
            "QA_EMBED_TEMPERATURE",
            "QA_EMBEDDING_TEMPERATURE",
            "OKW_EMBEDDING_TEMPERATURE",
        ),
    ),
    (
        "QA_EMBED_MAX_TOKENS",
        "OKW_EMBEDDING_MAX_TOKENS",
        (
            "QA_EMBED_MAX_TOKENS",
            "QA_EMBEDDING_MAX_TOKENS",
            "OKW_EMBEDDING_MAX_TOKENS",
            "OKW_EMBED_MAX_TOKENS",
            "EMBEDDING_MAX_TOKENS",
        ),
    ),
    (
        "QA_EMBED_TIMEOUT_SECONDS",
        "OKW_EMBEDDING_TIMEOUT",
        (
            "QA_EMBED_TIMEOUT_SECONDS",
            "QA_EMBED_TIMEOUT",
            "QA_EMBEDDING_TIMEOUT_SECONDS",
            "QA_EMBEDDING_TIMEOUT",
            "OKW_EMBEDDING_TIMEOUT",
            "OKW_EMBED_TIMEOUT",
            "EMBEDDING_TIMEOUT",
        ),
    ),
)

_RERANK_EXPLICIT_GROUPS = (
    (
        "QA_RERANK_ENABLED",
        "OKW_RERANK_ENABLED",
        ("QA_RERANK_ENABLED", "OKW_RERANK_ENABLED", "RERANK_ENABLED"),
    ),
    (
        "QA_RERANK_PROVIDER",
        "OKW_RERANK_PROVIDER",
        ("QA_RERANK_PROVIDER", "OKW_RERANK_PROVIDER", "RERANK_PROVIDER"),
    ),
    (
        "QA_RERANK_BASE_URL",
        "OKW_RERANK_BASE_URL",
        ("QA_RERANK_BASE_URL", "OKW_RERANK_BASE_URL", "RERANK_BASE_URL"),
    ),
    (
        "QA_RERANK_API_KEY",
        "OKW_RERANK_API_KEY",
        ("QA_RERANK_API_KEY", "OKW_RERANK_API_KEY", "RERANK_API_KEY"),
    ),
    (
        "QA_RERANK_MODEL",
        "OKW_RERANK_MODEL",
        ("QA_RERANK_MODEL", "OKW_RERANK_MODEL", "RERANK_MODEL"),
    ),
    (
        "QA_RERANK_TOP_N",
        "OKW_RERANK_TOP_N",
        ("QA_RERANK_TOP_N", "OKW_RERANK_TOP_N", "RERANK_TOP_N"),
    ),
    (
        "QA_RERANK_TIMEOUT_SECONDS",
        "OKW_RERANK_TIMEOUT",
        (
            "QA_RERANK_TIMEOUT_SECONDS",
            "QA_RERANK_TIMEOUT",
            "OKW_RERANK_TIMEOUT",
            "OKW_RERANK_TIMEOUT_SECONDS",
            "RERANK_TIMEOUT",
            "RERANK_TIMEOUT_SECONDS",
        ),
    ),
    (
        "QA_RERANK_RETURN_DOCUMENTS",
        "OKW_RERANK_RETURN_DOCUMENTS",
        (
            "QA_RERANK_RETURN_DOCUMENTS",
            "OKW_RERANK_RETURN_DOCUMENTS",
            "RERANK_RETURN_DOCUMENTS",
        ),
    ),
    (
        "QA_RERANK_FAILURE_MODE",
        "OKW_RERANK_FAILURE_MODE",
        ("QA_RERANK_FAILURE_MODE", "OKW_RERANK_FAILURE_MODE", "RERANK_FAILURE_MODE"),
    ),
)


def _embedding_client_configured(config: Any) -> bool:
    provider = normalize_embedding_provider(config.provider)
    return (
        provider in {"openai_compatible", "siliconflow"}
        and bool(config.effective_base_url)
        and bool(config.model)
    )


def _read_dotenv(path: Path | None = None) -> dict[str, str]:
    """读取本地 .env 值（绝不覆盖显式环境变量）。"""
    candidate = path or Path(".env")
    if not candidate.is_file():
        return {}
    try:
        from dotenv import dotenv_values
    except ImportError:
        result: dict[str, str] = {}
        try:
            raw_text = candidate.read_text(encoding="utf-8")
        except OSError:
            return {}
        for raw_line in raw_text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1]
            if key:
                result[key] = value
        return result
    try:
        values = dotenv_values(candidate)
    except Exception:
        return {}
    return {
        str(key): str(value)
        for key, value in values.items()
        if key is not None and value is not None
    }


def _resolve_env(env: Mapping[str, str] | None) -> dict[str, str]:
    """合并 `.env` 与显式环境变量覆盖。

    显式值始终优先于 `.env`，包括显式值使用 QA_* 名称而 `.env` 使用
    OKW_* 名称的情况（反之亦然）。当 `.env.example` 中的 QA_* 占位值会
    遮蔽真实的 OKW_* 配置时，会忽略这些占位值。
    """
    file_env = _read_dotenv()
    explicit = {str(k): str(v) for k, v in (os.environ if env is None else env).items()}
    merged: dict[str, str] = {}
    for source in (file_env, explicit):
        for key, value in source.items():
            if value is None:
                continue
            text = str(value)
            if text.strip() == "":
                merged.pop(key, None)
                continue
            merged[key] = text

    def _nonempty_placeholder_check(value: str | None) -> bool:
        return value is None or value.strip() == "" or is_placeholder_config_value(value)

    def _file_block_is_placeholder(prefixes: tuple[str, ...]) -> bool:
        values = [
            str(raw).strip()
            for key, raw in file_env.items()
            if any(key.startswith(prefix) for prefix in prefixes)
            and "MODEL" in key
            and "VERSION" not in key
            and raw is not None
            and str(raw).strip() != ""
        ]
        return bool(values) and all(is_placeholder_config_value(v) for v in values)

    llm_qa_placeholder = _file_block_is_placeholder(("QA_LLM_",))
    embed_qa_placeholder = _file_block_is_placeholder(
        ("QA_EMBED_", "QA_EMBEDDING_")
    )
    rerank_qa_placeholder = _file_block_is_placeholder(("QA_RERANK_",))
    for groups, qa_placeholder in (
        (_LLM_EXPLICIT_GROUPS, llm_qa_placeholder),
        (_EMBEDDING_EXPLICIT_GROUPS, embed_qa_placeholder),
        (_RERANK_EXPLICIT_GROUPS, rerank_qa_placeholder),
    ):
        for canonical, okw_key, aliases in groups:
            chosen: str | None = None
            for alias in aliases:
                raw = explicit.get(alias)
                if not _nonempty_placeholder_check(raw):
                    chosen = str(raw).strip()
                    break
            if chosen is None:
                file_order = (
                    [a for a in aliases if a.startswith("OKW_")]
                    + [
                        a
                        for a in aliases
                        if a.startswith("QA_") and not qa_placeholder
                    ]
                    + [
                        a
                        for a in aliases
                        if not a.startswith(("OKW_", "QA_"))
                    ]
                )
                for alias in file_order:
                    raw = file_env.get(alias)
                    if not _nonempty_placeholder_check(raw):
                        chosen = str(raw).strip()
                        break
            if chosen is not None:
                merged[canonical] = chosen
                if okw_key:
                    merged[okw_key] = chosen
    return {key: value for key, value in merged.items() if value.strip() != ""}


def _emit(payload: Any, *, stream: Any = None) -> None:
    stream = stream or sys.stdout
    stream.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m qa.cli",
        description="本体支撑的 Wiki 问答与评测命令。",
    )
    parser.add_argument(
        "--backend-factory",
        default=None,
        help="返回共享本体/来源/索引后端的 module:callable "
        "（或设置 QA_BACKEND_FACTORY）。默认使用由 .env / OKW_* 配置"
        "构造的 backend.backend:LocalBackend。",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    answer = sub.add_parser("answer", help="使用 Wiki-as-SSOT 或向量 RAG 回答单个问题。")
    answer.add_argument("--question", required=True)
    answer.add_argument("--approach", choices=["wiki", "vector"], default="wiki")
    answer.add_argument("--date", dest="query_date", default=None, help="YYYY-MM-DD 格式的历史日期")
    answer.add_argument("--case", action="store_true", help="将问题视为虚构案例")
    answer.add_argument("--top-k", type=int, default=None)
    answer.add_argument("--output", default=None, help="可选的 JSON 载荷输出路径")
    answer.add_argument(
        "--reasoning-effort",
        choices=["none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"],
        default=None,
        help="覆盖生成模型的 reasoning effort（DeepSeek 支持 low/high/max）",
    )
    answer.add_argument(
        "--backend-factory", default=argparse.SUPPRESS, help=argparse.SUPPRESS
    )

    eval_parser = sub.add_parser("eval", help="评测数据集校验与运行。")
    eval_parser.add_argument(
        "--backend-factory", default=argparse.SUPPRESS, help=argparse.SUPPRESS
    )
    eval_sub = eval_parser.add_subparsers(dest="eval_command", required=True)

    validate = eval_sub.add_parser("validate", help="校验评测数据集及审核状态。")
    validate.add_argument("--dataset", required=True)

    run = eval_sub.add_parser("run", help="对两种方案运行已审核题目。")
    run.add_argument("--dataset", required=True)
    run.add_argument("--output", required=True, help="报告产物的输出目录")
    run.add_argument(
        "--approaches",
        default=",".join(DEFAULT_APPROACHES),
        help="逗号分隔的方案：wiki_ssot,vector_rag",
    )
    run.add_argument("--judge", action="store_true", help="使用配置的模型作为事实裁判")
    run.add_argument("--today", default=None, help="覆盖评测日期（YYYY-MM-DD）")
    run.add_argument(
        "--reasoning-effort",
        choices=["none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"],
        default="low",
        help="正式评测生成模型的 reasoning effort，默认 low 以提高评测速度（DeepSeek 支持 low/high/max）",
    )
    run.add_argument(
        "--backend-factory", default=argparse.SUPPRESS, help=argparse.SUPPRESS
    )

    return parser


def _parse_date(value: str | None, flag: str) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ConfigurationError(f"{flag} 必须为 YYYY-MM-DD 格式，实际为 {value!r}") from exc


def _command_answer(args: argparse.Namespace, env: Mapping[str, str]) -> int:
    if getattr(args, "reasoning_effort", None):
        env = dict(env)
        env["QA_LLM_REASONING_EFFORT"] = str(args.reasoning_effort)
    config = QAConfig.from_env(env)
    client = build_generation_client(config.llm)
    backend = load_configured_backend(args.backend_factory, env=dict(env))
    embedder = None
    if args.approach == "vector" and _embedding_client_configured(config.embedding):
        embedder = build_embedding_client(config.embedding)
    request = QueryRequest(
        question=args.question,
        options=QueryOptions(
            query_date=_parse_date(args.query_date, "--date"),
            is_fictional_case=True if args.case else None,
            top_k=args.top_k or config.retrieval.top_k,
        ),
    )
    if args.approach == "wiki":
        engine: Any = WikiQAEngine(backend, client, config)
    else:
        engine = VectorRAGEngine(backend, client, config, embedder=embedder)
    answer = engine.answer(request)
    payload = answer_to_api_payload(answer, mode="wiki" if args.approach == "wiki" else "vector_baseline")
    if args.output:
        Path(args.output).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    _emit(payload)
    return 0 if answer.status != "error" else 1


def _command_eval_validate(args: argparse.Namespace) -> int:
    questions = load_questions(args.dataset)
    report = validate_questions(questions)
    _emit(report.as_dict())
    return 0 if report.valid else 1


def _command_eval_run(args: argparse.Namespace, env: Mapping[str, str]) -> int:
    if getattr(args, "reasoning_effort", None):
        env = dict(env)
        env["QA_LLM_REASONING_EFFORT"] = str(args.reasoning_effort)
        env["OKW_LLM_REASONING_EFFORT"] = str(args.reasoning_effort)
    config = QAConfig.from_env(env)
    client = build_generation_client(config.llm)
    backend = load_configured_backend(args.backend_factory, env=dict(env))
    embedder = None
    if _embedding_client_configured(config.embedding):
        embedder = build_embedding_client(config.embedding)
    wiki_engine = WikiQAEngine(backend, client, config)
    vector_engine = VectorRAGEngine(backend, client, config, embedder=embedder)
    scoring_config = (
        ScoringConfig(mode="judge", judge_client=client)
        if args.judge
        else ScoringConfig(mode="deterministic")
    )
    runner = EvaluationRunner(
        wiki_engine,
        vector_engine,
        scoring_config=scoring_config,
        today=_parse_date(args.today, "--today"),
        dataset_path=args.dataset,
    )
    approaches = [item.strip() for item in args.approaches.split(",") if item.strip()]
    report = runner.run(args.dataset, approaches=approaches)
    paths = write_report(report, args.output)
    _emit(
        {
            "report": str(paths["report"]),
            "config": str(paths["config"]),
            "per_question_csv": str(paths["csv"]),
            "summaries": {k: v.as_dict() for k, v in report.summaries.items()},
            "failure_count": len(report.failure_cases),
        }
    )
    return 0


def main(argv: Sequence[str] | None = None, *, env: Mapping[str, str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    resolved_env = _resolve_env(env)
    try:
        if args.command == "answer":
            return _command_answer(args, resolved_env)
        if args.command == "eval":
            if args.eval_command == "validate":
                return _command_eval_validate(args)
            if args.eval_command == "run":
                return _command_eval_run(args, resolved_env)
        parser.error("未知命令")
        return 2
    except (
        ConfigurationError,
        EvaluationDataError,
        EvaluationConfigurationError,
        BackendIntegrationError,
        ModelCallError,
        ScoringError,
    ) as exc:
        _emit({"error": str(exc), "type": type(exc).__name__}, stream=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
