"""Source allowlist, discovery, download, local import and manifest handling.

Safety and provenance rules:

* Automated downloads only fetch URLs on the configured official allowlist
  (national central + Shaanxi provincial sites).  Initial URLs and every
  redirect target are checked; IP literals, credentials in URLs and
  non-allowlisted domains are rejected before any network request.
* Every imported source is stored under ``data/sources/<source_id>/`` with the
  original file, normalized extracted text, chunks and metadata.  The source ID
  is derived from the SHA-256 of the original bytes, so re-importing identical
  content never creates a duplicate Source record.
* Failures (download, unsupported type, parse, OCR) are recorded as import
  jobs with an error stage and reason, and can be retried.
"""

from __future__ import annotations

import contextlib
import ipaddress
import json
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator
from uuid import uuid4

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .config import Settings
from .errors import (
    AllowlistError,
    BackendError,
    DownloadFailure,
    ImportFailure,
    NotFoundError,
    ParseFailure,
)
from .ids import sha256_bytes, stable_source_id
from .llm_client import OpenAICompatibleChatClient, parse_json_response
from .ontology import (
    format_date,
    normalize_document_type,
    normalize_jurisdiction,
    normalize_validity_status,
    parse_date_value,
)
from .parsing import (
    EXTENSION_FORMATS,
    ParsedDocument,
    detect_format,
    parse_document,
)

DEFAULT_ALLOWLIST: list[dict[str, str]] = [
    {"domain": "www.gov.cn", "jurisdiction": "national", "name": "中国政府网"},
    {"domain": "www.npc.gov.cn", "jurisdiction": "national", "name": "全国人民代表大会"},
    {"domain": "flk.npc.gov.cn", "jurisdiction": "national", "name": "国家法律法规数据库"},
    {"domain": "www.moj.gov.cn", "jurisdiction": "national", "name": "司法部"},
    {"domain": "www.court.gov.cn", "jurisdiction": "national", "name": "最高人民法院"},
    {"domain": "www.spp.gov.cn", "jurisdiction": "national", "name": "最高人民检察院"},
    {"domain": "www.samr.gov.cn", "jurisdiction": "national", "name": "国家市场监督管理总局"},
    {"domain": "www.ndrc.gov.cn", "jurisdiction": "national", "name": "国家发展和改革委员会"},
    {"domain": "www.mohrss.gov.cn", "jurisdiction": "national", "name": "人力资源和社会保障部"},
    {"domain": "www.mnr.gov.cn", "jurisdiction": "national", "name": "自然资源部"},
    {"domain": "www.mee.gov.cn", "jurisdiction": "national", "name": "生态环境部"},
    {"domain": "www.mot.gov.cn", "jurisdiction": "national", "name": "交通运输部"},
    {"domain": "www.miit.gov.cn", "jurisdiction": "national", "name": "工业和信息化部"},
    {"domain": "www.mof.gov.cn", "jurisdiction": "national", "name": "财政部"},
    {"domain": "www.moa.gov.cn", "jurisdiction": "national", "name": "农业农村部"},
    {"domain": "www.mofcom.gov.cn", "jurisdiction": "national", "name": "商务部"},
    {"domain": "www.nhc.gov.cn", "jurisdiction": "national", "name": "国家卫生健康委员会"},
    {"domain": "www.customs.gov.cn", "jurisdiction": "national", "name": "海关总署"},
    {"domain": "www.chinatax.gov.cn", "jurisdiction": "national", "name": "国家税务总局"},
    {"domain": "www.mem.gov.cn", "jurisdiction": "national", "name": "应急管理部"},
    {"domain": "www.shaanxi.gov.cn", "jurisdiction": "shaanxi", "name": "陕西省人民政府"},
    {"domain": "www.sxrd.gov.cn", "jurisdiction": "shaanxi", "name": "陕西省人民代表大会"},
    {"domain": "sft.shaanxi.gov.cn", "jurisdiction": "shaanxi", "name": "陕西省司法厅"},
    {"domain": "fgw.shaanxi.gov.cn", "jurisdiction": "shaanxi", "name": "陕西省发展和改革委员会"},
    {"domain": "gxt.shaanxi.gov.cn", "jurisdiction": "shaanxi", "name": "陕西省工业和信息化厅"},
    {"domain": "czt.shaanxi.gov.cn", "jurisdiction": "shaanxi", "name": "陕西省财政厅"},
    {"domain": "rst.shaanxi.gov.cn", "jurisdiction": "shaanxi", "name": "陕西省人力资源和社会保障厅"},
    {"domain": "amr.shaanxi.gov.cn", "jurisdiction": "shaanxi", "name": "陕西省市场监督管理局"},
    {"domain": "jtyst.shaanxi.gov.cn", "jurisdiction": "shaanxi", "name": "陕西省交通运输厅"},
    {"domain": "wjw.shaanxi.gov.cn", "jurisdiction": "shaanxi", "name": "陕西省卫生健康委员会"},
]

_FORMAT_EXT = {"pdf": ".pdf", "docx": ".docx", "markdown": ".md", "txt": ".txt"}
_CONTENT_TYPE_FORMAT = {
    "application/pdf": "pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
    "text/markdown": "markdown",
    "text/x-markdown": "markdown",
    "text/plain": "txt",
}


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def validate_effective_date_range(effective_from: Any, effective_to: Any) -> None:
    """Validate an exclusive-end validity interval.

    ``effective_to`` is an exclusive upper bound, so when both bounds are
    present ``effective_to`` must be strictly later than ``effective_from``.
    One-sided or missing bounds remain valid (validity may be unknown).
    """
    if effective_from in (None, "") or effective_to in (None, ""):
        return
    try:
        start = parse_date_value(effective_from)
        end = parse_date_value(effective_to)
    except ValueError as exc:
        raise ValueError(f"Invalid effective date range: {exc}") from exc
    if start is not None and end is not None and end <= start:
        raise ValueError(
            "effective_to must be later than effective_from "
            f"(exclusive end): effective_from={format_date(start)}, "
            f"effective_to={format_date(end)}"
        )


def _effective_range_invalid(effective_from: Any, effective_to: Any) -> bool:
    if effective_from in (None, "") or effective_to in (None, ""):
        return False
    try:
        validate_effective_date_range(effective_from, effective_to)
    except ValueError:
        return True
    return False


# ---------------------------------------------------------------------------
# Cross-instance / cross-process file locking and atomic writes
# ---------------------------------------------------------------------------

_PROCESS_LOCKS: dict[str, threading.RLock] = {}
_PROCESS_LOCKS_GUARD = threading.Lock()
_LOCK_STATE = threading.local()
_LOCK_TIMEOUT_SECONDS = 120.0


def _lock_key(path: str | Path) -> str:
    return os.path.abspath(str(path))


def _process_lock_for(path: Path) -> threading.RLock:
    key = os.path.abspath(str(path))
    with _PROCESS_LOCKS_GUARD:
        lock = _PROCESS_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _PROCESS_LOCKS[key] = lock
        return lock


class FileLock:
    """Advisory inter-process lock (msvcrt on Windows, fcntl elsewhere).

    Combined with a process-wide per-path RLock so multiple ``SourceService``
    instances and threads in one process serialize manifest read-modify-write
    transactions as well as separate processes.
    """

    def __init__(self, path: str | Path, *, timeout: float = _LOCK_TIMEOUT_SECONDS) -> None:
        self.path = Path(path)
        self.timeout = timeout
        self._key = _lock_key(self.path)
        self._rlock = _process_lock_for(self.path)
        self._fd: Any | None = None
        self._nested = False

    def __enter__(self) -> "FileLock":
        depths = getattr(_LOCK_STATE, "depths", None)
        if depths is None:
            depths = {}
            _LOCK_STATE.depths = depths
        if depths.get(self._key, 0) > 0:
            depths[self._key] += 1
            self._nested = True
            return self
        self._rlock.acquire()
        try:
            depths[self._key] = 1
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fd = open(self.path, "a+b")
            if os.name == "nt":
                self._acquire_windows()
            else:
                import fcntl  # type: ignore

                fcntl.flock(self._fd.fileno(), fcntl.LOCK_EX)
            self._nested = False
            return self
        except BaseException:
            depths.pop(self._key, None)
            if self._fd is not None:
                try:
                    self._fd.close()
                except Exception:
                    pass
                self._fd = None
            self._rlock.release()
            raise

    def _acquire_windows(self) -> None:
        import msvcrt  # type: ignore

        assert self._fd is not None
        self._fd.seek(0, os.SEEK_END)
        if self._fd.tell() == 0:
            self._fd.write(b"\0")
            self._fd.flush()
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                self._fd.seek(0)
                msvcrt.locking(self._fd.fileno(), msvcrt.LK_NBLCK, 1)
                return
            except OSError:
                if time.monotonic() >= deadline:
                    raise BackendError(
                        f"Timed out waiting for lock {self.path}", stage="manifest"
                    )
                time.sleep(0.01)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        depths = getattr(_LOCK_STATE, "depths", None) or {}
        if self._nested:
            if self._key in depths:
                depths[self._key] = max(0, depths[self._key] - 1)
                if depths[self._key] == 0:
                    depths.pop(self._key, None)
            self._nested = False
            return
        try:
            if self._fd is not None:
                try:
                    if os.name == "nt":
                        import msvcrt  # type: ignore

                        self._fd.seek(0)
                        msvcrt.locking(self._fd.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl  # type: ignore

                        fcntl.flock(self._fd.fileno(), fcntl.LOCK_UN)
                finally:
                    self._fd.close()
                    self._fd = None
        finally:
            depths.pop(self._key, None)
            self._rlock.release()


def _replace_with_retry(tmp: Path, target: Path, *, attempts: int = 50) -> None:
    """Atomically replace ``target`` with ``tmp``, retrying transient Windows sharing errors."""
    for attempt in range(attempts):
        try:
            os.replace(tmp, target)
            return
        except PermissionError:
            if attempt + 1 >= attempts:
                raise
            time.sleep(0.01)


def _unique_tmp(path: Path) -> Path:
    return path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid4().hex}.tmp")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _unique_tmp(path)
    try:
        tmp.write_text(text, encoding="utf-8")
        _replace_with_retry(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _unique_tmp(path)
    try:
        tmp.write_bytes(data)
        _replace_with_retry(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Allowlist
# ---------------------------------------------------------------------------


@dataclass
class AllowlistEntry:
    domain: str
    jurisdiction: str
    name: str = ""


class Allowlist:
    def __init__(self, entries: list[AllowlistEntry]) -> None:
        self.entries: dict[str, AllowlistEntry] = {}
        for entry in entries:
            domain = entry.domain.strip().lower().strip(".")
            if not domain or "://" in domain or "/" in domain:
                raise BackendError(
                    f"Invalid allowlist domain {entry.domain!r}; expected a bare hostname",
                    stage="config",
                )
            jurisdiction = normalize_jurisdiction(entry.jurisdiction)
            if jurisdiction not in {"national", "shaanxi"}:
                raise BackendError(
                    f"Allowlist domain {domain!r} must have jurisdiction 'national' or 'shaanxi', "
                    f"got {entry.jurisdiction!r}",
                    stage="config",
                )
            self.entries[domain] = AllowlistEntry(domain=domain, jurisdiction=jurisdiction, name=entry.name)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Allowlist":
        entries: list[AllowlistEntry] = []
        if path is not None and Path(path).exists():
            try:
                raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
            except (OSError, yaml.YAMLError) as exc:
                raise BackendError(f"Cannot read source allowlist {path}: {exc}", stage="config") from exc
            if isinstance(raw, dict):
                domains = raw.get("domains")
                if isinstance(domains, list):
                    for item in domains:
                        if isinstance(item, str):
                            entries.append(AllowlistEntry(domain=item, jurisdiction="national"))
                        elif isinstance(item, dict) and item.get("domain"):
                            entries.append(
                                AllowlistEntry(
                                    domain=str(item.get("domain")),
                                    jurisdiction=str(item.get("jurisdiction") or "national"),
                                    name=str(item.get("name") or ""),
                                )
                            )
                jurisdictions = raw.get("jurisdictions")
                if isinstance(jurisdictions, dict):
                    for code, config in jurisdictions.items():
                        sites = (config or {}).get("sites") if isinstance(config, dict) else config
                        for item in sites or []:
                            if isinstance(item, str):
                                entries.append(AllowlistEntry(domain=item, jurisdiction=str(code)))
                            elif isinstance(item, dict) and item.get("domain"):
                                entries.append(
                                    AllowlistEntry(
                                        domain=str(item["domain"]),
                                        jurisdiction=str(item.get("jurisdiction") or code),
                                        name=str(item.get("name") or ""),
                                    )
                                )
            elif isinstance(raw, list):
                for item in raw:
                    if isinstance(item, str):
                        entries.append(AllowlistEntry(domain=item, jurisdiction="national"))
                    elif isinstance(item, dict) and item.get("domain"):
                        entries.append(
                            AllowlistEntry(
                                domain=str(item["domain"]),
                                jurisdiction=str(item.get("jurisdiction") or "national"),
                                name=str(item.get("name") or ""),
                            )
                        )
        if not entries:
            entries = [AllowlistEntry(**item) for item in DEFAULT_ALLOWLIST]
        return cls(entries)

    def match(self, url: str) -> AllowlistEntry | None:
        allowed, _reason, entry = self._evaluate(url)
        return entry if allowed else None

    def _evaluate(self, url: str) -> tuple[bool, str, AllowlistEntry | None]:
        try:
            parsed = urllib.parse.urlsplit((url or "").strip())
        except ValueError as exc:
            return False, f"invalid URL: {exc}", None
        if parsed.scheme.lower() not in {"http", "https"}:
            return False, f"unsupported URL scheme {parsed.scheme!r} (expected http or https)", None
        if parsed.username or parsed.password:
            return False, "URLs containing credentials are not allowed", None
        host = (parsed.hostname or "").strip().lower().rstrip(".")
        if not host:
            return False, "URL has no hostname", None
        try:
            ipaddress.ip_address(host)
            return False, f"IP-literal host {host!r} is not allowed", None
        except ValueError:
            pass
        if host in {"localhost", "localhost.localdomain"} or host.endswith((".local", ".internal", ".localhost")):
            return False, f"local host {host!r} is not allowed", None
        for domain, entry in self.entries.items():
            if host == domain or host.endswith("." + domain):
                return True, f"matched allowlist domain {domain}", entry
        return False, f"domain {host!r} is not in the official source allowlist", None

    def is_allowed(self, url: str) -> tuple[bool, str]:
        allowed, reason, _entry = self._evaluate(url)
        return allowed, reason

    def check(self, url: str) -> AllowlistEntry:
        allowed, reason, entry = self._evaluate(url)
        if not allowed or entry is None:
            raise AllowlistError(
                f"URL rejected by source allowlist: {reason} ({url})",
                stage="download",
                details={"url": url, "reason": reason},
            )
        return entry

    def describe(self) -> list[dict[str, str]]:
        return [
            {"domain": entry.domain, "jurisdiction": entry.jurisdiction, "name": entry.name}
            for entry in sorted(self.entries.values(), key=lambda e: (e.jurisdiction, e.domain))
        ]


# ---------------------------------------------------------------------------
# Candidates and discovery
# ---------------------------------------------------------------------------


class SourceCandidate(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    title: str = Field(min_length=1)
    url: str = Field(min_length=1)
    issuing_authority: str | None = None
    publication_date: str | None = None
    effective_from: str | None = None
    effective_to: str | None = None
    validity_status: str = "unknown"
    jurisdiction: str | None = None
    document_type: str = "other"
    rationale: str | None = None
    concepts: list[Any] = Field(default_factory=list)
    procedures: list[Any] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)

    @field_validator("title", "url")
    @classmethod
    def _strip(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value

    @field_validator("url")
    @classmethod
    def _url_scheme(cls, value: str) -> str:
        parsed = urllib.parse.urlsplit(value)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
            raise ValueError("must be an http(s) URL with a hostname")
        return value

    @field_validator("publication_date", "effective_from", "effective_to", mode="before")
    @classmethod
    def _date(cls, value: Any) -> Any:
        if value is None or value == "":
            return None
        try:
            parsed = parse_date_value(value)
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        return parsed.isoformat() if parsed else None

    @model_validator(mode="after")
    def _check_effective_dates(self) -> "SourceCandidate":
        validate_effective_date_range(self.effective_from, self.effective_to)
        return self

    @field_validator("validity_status", mode="before")
    @classmethod
    def _validity(cls, value: Any) -> Any:
        return normalize_validity_status(value)

    @field_validator("jurisdiction", mode="before")
    @classmethod
    def _jurisdiction(cls, value: Any) -> Any:
        if value is None or value == "":
            return None
        return normalize_jurisdiction(value)

    @field_validator("document_type", mode="before")
    @classmethod
    def _doc_type(cls, value: Any) -> Any:
        return normalize_document_type(value)

    def metadata_dict(self) -> dict[str, Any]:
        data = self.model_dump(mode="json")
        data.pop("url", None)
        return data


class DiscoveryResult(BaseModel):
    topic: str
    candidates: list[SourceCandidate] = Field(default_factory=list)
    rejected: list[dict[str, Any]] = Field(default_factory=list)
    model: dict[str, Any] = Field(default_factory=dict)
    prompt_version: str = "discovery-v1"
    created_at: str = Field(default_factory=utcnow_iso)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


DISCOVERY_PROMPT_VERSION = "discovery-v1"


def build_discovery_messages(topic: str, allowlist: Allowlist, max_candidates: int) -> list[dict[str, str]]:
    domains = ", ".join(entry.domain for entry in allowlist.entries.values())
    system = (
        "You are a legal-source discovery assistant for a local proof-of-concept. "
        "Find official public legal and procedural material from national (PRC central) "
        "and Shaanxi provincial authorities only. Exclude prefecture- and city-level sources. "
        "Do not invent titles, URLs, dates or document numbers; only return candidates you can "
        "justify. Prefer direct document URLs (PDF/DOCX/TXT) where possible because the "
        "downloader supports PDF, DOCX, Markdown and TXT. Return ONLY a JSON object."
    )
    user = (
        f"Topic: {topic}\n"
        f"Allowed official domains (subdomains permitted): {domains}\n"
        f"Return at most {max_candidates} candidates as JSON:\n"
        '{"candidates": [{"title": "...", "url": "https://...", '
        '"issuing_authority": "...", "publication_date": "YYYY-MM-DD or null", '
        '"validity_status": "effective|amended|repealed|draft|unknown", '
        '"jurisdiction": "national|shaanxi", '
        '"document_type": "law|administrative_regulation|local_regulation|regulation|'
        'administrative_normative_document|procedure_guidance|judicial_interpretation|other", '
        '"rationale": "...", "concepts": ["..."], "procedures": ["..."], "tags": ["..."]}]}\n'
        "Normalize dates to YYYY-MM-DD and validity status to the listed values."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def discover_candidates(
    topic: str,
    settings: Settings,
    *,
    allowlist: Allowlist | None = None,
    llm_client: Any | None = None,
    max_candidates: int = 10,
) -> DiscoveryResult:
    """Ask the configured LLM for candidates and filter them through the allowlist."""
    if not topic or not topic.strip():
        raise ImportFailure("Discovery topic must not be blank", stage="discover")
    allow = allowlist or Allowlist.load(settings.allowlist_path)
    client = llm_client
    if client is None:
        client = OpenAICompatibleChatClient(settings)
    messages = build_discovery_messages(topic.strip(), allow, max_candidates)
    raw_text = client.chat(messages, json_mode=True)
    parsed = parse_json_response(raw_text)
    raw_candidates = parsed.get("candidates")
    if not isinstance(raw_candidates, list):
        raise ImportFailure(
            "LLM discovery response did not contain a 'candidates' list", stage="discover"
        )
    accepted: list[SourceCandidate] = []
    rejected: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    for index, raw in enumerate(raw_candidates):
        if not isinstance(raw, dict):
            rejected.append({"index": index, "reason": "candidate entry is not an object"})
            continue
        try:
            candidate = SourceCandidate.model_validate(raw)
        except Exception as exc:
            rejected.append(
                {
                    "index": index,
                    "title": raw.get("title"),
                    "url": raw.get("url"),
                    "reason": f"invalid candidate: {exc}",
                }
            )
            continue
        allowed, reason = allow.is_allowed(candidate.url)
        if not allowed:
            rejected.append(
                {
                    "index": index,
                    "title": candidate.title,
                    "url": candidate.url,
                    "reason": f"allowlist: {reason}",
                }
            )
            continue
        entry = allow.match(candidate.url)
        assert entry is not None
        if candidate.jurisdiction and candidate.jurisdiction not in {"national", "shaanxi"}:
            rejected.append(
                {
                    "index": index,
                    "title": candidate.title,
                    "url": candidate.url,
                    "reason": (
                        f"jurisdiction {candidate.jurisdiction!r} is outside the first corpus "
                        "(national and Shaanxi provincial only)"
                    ),
                }
            )
            continue
        if not candidate.jurisdiction:
            candidate = candidate.model_copy(update={"jurisdiction": entry.jurisdiction})
        normalized_url = candidate.url.strip()
        if normalized_url in seen_urls:
            rejected.append(
                {
                    "index": index,
                    "title": candidate.title,
                    "url": candidate.url,
                    "reason": "duplicate URL in discovery result",
                }
            )
            continue
        seen_urls.add(normalized_url)
        accepted.append(candidate)
        if len(accepted) >= max_candidates:
            break
    info = getattr(client, "info", {}) or {}
    return DiscoveryResult(
        topic=topic.strip(),
        candidates=accepted,
        rejected=rejected,
        model={
            "provider": info.get("provider"),
            "model": info.get("model"),
            "base_url": info.get("base_url"),
        },
        prompt_version=DISCOVERY_PROMPT_VERSION,
    )


def load_candidates_file(path: str | Path) -> list[SourceCandidate]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        items = raw.get("candidates", [])
    elif isinstance(raw, list):
        items = raw
    else:
        raise ImportFailure("Candidates file must contain a JSON list or {'candidates': [...]}", stage="discover")
    candidates: list[SourceCandidate] = []
    for item in items:
        candidates.append(SourceCandidate.model_validate(item))
    return candidates


# ---------------------------------------------------------------------------
# HTTP transport and downloader
# ---------------------------------------------------------------------------


@dataclass
class HttpResponse:
    status: int
    headers: dict[str, str]
    body: bytes
    url: str


class UrllibTransport:
    """Default transport: single HTTP request, no automatic redirect following."""

    def request(
        self,
        url: str,
        *,
        timeout: float,
        headers: dict[str, str],
        max_bytes: int,
    ) -> HttpResponse:
        class _NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, hdrs, newurl):  # noqa: D401
                return None

        opener = urllib.request.build_opener(_NoRedirect())
        request = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with opener.open(request, timeout=timeout) as response:
                body = response.read(max_bytes + 1)
                return HttpResponse(
                    status=int(getattr(response, "status", response.getcode())),
                    headers={k.lower(): v for k, v in response.headers.items()},
                    body=body,
                    url=response.geturl(),
                )
        except urllib.error.HTTPError as exc:
            body = b""
            try:
                body = exc.read(1024)
            except Exception:
                pass
            return HttpResponse(
                status=int(exc.code),
                headers={k.lower(): v for k, v in (exc.headers or {}).items()},
                body=body,
                url=url,
            )
        except (urllib.error.URLError, socket.timeout, TimeoutError, OSError) as exc:
            raise DownloadFailure(f"HTTP request failed for {url}: {exc}", stage="download") from exc


@dataclass
class DownloadResult:
    requested_url: str
    final_url: str
    content_type: str | None
    body: bytes
    filename_hint: str | None = None


class Downloader:
    def __init__(
        self,
        settings: Settings,
        allowlist: Allowlist | None = None,
        *,
        transport: Any | None = None,
    ) -> None:
        self.settings = settings
        self.allowlist = allowlist or Allowlist.load(settings.allowlist_path)
        self.transport = transport or UrllibTransport()

    def _headers(self) -> dict[str, str]:
        return {
            "User-Agent": self.settings.http_user_agent,
            "Accept": "application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document,text/plain,text/markdown,*/*;q=0.5",
        }

    def fetch(self, url: str) -> DownloadResult:
        """Fetch an allowlisted URL, validating every redirect hop."""
        self.allowlist.check(url)
        current = url.strip()
        max_redirects = int(self.settings.http_max_redirects)
        max_bytes = int(self.settings.http_max_bytes)
        timeout = float(self.settings.http_timeout_seconds)
        for _hop in range(max_redirects + 1):
            response = self.transport.request(
                current,
                timeout=timeout,
                headers=self._headers(),
                max_bytes=max_bytes,
            )
            if response.status in {301, 302, 303, 307, 308}:
                location = response.headers.get("location") or response.headers.get("Location")
                if not location:
                    raise DownloadFailure(
                        f"HTTP {response.status} redirect from {current} has no Location header",
                        stage="download",
                    )
                next_url = urllib.parse.urljoin(current, location)
                try:
                    self.allowlist.check(next_url)
                except AllowlistError as exc:
                    raise AllowlistError(
                        f"Redirect target rejected by source allowlist: {exc.message}",
                        stage="download",
                        details={"url": next_url, "redirected_from": current},
                    ) from exc
                current = next_url
                continue
            if 200 <= response.status < 300:
                if len(response.body) > max_bytes:
                    raise DownloadFailure(
                        f"Response exceeds maximum size of {max_bytes} bytes ({current})",
                        stage="download",
                    )
                content_type = response.headers.get("content-type")
                disposition = response.headers.get("content-disposition")
                filename_hint = _filename_from_disposition(disposition) or Path(
                    urllib.parse.urlsplit(current).path
                ).name or None
                return DownloadResult(
                    requested_url=url.strip(),
                    final_url=current,
                    content_type=content_type,
                    body=response.body,
                    filename_hint=filename_hint,
                )
            raise DownloadFailure(
                f"HTTP {response.status} while downloading {current}",
                stage="download",
                details={"status": response.status, "url": current},
            )
        raise DownloadFailure(
            f"Too many redirects (>{max_redirects}) while downloading {url}",
            stage="download",
        )


def _filename_from_disposition(value: str | None) -> str | None:
    if not value:
        return None
    match = re.search(r"filename\*?=(?:UTF-8''|\")?([^\";]+)", value, re.IGNORECASE)
    if not match:
        return None
    name = urllib.parse.unquote(match.group(1).strip().strip('"'))
    return Path(name).name or None


# ---------------------------------------------------------------------------
# Manifest models / store
# ---------------------------------------------------------------------------


class SourceMetadata(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    source_id: str
    title: str
    format: str
    origin: str = "local"
    original_filename: str | None = None
    local_file: str
    extracted_text: str
    sha256: str
    official_url: str | None = None
    requested_url: str | None = None
    final_url: str | None = None
    issuing_authority: str | None = None
    publication_date: str | None = None
    effective_from: str | None = None
    effective_to: str | None = None
    validity_status: str = "unknown"
    jurisdiction: str = "national"
    document_type: str = "other"
    fetched_at: str | None = None
    imported_at: str
    parse_status: str = "ok"
    ocr_status: str = "not_needed"
    errors: list[dict[str, Any]] = Field(default_factory=list)
    chunk_count: int = 0
    provision_count: int = 0
    page_count: int = 0
    ocr_pages: list[int] = Field(default_factory=list)
    ocr_engine: str | None = None
    concepts: list[Any] = Field(default_factory=list)
    procedures: list[Any] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    rationale: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_effective_dates(self) -> "SourceMetadata":
        validate_effective_date_range(self.effective_from, self.effective_to)
        return self


class ImportJob(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    job_id: str
    source_id: str | None = None
    filename: str
    origin: str = "upload"
    url: str | None = None
    sha256: str | None = None
    duplicate: bool = False
    status: str = "parsed"
    parse_status: str | None = None
    ocr_status: str | None = None
    index_status: str = "pending"
    chunk_count: int = 0
    wiki_page: str | None = None
    error: str | None = None
    error_stage: str | None = None
    imported_at: str = Field(default_factory=utcnow_iso)
    updated_at: str = Field(default_factory=utcnow_iso)
    attempts: int = 1
    history: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


def _new_job_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    return f"imp-{stamp}-{uuid4().hex[:6]}"


class SourceStore:
    """File-backed source snapshots, chunks, metadata and import manifest."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.data_path = settings.data_path
        self.sources_path = settings.sources_path
        self.manifests_path = settings.manifests_path
        self.manifest_path = settings.imports_manifest_path
        self.markdown_manifest_path = self.manifests_path / "import_manifest.md"
        self.lock_path = self.manifests_path / ".imports.lock"

    # --- locking / manifest ----------------------------------------------
    def lock(self) -> FileLock:
        return FileLock(self.lock_path)

    def load_manifest(self) -> dict[str, Any]:
        with self.lock():
            if not self.manifest_path.exists():
                return {"schema_version": 1, "updated_at": utcnow_iso(), "sources": {}, "jobs": []}
            try:
                data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise BackendError(
                    f"Import manifest {self.manifest_path} is unreadable or corrupt: {exc}",
                    stage="manifest",
                ) from exc
            if not isinstance(data, dict):
                raise BackendError("Import manifest must be a JSON object", stage="manifest")
            data.setdefault("schema_version", 1)
            data.setdefault("sources", {})
            data.setdefault("jobs", [])
            if not isinstance(data["sources"], dict) or not isinstance(data["jobs"], list):
                raise BackendError("Import manifest has invalid 'sources'/'jobs' structure", stage="manifest")
            return data

    def save_manifest(self, manifest: dict[str, Any]) -> None:
        with self.lock():
            manifest["schema_version"] = 1
            manifest["updated_at"] = utcnow_iso()
            self.manifests_path.mkdir(parents=True, exist_ok=True)
            atomic_write_text(
                self.manifest_path,
                json.dumps(manifest, ensure_ascii=False, indent=2, default=str),
            )
            self._write_manifest_markdown(manifest)

    def _write_manifest_markdown(self, manifest: dict[str, Any]) -> None:
        lines = [
            "# Import manifest",
            "",
            f"Updated: {manifest.get('updated_at')}",
            "",
            "## Sources",
            "",
            "| Source ID | Title | Authority | Published | Validity | Jurisdiction | Origin | URL / File | SHA-256 | Parse | OCR | Chunks | Imported |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]

        def esc(value: Any) -> str:
            return str(value if value is not None else "").replace("|", "\\|").replace("\n", " ")

        for sid in sorted(manifest.get("sources", {})):
            meta = manifest["sources"][sid]
            lines.append(
                "| "
                + " | ".join(
                    [
                        esc(sid),
                        esc(meta.get("title")),
                        esc(meta.get("issuing_authority")),
                        esc(meta.get("publication_date")),
                        esc(meta.get("validity_status")),
                        esc(meta.get("jurisdiction")),
                        esc(meta.get("origin")),
                        esc(meta.get("official_url") or meta.get("local_file")),
                        esc(str(meta.get("sha256", ""))[:16]),
                        esc(meta.get("parse_status")),
                        esc(meta.get("ocr_status")),
                        esc(meta.get("chunk_count")),
                        esc(meta.get("imported_at")),
                    ]
                )
                + " |"
            )
        jobs = list(manifest.get("jobs", []))
        failed = [job for job in jobs if job.get("status") == "failed"]
        lines.extend(["", "## Recent failed import jobs", ""])
        if not failed:
            lines.append("None.")
        else:
            lines.append("| Job ID | Filename | Origin | Stage | Error | Attempts | Updated |")
            lines.append("| --- | --- | --- | --- | --- | --- | --- |")
            for job in list(reversed(failed))[:50]:
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            esc(job.get("job_id")),
                            esc(job.get("filename")),
                            esc(job.get("origin")),
                            esc(job.get("error_stage")),
                            esc(job.get("error")),
                            esc(job.get("attempts")),
                            esc(job.get("updated_at")),
                        ]
                    )
                    + " |"
                )
        lines.append("")
        atomic_write_text(self.markdown_manifest_path, "\n".join(lines))

    # --- sources ----------------------------------------------------------
    def source_dir(self, source_id: str) -> Path:
        return self.sources_path / source_id

    def meta_path(self, source_id: str) -> Path:
        return self.source_dir(source_id) / "meta.json"

    def chunks_path(self, source_id: str) -> Path:
        return self.source_dir(source_id) / "chunks.json"

    def extracted_path(self, source_id: str) -> Path:
        return self.source_dir(source_id) / "extracted.txt"

    def original_path(self, source_id: str, fmt: str) -> Path:
        return self.source_dir(source_id) / f"original{_FORMAT_EXT.get(fmt, '.bin')}"

    def wiki_page_rel(self, source_id: str) -> str:
        return f"sources/{source_id}.md"

    def wiki_page_display(self, source_id: str) -> str:
        return f"wiki/sources/{source_id}.md"

    def save_source(
        self,
        meta: SourceMetadata,
        extracted_text: str,
        chunks: list[dict[str, Any]],
        original_bytes: bytes,
        ext: str,
        provisions: list[dict[str, Any]] | None = None,
    ) -> None:
        directory = self.source_dir(meta.source_id)
        directory.mkdir(parents=True, exist_ok=True)
        original = directory / f"original{ext}"
        if not original.exists() or original.read_bytes() != original_bytes:
            atomic_write_bytes(original, original_bytes)
        atomic_write_text(self.extracted_path(meta.source_id), extracted_text or "")
        chunks_file = self.chunks_path(meta.source_id)
        atomic_write_text(chunks_file, json.dumps(chunks, ensure_ascii=False, indent=2))
        provisions_file = directory / "provisions.json"
        atomic_write_text(provisions_file, json.dumps(provisions or [], ensure_ascii=False, indent=2))
        meta_file = self.meta_path(meta.source_id)
        atomic_write_text(
            meta_file,
            json.dumps(meta.model_dump(mode="json"), ensure_ascii=False, indent=2),
        )

    def load_source_provisions(self, source_id: str) -> list[dict[str, Any]]:
        path = self.source_dir(source_id) / "provisions.json"
        if not path.exists():
            return []
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []

    def load_source_meta(self, source_id: str) -> dict[str, Any] | None:
        path = self.meta_path(source_id)
        if not path.exists():
            manifest = self.load_manifest()
            meta = manifest.get("sources", {}).get(source_id)
            return dict(meta) if meta else None
        return json.loads(path.read_text(encoding="utf-8"))

    def load_source_chunks(self, source_id: str) -> list[dict[str, Any]]:
        path = self.chunks_path(source_id)
        if not path.exists():
            return []
        return json.loads(path.read_text(encoding="utf-8"))

    def load_source_text(self, source_id: str) -> str | None:
        path = self.extracted_path(source_id)
        if not path.exists():
            return None
        return path.read_text(encoding="utf-8")

    def read_original(self, source_id: str, fmt: str) -> bytes:
        path = self.original_path(source_id, fmt)
        if not path.exists():
            # Try any original.* file if the canonical extension is missing.
            matches = sorted(self.source_dir(source_id).glob("original.*"))
            if matches:
                return matches[0].read_bytes()
            raise NotFoundError(f"Original file for source {source_id!r} is not stored", stage="retry")
        return path.read_bytes()

    def remove_source(self, source_id: str) -> None:
        directory = self.source_dir(source_id)
        if directory.exists():
            import shutil

            shutil.rmtree(directory)

    def record_job(self, job: ImportJob | dict[str, Any], manifest: dict[str, Any] | None = None) -> ImportJob:
        data = job.model_dump(mode="json") if isinstance(job, ImportJob) else dict(job)
        with self.lock():
            if manifest is None:
                manifest = self.load_manifest()
            jobs = manifest.setdefault("jobs", [])
            replaced = False
            for idx, existing in enumerate(jobs):
                if existing.get("job_id") == data["job_id"]:
                    jobs[idx] = data
                    replaced = True
                    break
            if not replaced:
                jobs.append(data)
            # Bound history size for local POC.
            if len(jobs) > 500:
                manifest["jobs"] = jobs[-500:]
            self.save_manifest(manifest)
        return ImportJob.model_validate(data)

    def get_job(self, job_id: str, manifest: dict[str, Any] | None = None) -> dict[str, Any] | None:
        manifest = manifest or self.load_manifest()
        for job in manifest.get("jobs", []):
            if job.get("job_id") == job_id:
                return job
        return None

    def list_jobs(self, limit: int = 50, manifest: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        manifest = manifest or self.load_manifest()
        jobs = list(manifest.get("jobs", []))
        return list(reversed(jobs))[: max(0, limit)]

    def list_sources(self, manifest: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        manifest = manifest or self.load_manifest()
        return [dict(meta) for meta in manifest.get("sources", {}).values()]


# ---------------------------------------------------------------------------
# Source service (import, retry, download)
# ---------------------------------------------------------------------------


class SourceService:
    def __init__(
        self,
        settings: Settings,
        *,
        allowlist: Allowlist | None = None,
        transport: Any | None = None,
        ocr_engine: Any | None = None,
    ) -> None:
        self.settings = settings
        self.allowlist = allowlist or Allowlist.load(settings.allowlist_path)
        self.transport = transport
        self.ocr_engine = ocr_engine
        self.store = SourceStore(settings)

    # --- metadata helpers -------------------------------------------------
    def _normalize_overrides(self, metadata: dict[str, Any] | None) -> dict[str, Any]:
        raw = dict(metadata or {})
        out: dict[str, Any] = {}
        for key in ("title", "issuing_authority", "official_url", "rationale"):
            if key in raw and raw[key] is not None:
                text = str(raw[key]).strip()
                out[key] = text or None
        for key in ("publication_date", "effective_from", "effective_to"):
            if key in raw and raw[key] not in (None, ""):
                try:
                    out[key] = format_date(parse_date_value(raw[key]))
                except ValueError as exc:
                    raise ImportFailure(
                        f"Invalid {key}: {raw[key]!r}",
                        stage="import",
                        field=f"metadata.{key}",
                    ) from exc
            elif key in raw:
                out[key] = None
        try:
            validate_effective_date_range(out.get("effective_from"), out.get("effective_to"))
        except ValueError as exc:
            raise ImportFailure(
                str(exc),
                stage="import",
                field="metadata.effective_to",
                details={
                    "effective_from": out.get("effective_from"),
                    "effective_to": out.get("effective_to"),
                },
            ) from exc
        if "validity_status" in raw and raw["validity_status"] not in (None, ""):
            out["validity_status"] = normalize_validity_status(raw["validity_status"])
        if "jurisdiction" in raw and raw["jurisdiction"] not in (None, ""):
            jurisdiction = normalize_jurisdiction(raw["jurisdiction"])
            if jurisdiction not in {"national", "shaanxi"}:
                raise ImportFailure(
                    f"Invalid jurisdiction {raw['jurisdiction']!r}; expected 'national' or 'shaanxi'",
                    stage="import",
                    field="metadata.jurisdiction",
                )
            out["jurisdiction"] = jurisdiction
        if "document_type" in raw and raw["document_type"] not in (None, ""):
            out["document_type"] = normalize_document_type(raw["document_type"])
        for key in ("concepts", "procedures", "tags"):
            if key in raw and raw[key] is not None:
                value = raw[key]
                if not isinstance(value, list):
                    value = [value]
                out[key] = value
        return out

    def _resolve_format(
        self,
        filename: str,
        data: bytes,
        *,
        content_type: str | None = None,
        fmt: str | None = None,
    ) -> str:
        if fmt:
            fmt = fmt.lower()
            if fmt in {"md", "markdown"}:
                return "markdown"
            if fmt in {"pdf", "docx", "txt"}:
                return fmt
            raise ImportFailure(f"Unsupported format {fmt!r}", stage="import")
        lowered = (data or b"").lstrip()[:1024].lower()
        if lowered.startswith(b"<!doctype html") or lowered.startswith(b"<html"):
            raise ImportFailure(
                "Downloaded/imported content is HTML, which is not a supported input format "
                "(supported: PDF, DOCX, Markdown, TXT)",
                stage="import",
                file=filename,
            )
        if content_type:
            ct = content_type.split(";")[0].strip().lower()
            if ct in {"text/html", "application/xhtml+xml"}:
                raise ImportFailure(
                    "Content-Type is HTML, which is not a supported input format "
                    "(supported: PDF, DOCX, Markdown, TXT)",
                    stage="import",
                    file=filename,
                )
            if ct in _CONTENT_TYPE_FORMAT and Path(filename).suffix.lower() not in EXTENSION_FORMATS:
                return _CONTENT_TYPE_FORMAT[ct]
        try:
            return detect_format(Path(filename), content_type=content_type, data=data)
        except ParseFailure as exc:
            raise ImportFailure(exc.message, stage="import", file=filename) from exc

    def _ingest_bytes(
        self,
        data: bytes,
        filename: str,
        *,
        origin: str,
        metadata: dict[str, Any] | None = None,
        fmt: str | None = None,
        content_type: str | None = None,
        fetched_at: str | None = None,
        requested_url: str | None = None,
        final_url: str | None = None,
        existing_job: dict[str, Any] | ImportJob | None = None,
    ) -> ImportJob:
        # Serialize the manifest/source check-and-write transaction across
        # threads and processes so concurrent imports cannot lose jobs/sources
        # and identical SHA-256 content is deduplicated reliably.
        with self.store.lock():
            return self._ingest_bytes_locked(
                data,
                filename,
                origin=origin,
                metadata=metadata,
                fmt=fmt,
                content_type=content_type,
                fetched_at=fetched_at,
                requested_url=requested_url,
                final_url=final_url,
                existing_job=existing_job,
            )

    def _ingest_bytes_locked(
        self,
        data: bytes,
        filename: str,
        *,
        origin: str,
        metadata: dict[str, Any] | None = None,
        fmt: str | None = None,
        content_type: str | None = None,
        fetched_at: str | None = None,
        requested_url: str | None = None,
        final_url: str | None = None,
        existing_job: dict[str, Any] | ImportJob | None = None,
    ) -> ImportJob:
        if not data:
            raise ImportFailure("File is empty", stage="import", file=filename)
        resolved_fmt = self._resolve_format(filename, data, content_type=content_type, fmt=fmt)
        overrides = self._normalize_overrides(metadata)
        sha = sha256_bytes(data)
        source_id = stable_source_id(sha)
        ext = _FORMAT_EXT[resolved_fmt]
        now = utcnow_iso()

        manifest = self.store.load_manifest()
        existing_meta = manifest.get("sources", {}).get(source_id)
        disk_meta: dict[str, Any] | None = None
        if isinstance(existing_meta, dict):
            meta_path = self.store.meta_path(source_id)
            if meta_path.exists():
                try:
                    loaded_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    loaded_meta = None
                if isinstance(loaded_meta, dict):
                    disk_meta = loaded_meta

        existing_job_model: ImportJob | None = None
        if existing_job is not None:
            existing_job_model = (
                existing_job if isinstance(existing_job, ImportJob) else ImportJob.model_validate(existing_job)
            )
            latest_raw = self.store.get_job(existing_job_model.job_id, manifest)
            if latest_raw is not None:
                latest = ImportJob.model_validate(latest_raw)
                if latest.status != "failed" and latest.parse_status in {"ok", "partial"} and latest.source_id == source_id:
                    # Another concurrent retry already succeeded; stay idempotent.
                    return latest
                existing_job_model = latest

        existing_invalid_dates = any(
            _effective_range_invalid(meta.get("effective_from"), meta.get("effective_to"))
            for meta in (existing_meta, disk_meta)
            if isinstance(meta, dict)
        )
        # Duplicate of a successfully parsed source: never create a second
        # record.  An existing record with an invalid effective-date range
        # (persisted by an older buggy import) is the exception: it may be
        # repaired through the same shared ingestion path below, but only with
        # a valid date range; valid records stay protected as duplicates.
        if (
            existing_meta
            and existing_meta.get("parse_status") in {"ok", "partial"}
            and existing_job_model is None
            and not existing_invalid_dates
        ):
            wiki_rel = self.store.wiki_page_rel(source_id)
            wiki_page = self.store.wiki_page_display(source_id) if (self.settings.wiki_path / wiki_rel).exists() else None
            job = ImportJob(
                job_id=_new_job_id(),
                source_id=source_id,
                filename=filename,
                origin=origin,
                url=overrides.get("official_url") or existing_meta.get("official_url"),
                sha256=sha,
                duplicate=True,
                # A Wiki page existing is not proof of indexing; report parsed
                # and leave index_status pending until a projection publishes it.
                status="parsed",
                parse_status=existing_meta.get("parse_status"),
                ocr_status=existing_meta.get("ocr_status"),
                index_status="pending",
                chunk_count=int(existing_meta.get("chunk_count") or 0),
                wiki_page=wiki_page,
                imported_at=now,
                updated_at=now,
                attempts=1,
                metadata={
                    "duplicate_of": source_id,
                    "overrides": overrides,
                },
            )
            return self.store.record_job(job, manifest)

        repair_invalid_dates = bool(
            existing_meta and existing_invalid_dates and existing_job_model is None
        )

        # Determine metadata for a new (or retried failed/repaired) source.
        if existing_meta and (
            (existing_meta.get("parse_status") == "failed" and existing_job_model is not None)
            or repair_invalid_dates
        ):
            merged = {
                k: existing_meta.get(k)
                for k in (
                    "title",
                    "issuing_authority",
                    "official_url",
                    "publication_date",
                    "effective_from",
                    "effective_to",
                    "validity_status",
                    "jurisdiction",
                    "document_type",
                    "concepts",
                    "procedures",
                    "tags",
                    "rationale",
                )
                if existing_meta.get(k) is not None
            }
            merged.update(overrides)
            try:
                validate_effective_date_range(
                    merged.get("effective_from"), merged.get("effective_to")
                )
            except ValueError as exc:
                raise ImportFailure(
                    str(exc),
                    stage="import",
                    field="metadata.effective_to",
                    details={
                        "effective_from": merged.get("effective_from"),
                        "effective_to": merged.get("effective_to"),
                        "repair_required": True,
                    },
                ) from exc
            overrides = merged

        jurisdiction = overrides.get("jurisdiction")
        official_url = overrides.get("official_url") or final_url or requested_url
        if not jurisdiction and official_url:
            entry = self.allowlist.match(official_url)
            if entry:
                jurisdiction = entry.jurisdiction
        jurisdiction = jurisdiction or "national"
        title = overrides.get("title") or (existing_meta or {}).get("title") or Path(filename).stem or source_id

        # Store the original snapshot first so failed parses remain retryable.
        directory = self.store.source_dir(source_id)
        directory.mkdir(parents=True, exist_ok=True)
        original_path = self.store.original_path(source_id, resolved_fmt)
        original_path.write_bytes(data)

        parsed: ParsedDocument | None = None
        parse_error: str | None = None
        error_stage: str | None = None
        try:
            parsed = parse_document(
                original_path,
                source_id,
                format=resolved_fmt,
                settings=self.settings,
                ocr_engine=self.ocr_engine,
            )
        except ParseFailure as exc:
            parse_error = exc.message
            error_stage = "parse"
        except Exception as exc:  # pragma: no cover - defensive
            parse_error = f"{type(exc).__name__}: {exc}"
            error_stage = "parse"

        if parsed is not None:
            parse_status = parsed.parse_status
            ocr_status = parsed.ocr_status
            errors = parsed.errors
            extracted_text = parsed.text
            chunks = [chunk.to_dict() for chunk in parsed.chunks]
            chunk_count = len(parsed.chunks)
            provision_count = len(parsed.provisions)
            page_count = parsed.page_count
            ocr_pages = parsed.ocr_pages
            ocr_engine = parsed.metadata.get("ocr_engine")
            extra_meta = parsed.metadata
            if parse_status == "failed":
                error_stage = "ocr" if any(e.get("stage") == "ocr" for e in errors) else "parse"
                parse_error = "; ".join(str(e.get("message")) for e in errors) or "Parsing failed"
        else:
            parse_status = "failed"
            ocr_status = "failed" if resolved_fmt == "pdf" else "not_needed"
            errors = [{"stage": error_stage or "parse", "message": parse_error or "Parsing failed"}]
            extracted_text = ""
            chunks = []
            chunk_count = 0
            provision_count = 0
            page_count = 0
            ocr_pages = []
            ocr_engine = None
            extra_meta = {}

        meta = SourceMetadata(
            source_id=source_id,
            title=str(title),
            format=resolved_fmt,
            origin=origin,
            original_filename=filename,
            local_file=f"sources/{source_id}/original{ext}",
            extracted_text=f"sources/{source_id}/extracted.txt",
            sha256=sha,
            official_url=official_url,
            requested_url=requested_url,
            final_url=final_url,
            issuing_authority=overrides.get("issuing_authority"),
            publication_date=overrides.get("publication_date"),
            effective_from=overrides.get("effective_from"),
            effective_to=overrides.get("effective_to"),
            validity_status=overrides.get("validity_status") or "unknown",
            jurisdiction=jurisdiction,
            document_type=overrides.get("document_type") or "other",
            fetched_at=fetched_at,
            imported_at=now,
            parse_status=parse_status,
            ocr_status=ocr_status,
            errors=errors,
            chunk_count=chunk_count,
            provision_count=provision_count,
            page_count=page_count,
            ocr_pages=ocr_pages,
            ocr_engine=ocr_engine,
            concepts=overrides.get("concepts") or [],
            procedures=overrides.get("procedures") or [],
            tags=overrides.get("tags") or [],
            rationale=overrides.get("rationale"),
            metadata={
                **{k: v for k, v in extra_meta.items() if k not in {"format", "errors", "parse_status", "ocr_status", "chunk_count", "provision_count"}},
                **({"content_type": content_type} if content_type else {}),
            },
        )
        self.store.save_source(
            meta,
            extracted_text,
            chunks,
            data,
            ext,
            provisions=[p.to_dict() for p in parsed.provisions] if parsed is not None else [],
        )
        manifest = self.store.load_manifest()
        manifest["sources"][source_id] = meta.model_dump(mode="json")

        if existing_job_model is not None:
            job = existing_job_model.model_copy(deep=True)
            job.attempts = existing_job_model.attempts + 1
            job.history = list(existing_job_model.history)
            if existing_job_model.error:
                job.history.append(
                    {
                        "attempt": existing_job_model.attempts,
                        "error": existing_job_model.error,
                        "error_stage": existing_job_model.error_stage,
                        "at": existing_job_model.updated_at,
                    }
                )
            job.job_id = existing_job_model.job_id
            job.imported_at = existing_job_model.imported_at
        else:
            job = ImportJob(job_id=_new_job_id(), filename=filename, origin=origin, imported_at=now)
        job.source_id = source_id
        job.filename = filename
        job.origin = origin
        job.url = official_url
        job.sha256 = sha
        job.duplicate = False
        job.parse_status = parse_status
        job.ocr_status = ocr_status
        job.index_status = "pending"
        job.chunk_count = chunk_count
        job.wiki_page = None
        job.updated_at = now
        job.metadata = {
            **(job.metadata or {}),
            "overrides": overrides,
            "requested_url": requested_url,
            "final_url": final_url,
            "format": resolved_fmt,
        }
        if parse_status == "failed":
            job.status = "failed"
            job.error = parse_error or "Parsing failed"
            job.error_stage = error_stage or "parse"
        else:
            job.status = "parsed"
            job.error = None
            job.error_stage = None
        return self.store.record_job(job, manifest)

    def import_upload(
        self,
        filename: str,
        data: bytes,
        metadata: dict[str, Any] | None = None,
    ) -> ImportJob:
        return self._ingest_bytes(data, filename, origin="upload", metadata=metadata)

    def import_local_file(
        self,
        path: str | Path,
        metadata: dict[str, Any] | None = None,
    ) -> ImportJob:
        file_path = Path(path)
        if not file_path.exists() or not file_path.is_file():
            raise NotFoundError(f"Local file not found: {file_path}", stage="import")
        data = file_path.read_bytes()
        return self._ingest_bytes(data, file_path.name, origin="local_file", metadata=metadata)

    def import_url(
        self,
        url: str,
        metadata: dict[str, Any] | None = None,
        *,
        existing_job: dict[str, Any] | ImportJob | None = None,
    ) -> ImportJob:
        url = (url or "").strip()
        entry = self.allowlist.check(url)
        overrides = self._normalize_overrides(metadata)
        if not overrides.get("jurisdiction"):
            overrides["jurisdiction"] = entry.jurisdiction
        if not overrides.get("official_url"):
            overrides["official_url"] = url
        existing_model: ImportJob | None = None
        if existing_job is not None:
            existing_model = (
                existing_job if isinstance(existing_job, ImportJob) else ImportJob.model_validate(existing_job)
            )
        now = utcnow_iso()
        filename = Path(urllib.parse.urlsplit(url).path).name or "download"
        base_job = (
            existing_model.model_copy(deep=True)
            if existing_model is not None
            else ImportJob(job_id=_new_job_id(), filename=filename, origin="url", imported_at=now)
        )
        base_job.filename = filename
        base_job.origin = "url"
        base_job.url = url
        base_job.updated_at = now
        base_job.metadata = {
            **(base_job.metadata or {}),
            "candidate": dict(overrides),
            "overrides": dict(overrides),
            "requested_url": url,
        }

        def fail(message: str, stage: str) -> ImportJob:
            if existing_model is not None:
                base_job.attempts = existing_model.attempts + 1
                history = list(existing_model.history)
                if existing_model.error:
                    history.append(
                        {
                            "attempt": existing_model.attempts,
                            "error": existing_model.error,
                            "error_stage": existing_model.error_stage,
                            "at": existing_model.updated_at,
                        }
                    )
                base_job.history = history
                base_job.imported_at = existing_model.imported_at
            else:
                base_job.attempts = 1
            base_job.status = "failed"
            base_job.error = message
            base_job.error_stage = stage
            base_job.updated_at = utcnow_iso()
            return self.store.record_job(base_job)

        downloader = Downloader(self.settings, self.allowlist, transport=self.transport)
        try:
            result = downloader.fetch(url)
        except AllowlistError as exc:
            return fail(exc.message, "download")
        except DownloadFailure as exc:
            return fail(exc.message, "download")

        filename = result.filename_hint or filename
        content_type = result.content_type
        try:
            fmt = self._resolve_format(filename, result.body, content_type=content_type)
        except ImportFailure as exc:
            return fail(exc.message, "download")
        if not overrides.get("title"):
            # Use a readable fallback title from the URL/filename; never invent legal content.
            stem = Path(filename).stem or "download"
            overrides["title"] = stem
        try:
            job = self._ingest_bytes(
                result.body,
                filename,
                origin="url",
                metadata=overrides,
                fmt=fmt,
                content_type=content_type,
                fetched_at=now,
                requested_url=url,
                final_url=result.final_url,
                existing_job=existing_model,
            )
        except ImportFailure as exc:
            # Metadata/date-range validation failures are request validation
            # errors, not transient import failures: reject them consistently
            # with local uploads instead of persisting a failed job.
            if exc.field and str(exc.field).startswith("metadata."):
                raise
            return fail(exc.message, "import")
        except Exception as exc:
            return fail(f"{type(exc).__name__}: {exc}", "import")
        job.metadata = {
            **(job.metadata or {}),
            "candidate": dict(overrides),
            "requested_url": url,
            "final_url": result.final_url,
        }
        return self.store.record_job(job)

    # --- retry ------------------------------------------------------------
    def retry_job(self, job_id: str) -> ImportJob:
        # Hold the cross-process lock for the whole retry so attempts/history
        # and the resulting source/job manifest update are one consistent
        # transaction (FileLock is reentrant within a thread).
        with self.store.lock():
            return self._retry_job_locked(job_id)

    def _retry_job_locked(self, job_id: str) -> ImportJob:
        manifest = self.store.load_manifest()
        raw_job = self.store.get_job(job_id, manifest)
        if raw_job is None:
            raise NotFoundError(f"Import job {job_id!r} was not found", stage="retry")
        job = ImportJob.model_validate(raw_job)
        if job.status != "failed":
            return job
        if job.origin == "url":
            candidate_meta = dict((job.metadata or {}).get("candidate") or (job.metadata or {}).get("overrides") or {})
            url = job.url or candidate_meta.get("official_url") or (job.metadata or {}).get("requested_url")
            if not url:
                job.status = "failed"
                job.error = "Cannot retry download job: URL is not recorded"
                job.error_stage = "retry"
                return self.store.record_job(job, manifest)
            try:
                return self.import_url(url, candidate_meta, existing_job=job)
            except AllowlistError as exc:
                job.history = list(job.history) + [
                    {"attempt": job.attempts, "error": job.error, "error_stage": job.error_stage, "at": job.updated_at}
                ]
                job.attempts += 1
                job.status = "failed"
                job.error = exc.message
                job.error_stage = "download"
                job.updated_at = utcnow_iso()
                return self.store.record_job(job, manifest)
        # Local/upload retry: re-parse the stored original snapshot.
        source_id = job.source_id
        meta = self.store.load_source_meta(source_id) if source_id else None
        if not source_id or not meta:
            job.attempts += 1
            job.history = list(job.history) + [
                {"attempt": job.attempts - 1, "error": job.error, "error_stage": job.error_stage, "at": job.updated_at}
            ]
            job.status = "failed"
            job.error = "Cannot retry import: original source snapshot is not available"
            job.error_stage = "retry"
            job.updated_at = utcnow_iso()
            return self.store.record_job(job, manifest)
        try:
            data = self.store.read_original(source_id, str(meta.get("format") or "txt"))
        except NotFoundError as exc:
            job.attempts += 1
            job.status = "failed"
            job.error = exc.message
            job.error_stage = "retry"
            job.updated_at = utcnow_iso()
            return self.store.record_job(job, manifest)
        overrides = {
            k: meta.get(k)
            for k in (
                "title",
                "issuing_authority",
                "official_url",
                "publication_date",
                "effective_from",
                "effective_to",
                "validity_status",
                "jurisdiction",
                "document_type",
                "concepts",
                "procedures",
                "tags",
                "rationale",
            )
            if meta.get(k) is not None
        }
        overrides.update(dict((job.metadata or {}).get("overrides") or {}))
        return self._ingest_bytes(
            data,
            str(job.filename or meta.get("original_filename") or f"{source_id}.{meta.get('format')}"),
            origin=job.origin,
            metadata=overrides,
            fmt=str(meta.get("format") or "") or None,
            fetched_at=meta.get("fetched_at"),
            requested_url=meta.get("requested_url"),
            final_url=meta.get("final_url"),
            existing_job=job,
        )

    def retry_failed(self, job_ids: list[str] | None = None) -> list[ImportJob]:
        manifest = self.store.load_manifest()
        if job_ids is None:
            job_ids = [
                str(job["job_id"])
                for job in manifest.get("jobs", [])
                if job.get("status") == "failed"
            ]
        results: list[ImportJob] = []
        for job_id in job_ids:
            try:
                results.append(self.retry_job(job_id))
            except NotFoundError:
                continue
        return results

    # --- listing ----------------------------------------------------------
    def list_jobs(self, limit: int = 50) -> list[ImportJob]:
        return [ImportJob.model_validate(job) for job in self.store.list_jobs(limit)]

    def list_sources(self) -> list[dict[str, Any]]:
        return self.store.list_sources()
