# Frontend–Backend API Contract & Adapter Specification

This document defines the HTTP JSON contract expected by the local web UI (`frontend/`) and the thin adapter layer (`frontend/src/api.ts`). The adapter accepts common response-shape variants from a FastAPI backend so minor field-name differences do not break the UI, while documenting the canonical endpoints and payloads for backend alignment.

## Base URL & Proxy

- Default local API base URL: same origin (`""`) when served by FastAPI static mount (`backend.cli serve` mounts `frontend/dist/` when present), or `VITE_API_BASE_URL` (default `http://127.0.0.1:8000` during `npm run dev` via Vite proxy for `/api/*` and `/health`).
- Health endpoints: `GET /health` and `GET /api/health` are aliases of `GET /api/status`. All API endpoints live under `/api` (configurable via `VITE_API_PREFIX`, default `/api`).

## Endpoints

### 1. Health & System Status

`GET /api/status` (fallback probed by adapter: `GET /api/health` + `GET /api/sync/status`)

Canonical response (`200 OK`):

```json
{
  "service_status": "ok",
  "active_index": {
    "index_version": "idx-20260417-01",
    "wiki_revision": "f3ffb4d",
    "ontology_version": "0.1.0",
    "built_at": "2026-04-17T08:00:00Z",
    "graph_store": "ladybugdb",
    "vector_store": "lancedb",
    "document_count": 0,
    "wiki_page_count": 0
  },
  "sync": {
    "run_id": "sync-20260417-01",
    "status": "idle",
    "target_revision": "f3ffb4d",
    "active_revision": "f3ffb4d",
    "index_version": "idx-20260417-01",
    "started_at": "2026-04-17T07:59:40Z",
    "finished_at": "2026-04-17T08:00:00Z",
    "error_summary": null,
    "can_retry": false,
    "previous_index_preserved": true,
    "attempts": 1,
    "mode": "incremental",
    "rebuild": false,
    "main_branch": "master",
    "last_failed_target_revision": null
  },
  "config_warnings": []
}
```

Status enum values for `sync.status`: `idle | running | succeeded | failed | uninitialized | unknown`. When no index has been published yet (or when an initial sync/state-write fails), `active_index` is `{}` and the frontend does not indicate that a previous index was preserved. If a subsequent sync or state persistence fails after a prior index was published, `active_index` continues pointing to the prior healthy index while `sync.status` reports `"failed"` with `can_retry: true` and `last_failed_target_revision` set.

### 2. Ask a Question (Wiki-as-SSOT or Vector RAG Baseline)

`POST /api/query` (fallback accepted: `POST /api/ask`)

Request body:

```json
{
  "question": "What are the filing steps and statutory basis for ...",
  "mode": "wiki",
  "approach": "wiki_ssot",
  "as_of_date": "2026-04-17",
  "include_comparison": false,
  "is_fictional_case": false,
  "options": {
    "query_date": "2026-04-17",
    "is_fictional_case": null
  }
}
```

- `mode`: `"wiki"` (default, Wiki-as-SSOT) | `"vector_baseline"` (chunked vector RAG) | `"compare"` (returns both side-by-side when supported).
- `approach` and `options`: compatibility aliases sent alongside canonical fields for backends bound directly to `src/qa/models.py`.
- `as_of_date`: optional `YYYY-MM-DD` string (invalid format returns HTTP `422`). Omitted or `null` defaults to currently effective legal versions; when non-null in a response (unless `validity_notice` is `"current_effective"` or `historical_query` is `false`), the UI renders it as a historical legal-version query.
- Fallback behavior: the frontend adapter falls back from `POST /api/query` to `POST /api/ask` **only** on HTTP `404`/`405` and surfaces `4xx`/`5xx` (e.g. `422` validation, `503` unconfigured LLM, `500` internal error) directly.

Canonical response (`200 OK`):

```json
{
  "question": "...",
  "mode": "wiki",
  "as_of_date": null,
  "answer": "Summary answer text...",
  "status": "answered",
  "validity_notice": "current_effective",
  "uncertainty_flags": [],
  "notices": [],
  "conflicts": [
    {
      "topic": "Filing deadline",
      "description": "Two sources state different timelines.",
      "positions": [
        {
          "statement": "15 working days",
          "regulation_name": "...",
          "provision_number": "Article 12",
          "effective_date": "2023-01-01",
          "source_url": "https://..."
        }
      ]
    }
  ],
  "claims": [
    {
      "claim_id": "clm-1",
      "statement": "Applicants must submit Form A within 15 working days.",
      "confidence": "supported",
      "validity_status": "effective",
      "section": "applicable_basis",
      "requires_verification": false,
      "evidence": [
        {
          "source_id": "src-001",
          "regulation_name": "Administrative Licensing Law of the PRC",
          "provision_number": "Article 32",
          "official_url": "https://www.gov.cn/...",
          "wiki_page": "wiki/sources/src-001.md",
          "location": "Chapter IV, Article 32, p. 8",
          "excerpt": "Verbatim excerpt from the original text...",
          "issuing_authority": "Standing Committee of the NPC",
          "effective_date": "2019-04-23",
          "validity_status": "effective"
        }
      ]
    }
  ],
  "case_analysis": {
    "applicable_basis": ["..."],
    "key_facts": ["..."],
    "facts_to_verify": ["..."],
    "procedure_requirements": ["..."],
    "available_courses_of_action": ["..."],
    "concrete_steps": ["..."]
  },
  "retrieval_trace": {
    "strategy": "concept_page+graph+vector_fallback",
    "wiki_pages_used": ["wiki/procedures/example.md"],
    "graph_hops": 2,
    "chunk_count": 5,
    "latency_ms": 820
  },
  "index_metadata": {
    "index_version": "idx-20260417-01",
    "wiki_revision": "f3ffb4d",
    "ontology_version": "0.1.0",
    "built_at": "2026-04-17T08:00:00Z"
  },
  "baseline_comparison": null
}
```

- `status`: `"answered" | "answered_with_caveats" | "insufficient_evidence" | "conflict" | "error"` (emitted by `src/qa/api_adapter.py`; inferred from `validity_notice`/`conflicts`/`notices`/`claims` if omitted).
- `validity_notice`: `"current_effective" | "historical_as_of_YYYY-MM-DD" | "insufficient_evidence" | "conflict" | "unknown_validity"`.
- `claims[].confidence`: `"supported" | "partial" | "conflict" | "insufficient_evidence" | "unknown_validity"`. Zero-evidence claims are always treated as unsupported in the UI.
- **Mixed-answer grounding safeguard:** When an answer contains both grounded claims and unsupported/unverified claims, per-claim marking is preserved (`confidence: "insufficient_evidence"`, `evidence: []`), `answer` is rewritten so unsupported claim text does not leak into the summary, `notices` / `uncertainty_flags` record `unsupported_claim`, `status` is set to `"answered_with_caveats"`, and `validity_notice` is set to `"insufficient_evidence"` (not `"current_effective"`).
- `case_analysis`: optional object populated for fictional case scenario questions. String entries (from `src/qa/api_adapter.py`) are matched back to structured `claims[]` by section/text.
- `baseline_comparison`: optional nested answer object (same shape) when `mode === "compare"`.

### 3. Local File Upload & Import

`POST /api/import/upload` (`multipart/form-data`)

Form fields:
- `file`: required binary file (`.pdf`, `.docx`, `.md`, `.markdown`, `.txt`)
- `title`: optional string
- `issuing_authority`: optional string
- `official_url`: optional string
- `publication_date`: optional `YYYY-MM-DD`
- `validity_status`: optional string (`effective | amended | repealed | draft | unknown`)
- `jurisdiction`: optional string (`national | shaanxi`)
- `effective_from`: optional `YYYY-MM-DD`
- `effective_to`: optional `YYYY-MM-DD`
- `document_type`: optional string (e.g. `law`, `regulation`, `administrative_regulation`, `local_regulation`, `administrative_normative_document`, `judicial_interpretation`, `procedure_guidance`)
- `auto_compile`: optional boolean string (`"true"` / `"false"`, default `"true"`)

Validation note: inverted or equal effective date ranges (`effective_from >= effective_to`) are rejected with HTTP `422` (`ImportFailure`) before persisting without poisoning subsequent imports; historical bad-date records can be repaired by re-uploading identical bytes (same SHA-256) with valid dates.

Canonical response (`200 OK` or `201 Created`):

```json
{
  "job_id": "imp-001",
  "source_id": "src-001",
  "filename": "sample.pdf",
  "sha256": "abc123...",
  "duplicate": false,
  "status": "indexed",
  "parse_status": "ok",
  "ocr_status": "not_needed",
  "index_status": "succeeded",
  "chunk_count": 14,
  "wiki_page": "wiki/sources/src-001.md",
  "error": null,
  "error_stage": null,
  "imported_at": "2026-04-17T08:10:00Z"
}
```

On parse, OCR, validation, or index error, return structured JSON (HTTP `422` for validation/parse/import failures or `status: "failed"` with `detail`/`error` + `error_stage` + `job_id`) so the UI can show actionable diagnostics and enable retry. Successful uploads return HTTP `200` with job fields (`can_retry`, optional `warnings`, and `metadata` carrying index/commit revisions when auto-synced).

### 4. Import Manifest / Recent Jobs & Retry

- `GET /api/imports` (optional query `?limit=50`) -> `{ "items": [ ...ImportJob ] }`
- `POST /api/imports/{job_id}/retry` -> returns updated `ImportJob` (`200` on success, `404` `NotFoundError` when `job_id` is not found)

### 5. Sync History, Rebuild & Retry

- `GET /api/sync/status` -> `{ "sync": SyncState, "active_index": ActiveIndex, "history": [ SyncRun ] }`
- `POST /api/sync/retry` -> `{ "sync": SyncState, "active_index": ActiveIndex, "history": [ SyncRun ] }` (retries last failed target revision)
- `POST /api/sync/run` (optional body `{ "revision": "HEAD", "rebuild": false, "main_branch": null }`) -> triggers explicit merged-revision sync locally and returns `{ "sync", "active_index", "history" }` (pre-publication snapshot integrity errors return HTTP `500` `PROJECTION_FAILED` and state persistence errors return HTTP `500` `SYNC_FAILED`, without switching `active_index`)
- `POST /api/rebuild` (optional body `{ "revision": "HEAD" }`) -> triggers full rebuild from a merged revision and returns `{ "sync", "active_index", "history" }`

## Error Envelope Convention

All `4xx`/`5xx` errors should return JSON:

```json
{
  "detail": "Human-readable actionable error message",
  "error_code": "PARSE_FAILED",
  "stage": "parse",
  "file": "wiki/sources/example.md",
  "field": "frontmatter.issuing_authority"
}
```

The frontend adapter handles FastAPI default `{ "detail": "..." }`, Pydantic validation arrays `{ "detail": [{ "loc": [...], "msg": "..." }] }`, and custom `{ "error": "...", "stage": "..." }` envelopes.
