# API 契约

OpenAPI schema served by FastAPI is the machine-readable source of truth. All JSON uses UTF-8. Every /api route except health requires a bearer token mapped server-side to a user identity. Each KB-scoped read/write applies membership authorization before reading the resource. A caller receives a not-found response on unknown IDs and inaccessible KBs so IDs do not leak. Editors create drafts, reviewers approve and publish, readers query published versions.

## Status and creation

- GET /health checks process and database readiness. It does not require a user token.
- GET /api/status lists only KBs the user can access. state is uninitialized, building, published, or failed. A separate active release id indicates whether a failed newest build still has a usable older version.
- POST /api/kb accepts name, creates blank independent content/schema and returns id.
- GET /api/kb/{kb} returns authorized current state, non-reader draft and revision history.
- PUT /api/kb/{kb}/members is owner-only. Role is editor, reviewer, reader or removal. The initial token-map adapter represents each login identity by a stable user id.

## Ontology and editing

- POST /api/kb/{kb}/ontology/validate checks a JSON ontology including types, properties and relation constraints and returns field-addressable issues.
- PUT /api/kb/{kb}/ontology writes an optimistic-concurrency draft with expected revision.
- POST /api/kb/{kb}/ontology/approve creates an immutable approved ontology version. It does not update released reader content until a knowledge release is published.
- A base revision mismatch returns 409 and current revision. Validation errors return 422 with issues and affected object ids.

Stable type and property ids are separate from labels. Property types are string, number, boolean, date, datetime, enum, text, array and object. Relation endpoints, cardinality and inverse id are checked against that KB's schema. Schema edits report affected instances, relations and Wiki references before publication.

## Documents, candidate review and Wiki

A multipart document upload includes file and optional display title. It stores the original object and returns a KB-scoped durable parse job. Parsing and OCR happen in the Worker. GET jobs/{id} reports queued, building, completed, failed or cancelled state with progress. POST /jobs/{id}/retry retries a failed task. POST /jobs/{id}/cancel cancels a queued or building document task, and the requester or a KB owner can cancel it. A successfully parsed document enters the draft. If an ontology exists, the Worker queues extraction from the exact current ontology and document revisions. Imported file objects are addressed by SHA-256 within the owning KB and only accessible to authorized members. A source citation identifies document revision and page, paragraph or character range.

Candidates are proposed entities, relations or claims with source evidence. They can be listed by their KB and selected document. POST candidates/extract queues one idempotent task per selected document and returns its job ids. Extraction snapshots the document hash, ontology digest and configured chat model. Results commit only if these inputs remain current. Confirmation requires an authorized editor. Candidate confirmation creates draft graph records and is visible to reader search only after successful release.

Wiki page get/list includes expected revision. PUT page requires expected revision and reports a 409 conflict for concurrent edits. Page source references preserve the exact document revision, release id and source offset.

## Release, rollback and query

POST /api/kb/{kb}/publish accepts reviewed draft revision and a unique idempotency key. It returns a durable job id and frozen input manifest digest. GET job and POST retry report queued, building, published or failed. Retries use the same request key/manifest. Changing the draft does not mutate an existing job.

GET releases lists each immutable release id, manifest digest, ontology and content revisions, retriever/model configuration and status. POST /api/kb/{kb}/rollback accepts an existing released version. Rebuild failure never changes the active pointer.

POST /api/kb/{kb}/query accepts question and optional limit. Every response is bound to one version or has version null. Each evidence item identifies release, document version, exact excerpt and source offset. Non-empty answer claims are linked to evidence ids. Empty KB returns a no-model actionable initialization status; unsupported claims yield an evidence-gap result.

## Errors

JSON error response uses detail, stable error code, stage and field/object information. 401 indicates missing/invalid authentication. 403 indicates insufficient authorized role. 404 indicates inaccessible KB/resource. 409 indicates optimistic conflict. 422 indicates malformed request, ontology constraint or unreadable upload. 503 indicates required service unavailable.


## 发布资料与图查询

- GET /api/kb/{kb}/graph returns confirmed entities, relations and claims from that KB active release only. The response includes its release id.
- GET /api/kb/{kb}/releases/{version}/documents/{source_id} resolves original normalized text from the requested immutable release. Membership is checked before source access. Unknown KB, release or source ids return 404.
- Published page and source reads for reader roles resolve from an authorized release. Readers cannot list draft candidates or use editing routes.

A release validates graph constraints, checks every original object's SHA-256, builds the PostgreSQL retrieval index, and stores a manifest and index checksum object before updating the active pointer in the same transaction. Index or artifact failure rolls back and leaves the prior active release. A failed job can be retried from its frozen manifest.
