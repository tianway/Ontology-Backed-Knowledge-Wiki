# Local Operations Runbook (Windows PowerShell)

This runbook documents the verified, reproducible local workflows for the Ontology-Backed Knowledge Wiki POC, aligned with the actual `backend.cli` and `qa.cli` interfaces and current workspace state as of **2026-12-17**.

---

## 1. Prerequisites & Verified Runtime Notes

- **Python 3.12+** (verified: `3.12.5` via `backend.cli doctor`)
- **Node.js 20+** and **npm** (used for `frontend/`; Vite 6 + React 19 + Vitest 4)
- **Git** (local repository currently has only branch `master` at `f3ffb4d`, with **no configured remote**)
- **Python packages:** install from `requirements.txt`:
  ```powershell
  python -m pip install -r requirements.txt
  ```
  Key Windows compatibility pins recorded in `requirements.txt`:
  - `rapidocr-onnxruntime==1.4.4` with `onnxruntime==1.20.1` (`onnxruntime 1.32.x` segfaulted on import on Windows 10)
  - `real-ladybug==0.15.3` (`ladybug 0.23.1` failed to load native DLLs due to missing OpenSSL 3 runtime)
  - `lancedb==0.42.1` and `pyarrow==26.0.1`

---

## 2. Environment Setup & Configuration

Run commands from the repository root in Windows PowerShell:

```powershell
Copy-Item .env.example .env
$env:PYTHONPATH = "src"
```

> In Bash / Git Bash, substitute `cp .env.example .env` and prefix commands with `PYTHONPATH=src`.

Key variables in `.env` (see `.env.example` for defaults; **never commit `.env` or API keys**):

| Group | Variable(s) | Notes |
| --- | --- | --- |
| Workspace | `OKW_REPO_ROOT`, `OKW_DATA_DIR=data`, `OKW_ALLOWLIST_FILE=config/source_allowlist.yaml`, `OKW_CATALOG_FILE=data/catalog/entities.yaml` | Committed data lives under `data/sources/`, `data/manifests/` (excluding `.imports.lock`), `data/wiki/`, and `data/catalog/`. |
| Server / Logging | `OKW_HOST=127.0.0.1`, `OKW_PORT=8000`, `OKW_CORS_ORIGINS`, `OKW_LOG_LEVEL=INFO`, `OKW_LOG_JSON=true`, `OKW_LOG_FILE` | Controls `backend.cli serve` and structured JSON logs. |
| Backend LLM | `OKW_LLM_PROVIDER`, `OKW_LLM_BASE_URL`, `OKW_LLM_MODEL`, `OKW_LLM_API_KEY`, `OKW_LLM_TEMPERATURE`, `OKW_LLM_TIMEOUT`, `OKW_LLM_MAX_TOKENS` | Used by LLM discovery and as fallback for `QA_LLM_*`. Currently unconfigured in the main workspace. |
| Backend Embeddings | `OKW_EMBEDDING_PROVIDER=local_hash` (or `openai_compatible`), `OKW_EMBEDDING_BASE_URL`, `OKW_EMBEDDING_MODEL`, `OKW_EMBEDDING_API_KEY`, `OKW_EMBEDDING_DIM=384` | `local_hash` is a deterministic offline fallback for local smoke tests; configure `openai_compatible` for semantic retrieval quality. |
| QA & Baseline | `QA_LLM_*`, `QA_EMBED_*`, `QA_RETRIEVAL_TOP_K=8`, `QA_CONCEPT_TOP_K=3`, `QA_GRAPH_HOPS=2`, `QA_BASELINE_CHUNK_SIZE=800`, `QA_BASELINE_CHUNK_OVERLAP=100`, `QA_BASELINE_TOP_K=8`, `QA_PROMPT_VERSION`, `QA_BASELINE_PROMPT_VERSION` | Read by `src/qa/config.py`; missing required settings raise clear configuration errors. |
| Parsing & OCR | `OKW_CHUNK_SIZE=900`, `OKW_CHUNK_OVERLAP=100`, `OKW_OCR_ENABLED=true`, `OKW_OCR_DPI=200`, `OKW_OCR_MIN_TEXT_CHARS=20`, `OCR_ENGINE=rapidocr-onnxruntime` | No external Tesseract binary is required. |
| Download / Upload | `OKW_HTTP_TIMEOUT_SECONDS=30`, `OKW_HTTP_MAX_BYTES=52428800`, `OKW_HTTP_MAX_REDIRECTS=5`, `OKW_MAX_UPLOAD_BYTES=52428800` | Enforces timeouts, size caps, and redirect allowlist checks. |
| Git Sync | `OKW_GIT_MAIN_BRANCH` (empty = auto-detect `main`/`master`), `OKW_AUTO_COMMIT=true`, `OKW_AUTO_SYNC=true`, `OKW_ALLOW_UNMERGED=false` | Keep `OKW_ALLOW_UNMERGED=false` outside temporary local testing. |
| Frontend | `VITE_API_PROXY_TARGET=http://127.0.0.1:8000`, `VITE_API_BASE_URL`, `VITE_API_PREFIX=/api` | Used by Vite dev server proxy and API client. |

Check environment health and current index state:

```powershell
$env:PYTHONPATH = "src"
python -m backend.cli doctor
python -m backend.cli status
```

Current `doctor` output reports `ok: true` with three expected warnings until live models and an index are configured/published: `local_hash` embedding fallback, missing `OKW_LLM_BASE_URL` / `OKW_LLM_MODEL`, and no active index published yet in the main workspace (`backend.cli status` returns `active_index: {}` and `sync.status: "uninitialized"`).

---

## 3. Running the Backend Server & Local Web UI

### Start the FastAPI Backend

```powershell
$env:PYTHONPATH = "src"
python -m backend.cli serve --host 127.0.0.1 --port 8000
```

- Exposes `/health`, `/api/health`, `/api/status`, `/api/sync/status`, `/api/sync/run`, `/api/sync/retry`, `/api/rebuild`, `/api/imports`, `/api/import/upload`, `/api/imports/{job_id}/retry`, `/api/query`, and `/api/ask` (see [`docs/API_CONTRACT.md`](API_CONTRACT.md)).
- If `frontend/dist/` exists, FastAPI mounts it as static HTML at `/`.

### Start the Frontend (Dev Mode)

In a second PowerShell terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173`. Vite proxies `/api/*` and `/health` to `http://127.0.0.1:8000`.

### Build & Verify the Frontend

```powershell
cd frontend
npm run typecheck
npm test
npm run build
```

---

## 4. Allowlisted Source Discovery & Download

- `config/source_allowlist.yaml` defines **30 official domains** (`20` national PRC central authorities and `10` Shaanxi provincial authorities; prefecture-, city-, and county-level sites are excluded for the initial POC). Subdomains of listed domains are permitted; HTTP redirects are also checked against the allowlist.
- Pass `--no-auto-commit --no-auto-sync` during batch staging if you prefer to review `data/` and commit to Git manually before rebuilding projections.

### LLM Candidate Discovery (requires configured `OKW_LLM_*`)

```powershell
$env:PYTHONPATH = "src"
python -m backend.cli discover `
  --topic "行政许可与政务服务" `
  --max-candidates 8 `
  --output data/tmp/candidates.json
```

Add `--download --compile` to chain download, import, and Wiki compilation after discovery (add `--force` to force full recompile). Without a live LLM endpoint, `discover` exits with a configuration error.

### Direct Allowlisted Download & Import

Download from a candidates JSON file:

```powershell
$env:PYTHONPATH = "src"
python -m backend.cli download `
  --candidates data/tmp/candidates.json `
  --compile `
  --no-auto-commit --no-auto-sync
```

Or download explicit official allowlisted URLs:

```powershell
$env:PYTHONPATH = "src"
python -m backend.cli download `
  "https://www.gov.cn/..." `
  --jurisdiction national `
  --document-type regulation `
  --title "法规标题" `
  --issuing-authority "发布机关" `
  --publication-date 2024-01-01 `
  --validity-status unknown `
  --compile `
  --no-auto-commit --no-auto-sync
```

Disallowed domains or redirects outside `config/source_allowlist.yaml` are rejected and recorded as failed jobs in `data/manifests/imports.json`.

---

## 5. Manual Local File & Batch Directory Import

Supported formats: `.pdf` (including scanned PDFs via RapidOCR), `.docx`, `.md`/`.markdown`, and `.txt`. Note that the current default `OKW_AUTO_COMMIT=true` / `OKW_AUTO_SYNC=true` attempts to commit and sync after import; add `--no-auto-commit --no-auto-sync` when staging multiple local files prior to one clean commit.

### Single File Import (CLI)

```powershell
$env:PYTHONPATH = "src"
python -m backend.cli import-file "C:\path\to\regulation.pdf" `
  --title "文档标题" `
  --issuing-authority "发布机关" `
  --official-url "https://www.shaanxi.gov.cn/..." `
  --publication-date 2025-01-01 `
  --effective-from 2025-02-01 `
  --validity-status effective `
  --jurisdiction shaanxi `
  --document-type procedure_guidance `
  --rationale "手工导入官方办事指南" `
  --compile `
  --no-auto-commit --no-auto-sync
```

Optional flags include `--effective-to YYYY-MM-DD`, `--force`, `--auto-commit/--no-auto-commit`, and `--auto-sync/--no-auto-sync`. Inverted or equal validity date ranges (`effective_from >= effective_to`) are rejected before persisting without poisoning subsequent imports, and a historical bad-date record can be repaired by re-uploading the same file (same SHA-256) with corrected dates.

### Batch Directory Import (CLI)

```powershell
$env:PYTHONPATH = "src"
python -m backend.cli import-dir "C:\path\to\sources_dir" `
  --recursive `
  --title-from-stem `
  --compile `
  --no-auto-commit --no-auto-sync
```

### Web UI Upload

Open the **Local File Import** tab (`POST /api/import/upload`), choose a supported file, enter provenance metadata (set `validity_status` to `unknown` if validity has not been independently verified), and submit.

### Inspect & Retry Failed Imports

```powershell
$env:PYTHONPATH = "src"
python -m backend.cli imports --limit 50
python -m backend.cli import-retry <job_id> --compile --no-auto-commit --no-auto-sync
# Or retry up to N failed jobs (omit job_id):
python -m backend.cli import-retry --limit 20 --compile --no-auto-commit --no-auto-sync
```

Duplicate files (identical SHA-256) are recorded as `duplicate` rather than creating duplicate `Source` entries.

---

## 6. Wiki Compilation & Validation

```powershell
$env:PYTHONPATH = "src"
python -m backend.cli compile
# Force full recompile when needed:
python -m backend.cli compile --force

python -m backend.cli validate
```

- `compile` generates source pages in `data/wiki/sources/` (and cross-source concept/procedure pages once entity definitions exist in `data/catalog/entities.yaml`), preserving human-authored edits on unrelated pages, and writes `data/manifests/compile_summary.json` and `compile_summary.md`.
- `validate` checks frontmatter, ontology schema (`0.1.0`), required fields, and Wikilinks across compiled pages. Verified against the current working tree: `{"ok": true, "page_count": 86, "issues": []}`.

---

## 7. Git Commit Rules (Critical Before `sync` / `rebuild`)

Current repository state (`2026-12-17`):
- Local branch is `master` (initial commit `f3ffb4d`), with **no remote configured**.
- Application code and `data/` are currently uncommitted in the working tree.
- Derived projections (`sync` and `rebuild`) **only build from Git revisions merged into the main branch** (`master` auto-detected when `OKW_GIT_MAIN_BRANCH` is empty). Uncommitted `data/` files are NOT picked up by `rebuild`/`sync`.

### What to Commit vs. What NOT to Commit

| Commit to the merged revision (SSOT & snapshots) | Never commit (runtime state / derived / secrets) |
| --- | --- |
| `data/sources/` (`original.*`, `extracted.txt`, `chunks.json`, `provisions.json`, `meta.json`) | `.env`, `.env.local`, `.env.*.local` |
| `data/manifests/imports.json`, `import_manifest.md`, `compile_summary.json`, `compile_summary.md` | **`data/manifests/.imports.lock`** *(not currently in `.gitignore`!)* |
| `data/wiki/` (source/concept/procedure Markdown pages) | **`data/sync/`** including `pending_artifacts.json` *(not currently in `.gitignore`!)* |
| `data/catalog/` (once populated, e.g. `entities.yaml`) | `data/indexes/`, `data/tmp/`, `frontend/dist/`, `frontend/node_modules/`, `*.log` |

> **Safety warning:** Do **not** run `git add -A` or `git add data/` blindly while `data/manifests/.imports.lock` and `data/sync/` exist, because `.gitignore` currently does not ignore those two runtime paths. Stage explicitly:

```powershell
git add data/sources data/wiki data/manifests/imports.json data/manifests/import_manifest.md data/manifests/compile_summary.json data/manifests/compile_summary.md
# Add data/catalog once created:
# git add data/catalog
git status --short
git commit -m "Add verified source snapshots and compiled Wiki pages"
```

---

## 8. Merged-Revision Sync, `post-merge` Hook & Full Rebuild

### Incremental Sync from a Merged Revision

```powershell
$env:PYTHONPATH = "src"
python -m backend.cli sync --revision HEAD
# Specify an explicit branch or revision if needed:
python -m backend.cli sync --revision <merged-sha> --main-branch master
```

- Builds both LadybugDB (`real-ladybug`) and LanceDB projections into a new versioned directory under `data/indexes/versions/`.
- Verifies source snapshot integrity before publication (checking original file SHA-256, `source_id`, `chunk_count`, text/offsets, `provision_number`, `location.provision_number`, and `location.paragraph`/`paragraph_end` against `extracted.txt` / `provisions.json`); mismatched or tampered snapshots abort publication with `ProjectionFailure`.
- Persists sync state and atomically updates the active index pointer **only after both projections and state persistence succeed**. If state persistence fails, the new index is not published and any previous active index remains untouched.
- Also callable from CI/CD merge pipelines or via the web UI (`POST /api/sync/run` with `{ "revision": "<merged-sha>" }`).

### Full Rebuild from Scratch

```powershell
$env:PYTHONPATH = "src"
python -m backend.cli rebuild --revision HEAD
# Equivalent flag on sync:
python -m backend.cli sync --revision HEAD --rebuild
```

Use `rebuild` after deleting corrupted `data/indexes/`, changing embedding provider/model (for example switching from `local_hash` to `openai_compatible`), or bumping ontology/chunking schema.

### Install Git `post-merge` Hook

```powershell
$env:PYTHONPATH = "src"
python -m backend.cli hook-install --hook post-merge
# Supported hooks: post-merge, post-rewrite; pass --force to overwrite an existing hook
```

This writes `.git/hooks/post-merge` running:

```sh
#!/bin/sh
# Installed by OKW backend.cli hook-install
set -e
PYTHONPATH=src "<python_executable>" -m backend.cli sync --revision HEAD
```

> **Windows caveat:** Git for Windows executes `.git/hooks/post-merge` via its bundled `sh` (`hook-install` normalizes the Python path with forward slashes). If running in an environment without POSIX `sh`, invoke `python -m backend.cli sync --revision HEAD` directly after merge.

---

## 9. Failure Recovery (Atomic Rollback & Retry)

If graph/vector projection building, pre-publication snapshot integrity validation, or final sync-state persistence fails during `sync` or `rebuild`:

1. **Active index preserved (no partial switch):** If a prior complete index existed, it remains active for queries (`active_index` is not switched to the failed build). On a first-time publish failure with no prior index, no active index file is created (`active_index: {}`). `backend.cli status` and the UI status bar report `sync.status: "failed"` with `can_retry: true`.
2. **Inspect failure:**
   ```powershell
   $env:PYTHONPATH = "src"
   python -m backend.cli status
   ```
   Check `sync.target_revision` (or `last_failed_target_revision`), `sync.started_at` / `finished_at`, and `sync.error_summary`.
3. **Resolve root cause:** Fix frontmatter/Wikilink errors (`python -m backend.cli validate`), missing/misconfigured embedding endpoint, disk/lock issues, or uncommitted `data/` files.
4. **Retry publication:** Re-run `python -m backend.cli sync --revision <target-rev>` (or click **Retry Failed Sync** / call `POST /api/sync/retry`).
5. **Clean rebuild recovery:** If derived files under `data/indexes/` are corrupted, remove `data/indexes/` and run `python -m backend.cli rebuild --revision HEAD` against the committed merged revision:
   ```powershell
   Remove-Item -Recurse -Force data/indexes
   $env:PYTHONPATH = "src"
   python -m backend.cli rebuild --revision HEAD
   ```

---

## 10. QA CLI & Comparative Evaluation (Human Review Gate)

`qa.cli` defaults to `backend.backend:LocalBackend` built from `.env` / `OKW_*` settings (override with `--backend-factory module:callable` or `QA_BACKEND_FACTORY`).

### Single-Question CLI Query

```powershell
$env:PYTHONPATH = "src"
# Wiki-as-SSOT (default):
python -m qa.cli answer --question "<question>" --approach wiki
# Historical date & fictional case flags:
python -m qa.cli answer --question "<scenario>" --approach wiki --date 2024-06-01 --case
# Vector RAG baseline:
python -m qa.cli answer --question "<question>" --approach vector --top-k 8 --output data/tmp/answer.json
```

### Evaluation Dataset Validation & Comparison Run

1. Validate draft or approved datasets (JSON or CSV):
   ```powershell
   $env:PYTHONPATH = "src"
   python -m qa.cli eval validate --dataset evaluation/questions.draft.json
   python -m qa.cli eval validate --dataset evaluation/questions.draft.csv
   ```
2. **Human review gate (mandatory):** Draft questions in `evaluation/questions.draft.json` / `.csv` (`40` placeholder drafts, all `review_status: "pending"`, `0` approved, `0` with `expected_evidence`) are automatically excluded from official runs by `src/qa/eval_data.py`. Before running official comparisons, a human reviewer must verify and populate `expected_answer`, non-empty `expected_evidence` (referencing real corpus sources/articles/excerpts), `reviewer`, and `reviewed_at`, and set `review_status: "approved"`.
3. Run comparative evaluation on an approved dataset (requires configured real LLM/embedding endpoints and a published index; automated unit/integration tests only use offline doubles such as `FakeLLM`, `HashingEmbedder`, and `local_hash`):
   ```powershell
   $env:PYTHONPATH = "src"
   python -m qa.cli eval run `
     --dataset evaluation/questions.approved.json `
     --output out/eval `
     --approaches wiki_ssot,vector_rag `
     --today 2026-12-17
   ```
   Add `--judge` to enable configured LLM judging for factual correctness (see [`docs/EVALUATION_FORMAT.md`](EVALUATION_FORMAT.md)). Outputs written to `out/eval/`: `evaluation_report.json`, `run_config.json`, and `per_question_results.csv`.
