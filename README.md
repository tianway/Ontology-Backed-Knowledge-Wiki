<img src="assets/icon.svg" width="64" height="64" alt="">

# Ontology-Backed Knowledge Wiki (POC)

A local-first proof of concept validating a **Git-hosted structured Markdown Wiki as the sole source of truth (SSOT)** backed by derived graph (LadybugDB / `real-ladybug`) and vector (LanceDB) projections for cross-document legal and administrative procedure Q&A over national PRC and Shaanxi provincial public sources, compared against a lightweight chunked Vector RAG baseline.

## Repository Layout & Current Status (2026-12-17)

| Path | Description | Current Status |
| --- | --- | --- |
| `src/backend/` & `config/` | FastAPI HTTP server (`api.py`), CLI (`backend.cli`), `OKW_*` settings, 8-type Pydantic ontology, Wiki validator/compiler, 30-domain official allowlist (`config/source_allowlist.yaml`), source downloader/store, PDF/DOCX/MD/TXT + RapidOCR parser, LadybugDB + LanceDB projections, and Git merge-triggered atomic sync. | Implemented in working tree (uncommitted). Pre-publication source snapshot checks (`provision_number` / `location.provision_number` / `paragraph`), inverted/equal effective-date rejection & bad-record repair, and sync-state/active-index publication consistency are in place. Verified: `pytest tests/backend` = `117 passed, 30 warnings`; `validate` = `ok: true, page_count: 86, issues: []`. |
| `src/qa/` & `tests/qa/` | Configurable OpenAI-compatible LLM/embedding clients, Wiki-as-SSOT QA & Vector RAG baseline, validity/conflict handling, API payload adapter, CLI (`python -m qa.cli`), human-review-gated evaluation loader, and deterministic/judge scoring. | Implemented in working tree (uncommitted). Includes query anchor tuple-unpacking & regulation identity isolation fixes, mixed-answer unsupported-claim summary scrubbing, and evaluator antonym-excerpt / location matching fixes. Verified with offline doubles (`FakeLLM` / `HashingEmbedder`): `pytest tests/qa` = `156 passed, 10 warnings` (full pytest: `273 passed, 36 warnings`). |
| `frontend/` | Local web UI (React 19 + TypeScript + Vite 6) for Q&A with claim-level evidence, index/revision display, local file upload with parse/index diagnostics, and Git sync status/retry. | Implemented in working tree (uncommitted). Verified: `npm --prefix frontend test` = `28 passed` (`api.test.ts` 17, `App.test.tsx` 11); `typecheck` and `build` pass. |
| `data/` | Uncommitted local corpus & compiled Wiki snapshot (`86` official sources: `42` national / `44` shaanxi; `80` DOCX / `6` PDF; `4,618` chunks; `4,063` provisions; `86` Wiki source pages). No `data/catalog/` or published `data/indexes/` yet. | Working-tree snapshot only (`imports.json` updated `2026-12-17T11:12:39Z`); **must be committed to a merged revision before `sync`/`rebuild`.** |
| `evaluation/` | Corpus manifest template and `40` unreviewed placeholder draft evaluation questions (`30` cross-document; `10` `cross_document`, `8` `multi_hop`, `8` `fictional_case`, `6` `version_comparison`, `4` `provision_lookup`, `4` `concept`) in JSON & CSV. | All `40` drafts are `review_status: "pending"` with `0` approved and `0` populated `expected_evidence`; formal evaluation has not been run. |
| `docs/` | `API_CONTRACT.md`, `LOCAL_OPERATIONS.md`, `POC_REPORT.md`, `EVALUATION_FORMAT.md`, and `POC_CODING_AGENT_BRIEF.md`. | Updated to reflect current verified test results, corpus snapshot, and remaining boundaries. |

> **Workspace baseline & verification boundaries:** Local Git currently has only branch `master` at commit `f3ffb4d` with **no configured remote**; application code and `data/` are uncommitted, and **no active index is published in the main workspace**. Automated tests run against offline doubles (`FakeLLM`, `HashingEmbedder`, `local_hash`, in-memory backends) rather than a live generative LLM or semantic embedding model; formal human-reviewed evaluation has **not** been executed, and real legal Q&A quality is **not** yet verified.

---

## Quick Start (Windows PowerShell)

### 1. Install Dependencies & Configure Environment

Requires Python 3.12+ (verified: `3.12.5`), Node.js 20+, and Git.

```powershell
python -m pip install -r requirements.txt
Copy-Item .env.example .env
$env:PYTHONPATH = "src"
```

Edit `.env` to set your OpenAI-compatible LLM and embedding endpoints (`OKW_LLM_*` / `QA_LLM_*`, `OKW_EMBEDDING_*` / `QA_EMBED_*`). **Never commit `.env` or real API keys.**

Verify dependencies and workspace state:

```powershell
python -m backend.cli doctor
python -m backend.cli status
```

### 2. Run the FastAPI Backend Server

```powershell
$env:PYTHONPATH = "src"
python -m backend.cli serve --host 127.0.0.1 --port 8000
```

If `frontend/dist/` has been built, FastAPI serves the static UI at `http://127.0.0.1:8000` alongside `/api/*` and `/health`.

### 3. Run or Build the Local Web UI

For development with hot reload (proxies `/api/*` and `/health` to `VITE_API_PROXY_TARGET`, default `http://127.0.0.1:8000`):

```powershell
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173`. To build and verify the frontend:

```powershell
cd frontend
npm run typecheck
npm test
npm run build
```

---

## Core CLI Workflows (`$env:PYTHONPATH = "src"`)

Full step-by-step instructions, Git commit rules, and recovery procedures are in [`docs/LOCAL_OPERATIONS.md`](docs/LOCAL_OPERATIONS.md).

| Workflow | Verified CLI Command |
| --- | --- |
| Environment & config check | `python -m backend.cli doctor` |
| Active index & sync status | `python -m backend.cli status` |
| Validate Wiki pages | `python -m backend.cli validate` |
| Allowlisted LLM discovery | `python -m backend.cli discover --topic "<topic>" --max-candidates 8 --output data/tmp/candidates.json` |
| Download allowlisted URLs / candidates | `python -m backend.cli download --candidates data/tmp/candidates.json --compile --no-auto-commit --no-auto-sync` |
| Local single-file import | `python -m backend.cli import-file <path> --jurisdiction shaanxi --compile --no-auto-commit --no-auto-sync` |
| Local directory batch import | `python -m backend.cli import-dir <directory> --recursive --title-from-stem --compile --no-auto-commit --no-auto-sync` |
| List / retry imports | `python -m backend.cli imports --limit 50` / `python -m backend.cli import-retry [job_id]` |
| Compile Wiki pages | `python -m backend.cli compile` (add `--force` to force full compile) |
| Full projection rebuild (merged rev) | `python -m backend.cli rebuild --revision HEAD` |
| Incremental sync (merged rev) | `python -m backend.cli sync --revision HEAD` (add `--rebuild` to force full rebuild) |
| Install Git merge hook | `python -m backend.cli hook-install --hook post-merge` |
| Single-question QA CLI | `python -m qa.cli answer --question "<question>" --approach wiki` (or `vector`, optional `--date YYYY-MM-DD`, `--case`) |
| Validate evaluation dataset | `python -m qa.cli eval validate --dataset evaluation/questions.draft.json` |
| Run evaluation (approved only) | `python -m qa.cli eval run --dataset <approved.json> --output out/eval` |

### Important Git Rules Before `sync` / `rebuild`

1. `sync` and `rebuild` build derived projections **only from revisions merged into the main branch** (`master` auto-detected when `OKW_GIT_MAIN_BRANCH` is empty). Commit source originals, `extracted.txt`, `chunks.json`, `provisions.json`, `meta.json`, manifests, `data/wiki/`, and `data/catalog/` (if present) into a merged revision before running `rebuild` or `sync`.
2. **Do not commit** runtime/secret files: `.env`, `data/indexes/`, `data/tmp/`, **`data/manifests/.imports.lock`**, or **`data/sync/`** (note: `.imports.lock` and `data/sync/` are not currently covered by `.gitignore`, so stage paths explicitly instead of running `git add -A` or `git add data/`).
3. `data/indexes/` holds disposable derived projections; if a sync fails, the previous complete index stays active and can be retried via `POST /api/sync/retry` or re-running `python -m backend.cli sync --revision <rev>`.

### Evaluation & Human Review Gate

- Unreviewed draft questions live in `evaluation/questions.draft.json` and `evaluation/questions.draft.csv` (`40` drafts, `30` cross-document; categories: `10` `cross_document`, `8` `multi_hop`, `8` `fictional_case`, `6` `version_comparison`, `4` `provision_lookup`, `4` `concept`; all `review_status: "pending"` with empty `expected_evidence`).
- `src/qa/eval_data.py` automatically excludes `pending` and `rejected` entries from official `qa.cli eval run` executions. Human reviewers must validate `expected_answer`, populate `expected_evidence`, and set `review_status: "approved"`, `reviewer`, and `reviewed_at` before running formal comparisons.

---

## Documentation Index

- [`docs/POC_CODING_AGENT_BRIEF.md`](docs/POC_CODING_AGENT_BRIEF.md) — Implementation brief and acceptance criteria
- [`docs/LOCAL_OPERATIONS.md`](docs/LOCAL_OPERATIONS.md) — Reproducible Windows PowerShell runbook for setup, import, compile, Git sync, rebuild, recovery, and evaluation
- [`docs/POC_REPORT.md`](docs/POC_REPORT.md) — Factual POC report (corpus snapshot, comparison design, verified checks, known defects & gaps)
- [`docs/API_CONTRACT.md`](docs/API_CONTRACT.md) — Frontend–Backend FastAPI HTTP JSON contract
- [`docs/EVALUATION_FORMAT.md`](docs/EVALUATION_FORMAT.md) — Evaluation dataset schema and `qa.cli` reference
- [`evaluation/README.md`](evaluation/README.md) — Evaluation template guide (note: kept untouched in this doc-only pass; see `docs/POC_REPORT.md` for the latest 86-source snapshot)
