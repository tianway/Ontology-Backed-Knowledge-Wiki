# Evaluation Corpus & Question Set Guide

This directory contains the reviewable evaluation schemas, provenance manifest template, and unreviewed draft question bank aligned with `src/qa/eval_data.py`, `src/qa/scoring.py`, and `src/qa/evaluate.py`.

## Current Factual Status

- **Official sources acquired:** `0` (target: `50–100` national and Shaanxi provincial official sources; prefecture- and city-level sources excluded for the initial POC).
- **Evaluation question drafts:** `40` (`30` counted as cross-document by `validate_questions` — 28 with `is_cross_document: true` plus `cross_document`/`multi_hop` categories; `4` provision lookup, `4` concept, `6` version comparison, `10` cross-document synthesis, `8` multi-hop, `8` fictional case analysis).
- **Human-approved evaluation questions:** `0` (`40` pending human review).
- **Official Wiki-as-SSOT vs. Vector RAG comparison runs completed:** `0`.

No official sources, reference answers, citations, or benchmark results have been invented.

## Files in This Directory

| File | Purpose |
| --- | --- |
| `corpus_manifest.template.json` | Provenance manifest template for tracking official national and Shaanxi sources, checksums, parse/OCR status, and corpus shortfalls. |
| `questions.draft.json` | 40 unreviewed draft evaluation questions in canonical JSON format (`review_status: "pending"`). |
| `questions.draft.csv` | Identical 40 unreviewed draft evaluation questions in spreadsheet-friendly CSV format (exported directly by `src/qa/eval_data.py`). |

## Reviewable Question Schema

Both JSON (`{"schema_version": "1.0", "questions": [...]}`) and CSV (`CSV_COLUMNS` in `src/qa/eval_data.py`) use the same fields:

| Field | Required | Notes |
| --- | --- | --- |
| `id` | Yes | Unique question identifier (e.g. `eval-001`). |
| `question` | Yes | Question or fictional scenario prompt. |
| `category` | Yes | One of `provision_lookup`, `version_comparison`, `multi_hop`, `cross_document`, `fictional_case`, `concept`. |
| `expected_answer` | Yes | Reference answer. Drafts use `[UNREVIEWED DRAFT — NOT VALIDATED]` until replaced by a human reviewer. |
| `expected_evidence` | Required when `approved` | List of evidence specs (`source_id`, `regulation_name`, `provision_number`, `official_url`, `location`, `excerpt`). |
| `expected_cross_document_count` | Optional | Minimum distinct sources expected for cross-document synthesis. |
| `expected_uncertainty` | Optional | Expected flag such as `conflict`, `unknown_validity`, `insufficient_evidence`, or `historical_query`. |
| `query_date` | Optional | ISO `YYYY-MM-DD` date for historical-version evaluation. |
| `is_cross_document` | Yes | Boolean (`true` / `false`). Target >= 20 cross-document questions. |
| `review_status` | Yes | `pending` (excluded from official runs), `approved`, or `rejected`. |
| `reviewer` | Required when `approved` | Reviewer name or handle. |
| `reviewed_at` | Required when `approved` | ISO-8601 UTC timestamp of human approval. |
| `scenario_facts` | Required for `fictional_case` | Structured list of fictional scenario facts. |
| `expected_sections` | Recommended for `fictional_case` | Expected case-analysis sections (`applicable_basis`, `key_facts`, `facts_to_verify`, `procedure_requirements`, `available_courses_of_action`, `concrete_steps`). |

## Human Review Gating Rules

`src/qa/models.py` (`EvaluationQuestion`) and `src/qa/eval_data.py` enforce:

1. Setting `review_status = "approved"` fails validation unless `expected_evidence` is non-empty and both `reviewer` and `reviewed_at` are recorded.
2. `select_approved()` (`src/qa/eval_data.py`) strictly excludes all `pending` and `rejected` entries from official evaluation runs and records excluded IDs in the report.
3. Both approaches (`WikiQAEngine` and `VectorRAGEngine`) run against the exact same approved question set, raw corpus, and generation model configuration.

## Validate Dataset Locally

```bash
PYTHONPATH=src python -m qa.cli eval validate --dataset evaluation/questions.draft.json
PYTHONPATH=src python -m qa.cli eval validate --dataset evaluation/questions.draft.csv
```

See also [`docs/EVALUATION_FORMAT.md`](../docs/EVALUATION_FORMAT.md) for the full `qa.cli` command reference.

## Scoring Dimensions & Error Categories (`src/qa/scoring.py`)

- **Scored dimensions (0..1):** `factual_correctness`, `cross_document_coverage`, `evidence_support`, `citation_location`, `uncertainty_handling`, plus `procedure_coverage` and `scenario_fit` for `fictional_case` questions.
- **Error taxonomy:** distinguishes `retrieval_miss`, `missing_source_material`, `reasoning_error`, `citation_error`, and `version_error`.
- **Policy:** No preset minimum win-rate threshold is imposed; reports record prompts, chunking settings, retrieval parameters, model versions, corpus revision, runtime, and failure cases.
