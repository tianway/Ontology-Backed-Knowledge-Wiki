# Evaluation Data Format and QA Commands

This reference documents the QA/evaluation format implemented in `src/qa/`
(work packages 7, 10, 11). It is a technical format reference, not the POC
narrative report.

## Dataset files

`qa.eval_data.load_questions` accepts JSON or CSV.

JSON can be a list of question objects or `{"questions": [...]}`. CSV uses the
same field names as columns; list/object columns (`expected_evidence`,
`scenario_facts`, `expected_sections`, `metadata`) are JSON-encoded strings.

Question fields:

| Field | Required | Notes |
| --- | --- | --- |
| `id` | yes | Unique question id. |
| `question` | yes | Non-blank question text. |
| `category` | yes | `provision_lookup`, `version_comparison`, `multi_hop`, `cross_document`, `fictional_case`, or `concept`. |
| `expected_answer` | yes | Reviewed reference answer text. |
| `expected_evidence` | for approved | List of `{source_id, regulation_name, provision_number, official_url, location, excerpt}`. |
| `expected_cross_document_count` | optional | Auto-derived from distinct expected sources for cross-document questions. |
| `expected_uncertainty` | optional | Comma-separated flags: `conflict`, `unknown_validity`, `insufficient_evidence`, `historical`, `none`. |
| `query_date` | optional | `YYYY-MM-DD` historical query date. |
| `is_cross_document` | optional | Boolean. |
| `review_status` | yes | `pending`, `approved`, or `rejected`. Only `approved` questions run. |
| `reviewer`, `reviewed_at` | for approved | Required for `approved` questions. |
| `notes` | optional | Human review notes. |
| `scenario_facts` | case questions | List of unverified scenario facts. |
| `expected_sections` | optional | Case analysis sections expected (defaults to all six). |
| `metadata` | optional | Free-form object. |

Approved questions must include `expected_evidence`, `reviewer`, and
`reviewed_at`. `pending` and `rejected` questions are excluded from official
runs and reported in the run output. No approved questions are generated or
seeded by the QA package.

## Commands

Set `QA_BACKEND_FACTORY` (or `--backend-factory`) to a `module:callable` that
returns the shared ontology/source/index backend. When omitted, `qa.cli`
defaults to `backend.backend:LocalBackend` constructed from `.env` / `OKW_*`
settings. Model settings use `QA_LLM_BASE_URL`, `QA_LLM_API_KEY`, `QA_LLM_MODEL`
(shared `OKW_LLM_*` names are also accepted). Embedding settings use
`QA_EMBED_BASE_URL`, `QA_EMBED_API_KEY`, `QA_EMBED_MODEL` (or `OKW_EMBEDDING_*`).

Windows PowerShell (`$env:PYTHONPATH = "src"`):

```powershell
$env:PYTHONPATH = "src"
python -m qa.cli eval validate --dataset evaluation/questions.draft.json
python -m qa.cli eval validate --dataset evaluation/questions.draft.csv
python -m qa.cli answer --question "..." --approach wiki --date 2020-06-01
python -m qa.cli eval run --dataset path/to/questions.approved.json --output out/eval --approaches wiki_ssot,vector_rag
```

Optional flags: `answer` supports `--approach {wiki,vector}`, `--date YYYY-MM-DD`,
`--case`, `--top-k`, and `--output`; `eval run` supports `--approaches`,
`--judge`, and `--today YYYY-MM-DD`.

`eval run` writes:

- `evaluation_report.json` — configuration, corpus/index revision, dataset
  review selection, per-question outputs/scores/errors/runtime, approach
  summaries, failure cases.
- `run_config.json` — recorded model, prompts, chunking/retrieval parameters,
  scoring mode, index metadata, corpus revision.
- `per_question_results.csv` — one row per question/approach with dimension
  scores, error category/reason, runtime, and review metadata.

## Scoring and error categories

Dimension scores are 0..1:

- `factual_correctness` (deterministic lexical overlap or configured judge)
- `cross_document_coverage`
- `evidence_support`
- `citation_location`
- `uncertainty_handling`
- `procedure_coverage` and `scenario_fit` (fictional case questions only)

Error categories: `none`, `missing_source_material`, `retrieval_miss`,
`version_error`, `citation_error`, `uncertainty_error`, `reasoning_error`,
`model_error`, `scoring_error`, `runtime_error`.
