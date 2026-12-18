# Ontology-Backed Knowledge Wiki POC

## Implementation brief for the coding agent

Build a local-first proof of concept in this repository. The repository currently contains only a README and an icon, so create the application from scratch. Implement and test the working POC. Do not stop after producing a design proposal.

Plan for a 3–4 week validation effort. First prove the end-to-end path with a small corpus, then expand data acquisition and evaluation. Keep model, Git host, and storage integrations configurable because the team environment has not yet been specified.

## Outcome to validate

1. Answer cross-document questions over public legal and procedural material with claim-level citations to original text.
2. Update retrieval results after an edited Wiki page is merged through the Git workflow.
3. Compare Wiki-as-SSOT with a lightweight vector RAG baseline using the same documents, questions, and generation model.

## Fixed product decisions

- Run the POC locally on a development machine. Consider shared access, including Cloudflare, only when the team needs it.
- Use public sources from national and Shaanxi provincial authorities. Include laws, regulations, administrative normative documents, and official public procedure guidance. Exclude prefecture- and city-level sources in the first corpus.
- Use an LLM to discover and organize material within a configured allowlist of official sites. Download and import the selected material directly without per-document human approval. Retain a manual local-file import path.
- Support PDF, DOCX, Markdown, and TXT input. Include OCR for scanned PDFs.
- Git-hosted structured Markdown Wiki is the sole source of truth. Graph and vector indexes are derived projections that can be rebuilt.
- Review human Wiki edits through a Git pull request. Trigger indexing from the merged revision. Publish an index only after all projections succeed. Keep the previous complete index active on failure and support retry.
- Define the initial ontology with Pydantic and eight core types: Regulation, Provision, Concept, Procedure, Claim, Source, Jurisdiction, and Scenario. Names may be localized in the UI and Wiki.
- Create a source page for each input document. Generate cross-source concept and procedure pages. Keep provisions structured within their regulation source page in the initial model.
- Evaluate LadybugDB as the embedded graph projection store. If it cannot be integrated reliably in the available environment, record the reason and evaluate Neo4j. Reuse an existing vector service when available. Otherwise use LanceDB.
- Use the team's available LLM and embedding service through configuration. Never commit secrets or hard-code credentials.
- Default legal answers to the currently effective version. Support queries for a historical date. State when validity is unknown, evidence conflicts, or evidence is insufficient.
- Use fictional case scenarios with public legal sources. Case analysis includes applicable basis, key facts, facts to verify, procedure requirements, available courses of action, and concrete steps.
- Attach evidence to each answer claim or recommendation. Show regulation name, provision number, official URL, and a source excerpt or location when available.
- Target 40 evaluation questions. At least 20 should test cross-document synthesis. Cover provision lookup, version comparison, multi-hop relations, and fictional scenarios. An LLM may draft questions and reference answers. A team member must validate them before they count as evaluation data.
- Compare against ordinary chunked vector retrieval. Use the same source documents, question set, and generation model. Record prompts, chunking, retrieval settings, and model versions. Report results and errors without a preset minimum win rate.

## Execution rules

1. Inspect the repository, local environment, available model configuration, and Git setup before choosing implementation details.
2. Verify document parsing, graph storage, vector storage, and model calls on a small sample before scaling ingestion.
3. Implement in the order below. Run relevant tests at the end of each work package and fix failures before continuing.
4. Keep derived indexes rebuildable from Wiki and source snapshots. Record the source revision used to build each index.
5. Record download and parsing failures. Do not silently skip documents or fabricate legal material, citations, or reference answers.
6. Use environment configuration for credentials and service endpoints. Provide a `.env.example` without secrets.
7. Update the README with local setup, configuration, import, sync, rebuild, evaluation, and recovery instructions.
8. At completion, report implemented behavior, test commands and results, actual storage/model choices, corpus size, known gaps, and files changed.

## Work packages

### 1. Bootstrap and environment verification

- Create the application, test, and configuration structure.
- Check which model, embedding endpoint, and Git service are available. Keep integrations configurable rather than assuming a provider.
- Verify LadybugDB write/read/query and incremental update behavior in the target environment. If it is unsuitable, record the evidence and test Neo4j.
- Reuse an available vector service or verify LanceDB locally.
- Create `.env.example`, structured logging, and local startup and test commands. Avoid logging secrets.

Acceptance

- A developer can configure and start the application locally from a clean checkout.
- Missing required configuration produces a clear error.
- The graph and vector storage choices have a short recorded rationale based on an actual integration test.

### 2. Ontology schema and Wiki contract

- Define Pydantic models for the eight core types and allowed relations.
- Define stable IDs so repeat imports do not create duplicate entities.
- Define Markdown templates, YAML Frontmatter, required fields, and page locations.
- Require Claims to reference a Source and a location in the original text.
- Record ontology and Wiki revision information for each index build.
- Validate frontmatter, relationships, required fields, and Wikilinks with useful file and field errors.

Acceptance

- Valid pages parse and pass validation. Invalid pages report actionable locations.
- A graph and vector index can be regenerated from the committed Wiki and source snapshots.

### 3. Source discovery, download, and local import

- Configure an allowlist of official source sites for national and Shaanxi provincial materials.
- Use the LLM to discover and normalize candidate material within the allowlist. Ensure the downloader rejects URLs outside it.
- Download and import material directly. Record title, issuing authority, publication date, validity status, official URL, fetched time, and SHA-256 checksum where available.
- Support manual import for PDF, DOCX, Markdown, and TXT.
- Add OCR for scanned PDFs. Record OCR and parse status.
- Save source snapshots and extracted text in Git for the POC.
- Detect duplicate imports and support retry for failed downloads or parsing.
- Expose a repeatable batch import command and a clear import manifest.

Acceptance

- Reimporting identical content does not create duplicate Source records.
- Each imported item is traceable to its official URL or local filename and import time.
- Disallowed domains cannot enter the automated download path.
- Failures are visible with a reason and can be retried.

### 4. Parsing and source locations

- Parse PDF, DOCX, Markdown, and TXT into normalized text while retaining source locations such as page, heading, provision number, or paragraph.
- Preserve original files and text. Never overwrite source material with summaries.
- Give every retrieval chunk a stable source ID and location metadata.
- Make OCR-derived text traceable to the original file and page.

Acceptance

- Every retrieved chunk maps to an input source and a useful location when the format provides one.
- Parse failures are surfaced and do not silently disappear.

### 5. Wiki compiler

- Generate a source page for every imported document.
- Generate cross-source concept and procedure pages from validated entities and claims.
- Preserve source differences, validity dates, and conflicts. Do not merge conflicting claims into one unsupported statement.
- Recompile only pages affected by changed sources.
- Produce a human-readable change summary for Git review.
- Validate generated pages against the ontology schema before committing or proposing them.
- Preserve human-authored edits when unrelated sources are recompiled.

Acceptance

- A small source corpus compiles into valid pages with usable Wikilinks.
- Core claims link to the supporting source and location.
- Recompiling unchanged inputs produces no unnecessary full-wiki diff.

### 6. Graph and vector projections

- Build both projections from Wiki Markdown and source chunks.
- Project only ontology-allowed entities and relations into the graph.
- Index both compiled Wiki pages and raw source chunks in vector storage.
- Track the Wiki Git revision for each projection.
- Provide full rebuild and changed-file incremental update commands.
- Support deletion and replacement of stale projection records.

Acceptance

- A changed or deleted Wiki page updates the corresponding records.
- Deleted indexes can be rebuilt from the source of truth.
- Search hits map to Wiki pages and original source positions.

### 7. Question answering and vector baseline

Implement Wiki-as-SSOT query behavior

- Prefer compiled concept pages for concept questions.
- Use controlled graph queries for relation and multi-hop questions.
- Fall back to hybrid or vector retrieval over Wiki and source chunks for long-tail questions or graph misses.
- Use current legal versions by default and support an explicitly requested historical date.
- Show conflicts, unknown validity, and evidence gaps in the answer.
- Associate each conclusion or recommendation with supporting evidence.
- For fictional case questions, return the required case analysis sections and mark facts that need verification.

Implement a vector RAG baseline

- Chunk and retrieve the same raw source corpus using ordinary vector RAG.
- Use the same generation model and comparable answer format.
- Record prompts, chunking rules, retrieval parameters, and model versions.

Acceptance

- Answers show source links and original excerpts or locations.
- Unsupported evidence does not produce a certain legal conclusion.
- Both approaches can be run against the same question and model configuration.

### 8. Git-triggered index synchronization

- Provide one command that builds projections for an explicit Git revision.
- Make the command callable from the existing Git platform's merge pipeline or a merge hook.
- Build projections only from merged revisions for the active index.
- Switch the active index atomically only after graph and vector updates both succeed.
- Keep the previous complete index active on any failure. Expose failure state and support retry.
- Record target revision, start/end time, status, and error summary.

Acceptance

- Merging an edited Wiki claim updates the corresponding answer after a successful sync.
- Simulated graph or vector failure leaves the previous complete index available.
- A retry can publish the target revision.
- The sync can be reproduced locally and connected to the actual Git pipeline through documented configuration.

### 9. Local web interface

- Build a local web page for question entry and answer display.
- Show claim-level evidence, citations, excerpts, and source links.
- Support local file upload for the agreed formats and show import status.
- Display the answer's index version and Wiki revision.
- Display sync status and useful errors.
- Keep Wiki editing in the Git Markdown and pull request workflow.

Acceptance

- A developer can ask questions, inspect evidence, and import local files through the local interface.
- Upload, parsing, or indexing failures are visible and actionable.

### 10. Evaluation corpus and report

- Use the application pipeline to acquire a target corpus of approximately 50–100 official sources. Record any shortfall and its reason.
- Generate approximately 40 evaluation question drafts. Include at least 20 cross-document synthesis questions. Cover provision lookup, version comparison, multi-hop relations, and fictional case analysis.
- Store expected answers and evidence locations in a reviewable CSV or JSON format. Track human review status.
- Exclude unreviewed questions from official evaluation runs.
- Run the Wiki approach and vector baseline against the same approved question set.
- Score factual correctness, cross-document coverage, evidence support, citation location, and uncertainty handling. For case questions, also score procedure coverage and scenario fit.
- Report per-question outputs, dimension scores, failure cases, configuration, corpus revision, and runtime. Do not impose a minimum win-rate threshold.

Acceptance

- Approved evaluations can be rerun with recorded configuration.
- Results distinguish retrieval misses, missing source material, reasoning errors, citation errors, and version errors.
- The report includes human review data and representative failures.

### 11. Automated tests and final walkthrough

Cover at least

- Ontology validation, stable IDs, and broken Wikilinks.
- Parsing and source-location retention for supported formats.
- Allowlist enforcement, duplicate import, and retry behavior.
- Claim-to-source evidence completeness.
- Current and historical version queries.
- Conflict and insufficient-evidence answers.
- Incremental index update after Wiki changes.
- Previous-index availability during a projection failure and successful retry.
- Comparable evaluation runs for Wiki-as-SSOT and vector RAG.
- Local question answering and local-file import end to end.

## Final deliverables

- A working local POC in this repository.
- Repeatable source discovery, download, import, compilation, and indexing flows.
- Approximately 50–100 official sources with provenance metadata, or a precise report of why the target was not reached.
- An approximately 40-question manually validated evaluation set and per-question results.
- A Wiki-as-SSOT versus vector RAG comparison report.
- README instructions for setup, configuration, import, merge sync, index rebuild, evaluation, and recovery.
- Test commands and results.
- Actual model and storage choices with integration evidence.
- Known gaps and recommended next-stage decisions.
