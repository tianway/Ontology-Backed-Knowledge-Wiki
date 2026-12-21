"""Local-first backend foundation for the Ontology-Backed Knowledge Wiki POC.

Work packages 1-6 and 8 live in this package:

* :mod:`backend.config` / :mod:`backend.logging_config` -- bootstrap, env config,
  structured logging (no secrets logged).
* :mod:`backend.ontology` / :mod:`backend.wiki` -- eight-type Pydantic ontology,
  allowed relations, stable IDs, Markdown Wiki contract and validation.
* :mod:`backend.sources` / :mod:`backend.parsing` -- allowlisted discovery and
  download, local import, PDF/DOCX/MD/TXT parsing with locations and OCR.
* :mod:`backend.compiler` -- Wiki compiler (source, concept, procedure pages).
* :mod:`backend.projections` / :mod:`backend.graph_store` /
  :mod:`backend.vector_store` -- rebuildable LadybugDB graph and LanceDB vector
  projections.
* :mod:`backend.sync` -- atomic revision-based sync with failure preservation
  and retry.
* :mod:`backend.backend` -- ``LocalBackend`` implementing the shared QA
  retrieval protocol consumed by :mod:`qa.backend.SharedBackendAdapter`.
* :mod:`backend.api` -- FastAPI endpoints matching ``docs/API_CONTRACT.md``.
* :mod:`backend.cli` -- repeatable commands (``python -m backend.cli``).

HTTP contract summary (canonical shapes documented in ``docs/API_CONTRACT.md``):

* ``GET  /api/status`` -- active index + sync state + sync history + config warnings.
* ``POST /api/query`` (alias ``/api/ask``) -- Wiki-as-SSOT / vector baseline.
* ``POST /api/import/upload`` -- multipart local file upload + import.
* ``GET  /api/imports``, ``POST /api/imports/{job_id}/retry``.
* ``GET  /api/sync/status``, ``POST /api/sync/retry``, ``POST /api/sync/run``.

CLI contract summary: ``serve``, ``doctor``, ``status``, ``validate``,
``discover``, ``download``, ``import-file``, ``import-dir``, ``imports``,
``import-retry``, ``compile``, ``rebuild``, ``sync``.
"""

from __future__ import annotations

__all__ = [
    "ONTOLOGY_VERSION",
    "WIKI_SCHEMA_VERSION",
    "COMPILER_VERSION",
]

ONTOLOGY_VERSION = "0.1.0"
WIKI_SCHEMA_VERSION = "1.0"
COMPILER_VERSION = "compiler-0.1.0"
