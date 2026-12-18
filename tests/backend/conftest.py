"""Pytest fixtures for the backend test suite.

Helper functions live in :mod:`okw_backend_test_helpers` (a uniquely named
module) so collecting ``tests/backend`` together with ``tests/qa`` cannot let
the QA ``conftest.py`` shadow backend helper imports.  Fixtures below remain in
``conftest.py`` so pytest discovers them automatically.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from okw_backend_test_helpers import (  # noqa: F401  (re-exported for compatibility)
    ROOT,
    SRC,
    Settings,
    init_git_repo,
    make_docx,
    make_pdf,
    make_scanned_pdf,
    make_settings,
    run_git,
    write_md,
    write_txt,
)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "data").mkdir()
    return ws


@pytest.fixture
def settings(workspace: Path) -> Settings:
    return make_settings(workspace)
