"""后端测试套件的 Pytest 夹具（fixture）。

辅助函数位于 :mod:`okw_backend_test_helpers`（一个命名唯一的模块），
这样同时收集 ``tests/backend`` 与 ``tests/qa`` 时，QA 的 ``conftest.py``
不会遮蔽后端测试辅助模块的导入。下方的夹具保留在 ``conftest.py`` 中，
以便 pytest 自动发现它们。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from okw_backend_test_helpers import (  # noqa: F401  （为兼容性重新导出）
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
