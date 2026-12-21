#!/usr/bin/env bash
# 判断“本次改动是否达标”的唯一闸门。
# 由 Stop 钩子（.claude/hooks/on-stop.sh）和 CI
# （.github/workflows/ci.yml）调用。在全新克隆且无任何服务运行时也能工作：
# 测试套件会自行启动进程内应用和临时 Git 仓库。
# 仅当所有步骤都通过时以 0 退出。
set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

PY=python3
if ! python3 -c '' >/dev/null 2>&1; then
  PY=python
fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1

if ! "$PY" -c 'import fastapi, pytest, real_ladybug, lancedb, fitz, docx' >/dev/null 2>&1; then
  echo "check.sh：缺少后端依赖。请运行：$PY -m pip install -r requirements.txt" >&2
  exit 1
fi
if [ ! -d frontend/node_modules ]; then
  echo "check.sh：缺少前端依赖。请运行：npm ci --prefix frontend" >&2
  exit 1
fi

failed=0
step() {
  echo "==> $*"
  "$@"
  local rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "失败（退出码 $rc）：$*" >&2
    failed=1
  fi
}

step npm --prefix frontend run typecheck
step npm --prefix frontend test
step npm --prefix frontend run build
step "$PY" -m backend.cli validate
step "$PY" -m pytest tests/backend tests/qa -q --tb=short --timeout=300 --disable-warnings -p no:cacheprovider

exit "$failed"
