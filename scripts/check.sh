#!/usr/bin/env bash
# The one gate for "is this change good enough".
# Run by the Stop hook (.claude/hooks/on-stop.sh) and by CI
# (.github/workflows/ci.yml). Works from a fresh clone with nothing running:
# the test suites start their own in-process app and temporary git repos.
# Exits 0 only if every step passes.
set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

PY=python3
if ! python3 -c '' >/dev/null 2>&1; then
  PY=python
fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1

if ! "$PY" -c 'import fastapi, pytest, real_ladybug, lancedb, fitz, docx' >/dev/null 2>&1; then
  echo "check.sh: backend dependencies missing. Run: $PY -m pip install -r requirements.txt" >&2
  exit 1
fi
if [ ! -d frontend/node_modules ]; then
  echo "check.sh: frontend dependencies missing. Run: npm ci --prefix frontend" >&2
  exit 1
fi

failed=0
step() {
  echo "==> $*"
  "$@"
  local rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "FAILED (exit $rc): $*" >&2
    failed=1
  fi
}

step npm --prefix frontend run typecheck
step npm --prefix frontend test
step npm --prefix frontend run build
step "$PY" -m backend.cli validate
step "$PY" -m pytest tests/backend tests/qa -q --tb=short --timeout=300 --disable-warnings -p no:cacheprovider

exit "$failed"
