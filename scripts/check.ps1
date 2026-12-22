$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$python = Join-Path $PWD '.venv/Scripts/python.exe'
if (-not (Test-Path $python)) { $python = 'python' }
$env:PYTHONPATH = (Join-Path $PWD 'src')
& $python -m pytest -q --timeout=300 -p no:cacheprovider
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
npm --prefix frontend run typecheck
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
npm --prefix frontend test
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
npm --prefix frontend run build
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
