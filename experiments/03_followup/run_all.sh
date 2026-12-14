#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUTF8=1
export PYTHONUNBUFFERED=1
python followup/run.py run --stage thinking
python followup/run.py run --stage router
python followup/run.py report
python - <<'PY'
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
base=Path("followup/output")
with ZipFile("followup-results.zip","w",compression=ZIP_DEFLATED) as archive:
    for path in sorted(base.rglob("*")):
        if path.is_file() and path.suffix in {".csv",".json",".jsonl"}:
            archive.write(path)
print("Saved",Path("followup-results.zip").resolve())
PY
