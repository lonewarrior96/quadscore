#!/bin/bash
# Local benchmark used for the README tables: 50 FUNSD test pages x 4 variants per engine.
# Usage: scripts/benchmark.sh [engine ...]   (default: every engine below)
# Most engines run from .venv. PaddleOCR pins its own numpy/OpenCV builds, so it runs from
# .venv-paddle (override with VENV=... / PADDLE_VENV=...). Output: docs/results/<engine>-funsd.json
set -o pipefail
cd "$(dirname "$0")/.."
ENGINES=("$@")
[ ${#ENGINES[@]} -eq 0 ] && ENGINES=(tesseract rapidocr doctr doctr-poly easyocr paddleocr)

venv_for() {
  case $1 in
    paddleocr) echo "${PADDLE_VENV:-.venv-paddle}/bin" ;;
    *) echo "${VENV:-.venv}/bin" ;;
  esac
}

for e in "${ENGINES[@]}"; do
  D=$(venv_for "$e")
  echo "== $e engine test $(date '+%T')"
  "$D/pytest" -q -m engine "tests/test_engines.py::test_real_engine_reads_a_synthetic_page[$e]" \
    2>&1 | tail -3
  echo "== $e FUNSD $(date '+%T')"
  "$D/quadscore" run --engine "$e" --dataset funsd --limit 50 --perturb rotate+3 rotate-3 shear+3 \
    --out "docs/results/$e-funsd.json" --quiet 2>&1 | tail -12
done
echo "== done $(date '+%T')"
