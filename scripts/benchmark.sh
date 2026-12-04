#!/bin/bash
# Local benchmark used for the README table. Run under the Mac eval lock.
cd "$(dirname "$0")/.."
D=.venv/bin
echo "== engine tests $(date '+%T')"
$D/pytest -q -m engine 2>&1 | tail -15
for e in tesseract rapidocr doctr doctr-poly; do
  echo "== $e $(date '+%T')"
  $D/quadscore run --engine "$e" --dataset funsd --limit 50 --perturb rotate+3 rotate-3 shear+3 \
    --out "docs/results/$e-funsd.json" --quiet 2>&1 | tail -12
done
echo "== done $(date '+%T')"
