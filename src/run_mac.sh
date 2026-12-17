#!/bin/bash
# Run the HRE planner test, the 18-month evaluation and the CPU/Apple-GPU benchmark on this Mac.
# Usage: bash run_mac.sh            (from any directory; takes about 1 to 2 hours, resumes if interrupted)
# The Python environment lives in ~/.venvs/hre-peat, outside Google Drive.
set -euo pipefail
KEEPAWAKE="$(command -v caffeinate >/dev/null 2>&1 && echo "caffeinate -i" || true)"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="${PROJECT_ROOT:?Set PROJECT_ROOT to the folder that holds the wider project simulator and data}"
OUT="$HERE/../results/mac_runs"
BUNDLE="$HERE/../results/hre_bundle.pt"
VENV="$HOME/.venvs/hre-peat"
THREADS="${THREADS:-8}"
mkdir -p "$OUT"

if [ ! -x "$VENV/bin/python" ]; then
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install --upgrade pip
  "$VENV/bin/pip" install numpy pandas pyarrow scipy scikit-learn joblib threadpoolctl matplotlib torch gpytorch
fi
PY="$VENV/bin/python"
"$PY" -c "import torch, gpytorch, pandas, sklearn; print('torch', torch.__version__, 'mps', torch.backends.mps.is_available())" | tee "$OUT/00_environment.txt"

echo "[1/3] benchmark (CPU and Apple GPU)"
$KEEPAWAKE "$PY" -I "$HERE/hre_bench.py" "$BUNDLE" "$OUT/01_bench.json" 2>&1 | tee "$OUT/01_bench.log"

echo "[2/3] 18-month recursive evaluation (CPU)"
$KEEPAWAKE "$PY" -I "$HERE/hre_h18_eval.py" \
  "$ROOT/data/processed/final-data-spine/master_panel_2018_01_to_2025_12.parquet" "$BUNDLE" \
  "$ROOT/outputs/gp_horizon_buffer_qualification_20260811/_internal_h18_metrics.csv" "$OUT/h18" \
  --particles 256 --device cpu 2>&1 | tee "$OUT/02_h18.log"

echo "[3/3] 24-decision uncertainty test in the planner (CPU, $THREADS threads)"
$KEEPAWAKE "$PY" -I "$HERE/hre_planner_q1.py" --project-root "$ROOT" --bundle "$BUNDLE" --out "$OUT/q1" \
  --threads "$THREADS" --sequence-batch 49 --hre-device cpu 2>&1 | tee "$OUT/03_q1.log"

echo "DONE. Results in $OUT"
