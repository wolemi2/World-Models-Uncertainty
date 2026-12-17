#!/bin/bash
# Camera-ready sensitivity and robustness runs for the HRE planner (ISNN 2027 reviewers).
# Two lanes run side by side; each configuration resumes per cell if interrupted.
# Usage: bash run_mac_sens.sh            (about 7 hours on an M3 Pro; keep the Mac plugged in)
set -uo pipefail
KEEPAWAKE="$(command -v caffeinate >/dev/null 2>&1 && echo "caffeinate -i" || true)"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="${PROJECT_ROOT:?Set PROJECT_ROOT to the folder that holds the wider project simulator and data}"
OUT="$HERE/../results/mac_runs/sens"
BUNDLE="$HERE/../results/hre_bundle.pt"
PY="$HOME/.venvs/hre-peat/bin/python"
THREADS="${THREADS:-5}"
EXTRA="E416000_N374000 E396000_N360000 E399000_N407000 E413000_N374000 E402000_N370000 E430000_N368000 \
E409000_N396000 E428000_N393000 E426000_N368000 E423000_N381000 E419000_N372000 E414000_N373000"
mkdir -p "$OUT"
"$PY" -c "import torch, numpy, pandas; print('torch', torch.__version__, 'numpy', numpy.__version__)" | tee "$OUT/00_environment.txt"

run() {  # run <name> [options...]
  local name="$1"; shift
  if [ -f "$OUT/$name/04_report.json" ]; then echo "[skip] $name"; return 0; fi
  echo "[start $(date +%H:%M)] $name"
  $KEEPAWAKE "$PY" -I "$HERE/hre_planner_sens.py" --project-root "$ROOT" --bundle "$BUNDLE" --out "$OUT/$name" \
    --threads "$THREADS" --sequence-batch 49 --hre-device cpu "$@" > "$OUT/$name.log" 2>&1 \
    && echo "[done  $(date +%H:%M)] $name" || echo "[FAILED $(date +%H:%M)] $name (see $OUT/$name.log)"
}

laneA() {
  run base
  run panel1 --panel 1
  run panel2 --panel 2
  run p512 --particles 512
  run kappa10 --state-kappa 1.0
}
laneB() {
  run sd015 --efficacy-sd 0.15 --beliefs full_known full_unc mean_unc
  run sd045 --efficacy-sd 0.45 --beliefs full_known full_unc mean_unc
  run kappa05 --state-kappa 0.5
  run cells12 --cells $EXTRA
}
laneA > "$OUT/laneA.log" 2>&1 &
laneB > "$OUT/laneB.log" 2>&1 &
wait
cat "$OUT/laneA.log" "$OUT/laneB.log"
echo "ALL DONE. Results in $OUT"
