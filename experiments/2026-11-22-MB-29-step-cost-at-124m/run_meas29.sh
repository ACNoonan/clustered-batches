#!/usr/bin/env bash
# MB-29 pre-lock measurement on athena (job mb-athena-mb29meas): same-article gradient correlation in the pilot's
# 124M checkpoints (B = 64, lr 3e-4, steps 1,500 and 6,000), m = 8 and 16, held-out and trained articles.
#   R=<runs dir> bash run_meas29.sh        SMOKE=1: 6 clusters on the step-1,500 checkpoint
set -euo pipefail
X=$(cd "$(dirname "$0")" && pwd)
R=${R:?set R to the runs dir}
CK=${CK:-$HOME/gpu-jobs/mb-athena-mb29pilot/ckpts/s64_lr3}
SMOKE=${SMOKE:-0}
mkdir -p "$R"
cd "$X/../.."
python "$X/measure29.py" --selftest
for s in 1500 6000; do test -s "$CK/ckpt_$s.pt" || { echo "MB29M-FAIL missing $CK/ckpt_$s.pt"; exit 1; }; done
if [ "$SMOKE" = 1 ]; then
  python "$X/measure29.py" --ckpt "$CK/ckpt_1500.pt" --size 124m --out "$R/meas_1500" --smoke
else
  for s in 1500 6000; do
    test -s "$R/meas_$s/result.json" || python "$X/measure29.py" --ckpt "$CK/ckpt_$s.pt" --size 124m --out "$R/meas_$s"
  done
fi
echo "MB29M-ALL-DONE"
