#!/usr/bin/env bash
# MB-33 on athena (job mb-athena-mb33): retrain MB-06's 16M model (seeds 0, 1, 2) and MB-29's 124M pilot model
# (seed 0) with the original trainer and flags, saving AdamW's moments at the checkpoints the earlier cards measured,
# then read same-article gradient correlation on raw and on AdamW-scaled gradients (measure33.py).
#   R=<runs dir> bash run_mb33.sh          SMOKE=1: 40 training steps and 6 clusters per size, same code path
# A run trains one step past its last save, so the AdamW step check exists for that save too.
# Each training run and each measurement is one unit, skipped when its result.json exists. Saved models and
# optimizer states go to $R/../ckpts (on athena only; the laptop pulls $R).
set -euo pipefail
X=$(cd "$(dirname "$0")" && pwd)
R=${R:?set R to the runs dir}
SMOKE=${SMOKE:-0}
mkdir -p "$R"
R=$(cd "$R" && pwd)
CK=$R/../ckpts
mkdir -p "$CK"
ROOT=$(cd "$X/../.." && pwd)
cd "$ROOT"
python "$X/measure33.py" --selftest

unit() {   # name size seed "save steps" max_steps "extra trainer flags" eval_every
  local name=$1 size=$2 seed=$3 saves=$4 steps=$5 extra=$6 every=$7
  local o=$R/train_$name
  if [ ! -s "$o/result.json" ]; then
    rm -rf "$o"
    if [ "$SMOKE" = 1 ]; then
      (cd src && python -m mbde.train_speed --arm shuf --B 64 --lr 3e-4 --size "$size" $extra --seed "$seed" --targets 0 --smoke --save-steps 20 --save-opt --out "$o")
    else
      (cd src && python -m mbde.train_speed --arm shuf --B 64 --lr 3e-4 --size "$size" $extra --seed "$seed" --targets 0 --eval-every "$every" --max-steps "$((steps + 1))" --save-steps $saves --save-opt --out "$o")
    fi
    mkdir -p "$CK/$name" && mv "$o"/ckpt_*.pt "$o"/opt_*.pt "$CK/$name/"
  fi
  [ "$SMOKE" = 1 ] && saves=20
  for s in $saves; do
    local m=$R/meas_${name}_$s
    test -s "$m/result.json" && continue
    rm -rf "$m"
    test -s "$o/adam_check_$s.json" || { echo "MB33-FAIL no AdamW step check for $name step $s"; exit 1; }
    if [ "$SMOKE" = 1 ]; then python "$X/measure33.py" --ckpt "$CK/$name/ckpt_$s.pt" --opt "$CK/$name/opt_$s.pt" --size "$size" --out "$m" --smoke
    else python "$X/measure33.py" --ckpt "$CK/$name/ckpt_$s.pt" --opt "$CK/$name/opt_$s.pt" --size "$size" --out "$m"; fi
  done
  echo "MB33-UNIT-DONE $name"
}

for seed in 0 1 2; do
  unit 16m_s$seed 16m $seed "1500 5000" 5000 "" 50
  [ "$SMOKE" = 1 ] && break
done
unit 124m_s0 124m 0 "1500 6000" 6000 "--amp" 100
echo "MB33-ALL-DONE"
