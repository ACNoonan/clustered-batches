#!/usr/bin/env bash
# MB-37 on athena (job mb-athena-mb37): step cost of 8 articles x 8 chunks in the 16M GPT at learning rates 1e-4 and
# 1e-3, MB-06's trainer and data.
#   R=<runs dir> bash run_mb37.sh        SMOKE=1: one rate, one pilot, every arm of seed 0 for 40 steps, same commands
# Order: (0) shuffled 64, seed 0, lr 3e-4 at MB-06's targets (the replay check; a miss above 2% stops the job);
# (1) per rate, three pilots (shuffled 64, seeds 90-92, 5,000 steps) with weights and AdamW moments saved at steps
# 1,500 and 5,000, rho measured in each (measure29.py, m = 8), then the two targets = the pilots' mean loss at those
# steps; a rate whose pilots do not train is skipped and reported; (2) seed by seed, rate by rate, the six arms.
# Every run and measurement is skipped when its result.json exists. Saved weights go to $R/../ckpts (athena only).
set -euo pipefail
X=$(cd "$(dirname "$0")" && pwd)
X29=$X/../2026-11-22-MB-29-step-cost-at-124m
R=${R:?set R to the runs dir}
SMOKE=${SMOKE:-0}
mkdir -p "$R"; R=$(cd "$R" && pwd)
CK=$R/../ckpts; mkdir -p "$CK"
ROOT=$(cd "$X/../.." && pwd)
S="python $X/score37.py"
$S --selftest
(cd "$ROOT" && python "$X29/measure29.py" --selftest)
T="python -m mbde.train_speed --size 16m --eval-every 50"
if [ "$SMOKE" = 1 ]; then LRS="1e-3"; PILOTS="90"; SEEDS="0"; PSTEPS="20 40"; SM="--smoke"; else LRS="1e-4 1e-3"; PILOTS="90 91 92"; SEEDS="0 1 2"; PSTEPS="1500 5000"; SM=""; fi

if [ "$SMOKE" != 1 ]; then
  o=$R/replay_3e-4
  test -s "$o/result.json" || (cd "$ROOT/src" && $T --arm shuf --B 64 --seed 0 --lr 3e-4 --targets 5.1907 4.4365 --max-steps 30000 --out "$o" < /dev/null)
  python - "$o" <<'PYEOF' || { echo "MB37-FAIL the 3e-4 replay does not reach MB-06's targets where MB-06 did; stopping"; exit 1; }
import json, sys
r = json.load(open(sys.argv[1] + "/result.json"))["steps_to_target"]
ref = {"5.1907": 1501.0, "4.4365": 5022.0}
d = {k: None if r[k] is None else r[k] / v - 1 for k, v in ref.items()}
print("MB37 replay at 3e-4, steps", r, "relative difference from MB-06", d, flush=True)
sys.exit(any(v is None or abs(v) > 0.02 for v in d.values()))
PYEOF
fi

GOOD=""
for lr in $LRS; do
  D=$R/lr$lr; mkdir -p "$D"
  for p in $PILOTS; do
    o=$D/pilot_s$p
    if [ ! -s "$o/result.json" ]; then
      rm -rf "$o"
      (cd "$ROOT/src" && $T --arm shuf --B 64 --seed "$p" --lr "$lr" --targets 0 --max-steps 5001 --save-steps $PSTEPS --save-opt $SM --out "$o" < /dev/null)
      mkdir -p "$CK/lr$lr/pilot_s$p" && mv "$o"/ckpt_*.pt "$o"/opt_*.pt "$CK/lr$lr/pilot_s$p/"
    fi
    for st in $PSTEPS; do
      test -s "$D/meas_s${p}_$st/result.json" || (cd "$ROOT" && python "$X29/measure29.py" --ckpt "$CK/lr$lr/pilot_s$p/ckpt_$st.pt" --size 16m --ms 8 $SM --out "$D/meas_s${p}_$st")
    done
  done
  if $S targets --runs "$R" --lr "$lr" --steps $PSTEPS --pilots $PILOTS; then GOOD="$GOOD $lr"; else echo "MB37-PILOT-FAIL lr $lr: the pilots did not train; this rate is skipped"; fi
done
[ -n "$GOOD" ] || { echo "MB37-FAIL no rate trained"; exit 1; }

for s in $SEEDS; do
  for lr in $GOOD; do
    D=$R/lr$lr
    read -r E L < <(python -c "import json,sys;t=json.load(open(sys.argv[1]));print(t['early'],t['late'])" "$D/targets.json")
    while read -r name arm b m cap; do
      o=$D/${name}_s$s
      test -s "$o/result.json" && continue
      (cd "$ROOT/src" && $T --arm "$arm" --B "$b" --m "$m" --seed "$s" --lr "$lr" --targets "$E" "$L" --max-steps "$cap" $SM --out "$o" < /dev/null)
      python -c "import json,sys;r=json.load(open(sys.argv[1]+'/result.json'));print('MB37 run',sys.argv[1].split('/')[-2],sys.argv[1].split('/')[-1],'steps',r['steps_run'],'to targets',r['steps_to_target'],flush=True)" "$o"
    done < <($S arms)
  done
  echo "MB37 seed $s done"
done
if [ "$SMOKE" = 1 ]; then $S --runs "$R" --smoke; else $S --runs "$R" || true; fi
echo "MB37-DONE"
