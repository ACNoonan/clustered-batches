#!/usr/bin/env bash
# MB-29 pilot on athena (job mb-athena-mb29pilot): a shuffled ladder for the 124M GPT, one seed, no clustered arm.
#
#   R=<runs dir> bash run_pilot29.sh
#   SMOKE=1 R=/tmp/x bash run_pilot29.sh     every arm for 40 steps through the same flags
#
# Seven runs, each for the same number of sequences (6,000 steps x 64): B = 64, 32, 16 at lr 3e-4 and at 1.5e-4, and
# B = 32 at 3e-4 x sqrt(32/64), the rate scaled as Merrill et al. scale it (reported). The B = 64 runs save the model
# at steps 1,500 and 6,000 for the later rho_doc measurement. A run is skipped when its result.json exists.
set -euo pipefail
R=${R:?set R to the runs dir}
SMOKE=${SMOKE:-0}
mkdir -p "$R"
R=$(cd "$R" && pwd)
cd "$(dirname "$0")/../../src"
T="python -m mbde.train_speed --arm shuf --size 124m --amp --seed 0 --targets 0 --eval-every 100"
for u in s64_lr3:64:3e-4:6000 s32_lr3:32:3e-4:12000 s16_lr3:16:3e-4:24000 \
         s64_lr15:64:1.5e-4:6000 s32_lr15:32:1.5e-4:12000 s16_lr15:16:1.5e-4:24000 s32_lr3r:32:2.1213e-4:12000; do
  IFS=: read name b lr steps <<< "$u"
  o=$R/$name
  test -s "$o/result.json" && continue
  save=""; [ "$b" = 64 ] && [ "$SMOKE" != 1 ] && save="--save-steps 1500 6000"
  if [ "$SMOKE" = 1 ]; then $T --B "$b" --lr "$lr" --max-steps "$steps" --smoke --out "$o"
  else $T --B "$b" --lr "$lr" --max-steps "$steps" $save --out "$o"; fi
  if ls "$o"/ckpt_*.pt > /dev/null 2>&1; then      # saved models stay on athena, outside the folder the laptop pulls
    mkdir -p "$R/../ckpts/$name" && mv "$o"/ckpt_*.pt "$R/../ckpts/$name/"
  fi
  python - "$o" <<'PYEOF'
import json, sys
o = sys.argv[1]
ev = [json.loads(l) for l in open(o + "/log.jsonl")]
r = json.load(open(o + "/result.json"))
print("MB29P", o.split("/")[-1], "steps", r["steps_run"], "start", round(ev[0]["val_loss"], 4), "end", round(ev[-1]["val_loss"], 4),
      "seconds a step", round(r["train_seconds"] / max(r["steps_run"], 1), 3), flush=True)
sys.exit(not ev[-1]["val_loss"] < ev[0]["val_loss"])      # a run that did not learn stops the pilot
PYEOF
done
echo "MB29P-DONE"
