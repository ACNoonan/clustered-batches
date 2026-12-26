#!/usr/bin/env bash
# MB-29 on athena (job mb-athena-mb29): step cost of a clustered batch in the 124M GPT, 27 runs.
#
#   R=<runs dir> bash run_mb29.sh
#   SMOKE=1 R=/tmp/x bash run_mb29.sh       every arm of seed 0 for 40 steps through the same flags, then the scorer
#
# Nine arms (score29.py arms) x seeds 0-2, all at lr 3e-4, bf16 training step, evaluation every 100 steps on 1,024
# held-out chunks: shuffled B = 64, 48, 32, 24 (the gated ladder), shuffled 16 (early target only, reported),
# clustered 8 x 8 and 4 x 16, random groups 8 x 8, copies 40 x 2. A run stops once its lowest target is met at two
# consecutive evaluations, or at its cap. Seed by seed, the ladder first; a run is skipped when its result.json
# exists, so a resubmitted job resumes.
# After seed 0's ladder: (a) shuffled 64 is the pilot's run again (same seed, same stream); its loss at steps 1,500
# and 5,500 is printed against the pilot's, straight after that run, and a difference above 0.05 stops the job (the targets would not belong
# to this tree); (b) steps must fall from 32 to 48 to 64 at both targets, or the job stops: no ladder, no reading.
set -euo pipefail
X=$(cd "$(dirname "$0")" && pwd)
R=${R:?set R to the runs dir}
SMOKE=${SMOKE:-0}
mkdir -p "$R"
R=$(cd "$R" && pwd)
cd "$X/../../src"
PY=python
S="$PY $X/score29.py"
$S --selftest
if [ "$SMOKE" = 1 ]; then SEEDS="0"; else SEEDS="0 1 2"; fi

one() {  # one <seed> <name> <arm> <B> <m> <cap> <targets...>
  local s=$1 name=$2 arm=$3 b=$4 m=$5 cap=$6; shift 6
  local o=$R/${name}_s$s
  test -s "$o/result.json" && return 0
  if [ "$SMOKE" = 1 ]; then
    $PY -m mbde.train_speed --arm "$arm" --B "$b" --m "$m" --size 124m --amp --seed "$s" --lr 3e-4 --eval-every 100 \
      --max-steps "$cap" --targets "$@" --smoke --out "$o" < /dev/null
  else
    $PY -m mbde.train_speed --arm "$arm" --B "$b" --m "$m" --size 124m --amp --seed "$s" --lr 3e-4 --eval-every 100 \
      --max-steps "$cap" --targets "$@" --out "$o" < /dev/null
  fi
  $PY - "$o" <<'PYEOF'
import json, sys
o = sys.argv[1]
r = json.load(open(o + "/result.json"))
print("MB29 run", o.split("/")[-1], "steps", r["steps_run"], "to targets", {k: None if v is None else round(v) for k, v in r["steps_to_target"].items()},
      "seconds a step", round(r["train_seconds"] / max(r["steps_run"], 1), 3), flush=True)
PYEOF
}

for s in $SEEDS; do
  while read -r name arm b m cap targets; do
    case "$name" in shuf*) one "$s" "$name" "$arm" "$b" "$m" "$cap" $targets ;; esac
    if [ "$s" = 0 ] && [ "$name" = shuf64 ] && [ "$SMOKE" != 1 ]; then
      $PY - "$R" <<'PYEOF' || { echo "MB29-FAIL shuffled 64 seed 0 does not track the pilot; stopping"; exit 1; }
import json, sys
ev = {e["step"]: e["val_loss"] for e in map(json.loads, open(sys.argv[1] + "/shuf64_s0/log.jsonl"))}
pilot = {1500: 4.783958196640015, 5500: 3.965680241584778}
d = {k: ev[k] - v for k, v in pilot.items() if k in ev}
print("MB29 shuffled 64 seed 0, loss minus the pilot's at steps", d, flush=True)
sys.exit(len(d) < 2 or any(abs(v) > 0.05 for v in d.values()))
PYEOF
    fi
  done < <($S arms)
  if [ "$s" = 0 ] && [ "$SMOKE" != 1 ]; then
    $PY - "$R" <<'PYEOF' || { echo "MB29-FAIL after seed 0's ladder; stopping"; exit 1; }
import json, sys
R = sys.argv[1]
bad = False
st = {b: json.load(open(f"{R}/shuf{b}_s0/result.json"))["steps_to_target"] for b in (64, 48, 32, 24)}
print("MB29 seed 0 ladder, steps to targets", st, flush=True)
print("MB29 pilot, seed 0, for comparison: shuffled 32 took 2,677 and 11,408 steps; 0.401 and 0.220 seconds a step at 64 and 32", flush=True)
for t in ("4.784", "3.927"):
    v = [st[b][t] for b in (32, 48, 64)]
    if any(x is None for x in v) or not v[0] > v[1] > v[2]:
        print("MB29 ladder fails at target", t, v); bad = True
if st[24]["3.927"] is None:
    print("MB29 note: shuffled 24 did not reach the late target in seed 0; the late gate will read VOID and the 3-knot reading is reported")
sys.exit(bad)
PYEOF
  fi
  while read -r name arm b m cap targets; do
    case "$name" in shuf*) ;; *) one "$s" "$name" "$arm" "$b" "$m" "$cap" $targets ;; esac
  done < <($S arms)
  echo "MB29 seed $s done"
done

if [ "$SMOKE" = 1 ]; then $S --runs "$R" --smoke; else $S --runs "$R" --out "$R/summary.json"; fi
echo "MB29-DONE"
