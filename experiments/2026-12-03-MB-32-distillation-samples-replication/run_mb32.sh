#!/usr/bin/env bash
# MB-32 on athena: seeds 3, 4, 5 of MB-30's five arms, with MB-30's trainer unchanged. Job spec mb-athena-mb32.job.sh.
#
#   LR=3e-6 R=<runs dir> bash run_mb32.sh        5 arms x 3 seeds x 100 updates
#   SMOKE=1 LR=3e-6 R=/tmp/x bash run_mb32.sh    the same code: 2 updates of 8 x 1 and of 2 prompts x 4, seed 3
#
# Seed-major order, so an interrupted job leaves whole seeds. RESUMABLE per run (train_opd.py skips a run whose
# run.json exists). No rho probe: MB-30 read rho at updates 0, 30 and 100 and it did not move.
set -euo pipefail
X=$(cd "$(dirname "$0")" && pwd)
T="$X/../2026-11-22-MB-30-distillation-samples-in-training"
R=${R:?set R to the runs dir}
LR=${LR:?set LR to the MB-30 learning rate, 3e-6}
SMOKE=${SMOKE:-0}
SRC=${SRC:-$HOME/gpu-jobs/mb-athena-mb21probe/runs/src}
GSM_SHA=ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d   # MB-21's GSM8K train file, as in MB-30
mkdir -p "$R"
R=$(cd "$R" && pwd)
sha256sum "$SRC/gsm8k_train.parquet" | tee "$R/gsm8k.sha256"
grep -q "$GSM_SHA" "$R/gsm8k.sha256" || { echo "MB32-FAIL GSM8K file is not the one MB-30 used"; exit 1; }
echo MB32-INPUTS-OK

cd "$T"
python train_opd.py --selftest
python score30.py --selftest
python "$X/score32.py" --selftest

if [ "$SMOKE" = 1 ]; then
  python train_opd.py --src "$SRC" --out "$R/b8_g1_s3" --B 8 --G 1 --lr "$LR" --steps 2 --seed 3 --eval-at 1,2 --held 16
  python train_opd.py --src "$SRC" --out "$R/b8_g4_s3" --B 8 --G 4 --lr "$LR" --steps 2 --seed 3 --eval-at 2 --skip-eval0 --held 16
  python train_opd.py --src "$SRC" --out "$R/start_check" --B 8 --G 1 --lr "$LR" --steps 0 --seed 3 --held 16      # the start check's code path (its threshold needs 256 prompts)
  python -c "import json,sys; e=json.load(open(sys.argv[1]))['evals']; assert len(e)==1 and e[0]['t']==0 and e[0]['held_kl_per_token']>0; print('MB32-SMOKE-START', e[0]['held_kl_per_token'])" "$R/start_check/run.json"
  test -s "$R/b8_g4_s3/run.json"
  echo MB32-SMOKE-DONE
  exit 0
fi

# Check B, gated here and not only in the scorer: no run since athena's reboot (2026-11-26 to 30) has read the start
# KL (MB-30's seeds 1 and 2 skipped it). 0 updates, one evaluation on the 256 held-out prompts, about 11 minutes.
python train_opd.py --src "$SRC" --out "$R/start_check" --B 64 --G 1 --lr "$LR" --steps 0 --seed 3
python - "$R/start_check/run.json" <<'PY'
import json, sys
e = json.load(open(sys.argv[1]))["evals"]
kl = e[0]["held_kl_per_token"]
ok = len(e) == 1 and e[0]["t"] == 0 and abs(kl - 0.19823) < 2e-3
print("MB32-START-CHECK", json.dumps({"held_kl_per_token": kl, "mb30": 0.19823, "passed": ok}))
sys.exit(0 if ok else 1)
PY

for S in 3 4 5; do
  for ARM in "64 1" "64 8" "64 4" "32 1" "16 1"; do
    set -- $ARM
    SKIP=""
    if [ "$S" != 3 ]; then SKIP="--skip-eval0"; fi          # the start evaluation is identical in every run; seed 3's five runs keep it (check B)
    python train_opd.py --src "$SRC" --out "$R/b${1}_g${2}_s${S}" --B "$1" --G "$2" --lr "$LR" --steps 100 --seed "$S" --eval-at 80,85,90,95,100 $SKIP
  done
done
python - "$R" <<'PY'
import json, sys
from pathlib import Path
R = Path(sys.argv[1])
rows = [{"run": f.parent.name, "seconds": d["seconds"], "diverged": d["diverged"], "steps": len(d["steps"])}
        for f in sorted(R.glob("b*_s*/run.json")) for d in [json.loads(f.read_text())]]
(R / "metrics.json").write_text(json.dumps({"runs": rows}, indent=1))
print("MB32-METRICS", json.dumps({"runs": len(rows), "diverged": [r["run"] for r in rows if r["diverged"]]}))
PY
echo MB32-ALL-DONE
