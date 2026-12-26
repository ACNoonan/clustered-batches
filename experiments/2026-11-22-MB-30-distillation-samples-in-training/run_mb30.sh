#!/usr/bin/env bash
# MB-30 on athena: 15 on-policy distillation runs that differ only in how a step's samples are spread over prompts,
# plus three rho readings. Job spec mb-athena-mb30.job.sh.
#
#   LR=<rate> R=<runs dir> bash run_mb30.sh        5 arms x 3 seeds x 100 updates, rho at update 0 first, then at 30 and 100 after seed 0
#   SMOKE=1 LR=<rate> R=/tmp/x bash run_mb30.sh    the same code: 2 updates of 8 x 1 (saving the student) and of
#                                                  2 prompts x 4, then the rho probe on 24 prompts from the saved student
#
# Arms: 1 sample per prompt at 16, 32 and 64 samples per update (the ruler); 8 prompts x 8 and 16 prompts x 4 at 64.
# Seed-major order, so an interrupted job leaves whole seeds. RESUMABLE per run (run.json) and per reading.
set -euo pipefail
X=$(cd "$(dirname "$0")" && pwd)
R=${R:?set R to the runs dir}
LR=${LR:?set LR to the learning rate fixed at lock}
SMOKE=${SMOKE:-0}
SRC=${SRC:-$HOME/gpu-jobs/mb-athena-mb21probe/runs/src}
GSM_SHA=ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d   # MB-21's GSM8K train file
BASE=Qwen/Qwen2.5-0.5B-Instruct
mkdir -p "$R"
R=$(cd "$R" && pwd)
cd "$X"
sha256sum "$SRC/gsm8k_train.parquet" | tee "$R/gsm8k.sha256"
grep -q "$GSM_SHA" "$R/gsm8k.sha256" || { echo "MB30-FAIL GSM8K file is not the one MB-21 used"; exit 1; }
echo MB30-INPUTS-OK

python train_opd.py --selftest
python rho_probe.py --selftest
python score30.py --selftest

if [ "$SMOKE" = 1 ]; then
  python train_opd.py --src "$SRC" --out "$R/b8_g1_s0" --B 8 --G 1 --lr "$LR" --steps 2 --eval-at 1,2 --held 16 --save-at 2
  python train_opd.py --src "$SRC" --out "$R/b8_g4_s0" --B 8 --G 4 --lr "$LR" --steps 2 --eval-at 2 --skip-eval0 --held 16
  python rho_probe.py --src "$SRC" --student "$R/b8_g1_s0/student_t2" --out "$R/rho/rho_t2.json" --t 2 --skip 16 --prompts 24 --max-new 128
  test -s "$R/rho/rho_t2.json"
  echo MB30-SMOKE-DONE
  exit 0
fi

# rho from the untrained student first: a check against MB-27 that needs no training (hostile review, 2026-11-24)
python rho_probe.py --src "$SRC" --student "$BASE" --out "$R/rho/rho_t0.json" --t 0

for S in 0 1 2; do
  for ARM in "64 1" "16 1" "64 8" "32 1" "64 4"; do
    set -- $ARM
    SAVE=""
    if [ "$S" != 0 ]; then SAVE="--skip-eval0"; fi          # the start evaluation is identical in every run; seed 0's five runs keep it
    if [ "$1 $2 $S" = "64 1 0" ]; then SAVE="--save-at 30,100"; fi
    python train_opd.py --src "$SRC" --out "$R/b${1}_g${2}_s${S}" --B "$1" --G "$2" --lr "$LR" --steps 100 --seed "$S" --eval-at 80,85,90,95,100 $SAVE
  done
  if [ "$S" = 0 ]; then
    # rho from the saved ruler run, on prompts it never used
    for T in 30 100; do
      python rho_probe.py --src "$SRC" --student "$R/b64_g1_s0/student_t$T" --out "$R/rho/rho_t$T.json" --t "$T"
      rm -rf "$R/b64_g1_s0/student_t$T"
    done
  fi
done
python - "$R" <<'PY'
import json, sys
from pathlib import Path
R = Path(sys.argv[1])
rows = [{"run": f.parent.name, "seconds": d["seconds"], "diverged": d["diverged"], "steps": len(d["steps"])}
        for f in sorted(R.glob("b*_s*/run.json")) for d in [json.loads(f.read_text())]]
rho = [json.loads(f.read_text()) for f in sorted((R / "rho").glob("rho_t*.json"))]
(R / "metrics.json").write_text(json.dumps({"runs": rows, "rho": [{k: r[k] for k in ("t", "rho", "rho_ci95", "controls", "kl_per_token")} for r in rho]}, indent=1))
print("MB30-METRICS", json.dumps({"runs": len(rows), "diverged": [r["run"] for r in rows if r["diverged"]]}))
PY
echo MB30-ALL-DONE
