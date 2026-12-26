#!/usr/bin/env bash
# MB-30 pilot on athena: pick the learning rate and time a step, before the card locks. Job spec
# mb-athena-mb30pilot.job.sh.
#
#   R=<runs dir> bash run_mb30_pilot.sh         1 sample per prompt at 16 and 64 samples per update, learning rates
#                                               1e-6, 3e-6, 1e-5, 60 updates each; seed 0 everywhere, plus seed 1
#                                               at 16 per update (all rates) and at 64 for 3e-6 (10 runs)
#   SMOKE=1 R=/tmp/x bash run_mb30_pilot.sh     the same code, 2 updates: 8 x 1 and 2 prompts x 4 samples, 16 held-out
#
# Ruler arms only: no clustered arm is trained here, so nothing the card will predict is seen.
# RESUMABLE per run: a run is skipped when its run.json exists.
set -euo pipefail
X=$(cd "$(dirname "$0")" && pwd)
R=${R:?set R to the runs dir}
SMOKE=${SMOKE:-0}
SRC=${SRC:-$HOME/gpu-jobs/mb-athena-mb21probe/runs/src}
GSM_SHA=ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d   # MB-21's GSM8K train file, read on athena 2026-11-22
mkdir -p "$R"
R=$(cd "$R" && pwd)
cd "$X"
test -s "$SRC/gsm8k_train.parquet" || { echo "MB30-FAIL no GSM8K train file"; exit 1; }
sha256sum "$SRC/gsm8k_train.parquet" | tee "$R/gsm8k.sha256"
grep -q "$GSM_SHA" "$R/gsm8k.sha256" || { echo "MB30-FAIL GSM8K file is not the one MB-21 used"; exit 1; }
echo MB30-INPUTS-OK

python train_opd.py --selftest

if [ "$SMOKE" = 1 ]; then
  python train_opd.py --src "$SRC" --out "$R/smoke_b8_g1" --B 8 --G 1 --lr 3e-6 --steps 2 --eval-every 1 --held 16
  python train_opd.py --src "$SRC" --out "$R/smoke_b8_g4" --B 8 --G 4 --lr 3e-6 --steps 2 --eval-every 2 --held 16
else
  for B in 16 64; do
    for LR in 3e-6 1e-6 1e-5; do
      python train_opd.py --src "$SRC" --out "$R/b${B}_g1_lr${LR}_s0" --B "$B" --G 1 --lr "$LR" --steps 60 --seed 0
    done
  done
  # a second seed, so the pilot has a seed spread to set the lock's thresholds from (hostile review, 2026-11-22)
  for LR in 3e-6 1e-6 1e-5; do
    python train_opd.py --src "$SRC" --out "$R/b16_g1_lr${LR}_s1" --B 16 --G 1 --lr "$LR" --steps 60 --seed 1
  done
  python train_opd.py --src "$SRC" --out "$R/b64_g1_lr3e-6_s1" --B 64 --G 1 --lr 3e-6 --steps 60 --seed 1
fi
python - "$R" <<'PY'
import json, sys
from pathlib import Path
R = Path(sys.argv[1])
rows = []
for f in sorted(R.glob("*/run.json")):
    d = json.loads(f.read_text())
    rows.append({"run": f.parent.name, "B": d["B"], "G": d["G"], "lr": d["lr"], "seed": d["seed"], "seconds": d["seconds"], "diverged": d.get("diverged"),
                 "truncated": round(sum(s["truncated"] for s in d["steps"]) / max(len(d["steps"]), 1), 4),
                 "held_kl": [[e["t"], round(e["held_kl_per_token"], 5)] for e in d["evals"]],
                 "held_accuracy": [[e["t"], round(e["held_accuracy"], 4)] for e in d["evals"]],
                 "clipped_steps": sum(s["grad_norm"] > 1.0 for s in d["steps"]), "steps": len(d["steps"])})
(R / "metrics.json").write_text(json.dumps(rows, indent=1))
print("MB30-METRICS", json.dumps(rows))
PY
echo MB30-PILOT-DONE
