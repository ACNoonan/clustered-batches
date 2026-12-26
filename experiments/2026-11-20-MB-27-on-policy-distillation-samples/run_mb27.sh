#!/usr/bin/env bash
# MB-27 on athena: in on-policy distillation, do a prompt's student samples share their gradient? Job spec
# mb-athena-mb27.job.sh.
#
#   R=<runs dir> bash run_mb27.sh             all 512 prompts x 8 samples, three gradients each, no training
#   SMOKE=1 R=/tmp/x bash run_mb27.sh         the same code on the first 32 prompts
#
# Reads MB-21's run on athena (the student's samples, its sketches and log-probabilities for the raw-score check).
# RESUMABLE: sketches are flushed every 16 prompts with scratch/progress.json; done when t/opd.npz exists.
# Prints the checks and the raw score's rho. Prints no rho or DEFF of real groups for the two distillation
# gradients: score27.py reads the block statistics on the laptop once the predictions are recorded.
set -euo pipefail
X=$(cd "$(dirname "$0")" && pwd)
R=${R:?set R to the runs dir}
SMOKE=${SMOKE:-0}
MB21=${MB21:-$HOME/gpu-jobs/mb-athena-mb21probe/runs/q05}
ROLLOUTS_SHA=00f5f16555c92902e430b0d5763c31b1713742e3917f939c97b6ca165d17b1e8   # MB-21 q05 rollouts, as in MB-26
mkdir -p "$R"
R=$(cd "$R" && pwd)
cd "$X"

sha256sum "$MB21/rollouts.jsonl.gz" | tee "$R/rollouts.sha256"
grep -q "$ROLLOUTS_SHA" "$R/rollouts.sha256" || { echo "MB27-FAIL rollouts are not MB-21's"; exit 1; }
echo MB27-INPUTS-OK

python opd.py --selftest
python ../2026-10-24-MB-21-rollout-placement/analyze.py --selftest
python ../2026-10-24-MB-21-rollout-placement/probe.py --sketch-selftest

if [ "$SMOKE" = 1 ]; then
  python opd.py --rollouts "$MB21/rollouts.jsonl.gz" --mb21 "$MB21" --out "$R" --limit 32
else
  python opd.py --rollouts "$MB21/rollouts.jsonl.gz" --mb21 "$MB21" --out "$R"
fi
rm -rf "$R/scratch"
echo MB27-ALL-DONE
