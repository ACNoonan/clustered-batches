#!/usr/bin/env bash
# MB-26 on athena: the design effect of a GRPO group once its rollouts are stale. Job spec mb-athena-mb26.job.sh.
#
#   R=<runs dir> bash run_mb26.sh             the locked plan: lr 1e-6 at t = 1, 2, 3, 4, 8, 16 and lr 1e-5 at t = 1, 4, 16,
#                                             step-order seeds 0, 1, 2; stale arm at every t, reused arm at t = 16
#   SMOKE=1 R=/tmp/x bash run_mb26.sh         every step at a small size (128 prompts, 3 steps, one trajectory), same code
#
# Reads MB-21's run on athena (rollouts sampled at θ0, its sketches and log-probabilities for the step-0 check).
# RESUMABLE: a trajectory is skipped when its t/<tag>.json exists; the step-0 reading when t/stale_t0.npz exists.
# Prints drift, the ratio check and the controls. Prints no ρ or DEFF of real groups after step 0: score26.py reads
# the block statistics on the laptop once the predictions are recorded.
set -euo pipefail
X=$(cd "$(dirname "$0")" && pwd)
R=${R:?set R to the runs dir}
SMOKE=${SMOKE:-0}
MB21=${MB21:-$HOME/gpu-jobs/mb-athena-mb21probe/runs/q05}
ROLLOUTS_SHA=00f5f16555c92902e430b0d5763c31b1713742e3917f939c97b6ca165d17b1e8   # MB-21 q05 rollouts, checked on both machines 2026-11-19
mkdir -p "$R"
R=$(cd "$R" && pwd)
cd "$X"

sha256sum "$MB21/rollouts.jsonl.gz" | tee "$R/rollouts.sha256"
grep -q "$ROLLOUTS_SHA" "$R/rollouts.sha256" || { echo "MB26-FAIL rollouts are not MB-21's"; exit 1; }
echo MB26-INPUTS-OK

python stale.py --selftest
python ../2026-10-24-MB-21-rollout-placement/analyze.py --selftest
python ../2026-10-24-MB-21-rollout-placement/probe.py --sketch-selftest

if [ "$SMOKE" = 1 ]; then
  python stale.py --rollouts "$MB21/rollouts.jsonl.gz" --mb21 "$MB21" --out "$R" --limit 128 --steps 3 --plan "1e-5:1,3" --seeds 0
else
  python stale.py --rollouts "$MB21/rollouts.jsonl.gz" --mb21 "$MB21" --out "$R"
fi
rm -rf "$R/scratch"
echo MB26-ALL-DONE
