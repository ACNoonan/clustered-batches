#!/usr/bin/env bash
# MB-21 stage 1 on athena: the design effect of a GRPO group's advantage-weighted gradients. Job spec mb-athena-mb21probe.job.sh.
#
#   R=<runs dir> bash run_probe.sh            Qwen2.5-0.5B-Instruct on 512 GSM8K prompts, then 3B-Instruct on 256, G = 8
#   SMOKE=1 R=/tmp/x bash run_probe.sh        every step at a small size, the same commands
#
# No training. Each model: sample 8 rollouts per prompt from the policy (temperature 1, no top-k, top-p or repetition
# penalty), grade them, count-sketch each mixed-reward group's per-rollout gradients (probe.py), then read rho and
# DEFF under three weightings with their controls (analyze.py), then check.py prints the preconditions.
set -euo pipefail
X=$(cd "$(dirname "$0")" && pwd)
R=${R:?set R to the runs dir}
SMOKE=${SMOKE:-0}
mkdir -p "$R/src"
R=$(cd "$R" && pwd)
cd "$X"

test -s "$R/src/gsm8k_train.parquet" || curl -sfL --retry 3 -o "$R/src/gsm8k_train.parquet" \
  "https://huggingface.co/datasets/openai/gsm8k/resolve/main/main/train-00000-of-00001.parquet"
sha256sum "$R/src/gsm8k_train.parquet" | tee "$R/src/sha256.txt"
echo MB21-DOWNLOADED

python probe.py --sketch-selftest
python analyze.py --selftest

fin() { python -c "import json,sys;sys.exit('error' in json.load(open(sys.argv[1])))" "$1/result.json" 2>/dev/null; }
one() {
  local tag=$1 model=$2; shift 2
  if fin "$R/$tag"; then echo "MB21 $tag already done"; return; fi
  test -s "$R/$tag/meta.json" || python probe.py --src "$R/src" --model "$model" --out "$R/$tag" "$@"
  python analyze.py --run "$R/$tag" $AN
}

if [ "$SMOKE" = 1 ]; then
  AN="--block 2 --n-boot 50"
  one q05 Qwen/Qwen2.5-0.5B-Instruct --prompts 24 --G 4 --max-new 160 --per-batch 8 --dsketch 65536 --exact 3
  python check.py --runs "$R" --smoke
else
  AN="--block 16 --n-boot 2000"
  one q05 Qwen/Qwen2.5-0.5B-Instruct --prompts 512 --G 8 --max-new 512 --per-batch 16 --exact 4
  one q3 Qwen/Qwen2.5-3B-Instruct --prompts 256 --G 8 --max-new 512 --per-batch 8 --exact 0
  python check.py --runs "$R"
fi
echo MB21-PROBE-ALL-DONE
