#!/usr/bin/env bash
# MB-36 on athena (job mb-athena-mb36): measurement only, on the models and AdamW moments MB-33 saved.
#   R=<runs dir> CK=<mb33 ckpts dir> bash run_mb36.sh        SMOKE=1: two checkpoints, 6 clusters per set, same code path
# One unit per checkpoint, skipped when its result.json exists; inside a unit every finished set is kept.
set -euo pipefail
X=$(cd "$(dirname "$0")" && pwd)
R=${R:?set R to the runs dir}
CK=${CK:-$HOME/gpu-jobs/mb-athena-mb33/ckpts}
SMOKE=${SMOKE:-0}
mkdir -p "$R"; R=$(cd "$R" && pwd)
cd "$X/../.."
python "$X/measure36.py" --selftest
UNITS="16m_s0:16m:1500 16m_s0:16m:5000 16m_s1:16m:1500 16m_s1:16m:5000 16m_s2:16m:1500 16m_s2:16m:5000 124m_s0:124m:1500 124m_s0:124m:6000"
[ "$SMOKE" = 1 ] && UNITS="16m_s0:16m:5000 124m_s0:124m:6000"
REF=${REF:-$HOME/gpu-jobs/mb-athena-mb33/runs}
for u in $UNITS; do IFS=: read -r name size step <<< "$u"     # every input, before the first unit
  for f in "$CK/$name/ckpt_$step.pt" "$CK/$name/opt_$step.pt" "$REF/meas_${name}_$step/clusters.npz"; do
    test -s "$f" || { echo "MB36-FAIL missing $f"; exit 1; }
  done
done
for u in $UNITS; do IFS=: read -r name size step <<< "$u"
  o=$R/m36_${name}_$step
  test -s "$o/result.json" && continue
  A="--ckpt $CK/$name/ckpt_$step.pt --opt $CK/$name/opt_$step.pt --ref $REF/meas_${name}_$step/clusters.npz --size $size --out $o"
  if [ "$SMOKE" = 1 ]; then python "$X/measure36.py" $A --smoke; else python "$X/measure36.py" $A; fi
  echo "MB36-UNIT-DONE $name $step"
done
echo "MB36-ALL-DONE"
