# rollouts_distillation

**Claim checked.** Section 4.10 of the note and Summary item 10. Samples of one prompt are compared
with samples of different prompts. The unit resampled is the prompt (per-item: a new draw of
prompts from the same pool, in bootstrap blocks; model and step held fixed). A GRPO group of 8
rollouts reads a ratio near 1 (1.005), also after 16 optimizer steps on stale rollouts. On-policy
distillation with 8 samples a prompt reads 1.21 to 2.00 depending on the loss form. In training,
8 prompts x 8 samples and 16 x 4 reach a higher held-out KL than 64 separate prompts.

    uv run --with numpy python rollouts_distillation/rollouts_distillation.py > rollouts_distillation/rollouts_distillation_RESULTS.txt

It runs in a few seconds and exits 1 if any row is a MISMATCH. It exits 1 today (see below).

| Experiment | File read |
|---|---|
| MB-21, GRPO rollouts | `analysis/mb21_posthoc.out.json` |
| MB-26, stale rollouts | `experiments/2026-11-18-MB-26-stale-rollout-placement/out/summary.json` |
| MB-27, distillation at step 0 | `experiments/2026-11-20-MB-27-on-policy-distillation-samples/out/summary.json` |
| MB-30, distillation in training | `experiments/2026-11-22-MB-30-distillation-samples-in-training/out/summary.json` |
| MB-32, three more seeds | `experiments/2026-12-03-MB-32-distillation-samples-replication/out/summary.json` |

**RAW: nothing.** No gradient sketch, bootstrap table or per-update log is in this repository.

**SUMMARY: 162 rows.**
- MB-21, MB-26, MB-27: every correlation, ratio and bootstrap interval is read from the scorer's
  output. The bootstraps cannot be rerun here. Derived values are computed from those.
- MB-30, MB-32: the summaries hold each run's outcome (held-out KL, mean of updates 80 to 100) and
  its accuracy at update 100. From these 30 per-run values the script recomputes arm means, pooled
  seed sd, differences and their intervals, the straight-line and piecewise rulers, and the redraw
  intervals with the scorers' seeds. Five stored aggregates are compared and agree exactly.
- The accuracy rows are recomputed from the per-run accuracies with an exact Student t. The
  scripts the note names for them (`analysis/mb30_accuracy.py`, `analysis/mb32_accuracy.py`) are
  in `analysis/` with their outputs; they need scipy, so this script does not call them. MB-30's gradient-noise reading and correlation probes are read as stored.

**NOT-HERE: 2 rows.** The 3B GRPO run (accuracy 0.903): no output is committed. MB-27's
"preconditions 6/6": the summary records 5 of 5; the sixth is the job's self-test log.

**DIFFERS: 4 rows** (the note and the outputs disagree; the note's values are left as printed). The top of the MB-21 correlation range
(0.0023 against 0.0022). "GRPO (1.01)" (the primary reads 1.0047). The top of MB-26's range with the
ratio in place (1.05 against 1.062). The low end of MB-30's accuracy interval (0.4 against 0.45).
