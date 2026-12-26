# step_cost: what a clustered batch costs in training steps

Checks section 4.8 of the note, Summary item 9, and the AdamW-frame paragraph of section 6.

    python step_cost/step_cost.py          # standard library only
    diff <(python step_cost/step_cost.py) step_cost/step_cost_RESULTS.txt

| Experiment | What it is | Level here |
|---|---|---|
| `MB-06` | 16M model, batches of 64 as 8 x 8 and 4 x 16, five shuffled ladder sizes, 3 seeds | RAW: every run's crossing step is re-derived from its `log.jsonl`, then the ladder reading and the intervals |
| `MB-17` | 8-chunk clusters at batch sizes 32, 128 and 512, 5 seeds | RAW, the same way, including the two-parameter step fit |
| `MB-29` | the `MB-06` design on a 124M model | SUMMARY: recomputed from the per-seed steps in `out/summary.json`; the run logs are not here |
| `MB-37` | the 8 x 8 cell at learning rates 1e-4 and 1e-3 | SUMMARY, the same way |
| `MB-33`, `MB-36` | correlation with gradients scaled as AdamW scales them | SUMMARY: read from `out/summary.json` |

Not checkable here: the pilot correlation measurements behind `MB-29`'s locked bands (the bands
themselves are in its summary), and the run counts of `MB-29` and `MB-37`.

Two places where the note and the outputs disagree are printed as `DIFFERS` on every run and are
written up in the root README.
