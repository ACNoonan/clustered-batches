# Structure — clustered-batches

**Kind: artifact (public proof).**

## The one rule

> **The five claim scripts and the tests run for a stranger, from a clean checkout, with no GPU, no download and no API call.**

`experiments/` and `src/` are the record those scripts read. They are not packaged to be rerun.

This repository is the public verification package for version 1 of the working note
*Clustered batches cost training steps* (the version 1 PDF is titled *How many examples is a batch of correlated text worth?*) (Zenodo `10.5281/zenodo.25130594`).
It checks the numbers the note prints against the files its runs wrote.

## Layout (organised by claim)

```
formula/                The design effect for gradients and how well it predicts
                        (section 3 controls, 4.1, 4.3, 4.4, Appendix A)
what_moves_rho/         What the correlation moves with: familiarity, chunk length, generator,
                        model size, token pairs (4.2, 4.5, 4.6, 4.7, 4.11)
step_cost/              What a clustered batch costs in training steps (4.8, section 6)
rollouts_distillation/  Where it vanishes and where it returns: GRPO and distillation (4.10)
standins/               The cheap stand-ins that did not carry over (4.9)
                        each: <claim>.py + committed <claim>_RESULTS.txt + README.md
check.py                The shared comparison table the five claim scripts use
experiments/            One folder per experiment, as run: scripts, the scorer (emit_*.py),
                        verdict.json, and out/ with the files each run wrote
src/mbde/               The shared measurement and training code the experiments import
analysis/               Three post-hoc scripts the note cites, with their outputs
paper/                  The note (Markdown source, PDF as published, figures, figure script)
tests/                  Clean-checkout tests: every claim script exits 0 and matches its output
```

## Rules

- A claim script reads only files in this repository and needs only the standard library and numpy.
- A claim script never prints a number it did not compute from a file. Each row names its file.
- Each row says how deep it goes: `RAW` (recomputed from per-step or per-run logs), `SUMMARY`
  (recomputed from the per-checkpoint or per-seed file a run wrote), `NOT-HERE` (the note prints
  it and nothing here can check it).
- A number that does not reproduce is reported, never tuned to fit. `MISMATCH` fails the script.
  `DIFFERS` is a mismatch that has been looked into and written up in the README.
- `experiments/` and `src/` are a record of what ran. They are not edited to tidy them.
- Nothing from a later version of the note goes here until that version is published.
