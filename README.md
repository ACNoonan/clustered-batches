# clustered-batches

**Verification package for version 1 of the working note:**
*Clustered batches cost training steps: a design effect on language-model gradients that predicts the cost before the run* (Adam Noonan, 12 December 2026)

That is the title of the Zenodo record. The version 1 PDF on the record carries its original title
page, *How many examples is a batch of correlated text worth? Measuring the design effect on
language-model gradients, what it costs, and where it vanishes*. They are the same document.

- **Zenodo, version 1:** [https://doi.org/10.5281/zenodo.25130594](https://doi.org/10.5281/zenodo.25130594) ([record](https://zenodo.org/records/25130594))
- **Zenodo concept DOI (all versions):** [https://doi.org/10.5281/zenodo.25130593](https://doi.org/10.5281/zenodo.25130593)
- **Note PDF, as published:** [`paper/note.pdf`](./paper/note.pdf) (source: [`paper/note.md`](./paper/note.md))

This repository holds the experiment scripts, the shared code, and the files each run wrote. Five
scripts, one per group of claims, recompute the numbers the note prints from those files and say,
row by row, whether each one reproduces. Nothing here needs a GPU, a download or an API call.

The note's version 1 says the code "will be released with a later version". This package is the
part of that release that covers version 1. It will be reorganised when version 2 is published.

---

## What the note says

A minibatch gradient's variance shrinks like 1/B only if the B examples are independent. Chunks of
one document, books by one author and outputs of one generator are not. Survey statistics calls
the loss the *design effect*, 1 + (m − 1)ρ for clusters of m with correlation ρ. The note measures
ρ on the gradients themselves and tests what the formula predicts.

| Claim | Number in the note | Directory |
|---|---|---|
| Two chunks of one Wikipedia article have gradient correlation ρ_doc ≈ 0.055 at the end of training of a 16M GPT, 0.10–0.11 early | Table 1, 3 seeds | [`formula/`](./formula) |
| With population correlations the nested formula predicts a 4 authors × 4 books × 4 chunks batch within 2% | Table 3 | [`formula/`](./formula) |
| Within-sequence factor times chunk-level design effect predicted nine measured batches within 3.4% | Table 4 | [`formula/`](./formula) |
| ρ_doc falls as the model sees a document more often, to about 70% of the never-seen value by 6.5 exposures | Table 2 | [`what_moves_rho/`](./what_moves_rho) |
| ρ_doc at the final checkpoint is 1.73 times higher in Pythia 1.4B than in Pythia 70M | Table 5 | [`what_moves_rho/`](./what_moves_rho) |
| A batch of 64 as 8 articles × 8 chunks needs 16% more steps to the late target loss than a shuffled batch, and 4 × 16 needs 35% more (16M model) | §4.8 | [`step_cost/`](./step_cost) |
| In a 124M model the cost lands inside bands written beforehand: 23–28% and 49–60% more steps | §4.8 | [`step_cost/`](./step_cost) |
| GRPO rollouts of one prompt share almost no gradient direction: design effect 1.005 for a group of 8 (one 0.5B model, one task) | §4.10 table | [`rollouts_distillation/`](./rollouts_distillation) |
| On-policy distillation restores it: design effect 1.213 and 2.00, and 64 samples as 8 prompts × 8 train like 23.7 (12.7–38.7) separate-prompt samples | §4.10 | [`rollouts_distillation/`](./rollouts_distillation) |
| Three cheap stand-ins for the full correlation did not carry over from Wikipedia to Project Gutenberg within 15% (negative) | §4.9 | [`standins/`](./standins) |

These are the note's claims as published, with its own scope limits. This package checks that the
printed numbers follow from the run outputs. It is not a second run of the experiments.

---

## Reproduce the checks (under a minute, CPU only)

```bash
# everything: each claim script exits 0 and prints exactly its committed output
uv run --with numpy --with pytest pytest -q

# one claim at a time (a few seconds each)
uv run --with numpy python formula/formula.py
uv run --with numpy python what_moves_rho/what_moves_rho.py
uv run --with numpy python step_cost/step_cost.py
uv run --with numpy python rollouts_distillation/rollouts_distillation.py
uv run --with numpy python standins/standins.py
```

Each script prints one row per number: where the note prints it, the printed value, the
recomputed value, the file it came from, and a status. The committed output sits beside the script
(`<claim>/<claim>_RESULTS.txt`), so `diff` shows any change.

### How deep each check goes

| Level | Meaning | Rows |
|---|---|---|
| `RAW` | recomputed from per-step logs, per-document sums or per-condition tables | 215 |
| `SUMMARY` | recomputed from the per-checkpoint or per-seed file the run wrote | 402 |
| `NOT-HERE` | the note prints it and nothing in this repository can check it | 9 |

| Directory | RAW | SUMMARY | NOT-HERE | Differs from the note |
|---|---|---|---|---|
| `formula/` | 1 | 165 | 1 | 6 |
| `what_moves_rho/` | 113 | 0 | 4 | 1 |
| `step_cost/` | 46 | 75 | 1 | 4 |
| `rollouts_distillation/` | 0 | 162 | 2 | 4 |
| `standins/` | 55 | 0 | 1 | 3 |

The limit on depth is what could be kept. Model checkpoints and per-example gradients are not in
this repository, so a gradient correlation can be traced to the sums or the result file its
measurement wrote, and no further. Two step-cost experiments on the 16M model (`MB-06`, `MB-17`)
are the deepest: every run's crossing step is re-derived from its training log. The 124M
step-cost runs, the learning-rate runs (`MB-37`) and all of §4.10 stop at the summary each run
wrote.

---

## Where the note and the outputs disagree

Building this package found 18 printed numbers that the outputs do not reproduce. Every claim
script prints them as `DIFFERS` on each run. None changes a verdict in the note. Six of them, in
four places, are more than a last digit. They will be corrected in version 2.

**More than a last digit**

1. **§4.8, the cost of halving a shuffled batch in the 16M model.** The note says halving 64 to 32
   costs "1.48 and 1.63 in the 16M model" against 1.76 and 1.90 at 124M. The two pairs are not the
   same quantity. The 16M figures are the average cost per halving over batch sizes 16 to 64. The
   124M figures are the direct ratio of steps at 32 to steps at 64. The direct ratios in the 16M
   logs are 1.42 and 1.52. Like for like, the gap between the two models is larger than printed
   and the sentence's direction holds.
2. **§4.9, the embedding table's share of gradient variance, "11–26%".** No single definition
   reproduces this range from the stored tables. Token and position embeddings together read
   17–32% after step 500. The token table alone reads 11–22%. Project Gutenberg conditions alone
   read 17–26%. The computation behind the printed range was not kept.
3. **§4.9, the embeddings' correlation relative to the blocks' on Wikipedia, "0.80–0.88".** Over
   the 16 Wikipedia conditions after step 500 the range is 0.80 to 0.91. The 8 conditions on
   articles not seen in training read 0.804 to 0.875, which is the closest subset to the printed
   range. The computation behind the printed range was not kept.
4. **§4.10, stale rollouts with the importance ratio in place, "1.00–1.05".** The highest of the 40
   readings is 1.062 (clipped Dr. GRPO weighting, 4 stale steps). Without the two Dr. GRPO
   weightings the highest is 1.055.

**Last digit** (a value rounded twice, or truncated)

| Where | Note prints | Outputs give |
|---|---|---|
| Table 2, exposures of the third set | 3.13 | 3.1352 |
| §4.3, nested batch, measured design effect, high end | 2.04 | 2.0347 |
| Table 3, seed 2, step 1,500, ρ_doc | 0.066 | 0.06549 |
| Table 3, seed 3, step 1,500, ρ_author | 0.029 | 0.02846 |
| §4.4, difference in standard errors, high end | 5.9 | 5.973 |
| Table 4, seed 0, step 0, chunks only | 1.231 | 1.23040 |
| Table 4, seed 0, step 1,500, measured | 1.368 | 1.36745 |
| §4.8, 124M control, 2 copies, early | 39.8 | 39.749 |
| §4.8, 124M control, random groups of 8, early | 63.7 | 63.648 |
| §4.10, correlation "0.0007–0.0023 here", high end | 0.0023 | 0.002178 |
| §4.10, "GRPO (1.01)" in running text (the table in the same section prints 1.005) | 1.01 | 1.0047 |
| §4.10, accuracy difference, low end of the interval | 0.4 | 0.451 |

**Wording the outputs do not support as written** (printed as information rows)

- §4.9 defines the conversion factor k as the median of ρ_all/ρ_slice. The printed values are the
  median of ρ_slice/ρ_all.
- §4.9 "Spearman 0.73–0.99 per condition" is the range of per-slice medians. Condition by
  condition the range is 0.32 to 1.00.
- §4.7 says the Pythia measurement used 1,024 Wikipedia pages. Two of the twelve cells of Table 5
  did (70M and 1.4B at the final step). The other ten used 512.
- §4.2 "4–6× better" for the saturating curve is on seeds 2 and 3 (4.3 and 6.4). The printed
  equation is the four-seed fit, where the ratios are 5.4 and 8.1.
- §4.4 prints the design effect minus 1 of a sequence at three lengths (0.03, 0.07, 0.11) from
  seed 0. The three-seed means are 0.036, 0.070 and 0.113.
- Summary item 10 says the GRPO design effect "stays within 1.02" after 16 steps on stale
  rollouts. The primary reading is 1.016 and its interval reaches 1.028. The mean-token weighting
  reads 1.021.

**Printed in the note and not checkable here**

- §3: summed per-example gradients match the batch gradient to 5·10⁻⁷. This needs the model.
  `check_grads.py` in the `MB-01` folder is the check.
- §4.6 and Summary item 7: 0.078 (0.076–0.081) and 0.604 come from `MB-16`, an experiment on
  pool size whose main results belong to the companion note, which is not published.
- §4.8: the pilot correlations behind the 124M bands (0.051, 0.054, 0.032, 0.034). The bands
  built from them are in `MB-29`'s summary and are checked.
- §4.9: "about 13% remains inside the blocks". The computation was not kept.
- §4.10: the 3B GRPO run's accuracy (0.903), and the sixth of `MB-27`'s six preconditions.

---

## What is and is not in this repository

- **In:** the experiment folders the note's numbers come from (`experiments/`), the shared code
  (`src/mbde/`), three post-hoc scripts the note cites (`analysis/`), and the note.
- **Not in:** model checkpoints, per-example gradients, and the generated and source text. WikiText
  and PG-19 are public datasets and are not redistributed here. The run scripts expect them on disk.
- **Not in:** the pre-registration cards. The note's Reproducibility section mentions a `CARD.md`
  per experiment. Those are working documents and are not part of this release. Each experiment's
  locked gate is still here as code: the scorer `emit_*.py` and its `verdict.json`.
- **Not in:** experiments the note mentions only as outside its scope (`MB-09`, `MB-11`, `MB-12`,
  and the pool-size experiments `MB-15`, `MB-16`, `MB-25`, `MB-28` and `MB-31`).
- The experiment folders are a record of what ran, on one machine (an AMD Strix Halo GPU box the
  run reports call `athena`). They are not packaged to be rerun elsewhere: the scorers import a
  shared `verdict.py` that is not included, and the run scripts assume that machine's job queue.
  The five claim scripts are the part meant to run for you.
- Two kinds of edit were made to the record for publication. Paths under the author's home
  directories were rewritten to relative ones (container paths such as `/data/...` and
  `$HOME/gpu-jobs/...` defaults remain), and one sentence of private notes was removed from
  each of two run reports. No number was changed.
- The published PDF matches the Zenodo file (md5 `4cc7a3db5033b75c230d7b553886deac`; the tests
  check it). `MB-33`, `MB-36`, `MB-37` and one `verdict.json` were written before the note was
  published and committed to the working repository after it.

## Cite

See [`CITATION.cff`](./CITATION.cff). Please cite the note by its Zenodo DOI.

## Licence

MIT for the code (see [`LICENSE`](./LICENSE)). The note (`paper/`) is CC BY 4.0, as on Zenodo.
