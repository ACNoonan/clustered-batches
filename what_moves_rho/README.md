# what_moves_rho

Checks the note's claims about what changes the within-document gradient correlation, rho_doc:
familiarity (4.2), chunk length (4.5), generator (4.6), model size (4.7), token pairs (4.11).

    uv run --with numpy python what_moves_rho/what_moves_rho.py > what_moves_rho/what_moves_rho_RESULTS.txt

It runs in under a minute and exits 1 if any row does not reproduce. It needs numpy.

## What feeds it

| Section | Experiment | Lowest-level data read |
|---|---|---|
| 4.2 | MB-02c (seeds 2, 3), MB-02b (seeds 0, 1), MB-02 | `out/seed*/rho_by_snapshot.json`: moment sums per document set |
| 4.5 | MB-08, with inputs from MB-04 | `out/<checkpoint>/result.json`, `deff_seq_inputs.json` |
| 4.6 | MB-07 part A | `out/a/meas/*/result.json` |
| 4.7 | MB-13 | `out/*/raw.npz`: per-document sums |
| 4.11 | MB-14 | `out/<checkpoint>/pairs_s*/tables.npz`: per-table cell sums |

## What is recomputed from raw data (113 rows)

- 4.2: rho from the stored sums, the relative curve, the rank correlation, the three curve fits.
- 4.5: the formula value, both ratios and the excess per checkpoint, the cell count, the controls.
- 4.6: the pooled rho_gen and its interval, the per-generator values, the same-prompt value.
- 4.7: every cell of Table 5, the 1.4B over 70M ratio and its bootstrap interval (seed 13).
- 4.11: V, K and their bootstrap standard errors (seed 2, 2,000 draws), the gate counts.

## What rests on stored summaries of a run

- Bootstrap intervals in 4.2 and standard errors in 4.6: the per-cluster data is not committed.
- Variance ratios in 4.5 and 4.6: the per-batch draws are not committed.
- The exactness precondition in 4.11 uses the differences the run stored.

## What cannot be checked here (4 rows, NOT-HERE)

Section 4.6 and Summary item 7 quote three numbers from `MB-16`: 0.078 (0.076 to 0.081) and 0.604.
`MB-16` is an experiment on pool size whose main results belong to the companion note, which is
not published, so its folder is not in this repository.

## Where the note and the outputs disagree (1 row, DIFFERS)

Table 2 prints 3.13 exposures for the third set. The data gives 3.1352, which rounds to 3.14.
