# standins

**Claim checked.** Section 4.9 of the note and Summary item 11, a negative result. Three cheap
slices of a 16M model (the output layer, the normalization layers, the last block) were tested as
stand-ins for the full-model gradient correlation. Each got one conversion factor fitted on five
Wikipedia checkpoints. None predicted the full-model value within 15% on all PG-19 conditions.

    uv run --with numpy python standins/standins.py > standins/standins_RESULTS.txt

It runs in about five seconds and exits 1 if any row is a MISMATCH. It exits 1 today (see below).

**Experiment that feeds it.** MB-10, `experiments/2026-10-05-MB-10-cheap-standins/out/`. For each
of 27 conditions there is one `.npz` table. It holds, per parameter group, the Gram matrix of 128
cluster-sum gradients and each cluster's sum of squared per-chunk norms. The 12 pilot tables are
not read.

**RAW: 55 rows.** Every correlation, conversion factor k, error, pass count and rank agreement is
recomputed from the 27 tables. The scorer's `summary.json` is used only as a cross-check: the full
correlations agree to 7e-18 and k and the rank medians agree exactly. The per-example gradients and
the saved models are not in this repository, so the tables themselves cannot be rebuilt here.
The four parameter counts are computed from the shapes in `src/mbde/model.py`, not from run output.

**SUMMARY: none.**

**NOT-HERE: 1 row.** "At step 5,000 about 13% remains inside the blocks." The audit's computation
is not committed and the text does not define the quantity. One reading is printed for information
(+12.2%).

**DIFFERS: 3 rows** (the note and the outputs disagree). All three are audit numbers whose definition is not recorded. The script
uses the definition written beside each row. The note's values are left as printed.
- Embeddings' share of gradient variance "11–26%": token and position embeddings together read
  17–32% after step 500. The token table alone reads 11–21%. PG-19 alone reads 17–26%.
- Embeddings' correlation relative to the blocks' on Wikipedia "0.80–0.88": over all 16 Wikipedia
  conditions after step 500 the top is 0.91. Over the 8 with unseen articles it is 0.804–0.875.

**Two wording points, printed as information.**
- The text defines k as the median of ρ_all/ρ_slice. The printed values are the median of
  ρ_slice/ρ_all, which is what the scorer computes.
- "Spearman 0.73–0.99 per condition" is the range of per-slice medians over the 27 conditions.
  Condition by condition the range is 0.32 to 1.00.
