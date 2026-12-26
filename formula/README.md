# formula: the design effect for gradients, and how well it predicts

Checks the controls of section 3, sections 4.1 (documents), 4.3 (authors and the nested formula),
4.4 (tokens and the combined equation) and Appendix A, with Summary items 1, 4 and 5.

    python formula/formula.py          # standard library only
    diff <(python formula/formula.py) formula/formula_RESULTS.txt

Experiments: `MB-01`, `MB-01b` (documents, 3 seeds x 5 checkpoints), `MB-03`, `MB-03b`, `MB-03c`
(authors), `MB-04`, `MB-05` (tokens, combined equation).

Level: every row is SUMMARY. These are gradient measurements on saved models. The checkpoints and
the per-example gradients are not in this repository, so the lowest level available is the file
each measurement run wrote per checkpoint (the correlation, its bootstrap interval, the measured
variance ratio). The script recomputes what the note derives from those files: the formula's
predictions, the misses, the ranges, the pooled values and the counts. Table 4's predictions are
checked twice, against the file written before the run (`predictions.json`) and rebuilt from the
earlier experiments' outputs.

Not checkable here: the 5e-7 agreement between summed per-example gradients and the batch
gradient (it needs the model; `check_grads.py` in the `MB-01` folder is the check), and the
book-level diagnosis beyond its printed output (the book texts are not redistributed).

Six last-digit differences between the note and the outputs are printed as `DIFFERS` on every run
and are written up in the root README.
