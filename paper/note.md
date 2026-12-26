---
title: "How many examples is a batch of correlated text worth?"
subtitle: "Measuring the design effect on language-model gradients, what it costs, and where it vanishes"
author: "Adam Noonan"
date: "12 December 2026 — working note, version 1"
---

## Summary

A minibatch gradient is an average of per-example gradients. Its variance shrinks like 1/B only if
the B examples are independent. In language-model training they often are not: several chunks of
one document, several documents by one author, or several outputs of one generator can land in the
same batch. Survey statistics has a name for the resulting loss, the *design effect*, and a formula
for nested clusters: Kish's design effect extended to three-stage sampling (Skinner 1989; Chen &
Rust 2017).

This note measures that design effect on gradients. Its correlation terms are measured on the
gradients themselves, not on inputs. Ten results and one negative result:

1. **Documents.** Two chunks of the same Wikipedia article, placed in separate sequences of one
   batch, have centred gradient correlation ρ_doc ≈ 0.055 at the end of training of a 16M-parameter
   GPT. It peaks near 0.10–0.11 early in training and roughly halves by step 5,000. This replicates
   on 3 training seeds.
2. **Agreement, not word repetition.** Splitting ρ_doc across predicted-token pairs shows that
   under a third of the same-token correlation comes from an article repeating tokens (`K` 0.299 to
   0.316 across all six trained checkpoints, `MB-14`); roughly 70% comes from the same token's
   gradients agreeing more inside one article. Late in training, different-token pairs carry a
   negative share (`V` 1.112 at step 5,000).
3. **Familiarity.** The more often the model has seen a document, the less its chunks' gradients
   agree. ρ_doc falls monotonically with exposures, to about 70% of the never-seen value by 6.5
   exposures.
4. **Authors, and the nested formula.** Chunks by the same author from different Project Gutenberg
   books have ρ_author ≈ 0.024–0.029, about 40% of same-book ρ_doc. With population correlations,
   1 + (c − 1)ρ_doc + c(d − 1)ρ_author predicts the measured variance inflation of a 4-author ×
   4-book × 4-chunk batch within 2%. The document-level correlation is heavy-tailed: in one sample
   the top 1% of books carried 79% of it.
5. **Tokens, and one combined equation.** A 127-token sequence's own design effect is 1.11 after
   training, so it is worth about 114 independent tokens. The within-sequence factor times the
   chunk-level design effect, each taken from an earlier experiment, predicted nine measured batches
   within 3.4%.
6. **Chunk length.** With context held fixed, the correlation of T averaged tokens follows a
   token-pair rule within 0.90–1.20 of its prediction. Chunks cut short sit 3–4 times above the
   rule at 16 tokens, and that excess is learned during training.
7. **Who wrote the text.** Two continuations by one generating model, on unrelated prompts, have
   correlation ρ_gen ≈ 0.008. A batch of 64 from one generator loses what 1 + 63·ρ_gen says, within
   0.5%. Two samples of one prompt correlate at 0.046–0.078.
8. **Model size.** In pretrained Pythia models, with no training of our own, ρ_doc at the final
   checkpoint is 1.73 times higher at 1.4B parameters than at 70M (0.064 against 0.037). Early in
   training the order is reversed.
9. **It costs training steps, as the formula says.** In the 16M model a batch of 64 with 8 chunks
   per article needs 16% more steps to a target loss than a shuffled batch, and 16 chunks per
   article needs 35% more, slightly less than the measured design effect predicts (`MB-06`). In a
   124M model trained from scratch the cost lands inside bands written beforehand from that
   model's own ρ_doc, at both cluster sizes and both targets: 8 × 8 trains like 46.3 shuffled
   chunks early and 50.3 late, 4 × 16 like 35.8 and 41.2, which is 23–28% and 49–60% more steps
   (`MB-29`). With 8-chunk clusters the discount on the batch size stays near 1.4 from batch size
   32 to 512 (`MB-17`); it moves with cluster size and training stage as 1 + (m − 1)ρ does. Across
    a tenfold range of learning rate the cost changes, and the formula follows it when ρ_doc is
    measured at the rate used, in three of four cells with the fourth unresolved (`MB-37`).
10. **Where it vanishes, and where it returns.** In policy-gradient training with GRPO, a prompt's
    rollouts share almost no gradient direction: the design effect of a group of 8 is 1.005
    (1.0073 without one 2-token outlier; 1.0152 even with raw reward and no group baseline), and it
    stays within 1.02 after 16 optimizer steps on stale rollouts (`MB-21`, `MB-26`). That is one
    0.5B model on one task; a variance plot in Choi et al. (2026) for a 7B reasoning model on mixed
    domains reads, by our arithmetic, as a design effect of 1.4 or more for the same quantity, so
    the absence is not general (§4.10). Switching to
    on-policy distillation (`MB-27`, Qwen2.5-0.5B student toward 3B teacher on the same rollouts)
    restores a real cluster effect: `DEFF` 1.213 (1.198–1.230) in the score-function form and 2.00
    (1.96–2.04) in the analytic full-vocabulary KL form. That variance costs training progress (`MB-30`): over 100
    updates, 64 samples drawn as 8 prompts × 8 end where 32 separate-prompt samples end, an effective
    23.7 (12.7–38.7) on the fitted ruler against 31 predicted. Three new seeds repeat it (`MB-32`:
    held-out KL +0.0069 above 64 separate prompts, +0.0024 to +0.0115), and on six seeds 16 prompts
    × 4 train like 38.6 (29.2–52.5) against 44 predicted. The cost is shown at both group sizes; the
    intervals are too wide to test how it scales with group size.
11. **No cheap shortcut, yet (negative).** Three cheap slices of the model were tested as stand-ins
    for the full correlation, each with one conversion factor fitted on Wikipedia. None carried over
    to Project Gutenberg within 15%.

The formula is not new, and neither is applying it to gradients: Yang (2026) measures the
gradient variance ratio of a whole-document window against blocks from different documents and, in
its latest version, what that costs in fine-tuning steps, and Guha (2026) fits a two-term
noise model with the training sequence as a Kish cluster of tokens (§1). What is new here is
measuring the correlations directly, as centred inner products of per-example gradients, between
examples that sit in different sequences of one batch (chunks of a document, an author's books, one
generator's outputs), showing how they move with training stage, familiarity, chunk length,
generator and model size, predicting the variance of clustered batches out of sample from them,
testing what that variance costs in training steps against bands written beforehand, and finding a
training setup where the effect is absent.

What a *pool* of several samples per prompt is worth over a whole training run is a different
question, and the single correlation measured here does not answer it. A companion note ("What is
one more sample worth?"), in preparation, covers it.

## 1. The question

Minibatch SGD averages per-example gradients g_i over a batch of B examples. If the examples are
independent draws, the batch mean has variance tr Σ / B. Large-batch training theory builds on that
1/B. McCandlish et al. (2018) derive the gradient noise scale from it and say so in one footnote:
"This is strictly true only when training examples are sampled independently from the same data
distribution." They add that their conclusions "can be altered straightforwardly to account for
correlated samples." That alteration is never made there.

Language-model batches are not independent draws. Long documents are cut into chunks. Loaders and
shuffle buffers place nearby chunks together. Some pipelines deliberately control what shares a
batch: In-Context Pretraining (Shi et al. 2023) writes that "when forming the input training
batches, we ensure the diversity among different input contexts within the same batch," without
measuring what that buys. Critical-batch-size studies count batch size in tokens or sequences and
assume independent examples (Zhang et al. 2024).

Outside language models, D'Ascenzo and Cultrera di Montesano (2026) note that loading contiguous
blocks of single-cell data is cluster sampling: if the b cells of a block shared one gradient
direction, a minibatch of m would hold m/b independent gradient signals and its variance would rise
by the factor b. They call this a heuristic upper bound, the case ρ = 1, and do not measure the
correlation, the variance or the training steps.

Two recent reports apply the survey formula to gradients, both inside one sequence. Yang (2026,
version 8, 10 December 2026) measures how much the gradient of one 16K-token window is inflated by
its 512-token blocks sharing a document, on Qwen2.5-1.5B and deepseek-coder-1.3b at one checkpoint
each. With each block scored in its full causal context the variance ratio is 1.22–1.38; with the
same blocks scored as standalone sequences it is 2.2–2.7, which by our arithmetic is a pair
correlation of 0.040–0.051, in the band of our ρ_doc. That report withdrew an earlier, larger
headline and says the standalone reading is about five times too large for long-context training.
Our chunks sit in separate sequences because that is the batch we study, and our numbers say
nothing about chunks that share one context.

Version 8 adds two things that overlap this note. The first is
a pre-registered step-cost run: Qwen2.5-0.5B, fine-tuned from released weights on arXiv papers for
190 steps at one learning rate, five seeds, with 16 whole 16K-token windows per step against 64
blocks of 4,096 tokens drawn from different windows. Grouping costs steps as if the batch were
about 19% smaller (ratio 1.227, 1.157 to 1.298), against 1.304 (1.259 to 1.355) predicted from the
gradients; its pre-registered agreement test was inconclusive and the report labels the result
direction only. The batch size is calibrated from one half-batch arm. Its pre-registration says
the result "does not speak for training from scratch or for other scales". Our §4.8 is the
complementary case: training from scratch at 16M and 124M parameters, chunks in separate
sequences, a ladder of four or five shuffled batch sizes, two cluster sizes, three learning
rates, and bands locked from ρ measured before the runs. The second is an exploratory check of
AdamW's scaling, which lowers its ratio from 1.303 to 1.141 and 1.089 with the second-moment
estimate taken after 24 and 48 steps of one seed. That agrees in direction with our §6 result in
the transformer blocks (`MB-36`). The two numbers are different quantities and should not be
compared.

Guha (2026), posted the day before this revision, writes batch gradient noise as a per-token term
that averages away with sequence length plus a floor from correlated tokens, names it "the
classical design effect of cluster sampling (Kish, 1965)" with the sequence as the cluster, and fits
it to batch-mean gradient variance at sequence lengths of 256 tokens and above in 125M to 1B models.
Guha's correlation is a fitted ratio of two variance terms and is not measured between examples.
That paper also reports that its 1/B law breaks at batches of 128 and above, by 5–25%, and
attributes it to sequences in one batch sharing a source: "This is the design effect of §3.1 again,
now with the batch as the cluster", adding "We have not isolated the cause, which would require
re-measuring on shuffled held-out sequences." The correlation between sequences of one batch,
measured on held-out documents with a shuffled reference, is the subject of this note. Guha's
batch-size rule "has not yet been checked in end-to-end training."

Other work touches one piece of this each, and none measures the correlation on gradients of
examples in separate sequences.

*The same formula elsewhere.* Bay and Yearick (2026) apply Kish's design effect to repeated sampling
from one model at test time, n / (1 + (n − 1)ρ) with a ceiling of 1/ρ; their ρ is the correlation
between the correctness of two attempts on one prompt. Kazdan et al. (2026) derive an effective
sample size for documents that share a latent, with ρ a share of centred gradient energy, and do
not estimate ρ. Xu et al. (2022) bound block-shuffled SGD with a factor that is 1 for fully shuffled
data and the block size when a block's samples are identical; they treat it as an assumed constant
and never estimate it. Zhou et al. (2026) decompose the error of the GRPO gradient into a
prompt-sampling term of order 1/B, a within-prompt term of order 1/(BG) and a remainder, assuming
a prompt's G outputs are independent given the prompt.

*Correlated gradients, observed or conjectured.* Hoffer et al. (2019) build batches from augmented
copies of each image and report a median gradient correlation between an image and its copy of
0.99 at initialisation, 0.56 after 5 epochs and 0.13 after 93, in a ResNet on CIFAR-10. That fall
over training has the direction of our §4.1. Everett and Qiu (2026) conjecture in an appendix that
tokens within a sequence are more correlated than tokens from different batch elements, propose
comparing factorisations of batch size and length at matched tokens, and leave it untested.

*The step ruler.* Merrill et al. (2025) measure the critical batch size on OLMo by branching from
checkpoints and comparing loss after a fixed token budget, which they call the dual view of
measuring steps to a target loss. They find it starts near zero, grows quickly, and plateaus. Our
§4.8 reads the cost at an early and a late target.

*Generators.* Schaeffer et al. (2026) find that responses to different prompts are as alike in
embedding space when one model wrote both (median cosine 0.111) as when different models did
(0.109), a text-level prior for the small ρ_gen of §4.6. Schaffelder and Gatt (2025) fine-tune on
responses from one generator or from four and find less narrowing of the output distribution with
four; they say they cannot fully isolate source diversity.

*Rollouts and distillation.* Zhao et al. (2026) compare on-policy distillation with one and eight
rollouts per prompt at 64 prompts per update, describe the final results as closely matched, and
note that this holds prompts and updates fixed while generation cost grows eightfold. Our §4.10
holds the number of samples per update fixed instead. Wang, J. et al. (2026) report that
distillation on four prompts reaches the same mathematics score as distillation on 3,840, and note
that fixing the number of prompts does not fix the token or compute budget. Tian et al. (2026)
run up to 1,024 updates on one batch of rollouts drawn from a frozen policy, which is the staleness
that `MB-26` probes.

So the question is: when a batch holds m examples from one cluster, how much less is it worth, and
does that depend on the model, the training stage and the data?

## 2. The design effect for gradients

For B examples in clusters of m, with all within-cluster pairs equally correlated at ρ, the
variance of the batch mean inflates by Kish's design effect

$$\mathrm{DEFF} = 1 + (m-1)\,\rho ,$$

so the batch behaves like B / DEFF independent examples drawn from the same per-example distribution.

For gradients, the correlation has to be defined on the vectors being averaged, and centred. Let
M² be the mean squared norm of a per-example gradient, c the mean inner product of two gradients
from the same cluster, and G the mean inner product of two gradients from different clusters
(which estimates ‖μ‖², the squared norm of the mean gradient). Then

$$\rho = \frac{c - G}{M^2 - G}$$

is the trace-level intraclass correlation. The centring matters. Two *independent* examples already
have inner product ‖μ‖² in expectation, so an uncentred ratio would report correlation where there
is none. At initialisation G/σ² ≈ 0.22 in our model, so the uncentred version would be badly wrong.

**Nested clusters.** A batch of A authors × d documents × c chunks has two kinds of correlated pair.
Each chunk has c − 1 partners in its own document, at total correlation ρ_doc. It has c(d − 1)
partners in its author's other documents, at correlation ρ_author. Then

$$\mathrm{DEFF} = 1 + (c-1)\,\rho_{\mathrm{doc}} + c\,(d-1)\,\rho_{\mathrm{author}} .$$

This is the equal-weight, equal-size three-stage design effect (Skinner 1989). Chen & Rust (2017)
generalise it to unequal weights and sizes, and with equal weights and sizes their §4 formula
reduces to this expression. A simulation with known correlations
(`analysis/sim_nested_deff.py`) recovers the formula within 0.3%. Dropping the author term
mispredicts by more than 10% whenever ρ_author > 0.

The multiplier c(d − 1) is why a weak author correlation can matter. With c = d = 4, the author term
is 12·ρ_author against the document term's 3·ρ_doc.

**Tokens within a sequence.** A sequence of T tokens is not a cluster of equally correlated members.
It is an ordered series. If two tokens Δ positions apart have gradient correlation ρ_tok(Δ), the
sequence's own design effect is the autocorrelated-series form

$$\mathrm{DEFF}_{\mathrm{seq}}(T) = 1 + 2\sum_{\Delta=1}^{T-1}\Bigl(1-\frac{\Delta}{T}\Bigr)\rho_{\mathrm{tok}}(\Delta) .$$

**Combining the levels.** The chunk-level correlations above are between *chunk-mean* gradients,
whose variance is the per-token variance times DEFF_seq(T)/T. So, relative to the same number of
independent tokens, the two levels multiply, and a batch of B sequences of T tokens is worth

$$N_{\mathrm{eff}} = \frac{B\,T}{\mathrm{DEFF}_{\mathrm{seq}}(T)\,\bigl[\,1 + (c-1)\,\rho_{\mathrm{doc}} + c\,(d-1)\,\rho_{\mathrm{author}}\bigr]}$$

independent tokens.

## 3. How it was measured

**Model.** A 16M-parameter GPT: 4 layers, 4 heads, width 256, context 128, tied embeddings, GPT-2
BPE. It is trained with AdamW (lr 3·10⁻⁴, cosine decay) for 5,000 steps at B = 64 sequences of 128
tokens. Each sequence is one chunk of one document, so no token attends across a document boundary.
Training batches are ordinary shuffled batches. The clustered batches below are used only to
*measure* the model at frozen snapshots.

**Corpora.** For documents: WikiText-103, split into 28,472 articles. A held-out pool of 1,352
articles is never trained on and is the only measurement pool. For authors: PG-19 books with one
parsed author. Volumes and editions are merged into works, and name variants are merged
conservatively. 120 held-out authors × 8 works are never trained on.

**Per-example gradients.** These use `torch.func` (`vmap` over `grad`), one cluster at a time. Each
cluster is reduced to its gradient sum and its examples' squared norms, which is all that c, M² and
G need. ρ comes with a cluster-bootstrap 95% interval. The per-example gradients sum to the ordinary
batch gradient to a relative error of 5·10⁻⁷.

**Measured design effect.** For each batch type, K = 300–3,000 batch-mean gradients are drawn, and
the trace variance is divided by that of a reference batch. The reference has the same per-example
marginal (unit drawn uniformly *with replacement*, then a chunk) but no clustering.

**Controls, each of which can fail.**

- *Identical copies.* 8 chunks × 8 copies must give ρ = 1 and a measured DEFF of 8. A missing
  self-pair correction gives ρ ≈ 1.15. A reference batch with the wrong marginal gives DEFF ≠ 8.
- *Random groups.* Groups of 8 chunks from 8 different documents must give |ρ| < 0.01. Missing
  centring gives ≈ 0.22 at initialisation.
- *Prediction against measurement.* The measured DEFF must match 1 + (m − 1)ρ. For a single cluster
  level this is an identity in expectation, so it checks the code, not a hypothesis.

Every experiment was pre-registered with a locked gate before it ran. Two runs were voided by their
own controls (Appendix A).

**Later experiments use three more substrates.** (i) Generated text: continuations of held-out
WikiText openings by eight open models and the human source, 984 prompts × 2 samples, screened for
short, looping and markup text (§4.6). (ii) Pretrained models: the public Pythia checkpoints at 70M,
160M, 410M and 1.4B parameters and three training steps each, measured on Wikipedia pages newer
than their training data and on detokenised WikiText, with no training of our own (§4.7). (iii)
Policy-gradient rollouts: Qwen2.5-0.5B-Instruct on GSM8K, 512 prompts × 8 sampled rollouts, with
per-rollout gradients reduced to random-projection sketches whose cosines match the full gradients
within 0.0044 (§4.10). Training-speed experiments (§4.8) train the 16M model with clustered batches
and read the cost off a calibration ladder of shuffled batches. One of them (`MB-29`) repeats that
design on a 124M-parameter GPT (12 layers, 12 heads, width 768, context 128) trained from scratch
on WikiText-103 with the same held-out pool, AdamW at lr 3·10⁻⁴ with 100 warmup steps, in bf16.

## 4. Results

### 4.1 Document level and training stage

Table 1 gives ρ_doc for 8 articles × 8 chunks in separate sequences, never-seen Wikipedia, across
training (`MB-01`, `MB-01b`).

| step | val loss | seed 0 | seed 1 | seed 2 | measured DEFF, seed 0 |
|---|---|---|---|---|---|
| 0 | 10.87 | 0.077 | 0.074 | 0.076 | 1.52 |
| 100 | 6.98 | 0.109 | 0.109 | 0.102 | 1.71 |
| 500 | 5.93 | 0.074 | 0.077 | 0.076 | 1.51 |
| 1,500 | 5.22 | 0.061 | 0.061 | 0.059 | 1.42 |
| 5,000 | 4.72 | 0.055 | 0.056 | 0.054 | 1.37 |

The correlation is clearly above zero throughout: the CI lower bound clears 0.05 at 4 of 5 snapshots
in every seed. A batch of 64 sequences therefore behaves like 37 (step 100) to 47 (step 5,000)
independent ones.

The correlation peaks at step 100, roughly where the model has learned unigram statistics, then
falls by 1.9–2.0× by step 5,000. The pre-registered "halves" bar was 2×, and the pooled ratio is
1.94. The early peak is plausibly the point where the generic part of each gradient has been learned
and the article-specific part (topic, names) dominates. That reading is an inference, not tested.

In the transformer blocks, ρ_doc sits above the embedding table's from step 500 on, so the shared
signal is not only shared rare words.

### 4.2 Familiarity

Four sets of 200 training articles were fed at 1, 2, 4 and 8 chunks per batch, giving 0.8–6.5
exposures by the end. ρ_doc was measured in each set and in never-seen articles, inside the same
model. Table 2 gives ρ_doc at step 5,000 relative to never-seen articles (`MB-02c`, seeds 2 and 3;
pooled with seeds 0 and 1 from `MB-02b`).

| exposures | 0 | 0.79 | 1.58 | 3.13 | 6.50 |
|---|---|---|---|---|---|
| seeds 2, 3 | 1.000 | 0.947 | 0.827 | 0.767 | 0.709 |
| four seeds | 1.000 | 0.936 | 0.812 | 0.758 | 0.697 |

The fall is monotone in every seed (Spearman −1.0). The 6.5-exposure set sits below never-seen with
disjoint intervals in every seed. A floor-plus-exponential fits 4–6× better than a single exponential
or a hyperbola:

$$\rho_{\mathrm{doc}}(e) \approx \rho_{\mathrm{doc}}(0)\,\bigl[0.68 + 0.32\,e^{-e/2.2}\bigr],$$

with e the number of exposures. About a third of the correlation goes within a few exposures, and
two-thirds stays at least to e = 6.5. With five doses and one model size, the fit is a sketch.

The held-out articles were never trained on, so the earlier decline over training (Table 1) is not
memorisation. It is general learning, and familiarity with a specific document adds a further,
document-specific drop.

![**Figure 1.** ρ_doc at step 5,000 against the number of times the measured articles were seen in training (`MB-02c`). Bars are 95% intervals; the two lines are two seeds.](fig/familiarity.svg)

### 4.3 Authors, and the nested formula

On PG-19, with the arms drawn from held-out authors, correlations were first estimated from 64
clusters per arm (`MB-03b`, seeds 2 and 3). ρ_author's interval cleared 0.01 at every snapshot, and
ρ_doc sat above ρ_author at step 5,000. The nested batch, however, measured DEFF 1.88–2.04 against a
predicted 1.37–1.45.

A diagnosis over all 960 held-out books traced the gap to one file. PG-19's copy of Louis Tracy's
*The Terms of Surrender* (id 41859) is 61% null bytes. Its chunks are identical runs of `\x00`, with
an excess within-book covariance 162× the per-chunk variance. It was the only one of 2,784
downloaded works with more than 0.1% null, control or replacement characters.

Even without it, the document-level correlation is heavy-tailed. Verse and scripture (*Moby-Dick*,
*The Tempest*, *The Song of Hiawatha*, the Weymouth New Testament, Dante) carry excess covariance
about ten times a typical book's. A 64-book sample usually misses them: its median is 0.066 and its
95th percentile 0.69, while the population mean, with the corrupt file in, is 0.22.

The clean test (`MB-03c`) re-measured the same four saved models with the corrupted book's author
removed, estimating ρ over every book (952) and every author (119). Table 3 gives the results.

| checkpoint | ρ_doc | ρ_author | measured DEFF (4×4×4) | predicted 1 + 3ρ_doc + 12ρ_author | miss |
|---|---|---|---|---|---|
| seed 2, step 1,500 | 0.066 | 0.029 | 1.518 ± 0.014 | 1.546 | −1.8% |
| seed 2, step 5,000 | 0.064 | 0.024 | 1.471 ± 0.010 | 1.479 | −0.5% |
| seed 3, step 1,500 | 0.071 | 0.029 | 1.527 ± 0.014 | 1.555 | −1.8% |
| seed 3, step 5,000 | 0.067 | 0.025 | 1.504 ± 0.010 | 1.500 | +0.3% |

The single-level batches also match: same-book within 3% of 1 + 7ρ_doc, same-author within 2% of
1 + 7ρ_author. Removing the one file cut the same-book measurement's block standard error from
0.30–0.47 to 0.004–0.016.

### 4.4 Tokens within a sequence, and the combined equation

On the saved Wikipedia models, with no retraining, per-token gradients were taken at many positions
of held-out sequences (`MB-04`, `MB-05`). The reference for a sequence is a batch of the same size
with one token per sequence at the same positions.

A 127-token sequence has design effect 1.44 untrained, 1.22 at step 500 and 1.11 at step 5,000, the
same in all three seeds, so after training it is worth about 114 of its 127 tokens. The effect
grows with length, slowly: after training, DEFF − 1 is 0.03, 0.07 and 0.11 at T = 16, 64 and 127.
A cluster model extrapolated from the 16-token window would predict 1.3–1.9.

Guha (2026) reports a within-sequence floor that grows during training, where this design effect
falls. The two are different quantities: Guha's is fitted at sequence lengths of 256 and above in
125M to 1B models on packed sequences, and leaves out early checkpoints where the fitted floor is
not positive, which is where our 1.44 sits. Our numbers are for a 128-token context, a 16M model and
steps 0 to 5,000, and should not be read beyond that. For scale, the pair correlation Guha's fits
imply (one over the critical length, our arithmetic) is 0.0004–0.0006 on web documents and 0.007 on
books, the same order as ours below, from a different estimator.

Per-pair token correlations are small, 0.001–0.005, about a tenth of ρ_doc. Sampling 64 contiguous
positions in 512 sequences per checkpoint, the correlation at lags 1–4 exceeds that at lags 33–63
by 0.0014 ± 0.00015, pooled over nine independently sampled checkpoints. The fade is learned. At
steps 0 and 100 the difference is zero or slightly negative (−0.0004 ± 0.0005 and −0.0009 ± 0.0004).
From step 500 on it is positive at every checkpoint, by 2.6–5.9 standard errors.

Table 4 tests the combined equation out of sample. A batch of 4 articles × 4 chunks × 127 tokens was
measured against 2,032 independent tokens. Its prediction, DEFF_seq(127)·(1 + 3ρ_doc), was written
down beforehand from `MB-04`'s sequence factor and `MB-01`/`MB-01b`'s ρ_doc on the same checkpoints.

| checkpoint | measured | predicted | miss | chunks only | tokens only |
|---|---|---|---|---|---|
| seed 0, step 0 | 1.757 | 1.774 | −1.0% | 1.231 | 1.442 |
| seed 0, step 100 | 1.696 | 1.756 | −3.4% | 1.327 | 1.324 |
| seed 0, step 500 | 1.481 | 1.485 | −0.3% | 1.222 | 1.215 |
| seed 0, step 1,500 | 1.368 | 1.365 | +0.2% | 1.182 | 1.156 |
| seed 0, step 5,000 | 1.280 | 1.296 | −1.2% | 1.165 | 1.112 |
| seed 1, step 1,500 | 1.384 | 1.378 | +0.4% | 1.182 | 1.166 |
| seed 1, step 5,000 | 1.289 | 1.300 | −0.8% | 1.167 | 1.113 |
| seed 2, step 1,500 | 1.356 | 1.364 | −0.6% | 1.178 | 1.158 |
| seed 2, step 5,000 | 1.293 | 1.294 | −0.1% | 1.162 | 1.113 |

Eight of nine land within 1.2% and all nine within 3.4%. Counting only the chunk level, or only the
token level, undershoots by 10–43%. The run cannot tell multiplying from adding, because the two
differ by only 1–6% at these values.

![**Figure 2.** The combined equation out of sample (`MB-05`). Each blue point is one of nine checkpoints: the variance ratio of a 4 × 4 × 127 batch predicted from correlations measured elsewhere, against the ratio measured on held-out batches. Grey points use the chunk term or the token term alone.](fig/formula.svg)

### 4.5 Chunk length

Every chunk-level number so far is for 127 predicted tokens. `MB-08` asked whether ρ_doc at other
lengths follows from token pairs. If r′ is the correlation between single-token gradients of two
chunks of one document, then the correlation of two chunk means of T tokens should be
T·r′ / DEFF_seq(T): T times the pair correlation, divided by each chunk's own within-sequence factor.

With context held fixed (tokens spread evenly over a full 128-token chunk), the measured
correlation over this formula is 0.90–1.07 at 16 tokens and 0.99–1.20 at 64, inside the
pre-registered 0.75–1.33 band on 6 of 6 trained checkpoints.

Chunks that are cut short behave differently. A 16-token chunk, whose tokens all have little
context, reads 0.028–0.031 against a formula of 0.007–0.009, an excess of 3.2–4.4 times. At 64
tokens the excess is 1.3–1.6. The excess is learned: on seed 0 it is 1.07, 1.06, 2.00, 3.56 and
4.43 at steps 0, 100, 500, 1,500 and 5,000. In absolute terms a short chunk still correlates less
than a long one (0.028–0.030 at 16 tokens against 0.050–0.053 at 127 after training).

Controls held in all 36 cells: identical copies read 7.94–8.12 against 8, and random groups read
|ρ| ≤ 0.0016 on trained checkpoints. The model has a 128-token context, so anything about
2,048-token chunks remains an extrapolation.

### 4.6 Who wrote the text

Generated training text adds a level the corpora above do not have: the model that wrote it.
`MB-07` (part A) took two plain continuations by one generator on *unrelated* prompts and measured
their gradient correlation in the 16M Wikipedia model, for eight generators and the human source.

Pooled over generators at step 5,000, ρ_gen is 0.0084 (95% interval 0.0080–0.0088), nearly the same
in three training seeds. It is small per pair, but a batch drawn from one generator has 63 partners
per example: such a batch of 64 has measured variance ratio 1.536 against 1 + 63·ρ_gen = 1.529.
This is the first test here of the linear form at 63 partners.

Generators differ: from −0.008 (`mistral_7b`) to 0.020 (`gemma3_4b`), with human text at −0.011 to
−0.016. In both two-size families the smaller model is the more clustered. These values are for
text with punctuation spacing normalised. On raw text the per-generator values follow spacing
conventions (0.094 for `gpt2`, −0.026 for `gemma3_12b`) and are not a measure of style.

Two continuations of the *same* prompt correlate at ρ_prompt = 0.046 in the Wikipedia model. In a
model trained on such continuations, the same-prompt correlation is 0.078 (0.076–0.081), and it is
0.604 when the samples also share a 64-token stem (`MB-16`). The sampling-temperature arm was
uninformative: text at T = 1.3 was token salad that the screen accepted.

### 4.7 Model size

`MB-13` measured ρ_doc in the public Pythia models, with no training of our own, on 1,024 Wikipedia
pages newer than the models' training data. Table 5 gives ρ_doc by size and training step.

| size | step 1,000 | step 10,000 | step 143,000 (final) |
|---|---|---|---|
| 70M | 0.079 | 0.081 | 0.037 |
| 160M | 0.060 | 0.067 | 0.025 |
| 410M | 0.055 | 0.057 | 0.043 |
| 1.4B | 0.056 | 0.055 | 0.064 |

At the final checkpoint the ratio of the 1.4B model's ρ_doc to the 70M model's is 1.73 (1.63–1.85).
The pre-registered claim, and both predictions recorded before the run, said it would fall. The rise is in the
transformer blocks (ratio 3.59); the embeddings alone fall (0.47). The order flips during training:
at steps 1,000 and 10,000 bigger models read lower, and by the end the small models' correlation
has halved while the largest model's has risen. The four sizes are not monotone at the end (160M is
lowest). Detokenised WikiText gives the same ratio, 1.65. An earlier version of Yang (2026) reported
the same direction between 410M and 1.4B on four other corpora; version 7.1 dropped
the Pythia models and lists that comparison as not remeasured, so it is not independent support.

So clustering does not fade with scale in the range measured: the largest model has the highest
same-document correlation, 0.064, about what the 16M model has late in training.

![**Figure 3.** ρ_doc on never-seen Wikipedia by Pythia model size, at three training steps (`MB-13`). Bars are 95% intervals.](fig/model-size.svg)

### 4.8 What it costs in training steps

Everything above is about gradient variance. `MB-06` tested whether variance converts to training
speed. The 16M model was trained with clustered batches of 64 sequences, and each run was read as
the *shuffled* batch size that needs the same number of steps to a target validation loss, using a
per-seed calibration ladder of shuffled batches at B = 16–64.

| batch of 64 | behaves like, early target | band from measured DEFF | behaves like, late target | band |
|---|---|---|---|---|
| 8 articles × 8 chunks | 45.6 (42.8–48.4) | 34.1–45.8 | 49.1 (47.1–51.1) | 34.1–47.5 |
| 4 articles × 16 chunks | 35.8 (34.2–37.3) | 22.1–34.1 | 38.5 (38.0–39.0) | 22.1–36.3 |

All four intervals exclude 64. In steps to the late target, a shuffled batch takes 5,062, 8 chunks
per article takes 5,872 (16% more) and 16 per article takes 6,854 (35% more). Three of the four
means sit 1.6–2.2 sequences above their bands, so clustering costs slightly less than the measured
design effect says. Read back as a correlation, the two cluster sizes agree with each other: 0.053–
0.058 at the early target and 0.043–0.044 at the late one, against a measured ρ_doc of 0.055 and
0.051. Two controls recovered known answers: 40 chunks × 2 copies read 40.2, and random groups read
64.4 and 65.8.

`MB-29` repeated the design on a 124M-parameter GPT trained from scratch (27 runs, 3 seeds, one
learning rate). Its bands were locked before the run, from ρ_doc measured on that model's own pilot
checkpoints at steps 1,500 and 6,000 (0.051 and 0.054 for clusters of 8 and 16 at step 1,500; 0.032
and 0.034 at step 6,000). The ladder was shuffled batches of 24, 32, 48 and 64.

| batch of 64 | behaves like, early target | band, locked | behaves like, late target | band, locked |
|---|---|---|---|---|
| 8 articles × 8 chunks | 46.3 (45.7–46.9) | 45.7–48.6 | 50.3 (49.1–51.6) | 45.7–54.1 |
| 4 articles × 16 chunks | 35.8 (35.6–36.1) | 33.8–38.2 | 41.2 (40.3–42.1) | 33.8–47.0 |

All four means sit inside their bands and all four intervals exclude 64. In steps, 8 chunks per
article costs 28% more to the early target and 23% more to the late one; 16 per article costs 60%
and 49% more. Read back as a correlation, the two cluster sizes again agree with each other and
with the measurement: 0.055 and 0.052 at the early target against 0.051 and 0.054 measured, and
0.039 and 0.037 at the late target against 0.032 and 0.034 measured at step 6,000 (the run to the
late target passes through the higher early values). The controls recovered known answers: 40
chunks × 2 copies read 39.8 and 39.6, and random groups read 63.7 and 64.1.

The batch behaves like nearly the same number of chunks at both model sizes (46.3 against 45.6
early for 8 × 8, 35.8 against 35.8 for 4 × 16), and the 124M model pays more steps for it: halving
its shuffled batch from 64 to 32 costs 1.76 times the steps early and 1.90 times late, against 1.48
and 1.63 in the 16M model, so the same lost batch size is a larger share of its training. The late
bands are wide (8.4 and 13.2 chunks) because ρ_doc falls during training, so the early target is
the sharper test. The two runs' bands were built differently: `MB-06`'s span five checkpoints from
step 0 to 5,000, and these span two (steps 1,500 and 6,000) with ρ_doc taken at the ends of its 95%
intervals, so "inside the band" here and "1.6–2.2 above the band" there are not the same test.

`MB-37` repeated the 8 × 8 cell in the 16M model at learning rates of 10⁻⁴ and 10⁻³, a tenfold range
around the 3·10⁻⁴ every other run uses (43 runs, 3 seeds a cell). At each rate three pilot runs set
the two targets and gave ρ_doc, and the bands were locked from that rate's own ρ_doc before the
clustered runs.

| rate, target | ρ_doc at that rate | band, locked | 8 × 8 behaves like |
|---|---|---|---|
| 10⁻⁴, early | 0.070 | 40.6–45.5 | 44.8 (44.3–45.4) |
| 10⁻⁴, late | 0.062 | 40.6–47.0 | 46.6 (46.4–46.7) |
| 10⁻³, early | 0.059 | 43.6–47.0 | 46.8 (46.3–47.3) |
| 10⁻³, late | 0.053 | 43.6–48.5 | 50.8 (47.1–54.5) |

Three of the four means sit inside their bands. The fourth, 10⁻³ at the late target, sits 2.4
chunks above its band with an interval that overlaps it, so that cell is unresolved. The cost of
clustering is not one number across learning rates: ρ_doc falls as the rate rises, and the batch
behaves like more chunks (44.8, 45.6 and 46.8 early at the three rates; 46.6, 49.1 and 50.8 late).
The intervals at 10⁻⁴ and 10⁻³ do not overlap at either target. The formula follows that move when
it is given ρ_doc measured at the rate used. At 10⁻⁴ a smaller shuffled batch costs few extra steps
than at the other rates, so the behavioural batch size there is read off a flatter curve. Late readings sit on the high side of the formula at two of the three rates,
which we noticed after the result.

`MB-17` asked whether the cost fades as the batch grows past the critical batch size, as the noise
formula of McCandlish et al. (2018) predicts. With 8-chunk clusters at every size:

| batch size | shuffled steps | extra steps when clustered | noise formula's prediction | implied discount on B |
|---|---|---|---|---|
| 32 | 2,143 | 21.1% | 25.5% | 1.37 |
| 128 | 1,115 | 15.7% | 12.1% | 1.40 |
| 512 | 726 | 9.8% | 3.9% | 1.42 |

The cost does shrink, but less than the formula says: the ratio of the cost at 512 to the cost at
32 is 0.46 (0.42–0.51) against a predicted 0.15. Read off the shuffled ladder directly (a post hoc
reading, not pre-registered), a clustered batch of B costs what a shuffled batch of B/1.4 costs at
every size, so at a given cluster size and target the cluster is a fixed discount on the batch size
and the misfit belongs to the two-parameter step formula, which the ladder itself does not follow
past B = 128. The discount is the design effect, so it is not one number: at B = 64 in the 124M
model it reads 1.38 for clusters of 8 and 1.79 for clusters of 16 at the early target, and 1.27 and
1.55 at the late one (`MB-29`).

![**Figure 4.** What a clustered batch of 64 is worth in training steps. Each row is one cell: the shuffled batch size that reaches the target loss in the same number of steps, for three seeds, against the band predicted from ρ_doc and locked before the run. The 16M bands of `MB-06` span five checkpoints and are wider by construction.](fig/step-cost.svg)

### 4.9 A cheaper stand-in: a negative result

Every correlation above needs per-example gradients of the whole model, which does not scale. `MB-10`
asked whether a cheap slice of the model could stand in. The correlation was computed separately on
25 parameter groups, on 15 saved models and 27 conditions. Each candidate got one conversion factor
k, the median of ρ_all/ρ_slice over five Wikipedia checkpoints. It then had to predict ρ_all within
15% on 22 conditions it had not seen: other seeds (4), articles of different familiarity (10), and
PG-19 at document and author level (8).

| stand-in | k | other seeds | familiarity | PG-19 | reads |
|---|---|---|---|---|---|
| output layer, forward pass only | 1.34 | 4/4 | 5/10, +2% to +30% | 0/8, −48% to −67% | fails |
| normalization layers (4,608 parameters) | 2.02 | 4/4 | 10/10, within 5.5% | 3/8, +9% to +22% | Wikipedia only |
| last transformer block | 1.32 | 4/4 | 9/10 | 0/8, −21% to −54% | Wikipedia only |

No pre-registered stand-in carried over to the second corpus. The output layer, the only candidate
that needs no backward pass, falls less with familiarity than the full model does and reads a half
to a third of the expected value on PG-19. The normalization layers come closest. They follow seeds
and familiarity within 8% on 0.03% of the parameters, and read 9–22% high on PG-19.

Three qualifications come from an independent audit of the result files.

- The normalization layers' miss is a near-miss, and it depends on the calibration set. Their ratio
  to the full model is 1.60 and 1.45 at steps 0 and 100, and 2.0–2.2 afterwards. Fitted on steps
  500–5,000 only, k = 2.10 and the same stand-in passes 21 of 22. That refit was made after seeing
  the test conditions.
- The four MLPs together (2.1M parameters) pass 22 of 22 with k = 0.926, and are within −3% to +11%
  on PG-19. This slice was computed but was not a pre-registered candidate, so it is an observation
  and needs its own test. It is also not cheap: it is 13% of the model.
- The corpus offset is only partly an embedding effect. ρ_all is exactly the variance-weighted sum
  of the groups' ρ. The embedding table holds 11–26% of gradient variance after step 500, about the
  same on both corpora, but its ρ relative to the blocks' is 0.80–0.88 on Wikipedia against
  0.35–0.48 on PG-19. That accounts for the offset at step 1,500. At step 5,000 about 13% remains
  inside the blocks.

The PG-19 conditions use models trained on PG-19, so the run cannot say whether the offset belongs
to the text or to the model trained on it.

Gray et al. (2024) show that the normalization layers' gradient noise scale tracks the whole
model's over one training run. Our result is consistent with that within a corpus (the
normalization layers follow seeds and familiarity) and adds that the conversion does not carry to
a second corpus.

Every model-based slice ranks documents much as the full model does (Spearman 0.73–0.99 per
condition). Flagging degenerate documents therefore does not need the full gradient. A text-only
score, TF-IDF overlap between chunks, ranks them weakly: median Spearman 0.52, and 0.29 on PG-19.

### 4.10 Where it vanishes and where it returns: GRPO rollouts vs. on-policy distillation

Group-based policy-gradient methods such as GRPO (Shao et al. 2024) sample G rollouts per prompt
and weight each by its advantage within the group. Whether a group's rollouts should share one
optimizer step is a placement question of the kind this note asks. By analogy with §4.6, where two
samples of one prompt correlate at 0.05–0.08, one would expect a group of 8 to lose a quarter to a third
of its worth.

It does not (`MB-21`). On Qwen2.5-0.5B-Instruct, over 380 GSM8K groups of 8 that contain both right
and wrong answers, the design effect of the advantage-weighted gradient is 1.005 (0.9996 to 1.0148):

| weighting | ρ between rollouts of a prompt | DEFF at G = 8 |
|---|---|---|
| raw gradient of the log-probability | −0.0003 | 0.998 (0.997–1.008) |
| GRPO (advantage over group std) | +0.0007 | 1.005 (1.000–1.015) |
| Dr. GRPO (mean-centred only) | +0.0010 | 1.007 (0.999–1.018) |
| token-level loss, either advantage | +0.0011 to +0.0013 | 1.007–1.009 |

A post-hoc re-read of the saved `MB-21` sketches (2026-11-30, `analysis/mb21_posthoc.py`) caught one
2-token rollout in mixed group 67 (GSM8K 3320) that inflated mean-token gradient norms (`M²` 1,057 vs.
180 for `g`, 272 vs. 162 for `u_std`). Removing that group raises the primary correlation by about a
third (`ρ` 0.00104 vs. 0.00067) without moving the verdict: `DEFF_u` becomes 1.0073 (0.9983–1.0158),
matching the token-sum weightings (1.0072 and 1.0086). Crucially, weighting rollouts by raw reward
`r` with **no group baseline** still reads `DEFF` 1.0152 (1.0054–1.0239), `ρ` = 0.0022. So the
zero-sum group baseline halves an already tiny correlation; it is not what makes placement free.

For the unweighted score (`g`), the score-function identity explains why raw `ρ_g` is zero: rollouts
are drawn from the policy being differentiated, so the expected gradient of the log-probability is
zero per prompt and two rollouts are independent draws around zero. Under reward weighting, the
shared policy-gradient signal per prompt is tiny relative to per-rollout gradient variance (about 0.2
in squared norm against 86–272).

That reasoning says the effect could return once rollouts are stale, as when a trainer takes
several optimizer steps on one batch. `MB-26` tested it by moving the policy under fixed rollouts.
After 16 steps at the learning rate such recipes use (10⁻⁶; 0.54 nats of drift per rollout), the
design effect of the clipped surrogate is 1.016 (1.004–1.028), and 1.009–1.010 over the first three
stale steps. At ten times the rate, one step moves the policy 12.9 nats per rollout and siblings
share 16% of the raw gradient; a trainer that dropped the importance ratio would then read 0.864.
With the ratio in place the readings stay at 1.00–1.05. The importance ratio restores the zero
expected score.

In **on-policy distillation** (`MB-27`, confirmed 2026-11-22), the cluster effect returns decisively on
the exact same student rollouts. Using `MB-21`'s 512 GSM8K prompts × 8 samples from Qwen2.5-0.5B-Instruct
with Qwen2.5-3B-Instruct as teacher (step 0, token sum, preconditions 6/6):

| distillation loss form | ρ between student samples of a prompt | DEFF at G = 8 | effective prompts per 8 samples |
|---|---|---|---|
| score-function form (primary, tinker-cookbook default) | 0.0305 | 1.213 (1.198–1.230) | 6.6 |
| analytic full-vocabulary KL | 0.143 | 2.00 (1.96–2.04) | 4.0 |
| raw unweighted score (control) | — | 1.005 | — |

The two distillation forms share the same prompt-level lesson (sibling inner products agree within 6%)
and differ only in token-sampling noise. `MB-27`'s initial write-up attributed the contrast with GRPO
to the zero-sum baseline; `MB-21`'s raw-reward post-hoc check (1.0152 without any baseline) withdraws
that explanation. The live, untested hypothesis separating GRPO (1.01) from on-policy distillation
(1.21–2.00) is the size of the per-prompt signal: a sparse binary sequence reward versus a dense
per-token teacher target. `MB-30` trained the student with the analytic KL loss for 100 updates, three seeds an arm, to test
whether `MB-27`'s `DEFF = 2.00` converts into lost training progress. It does:

| samples per update | held-out KL per token, updates 80–100 | effective separate-prompt samples (95%) | predicted |
|---|---|---|---|
| 16 × 1 (ruler) | 0.1480 | — | — |
| 32 × 1 (ruler) | 0.1456 | — | — |
| 64 × 1 (ruler) | 0.1355 | — | — |
| 8 prompts × 8 | 0.1458 | 23.7 (12.7–38.7) | 30.6–32.0 |
| 16 prompts × 4 | 0.1412 | 39.4 (23.9–70.9) | 43.6–44.8 |

The 8 × 8 arm ended where the 32 × 1 arm ended (0.1458 against 0.1456, seed sd 0.003), and its interval
excludes 64. The fitted straight-line ruler reads 23.7 because the ruler bends at 32; joining the three
ruler points reads 30.7, and the squared gradient norms recorded during training read 30.7 and 42.7
for the two clustered arms. ρ did not decay over the run (0.147, 0.155, 0.156 at updates 0, 30, 100).
On those three seeds the 16 × 4 arm is unresolved: its interval holds both 64 and its prediction.

`MB-32` repeated the five arms on three new seeds (3, 4, 5), with the trainer unchanged and two
readings fixed before the runs. The first uses the new seeds alone and no ruler: the 8 × 8 arm's
held-out KL minus the 64 × 1 arm's. The second reads the 16 × 4 arm on all six seeds with `MB-30`'s
ruler.

| reading | seeds | value (95%) | compared with | label |
|---|---|---|---|---|
| 8 × 8 minus 64 × 1, held-out KL | 3–5 | +0.0069 (+0.0024 to +0.0115) | 0; `MB-30` read +0.0103 | REPEATS |
| 16 × 4 minus 64 × 1, held-out KL | 3–5 | +0.0054 (+0.0009 to +0.0099) | 0 | reported |
| 16 × 4, effective separate-prompt samples | 0–5 | 38.6 (29.2–52.5) | 43.6–44.8 predicted; 64 | CONVERTS |
| 8 × 8, effective separate-prompt samples | 0–5 | 27.7 (20.5–36.8) | 30.6–32.0 predicted; 64 | reported |

So the cost at 8 samples a prompt is not an accident of three seeds, and at 4 samples a prompt (the
public default group size) a cost is now resolved. Three cautions on size. The new seeds give two
thirds of `MB-30`'s difference, and the six-seed values (+0.0086 for 8 × 8, +0.0055 for 16 × 4) are
the ones to quote. The 16 × 4 interval holds its own prediction and the 8 × 8 arm's, and the two
clustered arms differ from each other by about two standard errors, so these runs show a cost at
both group sizes and do not test that it grows with group size as 1 + (G − 1)ρ says. And the
straight-line ruler reads low because it bends at 32: joining the ruler points reads 41.9 and 33.2,
closer to the predicted 44 and 31. The first reading pools the seed spread of all five arms; on the
new seeds the 64 × 1 arm was the most variable (sd 0.0039 against 0.0025 pooled), and with only the
two arms' own spread the interval is +0.0001 to +0.0138. Limits: six seeds that vary the training
path and share one set of 256 held-out prompts, one student–teacher pair, one task, the analytic
loss only. The score-function form, which is the public default and whose measured ρ predicts a
design effect of about 1.09 at 4 samples a prompt, was not trained.

Wang et al. (2026) report the same direction in training, without a mechanism: in one bar chart,
with no numbers or seeds in the text, on-policy distillation with one rollout per prompt reaches
higher final benchmark accuracy than two or eight per prompt, which they attribute to prompt
diversity. Their text has no gradient analysis, no batch-size ladder and no statement of whether
the total number of rollouts was matched, so it gives no size for the cost. `MB-27` and `MB-30`
supply the correlation behind that observation and a cost at matched samples per update.

The nearest evidence against a cost is on accuracy. J. Wang et al. (2026) sweep the size of the
prompt pool in on-policy distillation; by our count of their released schedules, their 4-prompt run
takes 4 prompts × 64 samples at every step and their 3,840-prompt run takes 256 separate prompts,
and both score 32.55 on their maths benchmark, with one seed each and the pool size and prompt reuse
changing along with the batch. With our ρ the plain formula would call the first batch about 26
effective samples against 256, and accuracy did not move. That paper also notes that a falling KL
trace "coexists with distinct validation outcomes". `MB-30`'s result is therefore a statement about
held-out KL to the teacher over 100 updates. Accuracy was recorded but not gated: each run was
scored on the same 256 held-out prompts at update 100. Read post hoc
(`analysis/mb30_accuracy.py`), the 64 × 1 arm ended at 0.650 and the 8 × 8 arm at 0.608, a
difference of 4.2 points (95% interval 0.4 to 7.9, pooled seed sd 0.020 on 10 degrees of freedom,
p = 0.03 with no correction for the four comparisons made). The 16 × 4 arm sits between (0.622),
and across the 15 runs accuracy tracks held-out KL (r = −0.75). So accuracy points the same way as
KL at this length of training, on three seeds and one unregistered test. The same comparison on
`MB-32`'s three new seeds is the check, and its accuracy was not looked at before this was written.
On those seeds (`analysis/mb32_accuracy.py`) the 64 × 1 arm ended at 0.626 and the 8 × 8 arm at
0.594, a difference of 3.3 points (95% interval −1.1 to 7.6, p = 0.13). The direction repeats and
the new seeds alone do not exclude zero. Over six seeds the difference is 3.7 points (1.1 to 6.3),
half of it from the seeds that prompted the test, so the accuracy cost remains suggestive.

**The policy-gradient null is specific to this setting.** Choi et al. (2026, §2.2) prove that with
a baseline that depends on the prompt only, the covariance of a batch gradient of B rollouts, m per
prompt, is Σ_w/B + m·Σ_b/B, where Σ_w is the within-prompt and Σ_b the between-prompt covariance of
the per-rollout gradient. The between-prompt share tr Σ_b / (tr Σ_w + tr Σ_b) is our ρ: the mean
inner product of two rollouts of one prompt is the mean squared norm of the prompt's expected
gradient, so c − G = tr Σ_b and M² − G = tr Σ_w + tr Σ_b. Their ratio of variance at m = 8 to m = 1
is then 1 + 7ρ, our design effect. They do not estimate ρ. They plot an Adam-state proxy for
gradient variance (the sum of v̂ − m̂², which they call inexact) for OLMo-3-7B-Think-DPO at a fixed
rollout budget, with a fixed per-prompt pass-rate baseline and no group centring: eight rollouts per
prompt read above one per prompt at every step, with no numbers, seeds or intervals. Read off their
figure by us, the ratio settles near 1.4 on a maths-only mixture and 1.9 on a multi-domain mixture
by step 20, a ρ of about 0.06 and 0.13, against 0.0007–0.0023 here. So the two disagree by a factor
of 25 or more on the same quantity, in different models, tasks, baselines and instruments, and
neither measurement refutes the other: ρ may rise with domain mixture, model size or long reasoning
traces, or their proxy, which averages over successive optimizer steps, may carry policy drift. Our
closest like-for-like figure is the raw-reward reading with no baseline, 1.0152. What this note
shows is that the effect can be absent, in one 0.5B model on GSM8K, and present under distillation
on the same rollouts. It does not show that grouping is free in policy-gradient training generally.

Cheng, Huang et al. (2026) report that keeping whole groups together improves trained accuracy
(+4.5, +1.8 and +1.1 points, without seeds). Our measurements do not refute that; they say the gain
is not a trace-level per-step variance effect at these drifts. Limits: one task, one model certified
(a 3B run failed its preconditions: at accuracy 0.903 too few groups were mixed), the start of
training only, and trace-level variance over all parameters (an effect acting through a few directions
or through Adam's per-coordinate preconditioning remains untested).

Two other papers measure neighbouring objects. Bansal et al. (2026) derive a critical batch size
for policy optimisation on the assumption that rollouts are independent given the prompt, keep
whole groups in every minibatch, and do not test placement. SALT (arXiv 2606.05800) measures the
geometry of gradients within a group, raw and uncentred, and not as a design effect. Neither
reports the centred correlation between a prompt's rollouts.

![**Figure 5.** The design effect of 8 samples of one prompt in one update, with 95% intervals. Policy-gradient rollouts cost nothing; the same rollouts under a distillation loss do.](fig/rollouts.svg)

### 4.11 Which token pairs carry ρ_doc

An obvious objection to §4.1 is that two chunks of one article share gradients simply because the
article repeats the same words. `MB-14` (`MC-30`, scored 2026-11-30 on the nine `MB-04` checkpoints,
preconditions 4/4) splits the numerator of `ρ_doc` exactly across the 127 × 127 table of predicted
token pairs, separating pairs that predict the same token from pairs that predict different tokens,
and decomposing the same-token part into repeated-token counts (`K`) versus stronger within-article
gradient agreement on the same token (`1 − K`).

`K` is 0.299 to 0.316 (SE 0.008–0.009) across all six trained checkpoints (`6/6` below the locked
0.45 cut; early steps 0 and 100 read 0.769–0.786). So after training, under a third of the same-token
correlation comes from word repetition; roughly 70% comes from the same token's gradients agreeing more
inside an article. Late in training, the same-token share `V` exceeds 1 at all three step-5,000
checkpoints (1.133, 1.096, 1.108; mean `V` 1.112 at step 5,000), meaning pairs predicting different
tokens carry a negative share. At step 1,500 the sign is not settled (1.044, 0.973, 1.103 — `4/6`
overall against the locked `5/6` bar, so `MB-14`'s locked label is `UNCLEAR · AGREEMENT-LED`, status
`null-result` by §4's both-claims rule). The mechanism is therefore established for agreement over
repetition (`K 0.299 to 0.316; V 1.112 at step 5,000`).

![**Figure 6.** The share of the same-token part of ρ_doc that comes from an article repeating tokens (`MB-14`), with 95% intervals. From step 1,500 it is under a third at every checkpoint; the rest is the same token's gradients agreeing more inside one article.](fig/token-pairs.svg)

## 5. What this means

**For data pipelines.** Chunks of one document sharing a batch cost real batch size and real
training steps: 8 chunks from each of 8 articles is worth about 46–50 of its 64 sequences in
training, and costs 16% more steps in the 16M model and 23–28% more in the 124M model. Same-author text costs about 40% as much per pair, but it has more partners,
so in a 4 × 4 × 4 batch the author term (≈ 0.3) is as large as the document term (≈ 0.2). A weak
correlation with many partners is the pattern to watch: a batch of 64 from one generator loses a
third of its worth at ρ_gen = 0.008. Shuffling at the document, source and generator level matters,
not just at the chunk level.

**For batch-size theory.** The gradient noise scale and critical batch size assume independent
examples. With clustering, the batch behaves like a smaller one by the design effect: a factor
that held at about 1.4 from B = 32 to 512 for 8-chunk clusters in the 16M model, and that read
1.27–1.38 for clusters of 8 and 1.55–1.79 for clusters of 16 in the 124M model, inside bands set
from the measured correlation. What that costs in steps is the slope of the shuffled
ladder at that size, and in our runs the two-parameter step formula understated that slope at large
batches: clustering still cost about 10% more steps at nine times the fitted critical size.
Counting batch size in tokens is nearly right at this sequence length, since a 127-token sequence
loses about 10% to its own tokens after training. That fits Zhang et al. (2024), whose
steps-to-target curves overlap across context lengths at a fixed number of tokens per batch.

**For scale.** The same-document correlation does not shrink with model size in pretrained Pythia
models; the largest has the highest. The step cost is measured in training at two sizes, 16M and
124M, and at 124M it matches the design effect computed from that model's own ρ_doc (`MB-29`). We
did not train above 124M, so the step cost at the Pythia sizes is not measured.

**For reinforcement learning and distillation.** In the one setting we measured (a 0.5B model on
GSM8K), on-policy GRPO rollouts of one prompt share almost no trace-level gradient direction (`DEFF`
1.007–1.016, including stale reuse and raw reward without a baseline), so group placement is
variance-free per step there. Choi et al. (2026) plot the opposite for a 7B reasoning model on mixed
domains, so ρ for policy gradients should be measured in the setting at hand and not assumed zero.
By contrast, on-policy distillation on
the exact same student rollouts restores a real cluster effect (`DEFF` 1.213 score-function, 2.00
analytic KL), making distillation batches the place where grouping rollouts by prompt can cost
effective batch size, and in training it does (`MB-30`, repeated on new seeds by `MB-32`): 8 prompts
× 8 samples made the progress of about 32 separate-prompt samples per update and 16 prompts × 4 of
about 39, measured as held-out KL to the teacher with the analytic loss. Accuracy moved the same way
(3.7 points over six seeds, §4.10), which is suggestive and not a registered result, and one
published comparison saw no accuracy difference. On the KL evidence, a distillation batch should spread its samples over as many prompts as
it can.

**For measurement.** The relevant correlation is that of the gradients, centred, and estimated over
the population. A small cluster sample gives a typical value, while the batch pays the mean, and
the mean is set by rare documents, including corrupted ones. The same instrument that measures the
design effect is a sensitive detector of degenerate documents.

## 6. Limitations

- Every experiment that trains a language model from scratch uses a 16M-parameter architecture,
  except the step-cost run at 124M (`MB-29`, §4.8). All of them use one optimizer (AdamW), and all
  but one use one learning rate, 3·10⁻⁴. The exception is `MB-37` (§4.8), which reads one cluster
  size at 10⁻⁴ and 10⁻³ in the 16M model on three seeds and leaves one of its four cells unresolved.
  The distillation run of §4.10 (`MB-30`, a 0.5B student) also uses AdamW at one rate. §4.7
  measures larger pretrained models without training them, so the step cost of clustering above
  124M is not measured, and neither is its dependence on the learning rate at 124M.
- Two human corpora, both English and pre-2010s in style. PG-19 confounds author with era, genre
  and translator.
- ρ is a trace-level average over all parameters. Parameter groups differ by a factor of two or
  more (§4.9), and an optimizer with per-parameter scaling, such as Adam, does not weight them as
  the trace does. Guha (2026) finds that preconditioning by AdamW's second moment changes the
  per-token and shared noise terms by different amounts, so a raw-gradient ρ need not be the ρ that
  AdamW training pays. We tried to measure ρ in the preconditioned frame and did not get a usable
  number (`MB-33`): with each gradient scaled by 1/(√v̂ + ε) from the saved optimizer state, the
  ratio of scaled to raw ρ_doc at 16M read 1.59 with a 95% interval of 0.03 to 2.52, and 0.07 on
  clusters of 16 from the same models. The scaled quantity is dominated by embedding rows with
  near-zero v̂ (1% of coordinates carry a third to three quarters of it), where a saved v̂ also
  overstates the step AdamW would take. In the transformer blocks alone the scaled ρ was 0.80 to
  0.87 of the raw value at every checkpoint, which we looked at after the result. A registered
  follow-up (`MB-36`) then tested that reading on 720 held-out articles the first run had not used,
  in four disjoint draws at the same 8 checkpoints. In the transformer blocks the scaled ρ is 0.832
  of the raw value (0.822 to 0.842), between 0.796 and 0.871 at every checkpoint. The embedding
  table gave no stable number (0.94, 0.57 to 1.55, with per-checkpoint ratios from 0.48 to 1.72),
  and the whole vector inherits that. Advancing v̂ by one update before scaling changed nothing. So
  AdamW's scaling lowers ρ by about a sixth in the blocks, and its effect on the whole vector is
  not measured. The step cost does not separate the frames: against the four cells of `MB-06` and
  `MB-29`, 64 / (1 + 7ρ) misses by 1.2 chunks on average with the raw whole-vector ρ and by 2.6 with
  the scaled blocks ρ, and the seed spread of those cells is about 2 chunks (arithmetic done after
  the result).
- The step-cost experiments use one target loss per stage, cluster sizes of 8 and 16, three seeds
  and one corpus. The "fixed discount" reading of `MB-17` in §4.8 was made after the result. The
  124M bands rest on two checkpoints, and the late ones are wide.
- The familiarity fit has five doses and stops at 6.5 exposures.
- The within-sequence factor is measured only up to T = 127. The chunk-length rule (§4.5) is tested
  inside a 128-token context.
- The combined equation's test cannot separate a multiplicative from an additive combination.
- The generator-level result is for plain continuations of encyclopedia openings by eight open
  models, measured in a small model trained on human text.
- The policy-gradient result is for one task and one certified model at the start of training,
  and a published variance plot for a 7B reasoning model points the other way (§4.10). We have not
  measured ρ for policy gradients on a second model, a mixed-domain prompt set or long reasoning
  traces.
- Every correlation is measured, not predicted. §4.9 found no cheap stand-in that carries across
  corpora.

**In flight for this note (2026-12-07).** Nothing is running. `MB-32` and `MB-33` are scored and are in §4.10 and
the list above.

**Not in this note.** Three experiments were drafted and never run, and nothing here depends on
them: correlation against distance within a document (`MB-09`), the design effect in fine-tuning
(`MB-11`), and gradient correlation read in nats of in-context information (`MB-12`). The worth of a
pool of samples per prompt over a whole training run (`MB-15` to `MB-25`, `MB-28`, `MB-31`) is the
companion note's subject.

## Appendix A. Instrument failures and what fixed them

Two pre-registered runs were voided by their own controls, and a third returned a verdict its gate
could not have avoided. They are kept, with their causes, because each fix is part of the method.

- **`MB-02b`, a dose sweep.** The rule "every 95% interval for the random-groups control contains
  zero" was applied to 30 checks. It fails by chance with probability 1 − 0.95³⁰ ≈ 0.79, and it
  did, once. Separately, in 200-article pools the control reused articles across groups, which put
  same-article pairs into the baseline and biased it negative.
  *Fix:* a magnitude bound (|ρ| < 0.01), with its false-alarm rate computed before locking, and
  independent sets of distinct-unit groups.
- **`MB-03`, the first author run.** To avoid a finite-population shrinkage, the reference batch was
  switched to a simple random sample of chunks. That over-weights prolific authors' long books: its
  variance was 1.72× that of the arms' marginal, and identical copies read 4.5–7.4 instead of 8.
  *Fix:* draw the reference from the arms' own marginal, with replacement. On a saved model this
  reads 8.02 ± 0.04.

- **`MB-04`, the first token run.** Its "fades" row required non-overlapping intervals for lag 1
  against lags 97–126. With about 2,000 adjacent pairs per checkpoint the lag-1 standard error was
  0.003, as large as the effect, so the row could not fire, and the verdict read "flat" while the
  point estimates agreed at 9 of 9 checkpoints.
  *Fix (`MB-05`):* contiguous positions (16× more short-range pairs), lags 1–4 against lags 33–63,
  pooled over independently sampled checkpoints, with the power computed beforehand.

The lesson they share: before a gate is locked, test every control on a saved model, and compute
both the controls' false-alarm rates and each science row's power.

## Reproducibility

Code, pre-registration cards, verdicts and run reports are in the `minibatch-design-effect`
repository, which is not yet public; it will be released with a later version of this note and is
available from the author on request. Each experiment has `experiments/<date>-<id>/CARD.md`, with the locked design, the
gate and §7 RESULT, and a `verdict.json` beside it. Shared code is in `src/mbde/`. Runs used an
AMD Strix Halo GPU (ROCm). The shared code reproduces the first measurement across Apple MPS and
ROCm to 3·10⁻⁹.

## References

- Bansal, R., Mohri, C., Abreu, N., Alvarez-Melis, D., Kakade, S. 2026. Critical batch size for LLM policy optimization. Workshop on High-dimensional Learning Dynamics (HiLD), ICML 2026; OpenReview uK4kMpNx0W (workshop review version read; no arXiv identifier found).
- Chen, S., Rust, K. 2017. An extension of Kish's formula for design effects to two- and three-stage designs with stratification. *Journal of Survey Statistics and Methodology* 5(2), 111–130.
- Choi, Y., Lim, J., Ahn, W., Oh, M., Shim, J., Jo, Y. 2026. Your language model is its own critic: RL with value estimation from actor's internal states. arXiv:2605.07579.
- D'Ascenzo, D., Cultrera di Montesano, S. 2026. scDataset: scalable data loading for deep learning on large-scale single-cell omics. ICML 2026 (PMLR 306); arXiv:2506.01883v3.
- Faghri, F., Duvenaud, D., Fleet, D. J., Ba, J. 2020. A study of gradient variance in deep learning. arXiv:2007.04532.
- Gray, G., Tiwari, A., Bergsma, S., Hestness, J. 2024. Normalization layer per-example gradients are sufficient to predict gradient noise scale in transformers. arXiv:2411.00999.
- Guha, S. 2026. Critical sequence length: a note on how document structure bounds gradient-noise reduction. arXiv:2612.03183.
- Kish, L. 1965. *Survey Sampling*. Wiley.
- Letey, M., Lu, Y. M., Pehlevan, C., Zavatone-Veth, J. 2026. Sequential correlations change in-context learning: effective context length and architectural mismatch. arXiv:2607.03660.
- McCandlish, S., Kaplan, J., Amodei, D., OpenAI Dota Team. 2018. An empirical model of large-batch training. arXiv:1812.06162.
- Rae, J. W., Potapenko, A., Jayakumar, S. M., Lillicrap, T. P. 2020. Compressive transformers for long-range sequence modelling (PG-19). ICLR 2020; arXiv:1911.05507.
- Shi, W., Min, S., Lomeli, M., Zhou, C., Li, M., Szilvasy, G., James, R., Lin, X. V., Smith, N. A., Zettlemoyer, L., Yih, S., Lewis, M. 2023. In-context pretraining: language modeling beyond document boundaries. arXiv:2310.10638.
- Skinner, C. J. 1989. Introduction to Part A. In Skinner, C. J., Holt, D., Smith, T. M. F. (eds.), *Analysis of Complex Surveys*, ch. 2. Wiley.
- Yin, D., Pananjady, A., Lam, M., Papailiopoulos, D., Ramchandran, K., Bartlett, P. 2018. Gradient diversity: a key ingredient for scalable distributed learning. arXiv:1706.05699.
- Zhang, H., Morwani, D., Vyas, N., Wu, J., Zou, D., Ghai, U., Foster, D., Kakade, S. 2024. How does critical batch size scale in pre-training? arXiv:2410.21676.
- Zhao, Y., Qu, Y., Staniszewski, K., Tworkowski, S., Liu, W., Miłoś, P., Wu, Y., Minervini, P. 2024. Analysing the impact of sequence composition on language model pre-training. arXiv:2402.13991.
- Merity, S., Xiong, C., Bradbury, J., Socher, R. 2016. Pointer sentinel mixture models (WikiText-103). arXiv:1609.07843.
- Biderman, S., Schoelkopf, H., Anthony, Q., Bradley, H., O'Brien, K., Hallahan, E., Khan, M. A., Purohit, S., Prashanth, U. S., Raff, E., Skowron, A., Sutawika, L., van der Wal, O. 2023. Pythia: a suite for analyzing large language models across training and scaling. arXiv:2304.01373.
- Cheng, T., Huang, Z., Qiu, Z., Cheng, Y., Ponti, E., Xu, Y., Titov, I., Xu, Z. 2026. The cancellation hypothesis in critic-free RL: from outcome rewards to token credits. arXiv:2605.08666.
- Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., Zhang, H., Zhang, M., Li, Y. K., Wu, Y., Guo, D. 2024. DeepSeekMath: pushing the limits of mathematical reasoning in open language models (GRPO). arXiv:2402.03300.
- Wang, R., Wang, H., Chen, Y., Xue, B., Fang, T., Yu, W., Wong, K.-F. 2026. Demystifying on-policy distillation: roles, pathologies, and regulations. arXiv:2607.13399.
- Wang, J., Lyu, J., Cai, Y., Wu, S., Wang, P., Liu, J., Cheng, X., Yang, K., Chen, Y., Yang, S., Guo, L.-Z. 2026. Beyond prompt count: how data shapes transfer in on-policy distillation. arXiv:2609.37377.
- Bay, Y. Y., Yearick, K. A. 2026. The modal ceiling and correlation ceiling of test-time scaling. arXiv:2606.28661.
- Everett, K., Qiu, S. 2026. Optimizer memory schedules for outscaling the overtraining axis. arXiv:2609.04577.
- Hoffer, E., Ben-Nun, T., Hubara, I., Giladi, N., Hoefler, T., Soudry, D. 2019. Augment your batch: better training with larger batches. arXiv:1901.09335.
- Kazdan, J., Levi, N., Schaeffer, R., Chudnovsky, J., Puri, A., He, B., Donmez, M., Koyejo, S., Donoho, D. 2026. Scale dependent data duplication. arXiv:2603.06603.
- Merrill, W., Arora, S., Groeneveld, D., Hajishirzi, H. 2025. Critical batch size revisited: a simple empirical approach to large-batch language model training. arXiv:2505.23971.
- Schaeffer, R., Miranda, B., Kazdan, J., Chudnovsky, J., Koyejo, S. 2026. How strong is the evidence for the artificial hivemind? Reevaluating evidence for the open-ended homogeneity of language models. arXiv:2609.33936.
- Schaffelder, M., Gatt, A. 2025. Synthetic eggs in many baskets: the impact of synthetic data diversity on LLM fine-tuning. arXiv:2511.01490.
- Tian, M., Xie, Y., Wei, C. 2026. How off-policy can GRPO be? µ-GRPO for efficient LLM reinforcement learning. arXiv:2605.17570.
- Xu, L., Qiu, S., Yuan, B., Jiang, J., Renggli, C., Gan, S., Kara, K., Li, G., Liu, J., Wu, W., Ye, J., Zhang, C. 2022. Stochastic gradient descent without full data shuffle. arXiv:2206.05830.
- Zhao, L., Zhao, Q., Zuo, B., Zhan, Q. 2026. Why on-policy distillation sometimes fails: vanishing learning signals. arXiv:2610.11247.
- Zhou, H., Ye, K., Xu, E., Zhu, J., Yang, Y., Gong, S., Shi, C. 2026. Demystifying group relative policy optimization: its policy gradient is a U-statistic. arXiv:2603.01162.
- Yang, H. 2026. Long documents make a training batch slightly smaller. Version 8, 10 December 2026. Technical report, not peer reviewed. Zenodo, doi:10.5281/zenodo.25081165 (all versions: doi:10.5281/zenodo.23268861).
