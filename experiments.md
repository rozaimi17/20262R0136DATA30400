# Experiment log

One entry per experiment: what changed → dev result → Kaggle result → decision.
Dev = 2,000 held-out `train_gold` instances (`project_utils.dev_split`, seed 42). Metric = Recall@10 unless noted.
Noise: with 2,000 dev queries one R@10 has a standard error of about 1 point; Kaggle (19,858 queries) about 0.3 points.

Note: this file was rewritten on 2026-11-26 after the project folder was lost; the numbers below are the recorded results.

---

## Pipeline (run 2), dev Recall@10 per stage

| Stage | Notebook | Dev R@10 | Kaggle public |
|---|---|---|---|
| BM25 default (joined reviews, k1 = 1.2, b = 0.75) | 01 | 0.411 | |
| BM25 tuned: per-review score sum, all fields + title ×2, k1 = 4, b = 1 | 01 | 0.502 | 0.524 |
| Dense zero-shot (Contriever-msmarco) | 02 | 0.4245 | |
| Dense fine-tuned (InfoNCE, in-batch + BM25 hard negatives, 1 epoch) | 02 | 0.448 | |
| Hybrid BM25 + dense (RRF, α = 0.5, top-200) | 02 | 0.598 | |
| + soft category score (w = 0.002) | 03 | 0.602 | |
| + list-wise LTR reranker (17 features, part B) | 04 | 0.6525 | |
| + fine-tuned cross-encoder (top-20, w = 0.5) | 04 | 0.6575 | 0.6795 |
| + self-training | 05 | 0.659 | 0.6776 |
| + one-to-one assignment (Sinkhorn, T = 2, 10 iterations) | 05 | **0.6835** | **0.6948** |

## Run 1: excluding training products from the candidates — rejected

- Hypothesis: a test answer is never a training product. Dev cannot test it (dev answers are never other training products), and on dev the rule looked like a gain (BM25 0.502 → 0.588).
- Kaggle A/B: `_bm25.csv` 0.524 vs `_bm25_excl.csv` 0.295. Full pipeline with the rule: 0.375.
- Decision: `EXCLUDE_TRAIN_ITEMS = False` (notebook 01). Run 2 = same pipeline without the rule.

## Run 3: dense fine-tuning for 3 epochs — rejected

- Dense dev R@10 0.448 → 0.431 (it reached 0.529 on its own training queries: overfitting). Hybrid rose to 0.610, but the final system fell from 0.684 to 0.672.
- Decision: `EPOCHS = 1`.

## Run 4: cross-encoder trained on all 18k tr queries — rejected

| Stage | Dev run 2 | Dev run 4 | Kaggle run 2 | Kaggle run 4 |
|---|---|---|---|---|
| + cross-encoder (`_ltr.csv`) | 0.6575 | **0.6695** | 0.6795 | |
| + self-training (`_selftrain.csv`) | 0.659 | 0.6495 | 0.6776 | |
| Final, + assignment (`_final.csv`) | **0.6835** | 0.6775 | **0.6948** | 0.6925 |

- The cross-encoder gain (+1.2) is real at its own stage but does not carry through: the assignment already fixed some of the same errors.
- Decision: keep `CE_TRAIN_ON = "part_b"` (2 epochs). Lesson: a better single stage is not a better final system.

## Run 5: review-spread features + tree blend (notebook 04 Part C-3) — rejected

This ablation tested 12 review-spread features (per-review BM25 / dense:
lowest-2 mean, median, top-2 mean, top-10 count, top-1 count, mean log rank) and a gradient-boosted tree blend.

| System (dev) | R@1 | R@10 |
|---|---|---|
| List-wise MLP, 17 features (notebook 04) | 0.321 | 0.6525 |
| MLP, 29 features | 0.322 | 0.6505 |
| Trees alone | 0.307 | 0.6455 |
| MLP (29) + 0.25 x trees | 0.3195 | 0.6585 |
| + 0.25 x fine-tuned cross-encoder | 0.326 | 0.6595 (vs 0.6575 kept) |

- +0.2 pt is within dev noise and below the 0.5-pt bar; switch `RUN_REVIEW_SPREAD = False`.
- The features separate gold from wrong candidates, but the existing BM25 sum/max and dense max/min already carry that information.

## Reproducibility check (one-command rebuild)

`bash run_all.sh` in a clean copy (code + notebooks + data only): all notebooks ran, 164 min.
Files without training were byte-identical to run 2; full retraining on MPS produced a different final file
(dev R@10 0.6810 vs 0.6835; same settings chosen at every step). The exact numerical source of that variation was not isolated.

## Standalone baseline scores

| Stage | Dev Recall@10 | Kaggle public Recall@10 |
|---|---:|---:|
| Tuned BM25 | 0.5020 | 0.52412 |
| Zero-shot dense retrieval | 0.4245 | 0.45049 |
| Fine-tuned dense retrieval | 0.4490 | 0.48292 |
| Hybrid BM25 and dense retrieval | 0.5995 | 0.62765 |
| Learning-to-rank | 0.6495 | |
| Learning-to-rank + fine-tuned cross-encoder | 0.6560 | 0.67922 |
| Original ranker + Sinkhorn assignment | 0.6705 | 0.69281 |

## Standalone reranking experiments

All local scores below use the same 2,000 dev queries and the saved baseline
candidate lists. The hybrid top 200 contained the correct product for 0.948
of dev queries. The experiments focus on ordering those candidates.

| Configuration | Dev Recall@10 | Kaggle public Recall@10 |
|---|---:|---:|
| Original reranker + Sinkhorn | 0.6705 | 0.69281 |
| Self-trained reranker + Sinkhorn | 0.6785 | 0.693 (reported by user) |
| Score blend with wider Sinkhorn, best trial | 0.6765 | |
| Best tested tree blend with competition reranking | 0.6850 | |
| Self-trained reranker + competition reranking, top 100 | 0.6920 | |
| Field evidence reranker before competition | 0.6655 | |
| Self-trained and field evidence rerankers + competition, top 200 | **0.7005** | **0.71860** (reported by user) |

- Competition reranking uses the hybrid candidates and learned scores. A query's
  claim on an item is stronger when its alternative candidates have weak claims.
- Field evidence uses inverse document frequency and both product-to-review
  and review-to-product coverage. This lets the reranker recognize rare title
  phrases and metadata terms alongside the existing lexical and semantic scores.
- The lexical and self-trained logits are standardized per query and averaged
  before joint dev/test competition. Test queries contribute predictions only.
- The exploratory script scored 0.7010. The integrated notebook scored 0.7005 on the same dev split. The settings were compared on that split. The submitted lexical candidate scored 0.71860 on Kaggle.


## Full rerun completed on 2026-11-29

Deleted all 12 existing submission CSVs and executed notebooks 00–06 from
the dataset using `bash run_all.sh`. The run completed in 156 minutes.
Every notebook cell executed successfully. Nine submission CSVs were
regenerated, each with 19,858 test queries and 10 distinct valid catalog IDs.

| Stage | Fresh dev Recall@10 | Kaggle public Recall@10 |
|---|---:|---:|
| Default BM25 | 0.4110 | 0.43247 |
| Tuned BM25 | 0.5020 | |
| Zero-shot dense retrieval | 0.4245 | 0.45049 |
| Fine-tuned dense retrieval | 0.4465 | 0.48343 |
| Hybrid retrieval | 0.6030 | 0.62805 |
| Learning-to-rank | 0.6485 | |
| Learning-to-rank + fine-tuned cross-encoder | 0.6550 | |
| Self-trained ranker before assignment | 0.6420 | |
| Final lexical competition | **0.6930** | **0.71537** |

Public scores above were supplied in the user's Kaggle submission screenshot.
The default BM25 CSV was generated separately using the same notebook baseline
configuration and confirmed dev Recall@10 of 0.4110.

Self-training selected 3,535 pseudo-labeled test queries. The full configuration
selection retained the lexical competition method. Final dev R@1 was 0.3255
and MRR was 0.447795. Retraining produced a different result from the earlier
0.7005 dev run. The earlier Kaggle score of 0.71860 belongs to the previously
submitted file. The fresh final CSV scored **0.71537** on the Kaggle public leaderboard, as reported by the user. This is 0.00323 below the earlier submission.

- Final file is `submissions/2024320312_final.csv`.
- SHA-256 is `b331b9f7f3c1d5130185fa8eb115e50376609ea6eb347995a0d188472dac20fc`.
- The full execution log is `outputs/run_all.log`.

## Cross-encoder versus self-trained ranker with lexical evidence

A controlled follow-up reused the fresh full-run candidates, features and
saved cross-encoder ordering. The lexical ranker was retrained with the same
settings. Both alternatives used a 50/50 blend with lexical evidence and the
same top-200 competition adjustment.

| Ranker used alongside lexical evidence | Dev Recall@10 | Correct dev queries | Kaggle public |
|---|---:|---:|---:|
| Self-trained ranker | 0.6930 | 1386 / 2000 | 0.71537 |
| Original LTR + cross-encoder ordering | **0.6965** | **1393 / 2000** | Pending |

The cross-encoder changes the ordering of the original LTR top 20. For this
comparison, the descending original LTR top-20 scores were transferred to that
saved ordering. This preserves the score distribution and leaves the other
180 candidate scores intact before standardization and lexical blending.

The difference is seven additional correct queries on the same dev split.
The cross-encoder candidate requires its own Kaggle evaluation. Notebook 05
now compares this alternative during final selection.

Candidate file is `submissions/2024320312_cross_encoder_lexical_candidate.csv`.


## P2c-style iterative pseudo-labeling implementation

Source is `assignment_release/P2c.train-with-BERT-embedding-limited-label.ipynb`,
Part B, cell 21. The isolated prototype follows its labeled-data warm-up, periodic
softmax-confidence filtering, accumulating pseudo-label dictionary, removal
from the remaining unlabeled pool, validation-based early stopping and
best-checkpoint restoration.

For retrieval, candidate products replace category classes and InfoNCE replaces
category cross-entropy. Confidence uses cosine logits scaled by 20 on the existing
200 candidates. The threshold is 0.90. The transformer starts from notebook 02's
supervised checkpoint, with three additional epochs, one warm-up epoch,
refresh every epoch and patience of two epochs. Optimizer state persists across
epochs. The initial checkpoint remains eligible for selection.

Synthetic checks verified accumulation without duplicates, removal from the
remaining pool, split isolation, early stopping, checkpoint restoration and
optimizer-state reuse. All notebook and helper code compiled. Full-data
validation is recorded below. Leaderboard evaluation remains pending.

The prototype was evaluated in `outputs/experiments/p2c_pseudolabel/`.
The main project retains the previous one-pass self-training implementation.


## Isolated full-data P2c loop evaluation

The completed MPS experiment took 78.93 minutes. It reused the fresh baseline
retrieval candidates, encoder checkpoint, labeled split and reranker features.
Models and ranking artifacts were written under the experiment folder.

| Encoder checkpoint | Training examples | Pseudo-labels used during training | Dev Recall@10 |
|---|---:|---:|---:|
| Initial supervised encoder | Earlier supervised training | 0 | 0.4465 |
| Epoch 1, labeled-data warm-up | 4000 | 0 | **0.4830** |
| Epoch 2 | 4006 | 6 | 0.4340 |
| Epoch 3 | 4009 | 9 | 0.4210 |

The first refresh accepted six queries and the second accepted three.
Early stopping restored epoch 1. The selected encoder therefore used labeled
anchors only. The additional training epochs with pseudo-labels scored lower.
The comparison does not isolate their effect from the effect of further epochs.

| Complete ranking configuration | Dev Recall@10 | Correct dev queries | Kaggle public |
|---|---:|---:|---:|
| Recorded one-pass self-trained ranker + lexical competition | 0.6930 | 1386 / 2000 | 0.71537 |
| Existing cross-encoder + lexical competition alternative | 0.6965 | 1393 / 2000 | Pending |
| Warm-up-selected ranker + lexical competition | **0.6995** | **1399 / 2000** | **0.71598** |

The experimental reranker before final blending scored 0.6485, versus 0.6420
for the earlier one-pass self-trained reranker. The complete experimental
configuration gained 13 correct dev queries over the recorded baseline and
six over the cross-encoder alternative. The earlier historical best standalone
run had dev Recall@10 of 0.7005 and public Recall@10 of 0.71860.

This supports testing the supervised warm-up checkpoint on Kaggle before
adoption. The fixed 0.90 pseudo-labeling threshold selected nine queries and
the selected checkpoint preceded their use. A benefit specifically attributable
to pseudo-labeling has not been established.

The submitted final CSV hash and baseline metrics were verified after the
experiment. Submission export was suppressed. The main pipeline keeps its
previous self-training implementation. Detailed results are in
`outputs/experiments/p2c_pseudolabel/comparison.json` and `result.json`.

The warm-up-selected experimental rankings were exported as
`submissions/2024320312_warmup_candidate.csv` for a conditional Kaggle
comparison. The user reported Kaggle Recall@10 of 0.71598, exceeding 0.71537 by 0.00061. This satisfies the agreed adoption condition.
SHA-256 is `f54dc80a65a340322c7b02214f66a3bebc4b799f0f25f31c98b684e52a441b36`.


## Cross-encoder after supervised warm-up

The isolated MPS experiment reused the supervised warm-up ranker and the same
50/50 lexical evidence blend, hybrid candidates and competition settings.
The warm-up baseline reproduced exactly at 0.6995. The saved fine-tuned
cross-encoder rescored the pre-competition top 20 for all 2,000 dev and 19,858
test queries. Query and product text preparation matched notebook 04.

The cross-encoder weight was fixed at 0.5. Standardized top-20 baseline scores
and cross-encoder scores determined the new order. The original descending
top-20 score values were assigned to that order, preserving the score
distribution and the remaining candidates before unchanged competition.

| Configuration | Dev Recall@10 before competition | Final dev Recall@10 | Correct final dev queries |
|---|---:|---:|---:|
| Supervised warm-up + lexical evidence | 0.6615 | **0.6995** | **1399 / 2000** |
| Add cross-encoder top-20 rescoring | **0.6700** | 0.6935 | 1387 / 2000 |

The variant found 26 cases missed by the baseline and lost 38 baseline
successes, a net loss of 12 queries (0.0060 Recall@10). Its intermediate
reranking gain did not carry through the joint competition adjustment.

Decision is to retain the supervised warm-up configuration for this comparison.
Adding the cross-encoder under these fixed settings is rejected. This result
does not cover other cross-encoder weights or competition recalibrations.

Runtime was 28.11 minutes. No submission CSV was exported. Evaluated submission
hashes were verified. The scheduled duplicate run was paused when the user
requested an immediate start. Detailed scores and ordering arrays are stored in
`outputs/experiments/warmup_cross_encoder/`.


## Adopt supervised warm-up after Kaggle evaluation

The warm-up candidate scored **0.71598** on Kaggle, versus **0.71537** for the
previous full-run self-training submission. The improvement is 0.00061, or
0.061 percentage points. The historical best recorded score remains 0.71860.

Under the user's conditional approval, notebook 05 now uses the selected
labeled-only warm-up epoch. It starts from `dense_ft`, samples 4,000 labeled
part-A examples with seed 42, and trains for one epoch with constant AdamW
learning rate 1e-5 and weight decay 0.01. Dense features are refreshed on the
same candidates and the ranker is trained on part B. The 50/50 lexical blend
and competition reranking reproduce the evaluated configuration.

The final CSV now matches the evaluated warm-up candidate byte for byte.
Notebook 06 attaches its public score only to that exact file hash. The
additional cross-encoder-after-warm-up stage remains an isolated rejected
experiment. A new complete cold rebuild has not been run following adoption.


## Lexical blending weight comparison with fixed supervised warm-up

The experiment reused the evaluated supervised warm-up logits, cached lexical
evidence logits, the same 200 candidates and the same joint dev/test
competition settings (width 200, strength 1.5). Scores were standardized
per query before weighting. The 50/50 baseline reproduced exactly.

| Lexical weight | Warm-up weight | Dev Recall@10 | Correct dev queries | Found vs 50/50 | Lost vs 50/50 | Kaggle public |
|---|---|---:|---:|---:|---:|---:|
| 0.25 | 0.75 | 0.6935 | 1387 / 2000 | 16 | 28 | Pending |
| 0.50 | 0.50 | 0.6995 | 1399 / 2000 | 0 | 0 | 0.71598 |
| **0.75** | **0.25** | **0.7025** | **1405 / 2000** | **24** | **18** | **0.71789** |

The 75% lexical variant gained six correct dev queries, or 0.0030 Recall@10.
The paired binomial p-value was approximately 0.441, providing limited evidence
for an improvement. These are exploratory comparisons on the reused dev split.
The current 50/50 setting remains the evaluated baseline pending a decision
and an independent Kaggle score. Submission export was suppressed.

Full results and the selected candidate ordering are stored in
`outputs/experiments/lexical_weight_sweep/`.

The user approved exporting the 75% lexical / 25% supervised warm-up candidate
on 2026-11-30. Its submission file is `submissions/2024320312_lexical75_warmup25_candidate.csv`.
It reuses the stored best ordering from the fixed-weight comparison and
contains 19,858 validated test predictions. Kaggle evaluation is pending.
SHA-256 is `cfc7a337b9dcda0a042cd7e652a7c20bf8144c89d89e4b984b8e02a13fa7c14d`.


## Adopt 75% lexical / 25% warm-up after Kaggle evaluation

The user reported **0.71789** for `2024320312_lexical75_warmup25_candidate.csv`,
correcting an initial typed value. This exceeds the evaluated 50/50 blend's
0.71598 by 0.00191, or 0.191 percentage points. Dev Recall@10 is 0.7025.

Notebook 05 now sets `LEXICAL_WEIGHT = 0.75`, with a warm-up weight of 0.25.
The saved selected rankings, final CSV, README and results report were aligned
with this evaluated configuration. Its final CSV SHA-256 is
`cfc7a337b9dcda0a042cd7e652a7c20bf8144c89d89e4b984b8e02a13fa7c14d`.

A full rebuild targets these methods and settings. Retraining can change
model weights, predictions and scores. The exact public score is attached
to the submitted file hash. A new complete cold rebuild has not been run
after this weight update.


## Higher lexical weight follow-up

The fixed supervised warm-up and competition setup was evaluated at lexical
weights 0.75, 0.85, 0.90 and 1.00 using the cached score arrays. The current
75/25 baseline reproduced exactly at 0.7025. Existing submission hashes were
verified and submission export was suppressed.

| Lexical weight | Warm-up weight | Dev Recall@10 | Net correct vs 75/25 | Kaggle public |
|---|---|---:|---:|---:|
| **0.75** | **0.25** | **0.7025** | **0** | **0.71789** |
| 0.85 | 0.15 | 0.7025 | 0 | Pending |
| 0.90 | 0.10 | 0.7020 | -1 | Pending |
| 1.00 | 0.00 | 0.6980 | -9 | Pending |

The 85/15 variant found eight additional cases and lost eight baseline successes.
There was no further Recall@10 gain in this sweep. The evaluated 75/25 setting
is retained. Detailed results are in
`outputs/experiments/lexical_weight_followup/result.json`.


## Retrieval fusion hyperparameter screening

A 20-setting grid used the saved BM25 and dense top-200 dev rankings.
BM25 weights were 0.3, 0.4, 0.5, 0.6 and 0.7, and RRF constants were
10, 30, 60 and 100. The existing alpha 0.5, constant 60 configuration
reproduced Recall@10 of 0.6030 and Recall@200 of 0.9490.

| BM25 weight | Dense weight | RRF constant | Retrieval R@10 | Retrieval R@200 |
|---|---|---|---:|---:|
| 0.50 | 0.50 | 60 | **0.6030** | 0.9490 |
| 0.40 | 0.60 | 10 | 0.5605 | **0.9515** |
| 0.40 | 0.60 | 30 | 0.5770 | 0.9510 |
| 0.40 | 0.60 | 60 | 0.5815 | 0.9500 |

The best-coverage setting found ten gold products absent from the baseline
top 200 and lost five, a net gain of five candidates on 2,000 dev queries.
Its initial ordering had lower Recall@10. Downstream features and rerankers
must be rebuilt and evaluated before judging final pipeline performance.
The current retrieval configuration remains selected. No model training
or submission export occurred. Full results are in
`outputs/experiments/retrieval_fusion_grid/result.json`.


## Sectioned Python pipeline conversion

The seven primary pipeline notebooks were converted to Python scripts with
`# %%` code sections and commented explanatory sections. Code order, training
settings, score blending and candidate logic were preserved. Terminal display
and saved figures replace notebook rendering. `run_all.sh` now executes the
scripts directly and Jupyter execution dependencies were removed.

The implementation retains the existing `notebooks/` directory so helper
imports and project-relative paths work through the same stage entry points.

Conversion checks compiled all pipeline and helper scripts, verified that
console display wrapping preserves the original code expressions, and executed
stages 00 and 06 through Python in an isolated project. Stage 06 reproduced
the evaluated final CSV SHA-256 exactly and recorded dev Recall@10 of 0.7025
and public Recall@10 of 0.71789. Launcher ordering and stop-on-error behavior
were checked with a lightweight execution stub. Full model retraining was
not repeated for this format conversion.


## Controlled Contriever learning-rate and negative-selection tests

The initial stage-02 encoder was retrained in four isolated configurations.
All runs started from the same cached Contriever-MSMARCO pretrained checkpoint
and used the same 14,000 part-A queries, 2,000 dev queries, full 50,000-product
catalog, seed 42, one epoch, batch size 16 and 875 optimizer steps. Review and
product token limits were 128 and 160. BM25 results were reused; hybrid fusion
was fixed at equal BM25/dense weights, RRF constant 60 and 200 candidates.

The existing negative-selection strategy samples one incorrect product from
BM25's top ten. The alternative always takes the highest-ranked incorrect
product in those ten. In-batch negatives and review augmentation were retained.
Each configuration uses one selection strategy. Neither model architecture
nor the later supervised warm-up settings were changed.

| Initial learning rate | Negative selection | Dense dev R@10 | Hybrid dev R@10 | Hybrid dev R@200 |
|---|---|---:|---:|---:|
| **2e-5** | **Random wrong product from BM25 top 10 (fresh control)** | **0.4465** | **0.5995** | **0.9480** |
| 1e-5 | Random wrong product from BM25 top 10 | 0.4445 | 0.5915 | 0.9450 |
| 2e-5 | Highest-ranked wrong product | 0.3850 | 0.5870 | 0.9430 |
| 1e-5 | Highest-ranked wrong product | 0.3860 | 0.5730 | 0.9405 |

Neither tested change improved retrieval against the fresh control. The
recorded stage-02 reference has hybrid R@10 of 0.6030 and R@200 of 0.9490;
the fresh control differs slightly despite fixed seeds and settings. These
trials are compared against their freshly trained control, while the original
pipeline artifacts remain the reference for the selected full solution.

Saved rankings were checked for query alignment, 200 distinct catalog products
per query and agreement with recomputed Recall@10/200. Every training history
contains 875 finite losses. The two runs within each negative-selection
strategy used identical selected negative products. The selected submission
SHA-256 remained unchanged.

At the user's request, follow-up initial learning rates of 3e-5 and 5e-5
were tested with the original random-top-ten negatives and all other
settings fixed. These reused the fresh 2e-5 control. The final requested
scope was learning-rate testing only; no further negative-selection or
downstream experiments were run.

### Learning-rate comparison with fixed random negatives

| Initial learning rate | Dense dev R@10 | Dense dev R@200 | Hybrid dev R@10 | Hybrid dev R@200 |
|---|---:|---:|---:|---:|
| 1e-5 | 0.4445 | 0.8960 | 0.5915 | 0.9450 |
| 2e-5 (fresh control) | 0.4465 | 0.8990 | 0.5995 | 0.9480 |
| **3e-5** | **0.4520** | **0.9065** | **0.6100** | **0.9510** |
| 5e-5 | 0.4460 | 0.9000 | 0.6095 | 0.9485 |

The 3e-5 setting led on both hybrid metrics. Against the fresh control,
it found 44 additional top-ten successes and lost 23, a net gain of 21 on
2,000 dev queries (+1.05 percentage points). Its top-200 candidate pool
found ten additional gold products and lost four, a net gain of six
(+0.30 percentage points). The 5e-5 setting gained 20 top-ten successes
and one top-200 success against the control.

All four learning-rate configurations used exactly the same negative product
IDs, settings fingerprint and data splits. Training histories, checkpoint
markers, query alignment, unique catalog candidates and recomputed recall
were verified. These are single-seed development results; paired diagnostic
p values in the saved comparison are exploratory and unadjusted for the
multiple configurations and metrics examined.

Results are stored under `outputs/experiments/contriever_lr_negatives/`.
`higher_lr_result.json` records the follow-up runs and
`learning_rate_comparison.json` combines all four rates with validation
checks and paired query gains/losses. The 3e-5 checkpoint is retained as an
experimental retrieval candidate. It has not replaced the selected encoder.

These are retrieval-only validation experiments. They do not apply the later
supervised warm-up, rankers, 75% lexical / 25% warm-up score blend or competition
adjustment. A promising retriever must be evaluated through those dependent
steps, with the same settings, before claiming a final-pipeline improvement.
No experimental submission CSVs were generated and no Kaggle scores are
available for these configurations. The selected 0.71789 submission and the
main pipeline have not been replaced.


## Lexical-only score candidate exported for Kaggle

The user requested a submission for the previously evaluated 100% lexical /
0% supervised-warm-up-score variant. The existing lexical score cache and
selected pipeline's hybrid candidates were reused, with competition width
200, strength 1.5 and 14 iterations unchanged. This is the lexical evidence
ranker alone in the score blend; it still uses the existing candidate pool
and competition adjustment. The new Contriever learning-rate experiments
were not used.

The export reproduced dev Recall@10 of 0.6980 (1,396 of 2,000 queries).
Before export, the same cached inputs reproduced the selected 75/25 dev
score and every prediction in its evaluated final CSV. The new file contains
19,858 test queries, each with ten distinct valid catalog product IDs and
the expected Kaggle columns.

Submission: `submissions/2024320312_lexical_only_candidate.csv`.
SHA-256: `2141e4a7ee2d87ca6a3bbae08b4e712c4957be8adad144bda9998ab6a5490d38`.
Kaggle public score is pending. Existing submission files and the selected
pipeline were unchanged. Export metadata is in
`outputs/experiments/lexical_weight_followup/lexical_only_submission.json`.


## Full cold rerun at 3e-5: fixed 75/25 versus lexical-only

At the user's request, all seven pipeline stages were rebuilt from the data
and cached pretrained models in `outputs/experiments/lr3e5_blend_full_rerun/`.
The earlier experimental fine-tuned checkpoint and score caches were not reused.
The complete run and final validation finished successfully in 151.6 minutes.

Initial Contriever training used learning rate 3e-5, one epoch, batch size 16
and 875 steps on the same 14,000 part-A queries. The rebuilt BM25 candidate IDs
matched the selected reference exactly on train, dev and test. The selected
initial training negatives also matched the prior learning-rate experiment
exactly. The later supervised warm-up remained one epoch at constant 1e-5
on 4,000 labeled part-A anchors. The existing stage-04 cross-encoder retained
its two-epoch part-B configuration; this does not change the Contriever epoch
count and does not add the rejected cross-encoder-after-warm-up method.

BM25 settings, equal-weight RRF with constant 60, 200 candidates, the plain
category classifier, pairwise MLP ranker, lexical ranker and competition
parameters were frozen. Existing diagnostic tables were recomputed, but
their results did not select new settings. In particular, stage 04 retained
cross-encoder weight 0.5 rather than adopting the diagnostic grid's winner.

Both final variants shared the same freshly trained models, candidate pools
and score arrays. Only the lexical/warm-up score weights differed: 75/25
versus 100/0. Both applied competition width 200, strength 1.5 and 14 iterations
jointly over the same dev and test queries. The lexical-only variant retains
the original hybrid candidates, base features and competition adjustment.

| Fresh stage | Dev Recall@10 | Dev Recall@200 |
|---|---:|---:|
| BM25 | 0.5020 | 0.9050 |
| Zero-shot dense | 0.4245 | 0.8730 |
| Fine-tuned dense, 3e-5 | 0.4490 | 0.9030 |
| Hybrid retrieval | 0.6070 | 0.9505 |
| Pairwise reranker | 0.6485 | 0.9505 |
| Reranker + fixed 0.5 cross-encoder | 0.6580 | 0.9505 |
| Supervised warm-up ranker, before final blending/competition | 0.6510 | 0.9505 |
| **A: 75% lexical / 25% warm-up + competition** | **0.7020** | **0.9505** |
| B: 100% lexical / 0% warm-up + competition | 0.7000 | 0.9505 |

A retrieved the correct product in the top ten for 1,404 of 2,000 dev queries;
B did so for 1,400. Relative to A, B found 27 additional successes and lost 31,
a net loss of four. This small single-seed difference is exploratory: the
unadjusted paired exact p value is 0.6940. B had higher Recall@1 (0.3500 versus
0.3435) and MRR (0.4663 versus 0.4614); Recall@10 remains the selection metric.

For historical reference, the selected 2e-5 75/25 run achieved dev 0.7025 and
Kaggle 0.71789. Against that reference, fresh A found 41 additional top-ten
successes and lost 42, for one fewer correct query overall. The earlier
2e-5 lexical-only variant achieved dev 0.6980.
These historical comparisons are not an additional fresh 2e-5 control run.
The new cold rerun has not established a final-pipeline improvement over the
selected reference, despite the retrieval-stage gain. New public scores are
pending.

Only two final Kaggle CSVs were exported in the isolated experiment directory:

- `submissions/2024320312_lr3e5_lexical75_warmup25.csv` — SHA-256
  `910fffc158a346302ed11aea89e7cf604fdec261ec0bbb7c681d6dcc8885487e`.
- `submissions/2024320312_lr3e5_lexical_only.csv` — SHA-256
  `0180ca37260ab16068d71b5291c6b5ae7766f5aa3e7a7f35f2cc5ccd32aebc86`.

Each file was validated against all 19,858 test query IDs in order, with ten
distinct valid catalog IDs per row. Scores and candidate ordering were
recomputed to verify both branches. Frozen settings, input data hashes and
reference source/model/CSV hashes were verified. Intermediate submission
exports were suppressed. The selected main pipeline and its 0.71789 CSV
remain unchanged. Full results and paired diagnostics are in `result.json`
and `comparison_analysis.json` within the experiment directory.


## Adopt Variant A after Kaggle score 0.72303

The user reported **0.72303** for the recommended Variant A submission,
`2024320312_lr3e5_lexical75_warmup25.csv`. Its verified SHA-256 is
`910fffc158a346302ed11aea89e7cf604fdec261ec0bbb7c681d6dcc8885487e`.
This is the highest recorded public score: +0.00514 (+0.514 percentage points)
over the previous selected 0.71789, and +0.00443 over the historical 0.71860.
Its local Recall@10 remains 0.7020; the earlier selected run was 0.7025.

| Configuration | Local Recall@10 | Kaggle public Recall@10 | Status |
|---|---:|---:|---|
| Previous 2e-5, 75/25 | 0.7025 | 0.71789 | Retained as historical reference |
| **3e-5, Variant A: 75/25** | **0.7020** | **0.72303** | **Selected** |
| 3e-5, Variant B: lexical-only | 0.7000 | Pending | Experimental |

Under the standing instruction to use a variant if it improves on Kaggle,
the default pipeline and saved artifacts were aligned with the evaluated run.
Initial Contriever fine-tuning now uses 3e-5 for one epoch; the labeled-only
warm-up remains one epoch at 1e-5 on 4,000 anchors. BM25, fusion, classifier,
reranker and competition settings are fixed to that run. Stage 05 applies
the selected 75/25 score blend directly instead of selecting another
assignment or blending method from diagnostic grids. The existing stage-04
cross-encoder configuration remains unchanged.

The evaluated file was installed as `submissions/2024320312_final.csv`.
The prior canonical file remains available as
`submissions/2024320312_lexical75_warmup25_candidate.csv` with SHA-256
`cfc7a337b9dcda0a042cd7e652a7c20bf8144c89d89e4b984b8e02a13fa7c14d`.
Previous source and replaced model/artifact files were preserved in
`outputs/experiments/before_0_72303_adoption/`.

No training was repeated during adoption and no additional submission names
were created. The primary stage-05 final-score section was executed using
the evaluated run's saved scores, and stage 06 regenerated the canonical
CSV byte for byte with the winning hash. All pipeline scripts parsed, the
selected dev/test rankings matched Variant A exactly, and the final results
table attached 0.72303 only to that evaluated file. Retained 2e-5 intermediate
CSV scores are kept as historical results rather than assigned to the new
3e-5 model rankings. README, result tables and experimental score metadata
were updated.


## Restore explained Jupyter notebooks

At the user's request, the seven primary stage scripts were converted back
to `notebooks/00_data_exploration.ipynb` through `06_final_pipeline.ipynb`.
Their section notes were restored as Markdown cells. Stage overviews and
code-cell explanations describe the inputs, outputs, five-review encoding,
training objectives, selected settings, diagnostic comparisons and score
provenance. The warm-up notebook explicitly distinguishes labeled-only
warm-up from the historical pseudo-labeling experiments and explains the
75/25 standardized score blend and competition adjustment.

The selected configuration is unchanged: initial Contriever learning rate
3e-5 for one epoch, one labeled warm-up epoch at 1e-5, and 75% lexical / 25%
warm-up scoring. The existing cross-encoder reference retains two epochs.
Shared helper modules remain Python files. Their display helpers now render
tables and plots inline in a notebook, while continuing to save plot files.
Notebook setup supports kernels launched in the project root or notebooks/.
`run_all.sh` executes the notebooks with nbconvert and stops at the first
failing cell; the required Jupyter dependencies were restored.

All seven notebooks passed schema validation and code-AST equivalence checks
against the selected scripts. Only notebook import/path setup and presentation
were adapted. Runtime checks in temporary isolated copies executed notebooks
00 and 06, verified inline HTML tables and PNG figures, and reproduced the
evaluated final CSV exactly: SHA-256
`910fffc158a346302ed11aea89e7cf604fdec261ec0bbb7c681d6dcc8885487e`,
dev Recall@10 0.7020 and recorded Kaggle public Recall@10 0.72303.
Launcher order and stop-on-error behavior were checked with an execution
stub. No model training was repeated; existing submission files and hashes
were unchanged. The primary notebooks are saved with empty execution outputs.
Conversion and validation records are stored locally under
`outputs/experiments/notebook_restore/`.


## Refresh current-result figures

Notebook 06 now generates the results chart and `outputs/results_table.png`
from the selected run's eight reported stages. Valid historical comparisons
remain in `outputs/results_table.csv` rather than crowding the current-run
images. The framework labels explicitly identify BM25 + Contriever candidate
retrieval and the 75% lexical / 25% supervised warm-up score blend. Its public
score title is shown only when the final CSV matches the evaluated file.

The current results table image, chart and framework were regenerated from
the saved selected artifacts and visually inspected. Every existing submission
file retained its hash, including the final evaluated 0.72303 CSV. No model
training or prediction-method changes were made.


## Publish the selected A/B experiment record

The current experiment is recorded in `results/selected_experiment.json`,
including the fixed training/retrieval settings, both local A/B results and
the evaluated submission hashes. Variant A remains selected at dev 0.7020
and Kaggle public 0.72303; Variant B remains dev 0.7000 with its public score
pending. Notebook 06 reads the selected variant's public score and file hash
from this record and still verifies them against the generated CSV.

A stale local results CSV was regenerated from the selected saved artifacts.
The published results table and clean current-run figures now agree with the
selected experiment record. Existing submission hashes were verified again;
the evaluated final CSV and all prediction-method settings are unchanged.


## Fresh complete notebook rerun — 2026-12-01

At the user's request, all 15 CSV files in the main submissions folder
were deleted before executing the unchanged `run_all.sh`. All seven notebooks
completed and saved their executed outputs locally. Training ran on mps,
using the same dataset hashes and frozen selected configuration. Runtime was
144.1 minutes. No fine-tuned checkpoint was reused to skip training.

| Fresh stage | Local Recall@10 |
|---|---:|
| Tuned BM25 | 0.5020 |
| Zero-shot Contriever | 0.4245 |
| Fine-tuned Contriever, one epoch at 3e-5 | 0.4550 |
| Hybrid BM25 + dense | 0.6085 |
| Pairwise MLP reranker | 0.6500 |
| Reranker + cross-encoder, fixed weight 0.5 | 0.6565 |
| **Final supervised warm-up + 75/25 lexical blend + competition** | **0.7055** |

The fresh final CSV contains 19,858 test queries with ten distinct valid
catalog IDs per row, in the original query order. All 9 regenerated CSVs
were checked for freshness, coverage and valid IDs. Historical candidate CSVs
were not recreated. Final SHA-256: `37ab2f8f668dd6b01546b4743acbc91d91d9d042aef0cb1f3fd2e3c2cffa7c48`.

Fresh Kaggle public Recall@10: **0.72222 (reported by the user)**. The earlier evaluated file's
0.72303 score remains attached to its original hash. Fresh execution results are
recorded in `results/latest_fresh_run.json`. Notebook Markdown summaries were
refreshed from these results after execution; model code and settings were unchanged.


## Kaggle evaluation of the fresh full rerun — 2026-12-01

The user reported public Recall@10 **0.72222** for the fresh canonical CSV
(SHA-256 `37ab2f8f668dd6b01546b4743acbc91d91d9d042aef0cb1f3fd2e3c2cffa7c48`).

| Run | Local Recall@10 | Kaggle public Recall@10 |
|---|---:|---:|
| Previously evaluated 3e-5 + warm-up + 75/25 | 0.7020 | **0.72303** |
| Fresh full rerun, same configuration | **0.7055** | 0.72222 |

Public Recall@10 decreased by 0.00081 (0.081 percentage points), while local
Recall@10 increased by 0.0035. The fresh run gained 28 local successes and lost
21, for a net gain of seven. Local validation and public evaluation use different
queries, so a gain on one does not establish a gain on the other.

The dataset hashes and all train/dev/test BM25 candidate lists match. Dense,
ranking and lexical-evidence helper hashes match; dense and warm-up trained
checkpoint hashes differ after retraining. Training variability is consistent
with these observations, but a specific numerical source has not been isolated.
The earlier 0.72303 file remains the best recorded submission and is preserved
in the evaluated experiment directory. The fresh file is retained as the result
of this requested full rerun. No training settings or prediction logic were
changed to record this score.

### Note for the TA: full-retraining variability

The two observed runs above demonstrate that a complete rerun may yield different
weights, predictions and scores despite using the same selected configuration,
dataset and seed 42. Fixed seeds alone do not establish complete numerical
determinism. A specific numerical source has not been isolated, and these two
scores do not define a guaranteed range for future runs. Each Kaggle score is
attached to the SHA-256 of the file actually evaluated. See the
[README reproducibility note](README.md#reproducibility-note-for-the-ta) for the
TA-facing explanation and both measured results.
