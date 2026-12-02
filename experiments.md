# Experiment log

- Metric: Recall@10 unless another metric is named.
- Local validation: the same 2,000 held-out queries, seed 42.
- Local and Kaggle public results are labeled separately. A missing Kaggle score means no public result was recorded.
- Best recorded submission: **0.7020 local / 0.72303 Kaggle**.
- Latest full rerun: **0.7055 local / 0.72222 Kaggle**.

## Current selected setup

- BM25: per-review score sum, all metadata fields, title ×2, k1 = 4, b = 1; training-product exclusion off.
- Initial Contriever: one epoch at **3e-5**, batch size 16, 14,000 part-A queries and 875 steps.
- Negatives: one randomly chosen incorrect product from BM25's top 10, plus in-batch negatives.
- Candidate retrieval: equal BM25/dense RRF weights, constant 60 and 200 candidates.
- Reranking: plain category features and the fixed pairwise MLP; the stage-04 cross-encoder reference uses part B, two epochs, top 20 and weight 0.5.
- Supervised warm-up: one epoch at **1e-5**, weight decay 0.01, using 4,000 labeled part-A anchors; no pseudo-labels.
- Lexical evidence: listwise MLP, 64 hidden units and a 35-epoch training budget.
- Final ranking: **75% standardized lexical scores + 25% standardized warm-up scores**, then competition reranking.
- Competition settings: width 200, strength 1.5 and 14 iterations, jointly over dev/test predictions without test labels.
- Output: 10 distinct product IDs for each of 19,858 test queries.

## Early pipeline: run 2

- BM25 default: local **0.4110**; tuned BM25: **0.5020**, Kaggle **0.524** (rounded in the original record).
- Contriever zero-shot: local **0.4245**; one-epoch fine-tuning: **0.4480**.
- Hybrid RRF: local **0.5980**; adding the soft category score: **0.6020**.
- Listwise LTR: local **0.6525**; adding the cross-encoder: **0.6575**, Kaggle **0.6795**.
- Self-training: local **0.6590**, Kaggle **0.6776**.
- Sinkhorn assignment, T = 2 and 10 iterations: local **0.6835**, Kaggle **0.6948**.

## Rejected early changes

- **Run 1 — exclude training products:** BM25 looked better locally, 0.502 → 0.588, but Kaggle fell from 0.524 to **0.295**. The full pipeline scored **0.375**. Kept exclusion off.
- **Run 3 — three dense-training epochs:** dense local recall fell from 0.448 to **0.431**, despite 0.529 on training queries. Hybrid reached 0.610, but final local recall fell from 0.684 to **0.672**. Kept one epoch.
- **Run 4 — train the cross-encoder on all 18,000 training queries:** cross-encoder-stage local recall rose from 0.6575 to **0.6695**, but the later self-training stage fell from 0.6590 to 0.6495.
- Run 4's final local recall fell from 0.6835 to **0.6775**, and Kaggle fell from 0.6948 to **0.6925**. Kept the part-B, two-epoch cross-encoder.
- **Run 5 — add 12 review-spread features and trees:** the 17-feature MLP scored 0.6525 locally; the 29-feature MLP scored **0.6505**; trees alone scored **0.6455**.
- The MLP/tree blend reached **0.6585**; adding the cross-encoder reached **0.6595**, versus 0.6575 for the existing method. The small local gain was insufficient for adoption; kept `RUN_REVIEW_SPREAD = False`.

## Standalone baselines

- Tuned BM25: **0.5020 local / 0.52412 Kaggle**.
- Zero-shot Contriever: **0.4245 local / 0.45049 Kaggle**.
- Fine-tuned Contriever: **0.4490 local / 0.48292 Kaggle**.
- Hybrid BM25 + dense: **0.5995 local / 0.62765 Kaggle**.
- LTR alone: **0.6495 local**; LTR + fine-tuned cross-encoder: **0.6560 local / 0.67922 Kaggle**.
- Original reranker + Sinkhorn: **0.6705 local / 0.69281 Kaggle**.

## Reranking and lexical-evidence improvements

- Reused the same 200 candidates per query; the correct product was present for 94.8% of dev queries.
- Self-trained reranker + Sinkhorn: **0.6785 local / 0.693 Kaggle**.
- Wider Sinkhorn score blend: **0.6765 local**; best tested tree blend with competition: **0.6850 local**.
- Self-trained reranker + top-100 competition: **0.6920 local**.
- Field-evidence reranker before competition: **0.6655 local**.
- Self-trained + field-evidence scores, 50/50 standardized blend, top-200 competition: **0.7005 local / 0.71860 Kaggle**. Adopted this improvement at that stage.
- The exploratory script scored 0.7010 locally; its integrated notebook scored 0.7005. The Kaggle result belongs to the submitted integrated candidate.
- Lexical evidence adds IDF-weighted review/product coverage; competition adjusts each query's claim on products relative to competing queries.

## Full rerun on 2026-11-29

- Deleted 12 submission CSVs and reran notebooks 00–06 in **156 minutes**; regenerated nine valid CSVs.
- Default BM25: **0.4110 local / 0.43247 Kaggle**; tuned BM25: **0.5020 local**.
- Zero-shot dense: **0.4245 local / 0.45049 Kaggle**.
- Fine-tuned dense: **0.4465 local / 0.48343 Kaggle**.
- Hybrid retrieval: **0.6030 local / 0.62805 Kaggle**.
- LTR: **0.6485 local**; LTR + cross-encoder: **0.6550 local**.
- Self-trained ranker before final adjustment: **0.6420 local**, using 3,535 pseudo-labeled queries.
- Final lexical competition: **0.6930 local / 0.71537 Kaggle**.
- This rerun scored below the earlier 0.71860 submission, showing that retraining did not recreate its exact predictions.

## Cross-encoder versus the self-trained ranker

- Held candidates, the 50/50 lexical blend and top-200 competition settings fixed.
- Self-trained ranker + lexical evidence: **0.6930 local / 0.71537 Kaggle**.
- Original LTR + cross-encoder ordering + lexical evidence: **0.6965 local**, seven additional correct dev queries; no recorded Kaggle score.
- This comparison reordered the top 20 while preserving the original score distribution and remaining candidate scores.

## Assignment-style pseudo-labeling and supervised warm-up

- Followed `assignment_release/P2c.train-with-BERT-embedding-limited-label.ipynb`, Part B: labeled warm-up, confidence filtering, accumulating pseudo-labels and validation-based checkpoint selection.
- Adapted the objective to retrieval with InfoNCE and a 0.90 confidence threshold over the existing 200 candidates.
- Encoder-only local recall: initial checkpoint **0.4465**; labeled warm-up **0.4830**; next two epochs **0.4340** and **0.4210**.
- The later epochs added six and then three pseudo-labeled queries. Early stopping restored the labeled-only warm-up checkpoint.
- The experiment did not isolate pseudo-labeling from additional training epochs, so it did not establish a benefit from pseudo-labeling itself.
- Warm-up ranker before final blending: **0.6485 local**, versus 0.6420 for the earlier self-trained ranker.
- Warm-up + 50/50 lexical blend + competition: **0.6995 local / 0.71598 Kaggle**, versus 0.6930 / 0.71537.
- **Decision:** adopt one labeled-only warm-up epoch at 1e-5 on 4,000 anchors, then refresh dense features and retrain the ranker on part B.

## Cross-encoder after warm-up: rejected

- Held the warm-up model, 50/50 lexical blend, candidates and competition fixed; rescored the top 20 with cross-encoder weight 0.5.
- Before competition, local recall improved from 0.6615 to **0.6700**.
- After competition, local recall fell from 0.6995 to **0.6935**: 26 gains and 38 losses, a net loss of 12 queries.
- **Decision:** reject this additional cross-encoder step under the tested settings. No Kaggle score was recorded.

## Lexical / warm-up score-weight experiments

- Reused the same trained models, candidate pools and scores; only the standardized score weights changed.
- **25/75:** local **0.6935**; no recorded Kaggle score.
- **50/50:** local **0.6995 / Kaggle 0.71598**.
- **75/25:** local **0.7025 / Kaggle 0.71789**; six more correct dev queries than 50/50. **Adopted.**
- **85/15:** local **0.7025**, with eight gains and eight losses relative to 75/25.
- **90/10:** local **0.7020**.
- **100/0, lexical-only score:** local **0.6980**; exported for Kaggle, but no public score was recorded.
- **Decision:** keep 75/25; the follow-up weights did not improve local Recall@10.
- These were exploratory comparisons on one reused dev split; the six-query gain alone was not strong evidence of general improvement.

## Retrieval RRF hyperparameters

- Screened 20 combinations: BM25 weight 0.3–0.7 and RRF constants 10, 30, 60 and 100.
- Existing 50/50 weights, constant 60: **0.6030 local Recall@10 / 0.9490 Recall@200**.
- 40% BM25 / 60% dense, constant 10: **0.5605 / 0.9515**.
- Same 40/60 weights, constant 30: **0.5770 / 0.9510**; constant 60: **0.5815 / 0.9500**.
- The best-coverage setting gained five net correct-product inclusions in the top 200, but its initial Recall@10 was lower.
- **Decision:** keep equal weights and constant 60. The alternative was not tested through the downstream pipeline and had no Kaggle result.

## Contriever learning rate and negative selection

- Controls: same pretrained model, 14,000 part-A queries, 50,000 products, seed 42, one epoch, batch size 16, 875 steps and 128/160 review/product token limits.
- Kept in-batch negatives, review augmentation, BM25 candidates and hybrid settings fixed. These were retrieval-only tests; no downstream warm-up or final blend was applied.
- Random wrong product from BM25 top 10, **1e-5:** dense **0.4445**, hybrid **0.5915**, hybrid Recall@200 **0.9450**.
- Same negatives, **2e-5 fresh control:** dense **0.4465**, hybrid **0.5995**, hybrid Recall@200 **0.9480**.
- Same negatives, **3e-5:** dense **0.4520**, hybrid **0.6100**, hybrid Recall@200 **0.9510**.
- Same negatives, **5e-5:** dense **0.4460**, hybrid **0.6095**, hybrid Recall@200 **0.9485**.
- Always choose the highest-ranked wrong product, **2e-5:** dense **0.3850**, hybrid **0.5870**, hybrid Recall@200 **0.9430**.
- Highest-ranked wrong product, **1e-5:** dense **0.3860**, hybrid **0.5730**, hybrid Recall@200 **0.9405**.
- **Decision:** retain random-top-10 negatives and test 3e-5 through the full pipeline. Against the fresh 2e-5 control, 3e-5 gained 21 net top-10 successes and six net top-200 inclusions.
- All runs within the random-negative comparison used identical negative product IDs. No Kaggle scores were recorded for these retrieval-only trials.

## Full 3e-5 rerun: 75/25 versus lexical-only

- Rebuilt all seven stages from data and cached pretrained models in **151.6 minutes**; no experimental fine-tuned checkpoint was reused.
- Held BM25, RRF, category architecture, pairwise ranker, cross-encoder, lexical model and competition settings fixed.
- BM25: **0.5020 local**; zero-shot dense: **0.4245**; fine-tuned dense: **0.4490**.
- Hybrid: **0.6070 local**, with **0.9505 Recall@200**.
- Pairwise reranker: **0.6485 local**; fixed 0.5 cross-encoder reference: **0.6580**; warm-up ranker before final blending: **0.6510**.
- **Variant A — 75/25:** **0.7020 local / 0.72303 Kaggle**; 1,404 correct dev queries.
- **Variant B — lexical-only score:** **0.7000 local**; 1,400 correct dev queries; no recorded Kaggle score.
- Both variants shared all trained models, candidates and score arrays; only the blend weights differed. Lexical-only still used hybrid candidates, base features and competition.
- B gained 27 dev successes and lost 31 versus A. The four-query difference was small; the unadjusted paired p-value was 0.6940.
- The earlier 2e-5, 75/25 run scored 0.7025 locally and 0.71789 on Kaggle; it was a historical comparison, not a fresh paired control.
- **Decision:** adopt Variant A after its reported **0.72303** Kaggle score. This remains the best recorded public result.

## Fresh full notebook rerun on 2026-12-01

- Deleted all 15 CSVs in the main submissions folder, then executed notebooks 00–06 in **144.1 minutes** with the same selected settings.
- BM25: **0.5020 local**; zero-shot dense: **0.4245**.
- Fine-tuned dense: **0.4550 local**; hybrid: **0.6085**, with **0.9495 Recall@200**.
- Pairwise reranker: **0.6500 local**; reranker + cross-encoder: **0.6565**.
- Warm-up ranker before final blending: **0.6545 local**.
- **Final result: 0.7055 local / 0.72222 Kaggle**, with 1,411 correct dev queries.
- Validated all nine regenerated CSVs: 19,858 test queries each, correct query order and ten distinct catalog IDs per row.
- The current `submissions/2024320312_final.csv` is this fresh 0.72222 submission; the earlier 0.72303 file remains archived.

## Reproducibility note for the TA

- A full retraining run may produce different weights, predictions and scores despite the same dataset, settings and seed 42.
- The earlier best run scored **0.7020 local / 0.72303 Kaggle**; the fresh run scored **0.7055 / 0.72222**.
- The fresh run gained 28 dev successes and lost 21, a net gain of seven, while Kaggle fell by 0.00081 (0.081 percentage points). Local gains do not guarantee public-score gains.
- Dataset hashes and all BM25 candidate lists matched; the training-helper hashes matched, but the dense and warm-up weights differed.
- Fixed seeds alone do not establish complete numerical determinism. The specific numerical source of the variation has not been isolated; two runs do not define a guaranteed score range.
- An earlier clean rebuild also varied: **0.6810 local versus 0.6835**, after 164 minutes, despite the same selected settings.
- Public scores belong only to their evaluated CSV hashes. See the [full README note](README.md#reproducibility-note-for-the-ta).

## Project format and result records

- The stages were temporarily converted to sectioned Python scripts, then restored as seven explained Jupyter notebooks. Format-conversion checks reproduced saved predictions without retraining.
- `run_all.sh` now executes notebooks 00–06 in order and stops on the first error; executed outputs are saved in the local notebooks.
- Notebook 06 generates the current results table and framework figures, and assigns public scores only when CSV hashes match the recorded evaluations.
- Earlier best run and file hash: [`results/selected_experiment.json`](results/selected_experiment.json).
- Fresh rerun and file hashes: [`results/latest_fresh_run.json`](results/latest_fresh_run.json).
- Historical trial settings, results and source code are consolidated in [`results/experiment_history.zip`](results/experiment_history.zip); retired model weights and bulk prediction caches were removed.
- The selected run's trained artifacts, score arrays, rankings and evaluated submissions remain under `outputs/experiments/lr3e5_blend_full_rerun/`. Redundant ranking copies were removed after verifying exact reconstruction from the retained order arrays and candidates.
- [`results/cleanup_manifest.json`](results/cleanup_manifest.json) records the storage cleanup and checks that all 21,858 current query rankings stayed unchanged. No retraining or new CSV generation was involved.
