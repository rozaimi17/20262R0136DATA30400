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

Idea from the comparison pipeline ("challenger", built separately with Codex). 12 review-spread features (per-review BM25 / dense:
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

## Comparison system: full-catalog challenger

- Built with Codex as a private comparison. The original version removed all 20k training products from the candidates (dev 0.744, not comparable; same rule as run 1).
- Full-catalog version: dev 0.719 on the same 2,000 dev queries (paired p ≈ 0.0005 vs run 2), **Kaggle public 0.7025**.
- Its first stage is weaker than ours (hybrid 0.5125 vs 0.598); its gain comes from its reranker.

## Reproducibility check (one-command rebuild)

`bash run_all.sh` in a clean copy (code + notebooks + data only): all notebooks ran, 164 min.
Files without training were byte-identical to run 2; GPU (MPS) training is not bit-deterministic, so the final file differed
(dev R@10 0.6810 vs 0.6835; same settings chosen at every step).

## Run 6: fusion of our pipeline with the full-catalog challenger (notebooks 05b, 05c)

Notebook 05b rebuilds the challenger from `data/`. Notebook 05c fuses its final ranking with ours by reciprocal rank fusion over
our 200 hybrid candidates: score = 1/(10 + our rank) + 1/(10 + challenger rank), equal weights, constant 10 fixed before looking at dev.

| System (dev, 2,000 queries) | R@1 | R@10 | MRR |
|---|---|---|---|
| Our final system (run 2, assignment) | 0.340 | 0.6835 | 0.4495 |
| Challenger alone (top-128) | 0.3645 | 0.719 | 0.4832 |
| **Fusion (RRF, k=10)** | **0.3745** | **0.737** | **0.4943** |

- The fusion finds 167 dev products our system misses and loses 60 (paired sign test p = 7e-13).
- With the challenger's earlier full-catalog rankings, notebook 05c reproduced the comparison file byte for byte (SHA-256 241bb8e2…).
- Notebook 06 uses the fusion as the final system when it beats our final system on dev.
- Kaggle public of the fusion: to be filled in after upload. Numbers above are from run 2 + the earlier challenger run; the full rebuild replaces them.

## Run 7: challenger BM25 + word encoder replace notebooks 01–02 (current version)

Notebook 01 now uses the challenger's field BM25 (stemmed title / body / store indexes, words + word pairs) and notebook 02 its
word encoder (SVD start + contrastive training, trained on our part A). Notebooks 03–05 were adapted (category vectors = mean
product vector per leaf; reranker BM25 features from the new scorer; self-training retrains the word encoder). The challenger
rebuild and the fusion are now Parts E–F of notebook 05.

| Stage (dev Recall@10) | Run 2 + fusion (previous) | Run 7 (current) |
|---|---|---|
| BM25 | 0.502 | 0.407 |
| Dense | 0.448 | **0.4835** |
| Hybrid | **0.598** | 0.518 |
| + LTR reranker | **0.6525** | 0.6115 |
| + cross-encoder | **0.6575** | 0.6475 |
| + self-training | 0.659 | 0.617 (not used) |
| + one-to-one assignment (our final system) | **0.6835** | 0.6595 |
| Challenger alone | 0.719 | 0.719 |
| **Fusion (final)** | **0.737** | 0.714 |

- The word encoder beats Contriever, but the field BM25 is much weaker than our tuned BM25, so the first stage and every later stage drop.
- The fusion gains less (148 found vs 39 lost, against 167 vs 60 before) and is slightly below the challenger alone: with the same
  BM25 and encoder family in both systems, their mistakes overlap more.
- Decision (2026-11-26): keep run 7 as the current version.
- **Kaggle public (final = fusion): 0.71477**, best so far (run 2: 0.6948; challenger alone: 0.7025). The fusion's dev score (0.714) predicted Kaggle well.
- Runtime: 78 min for `run_all.sh` (04: 52 min, 05 incl. challenger rebuild: 21 min).
