#!/usr/bin/env python3
"""Sectioned pipeline stage. Run this file or use run_all.sh."""

import os

os.environ.setdefault("MPLBACKEND", "Agg")


# %% [markdown]
# <sub>DATA304 Final Project · Stage 05</sub>


# %% [markdown]
# # 05. Supervised Warm-Up and Ablations
#
# The selected strategy uses an additional supervised warm-up epoch. Its complete pipeline scored **0.72303** on Kaggle. The pseudo-labeling alternatives remain documented in `experiments.md`.
#
# ### Method
# 1. Continue supervised encoder training on 4,000 labeled part-A queries.
# 2. Recompute dense features and retrain the ranker on part B.
# 3. Blend standardized scores with 25% warm-up and 75% lexical evidence.
# 4. Apply competition reranking to select the final ten product IDs.
#
# ### Methods and sources
# | Method | Assignment | Lecture |
# |---|---|---|
# | Supervised bi-encoder fine-tuning with InfoNCE | P4c | L10 Search 2 |
# | Point-, pair-, list-wise reranking | P4b | L10 Search 2 |
# | Warm-up checkpoint selection experiment | P2c Part B adaptation | L6 Classification 2 |
# | Field evidence and competition adjustment | Project extensions | |
#
# ### Inputs and outputs
# | | |
# |---|---|
# | **Reads** | `outputs/dense_ft/`, `ltr_*`, `X_*`, `hybrid_*`, `metrics_0*.json` |
# | **Writes** | `outputs/dense_warmup/` · `outputs/warmup_{dev,test}.pkl` · `outputs/metrics_05.json` · `submissions/2024320312_warmup.csv` |
#
# > **Constraints:** fixed seed 42 · tuned on dev only · data only from `data/` · no pretrained model trained on Amazon data · no review text sent to an LLM.


# %%
# === Setup (same in every notebook) ===
from collections import Counter, defaultdict
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

from project_utils import *          # paths, load_data, dev_split, recall_at_k, save/load, write_submission

set_seed(42)
catalog, train, test, taxonomy = load_data()
id2item = {it["item_id"]: it for it in catalog}
item_ids = np.array([it["item_id"] for it in catalog])          # row order of every item matrix
item_index = {iid: i for i, iid in enumerate(item_ids)}         # item_id -> row
tr, dev = dev_split(train)            # 18,000 / 2,000 — identical in every notebook
dev_gold = [q["item_id"] for q in dev]
display(print(len(catalog), len(train), len(test), len(taxonomy), "| tr/dev:", len(tr), len(dev)))


# %%
# === Config + inputs ===
import os, torch
from dense_utils import *
from rank_utils import *

QUICK = os.environ.get("QUICK") == "1"
RUN_WARMUP = True
LEXICAL_WEIGHT = 0.75           # evaluated on dev and Kaggle; warm-up weight is 0.25
N_ANCHOR = 4000                  # fixed labeled part-A examples for one supervised warm-up epoch

ltr_dev, ltr_test = load_pickle("ltr_dev"), load_pickle("ltr_test")
stats = load_pickle("ltr_stats")
X_b, y_b = np.load(OUTPUTS / "X_b.npy"), np.load(OUTPUTS / "y_b.npy")
X_dev, y_dev = np.load(OUTPUTS / "X_dev.npy"), np.load(OUTPUTS / "y_dev.npy")
X_test = np.load(OUTPUTS / "X_test.npy")
splits = {"dev": dev[:len(X_dev)], "test": test[:len(X_test)]}
cands = {k: [list(c) for c in load_pickle(f"hybrid_{k}")["ids"]][:len(splits[k])] for k in splits}
part_a, _ = ltr_split(tr)
tr_by_qid = {q["query_id"]: q for q in tr}
part_b = [tr_by_qid[qid] for qid in load_pickle("X_b_query_ids")]      # the exact queries behind X_b (Stage 04)
display(print(f"dev {len(X_dev):,} | test {len(X_test):,} | part B {len(X_b):,} | ranker: {stats['name']}"))


# %% [markdown]
# ---
# ## [Part A] Selected training strategy
#
# The P2c-style experiment selected its first, labeled-only warm-up epoch.
# Later epochs with pseudo-labels reduced encoder dev Recall@10. The selected
# warm-up ranker with lexical evidence and competition achieved dev Recall@10
# of 0.7020 and Kaggle public Recall@10 of 0.72303 with the 75/25 blend.
#
# Use 4,000 labeled part-A anchors, one additional epoch, and constant AdamW
# learning rate 1e-5. The starting checkpoint is Stage 02's fine-tuned encoder.


# %% [markdown]
# **Procedure**
# 1. Sample 4,000 labeled part-A queries with seed 42.
# 2. Attach the correct product and a BM25 hard negative.
# 3. Continue supervised encoder training for one epoch.
# 4. Recompute dense features and train the downstream ranker on part B.


# %%
WARMUP_EPOCHS = 1
WARMUP_LR = 1e-5
display(print(f"Supervised warm-up: {WARMUP_EPOCHS} epoch, lr={WARMUP_LR}, anchors={N_ANCHOR}"))


# %% [markdown]
# ---
# ## [Part B] Supervised warm-up and reranking
#
# All training pairs in this phase use known labels from part A. The same
# 4,000-query sample and hard-negative selection reproduce the selected
# experimental checkpoint. Recompute semantic features on the existing hybrid
# candidates and train the reranker on the disjoint part-B queries.


# %% [markdown]
# **Procedure**
# 1. Build labeled anchors and load the notebook-02 encoder.
# 2. Apply one supervised warm-up epoch with constant learning rate.
# 3. Re-encode products and queries, retrain the ranker and evaluate on dev.


# %%
# === Part B-1: labeled part-A warm-up examples ===
FIELDS = ["title", "store", "features", "description"]
rng = np.random.default_rng(42)
bm25_tr = dict(zip(*[load_pickle("bm25_tr")[k] for k in ["query_ids", "ids"]]))
anchor = []
for q in [part_a[i] for i in rng.permutation(len(part_a))[:64 if QUICK else N_ANCHOR]]:
    wrong = [i for i in bm25_tr[q["query_id"]][:10] if i != q["item_id"]]
    anchor.append({"reviews": review_texts(q), "pos": item_text(id2item[q["item_id"]], FIELDS),
                   "neg": item_text(id2item[wrong[rng.integers(len(wrong))]], FIELDS) if wrong else None, "cat": 0})
display(print(f"Supervised warm-up examples: {len(anchor):,}"))


# %%
# === Part B-2: reproduce the selected supervised warm-up checkpoint ===
res_warmup = None
if RUN_WARMUP:
    set_seed(42)
    model, tok = load_encoder(str(OUTPUTS / "dense_ft"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=WARMUP_LR, weight_decay=0.01)
    t0 = time.time()
    hist = train_biencoder(
        model, tok, anchor, epochs=WARMUP_EPOCHS, lr=WARMUP_LR, optimizer=optimizer,
        max_len_q=32 if QUICK else 128, max_len_d=24 if QUICK else 160,
    )
    print(f"Supervised warm-up: {len(hist)} steps, {(time.time() - t0) / 60:.1f} min")
    model.bert.save_pretrained(OUTPUTS / "dense_warmup")
    tok.save_pretrained(OUTPUTS / "dense_warmup")


# %%
# === Part B-3: new dense features for the SAME candidates, retrain the reranker, evaluate ===
def dense_feats(X, q, rev, item_emb, cand_lists):
    X = X.copy()
    rows = np.array([[item_index[i] for i in c] for c in cand_lists])
    f = {n: k for k, n in enumerate(FEATURES)}
    for s in range(0, len(X), 500):
        it = item_emb[rows[s:s + 500]]
        X[s:s + 500, :, f["dense_cos"]] = np.einsum("nh,nch->nc", q[s:s + 500], it)
        rv = np.einsum("nrh,nch->nrc", rev[s:s + 500].astype(np.float32), it)
        X[s:s + 500, :, f["dense_rev_max"]], X[s:s + 500, :, f["dense_rev_min"]] = rv.max(1), rv.min(1)
    X[:, :, f["dense_gap_to_best"]] = X[:, :, f["dense_cos"]] - X[:, :, f["dense_cos"]].max(1, keepdims=True)
    return X

if RUN_WARMUP:
    L = 24 if QUICK else 160
    item_emb_st = encode_texts(model, tok, [item_text(it, FIELDS) for it in catalog], max_len=L, normalize=True, desc="items")
    enc = {k: encode_instances(model, tok, inst, review_texts, max_len=32 if QUICK else 128, normalize=True, desc=k)
           for k, inst in {"b": part_b, "dev": splits["dev"], "test": splits["test"]}.items()}
    hyb_tr = load_pickle("hybrid_tr")
    hyb_tr = dict(zip(hyb_tr["query_ids"], hyb_tr["ids"]))
    cand_b = [list(hyb_tr[q["query_id"]]) for q in part_b]
    Xb2 = dense_feats(X_b, *enc["b"], item_emb_st, cand_b)
    Xd2 = dense_feats(X_dev, *enc["dev"], item_emb_st, cands["dev"])
    Xt2 = dense_feats(X_test, *enc["test"], item_emb_st, cands["test"])
    set_seed(42)
    kind = stats["name"].split("-")[0] if stats["name"].split("-")[0] in ("point", "pair") else "list"
    m2, st2 = train_ranker(Xb2, y_b, kind=kind, hidden=0 if "linear" in stats["name"] else 64)
    S_dev2, S_test2 = score_candidates(m2, st2, Xd2), score_candidates(m2, st2, Xt2)
    dev_gold_ = [q["item_id"] for q in splits["dev"]]
    st_dev, st_test = rerank(cands["dev"], S_dev2), rerank(cands["test"], S_test2)
    res_warmup = {"reranker (Stage 04)": recall_at_k(ltr_dev["ids"], dev_gold_, ks=(1, 10, 50)),
              "+ supervised warm-up": recall_at_k(st_dev, dev_gold_, ks=(1, 10, 50))}
    save_pickle({"query_ids": ltr_dev["query_ids"], "ids": st_dev, "scores": S_dev2, "top_scores": -np.sort(-S_dev2, axis=1)[:, :20]}, "warmup_dev")
    save_pickle({"query_ids": ltr_test["query_ids"], "ids": st_test, "scores": S_test2, "top_scores": -np.sort(-S_test2, axis=1)[:, :20]}, "warmup_test")
    if not QUICK:
        print(write_submission(test, st_test, f"{STUDENT_ID}_warmup"))
display(pd.DataFrame(res_warmup).T.round(4) if res_warmup else "skipped")


# %% [markdown]
# ---
# ## [Part C] Ablations
# Two tables for the report:
# 1. **Feature-group ablation:** retrain the reranker without one group at a time (BM25, dense, category, lexical aspects, hybrid rank, document).
# 2. **Pipeline table:** every stage's dev result, collected from `metrics_01`–`metrics_05`.


# %% [markdown]
# **Procedure**
# 1. Retrain the reranker on part B without each feature group; report dev Recall@10.
# 2. Assemble the pipeline-level table from the saved metrics.
# 3. Assemble the table; the final choice is made in Part D.


# %%
# === Part C-1: feature-group ablation (same objective as the best reranker) ===
kind = stats["name"].split("-")[0] if stats["name"].split("-")[0] in ("point", "pair") else "list"
hidden = 0 if "linear" in stats["name"] else 64
abl = {}
set_seed(42)
m_full, s_full = train_ranker(X_b, y_b, kind=kind, hidden=hidden)
abl["all features"] = recall_from_scores(score_candidates(m_full, s_full, X_dev), y_dev)
for group, feats in FEATURE_GROUPS.items():
    idx = [i for i, n in enumerate(FEATURES) if n not in feats]
    set_seed(42)
    m, s = train_ranker(X_b, y_b, kind=kind, hidden=hidden, feature_idx=idx)
    abl[f"without {group}"] = recall_from_scores(score_candidates(m, s, X_dev), y_dev)
s_abl = pd.Series(abl)
display(s_abl.round(4))


# %%
# === Part C-2: pipeline table from the saved metrics ===
M = {n: load_json(OUTPUTS / f"metrics_{n}.json") for n in ["01", "02", "03", "04"]}
rows = {
    "BM25 default (joined, k1=1.2, b=0.75)": M["01"]["default"],
    "BM25 tuned (final candidates)": M["01"]["final_dev"],
    "Dense zero-shot (Contriever)": M["02"]["dense_zero_shot"],
    "Dense fine-tuned (InfoNCE)": M["02"]["dense_fine_tuned"],
    "Hybrid BM25 + dense": M["02"]["hybrid"],
    f"+ soft category score (w={M['03']['best_w']})": M["03"]["soft_vs_hard"][f"+ soft category, w={M['03']['best_w']}"],
    "+ LTR reranker": M["04"]["dev_reranker_only"],
}
if M["04"]["ce_weight"] > 0:
    rows["+ fine-tuned cross-encoder (top-20)"] = M["04"]["dev_final"]
if res_warmup:
    rows["+ supervised warm-up"] = res_warmup["+ supervised warm-up"]
df_pipe = pd.DataFrame(rows).T[["R@1", "R@10", "MRR"]]

display(df_pipe.round(4))


# %% [markdown]
# ---
# ## [Part D] Selected lexical blend and competition adjustment
#
# Train the list-wise lexical evidence ranker on part B using the original
# 17 features plus field-specific rare-term overlap features. Standardize
# its scores and the supervised warm-up ranker's scores within each query.
# The selected final score is 75% lexical plus 25% warm-up.
#
# Apply competition adjustment jointly to dev and test candidates, using
# width 200, strength 1.5 and 14 iterations. Test labels are never used.
# The selected method is fixed to the Kaggle-evaluated Variant A; historical
# Sinkhorn and alternative blending experiments remain in experiments.md.
#
# The selected initial encoder learning rate is 3e-5. Its complete evaluated
# run achieved dev Recall@10 0.7020 and Kaggle public Recall@10 0.72303.


# %%
from lexical_evidence import LexicalEvidence

if res_warmup:
    evidence = LexicalEvidence(catalog)
    X_b_evidence = evidence.augment(X_b, part_b, cand_b)
    evidence_model, evidence_stats = train_ranker(X_b_evidence, y_b, kind="list", hidden=64, epochs=35)
    del X_b_evidence
    evidence_scores = {}
    for split, base_features in (("dev", X_dev), ("test", X_test)):
        scores = np.empty(base_features.shape[:2], dtype=np.float32)
        for start in range(0, len(scores), 500):
            batch = slice(start, start + 500)
            features = evidence.augment(base_features[batch], splits[split][batch], cands[split][batch])
            scores[batch] = score_candidates(evidence_model, evidence_stats, features)
        evidence_scores[split] = scores
    evidence_logits = standardize_scores(np.vstack([evidence_scores["dev"], evidence_scores["test"]]))


# %%
# Apply the Kaggle-evaluated 75/25 blend using the selected model scores.
assert RUN_WARMUP and LEXICAL_WEIGHT == 0.75
assert len(splits["dev"]) == 2000 and len(splits["test"]) == 19858
competition_inputs = list(cands["dev"]) + list(cands["test"])
competition_rows = np.array([[item_index[item] for item in row] for row in competition_inputs], dtype=np.int32)
warmup_logits = standardize_scores(np.vstack([S_dev2, S_test2]))
assert warmup_logits.shape == evidence_logits.shape == competition_rows.shape == (21858, 200)
assert np.isfinite(warmup_logits).all() and np.isfinite(evidence_logits).all()
np.save(OUTPUTS / "comparison_lexical_scores.npy", np.vstack([evidence_scores["dev"], evidence_scores["test"]]))
np.save(OUTPUTS / "comparison_warmup_scores.npy", np.vstack([S_dev2, S_test2]))
comparison_results = {}
variant_predictions = {}
for variant, lexical_weight in (("lexical75_warmup25", 0.75),):
    blended = lexical_weight * evidence_logits + (1 - lexical_weight) * warmup_logits
    order = competition_rerank(competition_rows, blended, width=200, strength=1.5)
    np.save(OUTPUTS / f"{variant}_order.npy", order)
    out = [[row[j] for j in indices] for row, indices in zip(competition_inputs, order)]
    n_dev = len(splits["dev"])
    metrics = recall_at_k(out[:n_dev], [q["item_id"] for q in splits["dev"]])
    comparison_results[variant] = {"lexical_weight": lexical_weight, "warmup_weight": 1-lexical_weight,
                                   "dev": metrics, "kaggle_public": None}
    variant_predictions[variant] = out
    for split, predictions in (("dev", out[:n_dev]), ("test", out[n_dev:])):
        save_pickle({"query_ids": [q["query_id"] for q in splits[split]], "ids": predictions}, f"{variant}_{split}")
    print("=== BLEND RESULT", variant, json.dumps(comparison_results[variant]), flush=True)

# Stage 06 reports the fixed, Kaggle-evaluated 75/25 branch.
for split in ("dev", "test"):
    save_pickle(load_pickle(f"lexical75_warmup25_{split}"), f"assign_{split}")
res_assign = {"no assignment": recall_at_k(load_pickle("warmup_dev")["ids"], [q["item_id"] for q in splits["dev"]]),
              "lexical competition": comparison_results["lexical75_warmup25"]["dev"]}
df_pipe.loc["+ lexical75 warmup25 competition"] = comparison_results["lexical75_warmup25"]["dev"]
save_json({"strategy": "supervised_warmup", "lexical_weight": 0.75, "warmup_weight": 0.25,
           "n_pseudo": 0, "self_training": None, "warmup": res_warmup, "feature_ablation": abl,
           "base": "warmup", "assignment": res_assign, "assignment_best": "lexical competition",
           "assignment_by_base": {"warmup": res_assign}, "pipeline": df_pipe.to_dict(orient="index"),
           "final": "assign", "blend_comparison": comparison_results}, "metrics_05")
save_json({"initial_contriever_lr": 3e-5, "warmup_lr": WARMUP_LR, "variants": comparison_results,
           "competition": {"width": 200, "strength": 1.5, "iterations": 14},
           "shared_model_scores": True, "variant_factor": "lexical/warmup score blending weight"}, "blend_comparison")
display(pd.DataFrame({name: value["dev"] for name, value in comparison_results.items()}).T)


# %% [markdown]
# ---
# ## Results and decisions
#
# The adopted supervised warm-up + lexical evidence + competition method scored
# **0.7020** on dev and **0.72303** on Kaggle. In an earlier 2e-5, 50/50-blend
# experiment, adding the cross-encoder afterward reduced dev Recall@10 from
# 0.6995 to 0.6935 and was rejected under those tested settings.
#
# ### Earlier self-training comparisons
#
# | Current run stage | Dev Recall@10 | Kaggle public Recall@10 |
# |---|---:|---:|
# | Reranker + cross-encoder | 0.6550 | |
# | Self-trained ranker | 0.6420 | |
# | Lexical evidence blend + competition reranking | **0.6930** | **0.71537** |
#
# The fresh run used 3,535 pseudo-labeled queries. The earlier best standalone
# submission achieved dev Recall@10 of 0.7005 and Kaggle Recall@10 of 0.71860.
#
# ### Earlier self-training experiments
# | Experiment (dev Recall@10) | Result |
# |---|---|
# | Reranker + cross-encoder (Stage 04) | 0.6575 (Kaggle 0.680) |
# | + self-training (pseudo-labels at ≥ 85% precision) | 0.659 (Kaggle 0.678) |
# | **+ one-to-one assignment (Sinkhorn, T = 2, 10 iterations)** | **0.6835** (Kaggle **0.695**) |
#
# - **Feature ablation** (removing one group from the reranker): bm25 −2.6, dense −3.1, lexical aspects −1.7, category −1.0, hybrid rank −0.7, document −0.4.
# - Self-training is neutral (+0.15 dev, −0.2 Kaggle).
# - The one-to-one assignment is the largest late gain (+2.5 dev, +1.7 Kaggle). It is not from the course: it is an addition of this project, applied jointly to dev and test predictions without using test labels.
