#!/usr/bin/env python3
"""Sectioned pipeline stage. Run this file or use run_all.sh."""

import os

os.environ.setdefault("MPLBACKEND", "Agg")


# %% [markdown]
# <sub>DATA304 Final Project · Stage 04</sub>


# %% [markdown]
# # 04. Learning-to-Rank Reranker
#
# Notebooks 01–03 give, for every query, 200 hybrid candidates and many signals (BM25, dense, category, exact brand/title matches). A **learning-to-rank** model learns how to combine them into the final order — the required **fine-tuning with learning-to-rank** row. This is the second stage of the **multi-stage pipeline** (L11 p.15): a cheap retriever finds candidates, a stronger model orders them.
#
# ### Method
# 1. Build a feature vector for every (query, candidate) pair
# 2. Show why the reranker must train on queries the earlier models never saw (leakage)
# 3. Compare point-wise / pair-wise / list-wise objectives (Lecture 10) and look at feature importance
#    - Experiment (switch `RUN_REVIEW_SPREAD`, off): 12 review-spread features + a gradient-boosted tree blend
# 4. Fine-tuned cross-encoder on the top-20, fused with the reranker
# 5. Write the reranked Kaggle CSV and save scores for notebooks 05–06
#
# ---
#
# ### Methods and sources
# | Method | Assignment | Lecture |
# |---|---|---|
# | Point-, pair-, list-wise LTR losses | — | **L10 Search 2** pp.16–23 |
# | Two-stage ranking, cross-encoder | **P4b** “Stage 2: Re-ranking” (`CrossEncoder`) | **L11 Search 3** pp.7, 14–15 |
# | Early stopping + `deepcopy` of the best state | **P1d** / **P2c** loops | — |
# | Review-spread features, tree blend (experiment) | — | idea from the comparison pipeline in `experiments.md`; `HistGradientBoostingClassifier` is not from the lectures |
#
# ### Inputs and outputs
# | | |
# |---|---|
# | **Reads** | `bm25_*`, `dense_*`, `hybrid_*` pickles · `bm25_state.pkl` · `item_emb.npy`, `q_emb_*`, `rev_emb_*` · `cat_q_*`, `cat_item.npy` |
# | **Writes** | `outputs/ltr_model.pt`, `outputs/ltr_stats.pkl` · `outputs/X_{b,dev,test}.npy` · `outputs/ltr_{dev,test}.pkl` · `outputs/metrics_04.json` · `submissions/2024320312_ltr.csv` |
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
# === Config + load everything from notebooks 01-03 ===
import os, torch
from rank_utils import *

QUICK = os.environ.get("QUICK") == "1"
RUN_CROSS_ENCODER = True        # Part D zero-shot cross-encoder on dev (a few minutes)
RUN_CE_FINETUNE = True          # Part D: fine-tune the cross-encoder (~35 min, see CE_TRAIN_ON)
CE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CE_TRAIN_ON = "part_b"          # "part_b" = 4k part-B queries, reranker-top-10 negatives, 2 epochs (run 2, Kaggle final 0.6948)
                                # "all_tr" = all 18k tr queries, hybrid negatives, 1 epoch (run 4: CE stage dev +1.2, but Kaggle final 0.6925)
CE_TOP, CE_NEGS = 20, 5
RUN_REVIEW_SPREAD = False       # Part C-3 experiment (~3 min): +12 review-spread features and a tree blend; no dev gain -> off
CE_EPOCHS = 2 if CE_TRAIN_ON == "part_b" else 1

q_emb = {k: np.load(OUTPUTS / f"q_emb_{k}.npy") for k in ["tr", "dev", "test"]}
rev_emb = {k: np.load(OUTPUTS / f"rev_emb_{k}.npy") for k in ["tr", "dev", "test"]}
cat_q = {k: np.load(OUTPUTS / f"cat_q_{k}.npy") for k in ["tr", "dev", "test"]}
splits = {"tr": tr[:len(q_emb["tr"])], "dev": dev[:len(q_emb["dev"])], "test": test[:len(q_emb["test"])]}
cands = {k: [list(c) for c in load_pickle(f"hybrid_{k}")["ids"]] for k in splits}
rank_of = lambda name, k: {qid: {iid: r for r, iid in enumerate(ids, 1)}
                           for qid, ids in zip(load_pickle(f"{name}_{k}")["query_ids"], load_pickle(f"{name}_{k}")["ids"])}

leaf_l1 = sorted({c.split(">")[0].strip() for c in taxonomy})
l1_of_leaf = np.array([[float(c.split(">")[0].strip() == l) for l in leaf_l1] for c in taxonomy], dtype=np.float32)
ctx_base = {
    "item_index": item_index, "bm25": BM25Scorer(load_pickle("bm25_state")),
    "item_emb": np.load(OUTPUTS / "item_emb.npy"), "cat_item": np.load(OUTPUTS / "cat_item.npy"), "l1_of_leaf": l1_of_leaf,
    "item_store": [clean_text(it["store"]).lower() for it in catalog],
    "item_title_words": [content_words(it["title"]) for it in catalog],
    "item_log_len": np.log1p([len(item_text(it)) for it in catalog]).astype(np.float32),
    "item_desc_empty": np.array([float(not clean_text(it["description"])) for it in catalog], dtype=np.float32),
}
def ctx_for(kind, rows):
    return dict(ctx_base, q_emb=q_emb[kind][rows], rev_emb=rev_emb[kind][rows], cat_q=cat_q[kind][rows],
                bm25_rank=rank_of("bm25", kind), dense_rank=rank_of("dense", kind))

part_a, part_b = ltr_split(tr)
pos_in_tr = {q["query_id"]: i for i, q in enumerate(splits["tr"])}
rows_b = np.array([pos_in_tr[q["query_id"]] for q in part_b if q["query_id"] in pos_in_tr])
rows_a = np.array([pos_in_tr[q["query_id"]] for q in part_a if q["query_id"] in pos_in_tr])[:4000]   # same size as B, for Part B
display(print(f"part B queries: {len(rows_b):,} | dev: {len(splits['dev']):,} | test: {len(splits['test']):,} | candidates per query: {len(cands['dev'][0])}"))


# %% [markdown]
# ---
# ## [Part A] Features for every (query, candidate)
# | Group | Features | Why |
# |---|---|---|
# | BM25 | joined score, sum / max over the 5 reviews, gap to the query's best, rank | exact words; one precise review |
# | Dense | cosine of query / best / worst review vs. product, gap to best, rank | meaning without shared words |
# | Category | P(same leaf), P(same level-1) | wrong-category products (Stage 03) |
# | Aspects | store name in reviews, fraction of title words in reviews | Module 0 Task 5: strongest exact signals |
# | Document | log length, empty description | long/empty documents behave differently |
# | Hybrid | 1 / hybrid rank | the first-stage order itself |


# %% [markdown]
# **Procedure**
# 1. Build the feature tensors for part B (training), dev and test.
# 2. Check the candidate coverage (how often the gold item is among the 200 candidates — the ceiling of any reranker).
# 3. Compare average feature values of gold vs. wrong candidates.


# %%
# === Part A-1: feature tensors [queries, 200 candidates, 17 features] ===
t0 = time.time()
inst_b = [splits["tr"][i] for i in rows_b]
X_b, y_b = build_features(inst_b, [cands["tr"][i] for i in rows_b], ctx_for("tr", rows_b), review_texts, desc="part B")
all_dev = np.arange(len(splits["dev"]))
X_dev, y_dev = build_features(splits["dev"], cands["dev"], ctx_for("dev", all_dev), review_texts, desc="dev")
print(f"X_b {X_b.shape} | X_dev {X_dev.shape} | {time.time() - t0:.0f}s")

# === Part A-2: coverage = ceiling of the reranker ===
display(print(f"gold among candidates — part B: {y_b.max(1).mean():.4f} | dev: {y_dev.max(1).mean():.4f}"))


# %%
# === Part A-3: gold vs. wrong candidates (dev) ===
gold_mask = y_dev.astype(bool)
display(pd.DataFrame({"gold (mean)": X_dev[gold_mask].mean(0), "wrong (mean)": X_dev[~gold_mask].mean(0)}, index=FEATURES).round(3))


# %% [markdown]
# ---
# ## [Part B] Leakage: why the reranker trains on part B
# The dense model and the category classifier were trained on **part A**. On those queries their scores are **too good**
# (the model has seen the answer), so a reranker trained there learns to over-trust them — and then fails on new queries.
# We demonstrate it: train the same list-wise ranker on 4,000 part-A queries vs. the 4,000 part-B queries and evaluate both on dev.


# %% [markdown]
# **Procedure**
# 1. Build features for 4,000 part-A queries.
# 2. Train one list-wise ranker on part A and one on part B; compare dev Recall@10.


# %%
inst_a = [splits["tr"][i] for i in rows_a]
X_a, y_a = build_features(inst_a, [cands["tr"][i] for i in rows_a], ctx_for("tr", rows_a), review_texts, desc="part A")
res_B = {}
for name, (X, y) in {"trained on part A (seen by dense model)": (X_a, y_a), "trained on part B (unseen)": (X_b, y_b)}.items():
    m, st = train_ranker(X, y, kind="list")
    res_B[name] = {"train-split R@10 (val)": st["val_r10"], "dev R@10": recall_from_scores(score_candidates(m, st, X_dev), y_dev)}
print("coverage part A:", round(float(y_a.max(1).mean()), 4))
display(pd.DataFrame(res_B).T.round(4))


# %% [markdown]
# ---
# ## [Part C] Point-wise vs. pair-wise vs. list-wise (Lecture 10)
# - **Point-wise:** each candidate alone — "is this the right product?" (binary cross-entropy).
# - **Pair-wise (RankNet):** the gold product must score above each wrong one — $\log(1+e^{s_{neg}-s_{pos}})$.
# - **List-wise:** softmax over all 200 candidates, cross-entropy on the gold one — directly optimises the whole ranking.
#
# Same MLP (17 → 64 → 32 → 1), same training data (part B), early stopping on 10% of part B.


# %% [markdown]
# **Procedure**
# 1. Train the three objectives (and a linear list-wise model as a simpler baseline).
# 2. Report dev Recall@1/10/50 and MRR next to the hybrid order (no reranking).
# 3. Permutation importance of the best model: drop in dev Recall@10 when one feature group is shuffled.


# %%
# === Part C-1: objectives ===
def metrics_from_scores(S, y):
    order = np.argsort(-S, axis=1)
    ranks = np.argmax(np.take_along_axis(y, order, axis=1), axis=1) + 1
    found = y.max(1) > 0
    out = {f"R@{k}": float(np.mean(found & (ranks <= k))) for k in (1, 10, 50)}
    out["MRR"] = float(np.mean(np.where(found, 1.0 / ranks, 0.0)))
    return out

no_rerank = -np.arange(X_dev.shape[1])[None, :].repeat(len(X_dev), 0).astype(np.float32)
res_C = {"hybrid order (no reranker)": metrics_from_scores(no_rerank, y_dev)}
rankers = {}
for name, kind, hidden in [("point-wise MLP", "point", 64), ("pair-wise MLP (RankNet)", "pair", 64),
                           ("list-wise MLP", "list", 64), ("list-wise linear", "list", 0)]:
    set_seed(42)
    m, st = train_ranker(X_b, y_b, kind=kind, hidden=hidden)
    rankers[name] = (m, st)
    res_C[name] = metrics_from_scores(score_candidates(m, st, X_dev), y_dev)
df_C = pd.DataFrame(res_C).T
BEST_RANKER = "pair-wise MLP (RankNet)"  # frozen selected ranker
print("best reranker on dev:", BEST_RANKER)
display(df_C.round(4))


# %%
# === Part C-2: permutation importance by feature group (dev) ===
model, stats = rankers[BEST_RANKER]
base_r10 = recall_from_scores(score_candidates(model, stats, X_dev), y_dev)
rng = np.random.default_rng(42)
imp = {}
for group, feats in FEATURE_GROUPS.items():
    Xp = X_dev.copy()
    perm = rng.permutation(len(Xp))
    for f_name in feats:
        Xp[:, :, FEATURES.index(f_name)] = X_dev[perm][:, :, FEATURES.index(f_name)]   # shuffle across queries
    imp[group] = base_r10 - recall_from_scores(score_candidates(model, stats, Xp), y_dev)
s_imp = pd.Series(imp).sort_values()
s_imp.plot(kind="barh", figsize=(6, 3.5), color="skyblue", edgecolor="black", title="Drop in dev R@10 when a group is shuffled")
plt.tight_layout(); show_plot("04_rerank_ltr_01")
display(s_imp.round(4))


# %% [markdown]
# ### [Part C-3] Experiment: review-spread features + gradient-boosted trees (switch `RUN_REVIEW_SPREAD`, off)
# The features above see the 5 reviews only through a sum/max (BM25) or max/min (dense). This experiment adds **12 review-spread features**
# (`rank_utils.REV_SPREAD_FEATURES`): for BM25 and dense separately, the mean of the 2 lowest / the median / the mean of the 2 highest review scores,
# in how many of the 5 reviews the candidate is in that review's top-10 or top-1, and its mean log rank over the reviews.
# It also blends a **gradient-boosted tree classifier** with the MLP: `z(MLP) + w · z(trees)`, z-scored within each query.
# The idea comes from the comparison pipeline described in `experiments.md` (Kaggle 0.702).


# %% [markdown]
# **Procedure**
# 1. Compute the 12 features for part B and dev; compare gold vs. wrong candidates.
# 2. Train the list-wise MLP on 17 + 12 = 29 features (same seed and settings).
# 3. Train the trees on all part-B (query, candidate) rows; grid `w ∈ {0.25, 0.5, 1}` on dev.
# 4. Kept only if it beats the 17-feature reranker clearly on dev (it did not — see Results).


# %%
# === Part C-3: experiment — review-spread features + tree blend (RUN_REVIEW_SPREAD, default off) ===
res_spread = None
if RUN_REVIEW_SPREAD:
    from sklearn.ensemble import HistGradientBoostingClassifier
    sp_b = review_spread_features(inst_b, [cands["tr"][i] for i in rows_b], ctx_for("tr", rows_b), review_texts)
    sp_dev = review_spread_features(splits["dev"], cands["dev"], ctx_for("dev", all_dev), review_texts)
    X2_b, X2_dev = np.concatenate([X_b, sp_b], -1), np.concatenate([X_dev, sp_dev], -1)
    sp_gold = y_dev.astype(bool)
    display(pd.DataFrame({"gold (mean)": sp_dev[sp_gold].mean(0), "wrong (mean)": sp_dev[~sp_gold].mean(0)}, index=REV_SPREAD_FEATURES).round(3))

    sp_z = lambda a: (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-6)
    set_seed(42)
    m29, s29 = train_ranker(X2_b, y_b, kind="list")
    S29 = score_candidates(m29, s29, X2_dev)
    sp_keep = y_b.max(1) > 0
    gbt = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                         early_stopping=True, validation_fraction=0.1, random_state=42)
    gbt.fit(X2_b[sp_keep].reshape(-1, X2_b.shape[2]), y_b[sp_keep].ravel())
    S_gbt = gbt.decision_function(X2_dev.reshape(-1, X2_dev.shape[2])).reshape(X2_dev.shape[:2])

    res_spread = {"list-wise MLP, 17 features": metrics_from_scores(score_candidates(model, stats, X_dev), y_dev),
                  "list-wise MLP, 29 features": metrics_from_scores(S29, y_dev),
                  "trees alone (29 features)": metrics_from_scores(S_gbt, y_dev)}
    for w in [0.25, 0.5, 1.0]:
        res_spread[f"MLP (29) + {w} x trees"] = metrics_from_scores(sp_z(S29) + w * sp_z(S_gbt), y_dev)
display(pd.DataFrame(res_spread).T.round(4) if res_spread else "Part C-3 skipped (RUN_REVIEW_SPREAD = False); results in 'Results and decisions'")


# %% [markdown]
# ---
# ## [Part D] Fine-tuned cross-encoder on the top-20
# A **cross-encoder** reads the reviews and the product text *together* (full self-attention across both, L11 p.7). It is more accurate than
# comparing two separate vectors but far slower, so it only rescores the **top-20** of the reranker (multi-stage pipeline, L11 p.15).
#
# - Start from the P4b model `cross-encoder/ms-marco-MiniLM-L-6-v2` (MS MARCO web search, not Amazon data).
# - **Fine-tune** it on part-B queries: (reviews, gold product) = 1, (reviews, a wrong product from the reranker's top-10) = 0 → binary cross-entropy (point-wise, L10 pp.16–17).
# - **Score fusion:** in the top-20, final score = z(reranker) + w · z(cross-encoder), where z standardises scores within a query; tune w on dev.


# %% [markdown]
# **Procedure**
# 1. Zero-shot baseline: cross-encoder scores for the top-20 dev candidates.
# 2. Fine-tune on part-B pairs (gold vs. 5 hard negatives, 2 epochs).
# 3. Compare reranker / cross-encoder alone / fused with w ∈ {0.25, 0.5, 1, 2}; choose w on dev.


# %%
from sentence_transformers import CrossEncoder
S_dev = score_candidates(model, stats, X_dev)
ltr_dev = rerank(cands["dev"], S_dev)
top_dev = -np.sort(-S_dev, axis=1)[:, :CE_TOP]                 # reranker scores aligned with ltr_dev[:, :CE_TOP]
dev_gold_all = [q["item_id"] for q in splits["dev"]]
res_D, ce, CE_W = {}, None, 0.0

def ce_scores(ce, instances, ranked, top=CE_TOP, batch=64):
    """Cross-encoder score for (joined reviews, product text) of the top candidates -> [n, top]."""
    pairs = [(" ".join(review_texts(q))[:2000], item_text(id2item[i])[:1000]) for q, r in zip(instances, ranked) for i in r[:top]]
    return np.asarray(ce.predict(pairs, batch_size=batch, show_progress_bar=False), dtype=np.float32).reshape(len(instances), top)

def zscore(a):
    return (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-6)

def fuse_top(ranked, ltr_top, ce_top, w):
    """Reorder the top-CE_TOP by z(reranker) + w * z(cross-encoder); the rest keeps its order. Returns (lists, fused top scores)."""
    comb = zscore(ltr_top) + w * zscore(ce_top)
    order = np.argsort(-comb, axis=1)
    lists = [[r[j] for j in o] + list(r[CE_TOP:]) for r, o in zip(ranked, order)]
    return lists, np.take_along_axis(comb, order, axis=1)

if RUN_CROSS_ENCODER:
    ce = CrossEncoder(CE_MODEL, max_length=512)
    n_ce = 200 if QUICK else len(splits["dev"])
    gold = dev_gold_all[:n_ce]
    res_D["reranker"] = recall_at_k(ltr_dev[:n_ce], gold, ks=(1, 10))
    ce_zs = ce_scores(ce, splits["dev"][:n_ce], ltr_dev[:n_ce])
    res_D["cross-encoder zero-shot (top-20)"] = recall_at_k(fuse_top(ltr_dev[:n_ce], top_dev[:n_ce], ce_zs, 1e6)[0], gold, ks=(1, 10))

    if RUN_CE_FINETUNE:
        # --- training pairs from part B: gold = 1, wrong products from the reranker's top-10 = 0
        # Run 4 experiment (dev): more queries beat more epochs -> train on all 18k tr queries, negatives from the hybrid top-10
        if CE_TRAIN_ON == "all_tr":
            ce_queries, ce_ranked = splits["tr"], cands["tr"]
        else:
            ce_queries, ce_ranked = inst_b, rerank([cands["tr"][i] for i in rows_b], score_candidates(model, stats, X_b))
        pairs, labels = [], []
        for q, r in zip(ce_queries[:200] if QUICK else ce_queries, ce_ranked):
            text = " ".join(review_texts(q))[:2000]
            pairs.append((text, item_text(id2item[q["item_id"]])[:1000])); labels.append(1.0)
            for i in [x for x in r[:10] if x != q["item_id"]][:CE_NEGS]:
                pairs.append((text, item_text(id2item[i])[:1000])); labels.append(0.0)
        tok_ce, mdl = ce.tokenizer, ce.model
        opt = torch.optim.AdamW(mdl.parameters(), lr=2e-5, weight_decay=0.01)
        rng = np.random.default_rng(42); torch.manual_seed(42)
        t0 = time.time()
        for ep in range(CE_EPOCHS):
            mdl.train()
            order = rng.permutation(len(pairs))
            for s in tqdm(range(0, len(order), 16), desc=f"CE epoch {ep + 1}", leave=False):
                b = order[s:s + 16]
                enc = tok_ce([pairs[i][0] for i in b], [pairs[i][1] for i in b], truncation=True, max_length=512,
                             padding=True, return_tensors="pt").to(mdl.device)
                logits = mdl(**enc).logits.squeeze(-1)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor([labels[i] for i in b], device=mdl.device))
                opt.zero_grad(); loss.backward(); opt.step()
        mdl.eval()
        print(f"cross-encoder fine-tuning: {len(pairs):,} pairs x {CE_EPOCHS} epochs | {(time.time() - t0) / 60:.1f} min")
        ce.save(str(OUTPUTS / "ce_ft"))

    ce_dev = ce_scores(ce, splits["dev"][:n_ce], ltr_dev[:n_ce])
    tag = "fine-tuned" if RUN_CE_FINETUNE else "zero-shot"
    res_D[f"cross-encoder {tag} alone (top-20)"] = recall_at_k(fuse_top(ltr_dev[:n_ce], top_dev[:n_ce], ce_dev, 1e6)[0], gold, ks=(1, 10))
    for w in [0.25, 0.5, 1.0, 2.0]:
        res_D[f"reranker + {w} x CE ({tag})"] = recall_at_k(fuse_top(ltr_dev[:n_ce], top_dev[:n_ce], ce_dev, w)[0], gold, ks=(1, 10))
    best_key = max((k for k in res_D if k.startswith("reranker +")), key=lambda k: (res_D[k]["R@10"], res_D[k]["R@1"]))
    if res_D[best_key]["R@10"] >= res_D["reranker"]["R@10"]:
        CE_W = float(best_key.split(" + ")[1].split(" x")[0])
    print("chosen cross-encoder weight on dev:", CE_W)
CE_W = 0.5  # frozen selected Stage-04 cross-encoder weight
display(pd.DataFrame(res_D).T.round(4) if res_D else "Part D skipped")


# %% [markdown]
# ---
# ## [Part E] Kaggle submission + save for notebooks 05–06
# Dev and test go through **exactly the same** final step: reranker → (if chosen on dev) cross-encoder fusion on the top-20.
# We also save the final **top-20 scores** (aligned with the final order) for the one-to-one assignment in Stage 05.


# %% [markdown]
# **Procedure**
# 1. Build test features, rerank, apply the cross-encoder fusion if w > 0, write `2024320312_ltr.csv`.
# 2. Save the model, feature tensors and final scores; log dev + Kaggle Recall@10.


# %%
all_test = np.arange(len(splits["test"]))
X_test, _ = build_features(splits["test"], cands["test"], ctx_for("test", all_test), review_texts, desc="test")
S_test = score_candidates(model, stats, X_test)
ltr_test = rerank(cands["test"], S_test)
top_test = -np.sort(-S_test, axis=1)[:, :CE_TOP]

final_dev, final_dev_top = ltr_dev, top_dev
final_test, final_test_top = ltr_test, top_test
if CE_W > 0:
    t0 = time.time()
    ce_dev_all = ce_scores(ce, splits["dev"], ltr_dev)
    final_dev, final_dev_top = fuse_top(ltr_dev, top_dev, ce_dev_all, CE_W)
    ce_test = ce_scores(ce, splits["test"], ltr_test)
    final_test, final_test_top = fuse_top(ltr_test, top_test, ce_test, CE_W)
    print(f"cross-encoder on dev + test: {(time.time() - t0) / 60:.1f} min")
if not QUICK:
    print(write_submission(test, final_test, f"{STUDENT_ID}_ltr"))

torch.save(model.state_dict(), OUTPUTS / "ltr_model.pt")
save_pickle({k: v for k, v in stats.items() if k != "history"} | {"name": BEST_RANKER, "ce_weight": CE_W}, "ltr_stats")
np.save(OUTPUTS / "X_b.npy", X_b); np.save(OUTPUTS / "y_b.npy", y_b)
save_pickle([q["query_id"] for q in inst_b], "X_b_query_ids")          # which tr queries the rows of X_b are
np.save(OUTPUTS / "X_dev.npy", X_dev); np.save(OUTPUTS / "y_dev.npy", y_dev); np.save(OUTPUTS / "X_test.npy", X_test)
save_pickle({"query_ids": [q["query_id"] for q in splits["dev"]], "ids": final_dev, "scores": S_dev, "top_scores": final_dev_top}, "ltr_dev")
save_pickle({"query_ids": [q["query_id"] for q in splits["test"]], "ids": final_test, "scores": S_test, "top_scores": final_test_top}, "ltr_test")
m_final = recall_at_k(final_dev, dev_gold_all)
save_json({"leakage": res_B, "objectives": res_C, "best": BEST_RANKER, "importance": imp, "cross_encoder": res_D,
           "ce_weight": CE_W, "review_spread": res_spread, "dev_reranker_only": recall_at_k(ltr_dev, dev_gold_all), "dev_final": m_final}, "metrics_04")
print("dev (reranker only):", fmt(recall_at_k(ltr_dev, dev_gold_all)))
display(print("dev (final, + CE)  :", fmt(m_final)))


# %% [markdown]
# ---
# ## Results and decisions
#
# | Current run stage | Dev Recall@10 |
# |---|---:|
# | Hybrid retrieval | 0.6070 |
# | Selected pair-wise MLP | 0.6485 |
# | Reranker + fine-tuned cross-encoder, fixed weight 0.5 | 0.6580 |
#
# The current `2024320312_ltr.csv` awaits a Kaggle score.
# The recorded 0.67922 belongs to an earlier submission.
#
# ### Earlier reranking experiments
# | Experiment (dev Recall@10) | Result |
# |---|---|
# | Hybrid order (no reranker) | 0.598 |
# | Point-wise / pair-wise (RankNet) / list-wise MLP | 0.6455 / 0.649 / **0.6525** |
# | List-wise linear | 0.6075 |
# | Reranker trained on part A (seen by dense model) vs part B (unseen) | 0.640 vs 0.6525 → train on part B |
# | Cross-encoder zero-shot / fine-tuned alone (top-20) | 0.4945 / 0.5605 |
# | **List-wise MLP + 0.5 × fine-tuned cross-encoder** | **0.6575** (Kaggle **0.680**) |
#
# **Experiment: a stronger cross-encoder**
# - Rescoring the top-30 or top-50 instead of the top-20 did not help (0.6555 / 0.6565).
# - Training on all 18k tr queries for 1 epoch (`CE_TRAIN_ON = "all_tr"`) raised this stage to 0.6695 on dev. The final system did not improve: dev 0.6775 vs 0.6835, Kaggle 0.6925 vs 0.6948.
# - Kept the part-B setting. Run files deleted after the decision; numbers recorded here.
#
# **Experiment: review-spread features + trees (Part C-3, `RUN_REVIEW_SPREAD`) — rejected**
# | System (dev) | R@1 | R@10 |
# |---|---|---|
# | List-wise MLP, 17 features | 0.321 | 0.6525 |
# | List-wise MLP, 29 features (+12 review-spread) | 0.322 | 0.6505 |
# | Trees alone | 0.307 | 0.6455 |
# | MLP (29) + 0.25 × trees | 0.3195 | 0.6585 |
# | MLP (29) + 0.25 × trees + 0.25 × cross-encoder | 0.326 | 0.6595 (vs **0.6575** kept) |
# - The new features separate gold from wrong candidates (gold is in a review's top-10 in 1.4 of 5 reviews, wrong ones in 0.25), but the 17 features already carry this through the BM25 sum/max and dense max/min.
# - Final gain +0.2 pt is within dev noise (±1 pt), below the 0.5-pt bar → kept off.
