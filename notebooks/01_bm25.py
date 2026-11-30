#!/usr/bin/env python3
"""Sectioned pipeline stage. Run this file or use run_all.sh."""

import os

os.environ.setdefault("MPLBACKEND", "Agg")


# %% [markdown]
# <sub>DATA304 Final Project · Stage 01</sub>


# %% [markdown]
# # 01. BM25 Lexical Retrieval
#
# We build the first real retriever: **BM25** over the product catalog, using the five reviews as the query. It gives the required **BM25 row** of the results table, our first Kaggle submission, and the **candidate lists** that every later stage reranks.
#
# ### Method
# 1. Implement BM25 with sparse matrices (fast enough for ~40k long queries × 50k products)
# 2. Compare ways of turning 5 reviews into a query (joined vs. one-by-one + fusion)
# 3. Tune `k1`, `b` and the document fields
# 4. Test excluding training items from the candidates (Module 0, Task 4)
# 5. Save top-200 candidates for train / dev / test and write the first Kaggle CSVs
#
# ---
#
# ### Methods and sources
# | Method | Assignment | Lecture |
# |---|---|---|
# | Inverted index, BM25 formula (IDF, k1, b) | **P4b** `bm25_search`, `make_run_bm25` | **L9 Search 1** pp.35–48 |
# | TF-IDF as sparse matrices, fast top-k with `argpartition` | **P4a** `build_tfidf_index`, `tfidf_search` | **L2 Vectors 1** pp.19–34 |
# | Rank fusion | **P4b** `ensemble_runs` | **L11 Search 3** p.15 |
# | Recall@k evaluation | **P4a** `evaluate_run` | **L9** pp.15–16 |
#
# ### Inputs and outputs
# | | |
# |---|---|
# | **Reads** | `data/` only |
# | **Writes** | `outputs/bm25_{tr,dev,test}.pkl` (top-200 ids + scores) · `outputs/bm25_state.pkl` · `outputs/metrics_01.json` · `submissions/2024320312_bm25_default.csv`, `submissions/2024320312_bm25.csv`, `submissions/2024320312_bm25_excl.csv` |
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


# %% [markdown]
# ---
# ## [Part A] BM25 retriever
# BM25 scores a document $d$ for a query $q$ as
#
# $$\text{BM25}(q,d)=\sum_{t\in q} w_q(t)\cdot \text{IDF}(t)\cdot\frac{tf(t,d)\,(k_1+1)}{tf(t,d)+k_1\left(1-b+b\frac{|d|}{\text{avgdl}}\right)}$$
#
# - **IDF** rewards rare words (a brand name) over common ones ("great").
# - **$k_1$** saturates term frequency: the 10th "curtain" adds much less than the 1st.
# - **$b$** normalises by document length: long feature lists should not win just by containing more words.
#
# P4b used `rank_bm25`, which loops over queries in Python — too slow for 40k queries of 5 reviews each.
# Here the document part of the formula is **precomputed once** as a sparse matrix $W$ (documents × terms),
# so scoring a batch of queries is a single sparse matrix product $Q\,W^\top$ (like P4a's TF-IDF dot product).


# %% [markdown]
# **Procedure**
# 1. Tokenise the catalog with `CountVectorizer` (lowercase, English stopwords removed).
# 2. Compute IDF and the BM25 weight of every (document, term) pair; store as a sparse matrix.
# 3. Score a batch of queries with one sparse product; take the top-k with `argpartition` (P4a).
# 4. Sanity check on one dev query: print the gold title and the top-3 retrieved titles (metadata only).


# %%
# === Part A-1 & A-2: BM25 as sparse matrices ===
import scipy.sparse as sp
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

TOKEN_PATTERN = r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9]+\b"   # words of >= 2 letters/digits

class BM25:
    """Okapi BM25 over a fixed document collection.
    fit()        : tokenise documents once (term-frequency matrix)
    set_params() : (re)compute the BM25 weight matrix for given k1, b — cheap, so tuning is fast
    search()     : score many queries at once with a sparse matrix product."""

    def __init__(self, k1=1.2, b=0.75, query_tf="log"):
        self.k1, self.b, self.query_tf = k1, b, query_tf
        self.vec = CountVectorizer(lowercase=True, token_pattern=TOKEN_PATTERN,
                                   stop_words=list(ENGLISH_STOP_WORDS), dtype=np.float32)

    def fit(self, docs, doc_ids):
        self.doc_ids = np.asarray(doc_ids)
        self.tf = self.vec.fit_transform(docs).tocsr().astype(np.float32)   # [n_docs, vocab]
        self.dl = np.asarray(self.tf.sum(axis=1)).ravel()                    # document lengths |d|
        df = np.asarray((self.tf > 0).sum(axis=0)).ravel()                   # document frequency per term
        n = self.tf.shape[0]
        self.idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)  # smoothed IDF (L9 pp.43-44)
        return self.set_params(self.k1, self.b)

    def set_params(self, k1, b):
        self.k1, self.b = k1, b
        coo = self.tf.tocoo()
        norm = k1 * (1 - b + b * self.dl[coo.row] / self.dl.mean())        # length normalisation (L9 pp.45-48)
        w = self.idf[coo.col] * coo.data * (k1 + 1) / (coo.data + norm)
        self.WT = sp.csr_matrix((w.astype(np.float32), (coo.row, coo.col)), shape=coo.shape).T.tocsr()
        return self

    def query_matrix(self, queries):
        # Query term weights w_q(t): raw count, binary, or 1+log(count) (dampens words repeated across reviews)
        q = self.vec.transform(queries).tocsr().astype(np.float32)
        if self.query_tf == "binary":
            q.data[:] = 1.0
        elif self.query_tf == "log":
            q.data = 1.0 + np.log(q.data)
        return q

    def score(self, queries):
        """Dense score matrix [n_queries, n_docs] for a (small) batch of queries."""
        return (self.query_matrix(queries) @ self.WT).toarray()

    def search(self, queries, topk=200, batch=256, mask=None, desc="BM25"):
        """Top-k (ids, scores) for every query. mask: optional bool [n_queries?, n_docs] -> -inf (excluded)."""
        all_ids, all_sc = [], []
        for s in tqdm(range(0, len(queries), batch), desc=desc, leave=False):
            sc = self.score(queries[s:s + batch])
            if mask is not None:
                sc[mask[s:s + batch] if mask.ndim == 2 else np.broadcast_to(mask, sc.shape)] = -np.inf
            ids, top = topk_rows(sc, topk)
            all_ids.append(self.doc_ids[ids]); all_sc.append(top)
        return np.vstack(all_ids), np.vstack(all_sc)

def topk_rows(scores, k):
    """Indices and values of the k largest entries per row, sorted (P4a argpartition trick)."""
    idx = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    part = np.take_along_axis(scores, idx, axis=1)
    order = np.argsort(-part, axis=1, kind="stable")
    return np.take_along_axis(idx, order, axis=1), np.take_along_axis(part, order, axis=1)

# Build the index over all 50k products (fields: title, store, features, description)
t0 = time.time()
bm25 = BM25(k1=1.2, b=0.75, query_tf="log").fit([item_text(it) for it in catalog], item_ids)
display(print(f"Index: {bm25.tf.shape[0]:,} docs x {bm25.tf.shape[1]:,} terms | {time.time() - t0:.1f}s"))


# %%
# === Part A-3: evaluate the default BM25 on dev (5 reviews joined into one query) ===
dev_queries = [query_text(q) for q in dev]
ids, _ = bm25.search(dev_queries, topk=200)
m_default = recall_at_k(ids, dev_gold)
print("BM25 default (joined, k1=1.2, b=0.75):", fmt(m_default))

# Export this baseline before the later cells tune BM25.
ids_default_test, _ = bm25.search([query_text(q) for q in test], topk=200, desc="default BM25 test")
display(print(write_submission(test, ids_default_test, f"{STUDENT_ID}_bm25_default")))


# %%
# === Part A-4: sanity check on one dev query (titles only — reviews stay on your screen, not in any LLM) ===
qi = 0
print("GOLD :", dev_gold[qi], "|", id2item[dev_gold[qi]]["title"][:100])
for r, iid in enumerate(ids[qi][:3], 1):
    print(f"TOP{r} :", iid, "|", id2item[iid]["title"][:100], "  <-- gold" if iid == dev_gold[qi] else "")


# %% [markdown]
# ---
# ## [Part B] How to use the five reviews
# - **Joined:** one long query. Words repeated in several reviews get a higher query weight — controlled by `query_tf` (`count`, `log`, `binary`).
# - **Per review + fusion:** search with each review separately, then combine the five ranked lists.
#   One precise review (e.g. the one naming the brand) can then count fully even if the others are vague.
#   - **Score sum:** add the five BM25 score vectors (≈ a joined query whose weights are summed per review).
#   - **Reciprocal-rank fusion (RRF):** $\sum_r 1/(60+\text{rank}_r(d))$ — P4b `ensemble_runs` used the same idea with $k=0$.


# %% [markdown]
# **Procedure**
# 1. Joined: compare query term weighting `count` / `log` / `binary`.
# 2. Per review: compute each review's scores; fuse by score sum and by RRF.
# 3. Report dev Recall@10 / @100 / @200 for each variant in one table.


# %%
# === Part B-1: joined query, three query-tf weightings ===
results_B = {}
for mode in ["count", "log", "binary"]:
    bm25.query_tf = mode
    ids, _ = bm25.search(dev_queries, topk=200, desc=f"joined/{mode}")
    results_B[f"joined, query tf={mode}"] = recall_at_k(ids, dev_gold)
bm25.query_tf = "log"


# %%
# === Part B-2: per-review search, then fusion ===
def per_review_search(instances, model, topk=200, batch=128, mask=None, rrf_k=60):
    """Return two runs: score-sum fusion and RRF fusion of the 5 per-review rankings."""
    sum_ids, rrf_ids = [], []
    for s in tqdm(range(0, len(instances), batch), desc="per-review", leave=False):
        chunk = instances[s:s + batch]
        revs = [t for q in chunk for t in review_texts(q)]           # 5 * len(chunk) review queries
        sc = model.score(revs).reshape(len(chunk), 5, -1)             # [batch, 5, n_docs]
        if mask is not None:   # per-query mask [n, docs] is sliced to this batch; a 1-D mask applies to all
            m = mask[s:s + batch][:, None, :] if mask.ndim == 2 else mask
            sc[np.broadcast_to(m, sc.shape)] = -np.inf
        # (a) score sum: add the five score vectors (excluded docs stay -inf)
        ids, _ = topk_rows(sc.sum(axis=1), topk)
        sum_ids.append(model.doc_ids[ids])
        # (b) RRF over the five per-review top-k lists
        for b in range(len(chunk)):
            lists = [model.doc_ids[topk_rows(sc[b, r][None], topk)[0][0]] for r in range(5)]
            rrf_ids.append(fuse_rankings(lists, k=rrf_k, topk=topk)[0])
    return np.vstack(sum_ids), rrf_ids

ids_sum, ids_rrf = per_review_search(dev, bm25)
results_B["per review, score sum"] = recall_at_k(ids_sum, dev_gold)
results_B["per review, RRF"] = recall_at_k(ids_rrf, dev_gold)

df_B = pd.DataFrame(results_B).T
display(df_B.round(4))


# %% [markdown]
# ---
# ## [Part C] Tuning k1, b and the document fields
# Module 0 showed long, varied documents (median ≈ 1,200 chars, long tail) and an often-empty `description` (≈ 40%).
# So length normalisation (`b`) and the choice of fields should matter. **Tune only on dev.**


# %% [markdown]
# **Procedure**
# 1. Grid over `k1 ∈ {0.9, 1.2, 2.0, 3.0, 4.0, 6.0}` × `b ∈ {0.6, 0.75, 0.9, 1.0}` (joined query, log tf). If the best value sits on the edge of the grid, extend the grid.
# 2. Plot dev Recall@10 as a heatmap over (k1, b).
# 3. Field ablation at the best (k1, b): title only / title+store / title+store+features / all / all with title ×2.


# %%
# === Part C-1 & C-2: (k1, b) grid on dev — only set_params() is recomputed, the index stays ===
K1S, BS = [0.9, 1.2, 2.0, 3.0, 4.0, 6.0], [0.6, 0.75, 0.9, 1.0]
grid = np.zeros((len(K1S), len(BS)))
for i, k1 in enumerate(K1S):
    for j, b in enumerate(BS):
        bm25.set_params(k1, b)
        ids, _ = bm25.search(dev_queries, topk=10, desc=f"k1={k1},b={b}")
        grid[i, j] = recall_at_k(ids, dev_gold, ks=(10,))["R@10"]

best_i, best_j = np.unravel_index(grid.argmax(), grid.shape)
BEST_K1, BEST_B = 4.0, 1.0  # frozen selected settings
print(f"Best on dev: k1={BEST_K1}, b={BEST_B}, R@10={grid.max():.4f}")

plt.figure(figsize=(5, 4))
plt.imshow(grid, cmap="Blues")
plt.xticks(range(len(BS)), BS); plt.yticks(range(len(K1S)), K1S)
plt.xlabel("b"); plt.ylabel("k1"); plt.title("Dev Recall@10 (joined, log tf)")
for i in range(len(K1S)):
    for j in range(len(BS)):
        plt.text(j, i, f"{grid[i, j]:.3f}", ha="center", va="center", fontsize=8)
plt.colorbar(); plt.tight_layout(); display(show_plot("01_bm25_01"))


# %%
# === Part C-3: field ablation at the best (k1, b) ===
FIELD_SETS = {
    "title":                    ["title"],
    "title+store":              ["title", "store"],
    "title+store+features":     ["title", "store", "features"],
    "all fields":               ["title", "store", "features", "description"],
    "all fields, title x2":     ["title", "title", "store", "features", "description"],
}
results_C = {}
for name, fields in FIELD_SETS.items():
    m = BM25(BEST_K1, BEST_B, "log").fit([item_text(it, fields) for it in catalog], item_ids)
    ids, _ = m.search(dev_queries, topk=200, desc=name)
    results_C[name] = recall_at_k(ids, dev_gold)
df_C = pd.DataFrame(results_C).T
display(df_C.round(4))


# %% [markdown]
# ---
# ## [Part D] Excluding training items
# Module 0 (Task 4): all 20,000 training items are distinct, and 30,000 catalog items are not training items.
# If every product appears in at most one instance, a test answer is **never** a training item.
#
# - On **dev**, the analogous rule is: exclude the items of the 18,000 non-dev training instances (no dev label is used).
# - Dev can only show the *effect*; whether the rule holds for **test** can only be checked on **Kaggle** → we write both CSVs in Part E.
# - If we use it, the report must state it openly as an assumption confirmed on the leaderboard.


# %% [markdown]
# **Procedure**
# 1. Build the best configuration from Parts B–C.
# 2. Evaluate it on dev with and without excluding the non-dev training items.


# %%
# === Part D-1: final BM25 configuration (choose from Parts B and C) ===
best_fields_name = "all fields, title x2"  # frozen selected fields
BEST_FIELDS = FIELD_SETS[best_fields_name]
USE_PER_REVIEW = True  # frozen selected query method
print(f"fields = {best_fields_name} | k1 = {BEST_K1}, b = {BEST_B} | per-review score sum = {USE_PER_REVIEW}")

bm25 = BM25(BEST_K1, BEST_B, "log").fit([item_text(it, BEST_FIELDS) for it in catalog], item_ids)

def run_bm25(instances, mask=None, topk=200):
    # One function for every split, so train/dev/test are treated identically
    if USE_PER_REVIEW:
        ids, _ = per_review_search(instances, bm25, topk=topk, mask=mask)
        return ids, None
    return bm25.search([query_text(q) for q in instances], topk=topk, mask=mask)

# === Part D-2: with vs. without excluding training items (dev) ===
tr_items = {q["item_id"] for q in tr}
mask_dev = np.isin(item_ids, list(tr_items))          # True = excluded (same for every dev query)

ids_dev_all, _ = run_bm25(dev)
ids_dev_excl, _ = run_bm25(dev, mask=mask_dev)
results_D = {"best BM25": recall_at_k(ids_dev_all, dev_gold),
             "best BM25 + exclude training items": recall_at_k(ids_dev_excl, dev_gold)}
display(pd.DataFrame(results_D).T.round(4))


# %% [markdown]
# ---
# ## [Part E] Save candidates and write the Kaggle CSVs
# Later notebooks rerank BM25's candidates, so we compute them **once** for every split:
# - **tr** (18,000): training data for the dense model (hard negatives, Stage 02) and the reranker (Stage 04).
#   A training query must never be ranked against its *own* exclusion, so for a tr query we exclude all training items **except its own gold item** — the same situation as test (gold is not excluded, 30k other non-training items compete).
# - **dev** (2,000): exclusion of the non-dev training items, as in Part D.
# - **test** (19,858): exclusion of all 20,000 training items.
#
# `EXCLUDE_TRAIN_ITEMS` switches the rule on/off for every later notebook. Keep it `True` only if Kaggle confirms it (compare the two CSVs).


# %% [markdown]
# **Procedure**
# 1. Run the final configuration on tr / dev / test with top-200 and save ids + scores.
# 2. Write `2024320312_bm25.csv` (no exclusion) and `2024320312_bm25_excl.csv` (exclusion); upload both to Kaggle.
# 3. Save the BM25 state (vectorizer + weights) for Stage 04, and the dev metrics.


# %%
EXCLUDE_TRAIN_ITEMS = False       # Kaggle: _bm25.csv 0.524 vs _bm25_excl.csv 0.295 -> test products CAN be training products

all_train_items = {q["item_id"] for q in train}
is_train_item = np.isin(item_ids, list(all_train_items))

def tr_mask(instances):
    # Per-query mask: exclude every training item except the query's own gold item
    m = np.broadcast_to(is_train_item, (len(instances), len(item_ids))).copy()
    m[np.arange(len(instances)), [item_index[q["item_id"]] for q in instances]] = False
    return m

def run_split(instances, kind):
    if not EXCLUDE_TRAIN_ITEMS:
        return run_bm25(instances)
    if kind == "tr":                         # chunked so the per-query mask stays small in memory
        out = [run_bm25(instances[s:s + 2000], mask=tr_mask(instances[s:s + 2000])) for s in range(0, len(instances), 2000)]
        return np.vstack([o[0] for o in out]), (None if out[0][1] is None else np.vstack([o[1] for o in out]))
    return run_bm25(instances, mask=mask_dev if kind == "dev" else is_train_item)

t0 = time.time()
cands = {}
for kind, inst in [("tr", tr), ("dev", dev), ("test", test)]:
    ids, sc = run_split(inst, kind)
    cands[kind] = {"query_ids": [q["query_id"] for q in inst], "ids": np.asarray(ids), "scores": sc}
    save_pickle(cands[kind], f"bm25_{kind}")
    print(f"{kind:5s}: {len(inst):,} queries saved | {time.time() - t0:.0f}s")

print("tr  (sanity, gold always allowed):", fmt(recall_at_k(cands["tr"]["ids"], [q["item_id"] for q in tr])))
display(print("dev (final BM25 candidates)      :", fmt(recall_at_k(cands["dev"]["ids"], dev_gold))))


# %%
# === Part E-2: Kaggle CSVs — with and without the exclusion rule (compare them on the leaderboard) ===
ids_test_all, _ = run_bm25(test, topk=10)
ids_test_excl, _ = run_bm25(test, mask=is_train_item, topk=10)
print(write_submission(test, ids_test_all, f"{STUDENT_ID}_bm25"))
print(write_submission(test, ids_test_excl, f"{STUDENT_ID}_bm25_excl"))

# === Part E-3: save the BM25 state (for pair features in Stage 04) and the dev metrics ===
save_pickle({"vec": bm25.vec, "WT": bm25.WT, "k1": BEST_K1, "b": BEST_B, "fields": BEST_FIELDS,
             "per_review": bool(USE_PER_REVIEW), "exclude_train_items": EXCLUDE_TRAIN_ITEMS}, "bm25_state")
display(save_json({"default": m_default, "B": results_B, "C": results_C, "D": results_D,
           "best": {"k1": BEST_K1, "b": BEST_B, "fields": best_fields_name, "per_review": bool(USE_PER_REVIEW)},
           "final_dev": recall_at_k(cands["dev"]["ids"], dev_gold)}, "metrics_01"))


# %% [markdown]
# ---
# ## Results and decisions
#
# The default BM25 submission scored **0.43247** on Kaggle, with dev Recall@10
# of **0.4110**. The CSV is `submissions/2024320312_bm25_default.csv`.
#
# ### Earlier tuning experiments
# | Experiment (dev Recall@10) | Result |
# |---|---|
# | Default BM25 (joined reviews, k1 = 1.2, b = 0.75) | 0.411 |
# | Query tf: count / log / binary | 0.410 / 0.411 / 0.373 |
# | Per-review search + score sum / RRF | 0.415 / 0.355 |
# | Fields: title → + store → + features → all → all + title ×2 | 0.391 → 0.406 → 0.473 → 0.498 → 0.520 |
# | **Final: all fields + title ×2, k1 = 4.0, b = 1.0, per-review score sum** | **0.502** (Kaggle **0.524**) |
#
# **Experiment: excluding training products from the candidates**
# - Hypothesis: a test answer is never a training product, so they can be removed from the candidates.
# - Dev cannot test this, because dev answers are never other training products by construction. On dev the rule looked like a gain (0.502 → 0.588).
# - Kaggle A/B pair: `_bm25.csv` **0.524** vs `_bm25_excl.csv` **0.295**. The hypothesis is false, so `EXCLUDE_TRAIN_ITEMS = False`.
# - With the rule on, the full pipeline scored 0.375 on Kaggle; with it off, 0.695.
