#!/usr/bin/env python3
"""Sectioned pipeline stage. Run this file or use run_all.sh."""

import os

os.environ.setdefault("MPLBACKEND", "Agg")


# %% [markdown]
# <sub>DATA304 Final Project · Stage 03</sub>


# %% [markdown]
# # 03. Category Signal (Classification + Label GCN)
#
# Every training instance has a 4-level `category_path` (500 leaves; Module 0: 350 of them have only 20 examples → a **limited-label** problem). If we can predict the category of the *reviews* and of each *product*, products in the wrong category can be pushed down the ranking. This is **Lecture 11's "search enhanced by classification"**, built from your P2c and P5b classifiers.
#
# ### Method
# 1. Review → category classifier (label-embedding classifier, P2c)
# 2. Add a label GCN over the taxonomy tree (P5b)
# 3. Product → category classifier, applied to all 50k catalog items
# 4. Category-match score between a query and each candidate; soft score vs. hard filter
#
# ---
#
# ### Methods and sources
# | Method | Assignment | Lecture |
# |---|---|---|
# | Classifier on fixed embeddings | **P2b** `BaseClassifier` | **L5 Classification 1** pp.11–21 |
# | Label-embedding (inner-product) classifier | **P2c** `InnerProductClassifier` | **L6 Classification 2** |
# | Label GCN over the category tree | **P5b** `LabelGCN`, `GCNEnhancedClassifier`; `utils.build_leaf_adj` | **L13 Relation 2** pp.18–23, 32–37 |
# | Search enhanced by classification | — | **L11 Search 3** pp.27–36 · **L7 Classification 3** pp.11–15 |
#
# ### Inputs and outputs
# | | |
# |---|---|
# | **Reads** | `outputs/dense_ft/`, `outputs/item_emb.npy`, `outputs/q_emb_{tr,dev,test}.npy`, `outputs/hybrid_{dev}.pkl` (from 02) |
# | **Writes** | `outputs/cat_q_{tr,dev,test}.npy`, `outputs/cat_item.npy` (category probabilities) · `outputs/metrics_03.json` |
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
# === Config + inputs from Stage 02 ===
import os, copy, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from dense_utils import *

QUICK = os.environ.get("QUICK") == "1"

item_emb = np.load(OUTPUTS / "item_emb.npy")                          # [50000, 768], normalised
q_emb = {k: np.load(OUTPUTS / f"q_emb_{k}.npy") for k in ["tr", "dev", "test"]}
splits = {"tr": tr[:len(q_emb["tr"])], "dev": dev[:len(q_emb["dev"])], "test": test[:len(q_emb["test"])]}

leaf2idx = {c: i for i, c in enumerate(taxonomy)}
paths = [[p.strip() for p in c.split(">")] for c in taxonomy]
y = {k: np.array([leaf2idx[q["category_path"]] for q in v]) for k, v in splits.items() if k != "test"}

part_a, part_b = ltr_split(tr)
pos_in_tr = {q["query_id"]: i for i, q in enumerate(splits["tr"])}
idx_a = np.array([pos_in_tr[q["query_id"]] for q in part_a if q["query_id"] in pos_in_tr])   # rows of q_emb["tr"]
display(print(f"#leaves: {len(taxonomy)} | train rows (part A): {len(idx_a):,} | dev: {len(y['dev']):,}"))


# %% [markdown]
# ---
# ## [Part A] Review → category classifier (P2c label-embedding classifier)
# Input = the fine-tuned query vector (mean of the 5 review vectors, Stage 02). Output = a distribution over the 500 leaves.
# As in **P2c**, each label has an embedding initialised from text — here the fine-tuned encoder's embedding of the category path
# (e.g. `Kitchen & Dining > Small Appliances > Mixers > Stand Mixers`) — and the logit is the inner product $\text{Proj}(x)\cdot E^\top$.
#
# Training uses **part A** only (part B stays unseen for the reranker); 10% of part A is the validation set for early stopping (keep the best state with `deepcopy`).


# %% [markdown]
# **Procedure**
# 1. Encode the 500 category paths with the fine-tuned encoder → initial label embeddings.
# 2. Train `InnerProductClassifier` with early stopping (patience 5) on part A.
# 3. Report leaf accuracy, macro-F1 and level-1 accuracy on dev.


# %%
# === Part A-1: label embeddings from the category path text ===
enc, tok = load_encoder(str(OUTPUTS / "dense_ft"))
label_emb = torch.from_numpy(encode_texts(enc, tok, [c.replace(">", " > ") for c in taxonomy], max_len=64, normalize=True, desc="labels"))
del enc
print("label embeddings:", tuple(label_emb.shape))

# === Part A-2: P2c InnerProductClassifier + training loop with early stopping ===
class InnerProductClassifier(nn.Module):
    def __init__(self, input_dim, label_embeddings, trainable_label_emb=True):
        super().__init__()
        self.proj = nn.Linear(input_dim, label_embeddings.size(1))
        self.label_emb = nn.Parameter(label_embeddings.clone()) if trainable_label_emb else label_embeddings
    def labels(self):
        return self.label_emb
    def forward(self, x):
        return self.proj(x) @ self.labels().T

def train_classifier(model, X, Y, epochs=200, lr=1e-3, batch=128, patience=5, seed=42):
    """Mini-batch cross-entropy; best validation-accuracy state kept with deepcopy (P1d/P2c)."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X)); n_val = len(X) // 10
    val, trn = perm[:n_val], perm[n_val:]
    Xt, Yt = torch.from_numpy(X), torch.from_numpy(Y)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best, best_state, bad = -1, None, 0
    for ep in range(epochs):
        model.train()
        order = rng.permutation(trn)
        for s in range(0, len(order), batch):
            b = order[s:s + batch]
            loss = F.cross_entropy(model(Xt[b]), Yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            acc = (model(Xt[val]).argmax(1) == Yt[val]).float().mean().item()
        if acc > best:
            best, best_state, bad = acc, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state); model.eval()
    return model, best, ep + 1

def evaluate_cat(model, X, Y):
    with torch.no_grad():
        P = torch.softmax(model(torch.from_numpy(X)), 1).numpy()
    pred = P.argmax(1)
    l1 = lambda idx: [paths[i][0] for i in idx]
    return P, {"acc": accuracy_score(Y, pred), "macro_f1": f1_score(Y, pred, average="macro"),
               "acc_level1": accuracy_score(l1(Y), l1(pred)),
               "top5_acc": float(np.mean([Y[i] in np.argsort(-P[i])[:5] for i in range(len(Y))]))}

set_seed(42)
clf_q, val_acc, n_ep = train_classifier(InnerProductClassifier(768, label_emb), q_emb["tr"][idx_a], y["tr"][idx_a])
_, m_q = evaluate_cat(clf_q, q_emb["dev"], y["dev"])
print(f"reviews -> category | {n_ep} epochs | val acc {val_acc:.4f}")
display(pd.Series(m_q).round(4))


# %% [markdown]
# ---
# ## [Part B] Label GCN over the taxonomy (P5b)
# 350 of the 500 leaves have only 20 examples. Leaves under the same parent (siblings, e.g. *Stand Mixers* and *Hand Mixers*)
# are related, so a **GCN** propagates information between them: $E' = \hat A\,E\,W$ with $\hat A = D^{-1/2}(A+I)D^{-1/2}$ (P5b `LabelGCN`, L13 pp.32–37).
# We add a residual connection $E + \text{GCN}(E)$ so each label keeps its own identity.


# %% [markdown]
# **Procedure**
# 1. Build the sibling adjacency of the 500 leaves (same level-3 parent) with self-loops; normalise it.
# 2. Classifier logits = Proj(x) · (E + GCN(E))ᵀ; train exactly like Part A.
# 3. Compare with Part A on dev (overall and on the 20-example leaves).


# %%
# === Part B-1: normalised sibling adjacency (cf. utils.build_leaf_adj) ===
parent = [" > ".join(p[:3]) for p in paths]
A = np.array([[float(parent[i] == parent[j]) for j in range(len(paths))] for i in range(len(paths))], dtype=np.float32)  # includes self-loops
d = A.sum(1)
A_hat = torch.from_numpy(A / np.sqrt(np.outer(d, d)))
print(f"avg #siblings per leaf (incl. itself): {d.mean():.1f}")

# === Part B-2: P5b LabelGCN inside the inner-product classifier ===
class LabelGCN(nn.Module):
    def __init__(self, emb_dim, num_layers=1, dropout=0.1):
        super().__init__()
        self.weights = nn.ParameterList([nn.Parameter(torch.empty(emb_dim, emb_dim)) for _ in range(num_layers)])
        for W in self.weights:
            nn.init.xavier_uniform_(W)
        self.dropout = dropout
    def forward(self, H, A_hat):
        for i, W in enumerate(self.weights):
            H = A_hat @ H @ W                              # aggregate siblings, then transform
            if i < len(self.weights) - 1:
                H = F.dropout(F.relu(H), self.dropout, self.training)
        return H

class GCNEnhancedClassifier(InnerProductClassifier):
    def __init__(self, input_dim, label_embeddings, A_hat):
        super().__init__(input_dim, label_embeddings)
        self.gcn, self.A_hat = LabelGCN(label_embeddings.size(1)), A_hat
    def labels(self):
        return self.label_emb + self.gcn(self.label_emb, self.A_hat)      # residual

set_seed(42)
clf_q_gcn, val_acc_g, n_ep_g = train_classifier(GCNEnhancedClassifier(768, label_emb, A_hat), q_emb["tr"][idx_a], y["tr"][idx_a])
P_dev_gcn, m_q_gcn = evaluate_cat(clf_q_gcn, q_emb["dev"], y["dev"])
P_dev_plain, _ = evaluate_cat(clf_q, q_emb["dev"], y["dev"])

counts = Counter(q["category_path"] for q in train)
rare = np.array([counts[taxonomy[i]] <= 20 for i in y["dev"]])
rare_acc = lambda P: float((P.argmax(1)[rare] == y["dev"][rare]).mean())
df_AB = pd.DataFrame({"P2c inner-product": {**m_q, "acc_rare_leaves": rare_acc(P_dev_plain)},
                      "P5b + label GCN": {**m_q_gcn, "acc_rare_leaves": rare_acc(P_dev_gcn)}}).T
display(df_AB.round(4))


# %% [markdown]
# ---
# ## [Part C] Product → category classifier
# Catalog items have no category labels, but the gold items of training instances do. We train the same kind of classifier on the
# **product** vectors of part-A gold items and predict a distribution for **all 50k** products. Dev gold items were never used for training,
# so they measure how well it generalises.


# %% [markdown]
# **Procedure**
# 1. Train the better classifier type from Parts A–B on (item vector of part-A gold items → leaf).
# 2. Evaluate on the dev gold items; predict probabilities for all 50,000 items.


# %%
# === Part C: product -> category ===
use_gcn = False  # frozen selected classifier architecture
make = (lambda: GCNEnhancedClassifier(768, label_emb, A_hat)) if use_gcn else (lambda: InnerProductClassifier(768, label_emb))
rows_a = np.array([item_index[splits["tr"][i]["item_id"]] for i in idx_a])
set_seed(42)
clf_i, val_acc_i, n_ep_i = train_classifier(make(), item_emb[rows_a], y["tr"][idx_a])
_, m_item = evaluate_cat(clf_i, item_emb[[item_index[q["item_id"]] for q in splits["dev"]]], y["dev"])
print(f"items -> category ({'GCN' if use_gcn else 'plain'}) | {n_ep_i} epochs")
display(pd.Series(m_item).round(4))


# %% [markdown]
# ---
# ## [Part D] Category-match score: soft score vs. hard filter
# For a query $q$ and candidate item $i$: $\;\text{cat}(q,i)=\sum_{c} P(c\mid q)\,P(c\mid i)$ = probability that both fall in the same leaf.
#
# - **Soft:** rerank the hybrid candidates (Stage 02) by $\frac{1}{60+\text{rank}} + w\cdot\text{cat}(q,i)$, tune $w$ on dev.
# - **Hard filter:** drop candidates whose most likely leaf is not among the query's top-5 leaves.


# %% [markdown]
# **Procedure**
# 1. Save category probabilities for all query splits and all items (used as features in Stage 04).
# 2. On dev: compare hybrid alone / + soft category score (grid over w) / + hard filter.


# %%
# === Part D-1: save probabilities (float16 keeps the files small) ===
clf_best = clf_q_gcn if use_gcn else clf_q
with torch.no_grad():
    cat_q = {k: torch.softmax(clf_best(torch.from_numpy(v)), 1).numpy() for k, v in q_emb.items()}
    cat_item = torch.softmax(clf_i(torch.from_numpy(item_emb)), 1).numpy()
for k, v in cat_q.items():
    np.save(OUTPUTS / f"cat_q_{k}.npy", v.astype(np.float16))
np.save(OUTPUTS / "cat_item.npy", cat_item.astype(np.float16))

# === Part D-2: soft score vs. hard filter on the dev hybrid candidates ===
hyb = load_pickle("hybrid_dev")
cand = [list(c) for c in hyb["ids"]]
gold = [q["item_id"] for q in splits["dev"]]
rows = np.array([[item_index[i] for i in c] for c in cand])
cat_match = np.einsum("nl,ncl->nc", cat_q["dev"], cat_item[rows])
base = 1.0 / (60 + np.arange(1, rows.shape[1] + 1))[None, :]

res_D = {"hybrid (Stage 02)": recall_at_k(cand, gold)}
for w in [0.002, 0.005, 0.01, 0.02, 0.05]:
    order = np.argsort(-(base + w * cat_match), axis=1)
    res_D[f"+ soft category, w={w}"] = recall_at_k([[c[j] for j in o] for c, o in zip(cand, order)], gold)
top5 = np.argsort(-cat_q["dev"], axis=1)[:, :5]
item_top1 = cat_item.argmax(1)
filt = [[i for i in c if item_top1[item_index[i]] in set(t)] + [i for i in c if item_top1[item_index[i]] not in set(t)]
        for c, t in zip(cand, top5)]
res_D["+ hard filter (top-5 leaves)"] = recall_at_k(filt, gold)
df_D = pd.DataFrame(res_D).T
BEST_W = 0.002  # frozen selected category diagnostic weight
print("best soft weight w =", BEST_W)
display(df_D.round(4))


# %% [markdown]
# ---
# ## Save the category metrics


# %%
# === Save metrics for notebooks 05-06 ===
display(save_json({"reviews_to_category": m_q, "reviews_to_category_gcn": m_q_gcn, "use_gcn": bool(use_gcn),
           "items_to_category": m_item, "soft_vs_hard": res_D, "best_w": BEST_W}, "metrics_03"))


# %% [markdown]
# ---
# ## Results and decisions
# | Classifier | Accuracy | Level-1 accuracy | Top-5 accuracy |
# |---|---|---|---|
# | Reviews → category (label embeddings) | 0.684 | 0.958 | 0.917 |
# | Reviews → category (+ label GCN) | 0.667 | 0.942 | 0.895 |
# | Products → category | 0.799 | 0.966 | 0.961 |
#
# - The GCN did not help here, so `use_gcn = False`.
# - **As a ranking signal:** the soft category score (w = 0.002) moves hybrid R@10 from 0.598 to 0.602. A hard top-5-leaf filter drops it to 0.555, because wrong category predictions remove the right answer.
# - The category probabilities are passed on as reranker features (Stage 04).
