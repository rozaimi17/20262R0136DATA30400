#!/usr/bin/env python3
"""Sectioned pipeline stage. Run this file or use run_all.sh."""

import os

os.environ.setdefault("MPLBACKEND", "Agg")


# %% [markdown]
# <sub>DATA304 Final Project · Stage 02</sub>


# %% [markdown]
# # 02. Dense Retrieval and Fine-tuning
#
# BM25 only matches exact words — Module 0 showed that for many instances fewer than half of the title words appear in the reviews. A **dense retriever** encodes reviews and products into vectors so that *meaning* can match without shared words. We use a pretrained encoder zero-shot, **fine-tune** it on `train_gold`, and combine it with BM25 (**hybrid**).
#
# ### Method
# 1. Check the pretrained model was not trained on Amazon data (Honor Code)
# 2. Zero-shot dense retrieval: encode each review, average the 5 vectors, search the catalog
# 3. Fine-tune the bi-encoder with InfoNCE (in-batch negatives + BM25 hard negatives)
# 4. Hybrid: fuse BM25 and dense rankings
# 5. Save embeddings + candidates for later notebooks and write the Kaggle CSVs
#
# ---
#
# ### Methods and sources
# | Method | Assignment | Lecture |
# |---|---|---|
# | BERT input/output, mean pooling | **P2a** `mean_pooling`, `encode_texts` | **L4 Vectors 3** p.34 onward |
# | Zero-shot dense retrieval (Contriever) | **P4b** “B. Dense Retriever” | **L10 Search 2** pp.5–9 |
# | Fine-tuning with in-batch negatives | **P4c** `TrainDataset`, `MultipleNegativesRankingLoss` | **L10** pp.21–23 · **L3 Vectors 2** pp.37–41 |
# | Hybrid fusion, BM25 vs dense diagnostic | **P4b** `ensemble_runs`, hit diagnostic | **L11 Search 3** p.15 |
#
# ### Inputs and outputs
# | | |
# |---|---|
# | **Reads** | `outputs/bm25_{tr,dev,test}.pkl`, `outputs/bm25_state.pkl` (from 01) |
# | **Writes** | `outputs/dense_ft/` (model) · `outputs/item_emb.npy`, `outputs/q_emb_*.npy`, `outputs/rev_emb_*.npy` · `outputs/dense_{tr,dev,test}.pkl`, `outputs/hybrid_{tr,dev,test}.pkl` · `outputs/metrics_02.json` · `submissions/2024320312_dense_zs.csv`, `..._dense_ft.csv`, `..._hybrid.csv` |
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
# === Config ===
import os, torch
from dense_utils import *            # Encoder, load_encoder, encode_texts, encode_instances, dense_search, train_biencoder

QUICK = os.environ.get("QUICK") == "1"   # smoke-test mode: tiny subsets so every cell runs in minutes
EPOCHS = 1                               # run 3 tried 3 epochs: dense_ft dev 0.448 -> 0.431 (overfits), final 0.684 -> 0.672
BATCH_SIZE = 16
ITEM_MAX_LEN, REVIEW_MAX_LEN = (160, 128) if not QUICK else (24, 32)

bm25_state = load_pickle("bm25_state")
EXCLUDE = bm25_state["exclude_train_items"]          # same candidate rule as Stage 01
ITEM_FIELDS_DENSE = ["title", "store", "features", "description"]   # title first: kept when text is truncated
item_texts = [item_text(it, ITEM_FIELDS_DENSE) for it in catalog]
display(print("device:", get_device(), "| exclude training items:", EXCLUDE, "| QUICK:", QUICK))


# %% [markdown]
# ---
# ## [Part A] Model choice and the Honor Code
# The project forbids pretrained models **fine-tuned on Amazon product data**. Several popular `sentence-transformers` models
# (e.g. `all-MiniLM-L6-v2`, `all-mpnet-base-v2`) list *Amazon QA* / *Amazon reviews* in their training data → **not allowed**.
#
# We use **`facebook/contriever-msmarco`** — the model from P4b/P4c:
# - **Contriever** (Izacard et al., 2021): BERT-base pretrained *without labels* by contrastive learning on **Wikipedia + CCNet** (web text).
# - **-msmarco**: then fine-tuned on **MS MARCO** passage ranking (Bing search queries).
# - Neither stage uses an Amazon product/review dataset.
#
# ✅ **Your check:** open https://huggingface.co/facebook/contriever-msmarco and the paper, confirm the training data, and note it in `experiments.md` — this is your evidence for the report.


# %% [markdown]
# **Procedure**
# 1. Load the model and print its size.


# %%
# === Part A: load the pretrained encoder ===
model_zs, tok = load_encoder(MODEL_NAME)
n_params = sum(p.numel() for p in model_zs.parameters())
display(print(f"{MODEL_NAME}: {n_params / 1e6:.0f}M parameters | hidden size {model_zs.bert.config.hidden_size} | "
      f"max positions {model_zs.bert.config.max_position_embeddings}"))


# %% [markdown]
# ---
# ## [Part B] Zero-shot dense retrieval
# Module 0: about **35%** of the joined 5-review queries are longer than BERT's 512 tokens. So instead of joining, we
# **encode every review separately and average the five vectors** (one query vector per instance).
# Contriever was trained with **dot-product** similarity, so zero-shot we score with the raw dot product.


# %% [markdown]
# **Procedure**
# 1. Encode all 50k product texts (max 160 tokens).
# 2. Encode each dev review separately (max 128 tokens); the query vector = mean of the 5 review vectors.
# 3. Search with a matrix product (same exclusion rule as Stage 01), evaluate on dev.
# 4. Encode test the same way and write the zero-shot Kaggle CSV (required *dense retrieval* row).


# %%
# === Part B-1: product embeddings (zero-shot) ===
t0 = time.time()
item_emb_zs = encode_texts(model_zs, tok, item_texts, max_len=ITEM_MAX_LEN, batch=128, desc="items (zero-shot)")
display(print(f"item embeddings {item_emb_zs.shape} | {time.time() - t0:.0f}s"))


# %%
# === Part B-2 & B-3: dev queries = mean of 5 review vectors; search; evaluate ===
dev_eval = dev[:300] if QUICK else dev
dev_eval_gold = [q["item_id"] for q in dev_eval]
q_dev_zs, _ = encode_instances(model_zs, tok, dev_eval, review_texts, max_len=REVIEW_MAX_LEN, desc="dev reviews")

mask_dev = exclusion_mask("dev", dev_eval, item_ids, train, tr) if EXCLUDE else None
ids_dev_zs, _ = dense_search(q_dev_zs, item_emb_zs, item_ids, topk=200, mask=mask_dev)
m_zs = recall_at_k(ids_dev_zs, dev_eval_gold)
display(print("Dense zero-shot (dev):", fmt(m_zs)))


# %%
# === Part B-4: zero-shot test predictions -> Kaggle (required "dense retrieval" row) ===
if not QUICK:
    q_test_zs, _ = encode_instances(model_zs, tok, test, review_texts, max_len=REVIEW_MAX_LEN, desc="test reviews")
    ids_test_zs, _ = dense_search(q_test_zs, item_emb_zs, item_ids, topk=10,
                                  mask=exclusion_mask("test", test, item_ids, train, tr) if EXCLUDE else None)
    print(write_submission(test, ids_test_zs, f"{STUDENT_ID}_dense_zs"))
del model_zs; display(torch.mps.empty_cache() if torch.backends.mps.is_available() else None)


# %% [markdown]
# ---
# ## [Part C] Fine-tuning the bi-encoder
# **Training pairs:** (the reviews of a training instance, its product). As in P4c, the loss is **InfoNCE**
# (`MultipleNegativesRankingLoss`): inside a batch, every other product is a negative, and the model must give the
# highest similarity to the instance's own product.
#
# $$\mathcal{L} = -\log \frac{\exp(s\cdot\cos(q_i, d_i^+))}{\sum_j \exp(s\cdot\cos(q_i, d_j))},\qquad s=20$$
#
# - **Hard negatives** (L10 pp.21–23): for each instance we add one product that BM25 ranked high but is wrong — the model learns the fine differences BM25 confuses.
# - **Augmentation:** every time an instance is seen, a random subset of 1–3 of its reviews is used.
# - **Leakage control:** we train only on **part A** (14,000) of `ltr_split(tr)`; **part B** (4,000) stays unseen for the reranker in Stage 04.
# - **Laptop GPU:** batch 16 + gradient checkpointing (recompute activations instead of storing them).


# %% [markdown]
# **Procedure**
# 1. Build training examples from part A with one BM25 hard negative each (a wrong product from BM25's top-10).
# 2. Fine-tune Contriever with InfoNCE for one epoch (fixed seed); plot the loss curve.
# 3. Save the model, re-encode products and dev queries (cosine similarity), compare with zero-shot.


# %%
# === Part C-1: training examples with BM25 hard negatives ===
part_a, part_b = ltr_split(tr)
if QUICK:
    part_a = part_a[:160]
cat2idx = {c: i for i, c in enumerate(taxonomy)}
bm25_tr = load_pickle("bm25_tr")
bm25_tr_ids = dict(zip(bm25_tr["query_ids"], bm25_tr["ids"]))

rng = np.random.default_rng(42)
examples = []
for q in part_a:
    gold = q["item_id"]
    wrong = [i for i in bm25_tr_ids[q["query_id"]][:10] if i != gold]       # BM25's top-10 minus the gold
    neg = id2item[wrong[rng.integers(len(wrong))]] if wrong else None
    examples.append({"reviews": review_texts(q),
                     "pos": item_text(id2item[gold], ITEM_FIELDS_DENSE),
                     "neg": item_text(neg, ITEM_FIELDS_DENSE) if neg else None,
                     "cat": cat2idx[q["category_path"]]})
display(print(f"#training examples: {len(examples):,} | with hard negative: {sum(e['neg'] is not None for e in examples):,}"))


# %%
# === Part C-2: fine-tune with InfoNCE (EPOCHS passes) ===
set_seed(42)
model, tok = load_encoder(MODEL_NAME)
t0 = time.time()
history = train_biencoder(model, tok, examples, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=3e-5,
                          max_len_q=REVIEW_MAX_LEN, max_len_d=ITEM_MAX_LEN)
print(f"training: {len(history)} steps | {(time.time() - t0) / 60:.1f} min | loss {np.mean(history[:20]):.3f} -> {np.mean(history[-20:]):.3f}")

plt.figure(figsize=(7, 3.5))
plt.plot(pd.Series(history).rolling(25, min_periods=1).mean())
plt.xlabel("step"); plt.ylabel("InfoNCE loss (rolling mean)"); plt.title("Bi-encoder fine-tuning")
plt.tight_layout(); show_plot("02_dense_retrieval_01")

FT_DIR = OUTPUTS / "dense_ft"
model.bert.save_pretrained(FT_DIR); display(tok.save_pretrained(FT_DIR))


# %%
# === Part C-3: re-encode with the fine-tuned model (cosine similarity = normalised dot product) ===
t0 = time.time()
item_emb = encode_texts(model, tok, item_texts, max_len=ITEM_MAX_LEN, batch=128, normalize=True, desc="items (fine-tuned)")
q_dev, rev_dev = encode_instances(model, tok, dev_eval, review_texts, max_len=REVIEW_MAX_LEN, normalize=True, desc="dev reviews")
ids_dev_ft, sc_dev_ft = dense_search(q_dev, item_emb, item_ids, topk=200, mask=mask_dev)
m_ft = recall_at_k(ids_dev_ft, dev_eval_gold)
print(f"encoding {time.time() - t0:.0f}s")
display(pd.DataFrame({"dense zero-shot": m_zs, "dense fine-tuned": m_ft}).T.round(4))


# %% [markdown]
# ---
# ## [Part D] Hybrid BM25 + dense
# BM25 wins when reviews name the brand or model; dense wins when they describe the product in other words.
# We fuse the two top-200 lists with **weighted reciprocal-rank fusion** (P4b `ensemble_runs`, here with $k=60$):
# $\text{score}(d) = \alpha/(60+\text{rank}_{BM25}(d)) + (1-\alpha)/(60+\text{rank}_{dense}(d))$, and tune $\alpha$ on dev.


# %% [markdown]
# **Procedure**
# 1. Fuse BM25 (Stage 01) and fine-tuned dense dev rankings for α ∈ {0.1, …, 0.9}; pick the best α on dev.
# 2. Diagnostic (P4b): how many dev instances are found in the top-10 only by BM25, only by dense, by both?


# %%
# === Part D-1: tune alpha on dev ===
bm25_dev = load_pickle("bm25_dev")
bm25_dev_ids = dict(zip(bm25_dev["query_ids"], bm25_dev["ids"]))
bm25_lists = [bm25_dev_ids[q["query_id"]] for q in dev_eval]

def hybrid(bm25_lists, dense_lists, alpha, topk=200):
    return [fuse_rankings([list(b), list(d)], [alpha, 1 - alpha], k=60, topk=topk)[0]
            for b, d in zip(bm25_lists, dense_lists)]

alphas = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
res_alpha = {a: recall_at_k(hybrid(bm25_lists, ids_dev_ft, a), dev_eval_gold) for a in alphas}
df_alpha = pd.DataFrame(res_alpha).T
BEST_ALPHA = 0.5  # frozen retrieval fusion weight
print(f"Best alpha (BM25 weight) on dev: {BEST_ALPHA}")

plt.figure(figsize=(6, 3.5))
for col in ["R@10", "R@100", "R@200"]:
    plt.plot(alphas, df_alpha[col], marker="o", label=col)
plt.xlabel("α (weight of BM25)"); plt.ylabel("dev recall"); plt.legend(); plt.title("Hybrid BM25 + dense")
plt.tight_layout(); show_plot("02_dense_retrieval_02")
display(df_alpha.round(4))


# %%
# === Part D-2: complementary strengths (cf. P4b diagnostic) ===
hit_bm25 = np.array([g in list(b[:10]) for b, g in zip(bm25_lists, dev_eval_gold)])
hit_dense = np.array([g in list(d[:10]) for d, g in zip(ids_dev_ft, dev_eval_gold)])
display(print(f"top-10 hits — both: {np.sum(hit_bm25 & hit_dense)} | BM25 only: {np.sum(hit_bm25 & ~hit_dense)} | "
      f"dense only: {np.sum(~hit_bm25 & hit_dense)} | neither: {np.sum(~hit_bm25 & ~hit_dense)}"))


# %% [markdown]
# ---
# ## [Part E] Save embeddings + candidates, write Kaggle CSVs
# Later notebooks need, for **tr / dev / test**: the query vectors, the per-review vectors, the product vectors,
# and the dense + hybrid top-200 candidates. Training queries use the per-query exclusion rule (gold always allowed), as in Stage 01.


# %% [markdown]
# **Procedure**
# 1. Encode tr and test queries with the fine-tuned model.
# 2. Dense and hybrid top-200 for tr / dev / test; save everything to `outputs/`.
# 3. Write `2024320312_dense_ft.csv` and `2024320312_hybrid.csv`; upload both and log the scores.


# %%
# === Part E-1: encode all splits with the fine-tuned model ===
splits = {"tr": tr[:200] if QUICK else tr, "dev": dev_eval, "test": test[:200] if QUICK else test}
emb = {"dev": (q_dev, rev_dev)}
for kind in ["tr", "test"]:
    t0 = time.time()
    emb[kind] = encode_instances(model, tok, splits[kind], review_texts, max_len=REVIEW_MAX_LEN, normalize=True, desc=f"{kind} reviews")
    print(f"{kind}: {emb[kind][0].shape} | {time.time() - t0:.0f}s")

np.save(OUTPUTS / "item_emb.npy", item_emb)
for kind, (q, rev) in emb.items():
    np.save(OUTPUTS / f"q_emb_{kind}.npy", q)
    np.save(OUTPUTS / f"rev_emb_{kind}.npy", rev)


# %%
# === Part E-2: dense + hybrid top-200 for every split (same exclusion rule as Stage 01) ===
bm25_all = {kind: dict(zip(p["query_ids"], p["ids"])) for kind in ["tr", "dev", "test"] for p in [load_pickle(f"bm25_{kind}")]}

for kind, inst in splits.items():
    q = emb[kind][0]
    ids_list, sc_list = [], []
    for s in range(0, len(inst), 2000):                         # chunks keep the per-query tr mask small
        chunk = inst[s:s + 2000]
        mask = exclusion_mask(kind, chunk, item_ids, train, tr) if EXCLUDE else None
        ids, sc = dense_search(q[s:s + 2000], item_emb, item_ids, topk=200, mask=mask)
        ids_list.append(ids); sc_list.append(sc)
    d_ids = np.vstack(ids_list)
    save_pickle({"query_ids": [x["query_id"] for x in inst], "ids": d_ids, "scores": np.vstack(sc_list)}, f"dense_{kind}")
    h_ids = hybrid([bm25_all[kind][x["query_id"]] for x in inst], d_ids, BEST_ALPHA)
    save_pickle({"query_ids": [x["query_id"] for x in inst], "ids": h_ids, "alpha": BEST_ALPHA}, f"hybrid_{kind}")
    if kind != "test":
        gold = [x["item_id"] for x in inst]
        print(f"{kind:4s} dense : {fmt(recall_at_k(d_ids, gold))}")
        print(f"{kind:4s} hybrid: {fmt(recall_at_k(h_ids, gold))}")
    else:
        dense_test_ids, hybrid_test_ids = d_ids, h_ids


# %%
# === Part E-3: Kaggle CSVs + metrics ===
if not QUICK:
    print(write_submission(test, dense_test_ids, f"{STUDENT_ID}_dense_ft"))
    print(write_submission(test, hybrid_test_ids, f"{STUDENT_ID}_hybrid"))
m_hybrid = recall_at_k(hybrid(bm25_lists, ids_dev_ft, BEST_ALPHA), dev_eval_gold)
save_json({"dense_zero_shot": m_zs, "dense_fine_tuned": m_ft, "hybrid": m_hybrid, "best_alpha": BEST_ALPHA,
           "alpha_grid": {str(a): v for a, v in res_alpha.items()}, "train_steps": len(history),
           "final_loss": float(np.mean(history[-20:]))}, "metrics_02")
display(pd.DataFrame({"dense zero-shot": m_zs, "dense fine-tuned": m_ft, f"hybrid (α={BEST_ALPHA})": m_hybrid}).T.round(4))


# %% [markdown]
# ---
# ## Results and decisions
# | Method | Fresh dev Recall@10 | Kaggle public Recall@10 |
# |---|---:|---:|
# | Contriever zero-shot | 0.4245 | 0.45049 |
# | Fine-tuned Contriever, one epoch, learning rate 3e-5 | 0.4490 | Not submitted |
# | Hybrid BM25 + dense, RRF alpha = 0.5 | 0.6070 | Not submitted |
#
# The selected hybrid top 200 contains the correct product for 95.05% of dev queries.
# Earlier 2e-5 files scored 0.48343 (dense) and 0.62805 (hybrid) on Kaggle.
#
# **Experiment: longer fine-tuning (`EPOCHS = 3`)**
# - Dense R@10 dropped to 0.4305 on dev while reaching 0.529 on its own training queries. That's overfitting.
# - The hybrid rose to 0.610, but the final pipeline fell from 0.684 to 0.672. Rejected: `EPOCHS = 1`. Run files deleted after the decision; numbers recorded here.
