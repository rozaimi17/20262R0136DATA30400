#!/usr/bin/env python3
"""Sectioned pipeline stage. Run this file or use run_all.sh."""

import os

os.environ.setdefault("MPLBACKEND", "Agg")


# %% [markdown]
# <sub>DATA304 Final Project · Stage 06</sub>


# %% [markdown]
# # 06. Final Pipeline, Results Table and Case Studies
#
# This notebook turns the work of notebooks 01–05 into the three deliverables: the **final Kaggle CSV** (`2024320312_final.csv`), the **results table** and **framework figure** for the report, and the **case studies** (one success, one failure).
#
# ### Method
# 1. Write and validate `submissions/2024320312_final.csv`
# 2. Build the results table from the saved dev metrics (+ your Kaggle scores)
# 3. Case studies: one success and one failure from dev
# 4. Framework figure + reproducibility checklist
#
# ---
#
# ### Methods and sources
# | Method | Assignment | Lecture |
# |---|---|---|
# | Reproducibility rules (seeds, README, .sh) | — | `final_project.pdf` pp.6–7 |
# | Report requirements (figure, table, case study) | — | `final_project.pdf` pp.5–6 |
#
# ### Inputs and outputs
# | | |
# |---|---|
# | **Reads** | `outputs/metrics_0*.json`, `outputs/{ltr,selftrain,assign}_{dev,test}.pkl`, `bm25_dev.pkl`, `dense_dev.pkl` |
# | **Writes** | `submissions/2024320312_final.csv` · `outputs/results_table.csv` · `outputs/framework.png` |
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
# === Inputs ===
import hashlib
M = {n: load_json(OUTPUTS / f"metrics_{n}.json") for n in ["01", "02", "03", "04", "05"]}
FINAL = M["05"]["final"]                          # "assign", "selftrain" or "ltr", chosen on dev in Stage 05
final_dev, final_test = load_pickle(f"{FINAL}_dev"), load_pickle(f"{FINAL}_test")
display(print("final system:", FINAL))


# %% [markdown]
# ---
# ## [Part A] Final Kaggle CSV
# The PDF requires the file name `studentID_final.csv`. Before uploading, validate the format: one row per test query,
# 10 **distinct** catalog ids per row, and (if the exclusion rule is on) no training items.


# %% [markdown]
# **Procedure**
# 1. Write `2024320312_final.csv` from the final system's test ranking.
# 2. Validate the file; print its MD5 hash.


# %%
assert final_test["query_ids"] == [q["query_id"] for q in test], "test ranking must cover every test query in order"
path = write_submission(test, final_test["ids"], f"{STUDENT_ID}_final")

sub = pd.read_csv(path)
cols = [f"item_id_{i}" for i in range(1, 11)]
train_items = {q["item_id"] for q in train}
checks = {
    "rows == #test queries": len(sub) == len(test),
    "query ids match test": set(sub["query_id"]) == {q["query_id"] for q in test},
    "10 distinct ids per row": bool((sub[cols].nunique(axis=1) == 10).all()),
    "all ids in catalog": bool(sub[cols].isin(id2item.keys()).all().all()),
    "no training items (exclusion rule)": (not bool(sub[cols].isin(train_items).any().any())) if load_pickle("bm25_state")["exclude_train_items"] else "rule off",
}
print(path, "| md5:", hashlib.md5(path.read_bytes()).hexdigest())
display(pd.Series(checks))


# %% [markdown]
# ---
# ## [Part B] Results table
# Dev numbers come from this run. **Earlier Kaggle Recall@10** records previously submitted files. Fresh Kaggle scores are recorded for default BM25, zero-shot dense, fine-tuned dense, hybrid retrieval and the final method. Each score is attached when its CSV matches the evaluated file.
# The PDF requires at least **BM25**, **dense retrieval** and **fine-tuning with learning-to-rank**.


# %% [markdown]
# **Procedure**
# 1. Fill `KAGGLE` with your leaderboard scores.
# 2. Build the table, save it as CSV, plot dev Recall@10 per stage.


# %%
KAGGLE = {   # public leaderboard Recall@10 of each file (baseline; None = not uploaded)
    "BM25 tuned": 0.52412, "Dense zero-shot": 0.45049, "Self-training": None,
}
rows = {
    "Random (analytic)": {"R@1": 0.0, "R@10": 10 / 30000, "MRR": None, "csv": "—"},
    "BM25 default": {**M["01"]["default"], "csv": f"{STUDENT_ID}_bm25_default.csv"},
    "BM25 tuned": {**M["01"]["final_dev"], "csv": f"{STUDENT_ID}_bm25.csv"},
    "Dense zero-shot": {**M["02"]["dense_zero_shot"], "csv": f"{STUDENT_ID}_dense_zs.csv"},
    "Dense fine-tuned": {**M["02"]["dense_fine_tuned"], "csv": f"{STUDENT_ID}_dense_ft.csv"},
    "Hybrid BM25 + dense": {**M["02"]["hybrid"], "csv": f"{STUDENT_ID}_hybrid.csv"},
    "LTR reranker": {**M["04"]["dev_final"], "csv": f"{STUDENT_ID}_ltr.csv"},
}
if M["05"].get("self_training"):
    rows["Self-training"] = {**M["05"]["self_training"]["+ self-training"], "csv": f"{STUDENT_ID}_selftrain.csv"}
# These public scores belong to earlier, separately submitted CSVs.
historical = {
    "Baseline standalone + Sinkhorn (historical)": (0.6705, 0.69281),
    "Self-trained + Sinkhorn (historical)": (0.6785, 0.693),
    "Submitted lexical competition": (0.7005, 0.71860),
    "Previous full-run self-training": (0.6930, 0.71537),
    "Supervised warm-up 50/50 blend": (0.6995, 0.71598),
    "Previous selected 2e-5 75/25 blend": (0.7025, 0.71789),
    "Fine-tuned dense 2e-5 (previous submission)": (0.4465, 0.48343),
    "Hybrid 2e-5 (previous submission)": (0.6030, 0.62805),
    "LTR + CE (earlier evaluated submission)": (0.6560, 0.67922),
}
for name, (dev_recall, kaggle_recall) in historical.items():
    rows[name] = {"R@1": None, "R@10": dev_recall, "MRR": None, "csv": "—"}
    KAGGLE[name] = kaggle_recall
if M["05"].get("warmup"):
    rows["Supervised warm-up"] = {**M["05"]["warmup"]["+ supervised warm-up"], "csv": "—"}
rows["Final"] = {**recall_at_k(final_dev["ids"], [q["item_id"] for q in dev[:len(final_dev["ids"])]]), "csv": f"{STUDENT_ID}_final.csv"}
table = pd.DataFrame(rows).T[["R@1", "R@10", "MRR", "csv"]]
table["Earlier Kaggle R@10"] = [KAGGLE.get(k) for k in table.index]
# Public scores reported for the exact submitted CSVs.
submitted_scores = {
    "BM25 default": ("9746640e1588bc6fcff763feed79a3ac6134b0ce9e9858e057289eee41f862ab", 0.43247),
    "Dense zero-shot": ("949b75b16ef2a6842ae5208184ed1fae63190e7ffac00d6bceaf397656fc5e4d", 0.45049),
    "Dense fine-tuned": ("18f8c2ac80647b99861b505bd4a09a81f0aa683f0a83dbb5a343fabf41dfb153", 0.48343),
    "Hybrid BM25 + dense": ("6cb52a882d2f004c391b5fac9c8eed51d06c19225393cda6ac25b5e584d372a6", 0.62805),
    "Final": ("910fffc158a346302ed11aea89e7cf604fdec261ec0bbb7c681d6dcc8885487e", 0.72303),
}
table["Fresh Kaggle R@10"] = np.nan
current_rankings = {"Dense fine-tuned": "dense_test", "Hybrid BM25 + dense": "hybrid_test", "Final": f"{FINAL}_test"}
for name, (submitted_hash, public_score) in submitted_scores.items():
    submitted_csv = SUBMISSIONS / table.loc[name, "csv"]
    if submitted_csv.exists() and hashlib.sha256(submitted_csv.read_bytes()).hexdigest() == submitted_hash:
        # A retained historical CSV must also match this run's predictions.
        if name in current_rankings:
            import csv
            saved = load_pickle(current_rankings[name])
            with submitted_csv.open(newline="") as stream:
                submitted = list(csv.DictReader(stream))
            matches_current = len(submitted) == len(saved["query_ids"]) and all(
                row["query_id"] == str(qid)
                and [row[f"item_id_{i}"] for i in range(1, 11)] == list(dict.fromkeys(ids))[:10]
                for row, qid, ids in zip(submitted, saved["query_ids"], saved["ids"])
            )
            if not matches_current:
                continue
        table.loc[name, "Fresh Kaggle R@10"] = public_score

table.to_csv(OUTPUTS / "results_table.csv")

ax = table["R@10"].astype(float).plot(kind="barh", figsize=(7, 4), color="skyblue", edgecolor="black", title="Dev Recall@10 by stage")
ax.invert_yaxis(); plt.tight_layout(); show_plot("06_final_pipeline_01")
display(table)


# %% [markdown]
# ---
# ## [Part C] Case studies (one success, one failure)
# The PDF asks which review details helped or misled the model. Select a success where BM25 missed the gold product but the final system ranks it first, and a failure where the final system misses the gold product in the top 10.
#
# Read the reviews here, on your machine.


# %% [markdown]
# **Procedure**
# 1. Select cases from the current dev rankings.
# 2. Print the gold product's rank at every stage, the reviews, the gold product and the top-3 predictions.


# %%
STAGES = list(dict.fromkeys(["bm25", "dense", "hybrid", FINAL]))
stage_ids = {}
for stage in STAGES:
    rankings = final_dev if stage == FINAL else load_pickle(f"{stage}_dev")
    stage_ids[stage] = dict(zip(rankings["query_ids"], rankings["ids"]))
assert final_dev["query_ids"] == [q["query_id"] for q in dev]

def rank_in(lst, g):
    lst = list(lst)
    return lst.index(g) + 1 if g in lst else None

def get_case(q, ids):
    gold = q["item_id"]
    return q, ids, rank_in(stage_ids["bm25"][q["query_id"]], gold), rank_in(ids, gold)

cases = [get_case(q, ids) for q, ids in zip(dev, final_dev["ids"])]
success = next((c for c in cases if c[3] == 1 and (c[2] is None or c[2] > 10)), None)
failure = next((c for c in cases if c[3] is None or c[3] > 10), None)

def print_case(title, case, max_chars=300):
    if case is None:
        print(f"No {title.lower()} case found in this run.")
        return
    q, ids, rb, rf = case
    ranks = " | ".join(f"{s}: {rank_in(stage_ids[s][q['query_id']], q['item_id'])}" for s in STAGES)
    print("#" * 25, title, q["query_id"], "#" * 25)
    print("Rank of the gold product per stage ->", ranks, f"| final ({FINAL}): {rf}   (None = not in that list)")
    for i, r in enumerate(q["reviews"], 1):
        print(f"[Review {i}] (rating {r['rating']})", clean_text(r["text"])[:max_chars])
    print("\nGOLD  :", q["item_id"], "|", id2item[q["item_id"]]["title"], "| store:", id2item[q["item_id"]]["store"])
    for k, iid in enumerate(ids[:3], 1):
        print(f"TOP {k} :", iid, "|", id2item[iid]["title"], "| store:", id2item[iid]["store"])
    print()

display(print_case("SUCCESS", success))


# %%
display(print_case("FAILURE", failure))


# %% [markdown]
# ---
# ## [Part D] Framework figure + reproducibility checklist
# The report needs **a figure of the whole framework**, from reviews and metadata to the final 10 ids.


# %% [markdown]
# **Procedure**
# 1. Draw the pipeline and save it as `outputs/framework.png`.
# 2. Run the checklist; then do a fresh clone → `pip install -r requirements.txt` → `bash run_all.sh` and compare the MD5 hash.


# %%
from matplotlib.patches import FancyBboxPatch

assignment = M["05"].get("assignment_best")
if FINAL == "assign":
    final_stage = "Competition reranking" if assignment in ("competition", "lexical competition", "cross-encoder lexical competition") else "Sinkhorn assignment"
    final_stage += "\nacross queries"
else:
    final_stage = "Rank candidates"

ranker_label = "Learned reranker\n+ cross-encoder"
if M["05"]["base"] in ("selftrain", "warmup"):
    ranker_label = "Warm-up ranker\n+ lexical evidence" if assignment == "lexical competition" else "Self-trained ranker"

if assignment == "cross-encoder lexical competition":
    ranker_label = "LTR + cross-encoder\n+ lexical evidence"

nodes = {
    "reviews": (0.02, 0.65, "Five cleaned\nreviews"),
    "catalog": (0.02, 0.25, "Product metadata\ntitle, store, fields"),
    "bm25": (0.22, 0.65, "BM25\nper-review scores"),
    "dense": (0.22, 0.25, "Fine-tuned\nContriever"),
    "hybrid": (0.42, 0.45, "Hybrid rank fusion\ntop 200"),
    "category": (0.42, 0.04, "Category agreement\nfeatures"),
    "ranker": (0.62, 0.45, ranker_label),
    "output": (0.82, 0.45, final_stage + "\nTop 10 product IDs"),
}
edges = [
    ("reviews", "bm25"), ("reviews", "dense"),
    ("catalog", "bm25"), ("catalog", "dense"),
    ("bm25", "hybrid"), ("dense", "hybrid"),
    ("hybrid", "ranker"), ("category", "ranker"), ("ranker", "output"),
]
fig, ax = plt.subplots(figsize=(12, 4.5))
ax.set(xlim=(0, 1), ylim=(0, 1))
ax.axis("off")
width, height = 0.155, 0.21
for x, y, label in nodes.values():
    ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.01",
                                fc="#e8f1fb", ec="#2b6cb0"))
    ax.text(x + width / 2, y + height / 2, label, ha="center", va="center", fontsize=9)
for start, end in edges:
    x1, y1, _ = nodes[start]
    x2, y2, _ = nodes[end]
    ax.annotate("", xy=(x2 - 0.01, y2 + height / 2), xytext=(x1 + width + 0.01, y1 + height / 2),
                arrowprops={"arrowstyle": "->", "color": "#4a5568"})
ax.set_title("Standalone review-to-product matching")
fig.tight_layout()
fig.savefig(OUTPUTS / "framework.png", dpi=200)
show_plot("06_final_pipeline_02")

checklist = {
    "seeds fixed in every notebook (set_seed(42))": True,
    "data only from data/": True,
    "README explains setup + run order": (PROJECT / "README.md").exists(),
    "run_all.sh present": (PROJECT / "run_all.sh").exists(),
    "requirements.txt present": (PROJECT / "requirements.txt").exists(),
    "final CSV present": (SUBMISSIONS / f"{STUDENT_ID}_final.csv").exists(),
    "no LLM API calls in the pipeline": True,
}
display(pd.Series(checklist))


# %% [markdown]
# ---
# ## Results and decisions
# - The selected 3e-5 Contriever run with supervised warm-up and 75% lexical / 25% warm-up competition scored **0.7020** on dev and **0.72303** on Kaggle.
# - The previous full-run self-training submission scored 0.6930 on dev and 0.71537 on Kaggle.
# - The earlier historical best standalone submission scored 0.71860 on Kaggle.
# - Cross-encoder rescoring after warm-up reduced dev Recall@10 to 0.6935 and was rejected with the tested settings.
# - See `experiments.md` for detailed comparisons.
