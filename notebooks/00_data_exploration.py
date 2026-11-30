#!/usr/bin/env python3
"""Sectioned pipeline stage. Run this file or use run_all.sh."""

import os

os.environ.setdefault("MPLBACKEND", "Agg")


# %% [markdown]
# <sub>DATA304 Final Project · Stage 00</sub>


# %% [markdown]
# # 00. Data Exploration — Which Product Are These Reviews About?
#
# In this notebook, we explore the **final-project dataset** to understand what each file contains *before* building any model.
# Every number we measure here becomes a reason for a design choice later (and a sentence in the report).
#
# ### Method
# 1. **Load the four provided files** and check their structure with `assert`s
# 2. **Inspect one example end to end** (reviews → product → category)
# 3. **Measure the catalog fields and the reviews** (empty fields, lengths)
# 4. **Analyse the category taxonomy** (levels, examples per category)
# 5. **Work out how train / test / catalog relate** — the most important finding for the whole project
# 6. **Measure which signals link reviews to products** (store name, title words)
# 7. **Set up evaluation** (dev split, Recall@10, random baseline)
#
# ---
#
# ### Methods and sources (20–30 min)
# | Method | Assignment | Lecture |
# |---|---|---|
# | Data-exploration workflow (load → check → distribution plots) | **P1a** `data-exploration.ipynb` | — |
# | Recall@k, random / perfect runs | **P4a** `recall_at_k_single_E`, `evaluate_run`, `build_random_run` | **L9 Search 1** pp.15–16 |
# | Label distribution plots | **P1a** `label_dist_df` | — |
# | Limited labels / label structure (for Task 3) | **P2c** `InnerProductClassifier`, **P5b** `LabelGCN` | **L6** pp.21–22, **L13** pp.32–37 |


# %%
from pathlib import Path
import sys, json, re, random
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# === Reproducibility (required by the project guidelines) ===
random.seed(42)
np.random.seed(42)

# === Path config ===
PROJECT = Path(__file__).resolve().parent.parent
DATA = PROJECT / "data"
CATALOG_PATH  = DATA / "catalog.json"            # 50,000 products: item_id, title, store, features, description
TRAIN_PATH    = DATA / "train_gold.json"         # 20,000 instances: 5 reviews + item_id + category_path
TEST_PATH     = DATA / "test_queries.json"       # 19,858 instances: 5 reviews only
TAXONOMY_PATH = DATA / "category_taxonomy.txt"   # 500 category paths

# Shared helpers provide the project paths and evaluation functions.
from project_utils import *


# %%
# === Helpers: JSON loader (same idea as P1a `load_json`) ===
def load_json(path):
    # Load a JSON file as a Python object.
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# %% [markdown]
# ## A. Data files
# Source: **P1a** "A. Corpus & Queries" — load each file, print its shape and columns, and check assumptions with `assert`.


# %% [markdown]
# ### A-1. Product catalog (`catalog.json`)


# %%
# === Load catalog from the project data directory ===
catalog = load_json(CATALOG_PATH)
df_catalog = pd.DataFrame(catalog)

print("Catalog shape:", df_catalog.shape)
print("Columns:", df_catalog.columns.tolist())
display(df_catalog.tail(5))


# %%
# === Basic checks for catalog ===
assert {"item_id", "title", "store", "features", "description"}.issubset(df_catalog.columns), "Missing columns"
n_items = len(df_catalog)
n_unique = df_catalog["item_id"].nunique()
print(f"#Items: {n_items} | #Unique item_id: {n_unique} | Duplicates: {n_items - n_unique}")
assert n_items == 50_000 and n_unique == n_items

# item_id -> catalog row; you will use this dictionary in every notebook
id2item = {it["item_id"]: it for it in catalog}


# %% [markdown]
# ### A-2. Training instances (`train_gold.json`)


# %%
# === Load training instances: query_id, item_id, category_path, reviews (5 per instance) ===
train = load_json(TRAIN_PATH)
df_train = pd.DataFrame([
    {"query_id": q["query_id"], "item_id": q["item_id"],
     "category_path": q["category_path"], "n_reviews": len(q["reviews"])}
    for q in train
])
print("Train shape:", df_train.shape)
print("Fields of one review:", list(train[0]["reviews"][0].keys()))
display(df_train.tail(5))


# %%
# === Basic checks for train ===
assert (df_train["n_reviews"] == 5).all(), "Every instance should have exactly 5 reviews"
assert df_train["item_id"].isin(id2item.keys()).all(), "Every gold item must exist in the catalog"
display(print("#Train instances:", len(df_train), "| #Unique query_id:", df_train["query_id"].nunique()))


# %% [markdown]
# ### A-3. Test queries (`test_queries.json`)


# %%
# === Load test queries: query_id, reviews (no item_id, no category_path) ===
test = load_json(TEST_PATH)
df_test = pd.DataFrame([{"query_id": q["query_id"], "n_reviews": len(q["reviews"])} for q in test])
print("Test shape:", df_test.shape)
print("Keys of one test instance:", list(test[0].keys()))
assert (df_test["n_reviews"] == 5).all()


# %% [markdown]
# ### A-4. Category taxonomy (`category_taxonomy.txt`)


# %%
# === Load taxonomy: one category path per line ===
with open(TAXONOMY_PATH, encoding="utf-8") as f:
    taxonomy = [line.strip() for line in f if line.strip()]
print("#Category paths:", len(taxonomy))
print("\n[Example paths]")
for p in taxonomy[:5]:
    print(" -", p)


# %% [markdown]
# ### A-5. One example end to end
# Source: **P1a** "Display a few samples" · **P4b** `preview_qid`.
# Read the five reviews **before** looking at the answer and try to guess the product yourself.


# %%
# === Example: show one training instance (reviews first, answer last) ===
def show_instance(q, max_chars=300):
    print(f"query_id = {q['query_id']}\n")
    for i, r in enumerate(q["reviews"], 1):
        print(f"[Review {i}] rating={r['rating']} helpful={r['helpful_vote']} verified={r['verified_purchase']}")
        print("   ", clean_text(r["text"])[:max_chars], "\n")
    if "item_id" in q:   # only training instances carry the answer
        item = id2item[q["item_id"]]
        print("=" * 80)
        print("ANSWER  :", q["item_id"], "|", item["title"])
        print("STORE   :", item["store"])
        print("CATEGORY:", q["category_path"])

display(show_instance(train[0]))


# %% [markdown]
# ## 1. Catalog fields — what can we match against?
# Each product is described by `title`, `store`, `features`, `description`. Retrieval models (BM25, dense) compare the reviews with a **document text** built from these fields.
# Before choosing which fields to use and how to weight them, we need to know how often each is **empty** and how **long** it is.
# Source: **L9 Search 1** pp.45–48 — BM25's `b` parameter normalises by document length, so the length distribution matters.


# %% [markdown]
# **Procedure**
# 1. For each field in `["title", "store", "features", "description"]`, compute
#    - the **fraction of items where it is empty** (use `clean_text`, then `len(...) == 0`)
#    - the **median** and **95th-percentile** length in characters
# 2. Put the result in a `pd.DataFrame` with one row per field and display it.
# 3. Plot a histogram of the full document length `len(item_text(item))` with a **log-scaled x-axis**.


# %%
# === Task 1-1 & 1-2: empty fraction and length (chars) per catalog field ===
fields = ["title", "store", "features", "description"]

rows = []
for f in fields:
    # clean_text removes HTML tags / video markers and collapses whitespace,
    # so a field that only contains markup also counts as empty
    lengths = np.array([len(clean_text(it[f])) for it in catalog])
    rows.append({
        "field": f,
        "empty_frac": (lengths == 0).mean(),          # fraction of items with no text
        "median_len": np.median(lengths),             # typical length
        "p95_len": np.percentile(lengths, 95),        # long tail
    })

df_fields = pd.DataFrame(rows).set_index("field")
display(df_fields.round(3))


# %%
# === Task 1-3: distribution of the full document text used for retrieval ===
# item_text() joins title + store + features + description and skips empty fields
doc_len = np.array([len(item_text(it)) for it in catalog])
print(f"Document length (chars): median={np.median(doc_len):.0f} | p95={np.percentile(doc_len, 95):.0f} | max={doc_len.max()}")

plt.figure(figsize=(7, 4))
bins = np.logspace(np.log10(max(doc_len.min(), 1)), np.log10(doc_len.max()), 60)  # log-spaced bins for a log x-axis
plt.hist(doc_len, bins=bins, color="skyblue", edgecolor="black")
plt.xscale("log")
plt.xlabel("Document length (characters, log scale)")
plt.ylabel("#Items")
plt.title("Catalog document length")
plt.tight_layout()
display(show_plot("00_data_exploration_01"))


# %% [markdown]
# ## 2. Reviews — what does a query look like?
# Our "query" is **five reviews of the same product**. How long they are decides how we can feed them to models:
# BERT-based encoders read at most **512 tokens (≈ 2,000 characters)**, so long inputs get truncated.
# Source: **L4 Vectors 3** p.34 onward (BERT input) · **L11 Search 3** p.7 (bi-encoder).


# %% [markdown]
# **Procedure**
# 1. Compute the length (chars) of **every single review** in train and in test. Print median / p95 / max for each.
# 2. Compute the length of the **5 reviews joined** (`query_text(q)`) for train. What fraction exceeds 2,000 chars?
# 3. Compare train vs test medians. *If they differ a lot, results on a dev split from train would be less trustworthy.*
# 4. Plot the distribution of `rating` and report the fraction of `verified_purchase == True`.


# %%
# === Task 2-1 & 2-3: single-review length, train vs test ===
def review_lengths(data):
    # Length in characters of every individual review (5 per instance).
    return np.array([len(r["text"]) for q in data for r in q["reviews"]])

len_train, len_test = review_lengths(train), review_lengths(test)
df_rev = pd.DataFrame({
    split: {"#reviews": len(L), "median": np.median(L), "p95": np.percentile(L, 95), "max": L.max()}
    for split, L in [("train", len_train), ("test", len_test)]
}).T
display(df_rev)


# %%
# === Task 2-2: length of the 5 reviews joined into one query ===
# BERT reads at most 512 tokens; ~4 characters per token -> ~2,000 characters
BERT_CHAR_LIMIT = 2000
joined_len = np.array([len(query_text(q)) for q in train])
print(f"Joined 5 reviews (chars): median={np.median(joined_len):.0f} | p95={np.percentile(joined_len, 95):.0f}")
print(f"Fraction longer than {BERT_CHAR_LIMIT} chars: {(joined_len > BERT_CHAR_LIMIT).mean():.3f}")

plt.figure(figsize=(7, 4))
plt.hist(np.clip(joined_len, 0, 8000), bins=80, color="skyblue", edgecolor="black")
plt.axvline(BERT_CHAR_LIMIT, color="red", linestyle="--", label="≈ 512 BERT tokens")
plt.xlabel("Length of 5 joined reviews (chars, clipped at 8,000)")
plt.ylabel("#Instances")
plt.title("Query length (train)")
plt.legend()
plt.tight_layout()
display(show_plot("00_data_exploration_02"))


# %%
# === Task 2-4: other review fields (rating, verified_purchase, helpful_vote) ===
ratings  = [r["rating"] for q in train for r in q["reviews"]]
verified = [r["verified_purchase"] for q in train for r in q["reviews"]]
helpful  = np.array([r["helpful_vote"] for q in train for r in q["reviews"]])

print(f"Verified purchases: {np.mean(verified):.3f}")
print(f"helpful_vote: fraction with 0 votes = {(helpful == 0).mean():.3f} | max = {helpful.max()}")

rating_counts = pd.Series(ratings).value_counts().sort_index()
rating_counts.plot(kind="bar", color="skyblue", edgecolor="black", figsize=(6, 4), title="Review rating distribution (train)")
plt.xlabel("rating")
plt.ylabel("#Reviews")
plt.tight_layout()
display(show_plot("00_data_exploration_03"))


# %% [markdown]
# ## 3. Category taxonomy
# Each training instance has a `category_path` (e.g. `Root > Level1 > Level2 > Leaf`). Categories are not given for test instances or catalog items,
# but a model that **predicts the category** from reviews could narrow down the candidates.
# Source: **P1a** `label_dist_df` · **P2c** label-embedding classifier + self-training · **P5b** `LabelGCN` · **L11 Search 3** pp.32–36 (search enhanced by classification).


# %% [markdown]
# **Procedure**
# 1. Split each taxonomy line on `" > "`. How many levels per path? How many **distinct names at each level**?
# 2. Count training instances per `category_path` (`Counter` or `value_counts`). Report **min / median / max**.
# 3. Plot the per-category counts sorted from largest to smallest (like P1a's label-distribution bar chart).
# 4. Check that every training `category_path` appears in the taxonomy file.


# %%
# === Task 3-1: structure of the taxonomy ===
levels = [[name.strip() for name in p.split(">")] for p in taxonomy]
print("Levels per path:", Counter(len(l) for l in levels))

max_depth = max(len(l) for l in levels)
for d in range(max_depth):
    # distinct *prefixes* (a name can repeat under different parents, so count the path up to level d)
    n_prefix = len({tuple(l[:d + 1]) for l in levels if len(l) > d})
    print(f"Level {d + 1}: {n_prefix} distinct nodes")


# %%
# === Task 3-2 & 3-3: training examples per category (cf. P1a `label_dist_df`) ===
cat_counts = df_train["category_path"].value_counts()     # sorted from largest to smallest
print(f"#Categories in train: {len(cat_counts)}")
print(f"Examples per category: min={cat_counts.min()} | median={cat_counts.median():.0f} | max={cat_counts.max()}")
print(f"Categories with exactly the minimum count: {(cat_counts == cat_counts.min()).sum()}")

plt.figure(figsize=(10, 4))
plt.bar(range(len(cat_counts)), cat_counts.values, color="skyblue", width=1.0)
plt.xlabel("Category rank (sorted by count)")
plt.ylabel("#Training instances")
plt.title("Training instances per category")
plt.tight_layout()
show_plot("00_data_exploration_04")

# Top-level (level-1) distribution: which broad areas dominate?
top_level = df_train["category_path"].str.split(">").str[0].str.strip()
display(top_level.value_counts())


# %%
# === Task 3-4: every training label must exist in the taxonomy ===
missing = set(df_train["category_path"]) - set(taxonomy)
print("Train category paths missing from taxonomy:", len(missing))
assert not missing


# %% [markdown]
# ## 4. How do train, test and the catalog relate?
# 20,000 train + 19,858 test = 39,858 instances, but the catalog has 50,000 products.
# If each product appears in **at most one** instance, then a test answer can **never** be a training product —
# and removing the training products from the candidates would shrink the search space from 50k to ~30k.
# Source: `final_project.pdf` pp.4–5 (problem definition).


# %% [markdown]
# **Procedure**
# 1. Are the 20,000 training `item_id`s all **distinct**?
# 2. How many catalog items are **not** a training item? (= answers for test + distractors)
# 3. Run the next (given) cell and compare `default` vs `default + exclude train items` on the dev split.


# %%
# === Task 4-1: is each product used by at most one training instance? ===
train_items = set(df_train["item_id"])
print(f"#Training instances: {len(df_train)} | #Distinct training items: {len(train_items)}")

# === Task 4-2: how many catalog items are left once training items are removed? ===
non_train_items = set(id2item) - train_items
print(f"#Catalog items: {len(id2item)} | #Not a training item: {len(non_train_items)}")
print(f"#Test instances: {len(test)}")
display(print(f"If every test answer is a distinct non-training item, "
      f"{len(non_train_items) - len(test)} catalog items are pure distractors."))


# %%
# === BM25 dev results, saved by Stage 01 (dev = 2,000 held-out train instances) ===
metrics_path = PROJECT / "outputs" / "metrics_01.json"
if metrics_path.is_file():
    m01 = load_json(metrics_path)
    res = [{"name": "BM25 default (k1=1.2, b=0.75)", **m01["default"]},
           {"name": "BM25 tuned (final candidates)", **m01["final_dev"]}]
    display(pd.DataFrame(res)[["name", "R@1", "R@10", "R@100", "R@200", "MRR"]])
else:
    print("outputs/metrics_01.json not found yet: run notebooks/01_bm25.py, then re-run this cell.")


# %% [markdown]
# ## 5. Which signals link reviews to products?
# E-commerce users care about a few **aspects**: category, brand, colour (**L11 Search 3** pp.27–31).
# Here we measure how often the most precise signals — the **store/brand name** and the **title words** — actually appear in the reviews.
# This tells us where lexical matching (BM25, **L9**) can succeed and where we will need semantic matching (dense retrieval, **L10**).


# %% [markdown]
# **Procedure**
# 1. For each training instance, check whether the product's `store` (lowercased, length > 2) appears in **any** of its 5 reviews (lowercased). Report the fraction.
# 2. **Title-word recall:** for each training instance, take the title's words (lowercase, length > 2, not in `ENGLISH_STOP_WORDS`) and compute the fraction that appear anywhere in the 5 reviews. Report the median, the fraction with recall = 0, and plot the histogram.
#    *Hint:* `from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS`, and `re.findall(r"[a-z0-9]+", text.lower())`.
# 3. Print one instance with **high** title-word recall and one with **zero** (use `show_instance`). Keep both for the case study.


# %%
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

def content_words(text):
    # Lowercase word set without stopwords and very short tokens.
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in ENGLISH_STOP_WORDS}

store_hit, title_recall = [], []
for q in train:
    item = id2item[q["item_id"]]
    reviews_lower = " ".join(r["text"] for r in q["reviews"]).lower()

    # === Task 5-1: does the store / brand name appear in any review? ===
    store = clean_text(item["store"]).lower()
    store_hit.append(len(store) > 2 and store in reviews_lower)

    # === Task 5-2: fraction of the title's content words that appear in the reviews ===
    title_words = content_words(item["title"])
    review_words = content_words(reviews_lower)
    title_recall.append(len(title_words & review_words) / len(title_words) if title_words else np.nan)

store_hit = np.array(store_hit)
title_recall = np.array(title_recall)

print(f"Store name appears in >= 1 review: {store_hit.mean():.3f}")
print(f"Title-word recall: median={np.nanmedian(title_recall):.3f} | "
      f"= 0: {np.nanmean(title_recall == 0):.3f} | >= 0.5: {np.nanmean(title_recall >= 0.5):.3f}")

plt.figure(figsize=(7, 4))
plt.hist(title_recall[~np.isnan(title_recall)], bins=20, color="skyblue", edgecolor="black")
plt.xlabel("Fraction of title words found in the 5 reviews")
plt.ylabel("#Training instances")
plt.title("Title-word recall")
plt.tight_layout()
display(show_plot("00_data_exploration_05"))


# %%
# === Task 5-3: one easy and one hard instance for the case study ===
easy_idx = int(np.where(title_recall == 1.0)[0][0])   # every title word is in the reviews -> BM25 should succeed
hard_idx = int(np.where(title_recall == 0.0)[0][0])   # no title word in the reviews -> BM25 must rely on other fields

print("#" * 30, "EASY (title-word recall = 1.0)", "#" * 30)
display(show_instance(train[easy_idx]))


# %%
print("#" * 30, "HARD (title-word recall = 0.0)", "#" * 30)
display(show_instance(train[hard_idx]))


# %% [markdown]
# ## 6. Evaluation — dev split, Recall@10 and a random baseline
# Kaggle's private leaderboard is hidden, so we need our **own dev set** to compare ideas quickly.
# `src/common.dev_split` holds out 2,000 training instances (seed 42). `src/common.recall_at_k` is your **P4a** `recall_at_k_single_E` turned into a reusable function.
# Source: **P4a** `build_random_run`, `evaluate_run` · **L9 Search 1** pp.15–16.


# %%
# === Given: the dev split used by every notebook ===
tr, dev = dev_split(train)                 # 18,000 / 2,000
dev_gold = [q["item_id"] for q in dev]
display(print(len(tr), len(dev)))


# %% [markdown]
# **Procedure**
# 1. Compute the random-baseline Recall@10 **analytically** (one line).
# 2. Verify it **by simulation**: for each dev instance draw 10 distinct random catalog ids with `np.random.default_rng(42)`, then call `recall_at_k(ranked, dev_gold, ks=(10,))`.
# 3. Repeat the analytic calculation for a pool of ~30,000 items (Task 4). How much does the pool size alone change it?


# %%
# === Task 6-1: analytic random baseline ===
# 10 distinct guesses out of N items -> P(gold in top-10) = 10 / N
TOP_K = 10
p_random_50k = TOP_K / len(id2item)
print(f"Analytic random Recall@10 (pool = {len(id2item):,}): {p_random_50k:.5f}")

# === Task 6-2: verify by simulation (cf. P4a `build_random_run`) ===
rng = np.random.default_rng(42)
all_ids = np.array(sorted(id2item))
random_run = [list(rng.choice(all_ids, size=TOP_K, replace=False)) for _ in dev]
print("Simulated random run :", recall_at_k(random_run, dev_gold, ks=(TOP_K,)))

# Sanity check (cf. P4a `build_perfect_run`): gold item at rank 1 -> Recall@10 = 1.0, MRR = 1.0
perfect_run = [[g] + list(rng.choice(all_ids, size=TOP_K - 1, replace=False)) for g in dev_gold]
print("Perfect run (sanity) :", recall_at_k(perfect_run, dev_gold, ks=(TOP_K,)))

# === Task 6-3: effect of the candidate pool size alone ===
pool_30k = len(id2item) - len(set(df_train["item_id"]))
display(print(f"Analytic random Recall@10 (pool = {pool_30k:,}): {TOP_K / pool_30k:.5f}  "
      f"(x{len(id2item) / pool_30k:.2f} vs. 50k pool)"))


# %% [markdown]
# ---
# ## Findings used in the design
# - **Catalog fields** differ a lot in coverage and length (`description` is often empty; document length is long-tailed). So `item_text` skips empty fields, and BM25's length normalisation `b` is tuned in Stage 01.
# - **Queries** are five reviews. Joined, they often exceed BERT's 512-token limit, so the dense model encodes reviews one by one (Stage 02).
# - **Categories** form a large taxonomy with few examples per leaf: a limited-label classification problem (P2c, P5b), used as a soft signal in Stage 03.
# - **Train vs. test:** the 20,000 training products are distinct (40% of the catalog). Whether test answers can be training products **cannot be decided on dev**. It was tested on Kaggle in Stage 01 (they can).
# - **Evaluation:** dev = 2,000 held-out training instances (seed 42); metric Recall@10; random baseline ≈ 10 / 50,000.
