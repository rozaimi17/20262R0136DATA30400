"""Shared helpers for the project notebooks (same role as `ir_utils.py` / `utils.py` in the assignments).

Usage inside a notebook in notebooks/:
    from project_utils import *

Sources: P1a `load_json` · P4a `recall_at_k_single_E`, `evaluate_run` · P1d/P2c submission cells.
"""
import csv
import json
import os
import pickle
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

# ------------------------------------------------------------------ paths
PROJECT = Path(__file__).resolve().parent.parent
DATA = PROJECT / "data"
OUTPUTS = Path(os.environ.get("PROJECT_OUTPUTS", PROJECT / "outputs"))   # env override only for quick smoke tests
SUBMISSIONS = PROJECT / "submissions"

CATALOG_PATH = DATA / "catalog.json"
TRAIN_PATH = DATA / "train_gold.json"
TEST_PATH = DATA / "test_queries.json"
TAXONOMY_PATH = DATA / "category_taxonomy.txt"

STUDENT_ID = "2024320312"
SEED = 42
TOP_K = 10


# ------------------------------------------------------------------ reproducibility
def set_seed(seed=SEED):
    """Fix all random seeds (required by the project guidelines)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ------------------------------------------------------------------ loading
def load_json(path):
    """Load a JSON file as a Python object (same idea as P1a `load_json`)."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_data():
    """Return catalog, train, test, taxonomy."""
    catalog = load_json(CATALOG_PATH)
    train = load_json(TRAIN_PATH)
    test = load_json(TEST_PATH)
    with open(TAXONOMY_PATH, encoding="utf-8") as f:
        taxonomy = [line.strip() for line in f if line.strip()]
    return catalog, train, test, taxonomy


# ------------------------------------------------------------------ text
_VIDEO = re.compile(r"\[\[VIDEOID:[^\]]*\]\]")   # video placeholders inside some reviews
_HTML = re.compile(r"<[^>]+>")                   # HTML tags
_WS = re.compile(r"\s+")                         # runs of whitespace


def clean_text(s):
    """Remove video markers / HTML tags and collapse whitespace; empty or missing -> ""."""
    if not s:
        return ""
    if isinstance(s, list):
        s = " ".join(map(str, s))
    s = _VIDEO.sub(" ", str(s))
    s = _HTML.sub(" ", s)
    return _WS.sub(" ", s).strip()


ITEM_FIELDS = ["title", "store", "features", "description"]


import html, unicodedata
from functools import lru_cache
from nltk.stem.snowball import EnglishStemmer

_stem = lru_cache(maxsize=200000)(EnglishStemmer().stem)
_WORD = re.compile(r"[a-z]+|[0-9]+(?:\.[0-9]+)?")
_TAG = re.compile(r"<[^>]{1,120}>")


def stem_clean(value):
    """Stemmed text normalisation: unescape HTML, NFKD, lowercase, drop tags, keep words/numbers, Snowball-stem."""
    value = unicodedata.normalize("NFKD", html.unescape(value or "")).lower()
    return " ".join(_stem(w) for w in _WORD.findall(_TAG.sub(" ", value)))


def item_text(item, fields=ITEM_FIELDS):
    """Document text of one product: chosen fields joined, empty fields skipped."""
    parts = [clean_text(item.get(f)) for f in fields]
    return " ".join(p for p in parts if p)


def review_texts(instance):
    """List of the 5 cleaned review texts of one instance."""
    return [clean_text(r.get("text", "")) for r in instance["reviews"]]


def query_text(instance):
    """Query text of one instance: its 5 reviews joined into one string."""
    return " ".join(review_texts(instance))


# ------------------------------------------------------------------ splits
def dev_split(train, n_dev=2000, seed=SEED):
    """Hold out n_dev training instances as the local dev set (same split in every notebook)."""
    idx = list(range(len(train)))
    random.Random(seed).shuffle(idx)
    dev = [train[i] for i in idx[:n_dev]]
    tr = [train[i] for i in idx[n_dev:]]
    return tr, dev


def ltr_split(tr, n_ltr=4000, seed=SEED):
    """Split the non-dev training set into
    - part A: trains retrievers / classifiers (Modules 2-3)
    - part B: trains the reranker on *unseen* queries (Module 4), avoiding leakage."""
    idx = list(range(len(tr)))
    random.Random(seed + 1).shuffle(idx)
    part_b = [tr[i] for i in idx[:n_ltr]]
    part_a = [tr[i] for i in idx[n_ltr:]]
    return part_a, part_b


def exclusion_mask(kind, instances, item_ids, train, tr):
    """Candidate-exclusion rule of notebook 01 Part D/E (True = item may not be returned).
    - "test": every training item (a test answer is never a training item)
    - "dev" : items of the 18,000 non-dev training instances (no dev label used)
    - "tr"  : every training item except the query's own gold item (same situation as test)"""
    if kind == "test":
        return np.isin(item_ids, [q["item_id"] for q in train])
    if kind == "dev":
        return np.isin(item_ids, [q["item_id"] for q in tr])
    is_train = np.isin(item_ids, [q["item_id"] for q in train])
    pos = {iid: i for i, iid in enumerate(item_ids)}
    m = np.broadcast_to(is_train, (len(instances), len(item_ids))).copy()
    m[np.arange(len(instances)), [pos[q["item_id"]] for q in instances]] = False
    return m


# ------------------------------------------------------------------ evaluation
def recall_at_k(ranked, gold, ks=(1, 10, 50, 100, 200)):
    """Recall@k for instances with exactly one correct item (cf. P4a `recall_at_k_single_E`), plus MRR.
    ranked: list of ranked item-id lists, gold: list of correct item ids."""
    out = {f"R@{k}": sum(g in list(r[:k]) for r, g in zip(ranked, gold)) / len(gold) for k in ks}
    out["MRR"] = float(np.mean([1.0 / (list(r).index(g) + 1) if g in list(r) else 0.0
                                for r, g in zip(ranked, gold)]))
    return out


def fmt(metrics):
    """One-line string of a metrics dict."""
    return " | ".join(f"{k}: {v:.4f}" for k, v in metrics.items())


# ------------------------------------------------------------------ saving intermediate results
def save_pickle(obj, name):
    """Save an object to outputs/<name>.pkl so later notebooks can reuse it."""
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    path = OUTPUTS / f"{name}.pkl"
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    return path


def load_pickle(name):
    """Load outputs/<name>.pkl written by an earlier notebook."""
    with open(OUTPUTS / f"{name}.pkl", "rb") as f:
        return pickle.load(f)


def save_json(obj, name):
    """Save a small result (e.g. dev metrics) to outputs/<name>.json."""
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    path = OUTPUTS / f"{name}.json"
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
    return path


# ------------------------------------------------------------------ rank fusion
def fuse_rankings(ranked_lists, weights=None, k=60, topk=200):
    """Weighted reciprocal-rank fusion of several ranked lists for ONE query.
    score(d) = sum_i w_i / (k + rank_i(d)).  P4b `ensemble_runs` is the special case k=0.
    Returns (ids, scores) sorted by fused score."""
    weights = weights or [1.0] * len(ranked_lists)
    scores = defaultdict(float)
    for w, lst in zip(weights, ranked_lists):
        for r, d in enumerate(lst, 1):
            scores[d] += w / (k + r)
    best = sorted(scores.items(), key=lambda x: -x[1])[:topk]
    return [d for d, _ in best], [s for _, s in best]


# ------------------------------------------------------------------ Kaggle submission
def write_submission(test, ranked, name):
    """Write submissions/<name>.csv with columns query_id, item_id_1 .. item_id_10 (distinct ids)."""
    SUBMISSIONS.mkdir(parents=True, exist_ok=True)
    path = SUBMISSIONS / f"{name}.csv"
    fields = ["query_id"] + [f"item_id_{i}" for i in range(1, TOP_K + 1)]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for inst, items in zip(test, ranked):
            top = list(dict.fromkeys(items))[:TOP_K]          # distinct, keep order
            assert len(top) == TOP_K, f"{inst['query_id']}: fewer than {TOP_K} items"
            row = {"query_id": inst["query_id"]}
            row.update({f"item_id_{i}": it for i, it in enumerate(top, 1)})
            w.writerow(row)
    return path



def display(value):
    """Use rich notebook output when available, with a terminal fallback."""
    if value is not None:
        try:
            from IPython import get_ipython
            if get_ipython() is not None:
                from IPython.display import display as rich_display
                rich_display(value)
                return
        except ImportError:
            pass
        print(value)


def show_plot(name):
    """Save diagnostic figures and also display them in a notebook kernel."""
    import matplotlib.pyplot as plt

    directory = OUTPUTS / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    for index, number in enumerate(plt.get_fignums(), start=1):
        path = directory / f"{name}_{index}.png"
        plt.figure(number).savefig(path, dpi=160, bbox_inches="tight")
        print(f"Saved figure: {path}")
        try:
            from IPython import get_ipython
            if get_ipython() is not None:
                from IPython.display import display as rich_display
                rich_display(plt.figure(number))
        except ImportError:
            pass
    plt.close("all")
