"""Learning-to-rank helpers shared by stages 04 and 05.

- Pair features for (query, candidate product): BM25, dense, category, lexical, rank features
- A small PyTorch ranker trained with point-wise, pair-wise or list-wise loss
- Review-spread features (experiment in notebook 04 Part C-3, kept off: no dev gain)

Sources: Lecture 10 (Search 2) pp.16-23 (point/pair/list-wise LTR) · Lecture 11 (Search 3) pp.7, 15 (multi-stage pipeline) ·
P4b two-stage ranking · P1d/P2c training loop with early stopping + deepcopy of the best state.
"""
import copy
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from tqdm.auto import tqdm

FEATURES = [
    "bm25_joined", "bm25_rev_sum", "bm25_rev_max",           # lexical match (notebook 01)
    "dense_cos", "dense_rev_max", "dense_rev_min",           # semantic match (notebook 02)
    "inv_rank_hybrid", "log_rank_bm25", "log_rank_dense",    # where each first stage put the item
    "cat_leaf_match", "cat_l1_match",                        # category agreement (notebook 03)
    "store_in_reviews", "title_overlap",                     # exact aspect signals (Module 0, Task 5)
    "item_log_len", "desc_empty",                            # document properties
    "bm25_gap_to_best", "dense_gap_to_best",                 # score relative to the best candidate of the query
]
FEATURE_GROUPS = {
    "bm25": ["bm25_joined", "bm25_rev_sum", "bm25_rev_max", "bm25_gap_to_best", "log_rank_bm25"],
    "dense": ["dense_cos", "dense_rev_max", "dense_rev_min", "dense_gap_to_best", "log_rank_dense"],
    "category": ["cat_leaf_match", "cat_l1_match"],
    "lexical aspects": ["store_in_reviews", "title_overlap"],
    "hybrid rank": ["inv_rank_hybrid"],
    "document": ["item_log_len", "desc_empty"],
}


def content_words(text):
    """Lowercase word set without stopwords and very short tokens (Module 0, Task 5)."""
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in ENGLISH_STOP_WORDS}


class BM25Scorer:
    """Scores (query, item) pairs with the BM25 weights saved by notebook 01 (`bm25_state.pkl`)."""

    def __init__(self, state):
        self.vec, self.WT = state["vec"], state["WT"]          # WT: [vocab, n_items]

    def _q(self, texts):
        q = self.vec.transform(texts).tocsr().astype(np.float32)
        q.data = 1.0 + np.log(q.data)                           # log query tf, as in notebook 01
        return q

    def pair_scores(self, texts, rows, batch=256):
        """texts: n strings, rows: int array [n, C] of item rows -> scores [n, C]."""
        out = np.zeros(rows.shape, dtype=np.float32)
        for s in range(0, len(texts), batch):
            full = (self._q(texts[s:s + batch]) @ self.WT).toarray()          # [b, n_items]
            out[s:s + batch] = np.take_along_axis(full, rows[s:s + batch], axis=1)
        return out


def build_features(instances, cand_ids, ctx, review_texts_fn, chunk=500, desc="features"):
    """Feature tensor for every (query, candidate), computed `chunk` queries at a time to bound memory.
    ctx arrays q_emb / rev_emb / cat_q are aligned with `instances`."""
    Xs, ys = [], []
    for s in tqdm(range(0, len(instances), chunk), desc=desc, leave=False):
        sub = dict(ctx, q_emb=ctx["q_emb"][s:s + chunk], rev_emb=ctx["rev_emb"][s:s + chunk], cat_q=ctx["cat_q"][s:s + chunk])
        X, y = _build_chunk(instances[s:s + chunk], cand_ids[s:s + chunk], sub, review_texts_fn)
        Xs.append(X); ys.append(y)
    return np.concatenate(Xs), (None if ys[0] is None else np.concatenate(ys))


def _build_chunk(instances, cand_ids, ctx, review_texts_fn):
    """Feature tensor for every (query, candidate) of one chunk.

    instances : list of query instances (aligned with cand_ids and the ctx query arrays)
    cand_ids  : list of candidate id lists, each of length C (hybrid top-C)
    ctx       : dict with item_index, bm25 (BM25Scorer), item_emb, q_emb, rev_emb, cat_q, cat_item, l1_of_leaf,
                bm25_rank, dense_rank (dict query_id -> {item_id: rank}), item_store, item_title_words, item_log_len, item_desc_empty
    returns X [n, C, F] float32, labels [n, C] (1 = gold, only if instances carry item_id)
    """
    n, C = len(instances), len(cand_ids[0])
    rows = np.array([[ctx["item_index"][i] for i in c] for c in cand_ids])
    X = np.zeros((n, C, len(FEATURES)), dtype=np.float32)
    f = {name: k for k, name in enumerate(FEATURES)}

    # --- BM25: joined query + each review separately
    joined = [" ".join(review_texts_fn(q)) for q in instances]
    X[:, :, f["bm25_joined"]] = ctx["bm25"].pair_scores(joined, rows)
    flat = [t for q in instances for t in review_texts_fn(q)]
    rev = ctx["bm25"].pair_scores(flat, np.repeat(rows, 5, axis=0)).reshape(n, 5, C)
    X[:, :, f["bm25_rev_sum"]] = rev.sum(1)
    X[:, :, f["bm25_rev_max"]] = rev.max(1)

    # --- dense: query vector and the 5 review vectors against the item vector
    it = ctx["item_emb"][rows]                                          # [n, C, h]
    X[:, :, f["dense_cos"]] = np.einsum("nh,nch->nc", ctx["q_emb"], it)
    rv = np.einsum("nrh,nch->nrc", ctx["rev_emb"].astype(np.float32), it)
    X[:, :, f["dense_rev_max"]] = rv.max(1)
    X[:, :, f["dense_rev_min"]] = rv.min(1)

    # --- category agreement: P(same leaf) and P(same level-1 category)
    pq, pi = ctx["cat_q"].astype(np.float32), ctx["cat_item"][rows].astype(np.float32)   # [n, L], [n, C, L]
    X[:, :, f["cat_leaf_match"]] = np.einsum("nl,ncl->nc", pq, pi)
    l1 = ctx["l1_of_leaf"]                                              # [L, n_l1] one-hot
    X[:, :, f["cat_l1_match"]] = np.einsum("nk,nck->nc", pq @ l1, pi @ l1)

    # --- ranks from the first stages, lexical aspects, document properties
    for a, q in enumerate(instances):
        rb, rd = ctx["bm25_rank"][q["query_id"]], ctx["dense_rank"][q["query_id"]]
        text_lower = joined[a].lower()
        words = content_words(text_lower)
        for c, iid in enumerate(cand_ids[a]):
            r = rows[a, c]
            X[a, c, f["inv_rank_hybrid"]] = 1.0 / (c + 1)
            X[a, c, f["log_rank_bm25"]] = np.log1p(rb.get(iid, 300))
            X[a, c, f["log_rank_dense"]] = np.log1p(rd.get(iid, 300))
            store = ctx["item_store"][r]
            X[a, c, f["store_in_reviews"]] = float(len(store) > 2 and store in text_lower)
            tw = ctx["item_title_words"][r]
            X[a, c, f["title_overlap"]] = len(tw & words) / len(tw) if tw else 0.0
            X[a, c, f["item_log_len"]] = ctx["item_log_len"][r]
            X[a, c, f["desc_empty"]] = ctx["item_desc_empty"][r]
    X[:, :, f["bm25_gap_to_best"]] = X[:, :, f["bm25_joined"]] - X[:, :, f["bm25_joined"]].max(1, keepdims=True)
    X[:, :, f["dense_gap_to_best"]] = X[:, :, f["dense_cos"]] - X[:, :, f["dense_cos"]].max(1, keepdims=True)

    labels = None
    if "item_id" in instances[0]:
        labels = np.array([[float(i == q["item_id"]) for i in c] for q, c in zip(instances, cand_ids)], dtype=np.float32)
    return X, labels


REV_SPREAD_FEATURES = [f"{s}_rev_{k}" for s in ("bm25", "dense")
                       for k in ("low2", "median", "top2", "top10_count", "top1_count", "mean_logrank")]


def spread(S):
    """Per-review scores S [n, 5 reviews, C candidates] -> [n, C, 6]: mean of the 2 lowest / median / mean of the 2 highest
    review scores, in how many reviews the candidate is in that review's top-10 / top-1, mean log rank over the reviews."""
    srt = np.sort(S, axis=1)
    rank = np.argsort(np.argsort(-S, axis=2), axis=2) + 1
    return np.stack([srt[:, :2].mean(1), srt[:, 2], srt[:, 3:].mean(1),
                     (rank <= 10).sum(1), (rank == 1).sum(1), np.log1p(rank).mean(1)], axis=-1).astype(np.float32)


def review_spread_features(instances, cand_ids, ctx, review_texts_fn, chunk=250):
    """12 review-spread features [n, C, 12] (REV_SPREAD_FEATURES) for the notebook-04 experiment.
    ctx needs item_index, bm25 (BM25Scorer), item_emb and rev_emb aligned with `instances`."""
    out = []
    for s in tqdm(range(0, len(instances), chunk), desc="review spread", leave=False):
        inst = instances[s:s + chunk]
        rows = np.array([[ctx["item_index"][i] for i in c] for c in cand_ids[s:s + chunk]])
        flat = [t for q in inst for t in review_texts_fn(q)]
        b = ctx["bm25"].pair_scores(flat, np.repeat(rows, 5, axis=0)).reshape(len(inst), 5, -1)
        d = np.einsum("nrh,nch->nrc", np.asarray(ctx["rev_emb"][s:s + chunk], dtype=np.float32), ctx["item_emb"][rows])
        out.append(np.concatenate([spread(b), spread(d)], axis=-1))
    return np.concatenate(out)


class Ranker(nn.Module):
    """Scores one (query, candidate) feature vector. hidden=0 -> linear model."""

    def __init__(self, n_features, hidden=64):
        super().__init__()
        self.net = (nn.Linear(n_features, 1) if hidden == 0 else
                    nn.Sequential(nn.Linear(n_features, hidden), nn.ReLU(), nn.Dropout(0.1),
                                  nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, 1)))

    def forward(self, x):                      # x: [..., F] -> [...]
        return self.net(x).squeeze(-1)


def ltr_loss(scores, labels, kind):
    """Lecture 10 pp.16-23.
    point: each candidate is a binary classification (relevant or not)          -> BCE
    pair : the gold item must score higher than every wrong candidate (RankNet) -> log(1+exp(s_neg - s_pos))
    list : softmax over the whole candidate list, gold should get the mass       -> cross-entropy"""
    if kind == "point":
        pos_w = torch.tensor(float(scores.shape[1] - 1), device=scores.device)
        return F.binary_cross_entropy_with_logits(scores, labels, pos_weight=pos_w)
    gold = labels.argmax(1)
    s_pos = scores.gather(1, gold[:, None])
    if kind == "pair":
        neg = labels == 0
        return (F.softplus(scores - s_pos) * neg).sum() / neg.sum()
    if kind == "list":
        return F.cross_entropy(scores, gold)
    raise ValueError(kind)


def recall_from_scores(scores, labels, k=10):
    """Fraction of queries whose gold item is in the top-k by score (labels [n, C])."""
    top = np.argsort(-scores, axis=1)[:, :k]
    return float(np.take_along_axis(labels, top, axis=1).max(1).mean())


def train_ranker(X, y, kind="list", hidden=64, epochs=40, lr=1e-3, batch=128, val_frac=0.1, patience=5,
                 feature_idx=None, seed=42, verbose=False):
    """Train a Ranker on queries whose gold is among the candidates; early stopping on a validation split
    (best state kept with deepcopy, as in your P1d/P2c loops). Returns (model, stats)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    feature_idx = list(range(X.shape[2])) if feature_idx is None else list(feature_idx)
    keep = y.max(1) > 0                                            # gold reachable
    Xk, yk = X[keep][:, :, feature_idx], y[keep]
    mean = Xk.reshape(-1, Xk.shape[2]).mean(0)
    std = Xk.reshape(-1, Xk.shape[2]).std(0) + 1e-6
    Xk = (Xk - mean) / std
    idx = rng.permutation(len(Xk))
    n_val = int(len(idx) * val_frac)
    val, trn = idx[:n_val], idx[n_val:]
    Xt, yt = torch.from_numpy(Xk), torch.from_numpy(yk)
    model = Ranker(len(feature_idx), hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    best, best_state, bad, hist = -1.0, None, 0, []
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(trn)
        for s in range(0, len(perm), batch):
            b = perm[s:s + batch]
            loss = ltr_loss(model(Xt[b]), yt[b], kind)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            r10 = recall_from_scores(model(Xt[val]).numpy(), yk[val])
        hist.append(r10)
        if verbose:
            print(f"epoch {ep + 1:2d} | val R@10 {r10:.4f}")
        if r10 > best:
            best, best_state, bad = r10, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, {"mean": mean, "std": std, "feature_idx": feature_idx, "val_r10": best, "history": hist}


@torch.no_grad()
def score_candidates(model, stats, X):
    Xs = (X[:, :, stats["feature_idx"]] - stats["mean"]) / stats["std"]
    return model(torch.from_numpy(Xs.astype(np.float32))).numpy()


def rerank(cand_ids, scores, k=None):
    """Reorder each candidate list by score (descending)."""
    order = np.argsort(-scores, axis=1)
    out = [[c[j] for j in o] for c, o in zip(cand_ids, order)]
    return [o[:k] for o in out] if k else out


def standardize_scores(scores):
    """Standardize candidate scores within each query."""
    scores = np.asarray(scores, dtype=np.float32)
    return (scores - scores.mean(axis=1, keepdims=True)) / np.maximum(
        scores.std(axis=1, keepdims=True), 1e-6
    )


def competition_rerank(candidate_rows, logits, width=100, strength=1.5):
    """Return candidate positions after damping claims shared across queries.

    The strongest candidates compete through their alternatives. A small
    unmatched weight allows queries to abstain in this competition.
    """
    order = np.argsort(-logits, axis=1, kind="stable")
    top = order[:, :width]
    items = np.take_along_axis(candidate_rows, top, axis=1)
    logits = np.take_along_axis(logits, top, axis=1)
    weights = np.exp(np.maximum(logits - logits[:, :1], -30.0))
    messages = np.ones_like(weights)
    flat_items = items.ravel()
    for _ in range(14):
        weighted = weights * messages
        alternatives = np.maximum(weighted.sum(axis=1, keepdims=True) - weighted, 0)
        claims = weights / (alternatives + 0.035)
        demand = np.bincount(flat_items, weights=claims.ravel()).astype(np.float32)
        other_claims = np.maximum(demand[items] - claims, 0)
        messages = 0.5 * messages + 0.5 / (1 + other_claims)
    adjusted = logits + strength * np.log(np.maximum(messages, 1e-8))
    reordered = np.argsort(-adjusted, axis=1, kind="stable")
    return np.concatenate((np.take_along_axis(top, reordered, axis=1), order[:, width:]), axis=1)


def scores_from_reranked_top(candidate_lists, base_scores, reranked_lists, topk=20):
    """Preserve the base score distribution while applying a saved top-k order."""
    scores = base_scores.copy()
    descending = np.sort(base_scores, axis=1)[:, -topk:][:, ::-1]
    for i, (candidates, ranked) in enumerate(zip(candidate_lists, reranked_lists)):
        positions = {item: j for j, item in enumerate(candidates)}
        top_positions = [positions[item] for item in ranked[:topk]]
        scores[i, top_positions] = descending[i]
    return scores
