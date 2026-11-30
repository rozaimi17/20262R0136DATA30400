"""Dense retrieval helpers shared by stages 02, 03 and 05.

Sources: P2a `mean_pooling`, `encode_texts` · P4b dense retriever (Contriever) ·
P4c fine-tuning with in-batch negatives (`MultipleNegativesRankingLoss` = InfoNCE) ·
Lecture 10 (Search 2) pp.5-9, 21-23 · Lecture 11 (Search 3) pp.32-36 (multi-task with category loss).
"""
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "facebook/contriever-msmarco"


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Encoder(nn.Module):
    """BERT-style encoder + mean pooling (P2a `mean_pooling`).
    Optional `n_categories` adds a linear category head for multi-task training (Lecture 11 pp.32-36)."""

    def __init__(self, name_or_path=MODEL_NAME, n_categories=0):
        super().__init__()
        self.bert = AutoModel.from_pretrained(name_or_path)
        hidden = self.bert.config.hidden_size
        self.cat_head = nn.Linear(hidden, n_categories) if n_categories else None

    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        return (out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)          # mean over real tokens


def load_encoder(name_or_path=MODEL_NAME, device=None):
    device = device or get_device()
    tok = AutoTokenizer.from_pretrained(name_or_path)
    model = Encoder(name_or_path).to(device).eval()
    return model, tok


@torch.no_grad()
def encode_texts(model, tok, texts, max_len=128, batch=128, normalize=False, desc="encode"):
    """Encode a list of strings -> float32 array [n, hidden]. Sorted by length for speed."""
    device = next(model.parameters()).device
    model.eval()
    order = np.argsort([len(t) for t in texts])[::-1]
    out = np.zeros((len(texts), model.bert.config.hidden_size), dtype=np.float32)
    for s in tqdm(range(0, len(texts), batch), desc=desc, leave=False):
        idx = order[s:s + batch]
        enc = tok([texts[i] or "[empty]" for i in idx], padding=True, truncation=True,
                  max_length=max_len, return_tensors="pt").to(device)
        emb = model(enc["input_ids"], enc["attention_mask"])
        if normalize:
            emb = F.normalize(emb, dim=-1)
        out[idx] = emb.float().cpu().numpy()
    return out


def encode_instances(model, tok, instances, review_texts_fn, max_len=128, batch=128, normalize=False, desc="reviews"):
    """Encode each of the 5 reviews separately and average them (avoids BERT's 512-token truncation).
    Returns (query_emb [n, h] float32, review_emb [n, 5, h] float16)."""
    flat = [t for q in instances for t in review_texts_fn(q)]
    emb = encode_texts(model, tok, flat, max_len=max_len, batch=batch, normalize=normalize, desc=desc)
    rev = emb.reshape(len(instances), 5, -1)
    q = rev.mean(axis=1)
    if normalize:
        q = q / np.linalg.norm(q, axis=1, keepdims=True).clip(1e-9)
    return q.astype(np.float32), rev.astype(np.float16)


def dense_search(q_emb, item_emb, item_ids, topk=200, mask=None, batch=1024):
    """Top-k items by dot product. mask: bool [n_items] or [n_queries, n_items], True = excluded."""
    item_t = torch.from_numpy(item_emb)
    all_ids, all_sc = [], []
    for s in range(0, len(q_emb), batch):
        sc = torch.from_numpy(q_emb[s:s + batch]) @ item_t.T
        if mask is not None:
            m = torch.from_numpy(mask[s:s + batch] if mask.ndim == 2 else np.broadcast_to(mask, sc.shape).copy())
            sc[m] = -float("inf")
        top = torch.topk(sc, topk, dim=1)
        all_ids.append(item_ids[top.indices.numpy()])
        all_sc.append(top.values.numpy())
    return np.vstack(all_ids), np.vstack(all_sc)


def train_biencoder(model, tok, examples, epochs=1, batch_size=16, lr=2e-5, max_len_q=128, max_len_d=160,
                    max_reviews=3, scale=20.0, cat_weight=0.0, seed=42, log_every=50, grad_ckpt=True, optimizer=None):
    """Fine-tune the bi-encoder with InfoNCE (= P4c `MultipleNegativesRankingLoss`).

    An external optimizer preserves its state and learning rate across calls.

    examples: list of dicts with
        "reviews": list of review strings (1-5; a random subset is used each time = augmentation)
        "pos":     positive product text
        "neg":     hard-negative product text (from BM25), or None
        "cat":     category index (only used when cat_weight > 0 and the model has a category head)
    For each batch the positives AND hard negatives of all instances are candidates;
    the loss is cross-entropy where the right answer is the instance's own positive.
    Memory (laptop GPU): at most `max_reviews` reviews are sampled per query, and gradient
    checkpointing recomputes activations in the backward pass instead of storing them.
    """
    device = next(model.parameters()).device
    if grad_ckpt:
        model.bert.gradient_checkpointing_enable()
    rng = random.Random(seed)
    torch.manual_seed(seed)
    opt = optimizer if optimizer is not None else torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    n_steps = epochs * ((len(examples) + batch_size - 1) // batch_size)
    sched = None
    if optimizer is None:
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (0.1 * n_steps)) * max(0.0, (n_steps - s) / n_steps))
    history, step = [], 0
    model.train()
    for ep in range(epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        pbar = tqdm(range(0, len(order), batch_size), desc=f"epoch {ep + 1}", leave=False)
        for s in pbar:
            batch = [examples[i] for i in order[s:s + batch_size]]
            # --- queries: random subset of 1-5 reviews per instance, each encoded separately, then averaged
            flat, owner = [], []
            for b, ex in enumerate(batch):
                k = rng.randint(1, min(max_reviews, len(ex["reviews"])))
                for t in rng.sample(ex["reviews"], k):
                    flat.append(t); owner.append(b)
            enc_q = tok(flat, padding=True, truncation=True, max_length=max_len_q, return_tensors="pt").to(device)
            rev_emb = model(enc_q["input_ids"], enc_q["attention_mask"])
            owner_t = torch.tensor(owner, device=device)
            q = torch.zeros(len(batch), rev_emb.shape[1], device=device).index_add_(0, owner_t, rev_emb)
            q = q / torch.bincount(owner_t, minlength=len(batch)).unsqueeze(1).float()
            # --- documents: positives first, then hard negatives
            docs = [ex["pos"] for ex in batch] + [ex["neg"] for ex in batch if ex.get("neg")]
            enc_d = tok(docs, padding=True, truncation=True, max_length=max_len_d, return_tensors="pt").to(device)
            d = model(enc_d["input_ids"], enc_d["attention_mask"])
            # --- InfoNCE over cosine similarities (scale 20, as in sentence-transformers MNRL)
            sim = F.normalize(q, dim=-1) @ F.normalize(d, dim=-1).T * scale
            loss = F.cross_entropy(sim, torch.arange(len(batch), device=device))
            # --- optional multi-task category loss on both sides (Lecture 11)
            if cat_weight > 0 and model.cat_head is not None:
                y = torch.tensor([ex["cat"] for ex in batch], device=device)
                loss = loss + cat_weight * 0.5 * (F.cross_entropy(model.cat_head(q), y) +
                                                  F.cross_entropy(model.cat_head(d[:len(batch)]), y))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if sched is not None:
                sched.step()
            step += 1
            history.append(loss.item())
            if step % log_every == 0:
                pbar.set_postfix(loss=f"{np.mean(history[-log_every:]):.3f}")
                if device.type == "mps":
                    torch.mps.empty_cache()
    if grad_ckpt:
        model.bert.gradient_checkpointing_disable()
    model.eval()
    return history
