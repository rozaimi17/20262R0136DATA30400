"""Corpus-only dense retrieval, with contrastive fine-tuning of a shared word encoder.
"""
import random
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
import torch
from torch import nn
from torch.nn import functional as F

from prepare import CACHE, load


def seed():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.set_num_threads(4)


def combine_reviews(matrix):
    groups = np.arange(matrix.shape[0]) // 5
    pool = sparse.csr_matrix((np.ones(len(groups),np.float32),(groups,np.arange(len(groups)))))
    return (pool @ matrix).tocsr()


def weight(x, idf):
    x = x.tocsr(copy=True)
    x.data = np.log1p(x.data) * idf[x.indices]
    return normalize(x, copy=False)


def split():
    gold = np.load(CACHE/'ids.npz')['gold']
    indices = list(range(len(gold)))
    random.Random(42).shuffle(indices)
    return np.asarray(indices[6000:]), np.asarray(indices[2000:6000]), np.asarray(indices[:2000])


def training_matrices():
    title, store, feat, desc, reviews = [load(s) for s in ('title','store','features','description','reviews')]
    group = combine_reviews(reviews)
    meta = (2*title+store+feat+desc).tocsr()
    df = np.bincount(meta.indices, minlength=meta.shape[1]) + np.bincount(group.indices,minlength=meta.shape[1])
    idf = np.log1p((meta.shape[0]+group.shape[0])/(df+1)).astype('f')**0.72
    return [weight(x,idf) for x in (group, meta, reviews, 2*title+store, feat+desc)]


def init_lsa(group,meta):
    path = CACHE/'lsa.npy'
    if path.exists():
        return np.load(path)
    corpus = sparse.vstack([group,meta],format='csr')
    svd = TruncatedSVD(n_components=192,n_iter=6,random_state=42)
    svd.fit(corpus)
    emb = np.ascontiguousarray(svd.components_.T/np.sqrt(svd.singular_values_))
    # Length-normalized term vectors prevent generic high-frequency terms from dominating.
    emb = normalize(emb)
    np.save(path,emb)
    return emb


class Encoder(nn.Module):
    def __init__(self,initial):
        super().__init__()
        self.words = nn.EmbeddingBag.from_pretrained(torch.from_numpy(initial.copy()), freeze=False,mode='sum',sparse=True)
        dim = initial.shape[1]
        self.adapters = nn.ModuleList(nn.Linear(dim, dim,bias=False) for _ in range(2))
        for layer in self.adapters:
            nn.init.eye_(layer.weight)

    def forward(self, matrix, side, dropout=0):
        indices = torch.from_numpy(matrix.indices)
        offsets = torch.from_numpy(matrix.indptr[:-1].copy())
        weights = torch.from_numpy(matrix.data.copy())
        if dropout:
            weights = F.dropout(weights,dropout,training=True)
        pooled = self.words(indices, offsets, per_sample_weights=weights)
        return F.normalize(self.adapters[side](pooled),dim=1)


def encode(net,matrix,side):
    with torch.no_grad():
        return np.concatenate([net(matrix[i:i+384],side).numpy() for i in range(0,matrix.shape[0],384)])


def batches(rng, indices, labels, epoch, batch_size=224):
    shuffled = rng.permutation(indices)
    if epoch % 3 != 0:
        # Adjacent examples share a retail department, adding plausible negatives.
        dept = np.array([s.split(' > ')[0] for s in labels[shuffled]])
        shuffled = shuffled[np.argsort(dept,kind='stable')]
        pieces = [shuffled[i:i+batch_size] for i in range(0,len(shuffled),batch_size)]
        rng.shuffle(pieces)
        return pieces
    return [shuffled[i:i+batch_size] for i in range(0,len(shuffled),batch_size)]


def train(tag, fit, pseudo=None):
    seed()
    group,meta,reviews,short,long = training_matrices()
    emb = init_lsa(group,meta)
    net = Encoder(emb)
    optimizer = torch.optim.SparseAdam(net.words.parameters(),lr=0.006)
    linear_opt = torch.optim.AdamW(net.adapters.parameters(),lr=0.001)
    rng = np.random.default_rng(42)
    ids = np.load(CACHE/'ids.npz')
    gold,labels = ids['gold'],ids['categories']
    if tag == 'development':
        np.save(CACHE/'lsa_q.npy',encode(net,group,0))
        np.save(CACHE/'lsa_i.npy',encode(net,meta,1))
    def step(left,right,ls,rs,dropout):
        left_vec = net(left,ls,dropout)
        right_vec = net(right,rs,dropout)
        logits = (left_vec @ right_vec.T)*26
        targets = torch.arange(len(left_vec))
        loss = (F.cross_entropy(logits,targets)+F.cross_entropy(logits.T,targets))/2
        optimizer.zero_grad()
        linear_opt.zero_grad()
        loss.backward()
        optimizer.step()
        linear_opt.step()
        return loss.item()
    for epoch in range(12):
        losses = []
        time0=time.monotonic()
        for ids_batch in batches(rng,fit,labels,epoch):
            n = len(ids_batch)
            # Sample independent unlabeled rows for the two self-supervised tasks.
            q = rng.choice(group.shape[0], n,replace=False)
            j = rng.integers(5,size=n)
            k = (j+rng.integers(1,5,size=n))%5
            step(reviews[5*q+j],reviews[5*q+k],0,0,0.15)
            d = rng.choice(meta.shape[0],n,replace=False)
            step(short[d],long[d],1,1,0.2)
            if pseudo is not None:
                chosen = rng.choice(len(pseudo[0]),n,replace=False)
                step(group[pseudo[0][chosen]],meta[pseudo[1][chosen]],0,1,0.30)
            qview = group[ids_batch] if epoch%2==0 else (reviews[5*ids_batch+rng.integers(5,size=n)]+reviews[5*ids_batch+rng.integers(5,size=n)]).tocsr()
            losses.append(step(qview,meta[gold[ids_batch]],0,1,0.25))
        print(tag,'epoch',epoch+1,'loss',round(np.mean(losses),3),'sec',round(time.monotonic()-time0,1),flush=True)
        if epoch in (5,11):
            for name,mat,side in [('q',group,0),('i',meta,1)]:
                vec = encode(net,mat,side)
                np.save(CACHE/f'{tag}_{name}_{epoch+1}.npy',vec)
    if True:   # main project: per-review vectors are also needed after pseudo-label training (notebook 05)
        np.save(CACHE/f'{tag}_individual.npy',encode(net,reviews,0))
        np.save(CACHE/f'{tag}_title.npy',encode(net,short,1))

if __name__=='__main__':
    import sys
    tag=sys.argv[1] if len(sys.argv)>1 else 'development'
    fit,cal,dev=split()
    train(tag,fit if tag=='development' else np.concatenate([fit,cal,dev]))
