"""Retrieve candidates with fielded BM25 and contrastive dense vectors.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize
from encoder import split, combine_reviews
from prepare import CACHE, OUT, load

# Full catalog (fair pool): every query searches all 50,000 products. False = original challenger, which removes
# all labeled training products from the candidates (dev 74.4%, but the same rule scored 0.295 on Kaggle in run 1).
FULL_CATALOG = True


def bm_index(counts, b, k=1.1):
    x=counts.tocsr(copy=True)
    lengths=np.asarray(x.sum(axis=1)).ravel()
    denom=k*(1-b+b*lengths/max(lengths.mean(),1))
    x.data *= (k+1)/(x.data+np.repeat(denom,np.diff(x.indptr)))
    return x


def query_weights(counts,df,n):
    x=counts.tocsr(copy=True)
    idf=np.log1p((n-df+0.5)/(df+0.5)).astype('f')
    x.data=np.log1p(x.data)*idf[x.indices]
    return x


class Lexical:
    def __init__(self,bigram):
        suffix='_bi' if bigram else ''
        title,store,feat,desc=(load(k+suffix) for k in ('title','store','features','description'))
        body=(feat+desc).tocsr()
        doc=(title+store+body).tocsr()
        df=np.bincount(doc.indices,minlength=doc.shape[1])
        reviews=load('reviews'+suffix)
        self.q=query_weights(combine_reviews(reviews),df,doc.shape[0])
        fields = [(title,0.55),(body,0.70),(store,0.30)]
        self.fields=[bm_index(x,b).T.tocsr() for x,b in fields]
        self.ind=None if bigram else query_weights(reviews,df,doc.shape[0])
        self.all=None if bigram else bm_index(doc,0.68).T.tocsr()

    def score(self,rows):
        return [(self.q[rows] @ f).toarray() for f in self.fields]


def getvec(name):
    return np.load(CACHE/(name+'.npy'),mmap_mode='r')


def top(matrix,k):
    return np.argpartition(matrix,-k,axis=1)[:,-k:]


def gather(matrix,idx):
    return np.take_along_axis(matrix,idx,axis=1)


def scale(x):
    return x / np.maximum(x.max(axis=1,keepdims=True),1e-6)


def category_views(fit,labels,gold,q,i):
    _,y=np.unique(labels[fit],return_inverse=True)
    # Ridge regression estimates leaf-category scores in each view.
    target=np.eye(y.max()+1,dtype='f')[y]
    views=[]
    for allx,x in [(q,q[fit]),(i,i[gold[fit]])]:
        mean=x.mean(0)
        train=x-mean
        beta=np.linalg.solve(train.T@train+1.5*np.eye(x.shape[1],dtype='f'),train.T@target)
        logits=(allx-mean)@beta
        # Removing negative category evidence reduces popularity effects.
        views.append(normalize(np.maximum(logits,0),copy=False))
    return views


def retrieve(tag):
    fit,cal,dev=split()
    ids=np.load(CACHE/'ids.npz')
    gold=ids['gold']
    test=np.arange(len(gold),len(ids['queries']))
    if tag=='development':
        rows=np.concatenate([cal,dev,test])
    else:
        fit=np.concatenate([fit,cal,dev])
        rows=test
    lex=Lexical(False)
    big=Lexical(True)
    qi,ii=getvec(tag+'_q_12'),getvec(tag+'_i_12')
    q6,i6=getvec(tag+'_q_6'),getvec(tag+'_i_6')
    individual,title=getvec(tag+'_individual'),getvec(tag+'_title')
    lq,li=getvec('lsa_q'),getvec('lsa_i')
    catq,cati=category_views(fit,ids['categories'],gold,qi,ii)
    ignore=np.zeros(ii.shape[0],bool)
    if not FULL_CATALOG:
        ignore[gold[fit]]=True
    candidates=128
    nfeat=21
    batch=32
    X=np.lib.format.open_memmap(CACHE/f'{tag}_features.npy',mode='w+',dtype='f',shape=(len(rows),candidates,nfeat))
    items=np.zeros((len(rows),candidates),np.int32)
    baselines={k:np.empty((len(rows),10),np.int32) for k in ['bm25','dense']}
    for start in range(0,len(rows),batch):
        pos=slice(start,min(start+batch,len(rows)))
        r=rows[pos]
        mask=np.broadcast_to(ignore,(len(r),len(ignore))).copy()
        if tag=='development' and not FULL_CATALOG:
            mask[np.ix_(np.flatnonzero(~np.isin(r,cal)),gold[cal])]=True
        t,b,s=lex.score(r)
        bt,bb,bs=big.score(r)
        word=2.6*t+b+1.5*s
        phrase=2.5*bt+bb+1.5*bs
        bm=word+0.55*phrase
        dense=qi[r]@ii.T
        early=q6[r]@i6.T
        st=qi[r]@title.T
        ls=lq[r]@li.T
        cs=catq[r]@cati.T
        for key,values in [('bm25',bm),('dense',dense)]:
            values[mask]=-1e5
            ix=top(values,10)
            baselines[key][pos]=gather(ix,np.argsort(-gather(values,ix),axis=1))
        mix=0.54*scale(bm)+0.35*dense+0.18*early+0.12*st+0.08*ls+0.09*cs
        mix[mask]=-1e5
        cand=top(mix,candidates)
        items[pos]=cand
        fs=[gather(m,cand) for m in (t,b,s,bt,bb,bs,word,phrase,bm,dense,early,st,ls,cs,mix)]
        # Individual review evidence rewards support from multiple reviewers.
        lex_ind=[]
        den_ind=[]
        for j in range(5):
            lex_ind.append(gather((lex.ind[5*r+j]@lex.all).toarray(),cand))
            den_ind.append(gather(individual[5*r+j]@ii.T,cand))
        for vals in (lex_ind,den_ind):
            vals=np.sort(np.stack(vals),axis=0)
            fs.extend([vals[0:2].mean(0),vals[2],vals[3:5].mean(0)])
        X[pos]=np.stack(fs,axis=-1)
        if start%3200==0:
            print(tag,'retrieved',start,'/',len(rows),flush=True)
    np.savez(CACHE/f'{tag}_candidates.npz',rows=rows,items=items,**baselines)
    X.flush()

if __name__=='__main__':
    import sys
    retrieve(sys.argv[1])
