"""Use labeled product families as a bridge between review and metadata vocabularies.
"""
import sys
import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize
from encoder import seed, split, training_matrices
from prepare import CACHE


def neighbors(lex,vec,anchor):
    """Represent each text by nearby labeled examples in the same domain."""
    k=48
    cols=np.empty((lex.shape[0],k),np.int32)
    vals=np.empty(cols.shape,'f')
    la=lex[anchor].T.tocsr()
    va=vec[anchor].T.copy()
    for s in range(0,len(cols),128):
        ix=slice(s,s+128)
        sim=.60*(lex[ix]@la).toarray()+.40*(vec[ix]@va)
        top=np.argpartition(sim,-k,axis=1)[:,-k:]
        v=np.take_along_axis(sim,top,axis=1)
        cols[ix]=top
        vals[ix]=np.exp(15*(v-v.max(1,keepdims=True)))
    mat=sparse.csr_matrix((vals.ravel(),cols.ravel(),np.arange(0,cols.size+1,k)),shape=(len(cols),len(anchor)))
    return normalize(mat,norm='l1',copy=False)


def unit(x):
    return normalize(x,norm='l2',copy=True)


def generate(tag):
    seed();fit,cal,dev=split()
    if tag=='final':
        fit=np.concatenate([fit,cal,dev])
    ids=np.load(CACHE/'ids.npz')
    gold,labels=ids['gold'],ids['categories'][fit]
    pack=np.load(CACHE/f'{tag}_candidates.npz')
    rows,items=pack['rows'],pack['items']
    group,meta,_,short,_unused=training_matrices()
    del _,_unused
    q,i=[np.load(CACHE/f'{tag}_{n}_12.npy',mmap_mode='r') for n in ('q','i')]
    qn=neighbors(group,q,fit)
    broad=neighbors(meta,i,gold[fit])
    title=neighbors(short,np.load(CACHE/f'{tag}_title.npy',mmap_mode='r'),gold[fit])
    del group,meta,short
    cross_i=unit(qn@i[gold[fit]])
    qi=[unit(m@q[fit]) for m in (broad,title)]
    qnorm=unit(qn);inorm=[unit(m).T.tocsr() for m in (broad,title)]
    category=[]
    for depth in (1,3,9):
        _,cl=np.unique([' > '.join(s.split(' > ')[:depth]) for s in labels],return_inverse=True)
        lab=sparse.csr_matrix((np.ones(len(fit),'f'),(np.arange(len(fit)),cl)))
        category.append((unit(qn@lab).toarray(),unit(broad@lab).toarray()))
    out=np.lib.format.open_memmap(CACHE/f'{tag}_anchors.npy',mode='w+',dtype='f',shape=(*items.shape,8))
    for s in range(0,len(rows),48):
        ix=slice(s,s+48)
        r,c=rows[ix],items[ix]
        def take(m): return np.take_along_axis(m,c,axis=1)
        fs=[take((qnorm[r]@m).toarray()) for m in inorm]
        fs+=[take(cross_i[r]@i.T)]
        fs+=[take(q[r]@x.T) for x in qi]
        fs+=[take(a[r]@b.T) for a,b in category]
        out[ix]=np.stack(fs,axis=-1)
    out.flush()

if __name__=='__main__':
    generate(sys.argv[1])
