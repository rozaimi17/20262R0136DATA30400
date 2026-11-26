"""Cross-fit self-training on confident unlabeled matches from the first retrieval.
"""
import sys
import json
import numpy as np
from encoder import train,split
from prepare import CACHE,OUT


def choose(x,items,rows):
    fusion=x[:,:,14]
    order=np.argsort(-fusion,axis=1)[:,:2]
    score=np.take_along_axis(fusion,order,axis=1)
    best=order[:,0]
    top=items[np.arange(len(rows)),best]
    # Increase confidence for independent lexical and semantic agreement.
    confidence=score[:,0]-score[:,1]
    for j in (8,9):
        s=x[:,:,j]
        confidence+=.04*(best==s.argmax(1))
    seen=set();selected=[]
    for r in np.argsort(-confidence):
        if top[r] not in seen:
            selected.append(r);seen.add(top[r])
        if len(selected)>=int(.30*len(rows)):break
    idx=np.array(selected)
    return rows[idx],top[idx]


def run(tag):
    fit,cal,dev=split()
    if tag=='final':
        fit=np.concatenate([fit,cal,dev])
    gold=np.load(CACHE/'ids.npz')['gold']
    pack=np.load(CACHE/f'{tag}_candidates.npz')
    rows,items=pack['rows'],pack['items']
    x=np.load(CACHE/f'{tag}_features.npy',mmap_mode='r')
    test=np.flatnonzero(rows>=len(gold))
    rng=np.random.default_rng(42)
    folds=np.array_split(rng.permutation(test),2)
    output=np.zeros((*items.shape,2),'f')
    if tag=='development':
        calpos=np.flatnonzero(np.isin(rows,cal))
        qr,pr=choose(x[calpos],items[calpos],rows[calpos])
        print('calibration pseudo-label precision at 30% coverage',np.mean(gold[qr]==pr),flush=True)
    for k,f in enumerate(folds):
        pseudo=choose(x[f],items[f],rows[f])
        run_name=tag+'_pseudo_'+str(k)
        train(run_name,fit,pseudo)
        evalpos=np.setdiff1d(np.arange(len(rows)),f)
        for j,epoch in enumerate((6,12)):
            q=np.load(CACHE/f'{run_name}_q_{epoch}.npy',mmap_mode='r')
            i=np.load(CACHE/f'{run_name}_i_{epoch}.npy',mmap_mode='r')
            for start in range(0,len(evalpos),64):
                pos=evalpos[start:start+64]
                arr=np.einsum('bd,bkd->bk',q[rows[pos]],i[items[pos]])
                output[pos,:,j]+=arr*np.where(rows[pos]<len(gold),.5,1.)[:,None]
    np.save(CACHE/f'{tag}_pseudo.npy',output)

if __name__=='__main__':
    run(sys.argv[1])
