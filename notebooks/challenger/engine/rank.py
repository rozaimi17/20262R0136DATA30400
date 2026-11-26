"""Fit a supervised listwise reranker and calibrate competition between queries.
"""
import csv
import json
import pickle
import random
import numpy as np
import torch
from torch import nn
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from encoder import seed,split
from prepare import CACHE, OUT

FEATURES=[0,1,6,7,8,9,10,11,12,13,14,17,20]
REVERSE=[8,9,12,14]


class Data:
    def __init__(self,tag):
        pack=np.load(CACHE/f'{tag}_candidates.npz')
        self.items=pack['items']
        self.rows=pack['rows']
        self.base={k:pack[k] for k in ('bm25','dense')}
        self.x=np.load(CACHE/f'{tag}_features.npy',mmap_mode='r')
        self.extra=[np.load(CACHE/f'{tag}_{name}.npy',mmap_mode='r') for name in ('facets','anchors','evidence','alignment','pseudo')]
        self.variant=5
        self.reverse=[]
        # Compare each item's strongest claim across queries, independently of gold.
        for j in REVERSE:
            a=self.x[:,:,j].copy()
            a-=a.max(1,keepdims=True)
            if j==8:
                a/=np.maximum(5,self.x[:,:,j].max(1,keepdims=True))
            best=np.full(50000,-1e6,'f')
            np.maximum.at(best,self.items.ravel(),a.ravel())
            self.reverse.append((a-best[self.items]))
    def get(self,idx):
        x=self.x[idx].copy()
        parts=[np.log1p(np.maximum(x[:,:,:9],0)),x[:,:,9:15],
               np.log1p(x[:,:,15:18]),x[:,:,18:]]
        for j in FEATURES:
            f=x[:,:,j]
            std=np.maximum(f.std(1,keepdims=True),0.001)
            parts.append(((f-f.mean(1,keepdims=True))/std)[:,:,None])
        parts.extend(a[idx,:,None] for a in self.reverse)
        for extra in self.extra[:self.variant]:
            block=extra[idx]
            parts.extend([block,(block-block.mean(1,keepdims=True))/np.maximum(block.std(1,keepdims=True),.005)])
        return np.concatenate(parts,axis=-1)


class Ranking(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(d,64),nn.LayerNorm(64),nn.GELU(),nn.Dropout(.10),
                               nn.Linear(64,32),nn.GELU(),nn.Linear(32,1))
    def forward(self,x):
        return self.net(x).squeeze(-1)


def fit_model(data,train,gold):
    seed()
    y=data.items[train]==gold[data.rows[train],None]
    hit=y.any(1)
    train=train[hit]
    y=y[hit]
    dims=data.get(train[:1]).shape[1:]
    x=np.empty((len(train),*dims),dtype='f')
    total=np.zeros(dims[1],dtype=np.float64)
    squares=np.zeros_like(total)
    for start in range(0,len(train),96):
        pos=slice(start,start+96)
        block=data.get(train[pos])
        x[pos]=block
        total+=block.sum(axis=(0,1),dtype=np.float64)
        squares+=np.square(block).sum(axis=(0,1),dtype=np.float64)
    count=len(x)*dims[0]
    mean=(total/count).astype('f')
    std=np.sqrt(np.maximum(squares/count-(total/count)**2,.0001)).astype('f')
    # Downsample easy negatives for the tree ensemble. All candidates enter listwise training.
    rng=np.random.default_rng(42)
    mask=y | (rng.random(y.shape)<.20)
    with threadpool_limits(4):
        tree=HistGradientBoostingClassifier(learning_rate=.065,max_iter=160,max_leaf_nodes=15,
                      min_samples_leaf=35,l2_regularization=3,early_stopping=False, random_state=42)
        tree.fit(x[mask],y[mask])
    x-=mean
    x/=std
    np.clip(x,-12,12,out=x)
    x=torch.from_numpy(x)
    target=torch.from_numpy(y.argmax(1))
    net=Ranking(x.shape[-1]);opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.01)
    for epoch in range(21):
        for batch in torch.randperm(len(x)).split(80):
            logits=net(x[batch])
            loss=nn.functional.cross_entropy(logits,target[batch])
            opt.zero_grad();loss.backward();opt.step()
        if epoch==13:
            opt.param_groups[0]['lr']*=.35
    return net.eval(),tree,mean,std


def predict(data,model):
    net,tree,mean,std=model
    pred=np.empty(data.items.shape,'f')
    with torch.no_grad(),threadpool_limits(4):
        for start in range(0,len(pred),160):
            pos=slice(start,start+160)
            x=data.get(pos)
            a=net(torch.from_numpy(np.clip((x-mean)/std,-12,12))).numpy()
            b=tree.decision_function(x.reshape(-1,x.shape[-1])).reshape(a.shape)
            pred[pos]=.65*a+.35*b
    return pred


def competition(scores,items,strength,temperature=1):
    """Damped sum-product messages for a partial one-to-one bipartite matching."""
    if strength==0:
        return scores
    w=np.exp(np.maximum(-30,(scores-scores.max(1,keepdims=True))/temperature)).astype('f')
    msg=np.ones_like(w)
    for _ in range(14):
        weighted=w*msg
        alternatives=np.maximum(weighted.sum(1,keepdims=True)-weighted,0)+.035
        claims=w/alternatives
        demand=np.bincount(items.ravel(),weights=claims.ravel(),minlength=50000).astype('f')
        next_msg=1/(1+np.maximum(demand[items]-claims,0))
        msg=.5*msg+.5*next_msg
    return scores+strength*temperature*np.log(np.maximum(msg,1e-8))


def ranked(scores,items,k=10):
    ix=np.argsort(-scores,axis=1,kind='stable')[:,:k]
    return np.take_along_axis(items,ix,axis=1)


def stats(items,gold):
    hit=items==gold[:,None]
    return {'queries':len(items),'hits':int(hit.any(1).sum()),'recall@10':float(hit.any(1).mean()),
            'recall@1':float(hit[:,0].mean())}


def write_predictions(name,rows,items):
    ids=np.load(CACHE/'ids.npz')
    queries,products=ids['queries'][rows],ids['products']
    with (OUT/name).open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['query_id']+[f'item_id_{i+1}' for i in range(10)])
        for q,p in zip(queries,items):
            assert len(p)==len(set(p))==10
            w.writerow([q,*products[p]])


def run(tag):
    seed()
    data=Data(tag)
    gold=np.load(CACHE/'ids.npz')['gold']
    if tag=='development':
        _,cal,dev=split()
        train=np.flatnonzero(np.isin(data.rows,cal))
        rng=np.random.default_rng(42);rng.shuffle(train)
        tune,rank_train=train[:1000],train[1000:]
        choices={}
        best_score=-1
        for variant in (3,4,5):
            data.variant=variant
            model=fit_model(data,rank_train,gold)
            raw=predict(data,model)
            for value in (0,.5,1.,1.5,2.0):
                corrected=competition(raw,data.items,value)
                score=stats(ranked(corrected[tune],data.items[tune]),gold[data.rows[tune]])['recall@10']
                choices[f'feature_groups={variant}, competition={value}']=score
                if score>best_score:
                    best_score=score
                    strength=value
                    selected=variant
        data.variant=selected
        print('calibration holdout',choices,flush=True)
        model=fit_model(data,train,gold)
        with (CACHE/'ranker.pkl').open('wb') as f:
            net,tree,mean,std=model
            pickle.dump((net.state_dict(),tree,mean,std,strength,selected),f)
    else:
        with (CACHE/'ranker.pkl').open('rb') as f:
            state,tree,mean,std,strength,data.variant=pickle.load(f)
            net=Ranking(len(mean));net.load_state_dict(state)
            model=(net.eval(),tree,mean,std)
    raw=predict(data,model)
    constrained=competition(raw,data.items,strength)
    final=ranked(constrained,data.items)
    np.save(CACHE/f'{tag}_logits.npy',raw)
    np.save(CACHE/f'{tag}_matched.npy',constrained)
    if tag=='development':
        idx=np.flatnonzero(np.isin(data.rows,dev))
        truth=gold[data.rows[idx]]
        report={k:stats(v[idx],truth) for k,v in data.base.items()}
        report['hybrid']=stats(ranked(data.x[idx,:,14],data.items[idx]),truth)
        report['listwise + trees']=stats(ranked(raw[idx],data.items[idx]),truth)
        report['final']=stats(final[idx],truth)
        report['candidate_coverage@128']=float((data.items[idx]==truth[:,None]).any(1).mean())
        print(report,flush=True)
        (OUT/'validation.json').write_text(json.dumps({'development':report,'calibration':choices,'strength':strength,'feature_groups':selected},indent=2))
        write_predictions('validation_predictions.csv',data.rows[idx],final[idx])
    else:
        for name,items in data.base.items():
            write_predictions(name+'.csv',data.rows,items)
        write_predictions('learning_to_rank.csv',data.rows,ranked(raw,data.items))
        write_predictions('2024320312_final.csv',data.rows,final)

if __name__=='__main__':
    import sys
    run(sys.argv[1])
