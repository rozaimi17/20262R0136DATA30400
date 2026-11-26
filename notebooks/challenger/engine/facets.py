"""Multi-vector matching trained on provided review groups and catalog fields.
"""
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from encoder import seed, split, training_matrices, batches
from prepare import CACHE


def compact(matrix, width):
    """Retain the most distinctive weighted words, using zero as padding."""
    ids=np.zeros((matrix.shape[0],width),np.int32)
    vals=np.zeros_like(ids,dtype='f')
    for i in range(matrix.shape[0]):
        a,b=matrix.indptr[i:i+2]
        row=matrix.data[a:b]
        ix=np.argpartition(row,-width)[-width:] if len(row)>width else np.arange(len(row))
        n=len(ix)
        ids[i,:n]=matrix.indices[a:b][ix]+1
        vals[i,:n]=row[ix]
    return torch.from_numpy(ids),torch.from_numpy(vals)


class Facets(nn.Module):
    def __init__(self,initial,dim=64,heads=5):
        super().__init__()
        self.emb=nn.Embedding.from_pretrained(torch.from_numpy(initial),freeze=False,padding_idx=0,sparse=True)
        self.proj=nn.ModuleList([nn.Linear(initial.shape[1],dim) for _ in range(2)])
        self.att=nn.ModuleList([nn.Linear(dim,heads) for _ in range(2)])
    def forward(self,words,weights,side,drop=0):
        x=self.emb(words)
        x=torch.tanh(self.proj[side](x))
        a=self.att[side](x)*6.0+torch.log(weights.clamp_min(1e-8)).unsqueeze(-1)
        if drop:
            a=a.masked_fill((torch.rand_like(weights)<drop).unsqueeze(-1),-25)
        pooled=a.softmax(dim=1).transpose(1,2)@x
        return F.normalize(pooled,dim=-1)


def paired(q,i):
    sim=q@i.transpose(-1,-2)
    return torch.stack((sim.max(-1).values.mean(-1),sim.max(-2).values.mean(-1),
                        sim.mean((-1,-2)),sim.amax((-1,-2))),dim=-1)


def train(tag):
    seed()
    rng=np.random.default_rng(51)
    fit,cal,dev=split()
    if tag=='final':
        fit=np.concatenate([fit,cal,dev])
    pack=np.load(CACHE/'ids.npz')
    gold,labels=pack['gold'],pack['categories']
    matrices=training_matrices()
    group,meta,review,title,body=[compact(x,k) for x,k in zip(matrices,(56,64,32,24,48))]
    del matrices
    initial=np.load(CACHE/'lsa.npy')[:,:128].copy()
    initial=np.pad(initial,((1,0),(0,0)))
    net=Facets(initial)
    emb_opt=torch.optim.SparseAdam(net.emb.parameters(),lr=.004)
    opt=torch.optim.AdamW([*net.proj.parameters(),*net.att.parameters()],lr=.0015)
    def step(left,right,ls,rs,drop):
        q=net(*left,ls,drop)
        i=net(*right,rs,drop)
        scores=(q[:,None]@i[None].transpose(-1,-2))
        sims=(scores.max(-1).values.mean(-1)+scores.max(-2).values.mean(-1))*.5
        target=torch.arange(len(q))
        loss=(F.cross_entropy(26*sims,target)+F.cross_entropy(26*sims.T,target))*.5
        # Encourage complementary attention heads inside each text.
        spread=(q@q.transpose(1,2)).mean()+(i@i.transpose(1,2)).mean()
        loss=loss+.12*spread
        opt.zero_grad();emb_opt.zero_grad();loss.backward();opt.step();emb_opt.step()
    def select(pair,rows):
        return pair[0][rows],pair[1][rows]
    for epoch in range(10):
        for ix in batches(rng,fit,labels,epoch,batch_size=96):
            if len(ix)<2:continue
            q=rng.choice(len(group[0]),len(ix),replace=False)
            d=rng.choice(len(meta[0]),len(ix),replace=False)
            j=rng.integers(5,size=len(ix))
            if epoch%2==0:
                step(select(review,5*q+j),select(review,5*q+(j+rng.integers(1,5,size=len(q)))%5),0,0,.15)
            else:
                step(select(title,d),select(body,d),1,1,.15)
            step(select(group,ix),select(meta,gold[ix]),0,1,.22)
        print(tag,'facets epoch',epoch+1,flush=True)
    with torch.no_grad():
        for name,pair,side in [('fq',group,0),('fi',meta,1),('ft',title,1)]:
            vec=torch.cat([net(*select(pair,slice(s,s+256)),side) for s in range(0,len(pair[0]),256)])
            np.save(CACHE/f'{tag}_{name}.npy',vec.numpy())


def score(tag):
    seed()
    pack=np.load(CACHE/f'{tag}_candidates.npz')
    rows,items=pack['rows'],pack['items']
    query,item,title=[torch.from_numpy(np.load(CACHE/f'{tag}_{n}.npy')) for n in ('fq','fi','ft')]
    out=np.lib.format.open_memmap(CACHE/f'{tag}_facets.npy',mode='w+',dtype='f',shape=(*items.shape,8))
    with torch.no_grad():
        for s in range(0,len(rows),64):
            ix=slice(s,s+64)
            q=query[rows[ix],None]
            out[ix]=torch.cat([paired(q,item[items[ix]]),paired(q,title[items[ix]])],dim=-1).numpy()
    out.flush()

if __name__=='__main__':
    (train if sys.argv[1]=='train' else score)(sys.argv[2])
