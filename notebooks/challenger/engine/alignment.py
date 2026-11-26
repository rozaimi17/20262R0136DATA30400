"""Learn word-level alignment from positive pairs and retrieved hard negatives.
"""
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from encoder import seed,split,training_matrices
from facets import compact
from prepare import CACHE


class Alignment(nn.Module):
    def __init__(self,init):
        super().__init__()
        self.word=nn.Embedding.from_pretrained(torch.from_numpy(init),freeze=False,padding_idx=0,sparse=True)
        self.proj=nn.ModuleList(nn.Linear(init.shape[1],40,bias=False) for _ in range(2))
        self.gate=nn.ModuleList(nn.Linear(40,1) for _ in range(2))
        self.linear=nn.Linear(8,1)
        with torch.no_grad():
            self.proj[1].weight.copy_(self.proj[0].weight)
            self.linear.weight.fill_(.25)
    def encode(self,ids,weights,side,drop=0):
        x=F.normalize(self.proj[side](self.word(ids)),dim=-1)
        w=weights*(.4+torch.sigmoid(self.gate[side](x)).squeeze(-1))
        if drop:
            keep=(torch.rand_like(w)>drop)
            keep[:,0]=True
            w=w*keep
        return x,w
    def compare(self,q,qw,d,dw):
        # Broadcast one review vector set across its candidate products.
        cos=q[:,None]@d.transpose(-1,-2)
        qa=cos.masked_fill(dw[:,:,None,:]<=0,-1).amax(-1)
        da=cos.masked_fill(qw[:,None,:,None]<=0,-1).amax(-2)
        a=F.normalize(qw,p=1,dim=-1)[:,None]
        b=F.normalize(dw,p=1,dim=-1)
        stats=[(qa*a).sum(-1),(da*b).sum(-1)]
        for center in (.35,.65,.88):
            stats.extend([(torch.sigmoid((qa-center)*12)*a).sum(-1),
                          (torch.sigmoid((da-center)*12)*b).sum(-1)])
        f=torch.stack(stats,dim=-1)
        return self.linear(f).squeeze(-1)*14,f


def inputs():
    group,meta,reviews,short,body=training_matrices()
    q=compact(group,40)
    # Reserve title/store slots even for long descriptions.
    fields=[compact(short,16),compact(body,28)]
    d=tuple(torch.cat([v[j] for v in fields],dim=1) for j in range(2))
    return q,d


def mine(tag,fit,gold):
    q=np.load(CACHE/f'{tag}_q_6.npy',mmap_mode='r')
    i=np.load(CACHE/f'{tag}_i_6.npy',mmap_mode='r')
    pool=np.empty((len(fit),64),np.int32)
    for s in range(0,len(fit),96):
        ix=fit[s:s+96]
        sim=q[ix]@i.T
        sim[np.arange(len(ix)),gold[ix]]=-2
        top=np.argpartition(sim,-64,axis=1)[:,-64:]
        pool[s:s+96]=np.take_along_axis(top,np.argsort(-np.take_along_axis(sim,top,axis=1),axis=1),axis=1)
    return pool


def run(tag):
    seed();rng=np.random.default_rng(71)
    fit,cal,dev=split()
    if tag=='final':fit=np.concatenate([fit,cal,dev])
    gold=np.load(CACHE/'ids.npz')['gold']
    pool=mine(tag,fit,gold)
    q,d=inputs()
    init=np.pad(np.load(CACHE/'lsa.npy')[:,:96].copy(),((1,0),(0,0)))
    net=Alignment(init)
    emb=torch.optim.SparseAdam(net.word.parameters(),lr=.0025)
    opt=torch.optim.AdamW([*net.proj.parameters(),*net.gate.parameters(),*net.linear.parameters()],lr=.001)
    for epoch in range(7):
        perm=rng.permutation(len(fit))
        losses=[]
        for s in range(0,len(fit),48):
            ix=perm[s:s+48];r=fit[ix]
            n=len(ix)
            # Positive, two very close confusers, four broad hard negatives, one random negative.
            inds=np.column_stack([rng.integers(0,12,(n,2)),rng.integers(12,64,(n,4))])
            negatives=np.take_along_axis(pool[ix],inds,axis=1)
            random_neg=(gold[r]+rng.integers(1,len(d[0]),n))%len(d[0])
            candidates=np.column_stack([gold[r],negatives,random_neg])
            u,uw=net.encode(q[0][r],q[1][r],0,.12)
            v,vw=net.encode(d[0][candidates.ravel()],d[1][candidates.ravel()],1,.12)
            logits,_=net.compare(u,uw,v.reshape(n,8,v.shape[1],-1),vw.reshape(n,8,-1))
            loss=F.cross_entropy(logits,torch.zeros(n,dtype=torch.long))
            opt.zero_grad();emb.zero_grad();loss.backward();opt.step();emb.step()
            losses.append(loss.item())
        print(tag,'alignment epoch',epoch+1,'loss',round(float(np.mean(losses)),3),flush=True)
    pack=np.load(CACHE/f'{tag}_candidates.npz')
    rows,items=pack['rows'],pack['items']
    with torch.no_grad():
        enc=[]
        for side,pair in enumerate((q,d)):
            vec=[];w=[]
            for s in range(0,len(pair[0]),256):
                v,a=net.encode(pair[0][s:s+256],pair[1][s:s+256],side)
                vec.append(v);w.append(a)
            enc.append((torch.cat(vec),torch.cat(w)))
        (u,uw),(v,vw)=enc
        output=np.lib.format.open_memmap(CACHE/f'{tag}_alignment.npy',mode='w+',dtype='f',shape=(*items.shape,9))
        for s in range(0,len(rows),8):
            ix=slice(s,s+8);r=rows[ix];it=items[ix]
            score,f=net.compare(u[r],uw[r],v[it],vw[it])
            output[ix]=torch.cat([score[:,:,None],f],dim=-1).numpy()
        output.flush()

if __name__=='__main__':
    run(sys.argv[1])
