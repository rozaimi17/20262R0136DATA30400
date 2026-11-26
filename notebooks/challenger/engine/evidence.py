"""Directional field coverage and rare shared terms for candidate-level ranking.
"""
import sys
import numpy as np
from scipy import sparse
from encoder import combine_reviews
from prepare import CACHE,load


def field_features(q,field,rows,items,idf):
    # The weights of repeated field terms saturate before computing coverage.
    field=field.tocsr(copy=True)
    field.data=(1+np.log(field.data))*idf[field.indices]
    field_sum=np.asarray(field.sum(1)).ravel().clip(1)
    query=q.tocsr(copy=True)
    query.data=(1+np.log(query.data))*idf[query.indices]
    qsum=np.asarray(query.sum(1)).ravel().clip(1)
    qbool=q.copy()
    qbool.data[:]=1
    fbool=field.copy()
    fbool.data[:]=1
    result=np.empty((*items.shape,4),'f')
    for s in range(0,len(rows),48):
        ix=slice(s,s+48)
        c=items[ix].ravel()
        r=np.repeat(rows[ix],items.shape[1])
        shared=qbool[r].multiply(field[c]).tocsr()
        cov=np.asarray(shared.sum(1)).ravel()/field_sum[c]
        matched=np.asarray(shared.max(axis=1).toarray()).ravel()
        count=np.diff(shared.indptr)
        reverse=np.asarray(query[r].multiply(fbool[c]).sum(1)).ravel()/qsum[r]
        result[ix]=np.stack([cov,matched,np.log1p(count),reverse],axis=-1).reshape(*items[ix].shape,4)
    return result


def run(tag):
    pack=np.load(CACHE/f'{tag}_candidates.npz')
    rows,items=pack['rows'],pack['items']
    out=np.lib.format.open_memmap(CACHE/f'{tag}_evidence.npy',mode='w+',dtype='f',shape=(*items.shape,16))
    j=0
    for suffix,names in [('',('title','store','body')),('_bi',('title',))]:
        q=combine_reviews(load('reviews'+suffix))
        doc=(load('title'+suffix)+load('features'+suffix)+load('description'+suffix)+load('store'+suffix)).tocsr()
        df=np.bincount(doc.indices,minlength=doc.shape[1])
        idf=np.log1p((doc.shape[0]-.5-df+1)/(df+.5)).astype('f')
        del doc
        for name in names:
            field=load(name+suffix) if name!='body' else load('description')+load('features')
            out[:,:,j:j+4]=field_features(q,field,rows,items,idf)
            j+=4
            print(tag,name,suffix,flush=True)
    out.flush()

if __name__=='__main__':
    run(sys.argv[1])
