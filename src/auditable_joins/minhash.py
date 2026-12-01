"""MinHash LSH initial join (exactly verified), independent of the audit."""
from collections import defaultdict
import math
import numpy as np
from numba import njit
from .core import qualifies


@njit(cache=True)
def signatures(tokens,offsets,a,b,prime):
    out=np.full((len(offsets)-1,len(a)),prime,dtype=np.int64)
    for i in range(len(offsets)-1):
        for z in range(offsets[i],offsets[i+1]):
            for j in range(len(a)):
                value=(a[j]*tokens[z]+b[j])%prime
                if value<out[i,j]:out[i,j]=value
    return out


@njit(cache=True)
def verify_ids(ids,tokens,offsets,lengths,n,p,q):
    matches=[]
    for code in ids:
        i,j=code//n,code%n
        if qualifies(tokens,offsets,lengths,i,j,p,q):matches.append(code)
    return np.array(matches,dtype=np.int64)


def initial_join(rec,p,q,seed=71,target=.9,rows_per_band=4):
    # Affine modular hashing is a practical approximate MinHash family;
    # its textbook ideal-permutation formula chooses a budget, not a
    # claimed exact inclusion guarantee for this implementation.
    bands=max(1,math.ceil(math.log1p(-target)/math.log1p(-(p/q)**rows_per_band))) if p<q else 1
    prime=np.int64(2147483647)
    rng=np.random.default_rng(seed)
    a=rng.integers(1,prime,size=bands*rows_per_band,dtype=np.int64)
    b=rng.integers(0,prime,size=len(a),dtype=np.int64)
    sig=signatures(rec.tokens,rec.offsets,a,b,prime)
    pieces=[]
    for band in range(bands):
        buckets=defaultdict(list)
        for i,row in enumerate(sig[:,band*rows_per_band:(band+1)*rows_per_band]):
            buckets[tuple(row)].append(i)
        for members in buckets.values():
            if len(members)>1:
                ids=np.array(members,dtype=np.int64)
                aa,bb=np.triu_indices(len(ids),1)
                x,y=ids[aa],ids[bb]
                keep=p*np.maximum(rec.lengths[x],rec.lengths[y])<=q*np.minimum(rec.lengths[x],rec.lengths[y])
                pieces.append(x[keep]*rec.n+y[keep])
    candidates=np.unique(np.concatenate(pieces)) if pieces else np.array([],np.int64)
    output=verify_ids(candidates,rec.tokens,rec.offsets,rec.lengths,rec.n,p,q)
    return output,{'bands':bands,'rows_per_band':rows_per_band,'candidates':len(candidates),'seed':seed,'hash_budget_target':target}
