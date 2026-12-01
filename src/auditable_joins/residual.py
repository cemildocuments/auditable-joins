"""Native complete prefix and residual frames for verified prefix joins.

The residual removes every pair examined through shared truncated prefixes,
including verified negatives. Positional caps are necessary for a token to be
the first shared token of a qualifying pair. No outcome information is used
to form the residual frame.
"""
import numpy as np
from numba import njit
from auditable_joins.core import Frame, Records


@njit(cache=True)
def _sort_rows(tokens,offsets):
    for i in range(len(offsets)-1):tokens[offsets[i]:offsets[i+1]].sort()


def native_encode(rows):
    """Encode already normalized integer token sets, with numeric tie breaks.

    Input normalization (nonempty records; unique tokens per record) is the
    same preprocessing contract as the prepared set datasets. Frequency
    counting, rank assignment, and each record's rank sort are included here.
    """
    lengths=np.fromiter((len(row) for row in rows),np.int64,count=len(rows))
    offsets=np.r_[0,np.cumsum(lengths)].astype(np.int64)
    raw=np.concatenate([np.asarray(row,np.int64) for row in rows])
    if raw.min()<0 or raw.max()>max(1000000,10*len(raw)):
        values,inverse,counts=np.unique(raw,return_inverse=True,return_counts=True)
        order=np.lexsort((values,counts));rank=np.empty(len(values),np.int32)
        rank[order]=np.arange(len(values),dtype=np.int32)
        tokens=rank[inverse]
    else:
        counts=np.bincount(raw);values=np.flatnonzero(counts)
        order=np.lexsort((values,counts[values]));rank=np.empty(len(counts),np.int32)
        rank[values[order]]=np.arange(len(values),dtype=np.int32)
        tokens=rank[raw]
    _sort_rows(tokens,offsets)
    return Records(tokens,offsets,lengths,len(rows))


@njit(cache=True)
def _postings(tokens, offsets, lengths, prefix, ordered, vocabulary):
    sizes=np.zeros(vocabulary,np.int64)
    for i in range(len(lengths)):
        for j in range(prefix[i]): sizes[tokens[offsets[i]+j]]+=1
    boundaries=np.empty(vocabulary+1,np.int64);boundaries[0]=0
    for t in range(vocabulary):boundaries[t+1]=boundaries[t]+sizes[t]
    cursors=boundaries[:-1].copy()
    posting=np.empty(boundaries[-1],np.int64)
    positions=np.empty(boundaries[-1],np.int64)
    for z in range(len(ordered)):
        i=ordered[z]
        for j in range(prefix[i]):
            t=tokens[offsets[i]+j]; k=cursors[t]
            posting[k]=i; positions[k]=j;cursors[t]+=1
    return boundaries,posting,positions


@njit(cache=True)
def _length_end(posting,lengths,start,end,limit):
    while start<end:
        mid=(start+end)//2
        if lengths[posting[mid]]<=limit:start=mid+1
        else:end=mid
    return start


@njit(cache=True)
def _order_begin(posting,lengths,start,end,record):
    length=lengths[record]
    while start<end:
        mid=(start+end)//2;j=posting[mid]
        if lengths[j]<length or (lengths[j]==length and j<=record):start=mid+1
        else:end=mid
    return start


@njit(cache=True)
def _blocks(boundaries,posting,positions,lengths,p,q,positional):
    capacity=len(posting)
    starts=np.empty(capacity,np.int64); counts=np.empty(capacity,np.int64)
    owners=np.empty(capacity,np.int64); anchors=np.empty(capacity,np.int64)
    n=0
    for t in range(len(boundaries)-1):
        a,b=boundaries[t],boundaries[t+1]
        for j in range(a,b-1):
            i=posting[j]; limit=q*lengths[i]//p
            if positional:limit=min(limit,(q*lengths[i]-(p+q)*positions[j])//p)
            end=_length_end(posting,lengths,j+1,b,limit)
            if end>j+1:
                starts[n]=j+1;counts[n]=end-j-1;owners[n]=t;anchors[n]=i;n+=1
    return starts[:n].copy(),counts[:n].copy(),owners[:n].copy(),anchors[:n].copy()


@njit(cache=True)
def _residual_blocks(boundaries,posting,positions,lengths,short,p,q,positional):
    # Keep the full posting list and a second sorted list of long occurrences.
    m=len(posting); long_bounds=np.empty(len(boundaries),np.int64)
    long_bounds[0]=m
    for t in range(len(boundaries)-1):
        count=0
        for j in range(boundaries[t],boundaries[t+1]):
            if positions[j]>=short[posting[j]]:count+=1
        long_bounds[t+1]=long_bounds[t]+count
    combined=np.empty(long_bounds[-1],np.int64);combined[:m]=posting
    for t in range(len(boundaries)-1):
        cursor=long_bounds[t]
        for j in range(boundaries[t],boundaries[t+1]):
            if positions[j]>=short[posting[j]]:
                combined[cursor]=posting[j];cursor+=1
    starts=np.empty(m,np.int64);counts=np.empty(m,np.int64)
    owners=np.empty(m,np.int64);anchors=np.empty(m,np.int64);n=0
    for t in range(len(boundaries)-1):
        a,b=boundaries[t],boundaries[t+1]
        for j in range(a,b):
            i=posting[j]
            limit=q*lengths[i]//p
            if positional:limit=min(limit,(q*lengths[i]-(p+q)*positions[j])//p)
            if positions[j]<short[i]:
                start=_order_begin(combined,lengths,long_bounds[t],long_bounds[t+1],i)
                end=_length_end(combined,lengths,start,long_bounds[t+1],limit)
            else:
                start=j+1;end=_length_end(combined,lengths,start,b,limit)
            if end>start:
                starts[n]=start;counts[n]=end-start;owners[n]=t;anchors[n]=i;n+=1
    return combined,starts[:n].copy(),counts[:n].copy(),owners[:n].copy(),anchors[:n].copy()


def native_frame(rec,p,q,fraction=1.,positional=True,residual_fraction=None):
    if not (0<p<=q and 0<fraction<=1):raise ValueError('Invalid threshold or prefix fraction')
    if residual_fraction is not None and not 0<residual_fraction<=1:raise ValueError('Invalid residual fraction')
    if residual_fraction is not None and fraction!=1:raise ValueError('Residual certification requires complete full prefixes')
    prefix=rec.lengths-(p*rec.lengths+q-1)//q+1
    prefix=np.maximum(1,np.ceil(prefix*fraction).astype(np.int64))
    ordered=np.lexsort((np.arange(rec.n),rec.lengths)).astype(np.int64)
    bounds,posting,positions=_postings(rec.tokens,rec.offsets,rec.lengths,prefix,
                                      ordered,int(rec.tokens.max())+1)
    if residual_fraction is None:
        starts,counts,owners,anchors=_blocks(bounds,posting,positions,rec.lengths,p,q,positional)
    else:
        short=np.maximum(1,np.ceil(prefix*residual_fraction).astype(np.int64))
        posting,starts,counts,owners,anchors=_residual_blocks(bounds,posting,positions,
                                                            rec.lengths,short,p,q,positional)
    return Frame(rec,prefix,posting,starts,counts,owners,anchors,np.cumsum(counts),p,q)


@njit(cache=True)
def _partition_blocks(boundaries,posting,positions,lengths,short,p,q,positional):
    m=len(posting);combined=np.empty(2*m,np.int64);combined[:m]=posting
    split=np.empty(len(boundaries)-1,np.int64)
    for t in range(len(boundaries)-1):
        a,b=boundaries[t],boundaries[t+1];short_count=0
        for j in range(a,b):
            if positions[j]<short[posting[j]]:short_count+=1
        split[t]=m+a+short_count
        si=m+a;li=split[t]
        for j in range(a,b):
            i=posting[j]
            if positions[j]<short[i]:combined[si]=i;si+=1
            else:combined[li]=i;li+=1
    istarts=np.empty(m,np.int64);icounts=np.empty(m,np.int64)
    iowners=np.empty(m,np.int64);ianchors=np.empty(m,np.int64)
    rstarts=np.empty(m,np.int64);rcounts=np.empty(m,np.int64)
    rowners=np.empty(m,np.int64);ranchors=np.empty(m,np.int64)
    ni=0;nr=0
    for t in range(len(boundaries)-1):
        a,b=boundaries[t],boundaries[t+1]
        for j in range(a,b):
            i=posting[j];limit=q*lengths[i]//p
            if positional:limit=min(limit,(q*lengths[i]-(p+q)*positions[j])//p)
            if positions[j]<short[i]:
                start=_order_begin(combined,lengths,m+a,split[t],i)
                end=_length_end(combined,lengths,start,split[t],limit)
                if end>start:
                    istarts[ni]=start;icounts[ni]=end-start;iowners[ni]=t;ianchors[ni]=i;ni+=1
                start=_order_begin(combined,lengths,split[t],m+b,i)
                end=_length_end(combined,lengths,start,m+b,limit)
            else:
                start=j+1;end=_length_end(combined,lengths,start,b,limit)
            if end>start:
                rstarts[nr]=start;rcounts[nr]=end-start;rowners[nr]=t;ranchors[nr]=i;nr+=1
    return (combined,istarts[:ni].copy(),icounts[:ni].copy(),iowners[:ni].copy(),ianchors[:ni].copy(),
            rstarts[:nr].copy(),rcounts[:nr].copy(),rowners[:nr].copy(),ranchors[:nr].copy())


def native_partition(rec,p,q,fraction=.5,positional=True):
    """Build one prefix index and return disjoint initial/residual frames.

    Slot populations may overlap at different owner tokens; positive labels
    do not overlap. Their distinct-match sets partition the exact join.
    """
    if not (0<p<=q and 0<fraction<=1):raise ValueError('Invalid threshold or prefix fraction')
    prefix=rec.lengths-(p*rec.lengths+q-1)//q+1
    short=np.maximum(1,np.ceil(prefix*fraction).astype(np.int64))
    ordered=np.lexsort((np.arange(rec.n),rec.lengths)).astype(np.int64)
    bounds,posting,positions=_postings(rec.tokens,rec.offsets,rec.lengths,prefix,ordered,int(rec.tokens.max())+1)
    posting,istarts,icounts,iowners,ianchors,rstarts,rcounts,rowners,ranchors=_partition_blocks(
        bounds,posting,positions,rec.lengths,short,p,q,positional)
    initial=Frame(rec,short,posting,istarts,icounts,iowners,ianchors,np.cumsum(icounts),p,q)
    residual=Frame(rec,prefix,posting,rstarts,rcounts,rowners,ranchors,np.cumsum(rcounts),p,q)
    return initial,residual


@njit(cache=True)
def owner_qualifies(tokens,offsets,lengths,prefix,i,j,owner,p,q):
    needed=(p*(lengths[i]+lengths[j])+p+q-1)//(p+q)
    a,b=offsets[i],offsets[j]
    ae,be=a+prefix[i],b+prefix[j]
    while a<ae and b<be:
        if tokens[a]==tokens[b]:
            if tokens[a]!=owner:return False,False
            break
        if tokens[a]<tokens[b]:a+=1
        else:b+=1
    if a==ae or b==be:return False,False
    ae,be=offsets[i+1],offsets[j+1]
    if min(ae-a,be-b)<needed:return False,False
    count=1;a+=1;b+=1
    if count>=needed:return True,True
    while a<ae and b<be:
        if count+min(ae-a,be-b)<needed:return True,False
        if tokens[a]==tokens[b]:
            count+=1
            if count>=needed:return True,True
            a+=1;b+=1
        elif tokens[a]<tokens[b]:a+=1
        else:b+=1
    return True,False


@njit(cache=True)
def _scan(tokens,offsets,lengths,prefix,posting,starts,counts,owners,anchors,p,q,n):
    result=[];verified=0
    for block in range(len(counts)):
        i,owner=anchors[block],owners[block]
        for pos in range(starts[block],starts[block]+counts[block]):
            j=posting[pos]
            owner,match=owner_qualifies(tokens,offsets,lengths,prefix,i,j,owners[block],p,q)
            verified+=owner
            if match:result.append(min(i,j)*n+max(i,j))
    return np.asarray(result,np.int64),verified


def native_join(frame,sort=True):
    r=frame.records
    ids,verified=_scan(r.tokens,r.offsets,r.lengths,frame.prefix,frame.posting,
                       frame.starts,frame.counts,frame.owners,frame.anchors,frame.p,frame.q,r.n)
    return (np.sort(ids) if sort else ids),int(verified)


@njit(cache=True)
def _evaluate(slots,cumulative,starts,owners,anchors,posting,tokens,offsets,lengths,prefix,n,p,q):
    y=np.zeros(len(slots),np.int8);ids=np.full(len(slots),-1,np.int64);verified=0
    for z in range(len(slots)):
        block=np.searchsorted(cumulative,slots[z],side='right')
        before=cumulative[block-1] if block else 0
        i=anchors[block];j=posting[starts[block]+slots[z]-before]
        owner,match=owner_qualifies(tokens,offsets,lengths,prefix,i,j,owners[block],p,q)
        verified+=owner
        if match:y[z]=1;ids[z]=min(i,j)*n+max(i,j)
    return y,ids,verified,len(slots)


def evaluate_residual(frame,slots,initial=None):
    r=frame.records
    return _evaluate(np.asarray(slots,np.int64),frame.cumulative,frame.starts,frame.owners,
                     frame.anchors,frame.posting,r.tokens,r.offsets,r.lengths,frame.prefix,r.n,frame.p,frame.q)


@njit(cache=True)
def _evaluate_missing(slots,cumulative,starts,owners,anchors,posting,tokens,offsets,lengths,prefix,n,p,q,initial):
    y=np.zeros(len(slots),np.int8);ids=np.full(len(slots),-1,np.int64);verified=0
    for z in range(len(slots)):
        block=np.searchsorted(cumulative,slots[z],side='right')
        before=cumulative[block-1] if block else 0
        i=anchors[block];j=posting[starts[block]+slots[z]-before]
        pair=min(i,j)*n+max(i,j)
        at=np.searchsorted(initial,pair)
        if at<len(initial) and initial[at]==pair:continue
        owner,match=owner_qualifies(tokens,offsets,lengths,prefix,i,j,owners[block],p,q)
        verified+=owner
        if match:y[z]=1;ids[z]=pair
    return y,ids,verified,len(slots)


def evaluate_missing(frame,slots,initial):
    """Matched-kernel full-frame ablation with initial-output membership."""
    r=frame.records
    return _evaluate_missing(np.asarray(slots,np.int64),frame.cumulative,frame.starts,frame.owners,
                     frame.anchors,frame.posting,r.tokens,r.offsets,r.lengths,frame.prefix,r.n,frame.p,frame.q,initial)


@njit(cache=True)
def _evaluate_sorted(slots,cumulative,starts,owners,anchors,posting,tokens,offsets,lengths,prefix,n,p,q):
    y=np.zeros(len(slots),np.int8);ids=np.full(len(slots),-1,np.int64);verified=0
    if len(slots)==0:return y,ids,verified,0
    block=np.searchsorted(cumulative,slots[0],side='right')
    for z in range(len(slots)):
        while slots[z]>=cumulative[block]:block+=1
        before=cumulative[block-1] if block else 0
        i=anchors[block];j=posting[starts[block]+slots[z]-before]
        owner,match=owner_qualifies(tokens,offsets,lengths,prefix,i,j,owners[block],p,q)
        verified+=owner
        if match:y[z]=1;ids[z]=min(i,j)*n+max(i,j)
    return y,ids,verified,len(slots)


def evaluate_sorted(frame,slots):
    """Evaluate ascending residual slot identifiers using a moving block pointer."""
    slots=np.asarray(slots,np.int64)
    if len(slots) and (slots[0]<0 or slots[-1]>=frame.size or np.any(slots[1:]<slots[:-1])):
        raise ValueError('Slots must be sorted and within the frame')
    r=frame.records
    return _evaluate_sorted(slots,frame.cumulative,frame.starts,frame.owners,
                            frame.anchors,frame.posting,r.tokens,r.offsets,r.lengths,frame.prefix,r.n,frame.p,frame.q)


def evaluate_sequential(frame,start,stop):
    """Evaluate the half-open residual slot range [start,stop)."""
    if not (0<=start<=stop<=frame.size):raise ValueError('Invalid frame range')
    return evaluate_sorted(frame,np.arange(start,stop,dtype=np.int64))
