"""Prespecified calibration of inference with exact and uniform observations.

Run this statistical study separately from performance benchmarks. The primary
outcome is any exclusion of the fixed true population count from the two-sided
confidence set over every random/exact inspection. The deliberately invalid
comparator treats arbitrary exact reveals as though they were uniform draws.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
from numba import njit
from scipy.stats import beta
sys.path.insert(0,str(Path(__file__).parent/'src'))
from auditable_joins.hybrid_inference import HybridEvidence
from auditable_joins.inference import log_evalue,upper_count


PROTOCOL={
    'version':1,
    'population':1000,
    'positive_counts':[0,1,5,20,100],
    'orders':['shuffled','positives_first','positives_last'],
    'paths_per_cell':5000,
    'production_validation_paths_per_cell':200,
    'master_seed':20261201,
    'random_batch':5,
    'exact_prefix_span':20,
    'delta':.05,
    'atom_weight':.5,
    'sampling':'Uniform without replacement among slots not already revealed; exact steps advance a fixed index prefix and skip previously sampled slots.',
    'inspections':'After every nonempty random batch and every nonempty exact step, continuing until the full population has been revealed.',
    'primary_event':'At least one inspection excludes the fixed true count from the two-sided confidence set (log e-value greater than log(1/delta) plus the production outward numerical tolerance).',
    'comparison':'Invalid uniform-inference diagnostic: feed all exact and random observations into the ordinary without-replacement confidence sequence.',
    'validation':'Replay the first prespecified paths in every cell through the production inference classes, compare direct true-count log evidence, and measure the actual running upper endpoint.',
    'interval':'One-sided 95% Clopper-Pearson binomial upper confidence limit for each path-level exclusion rate.',
    'seed_assignment':'SeedSequence([master_seed, cell_index]).generate_state(paths_per_cell, dtype=uint32); cell order is positive-count-major then population-order-minor.'
}


@njit(cache=True)
def _log_mix(draws,successes,weight):
    value=math.lgamma(successes+1)+math.lgamma(draws-successes+1)-math.lgamma(draws+2)
    if weight==0:return value
    if successes:return math.log1p(-weight)+value
    a=math.log(weight);b=math.log1p(-weight)+value
    top=max(a,b)
    return top+math.log(math.exp(a-top)+math.exp(b-top))


@njit(cache=True)
def _naive_log_evalue(N,M,revealed,positive,weight):
    # Probability of one particular observed binary sequence, using falling
    # factorials; no production log_choose or endpoint implementation is used.
    negative=revealed-positive
    likelihood=(math.lgamma(M+1)-math.lgamma(M-positive+1)
        +math.lgamma(N-M+1)-math.lgamma(N-M-negative+1)
        -math.lgamma(N+1)+math.lgamma(N-revealed+1))
    return _log_mix(revealed,positive,weight)-likelihood


@njit(cache=True)
def _simulate(N,M,order,seed,random_batch,exact_span,delta,weight):
    np.random.seed(seed)
    labels=np.zeros(N,np.int8)
    if order==2:labels[N-M:]=1
    else:
        labels[:M]=1
        if order==0:np.random.shuffle(labels)
    seen=np.zeros(N,np.uint8)
    frontier=0;revealed=0;positive=0;random_n=0;random_s=0
    log_null=0.;segments=0;exact_since_random=True
    hybrid_bad=False;naive_bad=False
    # kind, count, positives, direct hybrid log E, naive log E, total revealed
    trace=np.empty((2*N+2,6),np.float64);inspections=0
    cutoff=math.log(1/delta)
    tolerance=1e-6+32*np.finfo(np.float64).eps*N*max(1.,math.log(max(2,N)))
    while revealed<N:
        b=min(random_batch,N-revealed);successes=0
        if b:
            if exact_since_random:segments+=1
            exact_since_random=False
            for _ in range(b):
                slot=np.random.randint(frontier,N)
                while seen[slot]:slot=np.random.randint(frontier,N)
                label=int(labels[slot]);seen[slot]=1
                numerator=M-positive if label else N-revealed-M+positive
                log_null+=math.log(numerator/(N-revealed))
                revealed+=1;positive+=label;successes+=label
            random_n+=b;random_s+=successes
            hybrid_e=_log_mix(random_n,random_s,weight)-log_null
            naive_e=_naive_log_evalue(N,M,revealed,positive,weight)
            hybrid_bad=hybrid_bad or hybrid_e>cutoff+tolerance*max(1,segments)
            naive_bad=naive_bad or naive_e>cutoff+tolerance
            trace[inspections,0]=1;trace[inspections,1]=b;trace[inspections,2]=successes
            trace[inspections,3]=hybrid_e;trace[inspections,4]=naive_e;trace[inspections,5]=revealed
            inspections+=1
        if revealed==N:break
        stop=min(N,frontier+exact_span);b=0;successes=0
        for slot in range(frontier,stop):
            if not seen[slot]:
                seen[slot]=1;b+=1;successes+=int(labels[slot])
        frontier=stop
        if b:
            revealed+=b;positive+=successes;exact_since_random=True
            hybrid_e=_log_mix(random_n,random_s,weight)-log_null
            naive_e=_naive_log_evalue(N,M,revealed,positive,weight)
            hybrid_bad=hybrid_bad or hybrid_e>cutoff+tolerance*max(1,segments)
            naive_bad=naive_bad or naive_e>cutoff+tolerance
            trace[inspections,0]=0;trace[inspections,1]=b;trace[inspections,2]=successes
            trace[inspections,3]=hybrid_e;trace[inspections,4]=naive_e;trace[inspections,5]=revealed
            inspections+=1
    return hybrid_bad,naive_bad,random_n,trace[:inspections].copy()


@njit(cache=True)
def _many(N,M,order,seeds,random_batch,exact_span,delta,weight):
    events=np.empty((len(seeds),2),np.uint8)
    random_counts=np.empty(len(seeds),np.int32)
    inspection_counts=np.empty(len(seeds),np.int32)
    for i in range(len(seeds)):
        hybrid_bad,naive_bad,draws,trace=_simulate(N,M,order,seeds[i],random_batch,exact_span,delta,weight)
        events[i,0]=hybrid_bad;events[i,1]=naive_bad
        random_counts[i]=draws;inspection_counts[i]=len(trace)
    return events,random_counts,inspection_counts


def _ucl(successes,total):
    return 1. if successes==total else float(beta.ppf(.95,successes+1,total-successes))


def _event_summary(events):
    count=int(np.sum(events));total=len(events)
    return {'events':count,'paths':total,'rate':count/total,'one_sided_95pct_ucl':_ucl(count,total)}


def run_cell(spec):
    protocol,cell,M,order_name,out_dir=spec
    N=protocol['population'];order=protocol['orders'].index(order_name)
    delta=protocol['delta'];weight=protocol['atom_weight']
    seeds=np.random.SeedSequence([protocol['master_seed'],cell]).generate_state(protocol['paths_per_cell'],dtype=np.uint32)
    params=(N,M,order,seeds,protocol['random_batch'],protocol['exact_prefix_span'],delta,weight)
    events,random_counts,inspection_counts=_many(*params)
    validation_n=min(protocol['production_validation_paths_per_cell'],len(seeds))
    upper_events=np.zeros((validation_n,2),np.uint8)
    max_hybrid_error=max_naive_error=0.
    for i in range(validation_n):
        hb,nb,_,trace=_simulate(N,M,order,seeds[i],protocol['random_batch'],protocol['exact_prefix_span'],delta,weight)
        evidence=HybridEvidence(N,delta,weight);U=N;naive_U=N;revealed=positive=0
        production_hybrid_bad=production_naive_bad=False
        for row in trace:
            random=bool(row[0]);b,s=int(row[1]),int(row[2])
            if random:
                evidence.reveal_random(b,s);U=min(U,evidence.upper())
            else:evidence.reveal_exact(b,s)
            revealed+=b;positive+=s
            U=max(positive,min(U,N-revealed+positive))
            naive_U=max(positive,min(naive_U,upper_count(N,revealed,positive,delta,weight)))
            upper_events[i,0]|=U<M;upper_events[i,1]|=naive_U<M
            hybrid_actual=evidence.log_evalue(M)
            naive_actual=log_evalue(N,revealed,positive,M,weight)
            max_hybrid_error=max(max_hybrid_error,abs(hybrid_actual-row[3]))
            max_naive_error=max(max_naive_error,abs(naive_actual-row[4]))
            tolerance=(1e-6+32*np.finfo(float).eps*N*max(1,math.log(max(2,N))))
            production_hybrid_bad|=hybrid_actual>math.log(1/delta)+tolerance*max(1,len(evidence.segments))
            production_naive_bad|=naive_actual>math.log(1/delta)+tolerance
        assert revealed==N and positive==M
        assert bool(hb)==production_hybrid_bad and bool(nb)==production_naive_bad
    assert max_hybrid_error<5e-8 and max_naive_error<5e-8,(max_hybrid_error,max_naive_error)
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    stem=f'N{N}_M{M}_{order_name}'
    np.savez_compressed(out/(stem+'.npz'),seeds=seeds,events=events,random_counts=random_counts,
                        inspection_counts=inspection_counts,validation_upper_events=upper_events)
    result={'cell':cell,'population':N,'positive_count':M,'population_order':order_name,
            'hybrid_two_sided':_event_summary(events[:,0]),'naive_uniform_two_sided':_event_summary(events[:,1]),
            'production_upper_subset':{'hybrid':_event_summary(upper_events[:,0]),
                                       'naive_uniform':_event_summary(upper_events[:,1])},
            'max_production_log_evalue_absolute_error':{'hybrid':max_hybrid_error,'naive_uniform':max_naive_error},
            'random_draws_range':[int(random_counts.min()),int(random_counts.max())],
            'inspection_count_range':[int(inspection_counts.min()),int(inspection_counts.max())],
            'path_file':stem+'.npz'}
    (out/(stem+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',default='results/hybrid_statistical')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--paths',type=int,default=PROTOCOL['paths_per_cell'])
    parser.add_argument('--validation-paths',type=int,default=PROTOCOL['production_validation_paths_per_cell'])
    args=parser.parse_args()
    if args.paths<1 or args.validation_paths<1 or args.workers<1:parser.error('Counts must be positive')
    protocol=dict(PROTOCOL);protocol['paths_per_cell']=args.paths
    protocol['production_validation_paths_per_cell']=args.validation_paths
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    specs=[]
    for M in protocol['positive_counts']:
        for order in protocol['orders']:specs.append((protocol,len(specs),M,order,str(out)))
    results=[]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures=[executor.submit(run_cell,spec) for spec in specs]
        for future in as_completed(futures):
            result=future.result();results.append(result)
            print(json.dumps({'M':result['positive_count'],'order':result['population_order'],
                'hybrid_cs_rate':result['hybrid_two_sided']['rate'],
                'naive_cs_rate':result['naive_uniform_two_sided']['rate']}),flush=True)
    results.sort(key=lambda r:r['cell'])
    (out/'summary.json').write_text(json.dumps({'protocol':protocol,'cells':results},indent=2)+'\n')


if __name__=='__main__':main()
