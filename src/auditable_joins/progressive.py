"""Residual audit and exact completion with immutable slot labels.

Exact steps reveal a monotone prefix of the slot population. Uniform draws
skip all previously revealed slots. Each slot is evaluated at most once.
"""
import time
from fractions import Fraction
import numpy as np
from numba import njit, types
from numba.typed import Dict
from .hybrid_inference import HybridEvidence
from .inference import zero_hit_min_budget
from .residual import evaluate_residual, evaluate_sorted, evaluate_missing, native_join


@njit(cache=True)
def _accept_uniform(draws, seen, requested):
    output=np.empty(requested,np.int64);n=0
    for value in draws:
        if value not in seen:
            seen[value]=np.int8(1)
            output[n]=value;n+=1
            if n == requested:break
    return output[:n].copy()


@njit(cache=True)
def _take_exact(frontier,stop,seen):
    output=np.empty(stop-frontier,np.int64);n=0
    for value in range(frontier,stop):
        if value in seen:
            del seen[value]
        else:
            output[n]=value;n+=1
    return output[:n].copy()


class RemainingSlots:
    def __init__(self,size,seed):
        self.size=int(size);self.frontier=0
        self.seen=Dict.empty(types.int64,types.int8)
        self.rng=np.random.default_rng(seed)

    @property
    def remaining(self):
        return self.size-self.frontier-len(self.seen)

    def uniform(self,count):
        needed=min(int(count),self.remaining);parts=[]
        while needed:
            density=max(.01,self.remaining/(self.size-self.frontier))
            candidates=self.rng.integers(self.frontier,self.size,
                            size=max(needed,int(np.ceil(1.1*needed/density))))
            chosen=_accept_uniform(candidates,self.seen,needed)
            parts.append(chosen);needed-=len(chosen)
        return np.concatenate(parts) if parts else np.empty(0,np.int64)

    def exact(self,count):
        stop=min(self.size,self.frontier+int(count))
        values=_take_exact(self.frontier,stop,self.seen)
        self.frontier=stop
        return values


def progressive_audit(frame,initial,target=.95,delta=.05,seed=0,
                      policy='hybrid',batch=512,exact_chunk=8192,
                      max_exact_chunk=1048576,
                      pilot_multiplier=8,pilot_cap=65536,
                      exact_fraction_threshold=.0625,max_samples=None,
                      truth_size=None,return_pairs=True,atom_weight=.5,
                      disjoint=True):
    """Certify or complete the residual under a deterministic work policy.

    `hybrid` first routes high necessary sampling fractions to exact completion;
    otherwise runs a bounded random pilot and then alternates a uniform batch
    and a doubling exact chunk. `interleave` uses the same schedule without the
    initial routing decision. `random` only
    draws uniformly. `exact` scans the entire residual. Known output pairs and
    the residual must form disjoint subsets of a complete exact join.
    """
    if policy not in ('hybrid','interleave','random','exact'):
        raise ValueError('Unknown residual policy')
    if not disjoint and policy!='random':
        raise ValueError('Full-frame membership ablation uses uniform-only processing')
    if (not 0<target<=1 or not 0<delta<1 or batch<1 or exact_chunk<1 or
        max_exact_chunk<1 or pilot_multiplier<0 or pilot_cap<0 or
        not 0<=exact_fraction_threshold<=1):
        raise ValueError('Invalid audit parameters')
    start=time.perf_counter()
    target_ratio=Fraction(str(target))
    target_p,target_q=target_ratio.numerator,target_ratio.denominator
    initial=np.asarray(initial,np.int64)
    if not disjoint:initial=np.sort(initial)
    F=len(initial);N=frame.size
    evidence=HybridEvidence(N,delta,atom_weight)
    U=N;S=0;lower=F/(F+N) if F+N else 1.
    history=[];recovered=[];verified=0;random_draws=0;exact_draws=0
    route=policy
    def meets_goal():
        return target_q*(F+S)>=target_p*(F+U)
    permitted=F*(target_q-target_p)//target_p
    necessary=zero_hit_min_budget(N,permitted,delta) if not meets_goal() else 0
    pilot_budget=min(N,max(batch,min(pilot_cap,pilot_multiplier*necessary)))
    if policy=='hybrid' and (target==1 or necessary>exact_fraction_threshold*N):
        route='exact'
    cap=N if max_samples is None else min(N,int(max_samples))
    if not meets_goal() and route=='exact' and cap>=N:
        extra,verified=native_join(frame,sort=False)
        recovered=[extra];S=len(extra);U=S;lower=1.;exact_draws=N
        evidence.reveal_exact(N,S)
        history.append({'revealed':N,'random':0,'exact':N,'found':S,'upper':U,'lower':lower})
    elif not meets_goal():
        slots=RemainingSlots(N,seed)
        step=0;scan_steps=0;pilot_finished=False
        while not meets_goal() and evidence.revealed<cap:
            in_pilot=(route in ('hybrid','interleave') and not pilot_finished and
                      random_draws<pilot_budget and S<=permitted)
            if not in_pilot and not pilot_finished:
                pilot_finished=True;step=0
            is_random=route=='random' or in_pilot or (route in ('hybrid','interleave') and step%2==1)
            if is_random:
                requested=min(batch,cap-evidence.revealed)
                if in_pilot:requested=min(requested,pilot_budget-random_draws)
                ids=slots.uniform(requested)
            else:
                width=min(max_exact_chunk,exact_chunk*(2**min(scan_steps,30)))
                ids=slots.exact(min(width,cap-evidence.revealed))
                scan_steps+=1
            if len(ids):
                if not disjoint:
                    labels,pairs,calls,_=evaluate_missing(frame,ids,initial)
                else:
                    labels,pairs,calls,_=(evaluate_residual(frame,ids) if is_random else evaluate_sorted(frame,ids))
                successes=int(labels.sum());verified+=int(calls)
                recovered.append(pairs[pairs>=0])
                if is_random:
                    evidence.reveal_random(len(ids),successes)
                    random_draws+=len(ids)
                    U=min(U,evidence.upper())
                else:
                    evidence.reveal_exact(len(ids),successes)
                    exact_draws+=len(ids)
                S=evidence.positives
                U=max(S,min(U,N-evidence.revealed+S))
                lower=min(1.,(F+S)/(F+U)) if F+U else 1.
                history.append({'revealed':evidence.revealed,'random':random_draws,
                                'exact':exact_draws,'found':S,'upper':U,'lower':lower})
            if not in_pilot:step+=1
            if not slots.remaining:break
    extra=np.concatenate(recovered) if recovered else np.empty(0,np.int64)
    result={'certified':bool(meets_goal()),'lower':float(lower),'upper':int(U),
            'repaired':int(S),'revealed':int(random_draws+exact_draws),
            'samples':int(random_draws),'exact_slots':int(exact_draws),
            'verified':int(verified),'policy':policy,'route':route,
            'necessary_zero_draws':int(necessary),'frame_size':int(N),
            'pilot_budget':int(pilot_budget),
            'history':history,'random_positives':evidence.random_positives,
            'segments':len(evidence.segments),
            'true_recall':None if truth_size is None else ((F+S)/truth_size if truth_size else 1.)}
    if return_pairs:
        result['output_pairs']=np.sort(np.concatenate([initial,extra]))
    result['seconds']=time.perf_counter()-start
    return result
