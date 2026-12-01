"""Finite-population beta-binomial-mixture confidence sequences.

The inference construction is from Waudby-Smith & Ramdas (NeurIPS 2020).
This implementation uses a uniform prior on the unknown positive count.
"""
import math
import numpy as np
from scipy.special import gammaln, betaln


def log_choose(n, k):
    if k < 0 or k > n:
        return -math.inf
    if k == 0 or k == n:
        return 0.0
    return float(gammaln(n+1)-gammaln(k+1)-gammaln(n-k+1))


def log_evalue(N, n, s, K, atom_weight=0.5):
    if K < s or K > N-n+s:
        return math.inf
    base = float(betaln(s+1, n-s+1))
    if atom_weight:
        base = (float(np.logaddexp(math.log(atom_weight), math.log1p(-atom_weight)+base))
                if s == 0 else math.log1p(-atom_weight)+base)
    return float(base - log_choose(K,s)
                 - log_choose(N-K,n-s) + log_choose(N,n) + log_choose(n,s))


def upper_count(N, n, s, delta, atom_weight=0.5):
    """Largest count not excluded by the likelihood ratio at this time.

    Running intersections, performed by the caller, tighten the sequence.
    A tolerance enlarges (never deliberately shrinks) the accepted set.
    """
    N, n, s = int(N), int(n), int(s)
    if not 0 <= s <= n <= N or not 0 < delta < 1 or not 0 <= atom_weight < 1:
        raise ValueError("Invalid finite-population state")
    if n == 0:
        return N
    if n == N:
        return s
    hi = N-n+s
    cutoff = math.log(1/delta) + 1e-6 + 32*np.finfo(float).eps*N*max(1, math.log(max(2,N)))
    # A hypergeometric likelihood mode lies at floor((N+1)*s/n), possibly
    # one smaller when the expression is an integer. Select a feasible mode.
    center = min(hi, max(s, ((N+1)*s)//n))
    candidates = [k for k in (center-1, center, center+1) if s <= k <= hi]
    lo = min(candidates, key=lambda k: log_evalue(N,n,s,k,atom_weight))
    if log_evalue(N,n,s,hi,atom_weight) <= cutoff:
        return hi
    while lo < hi:
        mid = (lo+hi+1)//2
        if log_evalue(N,n,s,mid,atom_weight) <= cutoff:
            lo = mid
        else:
            hi = mid-1
    return lo


def zero_hit_min_budget(N, max_misses, delta):
    """Necessary zero-hit budget for a monotone fixed-time upper certificate.

    Reject the smallest inadmissible positive count m=max_misses+1.
    Returns the first n with P(no positives | K=m) <= delta.
    """
    m = int(max_misses)+1
    if m > N:
        return 0
    lo, hi = 0, N-m+1
    while lo < hi:
        mid = (lo+hi)//2
        if N <= 10000 or m <= 64:
            dn, dd = float(delta).as_integer_ratio()
            if mid > N-m:
                reject=True
            elif m < mid:
                # Equivalent hypergeometric ratio, with a much smaller
                # binomial argument for sparse-output routing decisions.
                reject=math.comb(N-mid,m)*dd <= math.comb(N,m)*dn
            else:
                reject=math.comb(N-m,mid)*dd <= math.comb(N,mid)*dn
        else:
            lp = log_choose(N-m,mid)-log_choose(N,mid)
            reject = lp <= math.log(delta) + 1e-12
        if reject:
            hi = mid
        else:
            lo = mid+1
    return lo
