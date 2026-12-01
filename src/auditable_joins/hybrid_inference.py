"""Finite-population evidence with arbitrary exact reveals between random batches.

Only uniform random draws contribute likelihood factors. Exact observations
narrow the logical count interval and update the next random-draw probability.
"""
import math
from dataclasses import dataclass, field
import numpy as np
from scipy.special import betaln
from .inference import log_choose


@dataclass
class HybridEvidence:
    population: int
    delta: float = 0.05
    atom_weight: float = 0.5
    revealed: int = 0
    positives: int = 0
    random_draws: int = 0
    random_positives: int = 0
    segments: list = field(default_factory=list)

    def __post_init__(self):
        if int(self.population) != self.population or self.population < 0:
            raise ValueError('Population must be a nonnegative integer')
        if not 0 < self.delta < 1 or not 0 <= self.atom_weight < 1:
            raise ValueError('Invalid confidence or mixture parameter')
        self.population=int(self.population)

    def reveal_exact(self, count, positives):
        if not 0 <= positives <= count <= self.population-self.revealed:
            raise ValueError('Invalid exact reveal')
        self.revealed += int(count)
        self.positives += int(positives)

    def reveal_random(self, count, positives):
        if not 0 <= positives <= count <= self.population-self.revealed:
            raise ValueError('Invalid uniform reveal')
        if count:
            R = self.population-self.revealed
            constant = log_choose(R, count)+log_choose(count, positives)
            if self.segments and self.segments[-1][0]-self.segments[-1][2] == R and self.segments[-1][1]+self.segments[-1][3] == self.positives:
                old=self.segments.pop()
                b=old[2]+int(count);s=old[3]+int(positives)
                self.segments.append((old[0],old[1],b,s,log_choose(old[0],b)+log_choose(b,s)))
            else:
                self.segments.append((R, self.positives, int(count), int(positives), constant))
        self.random_draws += int(count)
        self.random_positives += int(positives)
        self.reveal_exact(count, positives)

    def log_numerator(self):
        value = float(betaln(self.random_positives+1,
                            self.random_draws-self.random_positives+1))
        w = self.atom_weight
        if not w:
            return value
        if self.random_positives:
            return math.log1p(-w)+value
        return float(np.logaddexp(math.log(w), math.log1p(-w)+value))

    def log_evalue(self, original_count):
        M = int(original_count)
        if not self.positives <= M <= self.population-self.revealed+self.positives:
            return math.inf
        terms = [log_choose(M-S, s)+log_choose(R-M+S, b-s)-c
                 for R,S,b,s,c in self.segments]
        return self.log_numerator()-math.fsum(terms)

    def log_likelihood_increment(self, M):
        """log L(M+1)-log L(M), evaluated without gamma differences."""
        terms=[]
        for R,S,b,s,c in self.segments:
            if s:
                den=M-S-s+1
                if den <= 0:
                    return math.inf
                terms.append(math.log1p(s/den))
            z=b-s
            if z:
                den=R-M+S
                if den <= z:
                    return -math.inf
                terms.append(math.log1p(-z/den))
        return math.fsum(terms)

    def upper(self):
        N=self.population
        lo=self.positives
        hi=N-self.revealed+self.positives
        if not self.random_draws or lo == hi:
            return hi
        # Concavity of the random-stage likelihood gives a contiguous accepted
        # interval. Locate a mode before inverting its decreasing upper branch.
        left,right=lo,hi
        while left < right:
            mid=(left+right)//2
            if self.log_likelihood_increment(mid) >= 0:
                left=mid+1
            else:
                right=mid
        mode=left
        tolerance=(1e-6+32*np.finfo(float).eps*N*max(1,math.log(max(2,N))))*max(1,len(self.segments))
        cutoff=math.log(1/self.delta)+tolerance
        if self.log_evalue(mode) > cutoff:
            # An empty numerical accepted set is treated conservatively.
            return hi
        if self.log_evalue(hi) <= cutoff:
            return hi
        lo=mode
        while lo < hi:
            mid=(lo+hi+1)//2
            if self.log_evalue(mid) <= cutoff:
                lo=mid
            else:
                hi=mid-1
        return lo
