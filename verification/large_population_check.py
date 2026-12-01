"""Exact-rational endpoint checks for nine large mixed-observation histories.

The oracle uses only integer arithmetic, Fraction, and math.comb. Production
floating-point bounds are compared against the exact accepted-set endpoint.
These selected checks are numerical evidence, not a universal arithmetic proof.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import inspect
import json
from math import comb
from pathlib import Path
import sys


POPULATIONS=(10**6,10**9,10**12)
CUTOFF=Fraction(20)


def histories(N):
    return {
        'zero_discovery':(('random',31,0),('exact',N//4,0),('random',47,0),
                          ('exact',N//4,0),('random',29,0)),
        'sparse_discovery':(('random',37,1),('exact',N//3,7),('random',29,0),
                            ('exact',N//8,3),('random',41,2)),
        'dense_discovery':(('random',31,24),('exact',N//5,N//10),('random',29,22),
                           ('exact',N//10,N//20),('random',41,28))}


class ExactOracle:
    """Independent count likelihood assembled from recorded reveal actions."""
    def __init__(self,population,history):
        self.population=population
        self.revealed=self.positives=self.random_draws=self.random_positives=0
        self.segments=[]
        for kind,count,positive in history:
            if kind not in ('random','exact') or not 0<=positive<=count<=population-self.revealed:
                raise ValueError('Invalid prescribed history')
            if kind=='random' and count:
                self.segments.append((population-self.revealed,self.positives,count,positive))
                self.random_draws+=count;self.random_positives+=positive
            self.revealed+=count;self.positives+=positive
        self.lo=self.positives
        self.hi=population-self.revealed+self.positives
        # Beta(s+1,k-s+1) = 1/((k+1) choose(k,s)), exactly.
        self.numerator=(Fraction(int(self.random_positives==0),2)
            +Fraction(1,2*(self.random_draws+1)*comb(self.random_draws,self.random_positives)))

    def likelihood(self,M):
        if not self.lo<=M<=self.hi:return Fraction(0)
        value=Fraction(1)
        for R,S,b,s in self.segments:
            if not 0<=s<=M-S or not 0<=b-s<=R-M+S:return Fraction(0)
            value*=Fraction(comb(M-S,s)*comb(R-M+S,b-s),comb(R,b)*comb(b,s))
        return value

    def next_likelihood_ratio(self,M):
        """Compute L(M+1)/L(M) exactly, without gamma/log differences."""
        if not self.lo<=M<self.hi:raise ValueError('Ratio outside adjacent logical counts')
        value=Fraction(1)
        for R,S,b,s in self.segments:
            if s:value*=Fraction(M-S+1,M-S-s+1)
            z=b-s
            if z:value*=Fraction(R-M+S-z,R-M+S)
        return value

    def accepted(self,M):
        # Q/L(M)<=20 is equivalent to Q<=20*L(M), so no floating
        # conversion or division by a tiny likelihood is involved.
        return self.numerator<=CUTOFF*self.likelihood(M)

    def upper(self):
        if not self.random_draws or self.lo==self.hi:
            return self.hi,self.hi,False
        left,right=self.lo,self.hi
        while left<right:
            middle=(left+right)//2
            if self.next_likelihood_ratio(middle)>=1:left=middle+1
            else:right=middle
        mode=left
        if mode>self.lo:assert self.next_likelihood_ratio(mode-1)>=1
        if mode<self.hi:assert self.next_likelihood_ratio(mode)<1
        if not self.accepted(mode):
            # Match the documented conservative convention for an empty set.
            return self.hi,mode,True
        if self.accepted(self.hi):return self.hi,mode,False
        left,right=mode,self.hi
        while left<right:
            middle=(left+right+1)//2
            if self.accepted(middle):left=middle
            else:right=middle-1
        assert self.accepted(left)
        assert left==self.hi or not self.accepted(left+1)
        return left,mode,False


def run():
    # Only the comparator imports numerical dependencies; the oracle above
    # neither calls production inference nor shares its numerical routines.
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
    from auditable_joins.hybrid_inference import HybridEvidence
    cases=[]
    for N in POPULATIONS:
        for name,history in histories(N).items():
            oracle=ExactOracle(N,history)
            exact_upper,mode,empty=oracle.upper()
            production=HybridEvidence(N,.05,.5)
            for kind,count,positive in history:
                (production.reveal_random if kind=='random' else production.reveal_exact)(count,positive)
            actual=int(production.upper());slack=actual-exact_upper
            assert production.revealed==oracle.revealed and production.positives==oracle.positives
            assert oracle.lo<=actual<=oracle.hi
            cases.append({'population':N,'history_name':name,
                'history':[{'kind':k,'count':n,'positives':s} for k,n,s in history],
                'logical_lower':oracle.lo,'logical_upper':oracle.hi,
                'random_draws':oracle.random_draws,'random_positives':oracle.random_positives,
                'exact_likelihood_mode':mode,'exact_accepted_set_empty':empty,
                'exact_upper':exact_upper,'production_upper':actual,
                'conservative_slack':slack,'slack_fraction_of_population':slack/N,
                'passed':slack>=0})
    return {'protocol':{'populations':list(POPULATIONS),'histories_per_population':3,
            'delta':'1/20','atom_weight':'1/2','accepted_evalue_cutoff':'20',
            'oracle_arithmetic':'Exact Fraction and integer math.comb; exact adjacent-count likelihood ratios.',
            'empty_set_convention':'Return the logical upper endpoint.',
            'comparison':'Production integer upper endpoint must be at least the exact endpoint.',
            'scope':'Nine prescribed final histories; no universal floating-point correctness claim.'},
        'case_count':len(cases),'failures':sum(not c['passed'] for c in cases),
        'maximum_conservative_slack':max(c['conservative_slack'] for c in cases),
        'maximum_slack_fraction_of_population':max(c['slack_fraction_of_population'] for c in cases),
        'production_source_sha256':sha256(Path(inspect.getfile(HybridEvidence)).read_bytes()).hexdigest(),
        'oracle_source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
        'cases':cases}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('results/verification/large_population_check.json'))
    args=parser.parse_args();report=run()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('case_count','failures','maximum_conservative_slack','maximum_slack_fraction_of_population')},indent=2))
    raise SystemExit(1 if report['failures'] else 0)


if __name__=='__main__':main()
