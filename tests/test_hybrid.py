"""Independent rational oracles for hybrid exact/random residual inference."""
import math
import unittest
from fractions import Fraction
from itertools import product
import numpy as np
from auditable_joins.hybrid_inference import HybridEvidence
from auditable_joins.progressive import RemainingSlots,progressive_audit
from auditable_joins.residual import native_encode,native_partition,native_join


def rational_evalue(N,M,history,weight=Fraction(1,2)):
    """Multiply individual null draw probabilities; never use log-combinations."""
    observed=positive=random_n=random_s=0
    likelihood=Fraction(1)
    for kind,labels in history:
        for label in labels:
            if kind=='random':
                available_positive=M-positive
                numerator=available_positive if label else N-observed-available_positive
                if numerator<=0:return None
                likelihood*=Fraction(numerator,N-observed)
                random_n+=1;random_s+=label
            observed+=1;positive+=label
        if not positive<=M<=N-observed+positive:return None
    beta=Fraction(math.factorial(random_s)*math.factorial(random_n-random_s),math.factorial(random_n+1))
    numerator=(1-weight)*beta+(weight if random_s==0 else 0)
    return numerator/likelihood


def replay(N,history,delta=.2,weight=.5):
    evidence=HybridEvidence(N,delta,weight)
    for kind,labels in history:
        (evidence.reveal_random if kind=='random' else evidence.reveal_exact)(len(labels),sum(labels))
    return evidence


class HybridTests(unittest.TestCase):
    def test_empty_accepted_set_uses_logical_guard(self):
        # Independent exact values: at w=.5, E(5)=539/12 and E(6)=539/2.
        # Both exceed20, so the guarded endpoint must be the logical maximum6.
        guarded=HybridEvidence(11,.05,.5)
        guarded.reveal_random(5,0);guarded.reveal_exact(5,5)
        self.assertAlmostEqual(guarded.log_evalue(5),math.log(539/12),places=10)
        self.assertAlmostEqual(guarded.log_evalue(6),math.log(539/2),places=10)
        self.assertEqual(guarded.upper(),6)
        # Without the atom, E(5)=77/6<20<E(6)=77; ordinary inversion returns5.
        ordinary=HybridEvidence(11,.05,0.)
        ordinary.reveal_random(5,0);ordinary.reveal_exact(5,5)
        self.assertEqual(ordinary.upper(),5)

    def test_interleaved_fraction_likelihood_and_endpoints(self):
        rng=np.random.default_rng(99234)
        checks=0
        for fixture in range(100):
            N=int(rng.integers(3,26));M=int(rng.integers(N+1))
            labels=np.r_[np.ones(M,dtype=int),np.zeros(N-M,dtype=int)]
            rng.shuffle(labels);remaining=list(range(N));history=[]
            weight=Fraction(1,2) if fixture%2 else Fraction(0)
            evidence=HybridEvidence(N,.2,float(weight))
            while remaining:
                b=min(len(remaining),int(rng.integers(1,5)))
                kind='random' if rng.random()<.65 else 'exact'
                if kind=='random':indices=rng.choice(len(remaining),b,replace=False).tolist()
                else:indices=list(range(b)) if sum(x for _,a in history for x in a)%2 else list(range(len(remaining)-b,len(remaining)))
                selected=[remaining[i] for i in indices]
                for i in sorted(indices,reverse=True):remaining.pop(i)
                observations=[int(labels[i]) for i in selected]
                history.append((kind,observations))
                (evidence.reveal_random if kind=='random' else evidence.reveal_exact)(b,sum(observations))
                accepted=[]
                for count in range(N+1):
                    oracle=rational_evalue(N,count,history,weight)
                    actual=evidence.log_evalue(count)
                    if oracle is None:self.assertEqual(actual,math.inf)
                    else:
                        self.assertAlmostEqual(actual,math.log(float(oracle)),places=10)
                        if oracle<=5:accepted.append(count)
                    checks+=1
                if accepted:self.assertGreaterEqual(evidence.upper(),max(accepted))
                self.assertGreaterEqual(evidence.upper(),evidence.positives)
                self.assertLessEqual(evidence.upper(),N-evidence.revealed+evidence.positives)
        self.assertGreater(checks,5000)

    def test_consecutive_random_batch_coalescing(self):
        history=[('random',[0,1,0]),('random',[0,0]),('exact',[1,0]),('random',[1]),('random',[0,1])]
        evidence=replay(15,history)
        self.assertEqual(len(evidence.segments),2)
        for M in range(15+1):
            value=rational_evalue(15,M,history)
            if value is not None:self.assertAlmostEqual(evidence.log_evalue(M),math.log(float(value)),places=11)

    def test_exhaustive_small_population_anytime_coverage(self):
        # Branch on every possible uniform next index. Exact selection depends
        # on prior observed labels. Probability is summed using Fractions.
        N=6;delta=Fraction(1,5);maximum=Fraction(0)
        for labels in product((0,1),repeat=N):
            M=sum(labels)
            def visit(remaining,history,step,probability):
                evidence=replay(N,history,float(delta))
                if evidence.upper()<M:return probability
                if not remaining:return Fraction(0)
                if step%3==2:
                    chosen=remaining[-1] if evidence.positives%2 else remaining[0]
                    return visit(tuple(i for i in remaining if i!=chosen),
                                 history+[('exact',[labels[chosen]])],step+1,probability)
                total=Fraction(0)
                for chosen in remaining:
                    total+=visit(tuple(i for i in remaining if i!=chosen),
                                 history+[('random',[labels[chosen]])],step+1,probability/len(remaining))
                return total
            failure=visit(tuple(range(N)),[],0,Fraction(1))
            self.assertLessEqual(failure,delta)
            maximum=max(maximum,failure)
        self.assertGreater(maximum,Fraction(0))

    def test_uniform_remaining_sampling_and_no_repeats(self):
        counts=np.zeros(5,dtype=int)
        for seed in range(10000):
            sampler=RemainingSlots(7,seed)
            np.testing.assert_equal(sampler.exact(2),[0,1])
            value=int(sampler.uniform(1)[0]);counts[value-2]+=1
        self.assertTrue(np.all(np.abs(counts-2000)<7*math.sqrt(1600)),counts)
        for seed in range(100):
            sampler=RemainingSlots(101,seed);seen=set();step=0
            while sampler.remaining:
                selected=sampler.uniform(9) if step%3 else sampler.exact(13)
                values=set(selected.tolist())
                self.assertEqual(len(values),len(selected));self.assertFalse(values&seen)
                seen.update(values)
                self.assertEqual(sampler.remaining,101-len(seen))
                step+=1
            self.assertEqual(seen,set(range(101)))

    def test_progressive_exhaustive_outputs_and_accounting(self):
        rng=np.random.default_rng(6612)
        for fixture in range(12):
            rows=[sorted(rng.choice(16,size=int(rng.integers(2,13)),replace=False).tolist()) for _ in range(18)]
            rows+=rows[:3];rec=native_encode(rows);fi,fr=native_partition(rec,1,2,.5)
            initial,_=native_join(fi)
            expected=np.array([i*len(rows)+j for i in range(len(rows)) for j in range(i+1,len(rows))
                if 2*len(set(rows[i])&set(rows[j]))>=len(set(rows[i])|set(rows[j]))],np.int64)
            for policy in ['exact','hybrid','random','interleave']:
                result=progressive_audit(fr,initial,target=1.,delta=1e-12,seed=fixture,policy=policy,
                                          batch=5,exact_chunk=13,truth_size=len(expected))
                np.testing.assert_equal(result['output_pairs'],expected)
                self.assertTrue(result['certified'])
                self.assertEqual(result['revealed'],result['samples']+result['exact_slots'])
                self.assertLessEqual(result['revealed'],fr.size)
                self.assertEqual(result['repaired'],len(expected)-len(initial))
                previous=0
                for item in result['history']:
                    self.assertGreater(item['revealed'],previous);previous=item['revealed']
                    self.assertEqual(item['revealed'],item['random']+item['exact'])


if __name__=='__main__':unittest.main()
