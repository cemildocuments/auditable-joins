"""Exact-rational design check of interleaved random and deterministic reveals.

This is independent of the production implementation. The finite population is
fixed. Only a random action branches, uniformly over unseen item identifiers.
"""
from fractions import Fraction
from math import comb
from functools import lru_cache
from pathlib import Path
import json
import argparse

@lru_cache(None)
def mixture(k, s):
    return Fraction(int(s == 0), 2) + Fraction(1, 2*(k+1)*comb(k,s))

def action(policy, remaining, seen, random_s, last_label):
    if policy == 'alternating':
        return 'random' if seen % 2 == 0 else 'exact'
    if policy == 'feedback':
        return 'exact' if seen and last_label == 1 else 'random'
    if policy == 'prefix_then_random':
        return 'exact' if seen < 2 else 'random'
    if policy == 'random_then_exact':
        return 'random' if seen < 2 else 'exact'
    if policy == 'mostly_exact':
        return 'random' if seen % 3 == 0 else 'exact'
    raise ValueError(policy)

def one_population(labels, policy):
    N = len(labels)
    M = sum(labels)
    thresholds = [Fraction(20), Fraction(5), Fraction(2)]
    risk = [Fraction(0) for _ in thresholds]
    leaves = 0
    boundaries = 0
    def visit(remaining, total_s, k, random_s, e, max_e, probability, last):
        nonlocal leaves, boundaries
        seen = N-len(remaining)
        # Full-label feasibility must always contain the true count.
        assert total_s <= M <= N-(seen-total_s)
        max_e = max(max_e, e)
        if not remaining:
            leaves += 1
            for i, boundary in enumerate(thresholds):
                if max_e >= boundary:
                    risk[i] += probability
            return
        if action(policy, remaining, seen, random_s, last) == 'exact':
            # A fixed identifier priority can be arbitrarily associated with labels.
            item = min(remaining)
            y = labels[item]
            visit(tuple(i for i in remaining if i != item), total_s+y,
                  k, random_s, e, max_e, probability, y)
            return
        p = Fraction(M-total_s, len(remaining))
        q0 = mixture(k+1,random_s)/mixture(k,random_s)
        q1 = mixture(k+1,random_s+1)/mixture(k,random_s)
        assert q0 + q1 == 1
        conditional_factor_mean = (q0 if p < 1 else 0) + (q1 if p > 0 else 0)
        assert conditional_factor_mean <= 1
        if p in (0,1):
            boundaries += 1
        for item in remaining:
            y = labels[item]
            py = p if y else 1-p
            assert py > 0
            qy = q1 if y else q0
            visit(tuple(i for i in remaining if i != item), total_s+y,
                  k+1, random_s+y, e*qy/py, max_e,
                  probability/len(remaining), y)
    visit(tuple(range(N)),0,0,0,Fraction(1),Fraction(1),Fraction(1),0)
    for r, boundary in zip(risk, thresholds):
        assert r <= 1/boundary, (labels, policy, r, boundary)
    return risk, leaves, boundaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=Path('results/verification/hybrid_theory_check.json'),
                        help='Destination for the JSON verification report.')
    args = parser.parse_args()
    report = {'policies': {}, 'exact_population_policy_cases':0, 'paths':0,
              'support_boundary_nodes':0, 'failures':0}
    for policy in ['alternating','feedback','prefix_then_random','random_then_exact','mostly_exact']:
        worst = [Fraction(0),Fraction(0),Fraction(0)]
        for N in range(1,8):
            for mask in range(1 << N):
                labels = tuple(int(bool(mask & (1 << i))) for i in range(N))
                risk, leaves, boundaries = one_population(labels,policy)
                worst = [max(a,b) for a,b in zip(worst,risk)]
                report['exact_population_policy_cases'] += 1
                report['paths'] += leaves
                report['support_boundary_nodes'] += boundaries
        report['policies'][policy] = {str(delta):{'worst_risk':float(risk),'exact':str(risk)}
                                    for delta,risk in zip([.05,.2,.5],worst)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
