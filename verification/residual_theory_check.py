"""Independent exhaustive checks of residual-prefix ownership identities."""
from itertools import combinations
from fractions import Fraction
from pathlib import Path
import json
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=Path('results/verification/residual_theory_check.json'),
                        help='Destination for the JSON verification report.')
    args = parser.parse_args()
    sets = [tuple(i for i in range(7) if mask & (1 << i)) for mask in range(1, 1 << 7)]
    checked = 0
    positive_cases = 0
    residual_cases = 0
    for p, q in [(1, 2), (2, 3), (7, 10), (9, 10), (1, 1)]:
        for i, j in combinations(range(len(sets)), 2):
            a, b = sets[i], sets[j]
            la, lb = len(a), len(b)
            pa = la - (p * la + q - 1) // q + 1
            pb = lb - (p * lb + q - 1) // q + 1
            full = set(a[:pa]) & set(b[:pb])
            is_true = q * len(set(a) & set(b)) >= p * len(set(a) | set(b))
            if is_true:
                assert full
            for ca in sorted(set([0, 1, (pa + 1) // 2, pa])):
                for cb in sorted(set([0, 1, (pb + 1) // 2, pb])):
                    short_common = set(a[:ca]) & set(b[:cb])
                    if full:
                        owner = min(full)
                        assert bool(short_common) == (owner in a[:ca] and owner in b[:cb])
                    else:
                        assert not short_common
                    survivors = []
                    for token in full:
                        if token in a[:ca] and token in b[:cb]:
                            continue
                        # Both independent positional inequalities, with zero-based positions.
                        ra, rb = a.index(token), b.index(token)
                        need = (p * (la + lb) + p + q - 1) // (p + q)
                        if min(la-ra, lb-rb) < need:
                            continue
                        # Anchor-side length cap is algebraically equivalent.
                        assert lb <= ((p+q) * (la-ra)) // p - la
                        assert la <= ((p+q) * (lb-rb)) // p - lb
                        survivors.append(token)
                    owner_count = sum(token == min(full) for token in survivors) if full else 0
                    if is_true:
                        positive_cases += 1
                        expected = int(not short_common)
                        assert owner_count == expected
                        residual_cases += expected
                    checked += 1

    report = {'universe_size': 7, 'nonempty_sets': len(sets),
              'thresholds': ['1/2', '2/3', '7/10', '9/10', '1'],
              'pair_cutpoint_cases': checked, 'qualifying_pair_cutpoint_cases': positive_cases,
              'residual_qualifying_pair_cases': residual_cases, 'failures': 0}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
