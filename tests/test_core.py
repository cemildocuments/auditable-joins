"""Independent correctness and finite-population coverage checks.

Run from the project root with:
    PYTHONPATH=src python -m unittest discover -s tests -v

Truth uses Python sets and exact integer/Fraction arithmetic; coverage tests
sum the probabilities of every binary sampling path on small populations.
"""
import itertools
import math
from fractions import Fraction
from functools import lru_cache
import unittest

import numpy as np

from auditable_joins.core import (
    encode, build_frame, exact_join, evaluate, LazyPermutation,
    length_frame, all_pairs_frame, select_frame,
)
from auditable_joins.inference import log_evalue, upper_count, zero_hit_min_budget


def truth_pairs(rows, p, q):
    rows = [set(row) for row in rows]
    return {
        i * len(rows) + j
        for i in range(len(rows)) for j in range(i + 1, len(rows))
        if (p + q) * len(rows[i] & rows[j]) >= p * (len(rows[i]) + len(rows[j]))
    }


def slot_triples(frame):
    """Decode all small-test slots independently, without evaluate_slots."""
    triples = []
    for k, count in enumerate(frame.counts):
        a = int(frame.anchors[k])
        for offset in range(int(count)):
            b = int(frame.posting[int(frame.starts[k]) + offset])
            triples.append((int(frame.owners[k]), min(a, b), max(a, b)))
    return triples


def exact_evalue(N, n, s, M, atom_weight):
    if not s <= M <= N - n + s:
        return None
    weight = Fraction(str(atom_weight))
    q_order = (1 - weight) / ((n + 1) * math.comb(n, s))
    if s == 0:
        q_order += weight
    likelihood = Fraction(
        math.comb(M, s) * math.comb(N - M, n - s),
        math.comb(N, n) * math.comb(n, s),
    )
    return q_order / likelihood


def binary_paths(N, M):
    for successes in itertools.combinations(range(N), M):
        path = [0] * N
        for index in successes:
            path[index] = 1
        yield path


class ReservoirTests(unittest.TestCase):
    def check_collection(self, rows, p, q):
        rec = encode(rows)
        frame = build_frame(rec, p, q)
        truth = truth_pairs(rows, p, q)
        full, _ = exact_join(frame)
        self.assertEqual(set(map(int, full)), truth)
        self.assertEqual(len(full), len(set(full)), "exact output has duplicate pairs")

        triples = slot_triples(frame)
        self.assertEqual(len(triples), frame.size)
        self.assertEqual(len(triples), len(set(triples)), "a token/pair slot is duplicated")
        for _, i, j in triples:
            a, b = len(set(rows[i])), len(set(rows[j]))
            self.assertLess(i, j)
            self.assertLessEqual(p * max(a, b), q * min(a, b))

        initial = np.array(sorted(truth)[::2], dtype=np.int64)
        labels, ids, _, _ = evaluate(frame, np.arange(frame.size), initial)
        recovered = list(map(int, ids[labels == 1]))
        self.assertEqual(set(recovered), truth - set(initial))
        self.assertEqual(len(recovered), len(set(recovered)), "positive ownership is not unique")
        self.assertEqual(int(labels.sum()), len(truth - set(initial)))

        split_triples, split_positives = [], []
        for stratum in frame.strata(4):
            split_triples.extend(slot_triples(stratum))
            y, pair_ids, _, _ = evaluate(stratum, np.arange(stratum.size), initial)
            split_positives.extend(map(int, pair_ids[y == 1]))
        self.assertEqual(sorted(split_triples), sorted(triples))
        self.assertEqual(sorted(split_positives), sorted(recovered))

        # Alternative complete populations avoid prefix-witness multiplicity.
        length = length_frame(rec, p, q)
        expected_length_pairs = {
            i * len(rows) + j
            for i in range(len(rows)) for j in range(i + 1, len(rows))
            if p * max(len(set(rows[i])), len(set(rows[j])))
            <= q * min(len(set(rows[i])), len(set(rows[j])))
        }
        length_triples = slot_triples(length)
        self.assertEqual({i * len(rows) + j for _, i, j in length_triples}, expected_length_pairs)
        self.assertEqual(len(length_triples), len(expected_length_pairs))
        all_pairs = all_pairs_frame(rec, p, q)
        self.assertEqual(all_pairs.size, len(rows) * (len(rows) - 1) // 2)
        selected, name = select_frame(frame)
        self.assertEqual(selected.size, min(frame.size, length.size))
        self.assertEqual(name, "prefix" if frame.size <= length.size else "length")
        for other in [length, all_pairs, selected]:
            output, _ = exact_join(other)
            self.assertEqual(set(map(int, output)), truth)
            y, pair_ids, _, _ = evaluate(other, np.arange(other.size), initial)
            positive = list(map(int, pair_ids[y == 1]))
            self.assertEqual(set(positive), truth - set(initial))
            self.assertEqual(len(positive), len(set(positive)))

        # A shortened candidate-generating prefix can omit true pairs but
        # must not introduce false positives after exact verification.
        short = build_frame(rec, p, q, fraction=0.25)
        candidates, _ = exact_join(short)
        self.assertTrue(set(map(int, candidates)).issubset(truth))

    def test_all_nonempty_four_token_sets_and_duplicate_records(self):
        rows = [set(combo) for size in range(1, 5)
                for combo in itertools.combinations(range(4), size)]
        rows += [{0, 1}, {0, 1}, {0, 1, 2, 3}]
        for p, q in [(1, 1), (1, 2), (2, 3), (3, 4), (4, 5), (1, 10), (9, 10)]:
            with self.subTest(threshold=(p, q)):
                self.check_collection(rows, p, q)

    def test_random_collections_rational_boundaries(self):
        rng = np.random.default_rng(10193)
        thresholds = [(1, 1), (1, 3), (2, 5), (3, 5), (2, 3), (7, 10), (9, 10)]
        for trial in range(100):
            vocabulary = int(rng.integers(3, 30))
            rows = [set(map(int, rng.choice(vocabulary, size=int(rng.integers(1, vocabulary + 1)), replace=False)))
                    for _ in range(int(rng.integers(1, 24)))]
            if trial % 3 == 0:
                rows.append(set(rows[0]))
            p, q = thresholds[trial % len(thresholds)]
            with self.subTest(trial=trial, threshold=(p, q)):
                self.check_collection(rows, p, q)

    def test_token_multiplicity_does_not_change_sets(self):
        self.check_collection([[1, 1, 2, 2], [1, 2], [2, 3, 3]], 2, 3)

    def test_empty_records_are_rejected(self):
        with self.assertRaises(ValueError):
            encode([{1}, set()])

    def test_no_candidate_slots_is_well_defined(self):
        frame = build_frame(encode([{1}, {2}, {3}]), 1, 1)
        self.assertEqual(frame.size, 0)
        self.assertEqual(frame.strata(), [])
        self.assertEqual(len(exact_join(frame)[0]), 0)
        self.assertEqual(len(evaluate(frame, [], np.array([], np.int64))[0]), 0)

    def test_lazy_permutation_exhausts_without_repeats(self):
        for size in [0, 1, 2, 3, 17, 101, 1001]:
            for seed in range(8):
                sample = LazyPermutation(size, np.random.default_rng(seed))
                chunks = []
                while sample.remaining:
                    chunks.extend(map(int, sample.take((seed + 3) * 7)))
                self.assertEqual(sorted(chunks), list(range(size)))
                self.assertEqual(len(sample.take(20)), 0)
                self.assertEqual(sample.map, {})

    def test_lazy_permutation_all_random_choice_paths_are_uniform(self):
        # Fisher-Yates draws from ranges N,N-1,...,1. Enumerating all legal
        # choices gives each of the N! permutations exactly once.
        class Choices:
            def __init__(self, values):
                self.values = iter(values)
            def integers(self, high):
                def one(bound):
                    value = next(self.values)
                    if not 0 <= value < bound:
                        raise AssertionError("illegal random choice")
                    return value
                if np.ndim(high):
                    return np.array([one(bound) for bound in high], dtype=np.int64)
                return one(high)
        for N in range(1, 7):
            outputs = []
            for choices in itertools.product(*(range(k) for k in range(N, 0, -1))):
                permutation = LazyPermutation(N, Choices(choices))
                outputs.append(tuple(map(int, permutation.take(N))))
            self.assertEqual(len(set(outputs)), math.factorial(N))


class InferenceTests(unittest.TestCase):
    def test_likelihood_ratio_matches_exact_fraction(self):
        for N in range(1, 13):
            for n in range(N + 1):
                for s in range(n + 1):
                    for M in range(s, N - n + s + 1):
                        for weight in [0, 0.5]:
                            exact = exact_evalue(N, n, s, M, weight)
                            expected = math.log(exact.numerator) - math.log(exact.denominator)
                            self.assertAlmostEqual(log_evalue(N, n, s, M, weight), expected, places=11)

    def test_binary_search_matches_full_exact_integer_search(self):
        for N in range(1, 22):
            for n in range(N + 1):
                for s in range(n + 1):
                    for weight in [0, 0.5]:
                        for delta in [0.01, 0.05, 0.2]:
                            accepted = [M for M in range(s, N - n + s + 1)
                                        if exact_evalue(N, n, s, M, weight) <= 1 / Fraction(str(delta))]
                            actual = upper_count(N, n, s, delta, weight)
                            self.assertGreaterEqual(actual, max(accepted))
                            self.assertLessEqual(log_evalue(N, n, s, actual, weight), math.log(1 / delta) + 2e-6)

    def test_anytime_upper_coverage_by_exhaustive_path_probability(self):
        @lru_cache(None)
        def U(N, n, s, delta, weight):
            return upper_count(N, n, s, delta, weight)
        for weight in [0, 0.5]:
            for delta in [0.01, 0.05, 0.2, 0.5]:
                for N in range(1, 11):
                    for M in range(N + 1):
                        failures = 0
                        for path in binary_paths(N, M):
                            s, running = 0, N
                            failed = False
                            for n, y in enumerate(path, 1):
                                s += y
                                running = min(running, U(N, n, s, delta, weight))
                                if running < M:
                                    failed = True
                            failures += failed
                        probability = Fraction(failures, math.comb(N, M))
                        self.assertLessEqual(probability, Fraction(str(delta)),
                                             (N, M, delta, weight, float(probability)))

    def test_adaptive_two_stratum_repair_coverage_exhaustively(self):
        # Scheduling depends on observed positives and current confidence
        # widths. The two hidden population orders are independently uniform.
        sizes, delta, F = [4, 5], 0.2, 3
        cache = {}
        for M0 in range(sizes[0] + 1):
            for M1 in range(sizes[1] + 1):
                failures = 0
                total = math.comb(sizes[0], M0) * math.comb(sizes[1], M1)
                for path0 in binary_paths(sizes[0], M0):
                    for path1 in binary_paths(sizes[1], M1):
                        paths, ns, ss, us = [path0, path1], [0, 0], [0, 0], sizes.copy()
                        failed = False
                        for _ in range(sum(sizes)):
                            available = [h for h in range(2) if ns[h] < sizes[h]]
                            h = max(available, key=lambda j: ((us[j] - ss[j] + 1) / (ns[j] + 1)
                                                             + 0.3 * ss[1-j], -j))
                            ss[h] += paths[h][ns[h]]
                            ns[h] += 1
                            key = (sizes[h], ns[h], ss[h])
                            if key not in cache:
                                cache[key] = upper_count(*key, delta / 2, 0.5)
                            us[h] = min(us[h], cache[key])
                            returned = F + sum(ss)
                            lower = Fraction(returned, F + sum(us))
                            true_recall = Fraction(returned, F + M0 + M1)
                            failed |= lower > true_recall
                        failures += failed
                        self.assertEqual(us, [M0, M1])
                        self.assertEqual(F + sum(ss), F + M0 + M1)
                self.assertLessEqual(Fraction(failures, total), Fraction(str(delta)))

    def test_zero_hit_budget_is_exact_and_has_one_miss_census_limit(self):
        for N in range(1, 51):
            for max_misses in [0, 1, 3, N // 2, N]:
                for delta in [0.01, 0.05, 0.2]:
                    m = max_misses + 1
                    actual = zero_hit_min_budget(N, max_misses, delta)
                    if m > N:
                        self.assertEqual(actual, 0)
                        continue
                    exact = next(n for n in range(N + 1)
                                 if Fraction(math.comb(N-m, n) if n <= N-m else 0,
                                             math.comb(N, n)) <= Fraction(str(delta)))
                    self.assertEqual(actual, exact)
        self.assertEqual(zero_hit_min_budget(1000, 0, 0.05), 950)

    def test_atom_improves_zero_discovery_upper_bounds(self):
        improved = False
        for N in [100, 1000, 10000]:
            for n in [10, 50, min(500, N)]:
                if n > N:
                    continue
                uniform = upper_count(N, n, 0, 0.05, 0)
                atom = upper_count(N, n, 0, 0.05, 0.5)
                self.assertLessEqual(atom, uniform)
                improved |= atom < uniform
        self.assertTrue(improved)

    def test_large_population_roots_are_conservative_against_exact_arithmetic(self):
        # Integer-combination/Fraction comparisons avoid log-gamma cancellation.
        for N in [10**6, 10**9, 10**12]:
            for n in [17, 100]:
                for s in [0, 1, n // 2, n]:
                    for weight in [0, 0.5]:
                        delta = Fraction(1, 20)
                        center = min(N - n + s, max(s, ((N + 1) * s) // n))
                        lo, hi = center, N - n + s
                        while lo < hi:
                            mid = (lo + hi + 1) // 2
                            if exact_evalue(N, n, s, mid, weight) <= 1 / delta:
                                lo = mid
                            else:
                                hi = mid - 1
                        computed = upper_count(N, n, s, float(delta), weight)
                        self.assertGreaterEqual(computed, lo, (N, n, s, weight, computed, lo))
                        self.assertLessEqual(computed, N - n + s)

    def test_invalid_states_are_rejected(self):
        for args in [(10, 11, 0, .05), (10, 1, 2, .05), (10, 1, 0, 0),
                     (10, 1, 0, 1), (10, 1, 0, .05, 1), (10, 1, 0, .05, -.1)]:
            with self.assertRaises(ValueError):
                upper_count(*args)


if __name__ == "__main__":
    unittest.main(verbosity=2)
