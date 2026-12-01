"""Implicit, length-compatible prefix reservoirs for exact Jaccard joins.

All thresholds are rational integers p/q. Record duplicates are retained;
duplicate items within a record are removed. Pair identifiers are i*n+j.
"""
from dataclasses import dataclass
from collections import Counter, defaultdict
import math
import numpy as np
from numba import njit
from numba.typed import Dict
from numba import types


@dataclass
class Records:
    tokens: np.ndarray
    offsets: np.ndarray
    lengths: np.ndarray
    n: int


def encode(rows):
    rows = [set(r) for r in rows]
    if any(not r for r in rows):
        raise ValueError("Empty records must be removed explicitly before encoding")
    counts = Counter(t for r in rows for t in r)
    order = {t: i for i, t in enumerate(sorted(counts, key=lambda x: (counts[x], str(x))))}
    lengths = np.array([len(r) for r in rows], dtype=np.int64)
    offsets = np.r_[0, np.cumsum(lengths)].astype(np.int64)
    tokens = np.concatenate([np.array(sorted(order[t] for t in r), np.int32) for r in rows])
    return Records(tokens, offsets, lengths, len(rows))


@dataclass
class Frame:
    records: Records
    prefix: np.ndarray
    posting: np.ndarray
    starts: np.ndarray
    counts: np.ndarray
    owners: np.ndarray
    anchors: np.ndarray
    cumulative: np.ndarray
    p: int
    q: int

    @property
    def size(self):
        return int(self.cumulative[-1]) if len(self.cumulative) else 0

    def subset(self, blocks):
        blocks = np.asarray(blocks, dtype=np.int64)
        counts = self.counts[blocks]
        return Frame(self.records, self.prefix, self.posting,
                     self.starts[blocks], counts, self.owners[blocks],
                     self.anchors[blocks], np.cumsum(counts), self.p, self.q)

    def strata(self, h=4):
        """Partition contiguous owner-token ranges into near-equal slot mass.

        Blocks, not individual pairs, determine the partition; labels play no role.
        A large block can make masses unequal. Empty strata are omitted.
        """
        if not self.size:
            return []
        cuts = np.unique(np.r_[0, np.searchsorted(self.cumulative,
                         np.arange(1, h) * self.size / h, side="right"), len(self.counts)])
        return [self.subset(np.arange(a, b)) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]


def build_frame(rec, p, q, fraction=1.0):
    if not (0 < p <= q):
        raise ValueError("Require 0 < p <= q")
    prefix = rec.lengths - (p * rec.lengths + q - 1) // q + 1
    prefix = np.maximum(1, np.ceil(prefix * fraction).astype(np.int64))
    postings = defaultdict(list)
    for i in range(rec.n):
        for t in rec.tokens[rec.offsets[i]:rec.offsets[i] + prefix[i]]:
            postings[int(t)].append(i)
    posting, starts, counts, owners, anchors = [], [], [], [], []
    for t in sorted(postings):
        ids = np.array(sorted(postings[t], key=lambda i: (int(rec.lengths[i]), i)), dtype=np.int64)
        lens = rec.lengths[ids]
        ends = np.searchsorted(lens, (q * lens) // p, side="right")
        base = len(posting)
        posting.extend(ids)
        for j in np.flatnonzero(ends > np.arange(len(ids)) + 1):
            starts.append(base + j + 1)
            counts.append(int(ends[j] - j - 1))
            owners.append(t)
            anchors.append(int(ids[j]))
    arrays = [np.asarray(x, dtype=np.int64) for x in (posting, starts, counts, owners, anchors)]
    return Frame(rec, prefix, *arrays, np.cumsum(arrays[2]), p, q)


@njit(cache=True)
def owner_is(tokens, offsets, prefix, i, j, owner):
    a, b = offsets[i], offsets[j]
    ae, be = a + prefix[i], b + prefix[j]
    while a < ae and b < be:
        if tokens[a] == tokens[b]:
            return tokens[a] == owner
        if tokens[a] < tokens[b]:
            a += 1
        else:
            b += 1
    return False


@njit(cache=True)
def qualifies(tokens, offsets, lengths, i, j, p, q):
    needed = (p * (lengths[i] + lengths[j]) + p + q - 1) // (p + q)
    a, b = offsets[i], offsets[j]
    ae, be = offsets[i+1], offsets[j+1]
    count = 0
    while a < ae and b < be:
        if count + min(ae-a, be-b) < needed:
            return False
        if tokens[a] == tokens[b]:
            count += 1
            if count >= needed:
                return True
            a += 1
            b += 1
        elif tokens[a] < tokens[b]:
            a += 1
        else:
            b += 1
    return False


@njit(cache=True)
def contains(sorted_ids, value):
    pos = np.searchsorted(sorted_ids, value)
    return pos < len(sorted_ids) and sorted_ids[pos] == value


@njit(cache=True)
def scan_blocks(tokens, offsets, lengths, prefix, posting, starts, counts,
                owners, anchors, p, q, n):
    result = []
    verified = 0
    for block in range(len(counts)):
        i, owner = anchors[block], owners[block]
        for pos in range(starts[block], starts[block] + counts[block]):
            j = posting[pos]
            if owner < 0 or owner_is(tokens, offsets, prefix, i, j, owner):
                verified += 1
                if qualifies(tokens, offsets, lengths, i, j, p, q):
                    result.append(min(i, j)*n+max(i, j))
    return np.array(result, dtype=np.int64), verified


def exact_join(frame):
    r = frame.records
    pairs, ver = scan_blocks(r.tokens, r.offsets, r.lengths, frame.prefix, frame.posting,
                            frame.starts, frame.counts, frame.owners, frame.anchors,
                            frame.p, frame.q, r.n)
    return np.sort(pairs), int(ver)


@njit(cache=True)
def evaluate_slots(slots, cumulative, starts, owners, anchors, posting,
                   tokens, offsets, lengths, prefix, n, p, q, initial):
    y = np.zeros(len(slots), dtype=np.int8)
    ids = np.full(len(slots), -1, dtype=np.int64)
    verified = 0
    owner_checks = 0
    for z in range(len(slots)):
        block = np.searchsorted(cumulative, slots[z], side="right")
        before = cumulative[block-1] if block else 0
        i = anchors[block]
        j = posting[starts[block] + slots[z] - before]
        pair = min(i,j)*n+max(i,j)
        if contains(initial, pair):
            continue
        owner_checks += 1
        if owners[block] >= 0 and not owner_is(tokens, offsets, prefix, i, j, owners[block]):
            continue
        verified += 1
        if qualifies(tokens, offsets, lengths, i, j, p, q):
            y[z] = 1
            ids[z] = pair
    return y, ids, verified, owner_checks


def evaluate(frame, slots, initial):
    r = frame.records
    return evaluate_slots(np.asarray(slots, np.int64), frame.cumulative, frame.starts,
              frame.owners, frame.anchors, frame.posting, r.tokens, r.offsets,
              r.lengths, frame.prefix, r.n, frame.p, frame.q, initial)


def all_pairs_frame(rec, p, q):
    """Unfiltered pair population, for an audit-frame ablation."""
    anchors = np.arange(rec.n-1,dtype=np.int64)
    counts = rec.n-1-anchors
    return Frame(rec,rec.lengths,np.arange(rec.n,dtype=np.int64),anchors+1,
                 counts,np.full(rec.n-1,-1,dtype=np.int64),anchors,np.cumsum(counts),p,q)


def length_frame(rec, p, q):
    """A second complete frame with one slot per length-compatible pair."""
    posting = np.lexsort((np.arange(rec.n),rec.lengths)).astype(np.int64)
    lens = rec.lengths[posting]
    end = np.searchsorted(lens,(q*lens)//p,side="right")
    positions = np.flatnonzero(end > np.arange(rec.n)+1)
    counts = end[positions]-positions-1
    return Frame(rec,rec.lengths,posting,positions+1,counts,
                 np.full(len(positions),-1,dtype=np.int64),posting[positions],np.cumsum(counts),p,q)


def select_frame(prefix_frame):
    """Choose the smaller complete frame using unlabeled index counts only."""
    length = length_frame(prefix_frame.records,prefix_frame.p,prefix_frame.q)
    return (prefix_frame,"prefix") if prefix_frame.size <= length.size else (length,"length")


@njit(cache=True)
def brute_force(tokens, offsets, lengths, n, p, q):
    result = []
    for i in range(n):
        for j in range(i+1, n):
            if qualifies(tokens, offsets, lengths, i, j, p, q):
                result.append(i*n+j)
    return np.array(result, dtype=np.int64)


class LazyPermutation:
    """Exact Fisher--Yates sampling without replacement in O(draws) memory."""
    def __init__(self, size, rng):
        self.remaining = int(size)
        self.map = Dict.empty(key_type=types.int64, value_type=types.int64)
        self.rng = rng

    def take(self, count):
        size = min(int(count), self.remaining)
        draws = self.rng.integers(self.remaining - np.arange(size, dtype=np.int64))
        result = _shuffle_batch(draws, self.remaining, self.map)
        self.remaining -= size
        return result


@njit(cache=True)
def _shuffle_batch(draws, remaining, mapping):
    result = np.empty(len(draws), dtype=np.int64)
    for i in range(len(draws)):
        j = draws[i]
        result[i] = mapping.get(j, j)
        last = remaining-i-1
        if j != last:
            mapping[j] = mapping.get(last,last)
        if last in mapping:
            del mapping[last]
    return result
