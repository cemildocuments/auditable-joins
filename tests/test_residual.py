"""Independent set-arithmetic oracles for residual prefix partitions."""
import unittest
import numpy as np
try:
    from auditable_joins.residual import (native_encode,native_frame,native_partition,
        native_join,evaluate_residual,evaluate_sorted,evaluate_sequential)
except ImportError:
    from residual import (native_encode,native_frame,native_partition,native_join,
        evaluate_residual,evaluate_sorted,evaluate_sequential)


def exact_pairs(rows,p,q):
    sets=[set(x) for x in rows];n=len(rows)
    return {i*n+j for i in range(n) for j in range(i+1,n)
            if q*len(sets[i]&sets[j])>=p*len(sets[i]|sets[j])}


class ResidualTests(unittest.TestCase):
    def test_independent_partition_oracles(self):
        rng=np.random.default_rng(526421)
        for fixture in range(20):
            rows=[sorted(rng.choice(30,size=int(rng.integers(1,25)),replace=False).tolist()) for _ in range(20)]
            rows+=rows[:5]
            rec=native_encode(rows)
            for p,q in [(1,3),(1,2),(7,10),(9,10),(1,1)]:
                truth=exact_pairs(rows,p,q)
                for fraction in [.25,.5,.75,1.]:
                    for positional in [False,True]:
                        with self.subTest(fixture=fixture,p=p,q=q,f=fraction,positional=positional):
                            fi,fr=native_partition(rec,p,q,fraction,positional)
                            initial=set(native_join(fi)[0].tolist());missing=set(native_join(fr)[0].tolist())
                            self.assertFalse(initial&missing)
                            self.assertEqual(initial|missing,truth)
                            short=[set(rec.tokens[rec.offsets[i]:rec.offsets[i]+fi.prefix[i]]) for i in range(rec.n)]
                            expected={pair for pair in truth if short[pair//rec.n]&short[pair%rec.n]}
                            self.assertEqual(initial,expected)
                            full=native_frame(rec,p,q,positional=positional)
                            self.assertEqual(fi.size+fr.size,full.size)
                            self.assertEqual(set(native_join(full)[0].tolist()),truth)
                            self.assertLessEqual(len(missing),fr.size)
                            bound=len(initial)/(len(initial)+fr.size) if len(initial)+fr.size else 1.
                            recall=len(initial)/len(truth) if truth else 1.
                            self.assertLessEqual(bound,recall+1e-15)

    def test_slot_unranking_and_ranges(self):
        rng=np.random.default_rng(724991)
        for fixture in range(25):
            rows=[sorted(rng.choice(18,size=int(rng.integers(2,16)),replace=False).tolist()) for _ in range(35)]
            rec=native_encode(rows);fi,fr=native_partition(rec,1,2,.5)
            expected=exact_pairs(rows,1,2)-set(native_join(fi)[0].tolist())
            counts={}
            for block in range(len(fr.counts)):
                i=int(fr.anchors[block]);t=int(fr.owners[block])
                for j in fr.posting[fr.starts[block]:fr.starts[block]+fr.counts[block]]:
                    j=int(j);pair=min(i,j)*rec.n+max(i,j)
                    pi=rec.tokens[rec.offsets[i]:rec.offsets[i]+fr.prefix[i]]
                    pj=rec.tokens[rec.offsets[j]:rec.offsets[j]+fr.prefix[j]]
                    common=set(pi)&set(pj)
                    if pair in expected and common and min(common)==t:counts[pair]=counts.get(pair,0)+1
            self.assertEqual(counts,{pair:1 for pair in expected})
            slots=np.arange(fr.size,dtype=np.int64)
            plain=evaluate_residual(fr,slots);ordered=evaluate_sorted(fr,slots)
            self.assertEqual(set(plain[1][plain[0]==1].tolist()),expected)
            for a,b in zip(plain,ordered):np.testing.assert_equal(a,b)
            for start in range(0,fr.size,37):
                stop=min(fr.size,start+37);chunk=evaluate_sequential(fr,start,stop)
                np.testing.assert_equal(chunk[0],plain[0][start:stop])
                np.testing.assert_equal(chunk[1],plain[1][start:stop])
            chosen=np.sort(rng.choice(fr.size,min(fr.size,55),replace=False)) if fr.size else slots
            a=evaluate_residual(fr,chosen);b=evaluate_sorted(fr,chosen)
            for x,y in zip(a,b):np.testing.assert_equal(x,y)

    def test_guard_against_incomplete_residual(self):
        rec=native_encode([[1,2],[1,2,3]])
        with self.assertRaises(ValueError):native_frame(rec,1,2,fraction=.5,residual_fraction=.5)
        with self.assertRaises(ValueError):native_partition(rec,1,2,fraction=0)
        _,frame=native_partition(rec,1,2)
        with self.assertRaises(ValueError):evaluate_sorted(frame,[-1])
        with self.assertRaises(ValueError):evaluate_sequential(frame,0,frame.size+1)

    def test_encoding_numeric_order_and_large_identifiers(self):
        for rows in [[[2,10],[2,8],[8,10]],[[-10,7],[7,10**12],[-10,10**12]]]:
            rec=native_encode(rows)
            counts={v:sum(v in row for row in rows) for row in rows for v in row}
            ranks={v:i for i,v in enumerate(sorted(counts,key=lambda v:(counts[v],v)))}
            for i,row in enumerate(rows):
                self.assertEqual(rec.tokens[rec.offsets[i]:rec.offsets[i+1]].tolist(),sorted(ranks[v] for v in row))


if __name__=='__main__':unittest.main()
