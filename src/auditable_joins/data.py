"""Deterministic data reading; preprocessing never uses join outcomes."""
import gzip
from pathlib import Path
import numpy as np


def load_rows(path, max_records=None, seed=20261201):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path,"rt") as f:
        if path.name.startswith("docword."):
            n = int(f.readline()); f.readline(); f.readline()
            rows = [[] for _ in range(n)]
            for line in f:
                i,t,c = map(int,line.split())
                rows[i-1].append(t)
        else:
            rows = [list(map(int,line.split())) for line in f]
    rows = [sorted(set(r)) for r in rows if r]
    if max_records and len(rows)>max_records:
        indices = np.sort(np.random.default_rng(seed).choice(len(rows),max_records,replace=False))
        rows = [rows[i] for i in indices]
    return rows
