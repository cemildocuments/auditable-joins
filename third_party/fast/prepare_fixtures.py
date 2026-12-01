#!/usr/bin/env python3
"""Deterministically reproduce the native-baseline correctness fixtures."""
from pathlib import Path
import argparse
import random

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, default=Path('fixtures'))
    a = p.parse_args()
    rng = random.Random(20261201)
    fixtures = {'boundaries':[set(range(1,k+1)) for k in range(1,31)]+[{1,2,3},{1,2,3},{7,9},{12345}]}
    fixtures['random_sparse'] = [set(rng.sample(range(1,250),rng.randint(1,40))) for _ in range(350)]
    centres = [set(rng.sample(range(1,180),30)) for _ in range(10)]
    clustered = []
    for i in range(350):
        row = set(centres[i % 10])
        for _ in range(rng.randrange(7)):
            row.discard(rng.choice(sorted(row)))
            row.add(rng.randrange(1,180))
        clustered.append(row)
    fixtures['clustered'] = clustered
    for name in ['retail','kosarak','accidents','pumsb','enron','kos','nips','online_retail']:
        lines = (a.data_dir/(name+'.sets')).read_text().splitlines()
        ids = sorted(rng.sample(range(len(lines)), min(300,len(lines))))
        fixtures[name] = [set(map(int,lines[i].split())) for i in ids]
    a.out_dir.mkdir(parents=True,exist_ok=True)
    for name,rows in fixtures.items():
        (a.out_dir/(name+'.sets')).write_text(''.join(' '.join(map(str,sorted(row)))+'\n' for row in rows))

if __name__ == '__main__':
    main()
