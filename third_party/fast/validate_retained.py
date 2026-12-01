#!/usr/bin/env python3
"""Independent rational brute-force oracle for retained FAST outputs."""
from pathlib import Path
from fractions import Fraction
import argparse
import hashlib
import json
import subprocess

def fnv1a64(values):
    checksum = 14695981039346656037
    for value in values:
        for byte in int(value).to_bytes(8, 'little'):
            checksum = ((checksum ^ byte) * 1099511628211) & ((1 << 64) - 1)
    return checksum

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary', type=Path, required=True)
    p.add_argument('--fixtures', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--plans', nargs='+', choices=['portfolio','prefix','palloc','full','partition'], default=['portfolio'])
    a = p.parse_args()
    results = []
    for path in sorted(a.fixtures.glob('*.sets')):
        if path.stem == 'smoke':
            continue
        sets = [set(map(int, line.split())) for line in path.read_text().splitlines()]
        for threshold in ('0.5', '0.7', '0.9'):
            f = Fraction(threshold)
            expected = [i*len(sets)+j for i,x in enumerate(sets) for j,y in enumerate(sets)
                        if i<j and len(x & y)*f.denominator >= f.numerator*len(x | y)]
            expected_hash = fnv1a64(expected)
            exclusions = {'portfolio':['partition'],'prefix':['partition','palloc'],
                          'palloc':['partition','prefix-signature'],'full':[],
                          'partition':['prefix-signature','palloc']}
            for plan in a.plans:
                command = [str(a.binary.resolve()), '-f', str(path), '-d', 'set', '-s', 'jaccard',
                           '-t', threshold, '-m', 'time-static', '-i', '0.2']
                if exclusions[plan]:
                    command += ['-x', *exclusions[plan]]
                proc = subprocess.run(command, capture_output=True, text=True, check=True)
                output = json.loads(proc.stdout)
                result = dict(fixture=path.name, input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                              n=len(sets), threshold=threshold, plan=plan, expected_count=len(expected),
                              observed_count=output['retained_output']['count'],
                              expected_fnv1a64_le=expected_hash,
                              observed_fnv1a64_le=output['retained_output']['fnv1a64_le'])
                result['passed'] = result['expected_count'] == result['observed_count'] and result['expected_fnv1a64_le'] == result['observed_fnv1a64_le']
                assert result['observed_count'] == output['global_statistics']['result_size']
                results.append(result)
                print(json.dumps(result), flush=True)
    a.output.write_text(json.dumps({'cases':results, 'passed':all(r['passed'] for r in results)}, indent=2)+'\n')
    assert all(r['passed'] for r in results)

if __name__ == '__main__':
    main()
