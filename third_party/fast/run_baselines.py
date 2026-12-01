#!/usr/bin/env python3
"""Frozen native FAST experiments with streaming and retained output contracts."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(key, '1')
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE_COMMIT = '3722c056e5f0c60d12711597f9fef04f82ff0259'
DATASETS = ['retail', 'accidents', 'kosarak', 'pumsb', 'enron', 'kos', 'nips', 'online_retail']
SEED = 20261201

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')

def prepare(args):
    """All predeclared workloads; sample rows before distinct-record filtering."""
    jobs = [(d, 5000, p, 'main', False) for d in DATASETS for p in (5, 7, 9)]
    for d, sizes in [('retail', [10000, 20000, 50000, 88162]),
                     ('kosarak', [10000, 20000, 50000, 100000]),
                     ('enron', [10000, 20000, 39861]),
                     ('accidents', [10000, 20000, 50000, 100000]),
                     ('pumsb', [10000, 20000, 49046])]:
        jobs += [(d, n, 7, 'scale', False) for n in sizes]
    jobs += [(d, 5000, 7, 'distinct', True) for d in DATASETS]
    inputs, workloads = {}, []
    for dataset in DATASETS:
        source = args.data_dir / (dataset + '.sets')
        with source.open() as stream:
            full = [sorted(set(map(int, line.split()))) for line in stream]
        full = [row for row in full if row]
        source_hash = digest(source)
        for name, requested, p, suite, distinct in (j for j in jobs if j[0] == dataset):
            key = (name, requested, distinct)
            if key not in inputs:
                if requested < len(full):
                    idx = np.sort(np.random.default_rng(SEED).choice(len(full), requested, replace=False))
                    rows = [full[i] for i in idx]
                else:
                    rows = full
                if distinct:
                    rows = list(dict.fromkeys(tuple(row) for row in rows))
                variant = '_distinct' if distinct else ''
                path = args.out_dir / 'inputs' / f'{name}_n{len(rows)}{variant}.sets'
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(''.join(' '.join(map(str, row)) + '\n' for row in rows))
                inputs[key] = dict(dataset=name, n=len(rows), requested=requested,
                                   input=str(path.relative_to(args.out_dir)), input_sha256=digest(path),
                                   source_sha256=source_hash, distinct=distinct, sample_seed=SEED)
            record = dict(inputs[key])
            record.update(p=p, q=10, tau=p/10, suite=suite)
            record['workload'] = f'{name}_n{record["n"]}_t{p}-10' + ('_distinct' if distinct else '')
            workloads.append(record)
    protocol = dict(version=2, source_commit=SOURCE_COMMIT, sample_seed=SEED,
                    main_workloads=24, scale_workloads=18, distinct_workloads=8,
                    output_contracts=['streaming', 'retained-sorted'],
                    plans=['portfolio', 'prefix', 'palloc'], workloads=workloads)
    save(args.out_dir / 'protocol.json', protocol)
    print(json.dumps({key: protocol[key] for key in ('main_workloads', 'scale_workloads', 'distinct_workloads')}))

def measured(command, timeout):
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        start = time.perf_counter()
        proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=err)
        timed_out = False
        while True:
            pid, status, usage = os.wait4(proc.pid, os.WNOHANG)
            if pid:
                break
            if time.perf_counter() - start > timeout:
                timed_out = True
                proc.kill()
                _, status, usage = os.wait4(proc.pid, 0)
                break
            time.sleep(0.02)
        elapsed = time.perf_counter() - start
        proc.returncode = os.waitstatus_to_exitcode(status)
        out.seek(0); err.seek(0)
        stdout, stderr = out.read().decode(), err.read().decode()
    return (json.loads(stdout) if proc.returncode == 0 else None), stderr, elapsed, usage, proc.returncode, timed_out

def benchmark(args):
    protocol = json.loads((args.out_dir / 'protocol.json').read_text())
    jobs = [w for w in protocol['workloads'] if (not args.suite or w['suite'] in args.suite)
            and (not args.workload or w['workload'] in args.workload)]
    binary = args.binary.resolve()
    exclusions = {'portfolio': ['partition'], 'prefix': ['partition', 'palloc'],
                  'palloc': ['partition', 'prefix-signature'],
                  'full': [], 'partition': ['prefix-signature', 'palloc']}
    # Fixed pseudorandom ordering avoids systematic direction from thermal drift.
    schedule = [(w, plan, rep) for w in jobs for plan in args.plans for rep in range(args.repetitions)]
    np.random.default_rng(92741).shuffle(schedule)
    for w, plan, rep in schedule:
        path = args.out_dir / w['input']
        if digest(path) != w['input_sha256']:
            raise ValueError('Input checksum mismatch: ' + str(path))
        output = args.out_dir / 'results' / args.contract / plan / (w['workload'] + f'_r{rep}.json')
        if output.exists() and args.resume:
            continue
        command = [str(binary), '-f', str(path), '-d', 'set', '-s', 'jaccard', '-t', str(w['tau']),
                   '-m', 'time-static', '-i', '0.2']
        if exclusions[plan]:
            command += ['-x', *exclusions[plan]]
        command += ['-l', 'ASJ-v2']
        result, stderr, elapsed, usage, exitcode, timed_out = measured(command, args.timeout)
        if result is None:
            failure = dict(w, plan=plan, rep=rep, contract=args.contract, status='timeout' if timed_out else 'failed',
                           timeout_seconds=args.timeout, exit_code=exitcode, subprocess_wall_seconds=elapsed,
                           peak_rss_bytes=int(usage.ru_maxrss * (1 if sys.platform == 'darwin' else 1024)),
                           stderr=stderr, binary_sha256=digest(binary))
            save(output, failure)
            print(json.dumps({k:failure[k] for k in ('workload','plan','rep','contract','status')}), flush=True)
            continue
        base = result['meta']['build']['commit_sha1']
        if not base.startswith(SOURCE_COMMIT):
            raise ValueError('Unexpected baseline base revision: ' + base)
        count = int(result['global_statistics']['result_size'])
        retained = result.get('retained_output')
        if args.contract == 'retained-sorted' and (retained is None or retained['count'] != count):
            raise ValueError('Retained output contract mismatch')
        record = dict(w, plan=plan, rep=rep, contract=args.contract, status='complete', source_commit=SOURCE_COMMIT,
                      output_patch_sha256=digest(ROOT/'FAST-retained-output.patch') if args.contract == 'retained-sorted' else None,
                      binary_sha256=digest(binary), timing=result['timing'],
                      total_seconds=sum(result['timing'].get(k, 0.) for k in ('build_time', 'join_time')),
                      subprocess_wall_seconds=elapsed, result_count=count, retained_output=retained,
                      peak_rss_bytes=int(usage.ru_maxrss * (1 if sys.platform == 'darwin' else 1024)),
                      user_cpu_seconds=usage.ru_utime, system_cpu_seconds=usage.ru_stime,
                      stderr=stderr, author_output=result)
        save(output, record)
        print(json.dumps({k: record[k] for k in ['workload', 'plan', 'rep', 'contract', 'result_count', 'total_seconds']}), flush=True)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=['prepare', 'benchmark'], default='prepare')
    p.add_argument('--data-dir', type=Path, default=Path('data/prepared'))
    p.add_argument('--out-dir', type=Path, default=ROOT)
    p.add_argument('--binary', type=Path)
    p.add_argument('--suite', nargs='+', choices=['main', 'scale', 'distinct'])
    p.add_argument('--workload', nargs='+')
    p.add_argument('--contract', choices=['streaming', 'retained-sorted'], default='retained-sorted')
    p.add_argument('--plans', nargs='+', choices=['portfolio', 'prefix', 'palloc', 'full', 'partition'], default=['portfolio'])
    p.add_argument('--repetitions', type=int, default=3)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--timeout', type=float, default=1800, help='Per-process deadline; failed/timeout records are preserved.')
    args = p.parse_args()
    if args.phase == 'prepare':
        prepare(args)
    else:
        if not args.binary:
            p.error('--binary is required for benchmark')
        benchmark(args)

if __name__ == '__main__':
    main()
