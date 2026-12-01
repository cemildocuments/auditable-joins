"""Freeze and execute the 144-run full-pipeline policy comparison.

The default only freezes a reviewable protocol. Add --run to launch serial
measurements after other experiment and rendering workers have stopped.
All measured work is delegated to the unchanged run_strengthened.py driver.
"""
import argparse
import datetime
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

from policy_timing_common import (ROOT, METHODS, REPS, SCHEDULE_SEED,
    TIMEOUT_SECONDS, read, digest, canonical_digest, write_json, find_record,
    identity_issues, deterministic_record, source_hashes, check_sources)


def freeze(args):
    manifest = read(args.workload_dir / 'protocol.json')
    workloads = [w for w in manifest['workloads'] if w['suite'] == 'main']
    if len(workloads) != 24 or len({w['workload'] for w in workloads}) != 24:
        raise ValueError('The follow-up requires exactly all 24 main-suite workloads')
    primary_protocol = read(args.primary.parent / 'protocol.json')
    if primary_protocol.get('workload_protocol_sha256') != digest(args.workload_dir / 'protocol.json'):
        raise ValueError('Primary and policy workload manifests differ')
    if primary_protocol.get('operator_driver_sha256') != digest(ROOT / 'run_strengthened.py'):
        raise ValueError('The operator driver differs from the frozen primary study')
    primary_sources = primary_protocol.get('source_sha256', {})
    current_sources = {str(p.relative_to(ROOT)): digest(p) for p in (ROOT / 'src').rglob('*.py')}
    if not primary_sources or primary_sources != current_sources:
        raise ValueError('The production sources differ from the frozen primary study')
    truth_document = read(args.truth)
    if truth_document.get('validation_errors'):
        raise ValueError('The primary truth summary contains validation errors')
    truth_counts = truth_document['external_truth_counts']
    truth_hashes = truth_document['external_truth_fnv1a64']
    truth = {}
    primary_asj = {}
    references = {}
    input_hashes = {}
    for w in workloads:
        name = w['workload']
        value = digest(args.workload_dir / w['input'])
        if value != w['input_sha256']:
            raise ValueError('Input checksum mismatch: ' + name)
        input_hashes[w['input']] = value
        if name not in truth_counts or name not in truth_hashes:
            raise ValueError('Missing independent exact truth: ' + name)
        count = int(truth_counts[name])
        fnv = int(truth_hashes[name])
        if count < 0 or not 0 <= fnv < 2**64:
            raise ValueError('Invalid independent exact truth: ' + name)
        exact_shas = set()
        primary_asj[name] = {}
        for method in ('asj', 'full-exact', 'partition-exact'):
            for rep in REPS:
                path = find_record(args.primary, name, method, rep)
                record = read(path)
                problems = identity_issues(record, w, method, rep)
                if record.get('status', 'complete') != 'complete' or not isinstance(record.get('result'), dict):
                    problems.append('Primary reference did not complete')
                if problems:
                    raise ValueError('; '.join(problems))
                references[f'{method}/{name}_r{rep}.json'] = canonical_digest(record)
                if method == 'asj':
                    if not record['result']['certified']:
                        raise ValueError('Primary ASJ reference is not certified: ' + name)
                    primary_asj[name][str(rep)] = deterministic_record(record)
                else:
                    if record['output_count'] != count or int(record['fnv1a64_le']) != fnv:
                        raise ValueError('Independent/matched exact outputs differ: ' + name)
                    exact_shas.add(record['output_sha256'])
        if len(exact_shas) != 1:
            raise ValueError('Matched exact sorted-pair SHA mismatch: ' + name)
        truth[name] = {'count': count, 'fnv1a64_le': fnv,
                       'output_sha256': next(iter(exact_shas))}
    jobs = [{'workload': w['workload'], 'method': method, 'rep': rep}
            for w in workloads for method in METHODS for rep in REPS]
    random.Random(SCHEDULE_SEED).shuffle(jobs)
    return {'schema': 'policy-timing-v1',
            'design': read(ROOT / 'POLICY_TIMING_PROTOCOL.json'),
            'workload_protocol_sha256': digest(args.workload_dir / 'protocol.json'),
            'workloads': workloads, 'input_sha256': input_hashes,
            'source_sha256': source_hashes(),
            'primary_protocol_canonical_sha256': canonical_digest(primary_protocol),
            'truth_summary_canonical_sha256': canonical_digest(truth_document),
            'primary_reference_canonical_sha256': references,
            'primary_asj': primary_asj, 'truth': truth, 'schedule': jobs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workload-dir', type=Path, default=Path('data/workloads'))
    parser.add_argument('--primary', type=Path, default=Path('results/paired_study/methods'))
    parser.add_argument('--truth', type=Path, default=Path('results/numerical_summary.json'))
    parser.add_argument('--out-dir', type=Path, default=Path('results/policy_timing'))
    parser.add_argument('--run', action='store_true', help='Run only with other heavy workers stopped')
    parser.add_argument('--resume', action='store_true', help='Keep recorded attempts, including failures')
    args = parser.parse_args()
    protocol = freeze(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / 'protocol.json'
    if path.exists():
        if read(path) != protocol:
            raise ValueError('Frozen policy protocol differs; use a new output directory')
    else:
        if any((args.out_dir / 'methods').rglob('*.json*')):
            raise ValueError('Cannot adopt existing results without their frozen protocol')
        write_json(path, protocol)
    if not args.run:
        print(json.dumps({'status': 'frozen', 'jobs': len(protocol['schedule']),
                          'protocol': str(path), 'measurements_started': False}))
        return
    existing = list((args.out_dir / 'methods').rglob('*.json*'))
    if existing and not args.resume:
        raise ValueError('Measurements already exist; use --resume or a new output directory')
    lock = args.out_dir / 'RUNNING.lock'
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.write(descriptor, f'{os.getpid()}\n'.encode())
    os.close(descriptor)
    workloads = {w['workload']: w for w in protocol['workloads']}
    environment = dict(os.environ)
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS',
                'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        environment[key] = '1'
    try:
        for position, job in enumerate(protocol['schedule']):
            problems = check_sources(protocol['source_sha256'])
            if problems:
                raise ValueError('; '.join(problems))
            name, method, rep = job['workload'], job['method'], job['rep']
            w = workloads[name]
            destination = args.out_dir / 'methods' / method / f'{name}_r{rep}.json'
            compressed = Path(str(destination) + '.gz')
            if destination.exists() and compressed.exists():
                raise ValueError('Duplicate plain/compressed policy result: ' + name)
            if destination.exists() or compressed.exists():
                if not args.resume:
                    raise ValueError('Unexpected existing result: ' + name)
                record = read(destination if destination.exists() else compressed)
                problems = identity_issues(record, w, method, rep)
                if problems:
                    raise ValueError('; '.join(problems))
                continue
            command = [sys.executable, str(ROOT / 'run_strengthened.py'), '--one', name,
                       '--method', method, '--rep', str(rep), '--workload-dir', str(args.workload_dir),
                       '--out-dir', str(args.out_dir / 'methods'), '--fraction', '0.5',
                       '--target', '0.95', '--exact-chunk', '8192', '--routing-fraction', '0.0625']
            started = time.monotonic()
            status = 'complete'
            error = None
            try:
                subprocess.run(command, check=True, timeout=TIMEOUT_SECONDS, env=environment)
                if not destination.is_file():
                    raise RuntimeError('Operator exited without its result record')
                problems = identity_issues(read(destination), w, method, rep)
                if problems:
                    raise RuntimeError('; '.join(problems))
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError, RuntimeError) as exc:
                status = 'timeout' if isinstance(exc, subprocess.TimeoutExpired) else 'failed'
                error = str(exc)
                write_json(destination, dict(w, method=method, rep=rep, status=status,
                           error=error, process_wall_seconds=time.monotonic() - started))
            event = dict(job, schedule_position=position, status=status,
                         process_wall_seconds=time.monotonic() - started,
                         finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
            if error:
                event['error'] = error
            with (args.out_dir / 'progress.jsonl').open('a') as stream:
                stream.write(json.dumps(event) + '\n')
            print(json.dumps(event), flush=True)
        subprocess.run([sys.executable, str(ROOT / 'summarize_policy_timing.py'),
                        '--results', str(args.out_dir), '--workload-dir', str(args.workload_dir),
                        '--output', str(args.out_dir / 'summary.json')], check=True, env=environment)
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
