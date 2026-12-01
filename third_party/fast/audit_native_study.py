#!/usr/bin/env python3
"""Check saved native runs against the fixed workload matrix and exact results."""
import argparse
import gzip
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def read(path):
    if path.suffix == '.gz':
        with gzip.open(path, 'rt') as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def files(root):
    return sorted(root.rglob('*_r*.json')) + sorted(root.rglob('*_r*.json.gz'))


def digest(path):
    payload = gzip.decompress(path.read_bytes()) if path.suffix == '.gz' else path.read_bytes()
    return hashlib.sha256(payload).hexdigest()


def audit(args):
    protocol = read(args.workload_dir / 'protocol.json')
    paired = read(args.paired_dir / 'protocol.json')
    workloads = {w['workload']: w for w in protocol['workloads']}
    plans = ['portfolio', 'prefix', 'palloc', 'full', 'partition']
    problems, failures, seen = [], [], set()
    reference, groups = {}, defaultdict(list)
    stage_counts, memory, binaries = Counter(), defaultdict(list), defaultdict(set)
    expected = set()
    for name in workloads:
        for rep in range(3):
            expected.update(('selection', name, p, rep) for p in plans)
            expected.add(('paired-confirmation', name, paired['selection'][name]['plan'], rep))
            if not args.selection_and_paired_only:
                expected.update(('streaming', name, p, rep) for p in ['portfolio', 'full'])
    stages = [('selection', args.selection_dir), ('paired-confirmation', args.paired_dir / 'fast')]
    if not args.selection_and_paired_only:
        stages.append(('streaming', args.streaming_dir))
    for stage, directory in stages:
        for path in files(directory):
            x = read(path)
            key = (stage, x.get('workload'), x.get('plan'), x.get('rep'))
            if key in seen:
                problems.append({'key': key, 'issue': 'duplicate record'})
            seen.add(key)
            stage_counts[stage] += 1
            if key not in expected:
                problems.append({'key': key, 'issue': 'unexpected record'})
            if stage == 'selection' and key in expected:
                filename = path.name.removesuffix('.gz')
                frozen = paired['selection'][x['workload']]['reference_sha256'][x['plan']][filename]
                if digest(path) != frozen:
                    problems.append({'key': key, 'issue': 'frozen selection record checksum mismatch'})
            if x.get('status') != 'complete':
                failures.append({'key': key, 'status': x.get('status'), 'exit_code': x.get('exit_code')})
                continue
            w = workloads[x['workload']]
            for field in ['n', 'p', 'q', 'input_sha256', 'source_sha256', 'sample_seed', 'distinct']:
                if x.get(field) != w[field]:
                    problems.append({'key': key, 'issue': 'input metadata mismatch', 'field': field})
            total = x.get('total_seconds')
            if not isinstance(total, (int, float)) or not math.isfinite(total) or total <= 0:
                problems.append({'key': key, 'issue': 'invalid algorithm time'})
            elif not math.isclose(total, x['timing']['build_time'] + x['timing']['join_time'], rel_tol=1e-12):
                problems.append({'key': key, 'issue': 'algorithm time sum mismatch'})
            if x.get('source_commit') != protocol['source_commit']:
                problems.append({'key': key, 'issue': 'source revision mismatch'})
            if x['peak_rss_bytes'] <= 0:
                problems.append({'key': key, 'issue': 'invalid peak memory'})
            memory[stage].append(x['peak_rss_bytes'])
            binaries[stage].add(x['binary_sha256'])
            contract = 'streaming' if stage == 'streaming' else 'retained-sorted'
            if x.get('contract') != contract:
                problems.append({'key': key, 'issue': 'output contract mismatch'})
            count = x['result_count']
            if stage == 'streaming':
                if x.get('retained_output') is not None or x.get('output_patch_sha256') is not None:
                    problems.append({'key': key, 'issue': 'unexpected retained instrumentation'})
                if x['workload'] not in reference or count != reference[x['workload']][0]:
                    problems.append({'key': key, 'issue': 'streaming exact count mismatch'})
            else:
                output = x.get('retained_output', {})
                exact = (count, output.get('fnv1a64_le'))
                if output.get('count') != count or output.get('sorted') is not True:
                    problems.append({'key': key, 'issue': 'retained output invariant'})
                if x['workload'] in reference and reference[x['workload']] != exact:
                    problems.append({'key': key, 'issue': 'exact count or FNV mismatch'})
                reference[x['workload']] = exact
                if x.get('binary_sha256') != paired['native_binary_sha256']:
                    problems.append({'key': key, 'issue': 'retained binary changed'})
                if x.get('output_patch_sha256') != paired['native_support_sha256']['FAST-retained-output.patch']:
                    problems.append({'key': key, 'issue': 'retained patch changed'})
                if stage == 'paired-confirmation':
                    if x.get('count_and_checksum_match') is not True or (x.get('expected_count'), x.get('expected_fnv1a64_le')) != exact:
                        problems.append({'key': key, 'issue': 'paired independent reference mismatch'})
            groups[(stage, x['workload'], x['plan'])].append(x)
    missing = sorted(expected - seen)
    selected = Counter()
    for name in workloads:
        medians = {p: statistics.median(x['total_seconds'] for x in groups[('selection', name, p)])
                   for p in plans if len(groups[('selection', name, p)]) == 3}
        if len(medians) == len(plans):
            winner = min(plans, key=lambda p: medians[p])
            selected[winner] += 1
            if winner != paired['selection'][name]['plan']:
                problems.append({'workload': name, 'issue': 'selection median winner mismatch'})
    if digest(args.workload_dir / 'protocol.json') != paired['workload_protocol_sha256']:
        problems.append({'issue': 'workload protocol checksum mismatch'})
    report = dict(expected_records=len(expected), observed_records=sum(stage_counts.values()),
                  counts_by_stage=dict(stage_counts), unique_input_thresholds=len({(w['input_sha256'], w['p'], w['q']) for w in workloads.values()}),
                  missing_records=missing, failed_records=failures, integrity_problems=problems,
                  all_complete_and_consistent=not(missing or failures or problems),
                  selection_winners=dict(selected),
                  peak_rss_bytes={k:max(v) for k,v in memory.items()},
                  binary_sha256={k:sorted(v) for k,v in binaries.items()},
                  exact_references={k:{'count':v[0], 'fnv1a64_le':v[1]} for k,v in sorted(reference.items())})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['exact_references','binary_sha256']}))
    return 0 if report['all_complete_and_consistent'] else 1


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workload-dir', type=Path, required=True)
    p.add_argument('--selection-dir', type=Path, required=True)
    p.add_argument('--paired-dir', type=Path, required=True)
    p.add_argument('--streaming-dir', type=Path)
    p.add_argument('--selection-and-paired-only', action='store_true')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if not args.selection_and_paired_only and args.streaming_dir is None:
        p.error('--streaming-dir is required for the full native audit')
    raise SystemExit(audit(args))
