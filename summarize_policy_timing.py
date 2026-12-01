"""Validate every prespecified policy run and summarize certified latency.

Budget exits and process failures remain explicit outcomes. A workload enters
the certified-latency comparison only when all six runs complete and certify.
"""
import argparse
from collections import Counter
from fractions import Fraction
import json
import math
from pathlib import Path
import random
import statistics

from policy_timing_common import (ROOT, METHODS, REPS, RANDOM_CAP, SCHEDULE_SEED, read, digest,
    write_json, identity_issues, compare_primary, check_sources, finite_positive)


def integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def validate_complete(record, workload, method, rep, protocol, errors):
    label = f'{workload["workload"]}/{method}/r{rep}'
    errors.extend(identity_issues(record, workload, method, rep))
    expected = protocol['primary_asj'][workload['workload']][str(rep)]
    for key, value in (('fraction', .5), ('target', .95), ('execution_target', .95),
                       ('routing_fraction', .0625), ('exact_chunk', 8192)):
        if record.get(key) != value:
            errors.append(f'{label}: unexpected {key}')
    for key in ('initial', 'initial_slots', 'residual_slots'):
        if record.get(key) != expected.get(key):
            errors.append(f'{label}: initial/frame construction differs from primary {key}')
    truth = protocol['truth'][workload['workload']]
    result = record.get('result')
    if not isinstance(result, dict):
        errors.append(f'{label}: missing result object')
        return None
    required = ('initial', 'initial_slots', 'residual_slots', 'output_count', 'fnv1a64_le',
                'independent_output_checks')
    for key in required:
        if not integer(record.get(key)) or record[key] < 0:
            errors.append(f'{label}: invalid {key}')
    for key in ('upper', 'repaired', 'samples', 'exact_slots', 'revealed', 'verified',
                'frame_size', 'random_positives', 'initial_verified', 'segments'):
        if not integer(result.get(key)) or result[key] < 0:
            errors.append(f'{label}: invalid result {key}')
    if any(not integer(record.get(key)) for key in required) or any(not integer(result.get(key))
            for key in ('upper', 'repaired', 'samples', 'exact_slots', 'revealed', 'verified',
                        'frame_size', 'random_positives', 'initial_verified')):
        return None
    F, N = record['initial'], record['residual_slots']
    S, U, T = result['repaired'], result['upper'], result['revealed']
    if not (0 <= S <= T <= N and S <= U <= S + N - T):
        errors.append(f'{label}: impossible finite-population counts')
    if T != result['samples'] + result['exact_slots']:
        errors.append(f'{label}: random/exact revealed counts disagree')
    if result['verified'] > T or result['initial_verified'] > record['initial_slots']:
        errors.append(f'{label}: predicate evaluations exceed revealed slots')
    if result['frame_size'] != N or result['random_positives'] > min(S, result['samples']):
        errors.append(f'{label}: inconsistent frame/random positives')
    if record['output_count'] != F + S or record['output_count'] > truth['count']:
        errors.append(f'{label}: invalid retained-output count')
    if record['independent_output_checks'] != min(1024, record['output_count']):
        errors.append(f'{label}: independent predicate-check count differs')
    if record['output_count'] == truth['count']:
        if (record['fnv1a64_le'] != truth['fnv1a64_le'] or
                record.get('output_sha256') != truth['output_sha256']):
            errors.append(f'{label}: complete output differs from exact sorted-pair hashes')
    if result.get('policy') != ('hybrid' if method == 'asj' else 'random'):
        errors.append(f'{label}: execution policy mismatch')
    if result['initial_verified'] != expected['result']['initial_verified']:
        errors.append(f'{label}: initial predicate work differs from primary')
    if method == 'residual-random' and (result['exact_slots'] != 0 or T > min(N, RANDOM_CAP)):
        errors.append(f'{label}: random policy/cap mismatch')
    denominator = F + U
    lower = (F + S) / denominator if denominator else 1.
    if not isinstance(result.get('lower'), (int, float)) or not math.isclose(
            result['lower'], lower, rel_tol=1e-12, abs_tol=1e-12):
        errors.append(f'{label}: lower recall bound disagrees with counts')
    target = Fraction('0.95')
    certified = target.denominator * (F + S) >= target.numerator * (F + U)
    if not isinstance(result.get('certified'), bool) or result['certified'] != certified:
        errors.append(f'{label}: certificate decision disagrees with integer inequality')
    budget_exit = not certified and method == 'residual-random' and T == min(N, RANDOM_CAP)
    if not certified and not budget_exit:
        errors.append(f'{label}: unexplained uncertified completion')
    actual_recall = record['output_count'] / truth['count'] if truth['count'] else 1.
    false_certificate = bool(certified and target.denominator * record['output_count'] <
                             target.numerator * truth['count'])
    elapsed = record.get('total_seconds')
    if not finite_positive(elapsed):
        errors.append(f'{label}: invalid total processing time')
    phases = ('encode_seconds', 'frame_seconds', 'initial_seconds', 'completion_seconds')
    if any(not isinstance(record.get(key), (int, float)) or not math.isfinite(record[key])
           or record[key] < 0 for key in phases):
        errors.append(f'{label}: invalid phase time')
    elif finite_positive(elapsed) and sum(record[key] for key in phases) > elapsed + 1e-9:
        errors.append(f'{label}: phase times exceed total processing time')
    history = result.get('history')
    if not isinstance(history, list):
        errors.append(f'{label}: absent history')
    else:
        previous = {'revealed': 0, 'random': 0, 'exact': 0, 'found': 0}
        for index, step in enumerate(history):
            keys = ('revealed', 'random', 'exact', 'found', 'upper')
            if not isinstance(step, dict) or any(not integer(step.get(key)) for key in keys):
                errors.append(f'{label}: invalid history row {index}')
                break
            t, s, u = step['revealed'], step['found'], step['upper']
            if not (0 <= s <= t <= N and s <= u <= s + N - t and
                    step['random'] + step['exact'] == t):
                errors.append(f'{label}: infeasible history row {index}')
            if any(step[key] < previous[key] for key in previous) or t == previous['revealed']:
                errors.append(f'{label}: nonmonotone history row {index}')
            random_change = step['random'] - previous['random']
            exact_change = step['exact'] - previous['exact']
            if (random_change > 0) == (exact_change > 0):
                errors.append(f'{label}: history row must reveal exactly one action type {index}')
            history_lower = (F + s) / (F + u) if F + u else 1.
            if not isinstance(step.get('lower'), (int, float)) or not math.isclose(
                    step['lower'], history_lower, rel_tol=1e-12, abs_tol=1e-12):
                errors.append(f'{label}: history lower bound mismatch {index}')
            previous = {key: step[key] for key in previous}
        if history:
            last = history[-1]
            for a, b in (('revealed', 'revealed'), ('random', 'samples'), ('exact', 'exact_slots'),
                         ('found', 'repaired'), ('upper', 'upper')):
                if last.get(a) != result[b]:
                    errors.append(f'{label}: final history/result mismatch {a}')
        elif T:
            errors.append(f'{label}: positive reveals without history')
    if method == 'asj':
        compare_primary(expected, record, label, errors)
    return {'workload': workload['workload'], 'method': method, 'rep': rep,
            'sampler_seed': 4000 + rep, 'status': 'complete', 'certified': certified,
            'budget_exit': budget_exit, 'actual_recall': actual_recall,
            'false_certificate': false_certificate,
            'realized_upper_noncoverage': U < truth['count'] - F,
            'total_seconds': elapsed, 'completion_seconds': record.get('completion_seconds'),
            'output_count': record['output_count'], 'initial': F,
            'random_draws': result['samples'], 'exact_slots': result['exact_slots'],
            'revealed': T, 'verified': result['verified'], 'upper': U, 'lower': result.get('lower'),
            'route': result.get('route'), 'peak_rss_bytes': record.get('peak_rss_bytes')}


def summarize(results, workload_dir):
    protocol = read(results / 'protocol.json')
    errors = []
    if protocol.get('schema') != 'policy-timing-v1':
        errors.append('Unrecognized frozen protocol schema')
    if protocol.get('design') != read(ROOT / 'POLICY_TIMING_PROTOCOL.json'):
        errors.append('Frozen design differs from the prespecified policy design')
    errors.extend(check_sources(protocol.get('source_sha256', {})))
    workloads = {w['workload']: w for w in protocol.get('workloads', [])}
    if len(workloads) != 24 or len(protocol.get('workloads', [])) != 24 or any(
            w.get('suite') != 'main' for w in workloads.values()):
        errors.append('Expected exactly all 24 uniquely named main-suite workloads')
    manifest_path = workload_dir / 'protocol.json'
    checked_inputs = 0
    if not manifest_path.is_file():
        errors.append('Workload manifest missing: ' + str(manifest_path))
    else:
        if digest(manifest_path) != protocol['workload_protocol_sha256']:
            errors.append('Workload manifest hash differs from frozen study')
        manifest_main = {w['workload']: w for w in read(manifest_path)['workloads'] if w['suite'] == 'main'}
        if manifest_main != workloads:
            errors.append('Frozen workloads differ from the complete main-suite manifest')
    for name, expected in protocol.get('input_sha256', {}).items():
        path = workload_dir / name
        if not path.is_file() or digest(path) != expected:
            errors.append('Input checksum mismatch or missing input: ' + name)
        else:
            checked_inputs += 1
    if protocol.get('input_sha256') != {w['input']: w['input_sha256'] for w in workloads.values()}:
        errors.append('Frozen input hash map differs from workload entries')
    expected = {(name, method, rep) for name in workloads for method in METHODS for rep in REPS}
    schedule = [(x.get('workload'), x.get('method'), x.get('rep')) for x in protocol.get('schedule', [])]
    if Counter(schedule) != Counter(expected):
        errors.append('Schedule is not exactly the 144-run matrix')
    prescribed = [(w['workload'], method, rep) for w in protocol.get('workloads', [])
                  for method in METHODS for rep in REPS]
    random.Random(SCHEDULE_SEED).shuffle(prescribed)
    if schedule != prescribed:
        errors.append('Schedule differs from its prespecified independent randomization')
    records = {}
    for path in sorted((results / 'methods').rglob('*')):
        if not path.is_file() or not (path.name.endswith('.json') or path.name.endswith('.json.gz')):
            continue
        try:
            record = read(path)
            key = (record.get('workload'), record.get('method'), record.get('rep'))
            if key in records:
                errors.append('Duplicate result key: ' + str(key))
            else:
                records[key] = record
            if path.parent.name != key[1] or path.name.removesuffix('.gz') != f'{key[0]}_r{key[2]}.json':
                errors.append('Result filename disagrees with record identity: ' + str(path))
        except (OSError, ValueError, TypeError, AttributeError) as error:
            errors.append(f'Unreadable result: {path}: {error}')
    missing = sorted(expected - records.keys())
    extra = sorted(records.keys() - expected, key=str)
    if missing:
        errors.append(f'Missing {len(missing)} prespecified run records')
    if extra:
        errors.append(f'Unexpected {len(extra)} run records')
    outcomes = []
    for key in sorted(expected & records.keys()):
        name, method, rep = key
        record = records[key]
        errors.extend(identity_issues(record, workloads[name], method, rep))
        status = record.get('status', 'complete')
        if status == 'complete':
            result = validate_complete(record, workloads[name], method, rep, protocol, errors)
            if result is not None:
                outcomes.append(result)
        elif status in ('failed', 'timeout'):
            outcomes.append(dict(workload=name, method=method, rep=rep, status=status,
                                 error=record.get('error'), process_wall_seconds=record.get('process_wall_seconds')))
        else:
            errors.append('Unrecognized recorded status: ' + str(key))
    indexed = {(r['workload'], r['method'], r['rep']): r for r in outcomes}
    rows = []
    exclusions = []
    ratios = []
    for name, workload in sorted(workloads.items()):
        row = {key: workload[key] for key in ('workload', 'dataset', 'n', 'p', 'q', 'input_sha256')}
        row['methods'] = {}
        reasons = []
        for method in METHODS:
            runs = [indexed[(name, method, rep)] for rep in REPS if (name, method, rep) in indexed]
            complete = [r for r in runs if r['status'] == 'complete']
            times = [r['total_seconds'] for r in complete if finite_positive(r['total_seconds'])]
            row['methods'][method] = {
                'expected_runs': 3, 'completed_runs': len(complete),
                'certified_runs': sum(r['certified'] for r in complete),
                'budget_exits': sum(r['budget_exit'] for r in complete),
                'false_certificates': sum(r['false_certificate'] for r in complete),
                'statuses': [indexed.get((name, method, rep), {}).get('status', 'missing') for rep in REPS],
                'completed_processing_seconds': times,
                'median_completed_processing_seconds': statistics.median(times) if times else None}
            for rep in REPS:
                outcome = indexed.get((name, method, rep))
                if outcome is None or outcome['status'] != 'complete' or not outcome['certified']:
                    reasons.append({'method': method, 'rep': rep,
                                    'reason': ('missing' if outcome is None else
                                      outcome['status'] if outcome['status'] != 'complete' else 'uncertified_budget_exit')})
        eligible = not reasons and all(len(row['methods'][m]['completed_processing_seconds']) == 3 for m in METHODS)
        row['eligible_for_certified_latency'] = eligible
        if eligible:
            a = row['methods']['asj']['completed_processing_seconds']
            b = row['methods']['residual-random']['completed_processing_seconds']
            ratio = statistics.median(b) / statistics.median(a)
            row['certified_speed_ratio_random_over_asj'] = ratio
            row['paired_repetition_ratios_random_over_asj'] = [b[i] / a[i] for i in range(3)]
            row['asj_nonoverlapping_faster'] = max(a) < min(b)
            row['random_nonoverlapping_faster'] = max(b) < min(a)
            ratios.append(ratio)
        else:
            exclusions.append({'workload': name, 'reasons': reasons})
        rows.append(row)
    totals = {}
    for method in METHODS:
        values = [r for r in outcomes if r['method'] == method]
        complete = [r for r in values if r['status'] == 'complete']
        totals[method] = {'expected_runs': 72, 'recorded_runs': len(values),
            'completed_runs': len(complete), 'certified_runs': sum(r['certified'] for r in complete),
            'budget_exits': sum(r['budget_exit'] for r in complete),
            'failed_runs': sum(r['status'] == 'failed' for r in values),
            'deadline_exits': sum(r['status'] == 'timeout' for r in values),
            'false_certificates': sum(r['false_certificate'] for r in complete),
            'realized_upper_noncoverage_runs': sum(r['realized_upper_noncoverage'] for r in complete)}
    latency = {'eligible_workloads': len(ratios), 'configured_workloads': 24,
               'ratio_direction': 'residual-random divided by ASJ; above one favors ASJ',
               'asj_faster_workloads': sum(r > 1 for r in ratios),
               'random_faster_workloads': sum(r < 1 for r in ratios),
               'geometric_mean_ratio': math.exp(statistics.mean(map(math.log, ratios))) if ratios else None,
               'median_ratio': statistics.median(ratios) if ratios else None,
               'minimum_ratio': min(ratios) if ratios else None,
               'maximum_ratio': max(ratios) if ratios else None}
    return {'valid': not errors, 'validation_errors': errors,
            'expected_records': 144, 'recorded_records': len(records),
            'complete_record_matrix': not missing and not extra and len(records) == 144,
            'all_runs_completed': len(outcomes) == 144 and all(r['status'] == 'complete' for r in outcomes),
            'missing_records': [list(x) for x in missing], 'extra_records': [list(x) for x in extra],
            'source_hashes_checked': len(protocol.get('source_sha256', {})),
            'input_files_checked': checked_inputs, 'deterministic_primary_asj_checks': sum(
                r['method'] == 'asj' and r['status'] == 'complete' for r in outcomes),
            'methods': totals, 'certified_latency': latency, 'latency_exclusions': exclusions,
            'budget_exit_details': [r for r in outcomes if r.get('budget_exit')],
            'failed_or_deadline_details': [r for r in outcomes if r['status'] != 'complete'],
            'false_certificate_details': [r for r in outcomes if r.get('false_certificate')],
            'rows': rows, 'outcomes': outcomes,
            'interpretation': protocol['design']['interpretation'],
            'censoring_rule': protocol['design']['censoring']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('results/policy_timing'))
    parser.add_argument('--workload-dir', type=Path, default=Path('data/workloads'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = summarize(args.results, args.workload_dir)
    destination = args.output or args.results / 'summary.json'
    write_json(destination, result)
    print(json.dumps({key: result[key] for key in ('valid', 'expected_records', 'recorded_records',
        'validation_errors', 'methods', 'certified_latency')}, indent=2))
    raise SystemExit(0 if result['valid'] else 1)


if __name__ == '__main__':
    main()
