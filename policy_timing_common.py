"""Portable metadata and validation helpers for the policy timing study."""
import gzip
import hashlib
import json
import math
from pathlib import Path

from verify_reproduction import (TOP_FIELDS, RESULT_FIELDS, OPTIONAL_RESULT_FIELDS,
                                HISTORY_FIELDS, compare_strengthened)

ROOT = Path(__file__).resolve().parent
METHODS = ('asj', 'residual-random')
REPS = (0, 1, 2)
SCHEDULE_SEED = 184923
RANDOM_CAP = 2_000_000
TIMEOUT_SECONDS = 1800


def read(path):
    path = Path(path)
    opener = gzip.open if path.name.endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        return json.load(stream)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def canonical_digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def find_record(root, workload, method, rep):
    base = Path(root) / method / f'{workload}_r{rep}.json'
    paths = [p for p in (base, Path(str(base) + '.gz')) if p.is_file()]
    if len(paths) != 1:
        raise ValueError(f'Expected one reference record: {method}/{workload}/r{rep}, found {len(paths)}')
    return paths[0]


def identity_issues(record, workload, method, rep):
    errors = []
    for key in ('workload', 'dataset', 'suite', 'n', 'p', 'q', 'input_sha256'):
        if record.get(key) != workload.get(key):
            errors.append(f'Identity mismatch: {workload["workload"]}/{method}/r{rep}/{key}')
    if record.get('method') != method or record.get('rep') != rep:
        errors.append(f'Method/repetition mismatch: {workload["workload"]}/{method}/r{rep}')
    return errors


def deterministic_record(record):
    """Keep discrete outputs and evidence, excluding observed processing costs."""
    fields = TOP_FIELDS + ('execution_target',)
    snapshot = {key: record[key] for key in fields if key in record}
    source = record.get('result', {})
    fields = RESULT_FIELDS + OPTIONAL_RESULT_FIELDS + ('lower', 'pilot_budget')
    result = {key: source[key] for key in fields if key in source}
    result['history'] = [{key: step[key] for key in HISTORY_FIELDS + ('lower',) if key in step}
                         for step in source.get('history', [])]
    snapshot['result'] = result
    return snapshot


def compare_primary(reference, actual, label, errors):
    compare_strengthened(reference, actual, label, errors)
    for key in ('execution_target',):
        if reference.get(key) != actual.get(key):
            errors.append(f'{label}: deterministic {key} differs')
    if reference['result'].get('pilot_budget') != actual['result'].get('pilot_budget'):
        errors.append(f'{label}: deterministic pilot_budget differs')


def source_hashes():
    paths = sorted((ROOT / 'src').rglob('*.py'))
    paths += [ROOT / name for name in ('run_strengthened.py', 'run_policy_timing.py',
              'summarize_policy_timing.py', 'policy_timing_common.py',
              'verify_reproduction.py', 'POLICY_TIMING_PROTOCOL.json')]
    return {str(path.relative_to(ROOT)): digest(path) for path in paths}


def check_sources(expected):
    actual = source_hashes()
    return [f'Source hash mismatch: {name}' for name in sorted(set(expected) | set(actual))
            if expected.get(name) != actual.get(name)]


def finite_positive(value):
    return isinstance(value, (int, float)) and math.isfinite(value) and value > 0
