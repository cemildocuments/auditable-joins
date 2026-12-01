"""Small structural fixtures for complete-matrix and censoring validation."""
import copy
import gzip
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from policy_timing_common import (METHODS, REPS, SCHEDULE_SEED, read, digest,
    write_json, deterministic_record, source_hashes)
from summarize_policy_timing import summarize


class PolicyTimingValidationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.workloads = self.root / 'inputs'
        self.results = self.root / 'results'
        self.workloads.mkdir()
        entries = []
        references = {}
        truth = {}
        for index in range(24):
            path = self.workloads / f'input{index}.txt'
            path.write_text('1 2\n' * 10)
            w = {'workload': f'workload{index:02}', 'dataset': f'data{index}',
                 'suite': 'main', 'n': 10, 'p': 5, 'q': 10,
                 'input': path.name, 'input_sha256': digest(path),
                 'sample_seed': 100 + index, 'distinct': False}
            entries.append(w)
            references[w['workload']] = {}
            truth[w['workload']] = {'count': 20, 'fnv1a64_le': 123,
                                    'output_sha256': 'a' * 64}
            for method in METHODS:
                for rep in REPS:
                    record = self.record(w, method, rep)
                    write_json(self.path(w['workload'], method, rep), record)
                    if method == 'asj':
                        references[w['workload']][str(rep)] = deterministic_record(record)
        write_json(self.workloads / 'protocol.json', {'workloads': entries})
        jobs = [{'workload': w['workload'], 'method': m, 'rep': r}
                for w in entries for m in METHODS for r in REPS]
        random.Random(SCHEDULE_SEED).shuffle(jobs)
        protocol = {'schema': 'policy-timing-v1',
                    'design': read(ROOT / 'POLICY_TIMING_PROTOCOL.json'),
                    'workloads': entries,
                    'workload_protocol_sha256': digest(self.workloads / 'protocol.json'),
                    'input_sha256': {w['input']: w['input_sha256'] for w in entries},
                    'source_sha256': source_hashes(), 'schedule': jobs,
                    'primary_asj': references, 'truth': truth}
        write_json(self.results / 'protocol.json', protocol)

    def tearDown(self):
        self.temporary.cleanup()

    def path(self, name='workload00', method='asj', rep=0):
        return self.results / 'methods' / method / f'{name}_r{rep}.json'

    @staticmethod
    def record(w, method, rep):
        lower = 20 / 21
        result = {'certified': True, 'upper': 1, 'lower': lower, 'repaired': 0,
            'samples': 50, 'exact_slots': 0, 'revealed': 50, 'verified': 10,
            'policy': 'hybrid' if method == 'asj' else 'random',
            'route': 'hybrid' if method == 'asj' else 'random', 'segments': 1,
            'frame_size': 3_000_000, 'random_positives': 0, 'necessary_zero_draws': 1,
            'initial_verified': 30, 'pilot_budget': 512,
            'history': [{'revealed': 50, 'random': 50, 'exact': 0, 'found': 0,
                         'upper': 1, 'lower': lower}]}
        return dict(w, method=method, rep=rep, fraction=.5, target=.95,
                    execution_target=.95, routing_fraction=.0625, exact_chunk=8192,
                    output_count=20, fnv1a64_le=123, output_sha256='a' * 64,
                    initial=20, initial_slots=40, residual_slots=3_000_000,
                    independent_output_checks=20, result=result,
                    encode_seconds=.01, frame_seconds=.01, initial_seconds=.02,
                    completion_seconds=.5, total_seconds=1. if method == 'asj' else 2.,
                    peak_rss_bytes=100_000)

    def check(self):
        return summarize(self.results, self.workloads)

    def test_complete_matrix_and_ratio(self):
        result = self.check()
        self.assertTrue(result['valid'], result['validation_errors'])
        self.assertEqual(result['recorded_records'], 144)
        self.assertEqual(result['deterministic_primary_asj_checks'], 72)
        self.assertEqual(result['certified_latency']['eligible_workloads'], 24)
        self.assertAlmostEqual(result['certified_latency']['geometric_mean_ratio'], 2.)

    def test_budget_exit_is_preserved_and_excludes_whole_configuration(self):
        path = self.path(method='residual-random')
        record = read(path)
        result = record['result']
        result.update(certified=False, upper=2, lower=20/22, samples=2_000_000,
                      revealed=2_000_000)
        result['history'] = [{'revealed': 2_000_000, 'random': 2_000_000,
                             'exact': 0, 'found': 0, 'upper': 2, 'lower': 20/22}]
        write_json(path, record)
        report = self.check()
        self.assertTrue(report['valid'], report['validation_errors'])
        self.assertEqual(report['methods']['residual-random']['budget_exits'], 1)
        self.assertEqual(report['certified_latency']['eligible_workloads'], 23)
        self.assertEqual(report['budget_exit_details'][0]['revealed'], 2_000_000)
        self.assertEqual(len(report['latency_exclusions']), 1)

    def test_missing_record_is_fatal(self):
        self.path().unlink()
        result = self.check()
        self.assertFalse(result['valid'])
        self.assertEqual(len(result['missing_records']), 1)
        self.assertFalse(result['complete_record_matrix'])

    def test_changed_primary_output_fails(self):
        path = self.path()
        record = read(path)
        record['output_sha256'] = 'b' * 64
        write_json(path, record)
        report = self.check()
        self.assertFalse(report['valid'])
        self.assertTrue(any('output_sha256' in issue for issue in report['validation_errors']))

    def test_recorded_deadline_is_explicit_not_a_missing_run(self):
        path = self.path(method='residual-random')
        record = read(path)
        record.pop('result')
        record.update(status='timeout', error='prespecified deadline', process_wall_seconds=1800.)
        write_json(path, record)
        report = self.check()
        self.assertTrue(report['valid'], report['validation_errors'])
        self.assertTrue(report['complete_record_matrix'])
        self.assertFalse(report['all_runs_completed'])
        self.assertEqual(report['methods']['residual-random']['deadline_exits'], 1)
        self.assertEqual(report['certified_latency']['eligible_workloads'], 23)

    def test_compressed_duplicate_is_fatal(self):
        path = self.path()
        with gzip.open(str(path) + '.gz', 'wt') as stream:
            json.dump(read(path), stream)
        report = self.check()
        self.assertFalse(report['valid'])
        self.assertTrue(any('Duplicate result key' in issue for issue in report['validation_errors']))


if __name__ == '__main__':
    unittest.main()
