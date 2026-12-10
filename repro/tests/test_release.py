import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from repro.fetch import fetch_one
from repro.report import summarize
from repro.serve import verified_prompt


class ArtifactTests(unittest.TestCase):
    def test_download_and_corrupted_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'source'; source.write_bytes(b'fixed artifact')
            record = {'filename': 'asset', 'url': source.as_uri(),
                      'sha256': hashlib.sha256(source.read_bytes()).hexdigest()}
            target = fetch_one(record, root / 'cache')
            self.assertEqual(target.read_bytes(), source.read_bytes())
            target.write_bytes(b'changed artifact')
            with self.assertRaisesRegex(ValueError, 'Checksum mismatch'):
                fetch_one(record, root / 'cache')

    def test_bad_download_is_not_promoted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'source'; source.write_bytes(b'wrong')
            with self.assertRaisesRegex(ValueError, 'Downloaded checksum mismatch'):
                fetch_one({'filename': 'asset', 'url': source.as_uri(), 'sha256': '0' * 64}, root / 'cache')
            self.assertFalse((root / 'cache/asset').exists())

    def test_rejects_artifact_path_escape(self):
        with self.assertRaises(ValueError):
            fetch_one({'filename': '../escape'}, Path('/tmp'))

    def test_prompt_must_match_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'appgen_system_prompt.txt').write_text('a different action schema')
            with self.assertRaisesRegex(ValueError, 'system prompt'):
                verified_prompt(root)


class AggregationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        csv_path = Path(__file__).resolve().parents[2] / 'data/aw_category_task_values.csv'
        with csv_path.open() as stream:
            self.names = [row['task_class'] for row in csv.DictReader(stream)]
        self.paths = [root / str(i) for i in range(3)]
        config = dict(model_repo='test', model_revision='fixed', script_sha256='fixed',
                      adapter_sha256='fixed', seed=30,
                      suite='category', decoding='greedy', dtype='bfloat16', max_new_tokens=256,
                      max_pixels=2621440, history='inline', packages={}, asset_locks={},
                      provision_sha256='fixed', device_image='fixed')
        for i, path in enumerate(self.paths):
            path.mkdir()
            (path / 'completed.json').write_text('{}')
            (path / 'run_config.json').write_text(json.dumps(config | {'seed': 30 + i}))
            (path / 'task_instances.json').write_text(json.dumps({
                name: [{'goal': name, 'params': {'value': name, 'seed': 30 + i}}]
                for name in self.names}))
            rows = [{'task_template': name, 'is_successful': j < 30 + 10 * i,
                     'exception_info': None} for j, name in enumerate(self.names)]
            (path / 'results.json').write_text(json.dumps(rows))

    def test_full_runs_keep_policy_failures_in_denominator(self):
        result = summarize(self.paths)
        self.assertEqual(result['run_success_percent'], [60, 80, 100])
        self.assertEqual(result['mean_success_percent'], 80)
        self.assertEqual(result['sample_standard_deviation_percent'], 20)

    def test_infrastructure_failure_prevents_score(self):
        path = self.paths[0] / 'results.json'
        rows = json.loads(path.read_text()); rows[0]['exception_info'] = 'ADB disconnected'
        path.write_text(json.dumps(rows))
        with self.assertRaisesRegex(ValueError, 'Infrastructure'):
            summarize(self.paths)

    def test_duplicate_task_cannot_keep_denominator(self):
        path = self.paths[0] / 'results.json'
        rows = json.loads(path.read_text()); rows[0] = rows[1]
        path.write_text(json.dumps(rows))
        with self.assertRaisesRegex(ValueError, 'same 50 tasks'):
            summarize(self.paths)

    def test_changed_seed_cannot_be_aggregated(self):
        path = self.paths[1] / 'run_config.json'
        config = json.loads(path.read_text()); config['seed'] = 99
        path.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, 'seeds 30, 31, 32'):
            summarize(self.paths)

    def test_one_run_cannot_count_three_times(self):
        with self.assertRaisesRegex(ValueError, 'distinct'):
            summarize([self.paths[0]] * 3)

    def test_changed_semantic_parameter_cannot_be_ignored_with_seed(self):
        path = self.paths[1] / 'task_instances.json'
        instances = json.loads(path.read_text())
        instances[self.names[0]][0]['params']['value'] = 'different task'
        path.write_text(json.dumps(instances))
        with self.assertRaisesRegex(ValueError, 'Task instances differ'):
            summarize(self.paths)


if __name__ == '__main__':
    unittest.main()
