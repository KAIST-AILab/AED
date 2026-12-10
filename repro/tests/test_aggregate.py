import json
from pathlib import Path
import tempfile
import unittest

from repro.aggregate import android_world_task_identity, summarize_static, summarize_android_world


def write(path, value):
    path.write_text(json.dumps(value))


class ThreeRunTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.paths = [Path(temporary.name) / str(i) for i in range(3)]
        for path in self.paths:
            path.mkdir()

    def static_runs(self):
        for index, path in enumerate(self.paths):
            metrics = dict(correct=2 + index, total=4, accuracy=25 * (2 + index), wrong_format=0)
            write(path / 'metrics.json', metrics)
            write(path / 'run.json', dict(status='completed', full_benchmark=True, limit=None,
                  metrics=metrics, suite='test', dataset={'rows': 4}, model='fixed', protocol='fixed',
                  evaluator_sha256='fixed', prediction_writer_sha256='fixed', packages={}, gpu='A100'))
            (path / 'predictions.jsonl').write_text('\n'.join(json.dumps(
                dict(correct=j < 2 + index, sample_id=str(j))) for j in range(4)))

    def test_three_runs_have_sample_sd_and_equal_weight(self):
        self.static_runs()
        result = summarize_static(self.paths)
        self.assertEqual(result['run_percent'], [50, 75, 100])
        self.assertEqual(result['mean_percent'], 75)
        self.assertEqual(result['sample_standard_deviation_percent'], 25)

    def test_partial_predictions_cannot_count_as_full_run(self):
        self.static_runs()
        (self.paths[1] / 'predictions.jsonl').write_text('')
        with self.assertRaisesRegex(ValueError, 'Per-example'):
            summarize_static(self.paths)

    def test_changed_checkpoint_cannot_be_averaged(self):
        self.static_runs()
        path = self.paths[1] / 'run.json'
        record = json.loads(path.read_text()); record['model'] = 'different'
        write(path, record)
        with self.assertRaisesRegex(ValueError, 'same inputs'):
            summarize_static(self.paths)

    def test_same_run_cannot_be_counted_three_times(self):
        self.static_runs()
        with self.assertRaisesRegex(ValueError, 'distinct'):
            summarize_static([self.paths[0]] * 3)

    def test_android_fractional_credit_is_preserved(self):
        names = [f'Task{i}' for i in range(116)]
        for path in self.paths:
            write(path / 'completed.json', {})
            write(path / 'run_config.json', dict(model_repo='test', model_revision='fixed',
                  script_sha256='fixed', adapter_sha256='fixed', suite='android_world', seed=30,
                  decoding='greedy', dtype='bfloat16', max_new_tokens=4096, max_pixels=2629536,
                  history='archived', packages={}, asset_locks={},
                  provision_sha256='fixed', device_image='fixed'))
            write(path / 'task_instances.json', {name: [{'params': {}, 'goal': name}] for name in names})
            write(path / 'results.json', [dict(task_template=name, is_successful=0.5,
                  exception_info=None) for name in names])
        result = summarize_android_world(self.paths)
        self.assertEqual(result['mean_percent'], 50)
        self.assertEqual(result['sample_standard_deviation_percent'], 0)
        path = self.paths[1] / 'run_config.json'
        record = json.loads(path.read_text()); record['seed'] = 31
        write(path, record)
        with self.assertRaisesRegex(ValueError, 'identical task instances'):
            summarize_android_world(self.paths)


class NativeClockParameterTests(unittest.TestCase):
    def fixture(self, name='folder_20261209_042150'):
        return {'MarkorCreateFolder': [dict(
            goal=f'Create a new folder in Markor named {name}.',
            params=dict(folder_name=name, seed=3163095783))],
            'OtherTask': [dict(goal='Use fixed_name', params={'name': 'fixed_name'})]}

    def test_native_timestamp_is_reported_and_input_receipts_remain_unchanged(self):
        a, b = self.fixture(), self.fixture('folder_20261209_063931')
        original = json.dumps(a)
        left, values = android_world_task_identity(a)
        right, _ = android_world_task_identity(b)
        self.assertEqual(left, right)
        self.assertEqual(values[0]['value'], 'folder_20261209_042150')
        self.assertEqual(json.dumps(a), original)

    def test_other_arguments_and_rng_seeds_are_still_compared(self):
        a, b = self.fixture(), self.fixture()
        b['OtherTask'][0]['params']['name'] = 'changed'
        self.assertNotEqual(android_world_task_identity(a)[0], android_world_task_identity(b)[0])
        b = self.fixture()
        b['MarkorCreateFolder'][0]['params']['seed'] += 1
        self.assertNotEqual(android_world_task_identity(a)[0], android_world_task_identity(b)[0])

    def test_changed_goal_or_non_native_folder_name_is_rejected(self):
        a = self.fixture()
        a['MarkorCreateFolder'][0]['goal'] = 'Delete a folder instead.'
        with self.assertRaisesRegex(ValueError, 'archived timestamp'):
            android_world_task_identity(a)
        with self.assertRaisesRegex(ValueError, 'archived timestamp'):
            android_world_task_identity(self.fixture('a_different_folder'))
