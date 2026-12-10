"""Action rejection must not hide transport failures or change benchmark scores."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from repro.action_errors import POLICY, agent_action_error, validate_completion


def failed_action(name='Browser'):
    return dict(task_template='Task', is_successful=0, exception_info=(
        'self.env.execute_action(json_act)\nadb_utils.launch_app(app_name, env)\n'
        f'Error executing adb command: [adb -P 5037 -s emulator-5554 shell monkey -p {name} 1]\n'
        'returned non-zero exit status 252\n'
        'No activities found to run, monkey aborted.'))


class ActionErrorTests(unittest.TestCase):
    def test_native_case_sensitive_alias_rejection_retains_zero_and_traceback(self):
        row = failed_action()
        original = json.dumps(row)
        result = agent_action_error(row)
        self.assertEqual(result['app_name'], 'Browser')
        self.assertEqual(result['score_retained'], 0)
        self.assertEqual(json.dumps(row), original)
        self.assertIsNone(agent_action_error(failed_action('browser')))

    def test_known_alias_and_real_package_failures_stay_infrastructure_errors(self):
        for name in ('NewPipe', 'Chrome', 'Settings', 'org.schabi.newpipe'):
            with self.subTest(name=name):
                self.assertIsNone(agent_action_error(failed_action(name)))

    def test_transport_and_setup_errors_cannot_qualify(self):
        for source, replacement in (
            ('No activities found to run, monkey aborted.', 'device offline'),
            ('returned non-zero exit status 252', 'returned non-zero exit status 1'),
            ('self.env.execute_action(json_act)', 'task.initialize_task(env)'),
        ):
            row = failed_action()
            row['exception_info'] = row['exception_info'].replace(source, replacement)
            self.assertIsNone(agent_action_error(row))

    def test_nonzero_score_cannot_be_accepted_as_failed_action(self):
        row = failed_action()
        row['is_successful'] = 1
        self.assertIsNone(agent_action_error(row))

    def test_old_incomplete_run_requires_review_of_exact_original_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            raw = json.dumps([failed_action()]).encode()
            incomplete = json.dumps(dict(episodes=1, expected=1, infrastructure_errors=1)).encode()
            (path / 'results.json').write_bytes(raw)
            (path / 'incomplete.json').write_bytes(incomplete)
            with self.assertRaisesRegex(ValueError, 'explicit error-classification review'):
                validate_completion(path, 1)
            review = dict(policy=POLICY, results_sha256=hashlib.sha256(raw).hexdigest(),
                          incomplete_sha256=hashlib.sha256(incomplete).hexdigest(),
                          agent_action_errors=[agent_action_error(failed_action())],
                          scores_modified=False, tasks_rerun=0)
            (path / 'completion-review.json').write_text(json.dumps(review))
            rows, errors = validate_completion(path, 1)
            self.assertEqual(rows[0]['is_successful'], 0)
            self.assertEqual(len(errors), 1)
            (path / 'results.json').write_bytes(raw + b'\n')
            with self.assertRaisesRegex(ValueError, 'does not match'):
                validate_completion(path, 1)

    def test_completion_marker_cannot_hide_an_infrastructure_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            (path / 'results.json').write_text(json.dumps([failed_action('org.schabi.newpipe')]))
            (path / 'completed.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'Infrastructure failures'):
                validate_completion(path, 1)


if __name__ == '__main__':
    unittest.main()
