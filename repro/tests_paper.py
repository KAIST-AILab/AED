"""Check the archived category contract without loading checkpoint weights."""
import csv
import copy
import datetime
import json
from pathlib import Path
import sys
import unittest
from unittest import mock

from repro.paper_agent import ROOT, verify_sources
sys.path.insert(0, str(ROOT / 'paper_runtime'))

from PIL import Image
from android_world import registry, suite_utils
from qwen3vl.adapters.android_world import (
    AndroidWorldActionParser, AndroidWorldQwen3VLAgent, APPGEN_NGC_AMEX_PROMPT_PROFILE,
)


class PaperContractTests(unittest.TestCase):
    def test_task_manifests_match_across_independent_seeded_generations(self):
        from repro.task_manifest import parameter_json
        from repro.aggregate import android_world_task_identity
        tasks = registry.TaskRegistry().get_registry('android_world')
        manifests = []
        for hour in (4, 6):
            # The archived Markor generator intentionally uses host wall time.
            # Exercise different times rather than accidentally comparing two
            # generations that happened within the same second.
            with mock.patch('android_world.task_evals.single.markor.datetime') as clock:
                clock.datetime.now.return_value = datetime.datetime(2026, 12, 9, hour)
                suite = suite_utils.create_suite(tasks, n_task_combinations=1, seed=30)
            manifests.append(json.dumps(
                {name: [{'goal': task.goal, 'params': task.params} for task in group]
                 for name, group in suite.items()}, default=parameter_json, sort_keys=True))
        self.assertNotEqual(manifests[0], manifests[1])
        self.assertEqual(android_world_task_identity(json.loads(manifests[0]))[0],
                         android_world_task_identity(json.loads(manifests[1]))[0])
        self.assertNotIn(' at 0x', manifests[0])
        self.assertIn('pixels_sha256', manifests[0])

    def test_image_fixture_changes_are_detected_without_object_identity(self):
        from repro.task_manifest import parameter_json
        original = Image.new('RGB', (2, 2), 'white')
        cloned = original.copy()
        self.assertEqual(parameter_json(original), parameter_json(cloned))
        cloned.putpixel((0, 0), (0, 0, 0))
        self.assertNotEqual(parameter_json(original), parameter_json(cloned))

    def test_every_prepared_task_can_be_copied_for_repeated_environment_audits(self):
        tasks = registry.TaskRegistry().get_registry('android_world')
        suite = suite_utils.create_suite(tasks, n_task_combinations=1, seed=30)
        self.assertEqual(len(suite), 166)
        for name, instances in suite.items():
            with self.subTest(task=name):
                original = instances[0]
                cloned = copy.deepcopy(original)
                self.assertIsNot(cloned, original)
                self.assertEqual(cloned.goal, original.goal)
                self.assertFalse(cloned.initialized)
                if hasattr(original, 'img'):
                    self.assertIsNot(cloned.img, original.img)
                    self.assertEqual(cloned.img.tobytes(), original.img.tobytes())

    def test_frozen_sources_match_archived_bytes(self):
        verify_sources()

    def test_all_three_seeds_produce_the_same_50_instances(self):
        with (ROOT.parent / 'data/aw_category_task_values.csv').open() as stream:
            names = {r['task_class'] for r in csv.DictReader(stream)}
        tasks = registry.TaskRegistry().get_registry('android_world')
        tasks = {name: tasks[name] for name in names}
        self.assertEqual(len(tasks), 50)
        reference = None
        for seed in (30, 31, 32):
            suite = suite_utils.create_suite(tasks, n_task_combinations=1, seed=seed)
            instances = {name: [(task.goal, {k: v for k, v in task.params.items() if k != 'seed'})
                                for task in group] for name, group in suite.items()}
            if reference is not None:
                self.assertEqual(instances, reference)
            reference = instances
            self.assertTrue(all(task.start_on_home_screen for group in suite.values() for task in group))

    def test_archived_coordinate_mapping_uses_999(self):
        self.assertEqual(AndroidWorldActionParser._scale_coord([499, 501], 1080, 2400, 999, 999), (539, 1203))
        self.assertEqual(AndroidWorldActionParser._scale_coord([999, 999], 1080, 2400, 999, 999), (1079, 2399))

    def test_history_matches_archived_user_text_and_image_order(self):
        agent = object.__new__(AndroidWorldQwen3VLAgent)
        agent.prompt_profile = APPGEN_NGC_AMEX_PROMPT_PROFILE
        agent.system_prompt = 'verified prompt'
        agent.history = [{'thought': 'I found it.', 'action_summary': 'click(500, 500)'}]
        messages = agent._build_messages('Open the list', Image.new('RGB', (100, 100)))
        content = messages[-1]['content']
        self.assertEqual([part['type'] for part in content], ['text', 'image'])
        self.assertIn('Task progress', content[0]['text'])
        self.assertIn('Step 1: I found it. click(500, 500);', content[0]['text'])


if __name__ == '__main__':
    unittest.main()
