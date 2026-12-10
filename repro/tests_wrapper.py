"""Exercise task reset, model answers and native validators through the wrapper."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

from android_world.env import interface, json_action
from android_world.task_evals.information_retrieval.information_retrieval import InformationRetrieval
from android_world.task_evals.information_retrieval.proto import task_pb2
from qwen3vl.adapters.android_world import AndroidWorldQwen3VLAgent
from repro.paper_agent import ROOT, make_agent


class QuestionFixture(InformationRetrieval):
    @property
    def task_template(self):
        task = task_pb2.Task(name='QuestionFixture', prompt='Is this a todo?')
        task.success_criteria.expectations.add(
            expected_value='True', match_type=task_pb2.Expectation.STRING_MATCH)
        return task

    @classmethod
    def generate_random_params(cls):
        return {}


class AnswerForwardingTests(unittest.TestCase):
    def setUp(self):
        self.raw = interface.AsyncAndroidEnv(mock.Mock())
        self.raw.display_message = mock.Mock()
        def initialize_without_weights(agent, environment, **kwargs):
            agent._env = environment
        args = SimpleNamespace(model_path='/unused-model-fixture', device='cpu')
        with mock.patch.object(AndroidWorldQwen3VLAgent, '__init__', initialize_without_weights), \
                mock.patch('repro.serve.verified_prompt', return_value=(ROOT / 'exact_system_prompt.txt').read_text()):
            self.agent = make_agent(self.raw, args)
        self.wrapped = self.agent.env

    def initialize_question(self):
        task = QuestionFixture({})
        # Only device I/O is mocked. Native task reset, proto initialization,
        # AsyncAndroidEnv ANSWER handling and native answer matching all run.
        with mock.patch.object(task, 'initialize_device_time'):
            task.initialize_task(self.wrapped)
        return task

    def test_correct_model_answer_reaches_native_validator(self):
        task = self.initialize_question()
        self.wrapped.execute_action(json_action.JSONAction(action_type='answer', text='True'))
        self.assertEqual(self.wrapped.interaction_cache, 'True')
        self.assertEqual(self.raw.interaction_cache, 'True')
        self.assertEqual(task.is_successful(self.wrapped), 1.0)

    def test_wrong_or_missing_answer_still_scores_zero(self):
        task = self.initialize_question()
        self.assertEqual(task.is_successful(self.wrapped), 0.0)
        self.wrapped.execute_action(json_action.JSONAction(action_type='answer', text='False'))
        self.assertEqual(task.is_successful(self.wrapped), 0.0)

    def test_next_task_reset_clears_both_views_without_stale_credit(self):
        self.initialize_question()
        self.wrapped.execute_action(json_action.JSONAction(action_type='answer', text='True'))
        next_task = self.initialize_question()
        self.assertEqual(self.raw.interaction_cache, '')
        self.assertEqual(self.wrapped.interaction_cache, '')
        self.assertEqual(next_task.is_successful(self.wrapped), 0.0)
        self.assertNotIn('interaction_cache', self.wrapped.__dict__)


if __name__ == '__main__':
    unittest.main()
