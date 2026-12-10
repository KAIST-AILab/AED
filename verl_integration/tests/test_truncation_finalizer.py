"""CPU-only contract tests for external AppGen rollout truncation."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

_TRUNCATION_PATH = (
    Path(__file__).resolve().parents[1] / "mobilegui" / "truncation.py"
)
_SPEC = importlib.util.spec_from_file_location(
    "appgen_truncation_contract", _TRUNCATION_PATH
)
_TRUNCATION = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_TRUNCATION)
apply_external_truncation = _TRUNCATION.apply_external_truncation


class ExternalTruncationContractTest(unittest.TestCase):
    def test_rollout_helper_updates_episode_and_final_step_once(self):
        class Manager:
            calls = 0

            def finalize_truncated(self, active):
                self.calls += 1
                self.asserted_active = list(active)
                return (
                    [-0.1, -999.0],
                    [True, True],
                    [
                        {
                            "complete_correct": 0.0,
                            "target_reached_no_complete": 1.0,
                        },
                        {},
                    ],
                )

        manager = Manager()
        episode_rewards = np.array([0.1, 1.0], dtype=np.float32)
        rows = [
            [{"rewards": 0.04}, {"rewards": 0.06}],
            [{"rewards": 1.0}],
        ]
        infos = [[{}, {}], [{"won": True}]]
        done = apply_external_truncation(
            envs=manager,
            is_done=np.array([False, True]),
            total_batch_list=rows,
            total_infos=infos,
            episode_rewards=episode_rewards,
        )

        self.assertEqual(manager.asserted_active, [True, False])
        self.assertEqual(done.tolist(), [True, True])
        self.assertAlmostEqual(float(episode_rewards[0]), 0.0, places=6)
        self.assertAlmostEqual(sum(row["rewards"] for row in rows[0]), 0.0)
        self.assertEqual(rows[1][-1]["rewards"], 1.0)

        apply_external_truncation(
            envs=manager,
            is_done=done,
            total_batch_list=rows,
            total_infos=infos,
            episode_rewards=episode_rewards,
        )
        self.assertEqual(manager.calls, 1)

    def test_worker_finalizer_is_idempotent_and_counts_non_complete(self):
        # Import here so the pure helper test remains useful outside the full
        # verl image; the Docker contract stage has all worker dependencies.
        from verl_integration.mobilegui.envs import AppGenMultiProcessEnv

        worker = AppGenMultiProcessEnv.__new__(AppGenMultiProcessEnv)
        env = SimpleNamespace(
            _done=False,
            _current_page="target",
            _target_page="target",
            _state_matches=lambda state: not state,
            _ui={"app": {"application_id": "fixture"}},
            _pages={"target": {"application_id": "fixture"}},
        )
        worker.envs = [env]
        worker._loaded_path = ["/fixture/ui_structure.json"]
        worker.dense_reward = True
        worker.dense_reward_emission = "delta"
        worker._dense = [{"actions": ["tap"]}]
        worker._dense_previous_score = [0.1]
        worker._dense_score = lambda *_args, **_kwargs: (
            0.0,
            {"target_reach": 1.0, "complete_correct": 0.0},
        )

        correction, finalized, info = worker._sync_finalize_truncated(0, True)
        self.assertTrue(finalized)
        self.assertAlmostEqual(correction, -0.1)
        self.assertTrue(env._done)
        self.assertFalse(info["won"])
        self.assertEqual(info["complete"], 0.0)
        self.assertEqual(info["complete_correct"], 0.0)
        self.assertEqual(info["target_reached_no_complete"], 1.0)
        self.assertEqual(worker._term_n, 1)
        self.assertEqual(worker._term_k, 0)

        correction, finalized, _info = worker._sync_finalize_truncated(0, True)
        self.assertFalse(finalized)
        self.assertEqual(correction, 0.0)
        self.assertEqual(worker._term_n, 1)

    def test_installed_rollout_loop_contains_finalizer_before_success(self):
        import agent_system.multi_turn_rollout.rollout_loop as rollout_loop

        path = Path(rollout_loop.__file__)
        source = path.read_text()
        compile(source, str(path), "exec")
        sentinel = "AppGen-external-truncation-finalizer-v1"
        self.assertEqual(source.count(sentinel), 1)
        self.assertLess(
            source.index("apply_external_truncation("),
            source.index("envs.success_evaluator("),
        )


if __name__ == "__main__":
    unittest.main()
