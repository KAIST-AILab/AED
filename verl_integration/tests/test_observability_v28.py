from __future__ import annotations

from types import SimpleNamespace
import unittest

import numpy as np

from verl_integration.observability import (
    ObservabilityContractError,
    compute_batch_observability,
)


class _TensorRows:
    """Tiny tensor-like rows sufficient for dependency-free unit tests."""

    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float32)

    def __len__(self):
        return len(self.values)

    def __getitem__(self, item):
        return self.values[item]


def _bridge():
    records = {
        "env_health": SimpleNamespace(category="health_and_fitness"),
        "env_health_2": SimpleNamespace(category="health_and_fitness"),
        "env_tools": SimpleNamespace(category="tools"),
        "env_travel": SimpleNamespace(category="travel_and_local"),
    }
    teacher = SimpleNamespace(
        buffer=records,
        categories=["health_and_fitness", "tools", "travel_and_local", "finance"],
        category_select_counts={
            "health_and_fitness": 10,
            "tools": 5,
            "travel_and_local": 1,
            "finance": 0,
        },
        config=SimpleNamespace(use_ucb=False),
    )
    return SimpleNamespace(teacher=teacher, levels_per_round=4)


def _batch(
    group_specs,
    *,
    duplicate_steps=False,
    add_padding=False,
    warmup_uids=(),
    task_lengths=None,
):
    categories = {
        "env_health": "health_and_fitness",
        "env_health_2": "health_and_fitness",
        "env_tools": "tools",
        "env_travel": "travel_and_local",
    }
    rows = []
    task_lengths = dict(task_lengths or {})
    for uid, env_id, task_id, successes in group_specs:
        for trajectory, success in enumerate(successes):
            copies = 2 if duplicate_steps else 1
            for step in range(copies):
                rows.append(
                    {
                        "uid": uid,
                        "traj_uid": f"{uid}-traj-{trajectory}",
                        "env_id": env_id,
                        "task_id": task_id,
                        "ued_category": categories[env_id],
                        "ued_warmup": uid in set(warmup_uids),
                        "ued_task_length": int(task_lengths.get(uid, 3)),
                        "complete_correct": float(success and step == copies - 1),
                        "ued_pad": False,
                        "verl_adjust_pad": False,
                        "reward": float(success and step == copies - 1),
                    }
                )
    if add_padding:
        rows.extend(
            [
                {
                    "uid": "ued-pad",
                    "traj_uid": "ued-pad-traj",
                    "env_id": None,
                    "task_id": "__ued_pad__",
                    "ued_category": "",
                    "ued_warmup": False,
                    "ued_task_length": 0,
                    "complete_correct": 1.0,
                    "ued_pad": True,
                    "verl_adjust_pad": False,
                    "reward": 1.0,
                },
                {
                    **rows[0],
                    "complete_correct": 1.0,
                    "verl_adjust_pad": True,
                    "reward": 1.0,
                },
            ]
        )
    non_tensor = {
        key: np.asarray([row[key] for row in rows], dtype=object)
        for key in (
            "uid",
            "traj_uid",
            "env_id",
            "task_id",
            "ued_category",
            "ued_warmup",
            "ued_task_length",
            "complete_correct",
            "ued_pad",
            "verl_adjust_pad",
        )
    }
    reward = [[row["reward"]] for row in rows]
    return SimpleNamespace(
        non_tensor_batch=non_tensor,
        batch={
            "token_level_scores": _TensorRows(reward),
            "response_mask": _TensorRows([[1.0] for _ in rows]),
        },
    )


class BatchObservabilityTest(unittest.TestCase):
    def test_env_row_length_uses_declared_transitions_not_path_proxy(self):
        from verl_integration.ued_bridge import UEDBridge

        task = {
            "task_id": "stateful",
            "start_page": "same",
            "target_page": "same",
            "target_state": {"saved": True},
            "task_description": "Change three states on one page",
            "task_length": 99,  # deliberately wrong legacy/path proxy
            "transitions": [{"action": "tap"} for _ in range(3)],
        }
        row = UEDBridge._env_kwargs_row(
            env_id="env_health",
            category="health_and_fitness",
            ui_path="/tmp/ui_structure.json",
            task=task,
            mode="new",
            score_only=True,
        )
        self.assertEqual(row["ued_task_length"], 3)

    def test_histogram_fractions_dedupe_steps_and_padding(self):
        batch = _batch(
            [
                ("all-fail", "env_health", "task-a", [0] * 8),
                ("mixed", "env_tools", "task-b", [1, 1, 0, 0, 0, 0, 0, 0]),
                ("all-pass", "env_travel", "task-c", [1] * 8),
            ],
            duplicate_steps=True,
            add_padding=True,
        )
        metrics = compute_batch_observability(batch, _bridge())

        self.assertEqual(metrics["ued/group_observed_count"], 3.0)
        self.assertEqual(metrics["ued/group_complete_count"], 3.0)
        self.assertEqual(metrics["ued/group_success_k_0"], 1.0)
        self.assertEqual(metrics["ued/group_success_k_2"], 1.0)
        self.assertEqual(metrics["ued/group_success_k_8"], 1.0)
        self.assertAlmostEqual(metrics["ued/all_fail_group_frac"], 1 / 3)
        self.assertAlmostEqual(metrics["ued/informative_group_frac"], 1 / 3)
        self.assertAlmostEqual(metrics["ued/all_pass_group_frac"], 1 / 3)
        self.assertAlmostEqual(metrics["ued/pre_mask_episode_reward_mean"], 10 / 24)

    def test_category_slots_and_task_rows_are_not_trajectory_weighted(self):
        batch = _batch(
            [
                ("health-a", "env_health", "task-a", [0] * 8),
                ("health-b", "env_health", "task-b", [0] * 8),
                ("tools-a", "env_tools", "task-c", [0] * 8),
                ("travel-a", "env_travel", "task-d", [0] * 8),
            ]
        )
        metrics = compute_batch_observability(batch, _bridge())

        self.assertEqual(metrics["ued/category_slot_count"], 3.0)
        self.assertEqual(metrics["ued/category_unique_count"], 3.0)
        self.assertAlmostEqual(metrics["ued/category_effective_categories"], 3.0)
        self.assertEqual(metrics["ued/category_task_row_count"], 4.0)
        self.assertEqual(
            metrics["ued/category_task_row_count/health_and_fitness"], 2.0
        )
        self.assertAlmostEqual(
            metrics["ued/category_task_row_frac/health_and_fitness"], 0.5
        )
        self.assertEqual(metrics["ued/category_slot_count/finance"], 0.0)
        self.assertEqual(
            metrics["ued/category_cumulative_proposal_count/health_and_fitness"],
            10.0,
        )
        self.assertAlmostEqual(
            metrics["ued/category_cumulative_proposal_frac/health_and_fitness"],
            10 / 16,
        )
        self.assertEqual(metrics["ued/category_buffer_count/health_and_fitness"], 2.0)
        self.assertAlmostEqual(metrics["ued/category_buffer_frac/health_and_fitness"], 0.5)

    def test_incomplete_group_is_explicit_not_counted_all_fail(self):
        batch = _batch(
            [("partial", "env_health", "task-a", [0, 0, 0, 0])]
        )
        metrics = compute_batch_observability(batch, _bridge())

        self.assertEqual(metrics["ued/group_incomplete_count"], 1.0)
        self.assertEqual(metrics["ued/group_success_k_0"], 0.0)
        self.assertEqual(metrics["ued/all_fail_group_frac"], 0.0)

    def test_task_length_summary_and_fixed_bins_dedupe_trajectories(self):
        specs = [
            ("length-4", "env_health", "task-a", [0] * 8),
            ("length-5", "env_health", "task-b", [0] * 8),
            ("length-9", "env_tools", "task-c", [0] * 8),
            ("length-13", "env_tools", "task-d", [0] * 8),
            ("length-17", "env_travel", "task-e", [0] * 8),
        ]
        lengths = {
            "length-4": 4,
            "length-5": 5,
            "length-9": 9,
            "length-13": 13,
            "length-17": 17,
        }
        metrics = compute_batch_observability(
            _batch(specs, duplicate_steps=True, task_lengths=lengths), _bridge()
        )
        self.assertEqual(metrics["ued/task_length_task_row_count"], 5.0)
        self.assertEqual(metrics["ued/task_length_min"], 4.0)
        self.assertEqual(metrics["ued/task_length_max"], 17.0)
        self.assertAlmostEqual(metrics["ued/task_length_mean"], 9.6)
        for label in ("1_4", "5_8", "9_12", "13_16", "17_plus"):
            self.assertEqual(metrics[f"ued/task_length_bin_{label}_count"], 1.0)
            self.assertAlmostEqual(metrics[f"ued/task_length_bin_{label}_frac"], 0.2)

    def test_invalid_nonpad_task_length_fails_closed(self):
        batch = _batch([("g", "env_health", "task-a", [0] * 8)])
        batch.non_tensor_batch["ued_task_length"][:] = 0
        with self.assertRaisesRegex(ObservabilityContractError, "positive integer"):
            compute_batch_observability(batch, _bridge())

    def test_evicted_selected_level_uses_immutable_row_category(self):
        batch = _batch([("g", "env_health", "task-a", [0] * 8)])
        bridge = _bridge()
        del bridge.teacher.buffer["env_health"]
        metrics = compute_batch_observability(batch, bridge)
        self.assertEqual(
            metrics["ued/category_slot_count/health_and_fitness"], 1.0
        )
        self.assertEqual(metrics["ued/category_buffer_count/health_and_fitness"], 1.0)

    def test_unconfigured_row_category_fails_closed(self):
        batch = _batch([("g", "env_health", "task-a", [0] * 8)])
        batch.non_tensor_batch["ued_category"][:] = "unknown"
        with self.assertRaisesRegex(
            ObservabilityContractError, "is not configured"
        ):
            compute_batch_observability(batch, _bridge())

    def test_non_warmup_ucb_duplicate_categories_fail_closed(self):
        batch = _batch(
            [
                ("health-a", "env_health", "task-a", [0] * 8),
                ("health-b", "env_health_2", "task-b", [0] * 8),
            ]
        )
        bridge = _bridge()
        bridge.teacher.config.use_ucb = True
        with self.assertRaisesRegex(ObservabilityContractError, "duplicate categories"):
            compute_batch_observability(batch, bridge)

    def test_discounted_ucb_duplicate_categories_are_soft_not_contract_error(self):
        batch = _batch(
            [
                ("health-a", "env_health", "task-a", [0] * 8),
                ("health-b", "env_health_2", "task-b", [0] * 8),
            ]
        )
        bridge = _bridge()
        bridge.teacher.config.use_ucb = True
        bridge.teacher.config.ucb_variant = "discounted"
        metrics = compute_batch_observability(batch, bridge)
        self.assertEqual(metrics["ued/category_duplicate_slot_count"], 1.0)
        self.assertEqual(metrics["ued/category_distinctness_audit_applied"], 0.0)

    def test_warmup_exposure_is_logged_but_not_subject_to_ucb_audit(self):
        batch = _batch(
            [
                ("health-a", "env_health", "task-a", [0] * 8),
                ("health-b", "env_health_2", "task-b", [0] * 8),
            ],
            warmup_uids={"health-a", "health-b"},
        )
        bridge = _bridge()
        bridge.teacher.config.use_ucb = True
        metrics = compute_batch_observability(batch, bridge)
        self.assertEqual(metrics["ued/category_warmup_batch"], 1.0)
        self.assertEqual(metrics["ued/category_duplicate_slot_count"], 1.0)
        self.assertEqual(metrics["ued/category_distinctness_audit_applied"], 0.0)

    def test_uid_cannot_change_task_across_rows(self):
        batch = _batch(
            [
                ("same", "env_health", "task-a", [0] * 4),
                ("same", "env_tools", "task-b", [0] * 4),
            ]
        )
        with self.assertRaisesRegex(ObservabilityContractError, "multiple level/tasks"):
            compute_batch_observability(batch, _bridge())


if __name__ == "__main__":
    unittest.main()
