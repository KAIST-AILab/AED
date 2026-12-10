"""Contracts for the fresh-SFT hierarchical discounted-UCB arm."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from src.ued_teacher import UEDConfig, UEDTeacher
from verl_integration.ued_bridge import UEDBridge, _verified_task_action_issues


CATALOG = {
    "apps": [
        {"category_name": "Tools"},
        {"category_name": "Finance"},
        {"category_name": "Shopping"},
    ]
}


def _config(**overrides) -> UEDConfig:
    values = {
        "seed": 30,
        "sampling_scope": "hierarchical",
        "use_ucb": True,
        "ucb_variant": "discounted",
        "ucb_discount_category": 0.9,
        "ucb_discount_instance": 0.9,
        "ucb_beta_category": 0.5,
        "ucb_beta_instance": 0.5,
        "separate_generation_prior": True,
        "category_sampling": "target_prior",
        "category_staleness_coef": 0.0,
        "instance_staleness_coef": 0.0,
        "curriculum_score_mode": "binary_frontier",
        "level_score_mode": "episode",
        "warmup_levels": 0,
        "replay_prob": 1.0,
        "adaptive_replay": False,
        "edit_prob": 0.0,
    }
    values.update(overrides)
    return UEDConfig(**values)


def _register_scored(
    teacher: UEDTeacher,
    env_id: str,
    category: str,
    score: float,
) -> None:
    teacher.register_env(
        env_id=env_id,
        category=category,
        difficulty={"max_task_path": 4},
        ui_structure_path=f"/fake/{env_id}/ui_structure.json",
    )
    teacher.report_result(
        env_id,
        reward=0.5,
        category=category,
        learning_signal=score,
    )


class DiscountedUCBV30Tests(unittest.TestCase):
    def test_verified_task_action_gate_rejects_unresolved_generator_output(self) -> None:
        valid = {
            "tasks": [{
                "id": "valid",
                "path": ["start", "goal"],
                "transitions": [{
                    "from": "start",
                    "to": "goal",
                    "action": "tap",
                    "resolved": True,
                }],
            }]
        }
        self.assertEqual(_verified_task_action_issues(valid), [])

        invalid = {
            "tasks": [{
                "id": "broken",
                "path": ["start", "goal"],
                "transitions": [{
                    "from": "start",
                    "to": "goal",
                    "action": None,
                    "resolved": False,
                }],
            }]
        }
        self.assertEqual(
            _verified_task_action_issues(invalid),
            [
                ("broken", 0, "resolved_false"),
                ("broken", 0, "missing_action"),
            ],
        )

    def test_discounted_mode_fails_closed_on_invalid_combinations(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires use_ucb=True"):
            UEDTeacher(CATALOG, _config(use_ucb=False))
        with self.assertRaisesRegex(ValueError, "hierarchical sampling_scope"):
            UEDTeacher(CATALOG, _config(sampling_scope="flat"))
        with self.assertRaisesRegex(ValueError, "separate_generation_prior"):
            UEDTeacher(CATALOG, _config(separate_generation_prior=False))
        with self.assertRaisesRegex(ValueError, "category_sampling='target_prior'"):
            UEDTeacher(CATALOG, _config(category_sampling="adaptive"))
        with self.assertRaisesRegex(ValueError, "frontier_variance"):
            UEDTeacher(CATALOG, _config(curriculum_score_mode="positive_advantage"))
        with self.assertRaisesRegex(ValueError, "level_score_mode='episode'"):
            UEDTeacher(CATALOG, _config(level_score_mode="max"))
        with self.assertRaisesRegex(ValueError, "must not be stacked"):
            UEDTeacher(CATALOG, _config(instance_staleness_coef=0.1))
        with self.assertRaisesRegex(ValueError, "0 < gamma < 1"):
            UEDTeacher(CATALOG, _config(ucb_discount_category=0.0))

    def test_binary_frontier_uses_completion_not_dense_actor_rewards(self) -> None:
        teacher = UEDTeacher(CATALOG, _config())
        _register_scored(teacher, "tools_frontier", "tools", 0.0)
        bridge = UEDBridge(
            CATALOG,
            "/tmp/unused-v30-test",
            None,
            teacher=teacher,
            start_async_pool=False,
        )
        bridge.expected_group_size = 8
        dense_actor_rewards = [0.1 * index for index in range(1, 9)]
        completion_bits = [0.0] * 4 + [1.0] * 4

        report = bridge.report(
            {"uid": "tools_frontier"},
            {"uid": [0.0] * 8},
            rewards_grouped_by_uid={"uid": dense_actor_rewards},
            completion_grouped_by_uid={"uid": completion_bits},
            uid_to_taskid={"uid": "task"},
        )

        self.assertEqual(report["tools_frontier"]["learning_signal"], 1.0)
        self.assertAlmostEqual(report["tools_frontier"]["mean_reward"], 0.45)
        self.assertEqual(report["tools_frontier"]["mixed_task_frac"], 1.0)
        self.assertEqual(teacher.buffer["tools_frontier"].score, 1.0)
        self.assertAlmostEqual(
            teacher.buffer["tools_frontier"].reward_latest, 0.45
        )
        with self.assertRaisesRegex(ValueError, "exact complete_correct bits"):
            bridge.report(
                {"bad": "tools_frontier"},
                {"bad": [0.0] * 8},
                rewards_grouped_by_uid={"bad": dense_actor_rewards},
                completion_grouped_by_uid={"bad": [0.0] * 7 + [0.5]},
                uid_to_taskid={"bad": "bad-task"},
            )
        with self.assertRaisesRegex(
            ValueError, "completion/advantage group-size mismatch"
        ):
            bridge.report(
                {"mismatch": "tools_frontier"},
                {"mismatch": [0.0] * 8},
                rewards_grouped_by_uid={"mismatch": dense_actor_rewards},
                completion_grouped_by_uid={"mismatch": [0.0, 1.0]},
                uid_to_taskid={"mismatch": "mismatch-task"},
            )
        with self.assertRaisesRegex(ValueError, "fixed rollout group size G=8"):
            bridge.report(
                {"short": "tools_frontier"},
                {"short": [0.0] * 7},
                rewards_grouped_by_uid={"short": dense_actor_rewards[:7]},
                completion_grouped_by_uid={"short": [0.0] * 6 + [1.0]},
                uid_to_taskid={"short": "short-task"},
            )

    def test_group_informativeness_is_normalized_mixed_group_probability(self) -> None:
        teacher = UEDTeacher(
            CATALOG,
            _config(curriculum_score_mode="group_informativeness"),
        )
        _register_scored(teacher, "tools_group_probability", "tools", 0.0)
        bridge = UEDBridge(
            CATALOG,
            "/tmp/unused-v30-group-probability",
            None,
            teacher=teacher,
            start_async_pool=False,
        )
        bridge.expected_group_size = 8
        completion_bits = [1.0, 1.0] + [0.0] * 6  # p = 0.25
        report = bridge.report(
            {"uid": "tools_group_probability"},
            {"uid": [0.0] * 8},
            rewards_grouped_by_uid={"uid": [0.0] * 8},
            completion_grouped_by_uid={"uid": completion_bits},
            uid_to_taskid={"uid": "task"},
        )
        expected = (1.0 - 0.25**8 - 0.75**8) / (1.0 - 2.0 ** (1 - 8))
        self.assertAlmostEqual(
            report["tools_group_probability"]["learning_signal"], expected
        )

    def test_dense_competence_frontier_uses_verified_route_progress_not_reward_variance(self) -> None:
        teacher = UEDTeacher(
            CATALOG,
            _config(
                curriculum_score_mode="dense_competence_frontier",
                dense_competence_partial_cap=0.5,
            ),
        )
        _register_scored(teacher, "tools_dense_competence", "tools", 0.0)
        bridge = UEDBridge(
            CATALOG,
            "/tmp/unused-v30-dense-competence",
            None,
            teacher=teacher,
            start_async_pool=False,
        )
        bridge.expected_group_size = 8
        completion = [0.0] * 8
        route_progress = [0.0, 0.25, 0.5, 0.75, 1.0, 0.0, 0.5, 1.0]
        report = bridge.report(
            {"uid": "tools_dense_competence"},
            {"uid": [0.0] * 8},
            # Deliberately constant actor returns: learnability must come from
            # verified dense competence, not reward variance.
            rewards_grouped_by_uid={"uid": [1.0 / 3.0] * 8},
            completion_grouped_by_uid={"uid": completion},
            components_grouped_by_uid={
                "uid": {"route_progress": route_progress}
            },
            uid_to_taskid={"uid": "task"},
        )
        mean_competence = sum(0.5 * value for value in route_progress) / 8.0
        expected = 4.0 * mean_competence * (1.0 - mean_competence)
        self.assertAlmostEqual(
            report["tools_dense_competence"]["learning_signal"], expected
        )

    def test_frontier_variance_uses_dense_rewards_and_scales_with_fixed_support(self) -> None:
        teacher = UEDTeacher(
            CATALOG,
            _config(
                curriculum_score_mode="frontier_variance",
                frontier_variance_reward_min=-0.2,
                frontier_variance_reward_max=1.0,
            ),
        )
        _register_scored(teacher, "tools_frontier_variance", "tools", 0.0)
        bridge = UEDBridge(
            CATALOG,
            "/tmp/unused-v30-frontier-variance",
            None,
            teacher=teacher,
            start_async_pool=False,
        )
        bridge.expected_group_size = 8
        # dense rewards in R=[-0.2, 1.0], span = 1.2, 4*Var/span^2 should be 1.0 when 50-50 at extrema.
        rewards = [1.0, -0.2] * 4
        completion = [0.0] * 8
        report = bridge.report(
            {"uid": "tools_frontier_variance"},
            {"uid": [0.0] * 8},
            rewards_grouped_by_uid={"uid": rewards},
            completion_grouped_by_uid={"uid": completion},
            uid_to_taskid={"uid": "task"},
        )
        self.assertEqual(report["tools_frontier_variance"]["learning_signal"], 1.0)

        # constant rewards should collapse to 0.
        report_const = bridge.report(
            {"uid": "tools_frontier_variance"},
            {"uid": [0.0] * 8},
            rewards_grouped_by_uid={"uid": [0.3] * 8},
            completion_grouped_by_uid={"uid": completion},
            uid_to_taskid={"uid": "task"},
        )
        self.assertEqual(report_const["tools_frontier_variance"]["learning_signal"], 0.0)

    def test_report_from_batch_dedupes_completion_and_keeps_dense_reward(self) -> None:
        teacher = UEDTeacher(CATALOG, _config())
        _register_scored(teacher, "tools_batch", "tools", 0.0)
        bridge = UEDBridge(
            CATALOG,
            "/tmp/unused-v30-batch-test",
            None,
            teacher=teacher,
            start_async_pool=False,
        )
        bridge.expected_group_size = 8

        uid: list[str] = []
        traj_uid: list[str] = []
        dense_rewards: list[float] = []
        complete_correct: list[float] = []
        route_progress: list[float] = []
        for index in range(8):
            uid.extend(["uid"] * 2)
            traj_uid.extend([f"traj-{index}"] * 2)
            reward = 0.1 * (index + 1)
            dense_rewards.extend([reward, reward])
            success = float(index >= 4)
            complete_correct.extend([0.0, success])
            route_progress.extend([0.0, (index + 1) / 8.0])
        rows = len(uid)
        batch = SimpleNamespace(
            non_tensor_batch={
                "uid": uid,
                "env_id": ["tools_batch"] * rows,
                "traj_uid": traj_uid,
                "task_id": ["task"] * rows,
                "score_only": [False] * rows,
                "ued_pad": [False] * rows,
                "verl_adjust_pad": [False] * rows,
                "complete_correct": complete_correct,
                "route_progress": route_progress,
            },
            batch={
                "token_level_scores": torch.tensor(dense_rewards).reshape(-1, 1),
                "response_mask": torch.ones((rows, 1)),
            },
        )

        report = bridge.report_from_batch(batch)

        self.assertEqual(report["tools_batch"]["learning_signal"], 1.0)
        self.assertAlmostEqual(report["tools_batch"]["mean_reward"], 0.45)
        self.assertEqual(report["tools_batch"]["mixed_task_frac"], 1.0)
        self.assertAlmostEqual(report["tools_batch"]["complete_correct"], 0.5)
        self.assertAlmostEqual(report["tools_batch"]["route_progress"], 0.5625)
        self.assertAlmostEqual(teacher.buffer["tools_batch"].reward_latest, 0.45)

    def test_batch_metadata_fails_before_teacher_mutation(self) -> None:
        teacher = UEDTeacher(CATALOG, _config())
        _register_scored(teacher, "tools_guarded", "tools", 0.75)
        record = teacher.buffer["tools_guarded"]
        old_score = record.score
        old_visits = record.n_visits
        bridge = UEDBridge(
            CATALOG,
            "/tmp/unused-v30-guard-test",
            None,
            teacher=teacher,
            start_async_pool=False,
        )
        bridge.expected_group_size = 8

        rows = 8
        metadata = {
            "uid": ["uid"] * rows,
            "env_id": ["tools_guarded"] * rows,
            "traj_uid": [f"traj-{index}" for index in range(rows)],
            "task_id": ["task"] * rows,
            "score_only": [False] * rows,
            "ued_pad": [False] * rows,
            "verl_adjust_pad": [False] * rows,
            "complete_correct": [0.0] * rows,
            "wrong_complete": [0.0] * rows,
            "n_steps": [1.0] * rows,
        }
        batch = SimpleNamespace(
            non_tensor_batch=metadata,
            batch={
                "token_level_scores": torch.zeros((rows, 1)),
                "response_mask": torch.ones((rows, 1)),
            },
        )

        metadata["complete_correct"][-1] = float("nan")
        with self.assertRaisesRegex(ValueError, "not finite"):
            bridge.report_from_batch(batch)
        self.assertEqual(record.score, old_score)
        self.assertEqual(record.n_visits, old_visits)

        metadata["complete_correct"][-1] = -1.0
        with self.assertRaisesRegex(ValueError, "exactly 0 or 1"):
            bridge.report_from_batch(batch)
        self.assertEqual(record.n_visits, old_visits)

        metadata["complete_correct"][-1] = 1.0
        metadata["wrong_complete"][-1] = 1.0
        with self.assertRaisesRegex(
            ValueError,
            "both complete_correct and wrong_complete",
        ):
            bridge.report_from_batch(batch)
        self.assertEqual(record.n_visits, old_visits)

        metadata["wrong_complete"][-1] = 0.0
        metadata["env_id"][-1] = "other-env"
        with self.assertRaisesRegex(ValueError, "changes env_id"):
            bridge.report_from_batch(batch)
        self.assertEqual(record.n_visits, old_visits)

    def test_unselected_instance_statistics_decay_in_global_round_time(self) -> None:
        teacher = UEDTeacher(CATALOG, _config())
        teacher.clear_pending_scores()  # round 1
        _register_scored(teacher, "finance_level", "finance", 0.8)
        record = teacher.buffer["finance_level"]
        self.assertEqual(record.ducb_count, 1.0)

        for _ in range(5):
            teacher.clear_pending_scores()
        count, reward_sum = teacher._instance_discounted_stats(record)

        self.assertAlmostEqual(count, 0.9**5)
        self.assertAlmostEqual(reward_sum, 0.8 * (0.9**5))
        self.assertAlmostEqual(reward_sum / count, 0.8)

    def test_category_receives_direct_feedback_only_after_replay(self) -> None:
        teacher = UEDTeacher(CATALOG, _config())
        teacher.clear_pending_scores()
        _register_scored(teacher, "tools_level", "tools", 0.2)
        _register_scored(teacher, "finance_level", "finance", 0.9)
        self.assertEqual(sum(teacher.category_ducb_count.values()), 0.0)

        proposal = teacher.propose()
        self.assertEqual(proposal["mode"], "replay")
        selected_category = proposal["category"]
        teacher.report_result(
            proposal["env_id"],
            reward=0.5,
            category=selected_category,
            learning_signal=0.75,
        )

        self.assertEqual(teacher.category_ducb_count[selected_category], 1.0)
        other_counts = [
            value
            for category, value in teacher.category_ducb_count.items()
            if category != selected_category
        ]
        self.assertTrue(all(value == 0.0 for value in other_counts))
        self.assertEqual(
            teacher.category_ducb_reward_sum[selected_category], 0.75
        )

    def test_pending_pull_is_soft_category_diversity_not_hard_dedup(self) -> None:
        teacher = UEDTeacher(CATALOG, _config())
        teacher.clear_pending_scores()
        _register_scored(teacher, "tools_a", "tools", 1.0)
        _register_scored(teacher, "tools_b", "tools", 1.0)
        _register_scored(teacher, "finance_a", "finance", 0.0)
        teacher.category_ducb_count.update(
            {"tools": 1.0, "finance": 100.0, "shopping": 0.0}
        )
        teacher.category_ducb_reward_sum.update(
            {"tools": 1.0, "finance": 0.0, "shopping": 0.0}
        )
        teacher.category_ducb_last_round.update(
            {category: teacher.round_count for category in teacher.categories}
        )

        first = teacher.propose()
        second = teacher.propose()

        self.assertEqual(first["category"], "tools")
        self.assertEqual(second["category"], "tools")
        self.assertNotEqual(first["env_id"], second["env_id"])
        self.assertEqual(teacher.get_stats()["batch_category_unique"], 1)
        self.assertEqual(teacher.get_stats()["batch_category_max_frac"], 1.0)

    def test_unobserved_categories_get_optimistic_pending_diversity(self) -> None:
        teacher = UEDTeacher(CATALOG, _config())
        teacher.clear_pending_scores()
        _register_scored(teacher, "tools_a", "tools", 0.5)
        _register_scored(teacher, "finance_a", "finance", 0.5)
        _register_scored(teacher, "shopping_a", "shopping", 0.5)

        proposals = [teacher.propose() for _ in range(3)]

        self.assertEqual(len({row["category"] for row in proposals}), 3)
        self.assertEqual(len({row["env_id"] for row in proposals}), 3)
        self.assertEqual(teacher.get_stats()["batch_category_unique"], 3)

    def test_new_generation_uses_prior_and_allows_category_repeat(self) -> None:
        teacher = UEDTeacher(CATALOG, _config(replay_prob=0.0))
        proposals = [teacher.propose() for _ in range(4)]
        categories = [proposal["category"] for proposal in proposals]

        self.assertEqual(len(set(categories[:3])), 3)
        self.assertEqual(len(set(categories)), 3)
        self.assertTrue(all(proposal["mode"] == "new" for proposal in proposals))

    def test_full_buffer_scores_candidate_before_eviction(self) -> None:
        teacher = UEDTeacher(CATALOG, _config(buffer_capacity=2))
        teacher.clear_pending_scores()
        _register_scored(teacher, "tools_old", "tools", 0.8)
        _register_scored(teacher, "finance_old", "finance", 0.7)

        teacher.register_env(
            "shopping_candidate",
            "shopping",
            {"max_task_path": 4},
            "/fake/shopping_candidate/ui_structure.json",
        )
        self.assertEqual(len(teacher.buffer), 3)
        self.assertIn("shopping_candidate", teacher.buffer)

        teacher.report_result(
            "shopping_candidate",
            reward=0.5,
            category="shopping",
            learning_signal=1.0,
        )
        self.assertEqual(len(teacher.buffer), 2)
        self.assertIn("shopping_candidate", teacher.buffer)
        self.assertIn("tools_old", teacher.buffer)
        self.assertNotIn("finance_old", teacher.buffer)

    def test_invalid_unscored_candidate_is_explicitly_discarded(self) -> None:
        teacher = UEDTeacher(CATALOG, _config(buffer_capacity=1))
        teacher.register_env(
            "invalid",
            "tools",
            {"max_task_path": 4},
            "/fake/invalid/ui_structure.json",
        )
        self.assertTrue(teacher.discard_unscored_env("invalid"))
        self.assertNotIn("invalid", teacher.buffer)

    def test_all_incomplete_score_only_group_does_not_leak_unscored_env(self) -> None:
        teacher = UEDTeacher(CATALOG, _config())
        teacher.register_env(
            "incomplete",
            "tools",
            {"max_task_path": 4},
            "/fake/incomplete/ui_structure.json",
        )
        teacher.mark_pending_score("incomplete")
        bridge = UEDBridge(
            CATALOG,
            "/tmp/unused-v30-incomplete-test",
            None,
            teacher=teacher,
            start_async_pool=False,
        )
        bridge.expected_group_size = 8
        rows = 7
        batch = SimpleNamespace(
            non_tensor_batch={
                "uid": ["uid"] * rows,
                "env_id": ["incomplete"] * rows,
                "traj_uid": [f"traj-{index}" for index in range(rows)],
                "task_id": ["task"] * rows,
                "score_only": [True] * rows,
                "ued_pad": [False] * rows,
                "verl_adjust_pad": [False] * rows,
            },
            batch={
                "token_level_scores": torch.zeros((rows, 1)),
                "response_mask": torch.ones((rows, 1)),
            },
        )

        self.assertEqual(bridge.report_from_batch(batch), {})
        self.assertNotIn("incomplete", teacher.buffer)

    def test_one_incomplete_task_skips_whole_replay_environment_update(self) -> None:
        teacher = UEDTeacher(CATALOG, _config())
        _register_scored(teacher, "replay", "tools", 0.8)
        old_score = teacher.buffer["replay"].score
        old_visits = teacher.buffer["replay"].n_visits
        bridge = UEDBridge(
            CATALOG,
            "/tmp/unused-v30-partial-test",
            None,
            teacher=teacher,
            start_async_pool=False,
        )
        bridge.expected_group_size = 8
        specs = [("complete", "task-a", 8), ("incomplete", "task-b", 7)]
        uid: list[str] = []
        task_id: list[str] = []
        traj_uid: list[str] = []
        for group_uid, task, count in specs:
            uid.extend([group_uid] * count)
            task_id.extend([task] * count)
            traj_uid.extend(f"{group_uid}-{index}" for index in range(count))
        rows = len(uid)
        batch = SimpleNamespace(
            non_tensor_batch={
                "uid": uid,
                "env_id": ["replay"] * rows,
                "traj_uid": traj_uid,
                "task_id": task_id,
                "score_only": [False] * rows,
                "ued_pad": [False] * rows,
                "verl_adjust_pad": [False] * rows,
            },
            batch={
                "token_level_scores": torch.zeros((rows, 1)),
                "response_mask": torch.ones((rows, 1)),
            },
        )

        self.assertEqual(bridge.report_from_batch(batch), {})
        self.assertEqual(teacher.buffer["replay"].score, old_score)
        self.assertEqual(teacher.buffer["replay"].n_visits, old_visits)

    def test_discounted_state_round_trips_and_legacy_resume_fails(self) -> None:
        teacher = UEDTeacher(CATALOG, _config())
        teacher.clear_pending_scores()
        _register_scored(teacher, "shopping_level", "shopping", 0.6)
        teacher.category_ducb_count["shopping"] = 2.5
        teacher.category_ducb_reward_sum["shopping"] = 1.5
        teacher.category_ducb_last_round["shopping"] = teacher.round_count

        with tempfile.TemporaryDirectory() as temporary:
            state_path = Path(temporary) / "teacher.json"
            teacher.save(state_path)
            restored = UEDTeacher(CATALOG, _config())
            restored.load(state_path)
            self.assertEqual(restored.round_count, teacher.round_count)
            self.assertEqual(restored.category_ducb_count, teacher.category_ducb_count)
            self.assertEqual(
                restored.buffer["shopping_level"].ducb_reward_sum,
                teacher.buffer["shopping_level"].ducb_reward_sum,
            )

            mismatched = UEDTeacher(
                CATALOG,
                _config(ucb_discount_category=0.8),
            )
            with self.assertRaisesRegex(ValueError, "contract mismatch"):
                mismatched.load(state_path)

            legacy_path = Path(temporary) / "legacy.json"
            legacy_path.write_text(
                json.dumps({"state_version": 2, "buffer": {}}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "version-3"):
                restored.load(legacy_path)


if __name__ == "__main__":
    unittest.main()
