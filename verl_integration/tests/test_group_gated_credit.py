"""Contracts for completion-first, group-gated GRPO credit."""

from __future__ import annotations

import math
import os
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from verl_integration.group_gated_credit import (
    GroupGatedCreditError,
    apply_group_gated_advantages,
)


def _batch(
    trajectories: list[dict[str, float | str | bool]],
    *,
    token_count: int = 3,
) -> SimpleNamespace:
    rows = len(trajectories)
    metadata: dict[str, list] = {
        "uid": [],
        "traj_uid": [],
        "complete_correct": [],
        "wrong_complete": [],
        "target_reach": [],
        "target_reached_no_complete": [],
        "app_entry": [],
        "stateful_same_page": [],
        "route_progress": [],
        "n_steps": [],
        "score_only": [],
        "ued_pad": [],
        "verl_adjust_pad": [],
    }
    for index, trajectory in enumerate(trajectories):
        metadata["uid"].append(trajectory.get("uid", "task"))
        metadata["traj_uid"].append(
            trajectory.get("traj_uid", f"trajectory-{index}")
        )
        for key in (
            "complete_correct",
            "wrong_complete",
            "target_reach",
            "target_reached_no_complete",
            "app_entry",
            "stateful_same_page",
            "route_progress",
        ):
            metadata[key].append(float(trajectory.get(key, 0.0)))
        metadata["n_steps"].append(float(trajectory.get("n_steps", 1.0)))
        for key in ("score_only", "ued_pad", "verl_adjust_pad"):
            metadata[key].append(bool(trajectory.get(key, False)))

    response_mask = torch.tensor(
        [[1.0] * (token_count - 1) + [0.0] for _ in range(rows)]
    )
    return SimpleNamespace(
        non_tensor_batch=metadata,
        batch={
            "advantages": torch.full((rows, token_count), 7.0),
            "response_mask": response_mask,
        },
    )


class GroupGatedCreditTests(unittest.TestCase):
    def test_disabled_is_a_strict_noop(self) -> None:
        batch = _batch([{} for _ in range(4)])
        before = batch.batch["advantages"].clone()

        metrics = apply_group_gated_advantages(
            batch,
            expected_group_size=4,
            curriculum_score_mode="binary_frontier",
            enabled=False,
        )

        self.assertTrue(torch.equal(batch.batch["advantages"], before))
        self.assertEqual(metrics, {"ued/group_gated_credit_enabled": 0.0})

    def test_mixed_group_uses_only_binary_completion(self) -> None:
        batch = _batch(
            [
                {"complete_correct": 0.0, "route_progress": 1.0},
                {"complete_correct": 0.0, "target_reach": 1.0},
                {"complete_correct": 1.0, "route_progress": 0.0},
                {"complete_correct": 1.0, "route_progress": 1.0},
            ]
        )

        metrics = apply_group_gated_advantages(
            batch,
            expected_group_size=4,
            curriculum_score_mode="binary_frontier",
            enabled=True,
            epsilon=1e-12,
        )

        expected_magnitude = 0.5 / math.sqrt(1.0 / 3.0)
        actual = batch.batch["advantages"]
        self.assertTrue(
            torch.allclose(
                actual[:, 0],
                torch.tensor(
                    [
                        -expected_magnitude,
                        -expected_magnitude,
                        expected_magnitude,
                        expected_magnitude,
                    ]
                ),
                atol=1e-6,
            )
        )
        self.assertTrue(torch.equal(actual[:, -1], torch.zeros(4)))
        self.assertEqual(metrics["ued/credit_mixed_group_count"], 1.0)
        self.assertEqual(metrics["ued/credit_progress_group_count"], 0.0)

    def test_all_fail_falls_back_to_route_neutral_verified_progress(self) -> None:
        batch = _batch(
            [
                {"wrong_complete": 1.0, "target_reach": 1.0},
                {"route_progress": 0.5},
                {"app_entry": 1.0, "route_progress": 0.5},
                {"target_reached_no_complete": 1.0},
            ]
        )

        metrics = apply_group_gated_advantages(
            batch,
            expected_group_size=4,
            curriculum_score_mode="binary_frontier",
            enabled=True,
            epsilon=1e-12,
        )

        values = batch.batch["advantages"][:, 0]
        self.assertLess(values[0], values[1])
        self.assertLess(values[1], values[2])
        self.assertLess(values[2], values[3])
        self.assertAlmostEqual(float(values.mean()), 0.0, places=6)
        self.assertAlmostEqual(float(values.std()), 1.0, places=6)
        self.assertEqual(metrics["ued/credit_all_fail_group_count"], 1.0)
        self.assertEqual(metrics["ued/credit_progress_group_count"], 1.0)

    @mock.patch.dict(os.environ, {"APPGEN_CREDIT_TOKEN_BALANCE": "True"})
    def test_duplicate_step_rows_get_one_trajectory_vote(self) -> None:
        trajectories = [
            {
                "traj_uid": "a",
                "route_progress": 0.0,
                "n_steps": 1.0,
            },
            {
                "traj_uid": "a",
                "app_entry": 1.0,
                "route_progress": 0.5,
                "n_steps": 2.0,
            },
            {
                "traj_uid": "b",
                "target_reach": 1.0,
                "n_steps": 1.0,
            },
        ]
        batch = _batch(trajectories)

        apply_group_gated_advantages(
            batch,
            expected_group_size=2,
            curriculum_score_mode="binary_frontier",
            enabled=True,
            epsilon=1e-12,
        )

        advantages = batch.batch["advantages"][:, 0]
        self.assertEqual(float(advantages[0]), float(advantages[1]))
        self.assertLess(float(advantages[0]), float(advantages[2]))
        active_mask = batch.batch["response_mask"]
        trajectory_a_mass = float(
            (batch.batch["advantages"][:2] * active_mask[:2]).sum()
        )
        trajectory_b_mass = float(
            (batch.batch["advantages"][2:] * active_mask[2:]).sum()
        )
        self.assertAlmostEqual(
            trajectory_a_mass,
            -trajectory_b_mass,
            places=6,
        )

    def test_token_balance_default_off_keeps_mixed_groups_pure_zscore(self) -> None:
        """A/B purity: with the default env, unequal trajectory lengths must
        NOT rescale mixed-group advantages — pure completion z-scores only."""
        batch = _batch(
            [
                {"uid": "g", "traj_uid": "fail", "complete_correct": 0.0},
                {"uid": "g", "traj_uid": "succ", "complete_correct": 1.0},
            ],
            token_count=9,
        )
        mask = batch.batch["response_mask"]
        mask.zero_()
        mask[0, :2] = 1.0
        mask[1, :8] = 1.0

        metrics = apply_group_gated_advantages(
            batch,
            expected_group_size=2,
            curriculum_score_mode="binary_frontier",
            enabled=True,
            epsilon=1e-12,
        )

        # Bessel z-score of [0, 1]: +-(0.5 / sqrt(0.5)) regardless of length.
        expected = 0.5 / math.sqrt(0.5)
        actual = batch.batch["advantages"]
        self.assertTrue(
            torch.allclose(
                (actual * mask).sum(dim=-1) / mask.sum(dim=-1),
                torch.tensor([-expected, expected]),
                atol=1e-6,
            )
        )
        # scaling off => no scale was applied to any group
        self.assertEqual(
            metrics["ued/credit_token_balance_scale_max"], 0.0
        )

    def test_wrong_stop_ranks_strictly_below_zero_progress_timeout(self) -> None:
        """S4: in an all-fail group, an incorrect terminate must receive a
        strictly lower advantage than a do-nothing timeout (no tie at 0.0)."""
        batch = _batch(
            [
                {"uid": "af", "traj_uid": "wrong", "wrong_complete": 1.0},
                {"uid": "af", "traj_uid": "t1"},
                {"uid": "af", "traj_uid": "t2"},
                {"uid": "af", "traj_uid": "t3"},
            ]
        )

        metrics = apply_group_gated_advantages(
            batch,
            expected_group_size=4,
            curriculum_score_mode="binary_frontier",
            enabled=True,
            epsilon=1e-12,
        )

        adv = batch.batch["advantages"][:, 0]
        self.assertLess(float(adv[0]), float(adv[1]))
        self.assertAlmostEqual(float(adv[1]), float(adv[2]), places=6)
        # progress fallback engaged (nonzero variance), not constant-progress
        self.assertEqual(metrics["ued/credit_progress_group_count"], 1.0)
        self.assertEqual(
            metrics["ued/credit_constant_progress_group_count"], 0.0
        )

    def test_route_progress_survives_component_channel(self) -> None:
        """S3 telescope tripwire: the progress channel the all-fail branch
        consumes must stay wired through envs._COMPONENT_KEYS — silently
        dropping it would starve the fallback without any loud failure."""
        from verl_integration.mobilegui import envs as mobile_envs

        self.assertIn("route_progress", mobile_envs._COMPONENT_KEYS)

    @mock.patch.dict(os.environ, {"APPGEN_CREDIT_TOKEN_BALANCE": "True"})
    def test_token_mean_balancing_is_global_across_uid_groups(self) -> None:
        batch = _batch(
            [
                {
                    "uid": "short",
                    "traj_uid": "short-fail",
                    "complete_correct": 0.0,
                },
                {
                    "uid": "short",
                    "traj_uid": "short-success",
                    "complete_correct": 1.0,
                },
                {
                    "uid": "long",
                    "traj_uid": "long-fail",
                    "complete_correct": 0.0,
                },
                {
                    "uid": "long",
                    "traj_uid": "long-success",
                    "complete_correct": 1.0,
                },
            ],
            token_count=9,
        )
        mask = batch.batch["response_mask"]
        mask.zero_()
        mask[:2, :2] = 1.0
        mask[2:, :8] = 1.0

        metrics = apply_group_gated_advantages(
            batch,
            expected_group_size=2,
            curriculum_score_mode="binary_frontier",
            enabled=True,
            epsilon=1e-12,
        )

        per_trajectory_mass = (
            batch.batch["advantages"].abs() * mask
        ).sum(dim=-1)
        self.assertTrue(
            torch.allclose(
                per_trajectory_mass,
                per_trajectory_mass[0].expand_as(per_trajectory_mass),
                atol=1e-6,
            )
        )
        self.assertAlmostEqual(
            metrics["ued/credit_token_balance_reference_tokens"],
            5.0,
            places=6,
        )

    def test_all_success_constant_progress_and_incomplete_groups_are_zero(self) -> None:
        groups: list[dict[str, float | str]] = []
        groups.extend(
            {"uid": "success", "complete_correct": 1.0}
            for _ in range(4)
        )
        groups.extend(
            {"uid": "constant", "route_progress": 0.0}
            for _ in range(4)
        )
        groups.extend(
            {"uid": "incomplete", "route_progress": index / 3.0}
            for index in range(3)
        )
        batch = _batch(groups)

        metrics = apply_group_gated_advantages(
            batch,
            expected_group_size=4,
            curriculum_score_mode="binary_frontier",
            enabled=True,
        )

        self.assertTrue(
            torch.equal(
                batch.batch["advantages"],
                torch.zeros_like(batch.batch["advantages"]),
            )
        )
        self.assertEqual(metrics["ued/credit_all_success_group_count"], 1.0)
        self.assertEqual(
            metrics["ued/credit_constant_progress_group_count"],
            1.0,
        )
        self.assertEqual(metrics["ued/credit_incomplete_group_count"], 1.0)

    def test_same_page_state_task_ignores_reset_true_page_and_app_signals(
        self,
    ) -> None:
        batch = _batch(
            [
                {
                    "stateful_same_page": 1.0,
                    "app_entry": 1.0,
                    "route_progress": 1.0,
                }
                for _ in range(4)
            ]
        )

        metrics = apply_group_gated_advantages(
            batch,
            expected_group_size=4,
            curriculum_score_mode="binary_frontier",
            enabled=True,
        )

        self.assertTrue(
            torch.equal(
                batch.batch["advantages"],
                torch.zeros_like(batch.batch["advantages"]),
            )
        )
        self.assertEqual(
            metrics["ued/credit_constant_progress_group_count"],
            1.0,
        )

    def test_latest_state_replaces_best_ever_progress(self) -> None:
        batch = _batch(
            [
                {
                    "traj_uid": "regressed",
                    "target_reach": 1.0,
                    "route_progress": 1.0,
                    "n_steps": 1.0,
                },
                {
                    "traj_uid": "regressed",
                    "target_reach": 0.0,
                    "route_progress": 0.0,
                    "n_steps": 2.0,
                },
                {
                    "traj_uid": "never-progressed",
                    "n_steps": 1.0,
                },
            ]
        )

        metrics = apply_group_gated_advantages(
            batch,
            expected_group_size=2,
            curriculum_score_mode="binary_frontier",
            enabled=True,
        )

        self.assertTrue(
            torch.equal(
                batch.batch["advantages"],
                torch.zeros_like(batch.batch["advantages"]),
            )
        )
        self.assertEqual(
            metrics["ued/credit_constant_progress_group_count"],
            1.0,
        )

    def test_score_only_group_is_left_for_existing_masking_path(self) -> None:
        batch = _batch(
            [
                {
                    "score_only": True,
                    "complete_correct": float(index >= 2),
                }
                for index in range(4)
            ]
        )
        before = batch.batch["advantages"].clone()

        metrics = apply_group_gated_advantages(
            batch,
            expected_group_size=4,
            curriculum_score_mode="binary_frontier",
            enabled=True,
        )

        self.assertTrue(torch.equal(batch.batch["advantages"], before))
        self.assertEqual(metrics["ued/credit_score_only_group_count"], 1.0)

    def test_feature_fails_closed_on_wrong_curriculum_or_malformed_bits(self) -> None:
        batch = _batch([{} for _ in range(4)])
        with self.assertRaisesRegex(
            GroupGatedCreditError,
            "requires curriculum_score_mode='binary_frontier'",
        ):
            apply_group_gated_advantages(
                batch,
                expected_group_size=4,
                curriculum_score_mode="positive_advantage",
                enabled=True,
            )

        batch.non_tensor_batch["complete_correct"][0] = 0.25
        with self.assertRaisesRegex(
            GroupGatedCreditError,
            "must be exactly 0 or 1",
        ):
            apply_group_gated_advantages(
                batch,
                expected_group_size=4,
                curriculum_score_mode="binary_frontier",
                enabled=True,
            )

        contradictory = _batch(
            [
                {
                    "complete_correct": 1.0,
                    "wrong_complete": 1.0,
                }
            ]
            + [{} for _ in range(3)]
        )
        with self.assertRaisesRegex(
            GroupGatedCreditError,
            "both complete_correct and wrong_complete",
        ):
            apply_group_gated_advantages(
                contradictory,
                expected_group_size=4,
                curriculum_score_mode="binary_frontier",
                enabled=True,
            )


if __name__ == "__main__":
    unittest.main()
