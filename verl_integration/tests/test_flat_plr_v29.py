"""Contracts for the clean-SFT flat application-level PLR pilot."""

from __future__ import annotations

import tempfile
import unittest
from collections import Counter
from pathlib import Path

from src.ued_teacher import UEDConfig, UEDTeacher


CATALOG = {
    "apps": [
        {"category_name": "Tools"},
        {"category_name": "Finance"},
        {"category_name": "Shopping"},
    ]
}


def _flat_config(**overrides) -> UEDConfig:
    values = {
        "seed": 29,
        "sampling_scope": "flat",
        "warmup_levels": 0,
        "replay_prob": 1.0,
        "adaptive_replay": False,
        "edit_prob": 0.0,
        "use_ucb": False,
        "instance_staleness_coef": 0.1,
    }
    values.update(overrides)
    return UEDConfig(**values)


def _register_scored(
    teacher: UEDTeacher,
    env_id: str,
    category: str,
    score: float = 0.1,
) -> None:
    teacher.register_env(
        env_id=env_id,
        category=category,
        difficulty={"max_task_path": 4},
        ui_structure_path=f"/fake/{env_id}/ui_structure.json",
    )
    teacher.report_result(
        env_id,
        reward=0.25,
        category=category,
        learning_signal=score,
    )


class FlatPLRV29Tests(unittest.TestCase):
    def test_flat_scope_fails_closed_on_ucb_or_accel(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires use_ucb=False"):
            UEDTeacher(
                CATALOG,
                _flat_config(use_ucb=True),
            )
        with self.assertRaisesRegex(ValueError, "requires edit_prob=0"):
            UEDTeacher(
                CATALOG,
                _flat_config(edit_prob=0.1),
            )

    def test_flat_replay_bypasses_category_first_gating(self) -> None:
        teacher = UEDTeacher(CATALOG, _flat_config())
        _register_scored(teacher, "finance_frontier", "finance", 0.2)
        teacher.register_env(
            env_id="shopping_unscored",
            category="shopping",
            difficulty={"max_task_path": 4},
            ui_structure_path="/fake/shopping_unscored/ui_structure.json",
        )

        proposal = teacher.propose()

        self.assertEqual(proposal["mode"], "replay")
        self.assertEqual(proposal["env_id"], "finance_frontier")
        self.assertEqual(proposal["category"], "finance")
        self.assertEqual(teacher.get_stats()["pending_categories"], 0)

    def test_flat_batch_is_env_distinct_not_category_distinct(self) -> None:
        teacher = UEDTeacher(CATALOG, _flat_config())
        for index in range(4):
            _register_scored(
                teacher,
                f"tools_frontier_{index}",
                "tools",
                0.1 + 0.01 * index,
            )

        proposals = [teacher.propose() for _ in range(4)]

        self.assertEqual(len({row["env_id"] for row in proposals}), 4)
        self.assertEqual({row["category"] for row in proposals}, {"tools"})
        self.assertEqual(teacher.get_stats()["pending_replay"], 4)
        self.assertEqual(teacher.get_stats()["pending_categories"], 0)

    def test_new_generation_follows_prior_independently_of_replay(self) -> None:
        teacher = UEDTeacher(
            CATALOG,
            _flat_config(
                replay_prob=0.0,
                category_target_prior={
                    "tools": 2.0,
                    "finance": 1.0,
                    "shopping": 1.0,
                },
            ),
        )

        proposals = [teacher.propose() for _ in range(8)]
        proposal_counts = Counter(row["category"] for row in proposals)

        self.assertEqual(
            proposal_counts,
            Counter({"tools": 4, "finance": 2, "shopping": 2}),
        )
        self.assertEqual(sum(teacher.category_generation_counts.values()), 0)
        for proposal in proposals:
            self.assertTrue(
                teacher.commit_generated_env(str(proposal["env_id"]))
            )
        self.assertEqual(Counter(teacher.category_generation_counts), proposal_counts)

        _register_scored(teacher, "tools_replay", "tools", 0.2)
        before = dict(teacher.category_generation_counts)
        teacher.config.replay_prob = 1.0
        replay = teacher.propose()
        self.assertEqual(replay["mode"], "replay")
        self.assertEqual(teacher.category_generation_counts, before)

    def test_score_age_is_round_based_selected_and_persisted(self) -> None:
        teacher = UEDTeacher(CATALOG, _flat_config())
        teacher.clear_pending_scores()  # round/policy version 1
        _register_scored(teacher, "aged_level", "finance", 0.2)

        teacher.clear_pending_scores()  # round/policy version 2
        proposal = teacher.propose()
        stats = teacher.get_stats()

        self.assertEqual(proposal["env_id"], "aged_level")
        self.assertEqual(stats["sampling_scope"], "flat")
        self.assertEqual(stats["score_age_count"], 1)
        self.assertEqual(stats["score_age_mean"], 1)
        self.assertEqual(stats["score_age_max"], 1)
        self.assertEqual(stats["buffer_score_age_max"], 1)

        teacher.category_generation_counts["shopping"] = 3
        with tempfile.TemporaryDirectory() as temporary:
            state_path = Path(temporary) / "teacher.json"
            teacher.save(state_path)
            restored = UEDTeacher(CATALOG, _flat_config())
            restored.load(state_path)

        self.assertEqual(
            restored.category_generation_counts,
            teacher.category_generation_counts,
        )
        self.assertEqual(
            restored.get_stats()["buffer_score_age_max"],
            teacher.get_stats()["buffer_score_age_max"],
        )
        # In-flight selection reservations are intentionally not restored.
        self.assertEqual(restored.get_stats()["score_age_count"], 0)

    def test_generation_prior_charges_only_successful_materialization(self) -> None:
        teacher = UEDTeacher(
            CATALOG,
            _flat_config(replay_prob=0.0),
        )
        failed = teacher.propose()
        self.assertTrue(teacher.cancel_generated_env(str(failed["env_id"])))
        self.assertEqual(sum(teacher.category_generation_counts.values()), 0)

        successful = teacher.propose()
        self.assertEqual(successful["category"], failed["category"])
        self.assertTrue(
            teacher.commit_generated_env(str(successful["env_id"]))
        )
        self.assertEqual(
            teacher.category_generation_counts[successful["category"]], 1
        )

    def test_same_policy_replay_scores_have_the_same_age(self) -> None:
        teacher = UEDTeacher(CATALOG, _flat_config())
        teacher.clear_pending_scores()
        for index in range(4):
            _register_scored(
                teacher,
                f"same_policy_{index}",
                "tools",
                0.1 + 0.01 * index,
            )
        teacher.clear_pending_scores()

        proposals = [teacher.propose() for _ in range(4)]
        stats = teacher.get_stats()

        self.assertEqual(len(proposals), 4)
        self.assertEqual(stats["score_age_count"], 4)
        self.assertEqual(stats["score_age_mean"], 1)
        self.assertEqual(stats["score_age_p50"], 1)
        self.assertEqual(stats["score_age_p90"], 1)
        self.assertEqual(stats["score_age_max"], 1)


if __name__ == "__main__":
    unittest.main()
