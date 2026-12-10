"""Unit tests for the flag-gated simple path-length curriculum."""

from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from src.ued_teacher import UEDConfig, UEDTeacher
from verl_integration.ued_bridge import UEDBridge


CATALOG = {
    "apps": [
        {"category_name": "Shopping"},
        {"category_name": "Finance"},
        {"category_name": "Tools"},
    ]
}


def _config(**overrides) -> UEDConfig:
    values = {
        "curriculum_mode": "simple_path",
        "category_sampling": "target_prior",
        "sampling_scope": "hierarchical",
        "use_ucb": False,
        "edit_prob": 0.0,
        "simple_path_start": 4,
        "simple_path_end": 8,
        "simple_path_stage_steps": 2,
        "simple_path_increment": 2,
        "simple_path_window": 2,
        "seed": 17,
    }
    values.update(overrides)
    return UEDConfig(**values)


def _teacher_with_levels(config: UEDConfig | None = None) -> UEDTeacher:
    teacher = UEDTeacher(CATALOG, config or _config())
    for category in ("shopping", "finance", "tools"):
        for index in range(2):
            env_id = f"{category}_{index}"
            teacher.register_env(
                env_id=env_id,
                category=category,
                difficulty={
                    "avg_elements_per_page": 5,
                    "task_count": 5,
                    "max_task_path": 8,
                },
                ui_structure_path=f"/fake/{env_id}/ui_structure.json",
            )
    return teacher


def _bridge(teacher: UEDTeacher) -> UEDBridge:
    return UEDBridge(
        CATALOG,
        ".",
        SimpleNamespace(
            all_tasks_per_level=True,
            levels_per_round=4,
            tasks_per_level=0,
            group_size=8,
            sft_goal_dataset_path="",
        ),
        teacher=teacher,
        env_pool=[],
        start_async_pool=False,
    )


def _task(length: int) -> dict:
    return {
        "task_id": f"length_{length}",
        "start_page": "start",
        "target_page": f"target_{length}",
        "target_state": {},
        "task_description": f"Follow a path of length {length}",
        "transitions": [
            {
                "from": f"p_{step}",
                "to": f"p_{step + 1}",
                "action": "click",
            }
            for step in range(length)
        ],
    }


def _write_ui(path: Path, lengths: tuple[int, ...]) -> None:
    max_length = max(lengths)
    pages = {}
    for step in range(max_length + 1):
        transitions = []
        if step < max_length:
            transitions.append(
                {
                    "action": "click",
                    "target_page": f"p_{step + 1}",
                }
            )
        pages[f"p_{step}"] = {"transitions": transitions}
    tasks = []
    for length in lengths:
        task = _task(length)
        task.update(
            {
                "id": task.pop("task_id"),
                "description": task.pop("task_description"),
                "path": [f"p_{step}" for step in range(length + 1)],
            }
        )
        tasks.append(task)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"pages": pages, "tasks": tasks}), encoding="utf-8")


class SimplePathCurriculumTest(unittest.TestCase):
    def test_category_prefix_is_uniform_and_score_independent(self):
        teacher = _teacher_with_levels()
        counts: Counter[str] = Counter()

        for _ in range(18):
            proposal = teacher.propose()
            self.assertEqual(proposal["mode"], "simple")
            counts[proposal["category"]] += 1
            observed = [
                counts[name] for name in ("shopping", "finance", "tools")
            ]
            self.assertLessEqual(max(observed) - min(observed), 1)

        self.assertEqual(
            counts, {"shopping": 6, "finance": 6, "tools": 6}
        )
        # Selection must not depend on learnability/reward in this control.
        for record in teacher.buffer.values():
            record.score = 1.0 if record.category == "shopping" else 0.0
        teacher.clear_pending_scores()
        next_counts: Counter[str] = Counter(
            teacher.propose()["category"] for _ in range(6)
        )
        self.assertEqual(
            next_counts, {"shopping": 2, "finance": 2, "tools": 2}
        )

    def test_stages_one_task_from_short_to_long_for_both_rewards(self):
        tasks = [_task(length) for length in (2, 4, 5, 6, 8)]

        # Reward form is deliberately orthogonal to task/category scheduling.
        with mock.patch.dict(os.environ, {"REWARD_SHAPING": "gated_spa"}):
            sparse = _bridge(_teacher_with_levels())
            sparse_ids = [
                sparse._select_tasks_for_level("level", tasks)[0]["task_id"]
            ]

        with mock.patch.dict(
            os.environ, {"REWARD_SHAPING": "potential_pbrs"}
        ):
            dense = _bridge(_teacher_with_levels())
            dense_ids = [
                dense._select_tasks_for_level("level", tasks)[0]["task_id"]
            ]
        self.assertEqual(dense_ids, sparse_ids)
        self.assertEqual(dense_ids, ["length_4"])
        # A level with only a path above the active ceiling is rejected rather
        # than silently violating easy-to-hard ordering.
        self.assertEqual(
            dense._select_tasks_for_level("hard_only", [_task(8)]), []
        )

        # After two gradient rounds the ceiling is 6; active band is 5--6.
        dense._simple_curriculum_step = 2
        self.assertEqual(dense._simple_path_ceiling(), 6)
        self.assertEqual(
            dense._select_tasks_for_level("level", tasks)[0]["task_id"],
            "length_5",
        )

        # After four rounds the ceiling is 8; active band is 7--8.
        dense._simple_curriculum_step = 4
        self.assertEqual(dense._simple_path_ceiling(), 8)
        self.assertEqual(
            dense._select_tasks_for_level("level", tasks)[0]["task_id"],
            "length_8",
        )

        # all_tasks_per_level=True cannot create variable row fanout here.
        self.assertEqual(
            len(dense._select_tasks_for_level("another_level", tasks)), 1
        )

        # Once the final frontier is reached, longer runs stay on the final
        # validated band instead of requesting a nonexistent stage inventory.
        dense._simple_curriculum_step = 10_000
        self.assertEqual(dense._simple_path_stage(), 2)
        self.assertEqual(dense._simple_path_ceiling(), 8)

    def test_save_resume_restores_stage_and_rotation(self):
        tasks = [_task(length) for length in (4, 5, 6, 8)]
        original = _bridge(_teacher_with_levels())
        original._simple_curriculum_step = 3
        _ = original._select_tasks_for_level("level", tasks)

        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = Path(tmpdir) / "simple_state.json"
            original.save(state_path)
            expected = original._select_tasks_for_level(
                "level", tasks
            )[0]["task_id"]

            resumed = _bridge(_teacher_with_levels(_config(seed=999)))
            resumed.load(state_path)
            actual = resumed._select_tasks_for_level(
                "level", tasks
            )[0]["task_id"]

        self.assertEqual(resumed._simple_curriculum_step, 3)
        self.assertEqual(resumed._simple_path_ceiling(), 6)
        self.assertEqual(actual, expected)

    def test_propose_rows_are_uniform_direct_train_and_single_task(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            teacher = UEDTeacher(CATALOG, _config())
            for category in ("shopping", "finance", "tools"):
                for index in range(2):
                    env_id = f"{category}_{index}"
                    ui_path = root / env_id / "ui_structure.json"
                    _write_ui(ui_path, (2, 4, 6, 8))
                    teacher.register_env(
                        env_id=env_id,
                        category=category,
                        difficulty={
                            "avg_elements_per_page": 5,
                            "task_count": 4,
                            "max_task_path": 8,
                        },
                        ui_structure_path=str(ui_path),
                    )
            bridge = _bridge(teacher)
            bridge._configure_simple_path_inventory()
            self.assertEqual(
                len(teacher._simple_eligible_level_ids or set()), 6
            )

            def materialize(proposals, *_args, **_kwargs):
                proposal = proposals[0]
                return [
                    (
                        proposal["env_id"],
                        Path(proposal["ui_structure_path"]).parent,
                    )
                ]

            with mock.patch(
                "verl_integration.ued_bridge._gen",
                return_value=(None, materialize),
            ):
                rows = bridge.propose_env_kwargs(6)

        self.assertEqual(len(rows), 6)
        self.assertEqual(
            Counter(row["ued_category"] for row in rows),
            {"shopping": 2, "finance": 2, "tools": 2},
        )
        self.assertTrue(all(row["mode"] == "simple" for row in rows))
        self.assertTrue(all(not row["score_only"] for row in rows))
        self.assertTrue(all(row["ued_task_length"] <= 4 for row in rows))
        self.assertEqual(bridge._simple_curriculum_step, 1)

    def test_rejects_adaptive_selection_knobs(self):
        cases = [
            ({"use_ucb": True}, "use_ucb=False"),
            ({"edit_prob": 0.1}, "edit_prob=0"),
            (
                {"category_sampling": "adaptive"},
                "category_sampling='target_prior'",
            ),
            ({"sampling_scope": "flat"}, "hierarchical sampling_scope"),
        ]
        for override, message in cases:
            with self.subTest(override=override):
                with self.assertRaisesRegex(ValueError, message):
                    UEDTeacher(CATALOG, _config(**override))

    def test_inventory_rejects_missing_category_stage_band(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            teacher = UEDTeacher(CATALOG, _config())
            for category in ("shopping", "finance", "tools"):
                env_id = f"{category}_only"
                ui_path = root / env_id / "ui_structure.json"
                lengths = (4, 6, 8) if category != "tools" else (4, 6)
                _write_ui(ui_path, lengths)
                teacher.register_env(
                    env_id=env_id,
                    category=category,
                    difficulty={
                        "avg_elements_per_page": 5,
                        "task_count": len(lengths),
                        "max_task_path": max(lengths),
                    },
                    ui_structure_path=str(ui_path),
                )
            bridge = _bridge(teacher)
            with self.assertRaisesRegex(
                ValueError,
                r"band 7\.\.8; stage=2 missing=\['tools'\]",
            ):
                bridge._configure_simple_path_inventory()

    def test_trainer_mode_mask_contract_accepts_simple_direct_train(self):
        contract = "score_only != (mode not in ('replay', 'simple'))"
        patch_source = (
            Path(__file__).resolve().parents[1] / "patch_verl_agent.py"
        ).read_text(encoding="utf-8")
        self.assertEqual(patch_source.count(contract), 3)


if __name__ == "__main__":
    unittest.main()
