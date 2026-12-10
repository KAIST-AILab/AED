"""Runtime contracts for post-v26 category/UCB/RNG fixes in the v27 image."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from src.catalog import (
    CategoryPathResolutionError,
    resolve_category_paths_or_raise,
)
from src.ued_teacher import UEDConfig, UEDTeacher
from verl_integration.ued_bridge import UEDBridge


ROOT = Path(__file__).resolve().parents[2]


def _tasks():
    return [
        {
            "task_id": f"task_{index}",
            "start_page": "start",
            "target_page": f"target_{index}",
            "target_state": {},
            "task_description": f"Reach target {index}",
            "transitions": [],
        }
        for index in range(4)
    ]


def _single_task_bridge(teacher: UEDTeacher) -> UEDBridge:
    return UEDBridge(
        {"apps": [{"category_name": "Shopping"}]},
        ".",
        SimpleNamespace(
            all_tasks_per_level=False,
            levels_per_round=4,
            tasks_per_level=0,
            sft_goal_dataset_path="",
        ),
        teacher=teacher,
        env_pool=[],
        start_async_pool=False,
    )


class CategoryPreflightContracts(unittest.TestCase):
    def setUp(self):
        self.catalog = {
            "apps": [
                {"category_name": "Maps & Navigation"},
                {"category_name": "Shopping"},
                {"category_name": "Food & Drink"},
                {"category_name": "Travel & Local"},
                {"category_name": "Health & Fitness"},
            ]
        }

    def test_reports_every_orphan_and_conflict_at_once(self):
        entries = [
            ("/pool/maps/good", ("maps", "good")),
            ("/pool/unknown/orphan", ("unknown", "orphan")),
            ("/pool/food/travel/conflict", ("food", "travel", "conflict")),
        ]
        with self.assertRaises(CategoryPathResolutionError) as raised:
            resolve_category_paths_or_raise(
                self.catalog,
                entries,
                context="v27 image category scan",
            )
        message = str(raised.exception)
        self.assertIn("v27 image category scan: 2 path(s)", message)
        self.assertIn("/pool/unknown/orphan", message)
        self.assertIn("/pool/food/travel/conflict", message)

    def test_successful_scan_order_is_preserved(self):
        self.assertEqual(
            resolve_category_paths_or_raise(
                self.catalog,
                [
                    ("map", ("maps", "map")),
                    ("shop", ("shopping", "shop")),
                    ("health", ("health", "health")),
                ],
                context="v27 image category scan",
            ),
            ["maps_and_navigation", "shopping", "health_and_fitness"],
        )

    def test_all_four_runtime_scan_sites_and_metric_mask_are_present(self):
        train_source = (ROOT / "train_swift.py").read_text(encoding="utf-8")
        bridge_source = (ROOT / "verl_integration" / "ued_bridge.py").read_text(
            encoding="utf-8"
        )
        patch_source = (
            ROOT / "verl_integration" / "patch_verl_agent.py"
        ).read_text(encoding="utf-8")
        self.assertGreaterEqual(
            train_source.count("resolve_category_paths_or_raise("), 2
        )
        self.assertGreaterEqual(
            bridge_source.count("resolve_category_paths_or_raise("), 2
        )
        self.assertIn("P2c-row-fractions-adjust-pad-v2", patch_source)
        self.assertIn("P2c-mode-fractions-adjust-pad-v2", patch_source)
        self.assertIn("verl_adjust_pad", patch_source)


class CurriculumSelectionContracts(unittest.TestCase):
    def test_ucb_covers_distinct_categories_within_round_and_load_clears(self):
        catalog = {
            "apps": [
                {"category_name": "Shopping"},
                {"category_name": "Finance"},
                {"category_name": "Health & Fitness"},
                {"category_name": "Tools"},
            ]
        }
        teacher = UEDTeacher(
            catalog,
            UEDConfig(
                seed=23,
                use_ucb=True,
                ucb_beta_category=0.0,
                warmup_levels=0,
                replay_prob=1.0,
                adaptive_replay=False,
                edit_prob=0.0,
            ),
        )
        expected = {"shopping", "finance", "health_and_fitness", "tools"}
        for index, category in enumerate(expected):
            env_id = f"ucb_category_{index}"
            teacher.register_env(
                env_id=env_id,
                category=category,
                difficulty={},
                ui_structure_path=f"/fake/{env_id}/ui_structure.json",
            )
            teacher.report_result(
                env_id,
                reward=0.25,
                category=category,
                learning_signal=0.1,
            )

        teacher.clear_pending_scores()
        self.assertEqual(
            {teacher.propose()["category"] for _ in range(4)}, expected
        )
        self.assertEqual(teacher.get_stats()["pending_categories"], 4)
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / "teacher_state.json"
            teacher.save(state)
            teacher.load(state)
        self.assertEqual(teacher.get_stats()["pending_categories"], 0)
        self.assertEqual(teacher.get_stats()["pending_replay"], 0)

    def test_legacy_single_task_rotation_is_rng_isolated_and_resumable(self):
        catalog = {"apps": [{"category_name": "Shopping"}]}
        original = _single_task_bridge(UEDTeacher(catalog, UEDConfig(seed=79)))
        tasks = _tasks()
        rng_before = original.teacher.rng.getstate()
        first_cycle = [
            original._select_tasks_for_level("level_a", tasks)[0]["task_id"]
            for _ in range(4)
        ]
        self.assertEqual(len(set(first_cycle)), 4)
        self.assertEqual(original.teacher.rng.getstate(), rng_before)

        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / "teacher_state.json"
            original.save(state)
            expected = original._select_tasks_for_level("level_a", tasks)
            resumed = _single_task_bridge(
                UEDTeacher(catalog, UEDConfig(seed=999))
            )
            resumed.load(state)
            actual = resumed._select_tasks_for_level("level_a", tasks)
        self.assertEqual(
            [task["task_id"] for task in actual],
            [task["task_id"] for task in expected],
        )
        original.close()
        resumed.close()

    def test_preload_category_failure_is_aggregate_and_atomic(self):
        catalog = {
            "apps": [
                {"category_name": "Shopping"},
                {"category_name": "Food & Drink"},
                {"category_name": "Travel & Local"},
            ]
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            preload = root / "preload"
            ui = {
                "pages": {
                    "start": {"elements": []},
                    "target": {"elements": []},
                },
                "tasks": [{"id": "task", "path": ["start", "target"]}],
            }
            for relative in (
                Path("shopping/g0/good"),
                Path("unknown/g0/orphan"),
                Path("food/travel/conflict"),
            ):
                env_dir = preload / relative
                env_dir.mkdir(parents=True)
                (env_dir / "ui_structure.json").write_text(
                    json.dumps(ui), encoding="utf-8"
                )

            teacher = UEDTeacher(catalog, UEDConfig(seed=31))
            bridge = UEDBridge(
                catalog,
                root / "output",
                SimpleNamespace(
                    preload_envs=str(preload),
                    launcher="none",
                    all_tasks_per_level=False,
                    levels_per_round=0,
                    tasks_per_level=0,
                    sft_goal_dataset_path="",
                ),
                teacher=teacher,
                env_pool=[],
                start_async_pool=False,
            )
            try:
                with self.assertRaises(CategoryPathResolutionError) as raised:
                    bridge._preload_pool()
                message = str(raised.exception)
                self.assertIn("UEDBridge preload environment scan: 2 path(s)", message)
                self.assertIn("orphan/ui_structure.json", message)
                self.assertIn("conflict/ui_structure.json", message)
                self.assertEqual(teacher.buffer, {})
                self.assertEqual(bridge._preload_ui_paths, set())
            finally:
                bridge.close()


if __name__ == "__main__":
    unittest.main()
