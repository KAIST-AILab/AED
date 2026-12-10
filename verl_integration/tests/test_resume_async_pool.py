"""Regression tests for async static-inventory rebasing on UED resume."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from src.ued_teacher import UEDConfig, UEDTeacher
from verl_integration.ued_bridge import UEDBridge


CATALOG = {
    "apps": [
        {
            "category_name": "Shopping",
            "category_slug": "shopping",
            "tasks": [],
        }
    ]
}


class _StaticCountProbe:
    def __init__(self) -> None:
        self.counts = None

    def set_static_counts(self, counts) -> None:
        self.counts = dict(counts)


class ResumeAsyncPoolTest(unittest.TestCase):
    def test_resume_rebases_async_counts_after_consumed_pool_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            consumed = root / "consumed" / "ui_structure.json"
            remaining = root / "remaining" / "ui_structure.json"
            consumed.parent.mkdir()
            remaining.parent.mkdir()
            consumed.write_text("{}", encoding="utf-8")
            remaining.write_text("{}", encoding="utf-8")

            teacher = UEDTeacher(CATALOG, UEDConfig(seed=0))
            teacher.register_env(
                env_id="shopping-000001",
                category="shopping",
                difficulty={"max_task_path": 2},
                ui_structure_path=str(consumed),
            )
            state_path = root / "teacher_state.json"
            teacher.save(state_path)

            probe = _StaticCountProbe()
            env_pool = [
                ("shopping", consumed.parent, str(consumed), -1, "short"),
                ("shopping", remaining.parent, str(remaining), -1, "long"),
            ]
            bridge = UEDBridge(
                CATALOG,
                root,
                SimpleNamespace(
                    all_tasks_per_level=False,
                    levels_per_round=1,
                    tasks_per_level=0,
                    sft_goal_dataset_path="",
                ),
                config=UEDConfig(seed=0),
                env_pool=env_pool,
                async_pool=probe,
                start_async_pool=False,
            )

            bridge.load(state_path)

            self.assertEqual([row[2] for row in bridge.env_pool], [str(remaining)])
            self.assertEqual(probe.counts, {("shopping", "long"): 1})

    def test_new_checkpoint_restores_exact_remaining_pool_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for name in ("first", "second", "third"):
                ui_path = root / name / "ui_structure.json"
                ui_path.parent.mkdir()
                ui_path.write_text("{}", encoding="utf-8")
                paths.append(ui_path)

            rows = [
                ("shopping", path.parent, str(path), -1, "short")
                for path in paths
            ]
            source = UEDBridge(
                CATALOG,
                root,
                SimpleNamespace(
                    all_tasks_per_level=False,
                    levels_per_round=1,
                    tasks_per_level=0,
                    sft_goal_dataset_path="",
                ),
                config=UEDConfig(seed=0),
                env_pool=[rows[2], rows[0]],
                start_async_pool=False,
            )
            state_path = root / "teacher_state.json"
            source.save(state_path)

            probe = _StaticCountProbe()
            resumed = UEDBridge(
                CATALOG,
                root,
                SimpleNamespace(
                    all_tasks_per_level=False,
                    levels_per_round=1,
                    tasks_per_level=0,
                    sft_goal_dataset_path="",
                ),
                config=UEDConfig(seed=0),
                env_pool=list(rows),
                async_pool=probe,
                start_async_pool=False,
            )
            resumed.load(state_path)

            self.assertEqual(
                [row[2] for row in resumed.env_pool],
                [str(paths[2]), str(paths[0])],
            )
            self.assertEqual(probe.counts, {("shopping", "short"): 2})


if __name__ == "__main__":
    unittest.main()
