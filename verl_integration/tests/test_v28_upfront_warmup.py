"""Regression for the 10-level, four-slot v28 upfront warmup drain."""

from __future__ import annotations

import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import verl_integration.ued_bridge as bridge_module
from verl_integration.ued_bridge import UEDBridge


class _Teacher:
    def clear_pending_scores(self) -> None:
        return None


class V28UpfrontWarmupTests(unittest.TestCase):
    def test_appgen_bridge_import_failure_is_fail_closed(self):
        config = SimpleNamespace(
            env=SimpleNamespace(env_name="appgen/MobileGUI")
        )
        real_import = __import__

        def blocked_import(name, *args, **kwargs):
            if name == "train_swift":
                raise ImportError("synthetic train_swift mismatch")
            return real_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=blocked_import):
            with self.assertRaisesRegex(
                RuntimeError,
                "AppGen/MobileGUI requires an enabled UEDBridge",
            ):
                UEDBridge.from_config(config)

    def test_disabled_bridge_has_complete_noop_state(self):
        bridge = UEDBridge._disabled()
        self.assertFalse(bridge._enabled)
        self.assertEqual(bridge._sft_goal_index, {})
        self.assertEqual(bridge._preload_ui_paths, set())
        self.assertEqual(bridge._heldout_rows_cache, [])

    def test_ten_groups_drain_four_four_two_without_materialization(self):
        bridge = UEDBridge.__new__(UEDBridge)
        bridge._enabled = True
        bridge.round_idx = 0
        bridge.teacher = _Teacher()
        bridge.all_tasks_per_level = True
        bridge.levels_per_round = 4
        bridge.tasks_per_level = 0
        bridge._lock = threading.RLock()
        bridge._warmup_groups = [
            [{"env_id": f"seed-{index}", "ued_pad": False}]
            for index in range(10)
        ]
        bridge._warmup_rows = []

        real_per_round = []
        with mock.patch.object(
            bridge_module,
            "_gen",
            side_effect=AssertionError("warmup must not materialize/propose extra levels"),
        ):
            for _ in range(3):
                rows = bridge.propose_env_kwargs(32)
                self.assertEqual(len(rows), 32)
                real_per_round.append(
                    [row["env_id"] for row in rows if not row.get("ued_pad")]
                )

        self.assertEqual(
            real_per_round,
            [
                ["seed-0", "seed-1", "seed-2", "seed-3"],
                ["seed-4", "seed-5", "seed-6", "seed-7"],
                ["seed-8", "seed-9"],
            ],
        )
        self.assertEqual(bridge._warmup_groups, [])


if __name__ == "__main__":
    unittest.main()
