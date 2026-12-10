from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_sft_nav_ground_completion_frozen_v1 import (  # noqa: E402
    TASKS,
    semantic_id,
    select_completion_pairs,
    strip_grounding_think,
)


def _row(task: int, step: int, action: str, **arguments):
    args = {"action": action, **arguments}
    return {
        "idx": task * 3 + step,
        "source": "appgen_sft_qwen3",
        "env_dir": f"/data/env/{task // 10}",
        "task_id": f"task_{task}",
        "step": step,
        "current_page": f"page_{step}",
        "action_type": action,
        "messages": [
            {"role": "user", "content": "<image> do it"},
            {
                "role": "assistant",
                "content": (
                    "<think>verified thought</think>\n<tool_call>\n"
                    + json.dumps({"name": "mobile_use", "arguments": args})
                    + "\n</tool_call>"
                ),
            },
        ],
        "images": ["/tmp/not-read-by-unit-test.png"],
    }


class AppGenBuilderTests(unittest.TestCase):
    def test_strip_grounding_think_preserves_tool_call_suffix(self):
        row = _row(0, 0, "click", coordinate=[100, 200])
        row["source"] = "appgen_direct_grounding_v2"
        row["sft_v2_semantic_id"] = "grounding-v2:test"
        before = row["messages"][-1]["content"]
        suffix = before[before.index("<tool_call>"):]
        result = strip_grounding_think(row)
        self.assertEqual(result["messages"][-1]["content"], suffix)
        self.assertEqual(result["appgen_sft_v1_target_style"], "action_only")
        self.assertEqual(row["messages"][-1]["content"], before)

    def test_strip_grounding_think_fails_closed_without_think(self):
        row = _row(0, 0, "click", coordinate=[100, 200])
        row["messages"][-1]["content"] = row["messages"][-1]["content"].split("\n", 1)[1]
        with self.assertRaisesRegex(ValueError, "lacks an anchored think"):
            strip_grounding_think(row)

    def test_completion_pairs_are_balanced_and_deep_copied(self):
        rows = []
        for task in range(TASKS):
            penultimate_action = "click" if task < 186 else "system_button"
            penultimate_kwargs = (
                {"coordinate": [1, 2]}
                if penultimate_action == "click"
                else {"button": "Enter"}
            )
            rows.extend([
                _row(task, 0, "open_app", text="App"),
                _row(task, 1, penultimate_action, **penultimate_kwargs),
                _row(task, 2, "terminate", status="success"),
            ])
        original = copy.deepcopy(rows)
        selected = select_completion_pairs(rows)
        self.assertEqual(len(selected), TASKS * 2)
        self.assertEqual(
            sum(row["appgen_sft_v1_replay_role"] == "penultimate_action" for row in selected),
            TASKS,
        )
        self.assertEqual(
            sum(row["appgen_sft_v1_replay_role"] == "success_terminate" for row in selected),
            TASKS,
        )
        self.assertEqual(rows, original)
        selected[0]["messages"][-1]["content"] = "changed"
        self.assertNotEqual(rows, selected)

    def test_completion_pairs_reject_non_success_terminal(self):
        rows = []
        for task in range(TASKS):
            rows.extend([
                _row(task, 0, "click", coordinate=[1, 2]),
                _row(task, 1, "click", coordinate=[1, 2]),
                _row(task, 2, "terminate", status="failure" if task == 0 else "success"),
            ])
        with self.assertRaisesRegex(ValueError, "does not end in verified success"):
            select_completion_pairs(rows)

    def test_replay_semantic_id_matches_original_navigation_row(self):
        row = _row(7, 2, "terminate", status="success")
        replay = copy.deepcopy(row)
        replay["appgen_sft_v1_replay_role"] = "success_terminate"
        self.assertEqual(semantic_id(row), semantic_id(replay))


if __name__ == "__main__":
    unittest.main()
