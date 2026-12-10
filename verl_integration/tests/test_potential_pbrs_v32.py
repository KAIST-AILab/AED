"""Dependency-light contract tests for strict potential-based shaping v32."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from src.swift_plugin_mobile import _replay_and_score_steps_mobile


WIDTH, HEIGHT = 1080, 2400
BBOX = [100, 200, 500, 360]
CX, CY = 300, 280


def _tool_call(arguments: dict) -> str:
    return (
        '<tool_call>{"name": "mobile_use", "arguments": '
        + json.dumps(arguments)
        + "}</tool_call>"
    )


TAP = _tool_call({"action": "click", "coordinate": [CX, CY]})
TERMINATE = _tool_call({"action": "terminate", "status": "success"})
TRANSITIONS = [
    {
        "from": "home",
        "to": "shop",
        "action": "tap",
        "target_element": "btn_shop",
        "icon_bbox": BBOX,
        "action_coord": [CX, CY],
        "target_page": "shop",
    }
]


def _write_fixture(root: Path) -> None:
    (root / "images").mkdir(parents=True)
    Image.new("RGB", (WIDTH, HEIGHT), (10, 20, 30)).save(root / "images" / "home.png")
    Image.new("RGB", (WIDTH, HEIGHT), (200, 100, 50)).save(root / "images" / "shop.png")
    ui = {
        "app": {
            "name": "FixtureShop",
            "application_id": "fixtureshop",
            "device": {"width": WIDTH, "height": HEIGHT},
            "root_page": "home",
        },
        "pages": {
            "home": {
                "page_name": "Home",
                "image": "images/home.png",
                "transitions": [
                    {
                        "action": "tap",
                        "target_element": "btn_shop",
                        "icon_bbox": BBOX,
                        "action_coord": [CX, CY],
                        "target_page": "shop",
                    }
                ],
            },
            "shop": {
                "page_name": "Shop",
                "image": "images/shop.png",
                "transitions": [],
            },
        },
        "tasks": [],
    }
    (root / "ui_structure.json").write_text(json.dumps(ui), encoding="utf-8")


class PotentialPBRSV32Test(unittest.TestCase):
    def test_dense_prefix_and_policy_invariant_terminal_return(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ,
            {"REWARD_SHAPING": "potential_pbrs", "POTENTIAL_ALPHA": "0.5"},
            clear=False,
        ):
            root = Path(directory)
            _write_fixture(root)

            def score(messages, terminal=None):
                return _replay_and_score_steps_mobile(
                    str(root),
                    "home",
                    messages,
                    TRANSITIONS,
                    coord_mode="pixel",
                    terminal_complete_correct=terminal,
                )

            start_prefix = score([])
            reached_prefix = score([{"role": "assistant", "content": TAP}])
            failed_after_progress = score(
                [{"role": "assistant", "content": TAP}], False
            )
            failed_without_progress = score([], False)
            successful_terminal = score(
                [
                    {"role": "assistant", "content": TAP},
                    {"role": "assistant", "content": TERMINATE},
                ],
                True,
            )

            self.assertAlmostEqual(start_prefix, 0.0)
            self.assertGreater(reached_prefix, start_prefix)
            self.assertAlmostEqual(failed_after_progress, 1.0 / 3.0)
            self.assertAlmostEqual(failed_without_progress, failed_after_progress)
            self.assertAlmostEqual(successful_terminal, 1.0)


if __name__ == "__main__":
    unittest.main()
