from __future__ import annotations

import ast
import unittest
from pathlib import Path

from verl_integration.score_only_mask import (
    find_mode_score_only_contract_violations,
)

ROOT = Path(__file__).resolve().parents[2]


class ModeAwareScoreOnlyContractTests(unittest.TestCase):
    def test_plr_perp_accepts_score_only_new_and_gradient_replay_or_simple(self) -> None:
        self.assertEqual(
            find_mode_score_only_contract_violations(
                ["new", "edit", "warmup", "replay", "simple"],
                [True, True, True, False, False],
                [False, False, False, False, False],
                plr_perp=True,
            ),
            [],
        )

    def test_plr_perp_rejects_gradient_new_and_masked_direct_train(self) -> None:
        self.assertEqual(
            find_mode_score_only_contract_violations(
                ["new", "replay", "simple"],
                [False, True, True],
                [False, False, False],
                plr_perp=True,
            ),
            [("new", False), ("replay", True), ("simple", True)],
        )

    def test_non_plr_accepts_gradient_bearing_random_pool_rows(self) -> None:
        self.assertEqual(
            find_mode_score_only_contract_violations(
                ["new", "new", "replay"],
                [False, False, False],
                [False, False, False],
                plr_perp=False,
            ),
            [],
        )

    def test_non_plr_rejects_any_masked_real_row_and_ignores_padding(self) -> None:
        self.assertEqual(
            find_mode_score_only_contract_violations(
                ["new", "replay", "new"],
                [True, True, True],
                [False, False, True],
                plr_perp=False,
            ),
            [("new", True), ("replay", True)],
        )

    def test_misaligned_metadata_fails_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "must align"):
            find_mode_score_only_contract_violations(
                ["new"], [False, False], [False], plr_perp=False
            )

    def test_patcher_upgrades_the_complete_legacy_runtime_block_first(self) -> None:
        source = (ROOT / "verl_integration" / "patch_verl_agent.py").read_text(
            encoding="utf-8"
        )
        tree = ast.parse(source)
        constants: dict[str, str] = {}
        wanted = {
            "P2C_MODE_CONTRACT_OLD_SIMPLE",
            "P2C_MODE_CONTRACT_AWARE",
        }
        for node in tree.body:
            if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                continue
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in wanted:
                constants[target.id] = ast.literal_eval(node.value)

        self.assertEqual(set(constants), wanted)
        legacy = constants["P2C_MODE_CONTRACT_OLD_SIMPLE"]
        aware = constants["P2C_MODE_CONTRACT_AWARE"]
        self.assertIn("strict PLR-perp mode/mask violation", legacy)
        self.assertNotIn("strict PLR-perp mode/mask violation", aware)
        self.assertIn("AppGen-mode-aware-score-only-contract-v37", aware)
        self.assertIn("plr_perp=_contract_plr_perp", aware)
        self.assertIn("mode not in ('replay', 'simple')", legacy)
        self.assertIn(
            "P2C_MODE_CONTRACT_OLD_REPLAY = P2C_MODE_CONTRACT_OLD_SIMPLE.replace(",
            source,
        )
        self.assertIn("(\"simple\", P2C_MODE_CONTRACT_OLD_SIMPLE)", source)
        self.assertIn("(\"replay\", P2C_MODE_CONTRACT_OLD_REPLAY)", source)
        self.assertIn("_p2c_stale_predicates", source)
        self.assertLess(
            source.index("P2C_MODE_CONTRACT_OLD_SIMPLE ="),
            source.index("P2C_MODE_CONTRACT_ANCHOR ="),
        )


if __name__ == "__main__":
    unittest.main()
