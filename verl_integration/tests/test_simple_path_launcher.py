"""Executable contract tests for the flag-gated GRPO launcher."""

from __future__ import annotations

import os
from pathlib import Path
import json
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "verl_integration/config/uedgpo_qwen25vl.sh"


class SimplePathLauncherContractTest(unittest.TestCase):
    def _run(self, **overrides: str) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env.update(
            {
                "APPGEN_CONFIG_ONLY": "1",
                "UED_CURRICULUM_MODE": "simple_path",
                **overrides,
            }
        )
        return subprocess.run(
            ["bash", str(LAUNCHER)],
            cwd=ROOT,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )

    def test_dense_contract(self):
        result = self._run(
            APPGEN_REWARD_MODE="dense",
            ACTOR_LR="5e-7",
            PPO_MINI_BATCH_SIZE="128",
        )
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("reward_mode=dense", result.stdout)
        self.assertIn("reward_shaping=potential_pbrs", result.stdout)
        self.assertIn("dense_emission=delta", result.stdout)
        self.assertIn("step_advantage_w=1.0", result.stdout)
        self.assertIn("actor_lr=5e-7", result.stdout)
        self.assertIn("ppo_mini_batch_size=128", result.stdout)

    def test_sparse_contract(self):
        result = self._run(APPGEN_REWARD_MODE="sparse")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("reward_shaping=gated_spa", result.stdout)
        self.assertIn("dense_emission=terminal", result.stdout)
        self.assertIn("step_advantage_w=0", result.stdout)

    def test_invalid_reward_mode_fails_closed(self):
        result = self._run(APPGEN_REWARD_MODE="not-a-reward")
        self.assertEqual(result.returncode, 2, result.stdout)
        self.assertIn("invalid APPGEN_REWARD_MODE", result.stdout)

    def test_invalid_curriculum_mode_fails_closed(self):
        result = self._run(UED_CURRICULUM_MODE="not-a-curriculum")
        self.assertEqual(result.returncode, 2, result.stdout)
        self.assertIn("invalid UED_CURRICULUM_MODE", result.stdout)

    def test_random_pool_with_simple_path_fails_closed(self):
        result = self._run(APPGEN_SAMPLING_STRATEGY="random_pool")
        self.assertEqual(result.returncode, 2, result.stdout)
        self.assertIn("random_pool requires UED_CURRICULUM_MODE=adaptive", result.stdout)

    def test_resolved_contract_records_reward_and_schedule(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            contract = Path(tmpdir) / "run_contract.json"
            result = self._run(
                APPGEN_REWARD_MODE="dense",
                APPGEN_CONFIG_JSON=str(contract),
                MOBILE_SYSTEM_PROMPT_PATH=str(
                    ROOT
                    / "prompts/system_prompt_mobile_use_sft_v1.txt"
                ),
                MODEL_PATH="model-under-test",
                MODEL_REVISION="immutable-revision",
            )
            self.assertEqual(result.returncode, 0, result.stdout)
            payload = json.loads(contract.read_text(encoding="utf-8"))
        self.assertEqual(payload["curriculum_mode"], "simple_path")
        self.assertEqual(payload["sampling_strategy"], "curriculum")
        self.assertEqual(payload["plr_perp"], "True")
        self.assertEqual(payload["appgen_reward_mode"], "dense")
        self.assertEqual(payload["reward_shaping"], "potential_pbrs")
        self.assertEqual(payload["dense_reward_emission"], "delta")
        self.assertEqual(payload["simple_path_start"], "4")
        self.assertEqual(payload["simple_path_end"], "20")
        self.assertEqual(payload["model_revision"], "immutable-revision")
        self.assertEqual(payload["system_prompt_bytes"], 3702)


if __name__ == "__main__":
    unittest.main()
