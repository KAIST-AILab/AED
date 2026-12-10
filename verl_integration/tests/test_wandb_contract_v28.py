from __future__ import annotations

import ast
import os
from pathlib import Path
import unittest
from unittest import mock

from verl_integration.wandb_contract import init_audited_wandb


class _Wandb:
    def __init__(self):
        self.calls = []

    def init(self, **kwargs):
        self.calls.append(kwargs)
        return kwargs


class WandbContractTest(unittest.TestCase):
    def call(self, environ):
        wandb = _Wandb()
        result = init_audited_wandb(
            wandb,
            project_name="project",
            experiment_name="experiment",
            config={"x": 1},
            environ=environ,
        )
        self.assertEqual(len(wandb.calls), 1)
        return result

    def test_unset_identity_preserves_fresh_sdk_generated_run(self):
        call = self.call({"WANDB_ENTITY": "team"})
        self.assertNotIn("id", call)
        self.assertNotIn("resume", call)
        self.assertEqual(call["entity"], "team")

    def test_must_continues_exact_run_and_allows_horizon_change(self):
        call = self.call(
            {
                "WANDB_RUN_ID": "existing",
                "WANDB_RESUME": "must",
                "WANDB_ENTITY": "team",
            }
        )
        self.assertEqual(call["id"], "existing")
        self.assertEqual(call["resume"], "must")
        self.assertIs(call["allow_val_change"], True)
        self.assertEqual(call["entity"], "team")

    def test_never_creates_supplied_fresh_identity(self):
        call = self.call(
            {
                "WANDB_RUN_ID": "new-id",
                "WANDB_RESUME": "never",
                "WANDB_ENTITY": "team",
            }
        )
        self.assertEqual(call["id"], "new-id")
        self.assertEqual(call["resume"], "never")
        self.assertNotIn("allow_val_change", call)
        self.assertEqual(call["entity"], "team")

    def test_resume_without_id_is_forbidden(self):
        for mode in ("must", "never", ""):
            with self.subTest(mode=mode), self.assertRaisesRegex(
                RuntimeError, "WANDB_RESUME requires"
            ):
                self.call({"WANDB_RESUME": mode})

    def test_id_requires_exact_audited_mode(self):
        for mode in (None, "auto", "allow", "Must"):
            environ = {"WANDB_RUN_ID": "run"}
            if mode is not None:
                environ["WANDB_RESUME"] = mode
            with self.subTest(mode=mode), self.assertRaisesRegex(
                RuntimeError, "audited WANDB_RESUME"
            ):
                self.call(environ)

    def test_staged_v1_tracking_block_upgrades_and_executes_never(self):
        patch_path = Path(__file__).resolve().parents[1] / "patch_verl_agent.py"
        tree = ast.parse(patch_path.read_text(encoding="utf-8"))
        assignments = {
            node.targets[0].id: ast.literal_eval(node.value)
            for node in tree.body
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in {"P0_WANDB_NEW", "P0B_WANDB_NEW"}
        }
        old = assignments["P0_WANDB_NEW"]
        new = assignments["P0B_WANDB_NEW"]
        staged_v1 = "# staged-v27\n" + old + "\n"
        self.assertEqual(staged_v1.count("P0-wandb-resume-must-v1"), 1)

        upgraded = staged_v1.replace(old, new, 1)
        self.assertEqual(upgraded.count("P0b-wandb-audited-mode-v2"), 1)
        self.assertNotIn(
            "WANDB_RUN_ID requires WANDB_RESUME=must", upgraded
        )
        self.assertEqual(upgraded.count("init_audited_wandb("), 1)

        # Execute the exact emitted tracking block, not a hand-written proxy.
        namespace = {}
        exec("def staged_tracking(wandb, project_name, experiment_name, config):\n" + new + "\n", namespace)
        wandb = _Wandb()
        with mock.patch.dict(
            os.environ,
            {"WANDB_RUN_ID": "fresh-v28", "WANDB_RESUME": "never"},
            clear=True,
        ):
            namespace["staged_tracking"](
                wandb, "project", "experiment", {"x": 1}
            )
        self.assertEqual(wandb.calls[0]["id"], "fresh-v28")
        self.assertEqual(wandb.calls[0]["resume"], "never")


if __name__ == "__main__":
    unittest.main()
