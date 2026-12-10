from __future__ import annotations

import ast
from pathlib import Path
import textwrap
import unittest


ROOT = Path(__file__).resolve().parents[2]
PATCH_SOURCE = ROOT / "verl_integration" / "patch_verl_agent.py"
CONFIG_SOURCE = ROOT / "verl_integration" / "config" / "uedgpo_qwen25vl.sh"


class ObservabilityPatchSourceContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = PATCH_SOURCE.read_text(encoding="utf-8")
        cls.config_source = CONFIG_SOURCE.read_text(encoding="utf-8")

    def test_observability_runs_once_before_any_actor_mask(self):
        source = self.source
        self.assertEqual(source.count("AppGen-v28-observability-v1"), 2)
        p2c = source.index("P2C_NEW = (")
        report = source.index("self.ued_bridge.report_from_batch(batch)", p2c)
        observe = source.index("+ P2C_OBSERVABILITY_BLOCK", report)
        mask = source.index("batch.batch['advantages'] =", observe)
        self.assertLess(report, observe)
        self.assertLess(observe, mask)
        self.assertIn("expected_group_size=int(self.config.env.rollout.n)", source)
        self.assertNotIn(
            "expected_group_size=int(self.config.actor_rollout_ref.rollout.n)",
            source,
        )
        self.assertIn("except _AppGenObsContractError:", source)
        self.assertIn("decision-critical v28 observability failed", source)
        self.assertNotIn("optional observability failed", source)
        self.assertIn("metrics.update(_appgen_obs)", source)
        self.assertIn(
            "P2C_OBSERVABILITY_UPGRADE_ANCHOR,\n    P2C_OBSERVABILITY_UPGRADE_NEW",
            source,
        )

    def test_group_gated_credit_runs_after_observability_before_actor_mask(self):
        source = self.source
        self.assertEqual(source.count("AppGen-group-gated-credit-v1"), 2)
        self.assertEqual(
            source.count("AppGen-group-gated-preflight-v1"),
            2,
        )
        p2c = source.index("P2C_NEW = (")
        observe = source.index("+ P2C_OBSERVABILITY_BLOCK", p2c)
        group_gated = source.index("+ P2C_GROUP_GATED_BLOCK", observe)
        mask = source.index("batch.batch['advantages'] =", group_gated)
        self.assertLess(observe, group_gated)
        self.assertLess(group_gated, mask)
        self.assertIn(
            "apply_group_gated_advantages as _appgen_apply_group_gated_advantages",
            source,
        )
        block_definition = source.index("P2C_GROUP_GATED_BLOCK = (")
        disabled = source.index(
            "if _appgen_group_gated_flag in "
            "('0', 'false', 'no', 'off', ''):",
            block_definition,
        )
        helper_import = source.index(
            "from verl_integration.group_gated_credit import (",
            disabled,
        )
        self.assertLess(disabled, helper_import)
        self.assertIn(
            "metrics['ued/group_gated_credit_enabled'] = 0.0",
            source[disabled:helper_import],
        )
        self.assertIn("curriculum_score_mode=str(", source)
        self.assertIn("self.config.env.curriculum_score_mode", source)
        self.assertIn(
            "P2C_GROUP_GATED_UPGRADE_ANCHOR,\n"
            "    P2C_GROUP_GATED_UPGRADE_NEW",
            source,
        )
        self.assertIn(
            "P2C_ANCHOR + \"\\n\" + P2C_GROUP_GATED_PREFLIGHT_BLOCK",
            source,
        )
        self.assertIn(
            "group-gated credit requires env.dense_reward=True",
            source,
        )
        tree = ast.parse(source)
        for block_name in (
            "P2C_GROUP_GATED_PREFLIGHT_BLOCK",
            "P2C_GROUP_GATED_BLOCK",
        ):
            assignment = next(
                node
                for node in tree.body
                if isinstance(node, ast.Assign)
                and any(
                    isinstance(target, ast.Name)
                    and target.id == block_name
                    for target in node.targets
                )
            )
            block = ast.literal_eval(assignment.value)
            compile(
                "def _group_gated_patch_contract(self, batch, metrics):\n"
                + textwrap.indent(textwrap.dedent(block), "    "),
                f"<{block_name}>",
                "exec",
            )

    def test_rollout_metadata_contains_verified_success_and_identity(self):
        source = self.source
        self.assertIn("'app_entry', 'target_reach', 'complete', 'complete_correct'", source)
        component_tuples = []
        offset = 0
        while True:
            start = source.find("_appgen_component_keys = (", offset)
            if start < 0:
                break
            end = source.index("for _appgen_ck in _appgen_component_keys", start)
            component_tuples.append(source[start:end])
            offset = end
        self.assertEqual(len(component_tuples), 3)
        for component_tuple in component_tuples:
            self.assertIn("'route_progress'", component_tuple)
            self.assertIn("'stateful_same_page'", component_tuple)
        self.assertIn("batch.non_tensor_batch['env_id'] = _appgen_env_id", source)
        self.assertIn("batch.non_tensor_batch['task_id'] = _appgen_task_id", source)
        self.assertIn(
            "batch.non_tensor_batch['ued_category'] = _appgen_ued_category",
            source,
        )
        self.assertIn(
            "batch.non_tensor_batch['ued_warmup'] = _appgen_ued_warmup",
            source,
        )
        self.assertIn(
            "batch.non_tensor_batch['ued_task_length'] = _appgen_ued_task_length",
            source,
        )
        self.assertIn("batch.non_tensor_batch['traj_uid'] = traj_uid", source)

    def test_p0b_upgrade_is_idempotent_and_runtime_helper_backed(self):
        source = self.source
        self.assertEqual(source.count("P0b-wandb-audited-mode-v2"), 2)
        self.assertIn("P0_WANDB_NEW,\n    P0B_WANDB_NEW", source)
        self.assertIn("from verl_integration.wandb_contract import init_audited_wandb", source)

    def test_group_gated_credit_config_is_explicitly_opt_in(self):
        config = self.config_source
        self.assertIn(
            "APPGEN_GROUP_GATED_CREDIT=${APPGEN_GROUP_GATED_CREDIT:-False}",
            config,
        )
        self.assertIn(
            "APPGEN_GROUP_GATED_CREDIT_EPS="
            "${APPGEN_GROUP_GATED_CREDIT_EPS:-1e-6}",
            config,
        )
        self.assertIn(
            "export APPGEN_GROUP_GATED_CREDIT APPGEN_GROUP_GATED_CREDIT_EPS",
            config,
        )


if __name__ == "__main__":
    unittest.main()
