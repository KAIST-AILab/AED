"""Structural contracts for the thin v24 trainer memory-safety patch."""

from __future__ import annotations

import ast
import os
import unittest
from pathlib import Path


def _trainer_source() -> str:
    root = Path(os.environ.get("VERL_AGENT_ROOT", "/opt/verl-agent"))
    path = root / "verl" / "trainer" / "ppo" / "ray_trainer.py"
    return path.read_text(encoding="utf-8")


def _rollout_source() -> str:
    root = Path(os.environ.get("VERL_AGENT_ROOT", "/opt/verl-agent"))
    path = (
        root
        / "agent_system"
        / "multi_turn_rollout"
        / "rollout_loop.py"
    )
    return path.read_text(encoding="utf-8")

def _async_server_source() -> str:
    root = Path(os.environ.get("VERL_AGENT_ROOT", "/opt/verl-agent"))
    path = (
        root
        / "verl"
        / "workers"
        / "rollout"
        / "vllm_rollout"
        / "vllm_async_server.py"
    )
    return path.read_text(encoding="utf-8")



class MemfixTrainerSourceContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source = _trainer_source()
        ast.parse(cls.source)

    def test_score_only_fastpath_is_unique_and_guarded(self) -> None:
        source = self.source
        self.assertEqual(source.count("P2i-score-only-logprob-fastpath-v1"), 1)
        self.assertEqual(source.count("ued/score_only_logprob_fastpath"), 1)
        self.assertIn("and all(_appgen_score_only_flags)", source)
        self.assertIn(
            "and not bool(self.config.algorithm.use_kl_in_reward)", source
        )
        self.assertIn("if not _appgen_score_only_logprob_fastpath:", source)
        self.assertIn(
            "score-only fast path: skipped old/ref log-prob RPCs", source
        )

    def test_appgen_ued_initialization_is_fail_closed(self) -> None:
        source = self.source
        self.assertEqual(source.count("AppGen-UED-fail-closed-v28"), 1)
        self.assertIn(
            "AppGen/MobileGUI trainer initialization requires UEDBridge",
            source,
        )
        self.assertIn("if 'appgen' in _ued_env_name", source)
        self.assertIn("or 'mobilegui' in _ued_env_name", source)

    def test_reward_advantage_and_ued_report_remain_after_fastpath(self) -> None:
        source = self.source
        fastpath = source.index("P2i-score-only-logprob-fastpath-v1")
        reward = source.rindex("reward_tensor, reward_extra_infos_dict", 0, fastpath)
        advantage = source.index("batch = compute_advantage(", fastpath)
        report = source.index("self.ued_bridge.report_from_batch(batch)", advantage)
        self.assertLess(reward, fastpath)
        self.assertLess(fastpath, advantage)
        self.assertLess(advantage, report)

    def test_iteration_refs_are_deleted_after_logger(self) -> None:
        source = self.source
        logger = source.index("logger.log(data=metrics, step=self.global_steps)")
        cleanup = source.index("P2j-iteration-ref-gc-v1", logger)
        next_progress = source.index("progress_bar.update(1)", cleanup)
        self.assertLess(logger, cleanup)
        self.assertLess(cleanup, next_progress)
        for name in (
            "batch",
            "gen_batch",
            "gen_batch_output",
            "old_log_prob",
            "ref_log_prob",
            "reward_tensor",
            "step_rewards_tensor",
            "actor_output",
        ):
            self.assertIn(f"if '{name}' in locals(): del {name}", source)
        self.assertIn("_appgen_gc.collect()", source)


class ActiveRolloutCompactionSourceContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source = _rollout_source()
        ast.parse(cls.source)

    def test_compaction_contract_is_unique(self) -> None:
        source = self.source
        sentinels = (
            "P4d-active-trajectory-counters-v1",
            "P4d-active-index-compaction-v1",
            "P4d-active-metadata-compaction-v1",
            "P4d-active-action-scatter-v1",
            "P4d-active-info-compaction-v1",
            "P4d-active-trajectory-append-v1",
            "P4d-active-compaction-metrics-v1",
        )
        for sentinel in sentinels:
            self.assertEqual(source.count(sentinel), 1, sentinel)

    def test_only_active_rows_reach_vllm(self) -> None:
        source = self.source
        active = source.index(
            "_appgen_active_indices = np.flatnonzero(active_masks)"
        )
        select = source.index(
            "batch = batch.select_idxs(_appgen_active_indices.tolist())", active
        )
        generate = source.index(
            "actor_rollout_wg.generate_sequences(batch_input_padded)", select
        )
        self.assertLess(active, select)
        self.assertLess(select, generate)
        self.assertIn("if _appgen_active_indices.size == 0:", source)

    def test_grpo_and_ued_identity_are_subset_by_same_indices(self) -> None:
        source = self.source
        for name in (
            "uid_batch",
            "traj_uid",
            "_appgen_env_id",
            "_appgen_ued_category",
            "_appgen_ued_warmup",
            "_appgen_ued_task_length",
            "_appgen_score_only",
            "_appgen_ued_mode",
            "_appgen_task_id",
            "_appgen_ued_pad",
        ):
            self.assertIn(f"{name}[_appgen_active_indices]", source)

    def test_active_actions_are_scattered_before_env_step(self) -> None:
        source = self.source
        decode = source.index("_appgen_active_text_actions =")
        scatter = source.index(
            "text_actions[_appgen_active_indices] = np.asarray(", decode
        )
        env_step = source.index("envs.step(text_actions)", scatter)
        self.assertLess(decode, scatter)
        self.assertLess(scatter, env_step)
        self.assertIn("text_actions = np.full(batch_size, '', dtype=object)", source)

    def test_compact_rows_are_scattered_back_to_original_trajectories(self) -> None:
        source = self.source
        self.assertIn(
            "for _appgen_local_i, _appgen_global_i in "
            "enumerate(_appgen_active_indices):",
            source,
        )
        self.assertIn(
            "total_batch_list[_appgen_global_i].append("
            "batch_list[_appgen_local_i])",
            source,
        )
        self.assertIn(
            "total_infos[_appgen_global_i].append(infos[_appgen_global_i])",
            source,
        )
        self.assertIn(
            "batch.non_tensor_batch['rewards'] = torch_to_numpy(", source
        )
        self.assertIn(
            ")[_appgen_active_indices]", source
        )
        self.assertIn(
            "batch.non_tensor_batch['active_masks'] = np.ones(", source
        )

    def test_external_truncation_still_runs_after_compaction(self) -> None:
        source = self.source
        metrics = source.index("P4d-active-compaction-metrics-v1")
        finalizer = source.index(
            "AppGen-external-truncation-finalizer-v1", metrics
        )
        evaluator = source.index("envs.success_evaluator(", finalizer)
        self.assertLess(metrics, finalizer)
        self.assertLess(finalizer, evaluator)


class VisionPayloadStorageSourceContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source = _rollout_source()
        ast.parse(cls.source)

    def test_only_pixel_payload_is_packed_as_bfloat16(self) -> None:
        source = self.source
        self.assertEqual(
            source.count("AppGen-Qwen3VL-BF16-vision-storage-v1"), 1
        )
        marker = source.index("AppGen-Qwen3VL-BF16-vision-storage-v1")
        store = source.index("row_dict['multi_modal_inputs'] = {", marker)
        self.assertLess(marker, store)
        self.assertIn(
            "_appgen_pixel_keys = {'pixel_values', 'pixel_values_videos'}",
            source,
        )
        self.assertIn("val.to(dtype=torch.bfloat16)", source)
        self.assertIn("key in _appgen_pixel_keys", source)
        self.assertIn("_appgen_value.dtype != torch.bfloat16", source)

class H200FlashAttentionSourceContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source = _async_server_source()
        ast.parse(cls.source)

    def test_async_server_fails_closed_unless_fa2_reaches_ray_actor(self) -> None:
        source = self.source
        self.assertEqual(
            source.count("AppGen-vllm-hopper-fa2-stability-v1"), 1
        )
        self.assertIn("VLLM_FLASH_ATTN_VERSION", source)
        self.assertIn("_appgen_fa_version != '2'", source)
        self.assertIn("pinned to vLLM FlashAttention-2", source)

    def test_async_server_disables_hopper_cascade_attention(self) -> None:
        source = self.source
        self.assertEqual(
            source.count("AppGen-vllm-disable-cascade-attn-v1"), 1
        )
        self.assertIn("disable_cascade_attn=True", source)

class ActiveRolloutDataProtoRuntimeContract(unittest.TestCase):
    def test_noncontiguous_active_selection_preserves_all_row_metadata(self) -> None:
        import numpy as np
        import torch

        from verl import DataProto

        full = DataProto.from_single_dict({
            "token": torch.tensor([[10], [11], [12], [13]]),
            "uid": np.asarray(["g0", "g0", "g1", "g1"], dtype=object),
            "traj_uid": np.asarray(["t0", "t1", "t2", "t3"], dtype=object),
            "env_id": np.asarray(["e0", "e0", "e1", "e1"], dtype=object),
            "score_only": np.asarray([False, False, True, True], dtype=bool),
            "ued_mode": np.asarray(
                ["replay", "replay", "new", "new"], dtype=object
            ),
            "task_id": np.asarray(["a", "a", "b", "b"], dtype=object),
            "ued_pad": np.asarray([False, False, False, True], dtype=bool),
        })
        active_indices = np.asarray([1, 3], dtype=np.int64)

        # Pinned verl's select_idxs accepts a Python list here. Passing the
        # ndarray directly reaches ndarray.type(...) and raises AttributeError.
        compact = full.select_idxs(active_indices.tolist())

        self.assertEqual(compact.batch["token"].flatten().tolist(), [11, 13])
        self.assertEqual(compact.non_tensor_batch["uid"].tolist(), ["g0", "g1"])
        self.assertEqual(
            compact.non_tensor_batch["traj_uid"].tolist(), ["t1", "t3"]
        )
        self.assertEqual(compact.non_tensor_batch["env_id"].tolist(), ["e0", "e1"])
        self.assertEqual(
            compact.non_tensor_batch["score_only"].tolist(), [False, True]
        )
        self.assertEqual(
            compact.non_tensor_batch["ued_mode"].tolist(), ["replay", "new"]
        )
        self.assertEqual(compact.non_tensor_batch["task_id"].tolist(), ["a", "b"])
        self.assertEqual(compact.non_tensor_batch["ued_pad"].tolist(), [False, True])


if __name__ == "__main__":
    unittest.main()
