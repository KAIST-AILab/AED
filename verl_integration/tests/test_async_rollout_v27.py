"""CPU contracts for the v27 bounded async AppGen rollout."""

from __future__ import annotations

import asyncio
import concurrent.futures
import importlib.util
import sys
import time
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
_ASYNC_PATH = ROOT / "verl_integration" / "mobilegui" / "async_rollout.py"
_SPEC = importlib.util.spec_from_file_location("appgen_async_rollout_v27", _ASYNC_PATH)
_ASYNC_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
sys.modules[_SPEC.name] = _ASYNC_MODULE
_SPEC.loader.exec_module(_ASYNC_MODULE)
ASYNC_ROLLOUT_CONTRACT = _ASYNC_MODULE.ASYNC_ROLLOUT_CONTRACT
BoundedAsyncRouter = _ASYNC_MODULE.BoundedAsyncRouter
_build_async_output = _ASYNC_MODULE._build_async_output
_gather_drained = _ASYNC_MODULE._gather_drained
_prepare_retained_row = _ASYNC_MODULE._prepare_retained_row
_run_trajectories = _ASYNC_MODULE._run_trajectories


class _FakeServer:
    def __init__(self, delays=None, events=None):
        self.delays = dict(delays or {})
        self.events = events if events is not None else []
        self.active = 0
        self.peak = 0

    async def generate_tokenized(
        self,
        *,
        prompt_token_ids,
        multi_modal_data,
        do_sample,
        validate,
        request_id,
    ):
        key = tuple(prompt_token_ids)
        self.active += 1
        self.peak = max(self.peak, self.active)
        self.events.append(("start", key, request_id))
        try:
            await asyncio.sleep(self.delays.get(key, 0.005))
            self.events.append(("finish", key, request_id))
            return {"token_ids": [key[-1]], "logprobs": [-0.25]}
        finally:
            self.active -= 1


class BoundedRouterTests(unittest.IsolatedAsyncioTestCase):
    async def test_global_and_per_server_limits_hold(self):
        servers = [_FakeServer(), _FakeServer()]
        router = BoundedAsyncRouter(servers, max_total=3, per_server=2)

        async def one(index):
            return await router.generate(
                prompt_token_ids=[index],
                multi_modal_data=None,
                do_sample=True,
                validate=False,
                request_id=f"r-{index}",
            )

        outputs = await asyncio.gather(*(one(index) for index in range(12)))
        self.assertEqual(len(outputs), 12)
        stats = router.stats()
        self.assertEqual(stats.requests, 12)
        self.assertLessEqual(stats.peak_total, 3)
        self.assertTrue(all(value <= 2 for value in stats.peak_per_server))
        self.assertTrue(all(server.peak <= 2 for server in servers))

    async def test_fast_trajectory_reaches_next_turn_before_slow_one_finishes(self):
        events = []
        server = _FakeServer(
            delays={(0, 0): 0.005, (0, 1): 0.005, (1, 0): 0.08},
            events=events,
        )
        router = BoundedAsyncRouter([server], max_total=2, per_server=2)

        async def trajectory(slot, turns):
            for turn in range(turns):
                await router.generate(
                    prompt_token_ids=[slot, turn],
                    multi_modal_data={"slot": slot},
                    do_sample=True,
                    validate=False,
                    request_id=f"slot-{slot}-turn-{turn}",
                )

        await asyncio.gather(trajectory(0, 2), trajectory(1, 1))
        fast_turn_2_start = events.index(("start", (0, 1), "slot-0-turn-1"))
        slow_turn_1_finish = events.index(("finish", (1, 0), "slot-1-turn-0"))
        self.assertLess(fast_turn_2_start, slow_turn_1_finish)

    async def test_capacity_configuration_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "aggregate server capacity"):
            BoundedAsyncRouter([_FakeServer()], max_total=3, per_server=2)

    async def test_first_failure_is_raised_only_after_other_tasks_drain(self):
        events = []

        async def fail_fast():
            await asyncio.sleep(0.005)
            events.append("failed")
            raise RuntimeError("scripted generation failure")

        async def finish_slow():
            await asyncio.sleep(0.04)
            events.append("drained")

        tasks = [asyncio.create_task(fail_fast()), asyncio.create_task(finish_slow())]
        with self.assertRaisesRegex(RuntimeError, "scripted generation failure"):
            await _gather_drained(tasks)
        self.assertEqual(events, ["failed", "drained"])
        self.assertTrue(all(task.done() for task in tasks))


class AsyncOutputContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from tensordict import TensorDict  # noqa: F401
            from verl import DataProto  # noqa: F401

            cls.have_verl = True
        except Exception:
            cls.have_verl = False

    def test_fixed_padding_multi_eos_mask_logprobs_and_mrope_positions(self):
        if not self.have_verl:
            self.skipTest("pinned verl/tensordict not importable outside image")
        from tensordict import TensorDict
        from verl import DataProto

        prompt_ids = torch.tensor([[0, 10, 11]], dtype=torch.long)
        prompt_mask = torch.tensor([[0, 1, 1]], dtype=torch.long)
        # Qwen-VL mRoPE: batch × axes × prompt length.
        prompt_positions = torch.tensor(
            [[[0, 0, 1], [0, 0, 1], [0, 0, 1]]], dtype=torch.long
        )
        proto = DataProto(
            batch=TensorDict(
                {
                    "input_ids": prompt_ids,
                    "attention_mask": prompt_mask,
                    "position_ids": prompt_positions,
                },
                batch_size=1,
            ),
            non_tensor_batch={
                "raw_prompt": np.asarray([[{"role": "user"}]], dtype=object)
            },
            # The production Qwen generation config supplies a list.  Use the
            # second EOS to catch accidental scalar-token masking.
            meta_info={"pad_token_id": 0, "eos_token_id": [2, 3]},
        )
        output = _build_async_output(
            proto,
            {"token_ids": [20, 3], "logprobs": [-0.1, -0.2]},
            response_length=4,
        )
        self.assertEqual(output.batch["responses"].tolist(), [[20, 3, 0, 0]])
        self.assertEqual(
            output.batch["attention_mask"][0, -4:].tolist(), [1, 1, 0, 0]
        )
        self.assertTrue(
            torch.allclose(
                output.batch["rollout_log_probs"],
                torch.tensor([[-0.1, -0.2, -1.0, -1.0]]),
            )
        )
        self.assertEqual(tuple(output.batch["position_ids"].shape), (1, 3, 7))
        self.assertEqual(output.batch["prompts"].tolist(), prompt_ids.tolist())

        with self.assertRaisesRegex(RuntimeError, "omitted.*logprobs"):
            _build_async_output(
                proto,
                {"token_ids": [20], "logprobs": None},
                response_length=4,
            )


class RetainedRowTests(unittest.TestCase):
    def setUp(self):
        self.multi_modal_inputs = {"pixel_values": object()}
        self.anchor_obs = object()
        self.source_row = {
            "multi_modal_inputs": self.multi_modal_inputs,
            "anchor_obs": self.anchor_obs,
            "uid": "group-0",
            "reward": 1.0,
        }

    def test_training_row_keeps_multimodal_payload_identity(self):
        retained_row = dict(self.source_row)

        result = _prepare_retained_row(retained_row, validate=False)

        self.assertIs(result, retained_row)
        self.assertEqual(result.keys(), self.source_row.keys())
        self.assertIs(result["multi_modal_inputs"], self.multi_modal_inputs)
        self.assertIs(self.source_row["multi_modal_inputs"], self.multi_modal_inputs)
        for name, value in self.source_row.items():
            self.assertIs(result[name], value)

    def test_validation_row_drops_only_multimodal_payload_without_mutating_source(self):
        retained_row = dict(self.source_row)
        expected_other_fields = {
            name: value
            for name, value in retained_row.items()
            if name != "multi_modal_inputs"
        }

        result = _prepare_retained_row(retained_row, validate=True)

        self.assertIs(result, retained_row)
        self.assertNotIn("multi_modal_inputs", result)
        self.assertEqual(set(result), set(expected_other_fields))
        for name, value in expected_other_fields.items():
            self.assertIs(result[name], value)
        self.assertIs(self.source_row["multi_modal_inputs"], self.multi_modal_inputs)
        self.assertEqual(
            set(self.source_row), set(expected_other_fields) | {"multi_modal_inputs"}
        )
        self.assertIs(self.source_row["anchor_obs"], self.anchor_obs)


class AsyncTrajectoryStateMachineTests(unittest.IsolatedAsyncioTestCase):
    async def test_out_of_order_completion_preserves_canonical_rows_and_metadata(self):
        try:
            from verl import DataProto
        except Exception:
            self.skipTest("pinned verl not importable outside image")
        try:
            from agent_system.multi_turn_rollout.utils import to_list_of_dict  # noqa: F401
        except Exception:
            # Local developer environments may have verl.protocol but not the
            # pinned verl-agent checkout.  Install a minimal conversion shim;
            # the image test uses the real helper.
            import types

            def to_list_of_dict(data):
                rows = []
                for index in range(len(data.batch)):
                    row = {name: value[index] for name, value in data.batch.items()}
                    row.update(
                        {
                            name: value[index]
                            for name, value in data.non_tensor_batch.items()
                        }
                    )
                    rows.append(row)
                return rows

            agent = types.ModuleType("agent_system")
            multi = types.ModuleType("agent_system.multi_turn_rollout")
            utils = types.ModuleType("agent_system.multi_turn_rollout.utils")
            utils.to_list_of_dict = to_list_of_dict
            sys.modules.setdefault("agent_system", agent)
            sys.modules.setdefault("agent_system.multi_turn_rollout", multi)
            sys.modules["agent_system.multi_turn_rollout.utils"] = utils

        class Tokenizer:
            pad_token_id = 0
            eos_token_id = 2

            @staticmethod
            def batch_decode(responses, skip_special_tokens=True):
                del skip_special_tokens
                return [str(int(row[0])) for row in responses]

        class Collector:
            tokenizer = Tokenizer()
            config = SimpleNamespace(
                env=SimpleNamespace(max_steps=4, rollout=SimpleNamespace(n=2)),
                data=SimpleNamespace(max_response_length=4),
                actor_rollout_ref=SimpleNamespace(
                    rollout=SimpleNamespace(response_length=4)
                ),
            )

            @staticmethod
            def preprocess_batch(gen_batch, obs):
                slot = int(gen_batch.non_tensor_batch["slot"][0])
                turn = int(str(obs["text"][0]).rsplit(":", 1)[1])
                mm = np.empty(1, dtype=object)
                mm[0] = {"image": [f"slot-{slot}-turn-{turn}"]}
                raw = np.empty(1, dtype=object)
                raw[0] = [{"role": "user", "content": obs["text"][0]}]
                training_mm = np.empty(1, dtype=object)
                training_mm[0] = {"pixel_values": f"train-{slot}-{turn}"}
                return DataProto.from_single_dict(
                    {
                        "input_ids": torch.tensor([[0, 10 + slot, 20 + turn]]),
                        "attention_mask": torch.tensor([[0, 1, 1]]),
                        "position_ids": torch.tensor([[0, 0, 1]]),
                        "raw_prompt_ids": np.asarray(
                            [[10 + slot, 20 + turn]], dtype=object
                        ),
                        "multi_modal_data": mm,
                        "raw_prompt": raw,
                        "multi_modal_inputs": training_mm,
                        "anchor_obs": np.asarray([f"anchor-{slot}-{turn}"], dtype=object),
                        "index": np.asarray([0], dtype=np.int64),
                        "data_source": np.asarray(["fake"], dtype=object),
                    }
                )

        class Env:
            horizons = [2, 1, 3, 2]

            def __init__(self):
                import threading

                self.turns = [0] * 4
                self.lock = threading.Lock()
                self.max_inflight = [0] * 4
                self.inflight = [0] * 4

            def step_subset(self, indices, actions):
                self.assert_one(indices, actions)
                slot = int(indices[0])
                with self.lock:
                    self.inflight[slot] += 1
                    self.max_inflight[slot] = max(
                        self.max_inflight[slot], self.inflight[slot]
                    )
                    self.turns[slot] += 1
                    turn = self.turns[slot]
                    self.inflight[slot] -= 1
                done = turn >= self.horizons[slot]
                obs = {
                    "text": [f"slot:{slot}:{turn}"],
                    "image": np.asarray([None], dtype=object),
                    "anchor": [f"anchor-{slot}-{turn}"],
                }
                info = {
                    "is_action_valid": True,
                    "tool_calling": 1.0,
                    "complete": float(done),
                    "complete_correct": float(done),
                    "won": done,
                    "action": actions[0],
                }
                return obs, np.asarray([float(done)]), np.asarray([done]), [info]

            @staticmethod
            def assert_one(indices, actions):
                if len(indices) != 1 or len(actions) != 1:
                    raise AssertionError((indices, actions))

        batch_size = 4
        gen_batch = DataProto.from_single_dict(
            {
                "seed": torch.arange(batch_size).view(batch_size, 1),
                "slot": np.arange(batch_size, dtype=np.int64),
            },
            meta_info={"do_sample": True, "validate": False},
        )
        initial_images = np.empty(batch_size, dtype=object)
        initial_images[:] = None
        initial_obs = {
            "text": [f"slot:{slot}:0" for slot in range(batch_size)],
            "image": initial_images,
            "anchor": [f"anchor-{slot}-0" for slot in range(batch_size)],
        }
        events = []
        server = _FakeServer(delays={(11, 20): 0.08}, events=events)
        router = BoundedAsyncRouter([server], max_total=4, per_server=4)
        env = Env()
        uid = np.asarray(["g0", "g0", "g1", "g1"], dtype=object)
        traj = np.asarray([f"t{slot}" for slot in range(batch_size)], dtype=object)
        metadata = {
            "env_id": np.asarray(["e0", "e0", "e1", "e1"], dtype=object),
            "score_only": np.asarray([False, False, True, True], dtype=bool),
            "ued_mode": np.asarray(["replay", "replay", "new", "new"], dtype=object),
            "task_id": np.asarray(["a", "a", "b", "b"], dtype=object),
            "ued_pad": np.asarray([False, False, False, True], dtype=bool),
        }
        batches = [[] for _ in range(batch_size)]
        infos = [[] for _ in range(batch_size)]
        rewards = np.zeros(batch_size, dtype=np.float32)
        lengths = np.zeros(batch_size, dtype=np.float32)
        tools = np.zeros(batch_size, dtype=np.float32)
        done = np.zeros(batch_size, dtype=bool)

        await _run_trajectories(
            collector=Collector(),
            gen_batch=gen_batch,
            envs=env,
            initial_obs=initial_obs,
            router=router,
            uid_batch=uid,
            traj_uid=traj,
            metadata=metadata,
            total_batch_list=batches,
            total_infos=infos,
            episode_rewards=rewards,
            episode_lengths=lengths,
            tool_callings=tools,
            is_done=done,
            use_multiturn_transcript=False,
            object_array=lambda values: np.asarray(list(values), dtype=object),
            previous_user_content=lambda value: value,
            truncate_action=lambda value: value,
        )

        self.assertEqual(lengths.tolist(), [2.0, 1.0, 3.0, 2.0])
        self.assertEqual([len(rows) for rows in batches], [2, 1, 3, 2])
        self.assertTrue(done.all())
        self.assertEqual(env.max_inflight, [1, 1, 1, 1])
        self.assertEqual(tools.tolist(), lengths.tolist())
        for slot, rows in enumerate(batches):
            for turn, row in enumerate(rows):
                self.assertEqual(row["index"], slot)
                self.assertEqual(row["uid"], uid[slot])
                self.assertEqual(row["traj_uid"], traj[slot])
                for name, values in metadata.items():
                    self.assertEqual(row[name], values[slot])
                self.assertEqual(
                    row["multi_modal_inputs"]["pixel_values"],
                    f"train-{slot}-{turn}",
                )
        fast_turn_2 = next(
            index
            for index, event in enumerate(events)
            if event[0] == "start" and event[1] == (10, 21)
        )
        slow_turn_1 = next(
            index
            for index, event in enumerate(events)
            if event[0] == "finish" and event[1] == (11, 20)
        )
        self.assertLess(fast_turn_2, slow_turn_1)


class StepSubsetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from verl_integration.mobilegui.envs import AppGenMultiProcessEnv

            cls.worker_type = AppGenMultiProcessEnv
        except Exception:
            cls.worker_type = None

    def _worker(self):
        if self.worker_type is None:
            self.skipTest("mobilegui gym/verl dependencies not importable")
        worker = object.__new__(self.worker_type)
        worker.batch_size = 4
        worker._executor = concurrent.futures.ThreadPoolExecutor(max_workers=4)
        import threading

        worker._subset_lock = threading.Lock()
        worker._subset_inflight = set()
        return worker

    def test_noncontiguous_slots_keep_identity(self):
        worker = self._worker()
        calls = []

        def fake_step(_self, slot, action):
            calls.append((slot, action))
            return {"slot": slot}, float(slot), False, {"slot": slot}

        worker._sync_step = MethodType(fake_step, worker)
        try:
            obs, rewards, dones, infos = worker.step_subset([3, 1], ["a", "b"])
            self.assertEqual(calls, [(3, "a"), (1, "b")])
            self.assertEqual([row["slot"] for row in obs], [3, 1])
            self.assertEqual(rewards, [3.0, 1.0])
            self.assertEqual(dones, [False, False])
            self.assertEqual([row["slot"] for row in infos], [3, 1])
        finally:
            worker._executor.shutdown(wait=True)

    def test_overlap_is_rejected_and_all_mutations_are_drained_on_error(self):
        worker = self._worker()
        completed = []

        def fake_step(_self, slot, action):
            if slot == 0:
                time.sleep(0.04)
                completed.append(slot)
                return {}, 0.0, False, {}
            raise RuntimeError("scripted env failure")

        worker._sync_step = MethodType(fake_step, worker)
        started = time.monotonic()
        try:
            with self.assertRaisesRegex(RuntimeError, "scripted env failure"):
                worker.step_subset([0, 1], ["slow", "fail"])
            self.assertGreaterEqual(time.monotonic() - started, 0.035)
            self.assertEqual(completed, [0])
            self.assertEqual(worker._subset_inflight, set())

            with worker._subset_lock:
                worker._subset_inflight.add(2)
            with self.assertRaisesRegex(RuntimeError, "already in flight"):
                worker.step_subset([2], ["duplicate"])
        finally:
            worker._executor.shutdown(wait=True)

    def test_submit_failure_still_drains_already_admitted_mutation(self):
        worker = self._worker()
        real_executor = worker._executor
        completed = []

        def fake_step(_self, slot, action):
            del action
            time.sleep(0.04)
            completed.append(slot)
            return {}, 0.0, False, {}

        class FailSecondSubmit:
            def __init__(self, inner):
                self.inner = inner
                self.calls = 0

            def submit(self, *args, **kwargs):
                self.calls += 1
                if self.calls == 2:
                    raise RuntimeError("scripted submit failure")
                return self.inner.submit(*args, **kwargs)

        worker._sync_step = MethodType(fake_step, worker)
        worker._executor = FailSecondSubmit(real_executor)
        started = time.monotonic()
        try:
            with self.assertRaisesRegex(RuntimeError, "scripted submit failure"):
                worker.step_subset([0, 1], ["slow", "never-submitted"])
            self.assertGreaterEqual(time.monotonic() - started, 0.035)
            self.assertEqual(completed, [0])
            self.assertEqual(worker._subset_inflight, set())
        finally:
            worker._executor = real_executor
            real_executor.shutdown(wait=True)


class AsyncPatchSourceTests(unittest.TestCase):
    def test_patch_contains_all_fail_closed_v27_seams(self):
        source = (ROOT / "verl_integration" / "patch_verl_agent.py").read_text()
        compile(source, "patch_verl_agent.py", "exec")
        for sentinel in (
            "AppGen-vllm-v1-non-block-signature-v28",
            "AppGen-bounded-async-engine-cap-v27",
            "AppGen-async-vllm-zero-swap-v1",
            "AppGen-raw-token-sampling-contract-v27",
            "AppGen-bounded-raw-token-endpoint-v27",
            "AppGen-bounded-async-dispatch-v27",
            "AppGen-bounded-async-lifecycle-v27",
            "AppGen-bounded-async-partial-wake-drain-v27",
            "AppGen-bounded-async-initial-sleep-v27",
        ):
            self.assertIn(sentinel, source)
        self.assertIn("AppGen-bounded-async-engine-cap-range-v35", source)
        self.assertIn("if not 1 <= self._appgen_max_num_seqs <= 64:", source)
        self.assertIn("P8B_CAP_RANGE_OLD", source)
        self.assertIn("non_block: bool = False", source)
        self.assertIn("if non_block:", source)
        self.assertIn("max_num_seqs=self._appgen_max_num_seqs", source)
        self.assertIn("swap_space=0", source)
        self.assertIn("self.engine.generate(prompt, params, str(request_id))", source)
        self.assertIn("async vLLM omitted selected-token logprobs", source)
        self.assertIn("self.async_rollout_manager.wake_up()", source)
        self.assertIn("self.async_rollout_manager.sleep()", source)
        self.assertIn("except BaseException as _appgen_sleep_exc", source)
        self.assertIn(
            "force the first async wake to load resumed actor weights",
            source,
        )
        self.assertIn("run_bounded_async_vanilla_loop", source)
        self.assertIn(ASYNC_ROLLOUT_CONTRACT, (ROOT / "verl_integration" / "mobilegui" / "async_rollout.py").read_text())


if __name__ == "__main__":
    unittest.main()
