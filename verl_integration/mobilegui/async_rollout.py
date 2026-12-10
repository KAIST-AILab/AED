"""Bounded, per-trajectory async rollout for the AppGen v27 run.

This module is deliberately opt-in.  The installed verl-agent rollout loop
dispatches here only when it receives an ``AsyncLLMServerManager``; the v26
synchronous worker-group path remains untouched.

Scientific invariants:

* the policy weights stay fixed until every trajectory in the rollout batch
  finishes;
* each persistent AppGen slot has at most one generation request and one env
  mutation in flight;
* the exact existing ``TrajectoryCollector.preprocess_batch`` path supplies
  raw prompt token ids and multimodal data;
* GRPO uid groups, trajectory ids, UED metadata, reward components, external
  truncation, and success evaluation use the same fields as the sync loop;
* request and engine concurrency are bounded (v27: four TP=2 servers, at most
  64 sequences per server, 256 trajectories total), with no stochastic retry.
"""

from __future__ import annotations

import asyncio
import inspect
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch


ASYNC_ROLLOUT_CONTRACT = "AppGen-bounded-async-rollout-v27"

_COMPONENT_KEYS = (
    "app_entry",
    "target_reach",
    "complete",
    "complete_correct",
    "wrong_complete",
    "target_reached_no_complete",
    "final_page_match",
    "stateful_same_page",
    "route_progress",
    "progress_potential",
    "process",
    "outcome",
    "terminate",
    "verified_progress",
    "n_steps",
)


class NoopChatCompletionScheduler:
    """Satisfy pinned VERL's mandatory scheduler construction.

    AppGen does not use the OpenAI chat endpoint: it sends the exact tokenized
    multimodal prompt produced by ``TrajectoryCollector`` directly to the
    async vLLM server.  Pinned VERL nevertheless imports and constructs a chat
    scheduler whenever ``rollout.mode=async``.  Making that unused path
    explicit prevents an accidental fallback to a missing example scheduler.
    """

    def __init__(
        self,
        config: Any,
        model_path: str,
        server_addresses: Sequence[str],
        **_: Any,
    ) -> None:
        self.config = config
        self.model_path = model_path
        self.server_addresses = list(server_addresses)

    async def generate_sequences(self, *_: Any, **__: Any) -> Any:
        raise RuntimeError(
            "AppGen v27 uses raw tokenized async rollout; chat scheduler fallback is forbidden"
        )


@dataclass
class RouterStats:
    requests: int
    peak_total: int
    peak_per_server: List[int]
    request_seconds: float


class BoundedAsyncRouter:
    """Least-inflight routing with hard global and per-server limits."""

    def __init__(
        self,
        servers: Sequence[Any],
        *,
        max_total: int,
        per_server: int,
        request_timeout_s: float = 0.0,
        event_hook: Optional[Callable[[str, int, int], None]] = None,
    ) -> None:
        if not servers:
            raise RuntimeError("bounded async rollout requires at least one vLLM server")
        if max_total <= 0 or per_server <= 0:
            raise ValueError(
                f"async limits must be positive: max_total={max_total} per_server={per_server}"
            )
        if max_total > len(servers) * per_server:
            raise ValueError(
                "global async limit exceeds aggregate server capacity: "
                f"max_total={max_total} servers={len(servers)} per_server={per_server}"
            )

        self.servers = list(servers)
        self.max_total = int(max_total)
        self.per_server = int(per_server)
        self.request_timeout_s = float(request_timeout_s)
        self.event_hook = event_hook

        self._condition = asyncio.Condition()
        self._inflight = [0] * len(self.servers)
        self._peak_per_server = [0] * len(self.servers)
        self._total = 0
        self._peak_total = 0
        self._requests = 0
        self._request_seconds = 0.0
        self._tie_cursor = 0

    async def _reserve(self) -> int:
        async with self._condition:
            await self._condition.wait_for(
                lambda: self._total < self.max_total
                and any(value < self.per_server for value in self._inflight)
            )
            minimum = min(
                value for value in self._inflight if value < self.per_server
            )
            candidates = [
                index
                for index, value in enumerate(self._inflight)
                if value == minimum and value < self.per_server
            ]
            server_index = next(
                (
                    index
                    for index in candidates
                    if index >= self._tie_cursor
                ),
                candidates[0],
            )
            self._tie_cursor = (server_index + 1) % len(self.servers)
            self._inflight[server_index] += 1
            self._total += 1
            self._requests += 1
            self._peak_total = max(self._peak_total, self._total)
            self._peak_per_server[server_index] = max(
                self._peak_per_server[server_index],
                self._inflight[server_index],
            )
            if self.event_hook is not None:
                self.event_hook("start", server_index, self._total)
            return server_index

    async def _release(self, server_index: int, elapsed: float) -> None:
        async with self._condition:
            self._inflight[server_index] -= 1
            self._total -= 1
            self._request_seconds += float(elapsed)
            if self._inflight[server_index] < 0 or self._total < 0:
                raise RuntimeError("bounded async router accounting underflow")
            if self.event_hook is not None:
                self.event_hook("finish", server_index, self._total)
            self._condition.notify_all()

    @staticmethod
    async def _invoke(server: Any, **kwargs: Any) -> Dict[str, Any]:
        method = getattr(server, "generate_tokenized", None)
        if method is None:
            raise RuntimeError(
                "async vLLM server lacks generate_tokenized; v27 image patch is incomplete"
            )
        call = method.remote(**kwargs) if hasattr(method, "remote") else method(**kwargs)
        if inspect.isawaitable(call):
            result = await call
        else:
            # Ray ObjectRef is awaitable in supported Ray versions.  Keep a
            # narrow fallback for CPU fakes and older clients without blocking
            # the event loop.
            try:
                import ray

                result = await asyncio.to_thread(ray.get, call)
            except ImportError:
                result = call
        if not isinstance(result, dict):
            raise TypeError(
                f"generate_tokenized must return dict, got {type(result).__name__}"
            )
        return result

    async def generate(
        self,
        *,
        prompt_token_ids: Sequence[int],
        multi_modal_data: Any,
        do_sample: bool,
        validate: bool,
        request_id: str,
    ) -> Dict[str, Any]:
        server_index = await self._reserve()
        started = time.monotonic()
        try:
            request = self._invoke(
                self.servers[server_index],
                prompt_token_ids=[int(token) for token in prompt_token_ids],
                multi_modal_data=multi_modal_data,
                do_sample=bool(do_sample),
                validate=bool(validate),
                request_id=str(request_id),
            )
            if self.request_timeout_s > 0:
                return await asyncio.wait_for(
                    request, timeout=self.request_timeout_s
                )
            return await request
        finally:
            await self._release(server_index, time.monotonic() - started)

    def stats(self) -> RouterStats:
        return RouterStats(
            requests=self._requests,
            peak_total=self._peak_total,
            peak_per_server=list(self._peak_per_server),
            request_seconds=self._request_seconds,
        )


def _positive_env_int(name: str, default: int) -> int:
    value = int(os.environ.get(name, str(default)))
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _slice_observations(observations: Dict[str, Any], index: int) -> Dict[str, Any]:
    sliced: Dict[str, Any] = {}
    for key, value in observations.items():
        if value is None:
            sliced[key] = None
        elif isinstance(value, np.ndarray):
            if index >= len(value):
                raise IndexError(f"observation {key!r} has no slot {index}")
            if value.dtype == object:
                out = np.empty(1, dtype=object)
                out[0] = value[index]
                sliced[key] = out
            else:
                sliced[key] = value[index : index + 1]
        elif isinstance(value, (list, tuple)):
            sliced[key] = [value[index]]
        else:
            raise TypeError(
                f"unsupported batched observation {key!r}: {type(value).__name__}"
            )
    return sliced


def _first(value: Any, *, name: str) -> Any:
    if isinstance(value, np.ndarray):
        if value.size == 0:
            raise RuntimeError(f"empty async request field: {name}")
        return value[0]
    if isinstance(value, (list, tuple)):
        if not value:
            raise RuntimeError(f"empty async request field: {name}")
        return value[0]
    return value


def _response_length(collector: Any) -> int:
    rollout = collector.config.actor_rollout_ref.rollout
    value = getattr(rollout, "response_length", None)
    if value is None:
        value = collector.config.data.max_response_length
    value = int(value)
    if value <= 0:
        raise RuntimeError(f"invalid rollout response length: {value}")
    return value


def _build_async_output(
    batch_input: Any,
    result: Dict[str, Any],
    *,
    response_length: int,
) -> Any:
    """Recreate pinned vLLM sync ``generate_sequences`` output exactly."""
    from tensordict import TensorDict
    from verl import DataProto

    idx = batch_input.batch["input_ids"]
    attention_mask = batch_input.batch["attention_mask"]
    position_ids = batch_input.batch["position_ids"]
    if int(idx.shape[0]) != 1:
        raise RuntimeError(f"async request must contain one row, got {idx.shape[0]}")

    pad_token_id = int(batch_input.meta_info["pad_token_id"])
    token_ids = [int(token) for token in result.get("token_ids", [])]
    if len(token_ids) > response_length:
        raise RuntimeError(
            f"async server returned {len(token_ids)} tokens, limit={response_length}"
        )

    response = torch.full(
        (1, response_length),
        pad_token_id,
        dtype=idx.dtype,
        device=idx.device,
    )
    if token_ids:
        response[0, : len(token_ids)] = torch.as_tensor(
            token_ids, dtype=idx.dtype, device=idx.device
        )

    rollout_log_probs = torch.full(
        (1, response_length),
        -1.0,
        dtype=torch.float32,
        device=idx.device,
    )
    raw_log_probs_value = result.get("logprobs")
    raw_log_probs = (
        list(raw_log_probs_value) if raw_log_probs_value is not None else []
    )
    if token_ids and not raw_log_probs:
        raise RuntimeError(
            "async vLLM omitted selected-token logprobs for a nonempty response"
        )
    if len(raw_log_probs) != len(token_ids):
        raise RuntimeError(
            "async token/logprob length mismatch: "
            f"tokens={len(token_ids)} logprobs={len(raw_log_probs)}"
        )
    if raw_log_probs:
        rollout_log_probs[0, : len(raw_log_probs)] = torch.as_tensor(
            raw_log_probs, dtype=torch.float32, device=idx.device
        )

    seq = torch.cat([idx, response], dim=-1)
    delta_position_id = torch.arange(
        1, response_length + 1, device=position_ids.device
    ).unsqueeze(0)
    if position_ids.dim() == 3:
        delta_position_id = delta_position_id.view(1, 1, -1).expand(
            1, position_ids.size(1), -1
        )
    response_position_ids = position_ids[..., -1:] + delta_position_id
    output_position_ids = torch.cat(
        [position_ids, response_position_ids], dim=-1
    )
    # The sync worker receives the model generation_config EOS list (Qwen2.5-
    # VL uses both 151645 and 151643), while this raw endpoint bypasses that
    # wrapper.  AsyncLLM returns only the generated tokens, before our right
    # padding, so their exact length is the EOS-agnostic source of truth.  This
    # is equivalent to sync get_response_mask for every completed vLLM output
    # and correctly handles either EOS token plus max-token termination.
    response_attention_mask = torch.zeros(
        (1, response_length),
        dtype=attention_mask.dtype,
        device=attention_mask.device,
    )
    if token_ids:
        response_attention_mask[0, : len(token_ids)] = 1
    output_attention_mask = torch.cat(
        [attention_mask, response_attention_mask], dim=-1
    )

    output_batch = TensorDict(
        {
            "prompts": idx,
            "responses": response,
            "input_ids": seq,
            "rollout_log_probs": rollout_log_probs,
            "attention_mask": output_attention_mask,
            "position_ids": output_position_ids,
        },
        batch_size=1,
    )
    return DataProto(
        batch=output_batch,
        non_tensor_batch=batch_input.non_tensor_batch,
    )


def _metadata_arrays(
    env_kwargs: Any, batch_size: int
) -> Optional[Dict[str, np.ndarray]]:
    if env_kwargs is None:
        return None
    if len(env_kwargs) != batch_size:
        raise RuntimeError(
            f"env_kwargs rows={len(env_kwargs)} do not match rollout rows={batch_size}"
        )
    rows = list(env_kwargs)
    return {
        "env_id": np.asarray(
            [row.get("env_id") if isinstance(row, dict) else None for row in rows],
            dtype=object,
        ),
        "ued_category": np.asarray(
            [str(row.get("ued_category", "")) if isinstance(row, dict) else "" for row in rows],
            dtype=object,
        ),
        "ued_warmup": np.asarray(
            [bool(row.get("ued_warmup", False)) if isinstance(row, dict) else False for row in rows],
            dtype=bool,
        ),
        "ued_task_length": np.asarray(
            [int(row.get("ued_task_length", 0) or 0) if isinstance(row, dict) else 0 for row in rows],
            dtype=np.int32,
        ),
        "score_only": np.asarray(
            [bool(row.get("score_only", False)) if isinstance(row, dict) else False for row in rows],
            dtype=bool,
        ),
        "ued_mode": np.asarray(
            [str(row.get("mode", "")) if isinstance(row, dict) else "" for row in rows],
            dtype=object,
        ),
        "task_id": np.asarray(
            [row.get("task_id") if isinstance(row, dict) else None for row in rows],
            dtype=object,
        ),
        "ued_pad": np.asarray(
            [bool(row.get("ued_pad", False)) if isinstance(row, dict) else False for row in rows],
            dtype=bool,
        ),
    }


def _uid_groups(batch_size: int, group_size: int) -> np.ndarray:
    if group_size > 0:
        values: List[str] = []
        current = ""
        for index in range(batch_size):
            if index % group_size == 0:
                current = str(uuid.uuid4())
            values.append(current)
        return np.asarray(values, dtype=object)
    shared = str(uuid.uuid4())
    return np.asarray([shared] * batch_size, dtype=object)


async def _gather_drained(tasks: Sequence["asyncio.Task[Any]"]) -> None:
    """Wait for every admitted task before propagating the first failure."""
    results = await asyncio.gather(*tasks, return_exceptions=True)
    errors = [result for result in results if isinstance(result, BaseException)]
    if errors:
        first = errors[0]
        if len(errors) > 1:
            print(
                f"[{ASYNC_ROLLOUT_CONTRACT}] drained_after_failure "
                f"errors={len(errors)} first={type(first).__name__}: {first}"
            )
        raise first


def _prepare_retained_row(
    row: Dict[str, Any], *, validate: bool
) -> Dict[str, Any]:
    """Drop validation-only payloads from a freshly materialized result row."""
    if validate:
        row.pop("multi_modal_inputs", None)
    return row


async def _run_trajectories(
    *,
    collector: Any,
    gen_batch: Any,
    envs: Any,
    initial_obs: Dict[str, Any],
    router: BoundedAsyncRouter,
    uid_batch: np.ndarray,
    traj_uid: np.ndarray,
    metadata: Optional[Dict[str, np.ndarray]],
    total_batch_list: List[List[Dict[str, Any]]],
    total_infos: List[List[Dict[str, Any]]],
    episode_rewards: np.ndarray,
    episode_lengths: np.ndarray,
    tool_callings: np.ndarray,
    is_done: np.ndarray,
    use_multiturn_transcript: bool,
    object_array: Callable[[Iterable[Any]], np.ndarray],
    previous_user_content: Callable[[str], Any],
    truncate_action: Callable[[str], str],
) -> None:
    from agent_system.multi_turn_rollout.utils import to_list_of_dict

    max_steps = int(collector.config.env.max_steps)
    response_length = _response_length(collector)
    do_sample = bool(gen_batch.meta_info.get("do_sample", True))
    validate = bool(gen_batch.meta_info.get("validate", False))

    async def run_slot(slot: int) -> None:
        row_batch = gen_batch.select_idxs([slot])
        row_obs = _slice_observations(initial_obs, slot)
        chat_history: List[Dict[str, Any]] = []

        for turn in range(max_steps):
            if use_multiturn_transcript:
                row_obs["chat_history"] = object_array([chat_history])

            batch = collector.preprocess_batch(gen_batch=row_batch, obs=row_obs)
            # preprocess_single_sample sees a one-row slice and therefore uses
            # local item=0.  GiGPO's state/index metadata must retain the
            # original persistent slot just like the full-width sync loop.
            batch.non_tensor_batch["index"] = np.asarray([slot], dtype=np.int64)
            batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
            non_tensor_keys = ["raw_prompt_ids"]
            if "multi_modal_data" in batch.non_tensor_batch:
                non_tensor_keys.append("multi_modal_data")
            if "raw_prompt" in batch.non_tensor_batch:
                non_tensor_keys.append("raw_prompt")
            if "tools_kwargs" in batch.non_tensor_batch:
                non_tensor_keys.append("tools_kwargs")
            batch_input = batch.pop(
                batch_keys=batch_keys_to_pop,
                non_tensor_batch_keys=non_tensor_keys,
            )
            batch_input.meta_info = dict(gen_batch.meta_info)
            # The synchronous WorkerGroup wrapper injects these two ids before
            # calling vLLM.  Raw async requests bypass that wrapper, so restore
            # the same contract from the collector tokenizer when the trainer
            # did not already set them (training batches normally do not).
            batch_input.meta_info.setdefault(
                "eos_token_id", collector.tokenizer.eos_token_id
            )
            batch_input.meta_info.setdefault(
                "pad_token_id", collector.tokenizer.pad_token_id
            )
            if batch_input.meta_info["eos_token_id"] is None:
                raise RuntimeError("async rollout tokenizer has no eos_token_id")
            if batch_input.meta_info["pad_token_id"] is None:
                raise RuntimeError("async rollout tokenizer has no pad_token_id")

            raw_prompt_ids = _first(
                batch_input.non_tensor_batch.pop("raw_prompt_ids"),
                name="raw_prompt_ids",
            )
            multi_modal_data = None
            if "multi_modal_data" in batch_input.non_tensor_batch:
                multi_modal_data = _first(
                    batch_input.non_tensor_batch.pop("multi_modal_data"),
                    name="multi_modal_data",
                )

            result = await router.generate(
                prompt_token_ids=raw_prompt_ids,
                multi_modal_data=multi_modal_data,
                do_sample=do_sample,
                validate=validate,
                request_id=f"appgen-{traj_uid[slot]}-{turn}-{uuid.uuid4().hex}",
            )
            batch_output = _build_async_output(
                batch_input,
                result,
                response_length=response_length,
            )

            batch.non_tensor_batch["uid"] = np.asarray(
                [uid_batch[slot]], dtype=object
            )
            batch.non_tensor_batch["traj_uid"] = np.asarray(
                [traj_uid[slot]], dtype=object
            )
            if metadata is not None:
                for name, values in metadata.items():
                    batch.non_tensor_batch[name] = np.asarray(
                        [values[slot]], dtype=values.dtype
                    )
            batch = batch.union(batch_output)

            text_action = collector.tokenizer.batch_decode(
                batch.batch["responses"], skip_special_tokens=True
            )[0]
            if use_multiturn_transcript:
                obs_texts = row_obs.get("text")
                obs_text = obs_texts[0] if obs_texts is not None else ""
                chat_history.append(
                    {"role": "user", "content": previous_user_content(obs_text)}
                )
                chat_history.append(
                    {"role": "assistant", "content": truncate_action(text_action)}
                )

            row_obs, rewards, dones, infos = await asyncio.to_thread(
                envs.step_subset, [slot], [text_action]
            )
            rewards_flat = np.asarray(rewards).reshape(-1)
            dones_flat = np.asarray(dones).reshape(-1)
            if rewards_flat.size != 1 or dones_flat.size != 1 or len(infos) != 1:
                raise RuntimeError(
                    "step_subset must return exactly one row: "
                    f"rewards={rewards_flat.size} dones={dones_flat.size} infos={len(infos)}"
                )
            reward = float(rewards_flat[0])
            done = bool(dones_flat[0])
            info = infos[0]

            valid = bool(info.get("is_action_valid", True))
            batch.non_tensor_batch["is_action_valid"] = np.asarray(
                [valid], dtype=bool
            )
            tool_callings[slot] += float(info.get("tool_calling", 0.0) or 0.0)
            episode_rewards[slot] += reward
            episode_lengths[slot] += 1
            batch.non_tensor_batch["rewards"] = np.asarray([reward], dtype=object)
            batch.non_tensor_batch["active_masks"] = np.asarray([True], dtype=bool)
            for name in _COMPONENT_KEYS:
                batch.non_tensor_batch[name] = np.asarray(
                    [float(info.get(name, 0.0) or 0.0)], dtype=np.float32
                )

            row = _prepare_retained_row(
                to_list_of_dict(batch)[0], validate=validate
            )
            total_batch_list[slot].append(row)
            total_infos[slot].append(info)
            is_done[slot] = done
            if done:
                return

    tasks = [asyncio.create_task(run_slot(slot)) for slot in range(len(is_done))]
    # Do not let the first failed trajectory return control while other Ray
    # requests or env mutations are still live.  Drain every admitted slot,
    # then fail the whole iteration before success/UED/advantage/checkpoint
    # processing.  There is deliberately no stochastic generation retry.
    await _gather_drained(tasks)


def run_bounded_async_vanilla_loop(
    *,
    collector: Any,
    gen_batch: Any,
    async_manager: Any,
    envs: Any,
    use_multiturn_transcript: Callable[[], bool],
    object_array: Callable[[Iterable[Any]], np.ndarray],
    previous_user_content: Callable[[str], Any],
    truncate_action: Callable[[str], str],
) -> tuple[
    List[List[Dict[str, Any]]],
    np.ndarray,
    np.ndarray,
    Dict[str, np.ndarray],
    np.ndarray,
    np.ndarray,
]:
    """Run the async equivalent of pinned ``vanilla_multi_turn_loop``."""
    if not hasattr(envs, "step_subset"):
        raise RuntimeError(
            "async rollout requires AppGenEnvironmentManager.step_subset; refusing dense step fallback"
        )
    servers = list(getattr(async_manager, "async_llm_servers", []) or [])
    expected_servers = _positive_env_int("APPGEN_ASYNC_EXPECTED_SERVERS", 4)
    if len(servers) != expected_servers:
        raise RuntimeError(
            f"async server count mismatch: expected={expected_servers} actual={len(servers)}"
        )

    batch_size = len(gen_batch.batch)
    max_trajectories = _positive_env_int("APPGEN_ASYNC_MAX_TRAJECTORIES", 256)
    max_total = _positive_env_int("APPGEN_ASYNC_MAX_INFLIGHT", 256)
    per_server = _positive_env_int("APPGEN_ASYNC_PER_SERVER", 64)
    if batch_size > max_trajectories:
        raise RuntimeError(
            f"async rollout rows={batch_size} exceed audited cap={max_trajectories}"
        )
    # The router is a semaphore, so a batch may be larger than max_total and
    # execute in bounded waves. This is required for memory-safe held-out
    # validation (e.g. 193 rows with a 128-request host-memory cap).
    request_timeout_s = float(os.environ.get("APPGEN_ASYNC_REQUEST_TIMEOUT_S", "0"))
    if request_timeout_s < 0:
        raise ValueError(
            f"APPGEN_ASYNC_REQUEST_TIMEOUT_S must be nonnegative, got {request_timeout_s}"
        )
    if request_timeout_s != 0:
        raise RuntimeError(
            "APPGEN_ASYNC_REQUEST_TIMEOUT_S must remain 0: cancelling a local "
            "Ray ObjectRef does not prove the remote vLLM request is quiescent"
        )

    env_kwargs = gen_batch.non_tensor_batch.pop("env_kwargs", None)
    initial_obs, _reset_infos = envs.reset(kwargs=env_kwargs)
    obs_rows = (
        len(initial_obs["text"])
        if initial_obs.get("text") is not None
        else len(initial_obs["image"])
    )
    if obs_rows != batch_size:
        raise RuntimeError(
            f"gen_batch rows={batch_size} do not match reset observations={obs_rows}"
        )

    metadata = _metadata_arrays(env_kwargs, batch_size)
    group_size = int(collector.config.env.rollout.n)
    uid_batch = _uid_groups(batch_size, group_size)
    traj_uid = np.asarray(
        [str(uuid.uuid4()) for _ in range(batch_size)], dtype=object
    )
    is_done = np.zeros(batch_size, dtype=bool)
    total_batch_list: List[List[Dict[str, Any]]] = [
        [] for _ in range(batch_size)
    ]
    total_infos: List[List[Dict[str, Any]]] = [[] for _ in range(batch_size)]
    episode_lengths = np.zeros(batch_size, dtype=np.float32)
    episode_rewards = np.zeros(batch_size, dtype=np.float32)
    tool_callings = np.zeros(batch_size, dtype=np.float32)

    router = BoundedAsyncRouter(
        servers,
        max_total=max_total,
        per_server=per_server,
        request_timeout_s=request_timeout_s,
    )
    wall_started = time.monotonic()
    asyncio.run(
        _run_trajectories(
            collector=collector,
            gen_batch=gen_batch,
            envs=envs,
            initial_obs=initial_obs,
            router=router,
            uid_batch=uid_batch,
            traj_uid=traj_uid,
            metadata=metadata,
            total_batch_list=total_batch_list,
            total_infos=total_infos,
            episode_rewards=episode_rewards,
            episode_lengths=episode_lengths,
            tool_callings=tool_callings,
            is_done=is_done,
            use_multiturn_transcript=bool(use_multiturn_transcript()),
            object_array=object_array,
            previous_user_content=previous_user_content,
            truncate_action=truncate_action,
        )
    )
    wall_seconds = time.monotonic() - wall_started

    max_observed_turns = int(episode_lengths.max()) if batch_size else 0
    dense_rows = batch_size * max_observed_turns
    active_rows = int(episode_lengths.sum())
    skipped_rows = max(0, dense_rows - active_rows)
    skipped_fraction = (
        float(skipped_rows) / float(dense_rows) if dense_rows else 0.0
    )
    stats = router.stats()
    print(
        f"[{ASYNC_ROLLOUT_CONTRACT}] rows={batch_size} requests={stats.requests} "
        f"servers={len(servers)} peak_total={stats.peak_total}/{max_total} "
        f"peak_per_server={stats.peak_per_server} per_server_cap={per_server} "
        f"wall_s={wall_seconds:.3f} request_s_sum={stats.request_seconds:.3f}"
    )
    print(
        "[patch_verl_agent] active-only rollout rows: "
        f"{active_rows}/{dense_rows} "
        f"(skipped={skipped_rows}, frac={skipped_fraction:.3f})"
    )
    collector._appgen_last_async_metrics = {
        "async_rollout/requests": float(stats.requests),
        "async_rollout/peak_inflight": float(stats.peak_total),
        "async_rollout/wall_s": float(wall_seconds),
        "async_rollout/request_s_sum": float(stats.request_seconds),
        "async_rollout/active_rows": float(active_rows),
        "async_rollout/dense_rows": float(dense_rows),
        "async_rollout/skipped_row_frac": float(skipped_fraction),
    }
    for server_index, peak in enumerate(stats.peak_per_server):
        collector._appgen_last_async_metrics[
            f"async_rollout/server_{server_index}_peak"
        ] = float(peak)

    if np.logical_not(is_done).any() and hasattr(envs, "finalize_truncated"):
        from verl_integration.mobilegui.truncation import apply_external_truncation

        is_done = apply_external_truncation(
            envs=envs,
            is_done=is_done,
            total_batch_list=total_batch_list,
            total_infos=total_infos,
            episode_rewards=episode_rewards,
        )

    success = envs.success_evaluator(
        total_infos=total_infos,
        total_batch_list=total_batch_list,
        episode_rewards=episode_rewards,
        episode_lengths=episode_lengths,
    )
    return (
        total_batch_list,
        episode_rewards,
        episode_lengths,
        success,
        traj_uid,
        tool_callings,
    )
