# Copyright 2025 appgen / UED-GRPO integration.
#
# AppGen (mobilegui) EnvironmentManager for verl-agent.
#
# SIGNATURE + CONTRACT MIRROR (read & confirmed before writing):
#   base manager —
#     /private/tmp/verl-agent-src/agent_system/environments/base.py
#       class EnvironmentManagerBase.__init__(self, envs, projection_f, config)  :34
#       reset(self, kwargs) -> ({text, image, anchor}, infos)                    :48
#         base IGNORES kwargs and returns text=None — WE override to forward.
#       step(self, text_actions) :63 does
#         actions, valids = self.projection_f(text_actions)                      :82
#         next_obs, rewards, dones, infos = self.envs.step(actions)             :83
#         info['is_action_valid'] = to_numpy(valids[i])                          :91-92
#         rewards/dones via to_numpy(...)                                        :94-95
#       _process_batch :135 reads float(info['won'])                            :140
#       to_numpy(data) helper                                                    :23
#   kwargs-forwarding manager we copy —
#     /private/tmp/verl-agent-src/agent_system/environments/env_manager.py
#       class SearchEnvironmentManager.reset(self, kwargs):
#         obs, infos = self.envs.reset(kwargs=kwargs)                            :53-54
#         observations = {"text": build_text_obs(obs,...), "image": ...,
#                         "anchor": obs.copy()}                                  :59-63
#       SearchEnvironmentManager.step mirrors base.step but rebuilds text       :67-87
#       SearchEnvironmentManager._process_batch reads info['won']               :119-130
#   multimodal rollout consumer (what text/image must look like) —
#     /private/tmp/verl-agent-src/agent_system/multi_turn_rollout/rollout_loop.py
#       obs_text = obs['text'][item]; obs_image = obs['image'][item]            :67-72
#       is_multi_modal = obs_image is not None                                   :73
#       raw_prompt = prompt.replace('<image>',
#                      '<|vision_start|><|image_pad|><|vision_end|>')            :109
#       row_dict['multi_modal_data'] = {'image': [process_image(obs_image)]}     :110
#     process_image(image) — /private/tmp/verl-agent-src/agent_system/multi_turn_rollout/utils.py:61
#       calls image.max() / image.dtype / Image.fromarray(image)  -> REQUIRES a
#       numpy uint8 HWC array (NOT a PIL Image, NOT a file path).
#   worker we drive —
#     verl_integration/mobilegui/envs.py
#       build_appgen_envs(...) -> AppGenMultiProcessEnv with
#         reset(kwargs: List[Dict]) -> (obs_list, info_list)
#         step(actions: List[str]) -> (obs_list, reward_list, done_list, info_list)
#       each obs is AppGenEnv._make_obs() (src/environment.py:1004) ==
#         {page_id, target_page, image(FILE PATH str), instruction(SFT inline
#          History string), transitions, turn, done}
#       _sync_step sets info['won'] = bool(done and reward >= 1.0)
#         (mirror of search/envs.py:96).
#
# OUR AppGenEnv obs schema (confirmed) —
#   src/environment.py
#     _make_obs :1004 returns image as a FILE PATH string (:1020/1026) and
#     instruction (:1011-1018) = "Goal: <task> History: step1: ...; ..." which
#     is the EXACT SFT single-turn inline-history string (byte-parity with SFT
#     is the train==eval anchor — see src/history_format.py). So build_text_obs
#     just prepends the literal "<image> " token (rollout_loop.py:109 swaps it
#     for the Qwen-VL vision tokens) and reuses obs['instruction'] verbatim.
#
# WHY one image per prompt: rollout_loop wraps a SINGLE image
# ([process_image(obs_image)], rollout_loop.py:110); our per-step bounded
# single-turn row carries exactly one screenshot (train input == AndroidWorld
# single-turn eval input), so we emit one np-array per env and never stack a
# history of frames.

import os
from typing import Any, Dict, List, Tuple

import numpy as np

from agent_system.environments.base import EnvironmentManagerBase, to_numpy
from src.environment import (
    format_user_prompt_with_image,
    normalize_prompt_profile,
)
from src.mobile_transcript import (
    MULTI_TURN,
    normalize_transcript_format,
    strip_inline_history,
)


_ALIGNED_SIZE = (1092, 2408)  # 28-aligned (patch_size 14 × merge_size 2)


def _load_image(image_path: Any) -> np.ndarray:
    """Load an AppGen page-image FILE PATH into a uint8 HWC RGB numpy array.

    AppGenEnv._make_obs returns ``obs['image']`` as a file path string
    (src/environment.py:1020/1026). verl's process_image
    (multi_turn_rollout/utils.py:61) expects a numpy array (it calls
    ``image.max()`` / ``image.dtype`` / ``Image.fromarray``), so we materialize
    the PNG here. A missing/empty path yields a small black frame rather than
    crashing the whole rollout batch (one bad env must not abort the group).

    All images are resized to _ALIGNED_SIZE (W×H multiples of 28) so that
    vLLM and HF transformers skip smart_resize and compute identical image
    token counts — prevents the off-by-one ValueError in compute_log_prob.
    """
    from PIL import Image

    w, h = _ALIGNED_SIZE

    if isinstance(image_path, np.ndarray):
        arr = image_path
        if arr.dtype != np.uint8:
            arr = arr.astype(np.uint8)
        img = Image.fromarray(arr)
        if img.size != (w, h):
            img = img.resize((w, h), Image.LANCZOS)
        return np.asarray(img, dtype=np.uint8)

    if isinstance(image_path, str) and image_path:
        try:
            img = Image.open(image_path).convert("RGB")
            if img.size != (w, h):
                img = img.resize((w, h), Image.LANCZOS)
            return np.asarray(img, dtype=np.uint8)
        except Exception:
            pass

    return np.zeros((h, w, 3), dtype=np.uint8)


class AppGenEnvironmentManager(EnvironmentManagerBase):
    """EnvironmentManager for the AppGen mobile-GUI env (Qwen2.5-VL agent).

    Multi-modal manager that forwards per-row ``env_kwargs`` levels to the
    persistent worker (PLR/ACCEL: each dataset row == one env_kwargs level ==
    one uid-group of rollout.n trajectories), builds the configured text
    observation (legacy inline History or multi-turn no-inline-History), and
    surfaces ``info['won']`` for GiGPO/GRPO success.

    Mirrors:
      * base.py:34          __init__(self, envs, projection_f, config)
      * env_manager.py:53-54 SearchEnvironmentManager.reset forwards kwargs
      * base.py:82-95        step (projection_f + envs.step + to_numpy + valids)
      * base.py:135-142      _process_batch reads info['won']
    """

    def __init__(self, envs, projection_f, config):
        # NOTE: this attribute does NOT switch on the multimodal path. The
        # rollout derives multimodality PER ITEM from the obs image
        # (is_multi_modal = obs_image is not None, rollout_loop.py:73), and we
        # always emit one frame per env via _build_image_obs, so every row takes
        # the multimodal branch regardless of this flag. We keep it set True only
        # as a self-documenting marker (and for any external code that probes it).
        self.is_multi_modal = True
        env_cfg = getattr(config, "env", None)
        fmt = None
        if env_cfg is not None:
            try:
                fmt = env_cfg.get("transcript_format", None)
            except Exception:
                fmt = getattr(env_cfg, "transcript_format", None)
        self.transcript_format = normalize_transcript_format(
            fmt
            or os.environ.get("APPGEN_TRANSCRIPT_FORMAT")
            or os.environ.get("MT_RL_TRANSCRIPT_FORMAT")
            or "inline_history"
        )
        profile = None
        if env_cfg is not None:
            try:
                profile = env_cfg.get("prompt_profile", None)
            except Exception:
                profile = getattr(env_cfg, "prompt_profile", None)
        self.prompt_profile = normalize_prompt_profile(
            profile or os.environ.get("APPGEN_PROMPT_PROFILE")
        )
        super().__init__(envs, projection_f, config)

    # ── reset ─────────────────────────────────────────────────────────
    def reset(self, kwargs) -> Tuple[Dict[str, Any], List[Dict]]:
        """Forward per-env level kwargs to the worker and build the obs dict.

        ``kwargs`` is a List[Dict] of per-row env_kwargs level specs
        (env_id, ui_structure_path, start_page, target_page, target_state,
        task_description, mode, score_only). We forward it verbatim exactly
        like SearchEnvironmentManager.reset (env_manager.py:53-54); the worker
        consumes each dict to load that env's level and returns one
        AppGenEnv._make_obs() dict per env.
        """
        obs_list, infos = self.envs.reset(kwargs=kwargs)

        # Keep the raw per-env obs dicts so step() can also reuse them; not
        # strictly required (worker is stateful) but cheap and explicit.
        self._last_obs = obs_list

        observations = {
            "text": self.build_text_obs(obs_list),
            "image": self._build_image_obs(obs_list),
            "anchor": self._build_anchor(obs_list),
        }
        return observations, infos

    # ── step ──────────────────────────────────────────────────────────
    def step(self, text_actions: List[str]):
        """Override base.step to ALSO build text/image/anchor and guarantee
        info['won'].

        Body mirrors base.py:82-95 (projection_f -> envs.step -> is_action_valid
        -> to_numpy) and SearchEnvironmentManager.step (env_manager.py:67-87),
        but the worker returns obs DICTS (not strings), so we route them through
        the same observation builders as reset.
        """
        actions, valids = self.projection_f(text_actions)
        obs_list, rewards, dones, infos = self.envs.step(actions)

        self._last_obs = obs_list

        next_observations = {
            "text": self.build_text_obs(obs_list),
            "image": self._build_image_obs(obs_list),
            "anchor": self._build_anchor(obs_list),
        }

        # is_action_valid (base.py:91-92) + guarantee info['won'] (base.py:140
        # / _process_batch reads float(info['won'])). The worker already sets
        # 'won' (mirror of search/envs.py:96); we backstop from 'success'/done
        # so success accounting never KeyErrors even on a degenerate worker.
        for i, info in enumerate(infos):
            valid_i = to_numpy(valids[i])
            info["is_action_valid"] = valid_i
            info["tool_calling"] = float(bool(valid_i))
            if "won" not in info:
                done_i = bool(dones[i]) if i < len(dones) else False
                rew_i = float(rewards[i]) if i < len(rewards) else 0.0
                info["won"] = bool(info.get("success", done_i and rew_i >= 1.0))

        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        return next_observations, rewards, dones, infos

    def step_subset(self, indices: List[int], text_actions: List[str]):
        """Project and advance arbitrary persistent slots for async rollout.

        Returned observations are ordered like ``indices`` (not full-batch),
        while every underlying AppGenEnv keeps its original slot identity.
        This is intentionally a separate API so the audited synchronous
        ``step`` path remains byte-for-byte unchanged.
        """
        if len(indices) != len(text_actions):
            raise ValueError(
                "step_subset requires one text action per slot: "
                f"indices={len(indices)} actions={len(text_actions)}"
            )

        actions, valids = self.projection_f(text_actions)
        obs_list, rewards, dones, infos = self.envs.step_subset(indices, actions)

        # Preserve the full reset-time cache for any diagnostics that inspect
        # it, but update only the slots that actually advanced.
        if not hasattr(self, "_last_obs"):
            self._last_obs = [None] * int(getattr(self.envs, "batch_size", 0))
        for slot, obs in zip(indices, obs_list):
            slot = int(slot)
            if slot >= len(self._last_obs):
                raise IndexError(
                    f"step_subset slot={slot} exceeds cached observations="
                    f"{len(self._last_obs)}"
                )
            self._last_obs[slot] = obs

        next_observations = {
            "text": self.build_text_obs(obs_list),
            "image": self._build_image_obs(obs_list),
            "anchor": self._build_anchor(obs_list),
        }

        for i, info in enumerate(infos):
            valid_i = to_numpy(valids[i])
            info["is_action_valid"] = valid_i
            info["tool_calling"] = float(bool(valid_i))
            if "won" not in info:
                done_i = bool(dones[i]) if i < len(dones) else False
                rew_i = float(rewards[i]) if i < len(rewards) else 0.0
                info["won"] = bool(info.get("success", done_i and rew_i >= 1.0))

        return next_observations, to_numpy(rewards), to_numpy(dones), infos

    def finalize_truncated(self, active_masks):
        """Finalize trajectories cut off by verl's outer ``max_steps``.

        This is deliberately separate from :meth:`step`: truncation is not a
        model action and must not create an extra policy row.  The rollout loop
        adds each returned delta correction to the existing final active row.
        """
        corrections, finalized, infos = self.envs.finalize_truncated(active_masks)
        return (
            to_numpy(corrections),
            to_numpy(finalized),
            infos,
        )

    # ── observation builders ──────────────────────────────────────────
    def build_text_obs(self, obs_list: List[Dict[str, Any]]) -> List[str]:
        """Build the per-env text prompt.

        The default SFT profile remains ``"<image> " + instruction``. The
        opt-in ``androidworld_legacy`` profile emits the exact legacy user text
        first and puts the literal ``<image>`` token last. rollout_loop replaces
        that token with Qwen-VL vision tokens. In ``multi_turn`` mode we strip
        SFT inline History because the rollout patch supplies real chat turns.
        """
        out: List[str] = []
        for obs in obs_list:
            instruction = obs.get("instruction", "") if isinstance(obs, dict) else ""
            if self.transcript_format == MULTI_TURN:
                instruction = strip_inline_history(instruction)
            profile = getattr(self, "prompt_profile", None)
            if not profile:
                profile = normalize_prompt_profile()
            out.append(format_user_prompt_with_image(instruction, profile))
        return out

    def _build_image_obs(self, obs_list: List[Dict[str, Any]]) -> np.ndarray:
        """Stack one uint8 HWC RGB frame per env (one image per prompt).

        Each obs['image'] is a file path (src/environment.py:1020/1026); we load
        it to a numpy array for process_image (rollout_loop.py:110). Returned as
        an object array so per-env frames of differing H/W don't force a ragged
        np.stack — rollout_loop indexes obs['image'][item] (rollout_loop.py:71)
        and feeds each through process_image individually.
        """
        images = [
            _load_image(obs.get("image") if isinstance(obs, dict) else None)
            for obs in obs_list
        ]
        # Use object dtype so envs with different canvas sizes coexist; the
        # rollout consumes one element at a time, so a homogeneous stack is not
        # required (and would crash on heterogeneous shapes).
        arr = np.empty(len(images), dtype=object)
        for i, im in enumerate(images):
            arr[i] = im
        return arr

    def _build_anchor(self, obs_list: List[Dict[str, Any]]) -> List[str]:
        """Per-env anchor = history-free simulator state fingerprint.

        The anchor is the history-free state identity used to group
        step-equivalent states for GiGPO (base.py:58 'anchor observation
        without any histories'). Stateful AppGen screens can share a page_id
        while differing in toggle/counter/input state, so AppGenEnv emits a
        deterministic fingerprint over page_id, app state, typed text, and
        focused input. Fall back to page_id for padded/legacy observations.
        """
        anchors = []
        for obs in obs_list:
            if not isinstance(obs, dict):
                anchors.append("")
                continue
            fingerprint = obs.get("state_fingerprint")
            anchors.append(
                str(fingerprint)
                if fingerprint not in (None, "")
                else str(obs.get("page_id", ""))
            )
        return anchors

    # ── success ───────────────────────────────────────────────────────
    # _process_batch is inherited from EnvironmentManagerBase (base.py:135-142):
    # it reads float(info['won']) of the last active step, which step() above
    # guarantees is present. No override needed.
