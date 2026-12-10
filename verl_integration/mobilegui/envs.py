# Copyright 2025 appgen / UED-GRPO integration.
#
# Mobile-GUI (AppGen) worker-env for verl-agent, mirroring the search env
# thread-pool worker exactly:
#   /private/tmp/verl-agent-src/agent_system/environments/env_package/search/envs.py
#     - class SearchMultiProcessEnv(seed, env_num, group_n, is_train, env_config) :26-73
#     - batch_size = env_num * group_n :47; self.envs built ONCE in __init__ :63-67
#       (persistence: reset/step reuse them across rounds)
#     - ThreadPoolExecutor + asyncio loop :69-73
#     - _sync_reset(env, kwargs) :75-84 / _sync_step(env, action) :86-97
#       (info["won"] = bool(done and reward >= 1.0) :96)
#     - reset(kwargs: List[Dict]) pads to batch_size :99-124
#     - step(actions: List[str]) -> (obs, reward, done, info) :126-147
#     - build_search_envs(...) factory :162-175
#
# Our AppGenEnv (the per-env "level") - src/environment.py:
#     - @dataclass class AppGenEnv (max_turns field :289) :277-278
#     - load(ui_structure_path) :330  (reads ui_structure.json, builds nav graph)
#     - reset(start_page, target_page, initial_state=None, target_state=None,
#             task_description="") -> obs_dict :495-527
#     - step(response, coord_space="normalized") -> (obs, reward, done, info) :529-744
#       (env PARSES the action text itself via parse_action :543; coord scaling
#        for "normalized" :544-552 — for the mobile_use ABS model pass
#        coord_space="absolute" so no scaling; success only on a `complete`
#        action -> info["success"] :570/573; auto-done at _turn >= max_turns
#        with info["truncated"] :737-739)
#     - _make_obs() returns {page_id, target_page, image (FILE PATH str :1026),
#       instruction (SFT inline-history "Goal: ... History: ..." :1013/1018),
#       transitions, turn, done} :1004-1031
#     - get_shortest_path(start, end) :748 (optimal path length for the turn budget)
#
# Task source - eval/eval_appgen.py:
#     - tasks live in ui_structure.json under "tasks"; load_tasks :109-127 derives
#       start_page = path[0], target_page = path[-1], description, path_length.
#     - eval drives env.reset(start_page, target_page, task_description=desc) :198
#       and env.step(response, coord_space=coord_space) :251 with coord_space
#       defaulting to "absolute" (mobile_use ABS) :172.
#   Here the per-row env_kwargs already carries the chosen task fields
#   (start_page/target_page/target_state/task_description) — selected upstream by
#   the UED teacher / materialize_proposals — so the worker uses them directly
#   instead of re-reading "tasks".
#
# Per-task turn budget convention - src/swift_plugin_mobile.py:524-534:
#     global_max_turns = int(os.environ.get("MT_RL_MAX_TURNS", "12"))
#     turn_slack       = int(os.environ.get("MT_RL_TURN_SLACK", "10"))
#     max_turns = (path_length + turn_slack) if path_length else global_max_turns
#   so short tasks self-done early and long tasks get recovery slack. We compute
#   path_length from env.get_shortest_path(start, target) after load.

import asyncio
import concurrent.futures
import os
import threading
from pathlib import Path
from typing import Dict, List

import gym
from omegaconf import DictConfig

from src.environment import AppGenEnv
# Dense reward (v3 --dense-reward): REUSE v3's exact trajectory scorer
# _replay_and_score_steps_mobile (src/swift_plugin_mobile.py:1467) rather than a
# re-implemented per-step loop. The default ``terminal`` emission keeps v3's
# lump-at-done behavior byte-for-byte: (1) the v3 scorer contains a launcher-prefix
# FAST-FORWARD (reach the target app_root by ANY route credits the skipped launcher
# steps — the project_launcher_env_gate_fix correction); a naive per-step
# `from==gt.from & to==gt.to` check would zero-credit any off-GT route to app_root
# and reintroduce that bug. (2) Under GiGPO step_advantage_w=0 the per-step rewards
# are SUMMED into the trajectory return before the group advantage, so emitted
# deltas and lump-at-done are gradient-identical. The optional ``delta`` emission
# therefore scores every full trajectory prefix through this same authoritative
# replay scorer and emits successive cumulative-score differences; it never
# reimplements the transition logic. Import-safe in the verl image
# (swift_plugin_mobile's module-level imports are json/os/re/copy/pathlib/typing +
# .swift_plugin [no ms-swift/torch at module level, verified] + .history_format;
# the ms-swift MultiTurnScheduler import is lazy).
from src.swift_plugin_mobile import _replay_and_score_steps_mobile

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


# NOTE: image loading lives in the MANAGER, not here. The worker returns each
# AppGenEnv._make_obs() dict verbatim (image as a FILE PATH string,
# src/environment.py:1020/1026); AppGenEnvironmentManager._build_image_obs /
# _load_image (env_manager.py:69/199) materializes the PNG into a uint8 HWC
# array for process_image. So this worker needs no numpy/PIL image helpers.


_VTRAJ_DEBUG_COUNT = 0


def _maybe_log_vtraj(info: dict) -> None:
    """Gated rollout transition trace for reward/debug checks."""
    global _VTRAJ_DEBUG_COUNT
    if os.environ.get("APPGEN_VTRAJ_DEBUG", "0") != "1":
        return
    try:
        limit = int(os.environ.get("APPGEN_VTRAJ_LIMIT", "2000"))
    except ValueError:
        limit = 2000
    if limit >= 0 and _VTRAJ_DEBUG_COUNT >= limit:
        return
    _VTRAJ_DEBUG_COUNT += 1

    action = info.get("action") or {}
    a_type = action.get("type", "invalid")
    if "x" in action and "y" in action:
        coord = f"({action.get('x')},{action.get('y')})"
    elif "x1" in action and "y1" in action:
        coord = f"({action.get('x1')},{action.get('y1')})"
    else:
        coord = "(None,None)"
    prev_page = info.get("prev_page")
    new_page = info.get("navigated_to")
    if new_page is None:
        new_page = prev_page
    hit = bool(info.get("success")) or (
        info.get("navigated_to") is not None and not bool(info.get("invalid"))
    )
    print(
        f"[VTRAJ] t={a_type} c={coord} prev={prev_page} "
        f"new={new_page} hit={hit}",
        flush=True,
    )


class AppGenMultiProcessEnv(gym.Env):
    """Thread-pool worker holding ``batch_size = env_num * group_n`` AppGenEnv
    slots that PERSIST across rounds (mirrors SearchMultiProcessEnv).

    The per-env LEVEL (which generated app) is supplied per round through the
    ``ui_structure_path`` field of each reset kwarg, so a slot reloads its app
    only when that path changes — new UED levels enter via next-round kwargs
    without restarting the worker.

    - env_num  : number of groups (logical sharding; kept for external compat)
    - group_n  : environments per group
    - batch_size = env_num * group_n
    """

    def __init__(
        self,
        seed: int = 0,
        env_num: int = 1,
        group_n: int = 1,
        is_train: bool = True,
        env_config: DictConfig | None = None,
    ) -> None:
        super().__init__()

        self.env_num = env_num
        self.group_n = group_n
        self.batch_size = env_num * group_n
        self.is_train = is_train
        self.env_config = env_config

        # Coordinate convention the trained model emits. The mobile_use ABS model
        # emits raw device pixels -> coord_space="absolute" (no scaling). Match
        # eval_appgen's default (eval/eval_appgen.py:172).
        self.coord_space = "absolute"
        if env_config is not None and "coord_space" in env_config:
            self.coord_space = env_config.coord_space
        self.coord_space = str(self.coord_space).strip().lower()
        if self.coord_space not in {"pixel", "normalized", "absolute"}:
            raise ValueError(
                "env.coord_space must be pixel/normalized/absolute, "
                f"got {self.coord_space!r}"
            )

        # Per-task turn budget (swift_plugin_mobile.py:524-525). env_config may
        # override; otherwise fall back to the same env vars the SFT/MT plugin
        # reads so train and eval share one convention.
        def _cfg_int(key: str, env_key: str, default: int) -> int:
            if env_config is not None and key in env_config:
                return int(env_config[key])
            return int(os.environ.get(env_key, str(default)))

        def _cfg_bool(key: str, default: bool) -> bool:
            if env_config is None or key not in env_config:
                return default
            value = env_config[key]
            if isinstance(value, bool):
                return value
            if isinstance(value, str):
                return value.strip().lower() in {"1", "true", "yes", "on"}
            return bool(value)

        self.global_max_turns = _cfg_int("max_turns", "MT_RL_MAX_TURNS", 12)
        self.turn_slack = _cfg_int("turn_slack", "MT_RL_TURN_SLACK", 10)

        # Dense reward (v3 --dense-reward / AppGenA2BMobileDense): when on, the
        # per-step env reward defaults to ONE trajectory-level dense scalar
        # emitted at episode end (0 on intermediate steps); GiGPO step_w=0 sums
        # the episode reward and broadcasts it, so episode_reward == the dense
        # scalar == v3's reward. When off, the env's terminal {0,1} is used.
        self.dense_reward = _cfg_bool("dense_reward", False)

        # ``terminal`` is the legacy/default emission contract. ``delta`` emits
        # changes in the exact same cumulative trajectory score after every
        # action, allowing step-level credit while preserving the episode return.
        self.dense_reward_emission = "terminal"
        if env_config is not None and "dense_reward_emission" in env_config:
            self.dense_reward_emission = str(
                env_config["dense_reward_emission"]
            ).strip().lower()
        if self.dense_reward_emission not in {"terminal", "delta"}:
            raise ValueError(
                "env.dense_reward_emission must be terminal/delta, "
                f"got {self.dense_reward_emission!r}"
            )

        # One AppGenEnv per slot, built ONCE here (the persistence). Its app is
        # (re)loaded lazily in _sync_reset from each round's ui_structure_path.
        self.envs: List[AppGenEnv] = [AppGenEnv() for _ in range(self.batch_size)]
        # Track the app currently loaded in each slot so we only reload on change.
        self._loaded_path: List[str | None] = [None] * self.batch_size
        # Per-slot dense-reward state: {env_dir, start_page, gt_transitions,
        # actions[]} accumulated across the episode and scored according to the
        # selected emission mode.
        self._dense: List[dict] = [{} for _ in range(self.batch_size)]
        # Previous authoritative cumulative dense score for delta emission.
        # Reset independently per slot on every episode (including dummy slots).
        self._dense_previous_score: List[float] = [0.0] * self.batch_size

        max_workers = min(self.batch_size, 256)
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
        self._subset_lock = threading.Lock()
        self._subset_inflight: set[int] = set()

        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)

    @staticmethod
    def _primary_app_id(env: AppGenEnv) -> str:
        ui = getattr(env, "_ui", {}) or {}
        app = ui.get("app") or {}
        return str(app.get("app_id") or app.get("application_id") or "").strip()

    @staticmethod
    def _page_application_id(env: AppGenEnv, page_id: str) -> str:
        pages = getattr(env, "_pages", {}) or {}
        pdata = pages.get(page_id) or {}
        return str(pdata.get("application_id") or "").strip()

    def _step_components(
        self,
        env: AppGenEnv,
        info: dict,
        *,
        dense_components: dict | None = None,
    ) -> dict[str, float]:
        current_page = str(getattr(env, "_current_page", "") or "")
        target_page = str(getattr(env, "_target_page", "") or "")
        action = info.get("action") or {}
        action_type = str(action.get("type") or "")
        primary_app = self._primary_app_id(env)
        page_app = self._page_application_id(env, current_page)
        app_entry = bool(primary_app and page_app == primary_app)
        page_match = bool(current_page and current_page == target_page)
        target_state = getattr(env, "_target_state", {}) or {}
        state_match = bool(env._state_matches(target_state))
        # ``target_reach`` is the full live simulator predicate, not page
        # equality.  This prevents same-page state tasks (toggle/cart/login)
        # from receiving target credit before the required state transition.
        target_reach = bool(page_match and state_match)
        start_page = str(
            getattr(env, "_appgen_task_start_page", "") or ""
        )
        stateful_same_page = bool(
            target_state and start_page and start_page == target_page
        )
        complete = action_type == "complete"
        complete_correct = bool(info.get("success", False))
        comps = {
            "app_entry": float(app_entry),
            "target_reach": float(target_reach),
            "complete": float(complete),
            "complete_correct": float(complete_correct),
            "wrong_complete": float(complete and not complete_correct),
            "target_reached_no_complete": float(target_reach and not complete_correct),
            "final_page_match": float(page_match),
            "stateful_same_page": float(stateful_same_page),
            "route_progress": 0.0,
            "progress_potential": 0.0,
            "process": 0.0,
            "outcome": float(complete_correct),
            "terminate": float(complete),
            "verified_progress": 0.0,
            "n_steps": 0.0,
        }
        if dense_components:
            for key in _COMPONENT_KEYS:
                if key in dense_components:
                    try:
                        comps[key] = float(dense_components[key])
                    except Exception:
                        pass
        # Never let the lightweight replay scorer overwrite the live
        # simulator's verified terminal state.  This matters for target_state
        # tasks whose success is stricter than final-page equality.
        comps["complete_correct"] = float(complete_correct)
        comps["outcome"] = float(complete_correct)
        comps["wrong_complete"] = float(complete and not complete_correct)
        comps["target_reach"] = float(target_reach)
        comps["final_page_match"] = float(page_match)
        comps["stateful_same_page"] = float(stateful_same_page)
        comps["target_reached_no_complete"] = float(
            target_reach and not complete_correct
        )
        return comps

    def _record_termination(self, *, via_complete: bool) -> None:
        """Update rolling complete-call telemetry for every terminal episode."""
        self._term_n = getattr(self, "_term_n", 0) + 1
        self._term_k = getattr(self, "_term_k", 0) + (1 if via_complete else 0)
        if self._term_n >= 64:
            print(
                f"[terminate-rate] {self._term_k}/{self._term_n} episodes "
                f"ended via complete ({self._term_k / self._term_n:.1%} rolling)"
            )
            self._term_n = 0
            self._term_k = 0

    # ── per-slot reset / step (run inside the thread pool) ───────────────

    def _budget_for(self, env: AppGenEnv, start_page: str, target_page: str,
                    gt_edges: int = 0) -> int:
        """max_turns = max(shortest_path_edges, gt_edges) + turn_slack; falls
        back to global_max_turns when no path is found (swift_plugin_mobile
        per-task budget convention).

        The graph shortest path is on average shorter than the demonstrated
        GT route (measured: SP < GT for 77% of pool tasks, mean gap 1.24
        edges, max 16), so budgeting on SP alone silently under-allocates
        slack for a demo-imitating policy — 1.8% of pool tasks were outright
        infeasible along their GT route and 3.7% had <=2 spare turns. Taking
        max(SP, GT) restores the intended `turn_slack` for BOTH routes
        without loosening anything else."""
        path = None
        try:
            path = env.get_shortest_path(start_page, target_page)
        except Exception:
            path = None
        if not path or len(path) < 2:
            return max(self.global_max_turns,
                       gt_edges + self.turn_slack if gt_edges else 0)
        # EDGE count (transitions), matching v3 swift_dataset_mobile.path_length =
        # len(path_pids) - 1 -> max_turns = num_edges + turn_slack (NOT nodes+slack).
        path_length = len(path) - 1
        return max(path_length, gt_edges) + self.turn_slack

    def _blank_obs(self) -> Dict:
        """An inert _make_obs-shaped dict for padded/dummy/done slots so the
        manager's build_text_obs/_build_image_obs/_build_anchor (which index
        obs['instruction']/obs['image']/obs['page_id']) never KeyError."""
        return {
            "page_id": "",
            "target_page": "",
            "image": "",
            "instruction": "",
            "transitions": [],
            "turn": 0,
            "done": True,
        }

    def _sync_reset(self, slot: int, kwargs: Dict):
        env = self.envs[slot]
        ui_path = kwargs.get("ui_structure_path", "") or ""

        # Pad/dummy slot (no level) — return an inert obs dict and info.
        if not ui_path:
            self._loaded_path[slot] = None
            self._dense[slot] = {}
            self._dense_previous_score[slot] = 0.0
            info = {
                "env_id": kwargs.get("env_id"),
                "task_id": kwargs.get("task_id"),
                "score_only": bool(kwargs.get("score_only", False)),
                "ued_pad": bool(kwargs.get("ued_pad", False)),
                "won": False,
            }
            return self._blank_obs(), info

        # Reload the app only when this slot's level changed (persistence).
        if self._loaded_path[slot] != ui_path:
            env.load(ui_path)
            self._loaded_path[slot] = ui_path

        start_page = kwargs.get("start_page", "")
        target_page = kwargs.get("target_page", "")
        target_state = kwargs.get("target_state") or None
        task_description = kwargs.get("task_description", "") or ""
        # Keep immutable episode identity beside the persistent env.  AppGenEnv
        # historically stores only the current and target pages; the start page
        # is needed to suppress page-distance credit on same-page state tasks.
        env._appgen_task_start_page = str(start_page or "")

        # Per-task turn budget for this (start, target) pair. The GT edge
        # count rides in on the env_kwargs row ("transitions" = the task's
        # demonstrated route) so the budget covers the demo route too.
        gt_edges = len(kwargs.get("transitions") or [])
        env.max_turns = self._budget_for(env, start_page, target_page,
                                         gt_edges=gt_edges)

        # AppGenEnv._make_obs() dict: {page_id, target_page, image (FILE PATH),
        # instruction (SFT inline-history), transitions, turn, done}. The manager
        # builds text/image/anchor off this dict (env_manager.py:182-234), so we
        # forward the dict verbatim rather than pre-loading the image here.
        obs_dict = env.reset(
            start_page=start_page,
            target_page=target_page,
            target_state=target_state,
            task_description=task_description,
        )
        # Dense-reward bookkeeping: stash the GT path (transitions carried on the
        # env_kwargs by the UED bridge) + replay inputs, and reset the action log.
        # _replay_and_score_steps_mobile(env_dir, start_page, messages, gt) re-runs
        # the action TEXTS against the ui_structure at done (it does its own page
        # walk incl. the launcher-prefix fast-forward), so we only stash the texts.
        if self.dense_reward:
            self._dense[slot] = {
                "env_dir": str(Path(ui_path).parent),
                "start_page": start_page,
                "gt_transitions": list(kwargs.get("transitions") or []),
                "actions": [],
            }
        else:
            self._dense[slot] = {}
        self._dense_previous_score[slot] = 0.0
        info = {
            "env_id": kwargs.get("env_id"),
            "task_id": kwargs.get("task_id"),
            "score_only": bool(kwargs.get("score_only", False)),
            "ued_pad": bool(kwargs.get("ued_pad", False)),
            "won": False,
        }
        return obs_dict, info

    def _sync_step(self, slot: int, action: str):
        env = self.envs[slot]

        # An already-done env (e.g. short task self-done, or a padded slot whose
        # action survived the mask) must not be stepped — AppGenEnv.step raises
        # on a finished episode (environment.py:540-541). Treat it as a no-op,
        # returning the env's current _make_obs dict so text/image stay valid.
        if env._done or self._loaded_path[slot] is None:
            obs = env._make_obs() if self._loaded_path[slot] is not None else self._blank_obs()
            info = {
                "env_id": None,
                "won": False,
                "is_done_already": True,
            }
            return obs, 0.0, True, info

        obs_dict, reward, done, info = env.step(action, coord_space=self.coord_space)
        _maybe_log_vtraj(info)

        # Dense reward: accumulate the action text, always using the existing
        # full-prefix trajectory scorer. The default terminal mode retains the
        # legacy 0-mid-episode/lump-at-done behavior exactly. Delta mode emits
        # current cumulative score - prior cumulative score, so its rewards
        # telescope to the same terminal scalar. At done, live simulator success
        # is authoritative and may induce a negative correction.
        if self.dense_reward:
            ds = self._dense[slot]
            ds.setdefault("actions", []).append(action)
            if self.dense_reward_emission == "delta":
                current_score, dense_components = self._dense_score(
                    ds,
                    return_components=True,
                    terminal_complete_correct=(
                        bool(info.get("success", False)) if done else None
                    ),
                )
                reward = current_score - self._dense_previous_score[slot]
                self._dense_previous_score[slot] = current_score
            elif done:
                reward, dense_components = self._dense_score(
                    ds,
                    return_components=True,
                    terminal_complete_correct=bool(info.get("success", False)),
                )
            else:
                reward, dense_components = 0.0, {}
        else:
            dense_components = {}

        components = self._step_components(
            env, info, dense_components=dense_components
        )
        for key, value in components.items():
            info[key] = float(value)

        # success flag is set on explicit complete, or (when enabled) on verified
        # target page/state reach. Fall back to the reward-threshold rule used by
        # the search worker.
        won = bool(info.get("success", False)) or bool(done and float(reward) >= 1.0)
        info["won"] = won

        # Rolling terminate-rate telemetry: the fraction of episodes that end
        # via an explicit complete call (vs turn-budget truncation). The
        # complete-call collapse (SFT 64% -> 0-12% by ckpt 25) was invisible
        # in training metrics and only surfaced in held-out evals a day later;
        # this line makes it observable per ~64 episodes in the rollout log.
        if done:
            a_type = ""
            act = info.get("action")
            if isinstance(act, dict):
                a_type = str(act.get("type") or "")
            self._record_termination(via_complete=(a_type == "complete"))

        return obs_dict, float(reward), bool(done), info

    def _sync_finalize_truncated(self, slot: int, should_finalize: bool):
        """Finalize one externally truncated trajectory without another action.

        ``AppGenEnv.max_turns`` can be larger than verl's outer
        ``env.max_steps``.  In delta-emission mode that used to let an active
        trajectory leave the rollout with its positive prefix score: the outer
        loop stopped before ``AppGenEnv.step`` could emit the terminal timeout
        correction.  Re-score the existing action prefix as an explicitly
        unsuccessful terminal trajectory and emit only the missing correction.

        Returns ``(correction, finalized, info)``.  ``finalized`` is false for
        an unselected, padded, or already-done slot, which makes the operation
        idempotent and prevents a completed trajectory from being finalized a
        second time.
        """
        env = self.envs[slot]
        if (
            not should_finalize
            or self._loaded_path[slot] is None
            or bool(getattr(env, "_done", False))
        ):
            return 0.0, False, {"won": False, "external_truncation": False}

        dense_components: dict = {}
        correction = 0.0
        if self.dense_reward:
            terminal_score, dense_components = self._dense_score(
                self._dense[slot],
                return_components=True,
                terminal_complete_correct=False,
            )
            if self.dense_reward_emission == "delta":
                correction = terminal_score - self._dense_previous_score[slot]
            else:
                # Terminal emission has emitted no dense reward yet.
                correction = terminal_score
            self._dense_previous_score[slot] = terminal_score

        # Match AppGenEnv's own turn-budget truncation state.  There is no
        # synthetic action: external truncation is not a complete call.
        env._done = True
        info = {
            "success": False,
            "won": False,
            "truncated": True,
            "external_truncation": True,
            "action": {"type": "truncate"},
        }
        info.update(
            self._step_components(
                env,
                info,
                dense_components=dense_components,
            )
        )
        # External max-step truncations are terminal non-complete episodes and
        # must be included in the rolling rate; otherwise the telemetry
        # overstates completion exactly when outer cutoffs are common.
        self._record_termination(via_complete=False)
        return float(correction), True, info

    def _dense_score(
        self,
        ds: dict,
        return_components: bool = False,
        terminal_complete_correct: bool | None = None,
    ):
        """Trajectory dense reward == v3's AppGenA2BMobileDense: replay the
        episode's actions against the GT path via _replay_and_score_steps_mobile
        (src/swift_plugin_mobile.py:1467). Robust to a missing GT (->0.0)."""
        gt = ds.get("gt_transitions") or []
        env_dir = ds.get("env_dir")
        if not gt or not env_dir:
            return (0.0, {}) if return_components else 0.0
        messages = [{"role": "assistant", "content": a} for a in ds.get("actions", [])]
        try:
            out = _replay_and_score_steps_mobile(
                env_dir,
                ds.get("start_page", ""),
                messages,
                gt,
                return_components=return_components,
                # Critical parity contract: the live AppGenEnv and the dense
                # replay scorer must interpret model coordinates identically.
                # Do not rely on the legacy global COORD_MODE fallback here.
                coord_mode=self.coord_space,
                terminal_complete_correct=terminal_complete_correct,
            )
            if return_components:
                reward, comps = out
                return float(reward), dict(comps or {})
            return float(out)
        except Exception:
            return (0.0, {}) if return_components else 0.0

    # ── batched reset / step (mirror SearchMultiProcessEnv) ──────────────

    def reset(self, kwargs: List[Dict]):
        if len(kwargs) > self.batch_size:
            raise ValueError(
                f"Got {len(kwargs)} kwarg dicts, but the env was initialised "
                f"with total_envs={self.batch_size}"
            )

        pad_n = self.batch_size - len(kwargs)
        dummy_kw = {"ui_structure_path": "", "env_id": None}
        padded_kwargs = list(kwargs) + [dummy_kw] * pad_n
        valid_mask = [True] * len(kwargs) + [False] * pad_n

        tasks = [
            self._loop.run_in_executor(self._executor, self._sync_reset, slot, kw)
            for slot, kw in enumerate(padded_kwargs)
        ]
        results = self._loop.run_until_complete(asyncio.gather(*tasks))

        obs_list, info_list = map(list, zip(*results))

        obs_list = [o for o, keep in zip(obs_list, valid_mask) if keep]
        info_list = [i for i, keep in zip(info_list, valid_mask) if keep]

        return obs_list, info_list

    def step(self, actions: List[str]):
        if len(actions) > self.batch_size:
            raise ValueError(
                f"Got {len(actions)} actions, but the env was initialized with "
                f"total_envs={self.batch_size}"
            )

        pad_n = self.batch_size - len(actions)
        padded_actions = list(actions) + [""] * pad_n
        valid_mask = [True] * len(actions) + [False] * pad_n

        tasks = [
            self._loop.run_in_executor(self._executor, self._sync_step, slot, act)
            for slot, act in enumerate(padded_actions)
        ]
        results = self._loop.run_until_complete(asyncio.gather(*tasks))

        obs_list, reward_list, done_list, info_list = map(list, zip(*results))

        obs_list = [o for o, keep in zip(obs_list, valid_mask) if keep]
        reward_list = [r for r, keep in zip(reward_list, valid_mask) if keep]
        done_list = [d for d, keep in zip(done_list, valid_mask) if keep]
        info_list = [i for i, keep in zip(info_list, valid_mask) if keep]

        return obs_list, reward_list, done_list, info_list

    def step_subset(self, indices: List[int], actions: List[str]):
        """Advance only the named persistent slots.

        The synchronous rollout calls :meth:`step` with a dense, batch-aligned
        action list.  The bounded async rollout instead has one in-flight turn
        per trajectory and therefore needs to advance an arbitrary subset
        without renumbering slots.  Submit directly to the existing executor
        rather than driving ``self._loop``: several trajectory coroutines may
        call this method concurrently from different driver threads.
        """
        if len(indices) != len(actions):
            raise ValueError(
                "step_subset requires one action per slot: "
                f"indices={len(indices)} actions={len(actions)}"
            )

        normalized = [int(index) for index in indices]
        if len(set(normalized)) != len(normalized):
            raise ValueError(f"step_subset received duplicate slots: {normalized}")
        bad = [index for index in normalized if index < 0 or index >= self.batch_size]
        if bad:
            raise IndexError(
                f"step_subset slots out of range for batch_size={self.batch_size}: {bad}"
            )
        if not normalized:
            return [], [], [], []

        with self._subset_lock:
            overlap = sorted(set(normalized).intersection(self._subset_inflight))
            if overlap:
                raise RuntimeError(
                    f"step_subset slots already in flight: {overlap}"
                )
            self._subset_inflight.update(normalized)
        futures = []
        try:
            # Append one by one so a rare submit-time failure still leaves us
            # with handles for every mutation already admitted to the pool.
            for slot, action in zip(normalized, actions):
                futures.append(
                    self._executor.submit(self._sync_step, slot, action)
                )
            # Drain every submitted mutation before surfacing an exception. If
            # one slot fails early, returning immediately while another future
            # is still changing an env would leave hidden partial state behind.
            concurrent.futures.wait(futures)
            results = [future.result() for future in futures]
        finally:
            if futures:
                concurrent.futures.wait(futures)
            with self._subset_lock:
                self._subset_inflight.difference_update(normalized)
        obs_list, reward_list, done_list, info_list = map(list, zip(*results))
        return obs_list, reward_list, done_list, info_list

    def finalize_truncated(self, active_masks):
        """Finalize slots still active when verl's outer step limit is hit.

        The returned lists stay batch-aligned.  Callers must add each emitted
        correction to both the trajectory return and its final active step so
        delta rewards retain their telescoping contract.
        """
        if len(active_masks) > self.batch_size:
            raise ValueError(
                f"Got {len(active_masks)} active masks, but the env was "
                f"initialized with total_envs={self.batch_size}"
            )

        padded_masks = [bool(v) for v in active_masks] + [False] * (
            self.batch_size - len(active_masks)
        )
        valid_mask = [True] * len(active_masks) + [False] * (
            self.batch_size - len(active_masks)
        )
        tasks = [
            self._loop.run_in_executor(
                self._executor,
                self._sync_finalize_truncated,
                slot,
                should_finalize,
            )
            for slot, should_finalize in enumerate(padded_masks)
        ]
        results = self._loop.run_until_complete(asyncio.gather(*tasks))
        corrections, finalized, infos = map(list, zip(*results))
        corrections = [v for v, keep in zip(corrections, valid_mask) if keep]
        finalized = [v for v, keep in zip(finalized, valid_mask) if keep]
        infos = [v for v, keep in zip(infos, valid_mask) if keep]
        return corrections, finalized, infos

    def close(self):
        if getattr(self, "_closed", False):
            return
        executor = getattr(self, "_executor", None)
        if executor is not None:
            executor.shutdown(wait=True)
        loop = getattr(self, "_loop", None)
        if loop is not None:
            loop.close()
        self._closed = True

    def __del__(self):
        self.close()


def build_appgen_envs(
    seed: int = 0,
    env_num: int = 1,
    group_n: int = 1,
    is_train: bool = True,
    env_config=None,
):
    """Factory mirroring build_search_envs (search/envs.py:162-175)."""
    return AppGenMultiProcessEnv(
        seed=seed,
        env_num=env_num,
        group_n=group_n,
        is_train=is_train,
        env_config=env_config,
    )
