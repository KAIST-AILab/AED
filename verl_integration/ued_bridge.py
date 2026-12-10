# Copyright 2025 appgen / UED-GRPO integration.
#
# UEDBridge — a thin, verl-AGNOSTIC bridge between our existing UED curriculum
# (PLR / ACCEL) and the verl-agent rollout loop. It reuses our framework-agnostic
# teacher + generation code verbatim; it does NOT reimplement PLR/ACCEL.
#
# WHAT IT WRAPS (all in OUR repo — read these to confirm signatures):
#   src/ued_teacher.py
#     - UEDTeacher.__init__(self, catalog, config)                         :160
#     - UEDTeacher.propose(self) -> dict                                   :309
#         returns {mode (replay|new|edit), category, category_name,
#                  difficulty, env_id, ui_structure_path, ...}
#     - UEDTeacher.report_result(self, env_id, reward, category,
#                                learning_signal=None)                     :361
#     - UEDTeacher.register_env(...)                                       :403
#     - UEDTeacher.save(path) / load(path)                                 :517/:548
#     - UEDConfig (dataclass)                                              :110
#   train_swift.py
#     - AsyncEnvPool(catalog, output_dir, teacher, args, workers, depth)   :592
#         .start() :640 / .stop() :653 / .pop(category, bucket) :748
#     - materialize_proposals(proposals, catalog, output_dir, teacher,
#                             args, round_idx, env_pool, async_pool)       :762
#         -> list[(env_id, env_dir)];  REGISTERS each env into the teacher
#         buffer INTERNALLY (register_env at :807/:826/:849/:879), so the
#         bridge must NOT register again.
#         (generate_app :340 / mutate_app :499 are reached THROUGH
#          materialize_proposals; the async pool buckets via
#          _difficulty_bucket :568 internally — the bridge does not.)
#     - pos_adv per uid group (the learning_signal we report):
#         r_bar = mean(group)
#         pos_adv = sum(max(0, r - r_bar) for r in group)/len(group)       :1544-1545
#         learning_signal = mean(pos_adv over groups)                      :1548-1550
#       and reported via teacher.report_result(env_id, mean_reward,
#       category, learning_signal=...)                                     :2223-2226
#
# TASK SOURCE (verified — env_kwargs SCHEMA fields start/target/target_state/
# task_description):
#   Tasks live in ui_structure.json under "tasks". Both the eval path
#   (eval/eval_appgen.py:load_tasks :109-127) and the train/SFT path
#   (src/swift_dataset_mobile.py:76-130) read each task as:
#       path        -> start_page = path[0], target_page = path[-1]   (>=2 pids)
#       description -> task_description  (falls back to name)
#       transitions -> ground-truth steps (not needed by env.reset)
#   NEITHER path passes a target_state today, so success == reaching
#   target_page (AppGenEnv.reset target_state defaults to {} at
#   src/environment.py:526; AppGenEnv.step success at :564-570). We therefore
#   read task.get("target_state") if a future task carries one, else {} —
#   never inventing a predicate. One env_kwargs dict == ONE task on ONE level;
#   we emit one per (level, task) so each verl dataset row is a bounded
#   single-turn level spec, matching the AndroidWorld single-turn eval input.
#
# env_kwargs SCHEMA (our design, consumed by mobilegui worker._sync_reset):
#   {env_id, task_id, ui_structure_path, start_page, target_page, target_state,
#    task_description, mode, score_only, transitions}
#   transitions = the task's GT steps (for the dense reward + the bounded UED
#   competence signal); [] when the task carries none.
#   score_only = plr_perp and (mode not in {"replay", "simple"}). PLR-perp
#   trains replay rows; simple_path trains directly, and random-pool controls
#   set plr_perp=False so freshly sampled AppGen rows remain gradient-bearing.
#
# This module imports NOTHING from verl. It only produces plain dicts and
# consumes plain dicts, so it is importable + unit-testable in Docker without a
# verl install.

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.ued_teacher import UEDConfig, UEDTeacher
from src.sft_data_generator import _to_instruction


# AsyncEnvPool / materialize_proposals live in train_swift.py. That module is
# torch-free at the top level, but its import chain pulls in the generation
# stack (src.pipeline -> src.renderer -> playwright). That stack IS present in
# the appgen GENERATION image (the bridge runs on the CPU/generation side, NOT
# the GPU actor), but we import it LAZILY so the pure-logic surface of this
# module (_load_tasks + report's pos_adv math + the env_kwargs SCHEMA) stays
# importable + unit-testable without playwright. The real callables are bound on
# first use inside the methods that need them.
def _gen():
    """Lazy handle to train_swift's generation callables (avoids importing the
    playwright/render stack at module import time)."""
    from train_swift import AsyncEnvPool, materialize_proposals  # noqa: E501
    return AsyncEnvPool, materialize_proposals


COMPONENT_KEYS = (
    "app_entry",
    "target_reach",
    "complete",
    "complete_correct",
    "wrong_complete",
    "target_reached_no_complete",
    "final_page_match",
    "stateful_same_page",
    "progress_potential",
    "route_progress",
    "process",
    "outcome",
    "terminate",
    "verified_progress",
    "n_steps",
)

_BINARY_COMPONENT_KEYS = {
    "app_entry",
    "target_reach",
    "complete",
    "complete_correct",
    "wrong_complete",
    "target_reached_no_complete",
    "final_page_match",
    "stateful_same_page",
    "outcome",
    "terminate",
}
_TERMINAL_OR_COMPONENT_KEYS = {
    "complete",
    "complete_correct",
    "wrong_complete",
    "outcome",
    "terminate",
}


def _verified_task_action_issues(
    ui: Mapping[str, Any],
) -> list[tuple[str, int, str]]:
    """Return fail-closed task-transition contract violations.

    A curriculum level is useful only when every advertised task has an
    executable, verifier-approved route.  Generator failures used to leave
    ``resolved: false`` transitions with an empty action in the pool; scoring
    those levels creates guaranteed all-fail GRPO groups.  Keep this check
    independent of reward shaping so sparse and dense recipes share the same
    environment validity contract.
    """
    issues: list[tuple[str, int, str]] = []
    for task_index, task in enumerate(ui.get("tasks", []) or []):
        if not isinstance(task, Mapping):
            issues.append((f"task_{task_index}", -1, "task_not_mapping"))
            continue
        task_id = str(task.get("id") or task.get("name") or f"task_{task_index}")
        transitions = task.get("transitions")
        # Some valid legacy/fixture tasks describe only a page path.  They do
        # not provide dense route supervision, but they are not evidence of a
        # broken environment.  Fail closed only when a transition is present
        # and the generator explicitly failed to resolve its action contract.
        if not isinstance(transitions, list) or not transitions:
            continue
        for transition_index, transition in enumerate(transitions):
            if not isinstance(transition, Mapping):
                issues.append((task_id, transition_index, "transition_not_mapping"))
                continue
            if transition.get("resolved") is False:
                issues.append((task_id, transition_index, "resolved_false"))
            if not str(transition.get("action") or "").strip():
                issues.append((task_id, transition_index, "missing_action"))
    return issues


def _pos_adv(values: Sequence[float]) -> float:
    vals = [float(v) for v in values]
    if not vals:
        return 0.0
    mean = sum(vals) / len(vals)
    return sum(max(0.0, v - mean) for v in vals) / len(vals)


def _frontier_variance(
    values: Sequence[float],
    *,
    r_min: float = 0.0,
    r_max: float = 1.0,
) -> float:
    """Dense-frontier learnability: 4 * Var(r) / (R^2), clipped to [0, 1].

    Here R is a fixed reward support range (r_max - r_min), not the per-batch
    span. This keeps the scale stable across batches and allows consistent UCB
    interpretation.
    """
    vals = [float(v) for v in values]
    n = len(vals)
    if n <= 1:
        return 0.0
    finite = all(math.isfinite(v) for v in vals)
    if not finite:
        raise ValueError("frontier_variance requires finite episode rewards")
    if not (math.isfinite(r_min) and math.isfinite(r_max)):
        raise ValueError("frontier_variance reward bounds must be finite")
    span = float(r_max) - float(r_min)
    if span <= 0.0:
        return 0.0
    if any((v < r_min) or (v > r_max) for v in vals):
        raise ValueError(
            f"frontier_variance expects reward support in [{r_min}, {r_max}], "
            f"got values in [{min(vals)}, {max(vals)}]"
        )
    mean = sum(vals) / n
    var = sum((v - mean) * (v - mean) for v in vals) / n
    scaled = 4.0 * var / (span * span)
    return max(0.0, min(1.0, scaled))


def _component_score(components: Mapping[str, float]) -> float:
    """Single trajectory progress score for UED selection, not actor loss."""
    if float(components.get("wrong_complete", 0.0)) > 0.0:
        return 0.0
    complete = float(components.get("complete_correct", 0.0))
    target = float(components.get("target_reach", components.get("final_page_match", 0.0)))
    entry = float(components.get("app_entry", 0.0))
    progress = max(
        0.0,
        float(components.get("verified_progress", 0.0)),
        0.20 * float(components.get("progress_potential", 0.0)),
        0.10 * float(components.get("process", 0.0)),
    )
    if complete > 0.0:
        score = 1.0
    elif target > 0.0:
        score = 0.65
    elif entry > 0.0:
        score = 0.25
    else:
        score = min(0.20, progress)
    return max(0.0, min(1.0, score))


def _mixed_group_learnability(success_rate: float, group_size: int) -> float:
    """Probability that a fresh GRPO group contains both outcomes.

    With independent verified task completions ``Y_g ~ Bernoulli(p)``, a
    group supplies a non-degenerate relative-outcome comparison iff it is
    neither all-fail nor all-success.  Its probability is

        1 - (1-p)^G - p^G.

    We divide by its maximum at p=1/2, ``1 - 2^(1-G)``, so this UED
    learnability is bounded in [0, 1] for every fixed group size G > 1.
    Actor reward magnitudes (including dense PBRS rewards) do not enter.
    """
    p = float(success_rate)
    g = int(group_size)
    if not math.isfinite(p) or p < 0.0 or p > 1.0:
        raise ValueError(f"success_rate must be finite in [0,1], got {p!r}")
    if g <= 1:
        raise ValueError(f"mixed-group learnability requires G > 1, got {g}")
    mixed_probability = 1.0 - p**g - (1.0 - p) ** g
    maximum = 1.0 - 2.0 ** (1 - g)
    return max(0.0, min(1.0, mixed_probability / maximum))


class UEDBridge:
    """verl-agnostic adapter around UEDTeacher + AsyncEnvPool.

    Lifecycle (mirrors train_swift.py's per-round loop :2027-2046, :2220-2226):

        bridge = UEDBridge(catalog, output_dir, args, teacher=...)
        # each verl generation round, BEFORE envs.reset(kwargs=...):
        env_kwargs = bridge.propose_env_kwargs(n=dataset_rows)
        # ... verl runs the rollout, computes GRPO advantages grouped by uid ...
        bridge.report(uid_to_envid, advantages_grouped_by_uid)
        bridge.save(path)          # periodically

    ``propose_env_kwargs(n)`` calls ``teacher.propose()`` n times, materializes
    each proposal (replay = on-disk, new/edit = AsyncEnvPool.pop or
    generate_app/mutate_app — all via ``materialize_proposals`` which also
    registers the env into the PLR buffer), then expands each materialized level
    into one env_kwargs dict PER TASK in its ui_structure.json. The async pool
    runs in the background so generation latency is hidden behind the GPU
    rollout of the previous round.
    """

    def __init__(
        self,
        catalog: dict[str, Any],
        output_dir: str | Path,
        args: Any,
        *,
        teacher: UEDTeacher | None = None,
        config: UEDConfig | None = None,
        env_pool: list[tuple] | None = None,
        async_pool: Any | None = None,  # train_swift.AsyncEnvPool (lazy-typed)
        start_async_pool: bool = True,
        round_idx: int = -1,
    ) -> None:
        """``catalog`` = loaded app catalog (src.catalog.load_catalog output).
        ``output_dir`` = root for generated envs / datasets (==args.output_dir).
        ``args`` = the same argparse.Namespace train_swift.main() builds; the
        generation code reads launcher/appgen_model/two_stage/etc off it, so the
        bridge does not re-declare those — it forwards ``args`` unchanged.

        ``teacher`` may be supplied (e.g. resumed via load()); otherwise one is
        built from ``catalog`` + ``config``. ``env_pool`` is the static
        pre-generated 5-tuple list train_swift builds at :1821-1864
        (category, env_dir, ui_path, round, bucket) — forwarded to
        materialize_proposals as-is. ``async_pool`` is an existing
        AsyncEnvPool; if None and ``start_async_pool``, a fresh one is created
        and started (background producer threads, train_swift.py:640).
        """
        self._enabled = True
        self.catalog = catalog
        self.output_dir = Path(output_dir)
        self.args = args
        self.round_idx = round_idx
        self._lock = threading.RLock()
        self.all_tasks_per_level = bool(
            getattr(args, "all_tasks_per_level", False)
        ) if args is not None else False
        self.levels_per_round = int(
            getattr(args, "levels_per_round", 0) or 0
        ) if args is not None else 0
        self.tasks_per_level = int(
            getattr(args, "tasks_per_level", 0) or 0
        ) if args is not None else 0
        self.expected_group_size = int(
            getattr(args, "group_size", 0) or 0
        ) if args is not None else 0
        if self.tasks_per_level < 0:
            raise ValueError("tasks_per_level must be >= 0")

        self.teacher = teacher or UEDTeacher(catalog, config or UEDConfig())
        self.curriculum_mode = str(self.teacher.config.curriculum_mode)
        # Counts gradient-bearing simple-curriculum rounds only. Upfront
        # score-only warmup never advances the path frontier.
        self._simple_curriculum_step = 0
        # Opt-in capped all-task mode uses a stable per-level permutation and a
        # cursor into it.  Keeping this RNG stream separate from teacher.rng
        # means changing task fan-out cannot perturb PLR level proposals.
        self._task_rotation_seed = int(getattr(self.teacher.config, "seed", 0))
        self._task_rotation_cursors: dict[str, int] = {}
        self._preload_ui_paths: set[str] = set()
        sft_goal_path = (
            getattr(args, "sft_goal_dataset_path", None)
            if args is not None
            else None
        ) or os.environ.get("SFT_GOAL_DATASET_PATH", "")
        self._sft_goal_index = self._load_sft_goal_index(sft_goal_path)
        self.env_pool = env_pool  # static pool; materialize_proposals mutates it

        # Background generation: hide generation latency behind the GPU rollout.
        self.async_pool = async_pool
        self._owns_async_pool = False
        if self.async_pool is None and start_async_pool:
            self._ensure_async_pool()

    def _ensure_async_pool(self) -> None:
        """Create + start the background AsyncEnvPool if this bridge has none.
        Seeds the producer's standing inventory from the static ``env_pool`` so it
        does not over-generate categories already covered by pre-generated envs —
        mirrors train_swift.main:1875-1878 (set_static_counts(Counter((cat,bucket))))
        then async_pool.start():1878. from_config builds env_pool AFTER the preload
        (to dedupe against the buffer) and calls this, so the order matches main()."""
        if self.async_pool is not None:
            return
        workers = int(getattr(self.args, "async_pool_workers", 3) or 0)
        depth = int(getattr(self.args, "async_pool_depth", 2) or 0)
        if workers <= 0 or depth <= 0:
            print("[UEDBridge] async env pool disabled")
            return
        AsyncEnvPool, _ = _gen()
        self.async_pool = AsyncEnvPool(
            self.catalog,
            self.output_dir,
            self.teacher,
            self.args,
            workers=workers,
            depth=depth,
        )
        if self.env_pool:
            from collections import Counter
            self.async_pool.set_static_counts(
                Counter((e[0], e[4]) for e in self.env_pool)
            )
        self.async_pool.start()
        self._owns_async_pool = True

    # ── construction from verl config (patch P2a) ────────────────────

    @classmethod
    def from_config(cls, config) -> "UEDBridge":
        """Build a UEDBridge from verl's OmegaConf ``config`` (called inside the
        patched RayPPOTrainer.__init__, patch_verl_agent.py P2a).

        For non-appgen envs — or if the generation stack is unavailable — returns
        a DISABLED bridge whose ``propose_env_kwargs() -> None`` and
        ``report_from_batch() -> {}``, so stock verl envs and the core (UED-off)
        run are unaffected (P2b only sets env_kwargs when the result is not None).

        Reuses train_swift's argument parser for ALL generation/UED defaults
        (so no field the generation code reads — args.launcher/appgen_model/
        two_stage/no_verify/... — is missing), then overrides only the keys the
        launch script sets under ``config.env.*``. Grounded in train_swift.py:269
        (parse_args), :1679 (load_catalog(args.catalog)), :1683 (teacher
        replay_prob), :1871-1873 (AsyncEnvPool), :2027/:2038 (propose/materialize).
        """
        env_cfg = getattr(config, "env", None)
        env_name = str(getattr(env_cfg, "env_name", "") or "").lower()
        if env_cfg is None or ("appgen" not in env_name and "mobilegui" not in env_name):
            return cls._disabled()

        import sys

        from src.catalog import load_catalog
        from src.ued_teacher import UEDConfig

        # Full args Namespace from train_swift's parser defaults, without leaking
        # the verl process's sys.argv into argparse.  Reaching this point means
        # the requested environment is AppGen/MobileGUI, so an import/parser
        # failure must be fatal.  Returning a disabled bridge here lets training
        # continue without the requested curriculum and only fails much later in
        # validation with misleading missing-field errors.
        try:
            import train_swift

            _argv = sys.argv
            try:
                sys.argv = ["train_swift"]
                args = train_swift.parse_args()
            finally:
                sys.argv = _argv
        except BaseException as exc:  # noqa: BLE001 — SystemExit included
            raise RuntimeError(
                "AppGen/MobileGUI requires an enabled UEDBridge, but importing "
                f"train_swift/parser defaults failed ({type(exc).__name__}: {exc})"
            ) from exc

        def _g(key: str, default: Any = None) -> Any:
            return getattr(env_cfg, key, default)

        def _as_bool(value: Any) -> bool:
            if isinstance(value, bool):
                return value
            if isinstance(value, str):
                return value.strip().lower() in {"1", "true", "yes", "on"}
            return bool(value)

        # Override ONLY the gen/UED args the launch script supplies. Paths cast to
        # Path; others to their native type. Unset keys keep the parser default.
        if _g("catalog") is not None:
            args.catalog = Path(str(_g("catalog")))
        args.output_dir = Path(str(_g("output_dir", args.output_dir)))
        _path_keys = {"launcher_registry", "preload_envs", "env_pool"}
        _overrides = {
            "launcher": str, "launcher_registry": None, "appgen_model": str,
            "offline_pool_only": _as_bool,
            "preload_envs": None, "preload_seed_manifest": str,
            "replay_prob": float, "replay_buffer_size": int,
            "staleness_coef": float,
            "envs_per_round": int,
            "levels_per_round": int, "all_tasks_per_level": _as_bool,
            "tasks_per_level": int,
            "curriculum_mode": str,
            "simple_path_start": int, "simple_path_end": int,
            "simple_path_stage_steps": int, "simple_path_increment": int,
            "simple_path_window": int,
            "plr_perp": _as_bool, "async_pool_workers": int, "async_pool_depth": int,
            "sampling_strategy": str,
            # v3 curriculum knobs (grpo_q25_thinktag_v3.yaml:47-54,74) — wired so
            # the launch script's +env.* values reproduce the ms-swift v3 run.
            "edit_prob": float, "no_adaptive_replay": _as_bool,
            "adaptive_replay_strategy": str,
            "replay_prob_min": float, "replay_prob_max": float,
            "gradient_support_eps": float,
            "level_score_mode": str,
            "sampling_scope": str,
            "category_sampling": str,
            "category_target_prior_json": str,
            "ucb_variant": str,
            "ucb_discount_category": float,
            "ucb_discount_instance": float,
            "ucb_epsilon": float,
            "separate_generation_prior": _as_bool,
            "curriculum_score_mode": str,
            "dense_competence_partial_cap": float,
            "frontier_variance_reward_min": float,
            "frontier_variance_reward_max": float,
            "mutation_weights_json": str,
            "edit_top_k": int, "max_mutation_chain": int,
            "warmup_levels": int,
            "sft_goal_dataset_path": str,
            "no_mutations": _as_bool,
            "env_pool": None, "env_pool_resample": _as_bool,
        }
        for key, cast in _overrides.items():
            v = _g(key)
            if v is None:
                continue
            setattr(args, key, Path(str(v)) if key in _path_keys else cast(v))

        catalog = load_catalog(args.catalog)
        # Mirror train_swift.main:1681-1697 EXACTLY so the verl UED curriculum is
        # byte-identical to the ms-swift v3 run. Fields not set below come from
        # train_swift.parse_args() defaults (v3 does not override them either);
        # --staleness-coef feeds BOTH category & instance staleness (the v3
        # single-knob coupling). no_mutations -> only perturb_difficulty;
        # no_adaptive_replay -> fixed replay rate (Robust-PLR).
        ued_kwargs: dict = dict(
            seed=int(_g("seed", 0)),
            plr_strategy=args.plr_strategy,
            replay_prob=float(getattr(args, "replay_prob", 0.7)),
            edit_prob=args.edit_prob,
            warmup_levels=args.warmup_levels,
            category_temperature=args.category_temperature,
            instance_temperature=args.instance_temperature,
            category_staleness_coef=args.staleness_coef,
            instance_staleness_coef=args.staleness_coef,
            buffer_capacity=args.replay_buffer_size,
        )
        if _g("curriculum_mode") is not None:
            ued_kwargs["curriculum_mode"] = str(_g("curriculum_mode"))
        for key in (
            "simple_path_start",
            "simple_path_end",
            "simple_path_stage_steps",
            "simple_path_increment",
            "simple_path_window",
        ):
            if _g(key) is not None:
                ued_kwargs[key] = int(_g(key))
        if _g("adaptive_replay_strategy") is not None:
            ued_kwargs["adaptive_replay_strategy"] = str(
                _g("adaptive_replay_strategy")
            )
        if _g("replay_prob_min") is not None:
            ued_kwargs["replay_prob_min"] = float(_g("replay_prob_min"))
        if _g("replay_prob_max") is not None:
            ued_kwargs["replay_prob_max"] = float(_g("replay_prob_max"))
        if _g("gradient_support_eps") is not None:
            ued_kwargs["gradient_support_eps"] = float(
                _g("gradient_support_eps")
            )
        if _g("level_score_mode") is not None:
            ued_kwargs["level_score_mode"] = str(_g("level_score_mode"))
        if _g("sampling_scope") is not None:
            ued_kwargs["sampling_scope"] = str(_g("sampling_scope"))
        if _g("category_sampling") is not None:
            ued_kwargs["category_sampling"] = str(_g("category_sampling"))
        if _g("ucb_variant") is not None:
            ued_kwargs["ucb_variant"] = str(_g("ucb_variant"))
        if _g("replay_selector") is not None:
            ued_kwargs["replay_selector"] = str(_g("replay_selector"))
        if _g("ucb_discount_category") is not None:
            ued_kwargs["ucb_discount_category"] = float(
                _g("ucb_discount_category")
            )
        if _g("ucb_discount_instance") is not None:
            ued_kwargs["ucb_discount_instance"] = float(
                _g("ucb_discount_instance")
            )
        if _g("ucb_epsilon") is not None:
            ued_kwargs["ucb_epsilon"] = float(_g("ucb_epsilon"))
        if _g("separate_generation_prior") is not None:
            ued_kwargs["separate_generation_prior"] = _as_bool(
                _g("separate_generation_prior")
            )
        if _g("curriculum_score_mode") is not None:
            ued_kwargs["curriculum_score_mode"] = str(
                _g("curriculum_score_mode")
            )
        if _g("dense_competence_partial_cap") is not None:
            ued_kwargs["dense_competence_partial_cap"] = float(
                _g("dense_competence_partial_cap")
            )
        if _g("frontier_variance_reward_min") is not None:
            ued_kwargs["frontier_variance_reward_min"] = float(
                _g("frontier_variance_reward_min")
            )
        if _g("frontier_variance_reward_max") is not None:
            ued_kwargs["frontier_variance_reward_max"] = float(
                _g("frontier_variance_reward_max")
            )
        if _g("edit_top_k") is not None:
            ued_kwargs["edit_top_k"] = int(_g("edit_top_k"))
        if _g("max_mutation_chain") is not None:
            ued_kwargs["max_mutation_chain"] = int(
                _g("max_mutation_chain")
            )
        category_prior_raw = _g("category_target_prior_json")
        if category_prior_raw not in (None, ""):
            try:
                category_prior = (
                    json.loads(category_prior_raw)
                    if isinstance(category_prior_raw, str)
                    else dict(category_prior_raw)
                )
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(
                    "env.category_target_prior_json must be a JSON object"
                ) from exc
            if not isinstance(category_prior, dict) or not category_prior:
                raise ValueError(
                    "env.category_target_prior_json must be a non-empty object"
                )
            try:
                ued_kwargs["category_target_prior"] = {
                    str(k): float(v) for k, v in category_prior.items()
                }
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "env.category_target_prior_json values must be numeric"
                ) from exc
        # UCB selection: +env.use_ucb=true replaces staleness with UCB
        if _as_bool(_g("use_ucb", False)):
            ued_kwargs["use_ucb"] = True
            if _g("ucb_beta_category") is not None:
                ued_kwargs["ucb_beta_category"] = float(_g("ucb_beta_category"))
            if _g("ucb_beta_instance") is not None:
                ued_kwargs["ucb_beta_instance"] = float(_g("ucb_beta_instance"))
        mutation_weights_raw = _g("mutation_weights_json")
        if mutation_weights_raw not in (None, ""):
            try:
                mutation_weights = (
                    json.loads(mutation_weights_raw)
                    if isinstance(mutation_weights_raw, str)
                    else dict(mutation_weights_raw)
                )
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(
                    "env.mutation_weights_json must be a JSON object mapping "
                    "mutation names to non-negative weights"
                ) from exc
            if not isinstance(mutation_weights, dict) or not mutation_weights:
                raise ValueError("env.mutation_weights_json must be a non-empty object")
            try:
                mutation_weights = {
                    str(k): float(v) for k, v in mutation_weights.items()
                }
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "env.mutation_weights_json values must be numeric"
                ) from exc
            if any(v < 0.0 for v in mutation_weights.values()) or not any(
                v > 0.0 for v in mutation_weights.values()
            ):
                raise ValueError(
                    "env.mutation_weights_json requires non-negative weights "
                    "with at least one positive entry"
                )
            ued_kwargs["mutation_weights"] = mutation_weights
        if getattr(args, "no_mutations", False):
            if mutation_weights_raw not in (None, ""):
                raise ValueError(
                    "env.no_mutations=True conflicts with env.mutation_weights_json"
                )
            ued_kwargs["mutation_weights"] = {"perturb_difficulty": 1.0}
        if getattr(args, "no_adaptive_replay", False):
            ued_kwargs["adaptive_replay"] = False
        ued_cfg = UEDConfig(**ued_kwargs)

        # Mirror main()'s ordering: build the bridge WITHOUT starting async,
        # preload the buffer, build the static env_pool (dedupes against the
        # preloaded buffer), THEN start the async producer seeded with the pool's
        # standing inventory.
        bridge = cls(catalog, args.output_dir, args, config=ued_cfg,
                     start_async_pool=False)
        rollout_cfg = _g("rollout")
        bridge.expected_group_size = int(
            getattr(rollout_cfg, "n", 0) or 0
        )
        if (
            ued_cfg.curriculum_score_mode in {
                "binary_frontier",
                "group_informativeness",
                "dense_competence_frontier",
            }
            and bridge.expected_group_size <= 1
        ):
            raise ValueError(
                "completion-frontier scoring requires env.rollout.n > 1 so mixed "
                "success/failure groups are identifiable"
            )
        # Seed the PLR buffer from the curated disk pool so propose() REPLAYS the
        # SFT-aligned levels instead of generating a fresh env every round.
        bridge._preload_pool()
        if bridge.curriculum_mode == "simple_path":
            bridge._configure_simple_path_inventory()
        # Static pre-generated env pool for 'new' proposals (train_swift:1820-1865);
        # reused WITH replacement when args.env_pool_resample (no exhaustion).
        bridge.env_pool = bridge._build_env_pool()
        sampling_strategy = str(
            getattr(args, "sampling_strategy", "curriculum")
        )
        if sampling_strategy not in {"curriculum", "random_pool"}:
            raise ValueError(
                "env.sampling_strategy must be curriculum or random_pool, "
                f"got {sampling_strategy!r}"
            )
        if sampling_strategy == "random_pool":
            if bridge.curriculum_mode != "adaptive":
                raise ValueError(
                    "random_pool sampling requires adaptive curriculum_mode"
                )
            if not bridge.env_pool:
                raise ValueError(
                    "random_pool sampling requires a non-empty immutable env_pool"
                )
            if bool(getattr(args, "plr_perp", True)):
                raise ValueError(
                    "random_pool sampling requires env.plr_perp=False so sampled "
                    "rows receive policy gradients"
                )
            if int(getattr(args, "async_pool_workers", 0) or 0) != 0:
                raise ValueError(
                    "random_pool sampling forbids async generation workers"
                )
        bridge._ensure_async_pool()
        # #1 upfront scoring: queue the preloaded levels for score_only seeding so
        # the curriculum has per-level regret from the first regret-prioritized
        # round (mirrors v3's lr=0 warmup). Disable with +env.upfront_score=False.
        if (
            bridge.curriculum_mode == "adaptive"
            and _as_bool(_g("upfront_score", True))
        ):
            bridge._build_warmup_queue()
        elif bridge.curriculum_mode == "simple_path":
            print(
                "[UEDBridge] simple_path curriculum: skip PLR upfront scoring; "
                "train directly with uniform categories and staged task paths"
            )
        return bridge

    @classmethod
    def _disabled(cls) -> "UEDBridge":
        """A no-op bridge: propose_env_kwargs -> None, report_from_batch -> {}."""
        obj = cls.__new__(cls)
        obj._enabled = False
        obj.teacher = None
        obj.async_pool = None
        obj._owns_async_pool = False
        obj._lock = threading.RLock()
        # Keep the no-op object internally complete for genuinely non-AppGen
        # callers.  AppGen construction failures are fail-closed in from_config.
        obj._sft_goal_index = {}
        obj._preload_ui_paths = set()
        obj._heldout_rows_cache = []
        obj.expected_group_size = 0
        obj.curriculum_mode = "adaptive"
        obj._simple_curriculum_step = 0
        return obj

    def _simple_path_stage(self) -> int:
        if self.curriculum_mode != "simple_path":
            return 0
        raw_stage = (
            self._simple_curriculum_step
            // self.teacher.config.simple_path_stage_steps
        )
        cfg = self.teacher.config
        max_stage = (
            cfg.simple_path_end - cfg.simple_path_start
            + cfg.simple_path_increment - 1
        ) // cfg.simple_path_increment
        return min(raw_stage, max_stage)

    def _simple_path_ceiling(self) -> int:
        if self.curriculum_mode != "simple_path":
            return 0
        cfg = self.teacher.config
        return min(
            cfg.simple_path_end,
            cfg.simple_path_start
            + self._simple_path_stage() * cfg.simple_path_increment,
        )

    def _configure_simple_path_inventory(self) -> None:
        """Build and validate the exact per-stage level inventory.

        Category-uniform rows and a real easy-to-hard schedule are jointly
        possible only if every category has at least one task in every active
        path band. Validate that complete Cartesian contract at startup and
        install a stage-specific level gate; never silently reuse an easier
        task when the declared frontier advances.
        """
        if self.curriculum_mode != "simple_path":
            return
        cfg = self.teacher.config
        stage_count = (
            (cfg.simple_path_end - cfg.simple_path_start
             + cfg.simple_path_increment - 1)
            // cfg.simple_path_increment
            + 1
        )
        lengths_by_level: dict[str, tuple[int, ...]] = {}
        for record in self.teacher.buffer.values():
            if not record.ui_path:
                continue
            tasks = self._load_tasks(record.ui_path)
            lengths = tuple(
                len(task.get("transitions") or [])
                for task in tasks
                if len(task.get("transitions") or []) > 0
            )
            if lengths:
                lengths_by_level[record.level_id] = lengths

        stage_levels: dict[int, set[str]] = {}
        stage_counts: dict[int, dict[str, int]] = {}
        for stage in range(stage_count):
            ceiling = min(
                cfg.simple_path_end,
                cfg.simple_path_start + stage * cfg.simple_path_increment,
            )
            lower = (
                max(1, ceiling - cfg.simple_path_window + 1)
                if cfg.simple_path_window > 0
                else 1
            )
            eligible = {
                record.level_id
                for record in self.teacher.buffer.values()
                if any(
                    lower <= length <= ceiling
                    for length in lengths_by_level.get(record.level_id, ())
                )
            }
            by_category = {category: 0 for category in self.teacher.categories}
            for level_id in eligible:
                record = self.teacher.buffer[level_id]
                by_category[record.category] = by_category.get(record.category, 0) + 1
            missing = [
                category
                for category in self.teacher.categories
                if by_category.get(category, 0) <= 0
            ]
            if missing:
                raise ValueError(
                    "simple_path preload coverage failure: every category needs "
                    f"a verified task in band {lower}..{ceiling}; "
                    f"stage={stage} missing={missing}"
                )
            stage_levels[stage] = eligible
            stage_counts[stage] = by_category

        self._simple_level_ids_by_stage = stage_levels
        self._simple_band_counts_by_stage = stage_counts
        self.teacher.set_simple_eligible_levels(stage_levels[0])
        print(
            "[UEDBridge] simple_path inventory: "
            f"stages={stage_count} stage0_levels={len(stage_levels[0])} "
            f"per_stage_category_counts={stage_counts}"
        )

    @staticmethod
    def _sft_user_goal(row: Mapping[str, Any]) -> str:
        """Extract the exact goal text seen by SFT, without its prompt wrapper."""
        messages = row.get("messages") or []
        for message in messages if isinstance(messages, list) else []:
            if not isinstance(message, Mapping) or message.get("role") != "user":
                continue
            content = message.get("content", "")
            if isinstance(content, list):
                content = " ".join(
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, Mapping) and part.get("text")
                )
            text = str(content or "").strip()
            if text.startswith("<image>"):
                text = text[len("<image>"):].strip()
            if text.startswith("Goal:"):
                text = text[len("Goal:"):].strip()
            # Later teacher-forced rows append inline action history. The goal
            # preceding it is still byte-identical to the seed user turn.
            history_marker = " History:"
            if history_marker in text:
                text = text.split(history_marker, 1)[0].rstrip()
            if text:
                return text
        return str(row.get("task") or "").strip()

    @classmethod
    def _load_sft_goal_index(
        cls, path: str | Path | None
    ) -> dict[tuple[str, str, str, str], str]:
        """Index SFT goals by stable preload task identity.

        Ambiguous identities fail closed: if equally preferred source rows carry
        different goals, that key is omitted instead of guessing.
        """
        if not str(path or "").strip():
            return {}
        dataset_path = Path(str(path))
        try:
            payload = json.loads(dataset_path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(
                f"[UEDBridge] SFT goal dataset unavailable at {dataset_path}: "
                f"{type(exc).__name__}: {exc}"
            )
            return {}
        if isinstance(payload, list):
            rows = payload
        elif isinstance(payload, dict):
            rows = next(
                (value for value in payload.values() if isinstance(value, list)),
                [],
            )
        else:
            rows = []

        chosen: dict[tuple[str, str, str, str], tuple[int, str]] = {}
        ambiguous: set[tuple[str, str, str, str]] = set()
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            env_name = Path(str(row.get("env_dir") or "")).name
            task_id = str(row.get("task_id") or "")
            start_page = str(row.get("start_page") or "")
            target_page = str(row.get("target_page") or "")
            if not all((env_name, task_id, start_page, target_page)):
                continue
            goal = cls._sft_user_goal(row)
            if not goal:
                continue
            key = (env_name, task_id, start_page, target_page)
            step_value = row.get("step", 0)
            priority = 0 if str(step_value or 0).strip() == "0" else 1
            previous = chosen.get(key)
            if previous is None or priority < previous[0]:
                chosen[key] = (priority, goal)
                ambiguous.discard(key)
            elif priority == previous[0] and goal != previous[1]:
                ambiguous.add(key)
        for key in ambiguous:
            chosen.pop(key, None)
        index = {key: value for key, (_priority, value) in chosen.items()}
        print(
            "[UEDBridge] SFT goal index: "
            f"{len(index)} identities from {dataset_path} "
            f"(ambiguous_dropped={len(ambiguous)})"
        )
        return index

    def _preload_pool(self) -> int:
        """Register ``args.preload_envs`` into the PLR buffer so ``propose()`` can
        REPLAY the curated (SFT-aligned) pool. Mirrors train_swift.main:1753-1813
        (that loop is only reachable from main); additive — reuses train_swift/src
        helpers, no train_swift edit. Without this the teacher buffer is empty ->
        warm=False -> _propose_random (new generation) every round
        (ued_teacher.py:319-320), so the curriculum never replays the pool.
        """
        preload = getattr(self.args, "preload_envs", None)
        if not preload:
            return 0
        from src.catalog import resolve_category_paths_or_raise
        from src.simulator_audit import measured_difficulty_from_ui
        try:
            from train_swift import _env_matches_launcher
        except Exception:  # gen stack absent -> accept all (page-only launcher)
            def _env_matches_launcher(ui, mode):  # type: ignore
                return True

        roots = [
            Path(part)
            for part in str(preload).split(os.pathsep)
            if part.strip()
        ]
        if not roots:
            return 0
        launcher = str(getattr(self.args, "launcher", "none"))
        seed_manifest_value = str(
            getattr(self.args, "preload_seed_manifest", "") or ""
        ).strip()
        allowed_seed_paths: set[str] | None = None
        seed_manifest_digest = "not_requested"
        if seed_manifest_value:
            seed_manifest_path = Path(seed_manifest_value)
            seed_manifest_bytes = seed_manifest_path.read_bytes()
            seed_manifest_digest = hashlib.sha256(seed_manifest_bytes).hexdigest()
            seed_manifest = json.loads(seed_manifest_bytes)
            entries = seed_manifest.get("environments", [])
            expected_count = int(seed_manifest.get("expected_environment_count", -1))
            if not isinstance(entries, list) or len(entries) != expected_count:
                raise ValueError(
                    "invalid preload seed manifest count: "
                    f"entries={len(entries) if isinstance(entries, list) else 'invalid'} "
                    f"expected={expected_count}"
                )
            allowed_seed_paths = {
                os.path.realpath(str(entry["path"]))
                for entry in entries
                if isinstance(entry, Mapping) and entry.get("path")
            }
            if len(allowed_seed_paths) != expected_count:
                raise ValueError("preload seed manifest contains duplicate/missing paths")
            if expected_count != int(self.teacher.config.warmup_levels):
                raise ValueError(
                    "preload seed manifest count must equal warmup_levels: "
                    f"manifest={expected_count} "
                    f"warmup={self.teacher.config.warmup_levels}"
                )
        count = 0
        rejected_invalid_envs = 0
        seen_ui_paths: set[str] = set()
        sft_goal_candidates = 0
        sft_goal_matches = 0
        preload_candidates: list[
            tuple[Path, dict[str, Any], str, tuple[str, ...]]
        ] = []
        with self._lock:
            for root in roots:
                for ui_path in sorted(root.rglob("ui_structure.json")):
                    real_ui_path = os.path.realpath(str(ui_path))
                    if real_ui_path in seen_ui_paths:
                        continue
                    if (
                        allowed_seed_paths is not None
                        and real_ui_path not in allowed_seed_paths
                    ):
                        continue
                    try:
                        ui = json.loads(ui_path.read_text(encoding="utf-8"))
                    except Exception:
                        continue
                    if not ui.get("tasks") or not _env_matches_launcher(ui, launcher):
                        continue
                    action_issues = _verified_task_action_issues(ui)
                    if action_issues:
                        rejected_invalid_envs += 1
                        print(
                            "[UEDBridge] drop invalid preload environment "
                            f"{ui_path}: issues={action_issues[:8]}"
                        )
                        continue
                    seen_ui_paths.add(real_ui_path)
                    parts = ui_path.parent.relative_to(root).parts
                    preload_candidates.append((ui_path, ui, real_ui_path, parts))

            preload_categories = resolve_category_paths_or_raise(
                self.catalog,
                ((ui_path, parts) for ui_path, _ui, _real, parts in preload_candidates),
                context="UEDBridge preload environment scan",
            )
            for (ui_path, ui, real_ui_path, _parts), category in zip(
                preload_candidates, preload_categories
            ):
                self._preload_ui_paths.add(real_ui_path)
                if self._sft_goal_index:
                    env_name = ui_path.parent.name
                    for task in ui.get("tasks", []) or []:
                        path = task.get("path", []) or []
                        task_id = str(task.get("id") or "")
                        if len(path) < 2 or not task_id:
                            continue
                        sft_goal_candidates += 1
                        identity = (
                            env_name,
                            task_id,
                            str(path[0]),
                            str(path[-1]),
                        )
                        if identity in self._sft_goal_index:
                            sft_goal_matches += 1
                cfg_diff = ((ui.get("app") or {}).get("difficulty")
                            or ui.get("difficulty") or {})
                md = measured_difficulty_from_ui(ui)
                difficulty = {
                    "avg_elements_per_page": int(cfg_diff.get(
                        "avg_elements_per_page", md["avg_elements_per_page"])),
                    "task_count": int(cfg_diff.get("task_count", md["task_count"])),
                    "max_task_path": int(cfg_diff.get(
                        "max_task_path", md["max_task_path"])),
                }
                self.teacher.register_env(
                    env_id=self.teacher._new_level_id(category),
                    category=category,
                    difficulty=difficulty,
                    ui_structure_path=str(ui_path),
                )
                count += 1
        if allowed_seed_paths is not None:
            missing = sorted(allowed_seed_paths - seen_ui_paths)
            if missing:
                raise FileNotFoundError(
                    f"preload seed manifest paths not loaded: {missing[:8]}"
                )
        print(
            f"[UEDBridge] preloaded {count} envs into PLR buffer from "
            f"{','.join(str(root) for root in roots)} "
            f"seed_manifest={seed_manifest_value or 'none'} "
            f"seed_manifest_sha256={seed_manifest_digest} "
            f"invalid_envs_dropped={rejected_invalid_envs}"
        )
        if self._sft_goal_index:
            print(
                "[UEDBridge] preload SFT goal coverage: "
                f"{sft_goal_matches}/{sft_goal_candidates} task identities"
            )
        return count

    def _build_env_pool(self) -> list[tuple]:
        """Load ``args.env_pool`` into the (category, env_dir, ui_path, round,
        bucket) 5-tuple list materialize_proposals reuses on 'new' proposals —
        mirrors train_swift.main:1820-1865 byte-for-byte. Dedupes against the
        already-preloaded PLR buffer (so a level isn't both replayed and pooled).
        Returns [] when --env-pool is unset. The strict_simulator_quality gate is
        omitted (v3 does not pass --strict-simulator-quality, so it is a no-op)."""
        pool_dir = getattr(self.args, "env_pool", None)
        if not pool_dir:
            return []
        import re as _re
        from src.catalog import resolve_category_paths_or_raise
        try:
            from train_swift import _difficulty_bucket, _env_matches_launcher
        except Exception as exc:  # gen stack absent -> no pool reuse
            print(f"[UEDBridge] env_pool helpers unavailable ({exc}); env_pool disabled")
            return []

        # A colon-separated list lets one logical GRPO new-level pool combine
        # the original generated pool with generated levels that were
        # previously misclassified under preload_v5/easy and /uniform.
        pool_roots = [
            Path(part)
            for part in str(pool_dir).split(os.pathsep)
            if part.strip()
        ]
        if not pool_roots:
            return []
        launcher = str(getattr(self.args, "launcher", "none"))
        buffer_ui_paths = {
            rec.ui_path for rec in self.teacher.buffer.values() if rec.ui_path
        }
        env_pool: list[tuple] = []
        rejected_invalid_envs = 0
        seen_ui_paths: set[str] = set()
        pool_candidates: list[
            tuple[Path, Path, str, dict[str, Any], tuple[str, ...]]
        ] = []
        for pool_root in pool_roots:
            for ui_path in sorted(pool_root.rglob("ui_structure.json")):
                ui_path_str = str(ui_path)
                if ui_path_str in buffer_ui_paths or ui_path_str in seen_ui_paths:
                    continue
                env_dir = ui_path.parent
                try:
                    ui = json.loads(ui_path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if not ui.get("tasks") or not _env_matches_launcher(ui, launcher):
                    continue
                action_issues = _verified_task_action_issues(ui)
                if action_issues:
                    rejected_invalid_envs += 1
                    print(
                        "[UEDBridge] drop invalid pool environment "
                        f"{ui_path}: issues={action_issues[:8]}"
                    )
                    continue
                rel = env_dir.relative_to(pool_root)
                pool_candidates.append(
                    (ui_path, env_dir, ui_path_str, ui, rel.parts)
                )
                seen_ui_paths.add(ui_path_str)

        pool_categories = resolve_category_paths_or_raise(
            self.catalog,
            (
                (ui_path, parts)
                for ui_path, _env_dir, _path, _ui, parts in pool_candidates
            ),
            context="UEDBridge new-level environment-pool scan",
        )
        for (ui_path, env_dir, ui_path_str, ui, _parts), category in zip(
            pool_candidates, pool_categories
        ):
            pool_round = -1
            m = _re.search(r"_r(\d+)", env_dir.name)
            if m:
                pool_round = int(m.group(1))
            _mtp = int(((ui.get("difficulty") or {}).get("max_task_path") or 0) or 0)
            if not _mtp:
                _t0 = (ui.get("tasks") or [{}])[0]
                _mtp = len(_t0.get("transitions") or []) or 1
            bucket = _difficulty_bucket({"max_task_path": _mtp})
            env_pool.append((category, env_dir, ui_path_str, pool_round, bucket))
        self.teacher.rng.shuffle(env_pool)
        print(f"[UEDBridge] env_pool: {len(env_pool)} pre-generated envs for "
              f"'new' proposals from {','.join(str(r) for r in pool_roots)} "
              f"(resample={bool(getattr(self.args, 'env_pool_resample', False))}) "
              f"invalid_envs_dropped={rejected_invalid_envs}")
        return env_pool

    def _select_tasks_for_level(
        self,
        env_id: str,
        tasks: Sequence[Mapping[str, Any]],
        *,
        row_budget: int | None = None,
    ) -> list[Mapping[str, Any]]:
        """Select tasks for one materialized level.

        Legacy one-task mode and capped all-task mode both use a deterministic,
        seed-keyed permutation whose cursor advances on every visit.  Repeated
        replay visits therefore cover tasks without consuming ``teacher.rng``.
        The cursor is bridge state saved beside the teacher, so task fan-out
        cannot change the PLR proposal sequence and resumes exactly.
        """
        task_list = list(tasks)
        if not task_list:
            return []

        if self.curriculum_mode == "simple_path":
            # One row per selected category is required for exact row-level
            # category uniformity.  The active band moves from short to long
            # declared transition paths independently of actor reward choice.
            cap = 1
        elif not self.all_tasks_per_level:
            cap = 1
        elif self.tasks_per_level <= 0:
            return task_list
        else:
            cap = min(self.tasks_per_level, len(task_list))
        if row_budget is not None:
            cap = min(cap, max(0, int(row_budget)))
        if cap <= 0:
            return []

        level_key = str(env_id)

        def _seeded_key(item: tuple[int, Mapping[str, Any]]) -> tuple[str, str, int]:
            idx, task = item
            task_id = str(task.get("task_id", idx))
            payload = (
                f"{self._task_rotation_seed}\0{level_key}\0{task_id}"
            ).encode("utf-8")
            return hashlib.sha256(payload).hexdigest(), task_id, idx

        if self.curriculum_mode == "simple_path":
            cfg = self.teacher.config
            stage = self._simple_path_stage()
            ceiling = self._simple_path_ceiling()
            window = cfg.simple_path_window
            lengths = [len(task.get("transitions") or []) for task in task_list]
            if window > 0:
                lower = max(1, ceiling - window + 1)
                eligible = [
                    (idx, task)
                    for idx, task in enumerate(task_list)
                    if lower <= lengths[idx] <= ceiling
                ]
            else:
                eligible = [
                    (idx, task)
                    for idx, task in enumerate(task_list)
                    if 0 < lengths[idx] <= ceiling
                ]
            if not eligible:
                # Stage inventory preflight guarantees a task in the exact
                # active band. Returning no row is a fail-closed guard for a
                # file modified after startup.
                return []
            ordered = [
                task
                for idx, task in sorted(
                    eligible,
                    key=lambda item: (
                        lengths[item[0]],
                        *_seeded_key(item),
                    ),
                )
            ]
            # Each difficulty stage owns an independent cursor, so advancing
            # the frontier starts at the shortest member of the new band.
            level_key = f"{level_key}\0simple_stage={stage}"
        else:
            ordered = [
                task
                for _idx, task in sorted(enumerate(task_list), key=_seeded_key)
            ]

        cursor = self._task_rotation_cursors.get(level_key, 0) % len(ordered)
        selected = [ordered[(cursor + offset) % len(ordered)] for offset in range(cap)]
        self._task_rotation_cursors[level_key] = (cursor + cap) % len(ordered)
        return selected

    def _build_warmup_queue(self) -> int:
        """#1 upfront scoring: enumerate ALL preloaded, never-scored levels (buffer
        items with rec.ui_path and n_visits==0 — same filter as v3
        train_swift.py:1891-1898) into score_only env_kwargs rows, stashed on
        self._warmup_rows. propose_env_kwargs() then serves these FIRST (all tasks
        per level when all_tasks_per_level=True; score_only=True so no policy
        gradient), reusing the normal
        rollout+report pipeline to seed each level's PLR regret before the
        curriculum prioritizes. Resume-safe: report_result bumps n_visits>0, so a
        restarted job (after teacher.load) re-queues only the still-unscored levels.
        """
        # patch_verl_agent calls this immediately after bridge.load().  New
        # checkpoints already carry the exact unconsumed queue, so retain it
        # instead of selecting/advancing a second time.  Legacy teacher-only
        # checkpoints fall through and rebuild from n_visits as before.
        if getattr(self, "_restored_warmup_queue", False):
            self._restored_warmup_queue = False
            groups = getattr(self, "_warmup_groups", [])
            rows = getattr(self, "_warmup_rows", [])
            return sum(len(group) for group in groups) + len(rows)

        rows: list[dict[str, Any]] = []
        groups: list[list[dict[str, Any]]] = []
        with self._lock:
            for eid, rec in self.teacher.buffer.items():
                if not getattr(rec, "ui_path", None) or getattr(rec, "n_visits", 0) != 0:
                    continue
                tasks = self._load_tasks(rec.ui_path)
                if not tasks:
                    continue
                selected_tasks = self._select_tasks_for_level(eid, tasks)
                env_rows = []
                for task in selected_tasks:
                    env_rows.append(self._env_kwargs_row(
                        env_id=eid,
                        category=str(rec.category),
                        ui_path=rec.ui_path,
                        task=task,
                        # A never-scored preload is evaluation-only on its first
                        # visit.  Keep the same strict invariant as the lazy path:
                        # only a previously reported level may be called replay.
                        mode="new",
                        score_only=bool(getattr(self.args, "plr_perp", True)),
                        is_warmup=True,
                    ))
                if self.all_tasks_per_level:
                    groups.append(env_rows)
                else:
                    rows.extend(env_rows)
        self._warmup_groups = groups
        self._warmup_rows = rows
        if self.all_tasks_per_level and self.tasks_per_level > 0:
            task_mode = f"up to {self.tasks_per_level} rotating tasks"
        else:
            task_mode = "all tasks" if self.all_tasks_per_level else "one task"
        n_rows = sum(len(g) for g in groups) if self.all_tasks_per_level else len(rows)
        print(f"[UEDBridge] warmup: {n_rows} preloaded task rows queued for "
              f"upfront score_only seeding ({task_mode} per level)")
        return n_rows

    # ── proposal → materialization → env_kwargs ──────────────────────

    def _random_pool_proposal(
        self, excluded_ui_paths: set[str]
    ) -> dict[str, Any]:
        """Sample one immutable AppGen pool member, uniformly and reproducibly.

        Sampling is without replacement inside a trainer round and with
        replacement across rounds. It uses the persisted teacher RNG and never
        consults reward, PLR score, staleness, UCB, replay, or generation.
        """
        candidates = [
            entry
            for entry in (self.env_pool or [])
            if str(entry[2]) not in excluded_ui_paths
        ]
        if not candidates:
            raise RuntimeError(
                "random_pool exhausted within one round; reduce levels_per_round "
                "or provide more immutable AppGen environments"
            )
        category, _env_dir, ui_path_text, _pool_round, _bucket = (
            self.teacher.rng.choice(candidates)
        )
        ui_path = Path(ui_path_text)
        try:
            ui = json.loads(ui_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(
                f"random_pool member is unreadable: {ui_path}"
            ) from exc
        from src.simulator_audit import measured_difficulty_from_ui

        cfg_diff = (
            (ui.get("app") or {}).get("difficulty")
            or ui.get("difficulty")
            or {}
        )
        measured = measured_difficulty_from_ui(ui)
        difficulty = {
            "avg_elements_per_page": int(
                cfg_diff.get(
                    "avg_elements_per_page",
                    measured["avg_elements_per_page"],
                )
            ),
            "task_count": int(
                cfg_diff.get("task_count", measured["task_count"])
            ),
            "max_task_path": int(
                cfg_diff.get("max_task_path", measured["max_task_path"])
            ),
        }
        env_id = self.teacher._new_level_id(str(category))
        self.teacher.register_env(
            env_id=env_id,
            category=str(category),
            difficulty=difficulty,
            ui_structure_path=str(ui_path),
        )
        excluded_ui_paths.add(str(ui_path))
        return {
            "mode": "new",
            "category": str(category),
            "category_name": self.teacher._category_label.get(
                str(category), str(category)
            ),
            "difficulty": difficulty,
            "env_id": env_id,
            "ui_structure_path": str(ui_path),
            "sampling_strategy": "random_pool",
        }

    def heldout_env_kwargs(self, n):
        """Validation rows from HELDOUT_ENVS (unseen eval envs), deterministic
        order, cycled to length n. Teacher/report never sees these rows (the
        report path is fit-only), so the curriculum is never polluted."""
        import os as _os, glob as _glob
        root = _os.environ.get("HELDOUT_ENVS", "").strip()
        if not root:
            return None
        if not hasattr(self, "_heldout_rows_cache"):
            rows = []
            for ui in sorted(_glob.glob(_os.path.join(root, "**", "ui_structure.json"), recursive=True)):
                ui_path = Path(ui)
                env_name = ui_path.parent.name
                # eval_v1_30 is laid out as <root>/<split>/<category>/<app>/
                # ui_structure.json. Preserve category on every held-out row
                # so validation can report exact successes/denominator per
                # category rather than only one pooled number.
                try:
                    relative_parts = ui_path.relative_to(Path(root)).parts
                except ValueError:
                    relative_parts = ()
                category = (
                    str(relative_parts[-3])
                    if len(relative_parts) >= 4
                    else str(ui_path.parent.parent.name or "unknown")
                )
                for task in (self._load_tasks(ui_path) or []):
                    rows.append({
                        "env_id": f"heldout_{env_name}",
                        "ui_structure_path": str(ui_path),
                        "start_page": task["start_page"],
                        "target_page": task["target_page"],
                        "target_state": task["target_state"],
                        "task_description": task["task_description"],
                        "mode": "heldout",
                        "score_only": True,
                        "ued_category": category,
                        "ued_warmup": False,
                        "ued_task_length": len(task.get("transitions") or []),
                        "transitions": task["transitions"],
                    })
            self._heldout_rows_cache = rows
            print(f"[UEDBridge] held-out val set: {len(rows)} tasks from {root}")
        rows = self._heldout_rows_cache
        if not rows:
            return None
        # Cursor-based chunking: with data.val_batch_size < len(rows) the val
        # dataloader delivers ordered chunks (drop_last=False), and advancing a
        # cursor keeps exact once-per-round task coverage. When n == len(rows)
        # (the historical single-batch path) the cursor wraps to 0 every call,
        # preserving the old behavior bit-for-bit.
        start = getattr(self, "_heldout_cursor", 0)
        out = [rows[(start + i) % len(rows)] for i in range(n)]
        self._heldout_cursor = (start + n) % len(rows)
        return out

    def propose_env_kwargs(
        self, n: int, *, round_idx: int | None = None
    ) -> list[dict[str, Any]]:
        """Propose, materialize, and expand into per-task env_kwargs dicts.

        ``n`` is the number of DATASET ROWS verl expects (== len(gen_batch),
        the train_batch_size). We return EXACTLY n dicts. In the main all-task
        recipe, one selected level expands to all task rows in its
        ui_structure.json, and each row becomes one uid group after verl's
        repeat(interleave=True) (rollout_loop.py:504,316-320). A variable-length
        array would crash DataProto.check_consistency (protocol.py:327), so any
        unused row budget is filled with ued_pad rows that are ignored by report
        and masked out of actor loss.

        Returns a list of n dicts matching the env_kwargs SCHEMA, or None when
        this bridge is disabled (patch P2b then leaves gen_batch untouched =
        UED-off / stock-verl / fixed-dataset path).
        """
        if not getattr(self, "_enabled", True):
            return None
        if round_idx is None:
            round_idx = self.round_idx
        n = max(0, int(n))
        # Some legacy warmup tests/checkpoints construct a bridge shell without
        # running __init__. Missing metadata is therefore the historical
        # adaptive mode, never an implicit opt-in to simple_path.
        curriculum_mode = str(
            getattr(self, "curriculum_mode", "adaptive")
        )

        if n == 0:
            return []

        if curriculum_mode == "simple_path":
            stage_levels = getattr(self, "_simple_level_ids_by_stage", None)
            if not isinstance(stage_levels, dict):
                raise RuntimeError(
                    "simple_path inventory was not configured before rollout"
                )
            stage = self._simple_path_stage()
            eligible = stage_levels.get(stage)
            if not eligible:
                raise RuntimeError(
                    f"simple_path has no validated inventory for stage={stage}"
                )
            self.teacher.set_simple_eligible_levels(set(eligible))

        # One call corresponds to one trainer round.  Successful score-only
        # reports already clear their reservation; this also releases any level
        # left pending by an interrupted/non-finite previous rollout.
        self.teacher.clear_pending_scores()

        # ── #1 Upfront scoring warmup ──────────────────────────────────────
        # Serve the preloaded levels FIRST as score_only rows (no policy gradient,
        # via the P2c advantage-zeroing) so the NORMAL rollout+report pipeline
        # scores every curated level and seeds its PLR regret BEFORE the regret-
        # prioritized curriculum begins — the verl-side equivalent of v3's lr=0
        # warmup (train_swift.py:1880-1969), reusing the training loop instead of a
        # bespoke scoring phase. Drains after ceil(N_preloaded / n) iterations,
        # after which report_result has bumped each level's n_visits>0 (resume-safe).
        wg = (
            getattr(self, "_warmup_groups", None)
            if curriculum_mode == "adaptive"
            else None
        )
        if self.all_tasks_per_level and wg:
            with self._lock:
                batch: list[dict[str, Any]] = []
                target_levels = max(1, self.levels_per_round)
                n_levels = 0
                while wg and n_levels < target_levels:
                    group = wg[0]
                    if len(group) > n:
                        raise ValueError(
                            "all_tasks_per_level warmup row budget too small: "
                            f"one level has {len(group)} tasks but n={n}."
                        )
                    if batch and len(batch) + len(group) > n:
                        break
                    batch.extend(group)
                    del wg[0]
                    n_levels += 1
            if batch:
                while len(batch) < n:
                    batch.append(self._pad_row())
                return batch[:n]

        wq = (
            getattr(self, "_warmup_rows", None)
            if curriculum_mode == "adaptive"
            else None
        )
        if wq:
            with self._lock:
                batch = wq[:n]
                del wq[:n]
            if batch:
                while len(batch) < n:  # cycle-pad the final partial batch to n
                    batch.append(self._pad_row())
                return batch[:n]

        _, materialize_proposals = _gen()

        # EXACTLY n rows. Legacy mode: one env_kwargs row == one level == one
        # chosen task. Main recipe: propose `levels_per_round` levels and expand
        # each selected level to ALL of its task rows, so the UED score is the
        # mean task learnability of the level rather than a sampled-task proxy.
        rows: list[dict[str, Any]] = []
        random_pool_paths: set[str] = set()
        sampling_strategy = str(
            getattr(self.args, "sampling_strategy", "curriculum")
        )
        with self._lock:
            attempts = 0
            simple_mode = curriculum_mode == "simple_path"
            target_levels = (
                n
                if simple_mode
                else (
                    max(1, self.levels_per_round)
                    if self.all_tasks_per_level
                    else n
                )
            )
            materialized_levels = 0
            max_attempts = max(target_levels, n) * 6 + 16
            while (
                (
                    materialized_levels < target_levels
                    and (self.tasks_per_level <= 0 or len(rows) < n)
                    if self.all_tasks_per_level and not simple_mode
                    else len(rows) < n
                )
                and attempts < max_attempts
            ):
                attempts += 1
                if sampling_strategy == "random_pool":
                    proposal = self._random_pool_proposal(random_pool_paths)
                else:
                    proposal = self.teacher.propose()
                mode = proposal.get("mode", "new")
                transactional_new = mode not in {"replay", "simple"}
                if mode == "replay":
                    replay_record = self.teacher.buffer.get(proposal.get("env_id"))
                    if replay_record is None or replay_record.n_visits <= 0:
                        raise RuntimeError(
                            "strict PLR-perp violation: unscored level proposed "
                            f"for replay env_id={proposal.get('env_id')!r}"
                        )
                # Materialize REGISTERS the env into the teacher buffer
                # internally (train_swift.py:807/:826/:849/:879) and pops the
                # async pool — the bridge must NOT register again.
                materialized = materialize_proposals(
                    [proposal],
                    self.catalog,
                    self.output_dir,
                    self.teacher,
                    self.args,
                    round_idx=round_idx,
                    env_pool=self.env_pool,
                    async_pool=self.async_pool,
                )
                for env_id, env_dir in materialized:
                    ui_path = Path(env_dir) / "ui_structure.json"
                    tasks = self._load_tasks(ui_path)
                    if not tasks:
                        if transactional_new:
                            self.teacher.cancel_generated_env(env_id)
                            self.teacher.discard_unscored_env(env_id)
                        continue
                    selected_tasks = self._select_tasks_for_level(
                        env_id,
                        tasks,
                        row_budget=(
                            n - len(rows)
                            if (
                                self.all_tasks_per_level
                                and not simple_mode
                                and self.tasks_per_level > 0
                            )
                            else None
                        ),
                    )
                    if (
                        self.all_tasks_per_level
                        and not simple_mode
                        and len(rows) + len(selected_tasks) > n
                    ):
                        if transactional_new:
                            self.teacher.cancel_generated_env(env_id)
                            self.teacher.discard_unscored_env(env_id)
                        raise ValueError(
                            "all_tasks_per_level row budget too small: "
                            f"need at least {len(rows) + len(selected_tasks)} rows "
                            f"for {materialized_levels + 1} selected levels, got n={n}. "
                            "Increase train_data_size or lower levels_per_round."
                        )
                    # ``new`` still needs its transactional commit below, but
                    # simple_path deliberately trains on the materialized row
                    # immediately.  Keep the effective row mode separate from
                    # proposal mode so PLR-perp remains unchanged in adaptive.
                    effective_mode = "simple" if simple_mode else mode
                    level_rows = [
                        self._env_kwargs_row(
                            env_id=env_id,
                            category=str(proposal.get("category") or ""),
                            ui_path=ui_path,
                            task=task,
                            mode=effective_mode,
                            # Adaptive PLR-perp trains replay rows only. The
                            # simple curriculum and non-PLR arms train directly.
                            score_only=(
                                bool(getattr(self.args, "plr_perp", True))
                                and effective_mode not in {"replay", "simple"}
                            ),
                        )
                        for task in selected_tasks
                    ]
                    if not level_rows:
                        if transactional_new:
                            self.teacher.cancel_generated_env(env_id)
                            self.teacher.discard_unscored_env(env_id)
                        continue
                    if transactional_new:
                        # Commit the fixed new-generation category prior only
                        # after this level has at least one usable task row.
                        # Failed generation/invalid-task proposals consume no
                        # quota and are released below.
                        self.teacher.commit_generated_env(env_id)
                        self.teacher.mark_pending_score(env_id)
                    rows.extend(level_rows)
                    materialized_levels += 1
                    if (simple_mode or not self.all_tasks_per_level) and len(rows) >= n:
                        break
                if transactional_new:
                    # No-op after a successful commit; rollback when generation
                    # failed or materialized without a usable task.
                    self.teacher.cancel_generated_env(str(proposal["env_id"]))

        # Empty => NO level materialized across all attempts (buffer empty / every
        # propose+materialize failed). Returning [] would hand P2b a length-0
        # np.array that mismatches gen_batch width and crashes; return None so P2b
        # leaves gen_batch untouched (UED-off for this iteration) instead.
        if not rows:
            print("[UEDBridge] propose_env_kwargs: 0 levels materialized "
                  f"(n={n}); returning None (UED-off this iteration)")
            return None
        # Advance once per successful gradient-bearing trainer batch, never per
        # row. This makes the path schedule independent of batch width and of
        # score-only/failed materialization attempts.
        if curriculum_mode == "simple_path":
            self._simple_curriculum_step += 1

        # Pad to exactly n by cycling as inert rows. Padding is needed because
        # verl's DataProto width is fixed while selected envs have variable task
        # counts. These rows are marked ued_pad+score_only; patch_verl_agent masks
        # their actor loss and report_from_batch ignores them, so they only fill
        # the static batch shape.
        if len(rows) < n:
            while len(rows) < n:
                rows.append(self._pad_row())
        return rows[:n]

    @staticmethod
    def _env_kwargs_row(
        *,
        env_id: str,
        category: str,
        ui_path: str | Path,
        task: Mapping[str, Any],
        mode: str,
        score_only: bool,
        is_warmup: bool = False,
    ) -> dict[str, Any]:
        category = str(category or "").strip()
        if not category:
            raise ValueError(f"env_kwargs row has no canonical category: env_id={env_id!r}")
        # The curriculum manifest defines difficulty as the number of declared
        # task transitions, which is not necessarily len(path)-1 for stateful
        # or same-page actions.  Derive it here from the exact row payload.
        task_length = len(task.get("transitions") or [])
        if task_length <= 0:
            raise ValueError(
                f"env_kwargs row has invalid task transition length: "
                f"env_id={env_id!r} task_id={task.get('task_id')!r} "
                f"length={task_length}"
            )
        return {
            "env_id": env_id,
            # Immutable row-level category identity.  Observability must not
            # recover this later from the capacity-bounded teacher buffer: a
            # newly selected level may be evicted before the batch is reported.
            "ued_category": category,
            "ued_warmup": bool(is_warmup),
            "ued_task_length": task_length,
            "task_id": str(task["task_id"]),
            "ui_structure_path": str(ui_path),
            "start_page": task["start_page"],
            "target_page": task["target_page"],
            "target_state": task["target_state"],
            "task_description": task["task_description"],
            "mode": mode,
            "score_only": bool(score_only),
            "ued_pad": False,
            # GT transitions for dense reward + bounded competence
            # (the UED/PLR signal). See _load_tasks.
            "transitions": task["transitions"],
        }

    @staticmethod
    def _pad_row() -> dict[str, Any]:
        return {
            "env_id": None,
            "ued_category": "",
            "ued_warmup": False,
            "ued_task_length": 0,
            "task_id": "__ued_pad__",
            "ui_structure_path": "",
            "start_page": "",
            "target_page": "",
            "target_state": {},
            "task_description": "",
            "mode": "pad",
            "score_only": True,
            "ued_pad": True,
            "transitions": [],
        }

    def _load_tasks(self, ui_path: str | Path) -> list[dict[str, Any]]:
        """Read tasks from ui_structure.json, mirroring eval_appgen.load_tasks
        (:109-127) and swift_dataset_mobile (:81-130) byte-for-byte: a task is
        valid iff len(path) >= 2; start=path[0], target=path[-1]; description
        falls back to name; target_state is read only if present (else {}).
        """
        try:
            ui = json.loads(Path(ui_path).read_text(encoding="utf-8"))
        except Exception:
            return []
        # Reachability gate: a task whose target is graph-unreachable from its
        # start can NEVER be completed (measured: 2/739 pool tasks) — its rows
        # only inject guaranteed-zero rewards into GRPO groups. Same page-graph
        # the reward replay uses (src/swift_plugin_mobile._page_graph_distance).
        from src.swift_plugin_mobile import _page_graph_distance
        pages = ui.get("pages") or {}
        ui_path_obj = Path(ui_path)
        use_sft_goal = (
            bool(self._sft_goal_index)
            and os.path.realpath(str(ui_path_obj)) in self._preload_ui_paths
        )
        env_name = ui_path_obj.parent.name
        out: list[dict[str, Any]] = []
        for idx, task in enumerate(ui.get("tasks", []) or []):
            path = task.get("path", []) or []
            if len(path) < 2:
                continue
            task_id = str(task.get("id") or task.get("name") or f"task_{idx}")
            task_issues = [
                issue
                for issue in _verified_task_action_issues({"tasks": [task]})
                if issue[0] == task_id
            ]
            if task_issues:
                print(
                    "[UEDBridge] drop task with invalid verified actions "
                    f"{task_id} in {ui_path}: issues={task_issues[:8]}"
                )
                continue
            try:
                if _page_graph_distance(pages, path[0], path[-1]) is None:
                    print(f"[UEDBridge] drop unreachable task "
                          f"{task.get('id') or task.get('name')} in {ui_path}")
                    continue
            except Exception:
                pass  # never let the gate itself drop a valid task
            # Match the SFT goal exactly: every SFT/eval dataset builder feeds the
            # raw description through _to_instruction (strip 3rd-person prefix +
            # trailing "ends at <page>", capitalize). No-op on already-rewritten
            # app-named goals, but guarantees train==eval parity for UED-generated
            # / non-rewritten levels too.
            desc = _to_instruction(task.get("description", "") or task.get("name", ""))
            if use_sft_goal:
                desc = self._sft_goal_index.get(
                    (env_name, task_id, str(path[0]), str(path[-1])),
                    desc,
                )
            tstate = task.get("target_state")
            out.append(
                {
                    "task_id": task_id,
                    "task_name": task.get("name", ""),
                    "start_page": path[0],
                    "target_page": path[-1],
                    "task_description": desc,
                    # Default {} == "success requires only reaching target_page"
                    # (AppGenEnv.reset :526). Never invent a predicate.
                    "target_state": dict(tstate) if isinstance(tstate, dict) else {},
                    # GT transitions: needed by the worker for (a) the DENSE reward
                    # (_replay_and_score_steps_mobile, envs.py:232) and (b) the
                    # bounded UED competence signal (the GT pid path is start +
                    # every transition's "to"). Without this, dense reward is 0 and
                    # competence can't be computed.
                    "transitions": list(task.get("transitions") or []),
                }
            )
        return out

    # ── advantage → PLR score ────────────────────────────────────────

    def report(
        self,
        uid_to_envid: Mapping[str, str],
        advantages_grouped_by_uid: Mapping[str, Sequence[float]],
        rewards_grouped_by_uid: Mapping[str, Sequence[float]] | None = None,
        component_scores_grouped_by_uid: Mapping[str, Sequence[float]] | None = None,
        components_grouped_by_uid: Mapping[str, Mapping[str, Sequence[float]]] | None = None,
        uid_to_taskid: Mapping[str, str] | None = None,
        uid_is_pad: Mapping[str, bool] | None = None,
        completion_grouped_by_uid: Mapping[str, Sequence[float]] | None = None,
    ) -> dict[str, dict[str, float]]:
        """Score each level from this round's GRPO group advantages and feed PLR.

        ``uid_to_envid``: per-uid-group -> env_id of the level that produced it
        (the trainer re-attaches env_id onto the per-step batch alongside uid;
        env_kwargs SCHEMA carries env_id for exactly this).
        ``advantages_grouped_by_uid``: uid -> the rollout.n advantages of that
        group (one scalar per trajectory). For GiGPO step_advantage_w=0 the
        trajectory-level group advantage is broadcast onto every step, so a per-
        trajectory scalar per uid is the correct group.
        ``rewards_grouped_by_uid`` (optional): uid -> per-trajectory rewards; if
        omitted, mean_reward is taken from the advantage group only as a
        fallback (advantages are mean-centered, so this is 0 — pass rewards when
        the PLR reward EWMA matters; the regret signal does not need them).
        ``completion_grouped_by_uid`` (optional outside ``binary_frontier``):
        uid -> one verified ``complete_correct`` bit per trajectory.  Keeping
        these bits separate from raw actor rewards allows dense rewards to drive
        reward telemetry/EWMA without changing the completion frontier.

        In the historical mode, each uid group uses the same positive-advantage
        regret as train_swift.py:1544-1545:
            a_bar   = mean(group)
            pos_adv = mean(max(0, a - a_bar) for a in group)
        ``binary_frontier`` preserves the legacy ``4*p*(1-p)`` score.
        ``group_informativeness`` computes the normalized probability that a
        fresh fixed-size group contains both verified successes and failures,
        ``[1-p^G-(1-p)^G]/[1-2^(1-G)]``. Dense actor rewards and actor-
        advantage normalization cannot alter either curriculum utility.
        ``frontier_variance``
        uses dense episode rewards and computes
        :math:`4·Var(r)/R^2` (clipped to [0,1], with
        :math:`R=max(r)-min(r)`), so it is reward-scale aware while still bounded.
        We average task
        scores within a level and call
        teacher.report_result(env_id, mean_reward, category, learning_signal).
        Duplicate ued_pad rows are ignored.

        Returns {env_id: {mean_reward, learning_signal, n_groups}} for logging.
        """
        # Aggregate uid groups per env_id and task_id. A level can own several
        # task uids, and padding can duplicate a task; task-level averaging keeps
        # the level score equal to the mean over real tasks, not the mean over
        # row multiplicity.
        per_env_task_pos_advs: dict[str, dict[str, list[float]]] = {}
        per_env_task_component_advs: dict[str, dict[str, list[float]]] = {}
        per_env_task_rewards: dict[str, dict[str, list[float]]] = {}
        per_env_task_completions: dict[str, dict[str, list[float]]] = {}
        per_env_task_components: dict[str, dict[str, dict[str, list[float]]]] = {}

        for uid, env_id in uid_to_envid.items():
            if uid_is_pad is not None and bool(uid_is_pad.get(uid, False)):
                continue
            group = advantages_grouped_by_uid.get(uid)
            if not group:
                continue
            group = [float(a) for a in group]
            task_id = str(uid_to_taskid.get(uid, uid)) if uid_to_taskid else str(uid)
            reward_values: list[float] | None = None
            if rewards_grouped_by_uid is not None:
                rgrp = rewards_grouped_by_uid.get(uid)
                if rgrp:
                    reward_values = [float(r) for r in rgrp]
            completion_values: list[float] | None = None
            if completion_grouped_by_uid is not None:
                cgrp = completion_grouped_by_uid.get(uid)
                if cgrp:
                    completion_values = [float(value) for value in cgrp]

            if self.teacher.config.curriculum_score_mode in {
                "binary_frontier",
                "group_informativeness",
                "dense_competence_frontier",
            }:
                if not completion_values:
                    raise ValueError(
                        "binary_frontier curriculum scoring requires one verified "
                        f"complete_correct bit per trajectory for uid={uid!r}"
                    )
                if len(completion_values) != len(group):
                    raise ValueError(
                        "binary_frontier completion/advantage group-size mismatch: "
                        f"uid={uid!r}, completions={len(completion_values)}, "
                        f"advantages={len(group)}"
                    )
                if (
                    self.expected_group_size > 0
                    and len(group) != self.expected_group_size
                ):
                    raise ValueError(
                        "binary_frontier requires the configured fixed rollout "
                        f"group size G={self.expected_group_size}; uid={uid!r} "
                        f"has {len(group)} trajectories"
                    )
                invalid = [
                    value
                    for value in completion_values
                    if (
                        not math.isfinite(value)
                        or not (
                            math.isclose(value, 0.0, abs_tol=1e-8)
                            or math.isclose(value, 1.0, abs_tol=1e-8)
                        )
                    )
                ]
                if invalid:
                    raise ValueError(
                        "binary_frontier requires exact complete_correct bits in "
                        f"{{0,1}}; uid={uid!r}, invalid={invalid[:3]!r}"
                    )
                success_rate = sum(completion_values) / len(completion_values)
                if self.teacher.config.curriculum_score_mode == "binary_frontier":
                    task_signal = 4.0 * success_rate * (1.0 - success_rate)
                elif self.teacher.config.curriculum_score_mode == "group_informativeness":
                    task_signal = _mixed_group_learnability(
                        success_rate,
                        len(completion_values),
                    )
                else:
                    component_group = (
                        components_grouped_by_uid.get(uid)
                        if components_grouped_by_uid is not None
                        else None
                    )
                    route_values = (
                        list(component_group.get("route_progress") or [])
                        if component_group
                        else []
                    )
                    if len(route_values) != len(completion_values):
                        raise ValueError(
                            "dense_competence_frontier requires one verified "
                            "route_progress value per trajectory; "
                            f"uid={uid!r}, route_progress={len(route_values)}, "
                            f"completions={len(completion_values)}"
                        )
                    kappa = self.teacher.config.dense_competence_partial_cap
                    competence = []
                    for completed, route_progress in zip(
                        completion_values,
                        route_values,
                    ):
                        rho = max(0.0, min(1.0, float(route_progress)))
                        competence.append(
                            completed + (1.0 - completed) * kappa * rho
                        )
                    mean_competence = sum(competence) / len(competence)
                    task_signal = 4.0 * mean_competence * (
                        1.0 - mean_competence
                    )
            elif self.teacher.config.curriculum_score_mode == "frontier_variance":
                if not reward_values:
                    raise ValueError(
                        "frontier_variance curriculum scoring requires dense "
                        f"episode rewards for uid={uid!r}"
                    )
                if len(reward_values) != len(group):
                    raise ValueError(
                        "frontier_variance reward-group size mismatch: "
                        f"uid={uid!r}, rewards={len(reward_values)}, "
                        f"advantages={len(group)}"
                    )
                # keep dense learnability on fixed support to preserve UCB
                # scale across batches/tasks.
                task_signal = _frontier_variance(
                    reward_values,
                    r_min=self.teacher.config.frontier_variance_reward_min,
                    r_max=self.teacher.config.frontier_variance_reward_max,
                )
            else:
                # train_swift.py:1545 — positive advantage (regret estimator).
                task_signal = _pos_adv(group)
            per_env_task_pos_advs.setdefault(env_id, {}).setdefault(
                task_id, []
            ).append(task_signal)

            if component_scores_grouped_by_uid is not None:
                cgrp = component_scores_grouped_by_uid.get(uid)
                if cgrp:
                    per_env_task_component_advs.setdefault(env_id, {}).setdefault(
                        task_id, []
                    ).append(_pos_adv(cgrp))

            if components_grouped_by_uid is not None:
                comps = components_grouped_by_uid.get(uid)
                if comps:
                    dest = per_env_task_components.setdefault(env_id, {}).setdefault(
                        task_id, {}
                    )
                    for key, vals in comps.items():
                        if vals:
                            dest.setdefault(key, []).extend(float(v) for v in vals)

            if reward_values:
                per_env_task_rewards.setdefault(env_id, {}).setdefault(
                    task_id, []
                ).extend(reward_values)
            if completion_values:
                per_env_task_completions.setdefault(env_id, {}).setdefault(
                    task_id, []
                ).extend(completion_values)

        out: dict[str, dict[str, float]] = {}
        with self._lock:
            for env_id, by_task in per_env_task_pos_advs.items():
                task_scores = [
                    sum(vals) / len(vals)
                    for vals in by_task.values()
                    if vals
                ]
                learning_signal = (
                    sum(task_scores) / len(task_scores) if task_scores else 0.0
                )
                component_task_scores = [
                    sum(vals) / len(vals)
                    for vals in per_env_task_component_advs.get(env_id, {}).values()
                    if vals
                ]
                component_learning_signal = (
                    sum(component_task_scores) / len(component_task_scores)
                    if component_task_scores else 0.0
                )
                reward_task_means = []
                for vals in per_env_task_rewards.get(env_id, {}).values():
                    if vals:
                        reward_task_means.append(sum(vals) / len(vals))
                mean_reward = (
                    sum(reward_task_means) / len(reward_task_means)
                    if reward_task_means
                    else 0.0
                )
                completion_task_means = []
                for vals in per_env_task_completions.get(env_id, {}).values():
                    if vals:
                        completion_task_means.append(sum(vals) / len(vals))
                all_fail_tasks = 0
                mixed_tasks = 0
                all_success_tasks = 0
                if self.teacher.config.curriculum_score_mode in {
                    "binary_frontier",
                    "group_informativeness",
                    "dense_competence_frontier",
                }:
                    for success_rate in completion_task_means:
                        if math.isclose(success_rate, 0.0, abs_tol=1e-8):
                            all_fail_tasks += 1
                        elif math.isclose(success_rate, 1.0, abs_tol=1e-8):
                            all_success_tasks += 1
                        else:
                            mixed_tasks += 1
                elif self.teacher.config.curriculum_score_mode == "frontier_variance":
                    # Frontier-variance has no boolean outcome target; keep task
                    # counters as placeholder metrics in the non-terminal mode.
                    mixed_tasks = 0
                    all_fail_tasks = 0
                    all_success_tasks = 0
                component_means: dict[str, float] = {}
                by_component_task = per_env_task_components.get(env_id, {})
                for key in COMPONENT_KEYS:
                    vals_for_key = []
                    for by_comp in by_component_task.values():
                        vals_for_key.extend(by_comp.get(key, []))
                    if vals_for_key:
                        component_means[key] = sum(vals_for_key) / len(vals_for_key)

                rec = self.teacher.buffer.get(env_id)
                category = rec.category if rec is not None else "default"
                # train_swift.py:2223-2226.
                self.teacher.report_result(
                    env_id,
                    mean_reward,
                    category,
                    learning_signal=learning_signal,
                    component_learning_signal=component_learning_signal,
                    components=component_means,
                )
                out[env_id] = {
                    "mean_reward": mean_reward,
                    "learning_signal": learning_signal,
                    "component_learning_signal": component_learning_signal,
                    "n_groups": float(sum(len(v) for v in by_task.values())),
                    "n_tasks": float(len(task_scores)),
                    "all_fail_tasks": float(all_fail_tasks),
                    "mixed_tasks": float(mixed_tasks),
                    "all_success_tasks": float(all_success_tasks),
                    "mixed_task_frac": float(
                        mixed_tasks / max(len(completion_task_means), 1)
                    ),
                }
                for key, value in component_means.items():
                    out[env_id][key] = float(value)
        return out

    def report_from_batch(self, batch) -> dict[str, dict[str, float]]:
        """verl adapter: pull uid->env_id and the per-trajectory EPISODE REWARD off
        a post-``compute_advantage`` DataProto, then delegate to :meth:`report`.

        RAW REWARD = the per-trajectory episode reward (``token_level_scores``
        summed over the response), NOT the GRPO ``advantages``.  It feeds reward
        telemetry/EWMA and remains the historical positive-advantage signal.
        ``binary_frontier`` learnability is deliberately separate: it uses one
        verified ``complete_correct`` bit per deduplicated trajectory, so adding
        dense progress to the actor reward cannot redefine task learnability.

        Reads: non_tensor['uid','env_id','traj_uid'], batch['token_level_scores']
        (fallbacks: token_level_rewards, then advantages), component
        non_tensor['complete_correct'], and batch['response_mask']. Torch is used
        only via tensor methods (no ``import torch``).
        """
        if not getattr(self, "_enabled", True):
            return {}
        nb = getattr(batch, "non_tensor_batch", None) or {}
        tb = getattr(batch, "batch", None)
        uid = nb.get("uid")
        env_id = nb.get("env_id")
        traj_uid = nb.get("traj_uid")
        if uid is None or env_id is None or tb is None:
            return {}

        # Per-trajectory episode reward = SUM of token_level_scores over the
        # response (the reward manager places the episode scalar on the last
        # response token). Use scores (pre-KL) so the signal is the pure task
        # reward, not the KL-penalised token_level_rewards. Last-resort fallback to
        # advantages keeps the call safe if no reward tensor is present.
        signal = tb.get("token_level_scores")
        if signal is None:
            signal = tb.get("token_level_rewards")
        if signal is None:
            signal = tb.get("advantages")
        if signal is None:
            return {}
        mask = tb.get("response_mask")
        if mask is not None:
            traj = (signal * mask).sum(dim=-1)
        else:
            traj = signal.float().sum(dim=-1)
        traj = traj.detach().cpu().tolist()

        uid_to_envid: dict[str, str] = {}
        uid_to_taskid: dict[str, str] = {}
        uid_is_pad: dict[str, bool] = {}
        uid_score_only: dict[str, bool] = {}
        reward_by_uid: dict[str, list[float]] = {}
        component_by_traj: dict[tuple[str, str], dict[str, float]] = {}
        trajectory_keys_by_uid: dict[str, list[tuple[str, str]]] = {}
        seen_traj: set[tuple[str, str]] = set()
        task_id = nb.get("task_id")
        ued_pad = nb.get("ued_pad")
        verl_adjust_pad = nb.get("verl_adjust_pad")
        score_only = nb.get("score_only")
        for key, values in (
            ("env_id", env_id),
            ("traj_uid", traj_uid),
            ("task_id", task_id),
            ("ued_pad", ued_pad),
            ("verl_adjust_pad", verl_adjust_pad),
            ("score_only", score_only),
        ):
            if values is not None and len(values) != len(uid):
                raise ValueError(
                    f"rollout metadata {key!r} has {len(values)} rows; "
                    f"expected {len(uid)}"
                )
        component_arrays = {
            key: nb.get(key)
            for key in COMPONENT_KEYS
            if nb.get(key) is not None
        }
        if (
            self.teacher.config.curriculum_score_mode in {
                "binary_frontier",
                "group_informativeness",
                "dense_competence_frontier",
            }
            and traj_uid is None
        ):
            raise ValueError(
                "binary_frontier report requires trajectory identity "
                "metadata 'traj_uid'"
            )
        for key, values in component_arrays.items():
            if len(values) != len(uid):
                raise ValueError(
                    f"rollout component {key!r} has {len(values)} rows; "
                    f"expected {len(uid)}"
                )
        for i in range(len(uid)):
            if verl_adjust_pad is not None and bool(verl_adjust_pad[i]):
                continue
            u = str(uid[i] or "").strip()
            is_pad = bool(ued_pad[i]) if ued_pad is not None else False
            uid_is_pad[u] = uid_is_pad.get(u, False) or is_pad
            if is_pad:
                continue
            row_score_only = (
                bool(score_only[i]) if score_only is not None else False
            )
            previous_score_only = uid_score_only.setdefault(u, row_score_only)
            if previous_score_only != row_score_only:
                raise ValueError(
                    f"uid={u!r} changes score_only contract across rows"
                )
            row_env_id = str(env_id[i] or "").strip()
            row_task_id = (
                str(task_id[i] or "").strip()
                if task_id is not None
                else u
            )
            if not u or not row_env_id or not row_task_id:
                raise ValueError(
                    "non-padding rollout rows require non-empty "
                    f"uid/env_id/task_id; row={i}, uid={u!r}, "
                    f"env_id={row_env_id!r}, task_id={row_task_id!r}"
                )
            previous_env_id = uid_to_envid.setdefault(u, row_env_id)
            previous_task_id = uid_to_taskid.setdefault(u, row_task_id)
            if previous_env_id != row_env_id:
                raise ValueError(
                    f"uid={u!r} changes env_id across rows: "
                    f"{previous_env_id!r} -> {row_env_id!r}"
                )
            if previous_task_id != row_task_id:
                raise ValueError(
                    f"uid={u!r} changes task_id across rows: "
                    f"{previous_task_id!r} -> {row_task_id!r}"
                )
            t_uid = str(traj_uid[i]) if traj_uid is not None else str(i)
            if not t_uid.strip():
                raise ValueError(
                    f"non-padding rollout row {i} has empty traj_uid"
                )
            comp_key = (u, t_uid)
            if component_arrays:
                comp = component_by_traj.setdefault(comp_key, {})
                row_components: dict[str, float] = {}
                for key, arr in component_arrays.items():
                    try:
                        val = float(arr[i])
                    except (TypeError, ValueError) as exc:
                        raise ValueError(
                            f"rollout component {key!r} row {i} is not "
                            f"numeric: {arr[i]!r}"
                        ) from exc
                    if not math.isfinite(val):
                        raise ValueError(
                            f"rollout component {key!r} row {i} is not "
                            f"finite: {val!r}"
                        )
                    if key in _BINARY_COMPONENT_KEYS:
                        if math.isclose(val, 0.0, abs_tol=1e-8):
                            val = 0.0
                        elif math.isclose(val, 1.0, abs_tol=1e-8):
                            val = 1.0
                        else:
                            raise ValueError(
                                f"{key} rollout component must be exactly "
                                f"0 or 1; row={i}, value={val!r}"
                            )
                    row_components[key] = val
                for key in _TERMINAL_OR_COMPONENT_KEYS:
                    if key in row_components:
                        comp[key] = max(
                            float(comp.get(key, 0.0)),
                            row_components[key],
                        )
                row_n_steps = row_components.get("n_steps", 0.0)
                selected_n_steps = float(
                    comp.get("_selected_n_steps", -1.0)
                )
                if row_n_steps >= selected_n_steps:
                    for key, val in row_components.items():
                        if key not in _TERMINAL_OR_COMPONENT_KEYS:
                            comp[key] = val
                    comp["_selected_n_steps"] = row_n_steps
            # rollout_loop.gather_rollout_data expands one trajectory into one
            # active row per step, with the SAME episode reward copied onto each
            # row. Collapse those rows back to one reward per trajectory before
            # feeding PLR; otherwise longer trajectories get larger weight.
            if traj_uid is not None:
                key = (u, t_uid)
                if key in seen_traj:
                    continue
                seen_traj.add(key)
            reward_by_uid.setdefault(u, []).append(float(traj[i]))
            trajectory_keys_by_uid.setdefault(u, []).append(comp_key)
        component_scores_by_uid: dict[str, list[float]] = {}
        components_by_uid: dict[str, dict[str, list[float]]] = {}
        for (u, _t_uid), comp in component_by_traj.items():
            comp.pop("_selected_n_steps", None)
            if (
                comp.get("complete_correct", 0.0) > 0.5
                and comp.get("wrong_complete", 0.0) > 0.5
            ):
                raise ValueError(
                    f"uid={u!r}, traj_uid={_t_uid!r} is marked both "
                    "complete_correct and wrong_complete"
                )
            component_scores_by_uid.setdefault(u, []).append(_component_score(comp))
            dest = components_by_uid.setdefault(u, {})
            for key, value in comp.items():
                dest.setdefault(key, []).append(float(value))
        completion_by_uid: dict[str, list[float]] = {}
        for u, trajectory_keys in trajectory_keys_by_uid.items():
            for comp_key in trajectory_keys:
                complete_correct = component_by_traj.get(comp_key, {}).get(
                    "complete_correct"
                )
                if complete_correct is not None:
                    completion_by_uid.setdefault(u, []).append(
                        float(complete_correct)
                    )
        if self.teacher.config.curriculum_score_mode in {
            "binary_frontier",
            "group_informativeness",
            "dense_competence_frontier",
        }:
            expected = int(self.expected_group_size)
            if expected <= 1:
                raise ValueError(
                    "binary_frontier report requires a configured fixed group "
                    "size greater than one"
                )
            oversized = {
                u: len(values)
                for u, values in reward_by_uid.items()
                if len(values) > expected
            }
            if oversized:
                raise ValueError(
                    "binary_frontier received oversized rollout groups: "
                    f"expected={expected}, observed={oversized}"
                )
            incomplete = {
                u
                for u, values in reward_by_uid.items()
                if len(values) != expected
            }
            original_env_by_uid = dict(uid_to_envid)
            incomplete_envs = {
                original_env_by_uid[u]
                for u in incomplete
                if u in original_env_by_uid
            }
            affected_uids = {
                u
                for u, env in original_env_by_uid.items()
                if env in incomplete_envs
            }
            # Timeouts or failed trajectories must not silently change either
            # G or the all-M-tasks environment average. Observability records
            # the incomplete groups; replay envs retain their previous score.
            for u in affected_uids:
                uid_to_envid.pop(u, None)
                uid_to_taskid.pop(u, None)
                uid_is_pad.pop(u, None)
                reward_by_uid.pop(u, None)
                completion_by_uid.pop(u, None)
                component_scores_by_uid.pop(u, None)
                components_by_uid.pop(u, None)
            incomplete_score_only_envs = {
                env
                for env in incomplete_envs
                if any(
                    original_env_by_uid.get(u) == env
                    and uid_score_only.get(u, False)
                    for u in original_env_by_uid
                )
            }
            for incomplete_env_id in incomplete_score_only_envs:
                self.teacher.discard_unscored_env(incomplete_env_id)
        # Raw actor rewards retain reward EWMA/telemetry.  In binary-frontier
        # mode, verified completion bits independently define learnability.
        return self.report(uid_to_envid, reward_by_uid,
                           rewards_grouped_by_uid=reward_by_uid,
                           completion_grouped_by_uid=completion_by_uid,
                           component_scores_grouped_by_uid=component_scores_by_uid,
                           components_grouped_by_uid=components_by_uid,
                           uid_to_taskid=uid_to_taskid,
                           uid_is_pad=uid_is_pad)

    # ── stats / persistence (delegate to teacher) ────────────────────

    def get_stats(self) -> dict[str, Any]:
        stats = dict(self.teacher.get_stats())
        stats.update(
            {
                "curriculum_mode": self.curriculum_mode,
                "simple_curriculum_step": self._simple_curriculum_step,
                "simple_path_stage": self._simple_path_stage(),
                "simple_path_ceiling": self._simple_path_ceiling(),
                "simple_path_band_lower": (
                    max(
                        1,
                        self._simple_path_ceiling()
                        - self.teacher.config.simple_path_window
                        + 1,
                    )
                    if self.curriculum_mode == "simple_path"
                    and self.teacher.config.simple_path_window > 0
                    else (1 if self.curriculum_mode == "simple_path" else 0)
                ),
            }
        )
        return stats

    def save(self, path: str | Path) -> None:
        """Persist teacher state plus bridge-owned task rotation state."""
        with self._lock:
            self.teacher.save(path)
            state_path = Path(path)
            state = json.loads(state_path.read_text(encoding="utf-8"))
            warmup_enabled = hasattr(self, "_warmup_rows")
            simple_contract = {
                key: int(getattr(self.teacher.config, key))
                for key in (
                    "simple_path_start",
                    "simple_path_end",
                    "simple_path_stage_steps",
                    "simple_path_increment",
                    "simple_path_window",
                )
            }
            state["ued_bridge_state"] = {
                "version": 2,
                "curriculum_mode": self.curriculum_mode,
                "simple_curriculum_step": self._simple_curriculum_step,
                "simple_path_contract": simple_contract,
                "tasks_per_level": self.tasks_per_level,
                "task_rotation_seed": self._task_rotation_seed,
                "task_rotation_cursors": dict(self._task_rotation_cursors),
                # The queue contains selections already charged to the cursors.
                # Persisting its unconsumed suffix makes mid-warmup resume match
                # an uninterrupted run exactly.
                "warmup_enabled": warmup_enabled,
                "warmup_groups": (
                    getattr(self, "_warmup_groups", []) if warmup_enabled else []
                ),
                "warmup_rows": (
                    getattr(self, "_warmup_rows", []) if warmup_enabled else []
                ),
                # Persist the exact remaining order, not just teacher.buffer.
                # Once a long run exceeds replay_buffer_size, consumed static
                # levels may be evicted from the teacher and can no longer be
                # inferred from its records alone.
                "env_pool_remaining_ui_paths": [
                    os.path.realpath(str(row[2]))
                    for row in (self.env_pool or [])
                    if len(row) >= 3
                ],
            }
            state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    def load(self, path: str | Path) -> None:
        """Restore the paired teacher and bridge task-selection state."""
        with self._lock:
            state = json.loads(Path(path).read_text(encoding="utf-8"))
            self.teacher.load(path)
            bridge_state = state.get("ued_bridge_state")
            self._task_rotation_cursors = {}
            self._simple_curriculum_step = 0
            self._task_rotation_seed = int(
                state.get("rng_seed", getattr(self.teacher.config, "seed", 0))
            )
            if isinstance(bridge_state, dict):
                saved_mode = str(
                    bridge_state.get("curriculum_mode", "adaptive")
                )
                if saved_mode != self.curriculum_mode:
                    raise ValueError(
                        "curriculum_mode checkpoint mismatch: "
                        f"checkpoint={saved_mode!r} runtime={self.curriculum_mode!r}"
                    )
                self._simple_curriculum_step = max(
                    0, int(bridge_state.get("simple_curriculum_step", 0))
                )
                if self.curriculum_mode == "simple_path":
                    saved_contract = bridge_state.get("simple_path_contract")
                    expected_contract = {
                        key: int(getattr(self.teacher.config, key))
                        for key in (
                            "simple_path_start",
                            "simple_path_end",
                            "simple_path_stage_steps",
                            "simple_path_increment",
                            "simple_path_window",
                        )
                    }
                    if saved_contract != expected_contract:
                        raise ValueError(
                            "simple_path checkpoint schedule mismatch: "
                            f"checkpoint={saved_contract!r} "
                            f"runtime={expected_contract!r}"
                        )
                self._task_rotation_seed = int(
                    bridge_state.get(
                        "task_rotation_seed", self._task_rotation_seed
                    )
                )
                cursors = bridge_state.get("task_rotation_cursors", {})
                if isinstance(cursors, dict):
                    self._task_rotation_cursors = {
                        str(key): max(0, int(value))
                        for key, value in cursors.items()
                    }
                saved_cap = int(
                    bridge_state.get("tasks_per_level", self.tasks_per_level)
                )
                if saved_cap != self.tasks_per_level:
                    print(
                        "[UEDBridge] resume tasks_per_level changed: "
                        f"checkpoint={saved_cap} runtime={self.tasks_per_level}"
                    )
                if bool(bridge_state.get("warmup_enabled", False)):
                    groups = bridge_state.get("warmup_groups", [])
                    rows = bridge_state.get("warmup_rows", [])
                    self._warmup_groups = groups if isinstance(groups, list) else []
                    self._warmup_rows = rows if isinstance(rows, list) else []
                    self._restored_warmup_queue = True
            # ``env_pool`` is a mutable without-replacement list.  New
            # checkpoints store its exact remaining order.  For the v25 step-20
            # checkpoint (which predates that field), reconstruct the consumed
            # portion from materialized teacher records.  That fallback is exact
            # while every consumed static level is still in the teacher buffer.
            if self.env_pool:
                before = len(self.env_pool)
                saved_remaining = (
                    bridge_state.get("env_pool_remaining_ui_paths")
                    if isinstance(bridge_state, dict)
                    else None
                )
                if isinstance(saved_remaining, list):
                    available = {
                        os.path.realpath(str(row[2])): row
                        for row in self.env_pool
                        if len(row) >= 3
                    }
                    normalized = [
                        os.path.realpath(str(path)) for path in saved_remaining
                    ]
                    if len(normalized) != len(set(normalized)):
                        raise ValueError(
                            "checkpoint env_pool_remaining_ui_paths contains duplicates"
                        )
                    missing = [path for path in normalized if path not in available]
                    if missing:
                        raise FileNotFoundError(
                            "checkpoint static env pool paths are unavailable: "
                            f"count={len(missing)} sample={missing[:3]}"
                        )
                    self.env_pool[:] = [available[path] for path in normalized]
                    restore_mode = "checkpoint-order"
                else:
                    consumed_paths = {
                        os.path.realpath(str(rec.ui_path))
                        for rec in self.teacher.buffer.values()
                        if getattr(rec, "ui_path", None)
                    }
                    self.env_pool[:] = [
                        row
                        for row in self.env_pool
                        if len(row) < 3
                        or os.path.realpath(str(row[2])) not in consumed_paths
                    ]
                    restore_mode = "teacher-buffer-fallback"
                removed = before - len(self.env_pool)
                print(
                    "[UEDBridge] resume pool dedup: "
                    f"mode={restore_mode} removed={removed} "
                    f"remaining={len(self.env_pool)}"
                )
                # ``_ensure_async_pool`` runs before the trainer restores its
                # checkpoint, so its standing static inventory was seeded from
                # the pre-resume pool.  Rebase it after removing already-used
                # paths; otherwise the producer keeps counting ghost static
                # rows and may never refill an exhausted category/bucket cell.
                if self.async_pool is not None and hasattr(
                    self.async_pool, "set_static_counts"
                ):
                    from collections import Counter

                    static_counts = Counter(
                        (row[0], row[4])
                        for row in self.env_pool
                        if len(row) >= 5
                    )
                    self.async_pool.set_static_counts(static_counts)
                    print(
                        "[UEDBridge] resume async static inventory: "
                        f"cells={len(static_counts)} total={sum(static_counts.values())}"
                    )

    # ── lifecycle ────────────────────────────────────────────────────

    def close(self) -> None:
        """Stop the background async pool if this bridge created it."""
        if self.async_pool is not None and self._owns_async_pool:
            self.async_pool.stop()
            self._owns_async_pool = False

    def __enter__(self) -> "UEDBridge":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
