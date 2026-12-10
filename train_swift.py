"""UED curriculum + swift multi-GPU GRPO training.

Integrates our online UED curriculum (PLR + ACCEL) with ms-swift's
multi-GPU GRPO trainer. The architecture:

    ┌─────────────────────────────────────────────┐
    │  Curriculum outer loop (single process)      │
    │  ┌───────────────────────────────────────┐   │
    │  │ 1. UED teacher proposes K envs        │   │
    │  │ 2. Generate/replay envs (planner LLM) │   │
    │  │ 3. Build swift dataset from env tasks  │   │
    │  └───────────────┬───────────────────────┘   │
    │                  ▼                            │
    │  ┌───────────────────────────────────────┐   │
    │  │ 4. swift rlhf (multi-GPU, N steps)    │   │
    │  │    - DDP / DeepSpeed ZeRO-3           │   │
    │  │    - appgen_multi_turn env step        │   │
    │  │    - appgen_a2b sparse reward          │   │
    │  └───────────────┬───────────────────────┘   │
    │                  ▼                            │
    │  ┌───────────────────────────────────────┐   │
    │  │ 5. Parse rewards from swift logs      │   │
    │  │ 6. Report to UED teacher              │   │
    │  │ 7. Save teacher checkpoint            │   │
    │  └───────────────────────────────────────┘   │
    └─────────────────────────────────────────────┘

Usage:
    bash scripts/train_swift.sh
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import math
import os
import random
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from src.catalog import build_seed, load_catalog, resolve_category_paths_or_raise
from src.launcher import (
    apply_launcher_to_config_path,
    bake_cross_app,
    load_launcher_registry,
    normalize_difficulty_for_launcher,
    planner_difficulty_for_launcher,
    register_launcher_app,
)
from src.image_audit import audit_env_images_path
from src.llm_client import make_client
from src.mutations import MUTATION_TYPES, apply_mutation, clone_env
from src.pipeline import PipelineOptions, run as run_pipeline
from src.planner import plan_app_config_from_dict, plan_app_config_two_stage_from_dict
from src.simulator_audit import audit_ui_structure_path, measured_difficulty_from_ui
from src.swift_dataset import build_dataset_from_envs, write_dataset
from src.swift_dataset_cu import (
    build_dataset_from_envs as build_dataset_from_envs_cu,
    write_dataset as write_dataset_cu,
)
from src.swift_dataset_mobile import (
    build_dataset_from_envs as build_dataset_from_envs_mobile,
    write_dataset as write_dataset_mobile,
)
from src.ued_teacher import UEDConfig, UEDTeacher


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="UED + swift multi-GPU GRPO for GUI agent"
    )
    # Curriculum
    p.add_argument("--catalog", type=Path, default=Path("config/app_catalog.yaml"))
    p.add_argument("--output-dir", type=Path, default=Path("output/training"))
    p.add_argument("--ckpt-dir", type=Path, default=None,
                   help="Local (node-fast, e.g. emptyDir) root for per-round swift_runs "
                        "checkpoints. When set, the 16GB checkpoint write/read each round "
                        "stays OFF the PVC; every --save-every-n-rounds milestone is "
                        "mirrored back to <output-dir>/swift_runs/ (and HF) so resume "
                        "works from the PVC at milestone granularity.")
    p.add_argument("--curriculum-rounds", type=int, default=50,
                   help="Number of outer curriculum rounds")
    p.add_argument("--envs-per-round", type=int, default=8,
                   help="Environments to propose per curriculum round")
    p.add_argument("--steps-per-round", type=int, default=None,
                   help="swift training steps per round (default: auto = task_count)")
    p.add_argument("--max-tasks-per-env", type=int, default=None,
                   help="Cap tasks per env in the dataset")

    # UED (PLR + ACCEL)
    p.add_argument("--replay-prob", type=float, default=0.7)
    p.add_argument("--edit-prob", type=float, default=0.5)
    p.add_argument("--warmup-levels", type=int, default=16)
    p.add_argument("--skip-warmup", action="store_true",
                   help="Skip the warmup training phase (go straight to curriculum rounds)")
    p.add_argument("--plr-strategy", type=str, default="rank",
                   choices=["rank", "score"],
                   help="PLR sampling strategy: rank-based or score-proportional")
    p.add_argument(
        "--sampling-scope",
        type=str,
        default="hierarchical",
        choices=["hierarchical", "flat"],
        help=(
            "hierarchical selects category then env; flat replays globally "
            "across env levels and uses category only for new generation"
        ),
    )
    p.add_argument("--category-temperature", type=float, default=0.5,
                   help="Category sampling temperature α")
    p.add_argument("--instance-temperature", type=float, default=0.5,
                   help="Instance sampling temperature β")
    p.add_argument("--staleness-coef", type=float, default=0.3)
    p.add_argument("--replay-buffer-size", type=int, default=500)
    p.add_argument("--no-mutations", action="store_true")
    p.add_argument("--save-every-n-rounds", type=int, default=50,
                   help="Keep model checkpoints every N rounds (others deleted to save space)")
    p.add_argument("--eval-every-n-rounds", type=int, default=0,
                   help="Run a held-out AppGen eval (eval/eval_appgen.py) every N "
                        "curriculum rounds (and at round 0 for the SFT baseline). "
                        "0 = disabled. Appends success_rate/avg_reward to "
                        "<output_dir>/eval_curve.jsonl.")
    p.add_argument("--scoring-steps", type=int, default=1,
                   help="rollout steps for PLR-perp scoring-only rounds "
                        "(new/edit/warmup); 1 = one 16-gen group per task, "
                        "matching PLR's single-episode level scoring")
    p.add_argument("--plr-perp", action="store_true",
                   help="Robust-PLR (PLR-perp): gradient updates ONLY on replay "
                        "rounds; warmup and new/edit rounds are rollout-scored "
                        "with lr=0 (buffer admission without training)")
    p.add_argument("--no-adaptive-replay", action="store_true",
                   help="Fixed replay probability (canonical Robust-PLR p) "
                        "instead of the buffer-fullness adaptive ramp")
    p.add_argument("--skip-baseline-eval", action="store_true", default=False,
                   help="Skip the round-0 baseline eval (use when the baseline was "
                        "already measured in a previous run and you are restarting; "
                        "saves ~14min per restart). Milestone evals (round 50, 100, "
                        "...) still run.")
    p.add_argument("--eval-env-dir", type=str, default=None,
                   help="Directory of held-out eval envs for --eval-every-n-rounds "
                        "(recursively discovered).")

    # AppGen
    p.add_argument("--appgen-model", type=str, default="gpt-5.4-mini")
    p.add_argument("--appgen-workers", type=int, default=4)
    p.add_argument("--appgen-render-workers", type=int, default=4,
                   help="number of Playwright page render workers inside one generated env")
    p.add_argument("--two-stage", action="store_true", default=True,
                   help="Use blueprint -> skeleton -> element-fill simulator generation")
    p.add_argument("--one-stage", dest="two_stage", action="store_false",
                   help="Fall back to the legacy single-call planner")
    p.add_argument("--skeleton-prompt", type=Path,
                   default=Path("prompts/planner_prompt_skeleton.txt"))
    p.add_argument("--elements-prompt", type=Path,
                   default=Path("prompts/planner_prompt_elements.txt"))
    p.add_argument("--no-verify", action="store_true")
    p.add_argument("--verifier-model", type=str, default=None)
    p.add_argument("--verifier-retries", type=int, default=2)
    p.add_argument("--launcher", choices=["none", "direct", "drawer", "open_app", "auto"],
                   default="none",
                   help="prepend phone launcher pages to generated env task paths. "
                        "drawer=swipe-up+tap icon (matches SFT); open_app=open_app() "
                        "action (AW-aligned); direct is a legacy alias for open_app")
    p.add_argument("--launcher-registry", type=Path, default=None,
                   help="shared installed-app registry for generated envs")
    p.add_argument("--strict-simulator-quality", action="store_true",
                   help="reject generated/preloaded envs whose final "
                        "ui_structure fails connectivity or difficulty audit")
    p.add_argument("--generation-attempts", type=int, default=3,
                   help="number of fresh AppGen attempts before skipping a "
                        "new-env proposal under strict quality gates")

    # Swift GRPO
    p.add_argument("--model-name", type=str,
                   default="Qwen/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--num-gpus", type=int, default=8)
    p.add_argument("--deepspeed", type=str, default="zero3",
                   choices=["zero2", "zero3"])
    p.add_argument("--per-device-batch-size", type=int, default=1)
    p.add_argument("--gradient-accumulation-steps", type=int, default=8)
    p.add_argument("--num-generations", type=int, default=8)
    # vLLM rollout: HF generate is catastrophically slow for multi-turn vision
    # rollouts (re-encodes the screenshot every turn, no paged-attn/batching).
    # Colocate vLLM runs the engine on the same GPUs; sleep_level=1 + offload
    # free the training model/optimizer during generation so memory fits.
    p.add_argument("--use-vllm", dest="use_vllm", action="store_true", default=True,
                   help="Use colocate vLLM for GRPO rollout generation (default True).")
    p.add_argument("--no-vllm", dest="use_vllm", action="store_false",
                   help="Disable vLLM; fall back to slow HF generate.")
    p.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.5,
                   help="GPU memory fraction for the colocated vLLM engine.")
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--beta", type=float, default=0.0,
                   help="KL penalty coefficient (beta) for GRPO. "
                        "0 = no KL penalty, >0 penalizes drift from ref model.")
    p.add_argument("--ref-refresh-rounds", type=int, default=0,
                   help="Re-pin the KL reference model to the current policy every "
                        "N TRAINED (gradient) rounds (0=off=frozen ref). Prevents "
                        "monotonic KL drift from a frozen SFT reference. Done at the "
                        "orchestration level (GRPO-paper periodic reference update) "
                        "because each round is a fresh swift invocation, which makes "
                        "ms-swift's in-trainer sync_ref_model step counter reset.")
    p.add_argument("--temperature", type=float, default=1.2)
    p.add_argument("--max-completion-length", type=int, default=1024)
    p.add_argument("--max-length", type=int, default=4096)
    p.add_argument("--max-pixels", type=int, default=200704)
    p.add_argument("--gradient-checkpointing", action="store_true", default=True)

    # Swift directory (only needed if using a local ms-swift checkout
    # instead of pip-installed ms-swift)
    p.add_argument("--swift-dir", type=Path, default=None)

    # Pre-generated environments
    p.add_argument("--preload-envs", type=Path, default=None,
                   help="Directory of pre-generated envs (e.g. output/envs). "
                        "All ui_structure.json found recursively are loaded "
                        "into the PLR buffer at startup so warmup is skipped.")
    p.add_argument("--env-pool", type=Path, default=None,
                   help="Directory of pre-generated envs to use for 'new' proposals "
                        "instead of calling Gemini. Once exhausted, falls back to generation.")
    p.add_argument("--async-pool", action="store_true", default=False,
                   help="Run a background thread pool that continuously generates "
                        "FRESH envs (keyed by category x difficulty-bucket) so 'new' "
                        "proposals consume pre-made envs instead of blocking on "
                        "synchronous generation. Falls back to sync generation when "
                        "the matching bucket is empty.")
    p.add_argument("--async-pool-workers", type=int, default=3,
                   help="Number of background generation worker threads for "
                        "--async-pool.")
    p.add_argument("--async-pool-depth", type=int, default=2,
                   help="Target number of ready envs to keep per "
                        "(category x difficulty-bucket) for --async-pool. When a "
                        "bucket drops below this, the producer regenerates to top it up.")
    p.add_argument("--sft-checkpoint", type=str, default=None,
                   help="Path to SFT checkpoint to start GRPO from. "
                        "Overrides --model-name for the first round.")
    p.add_argument("--system", type=str, default=None,
                   help="System prompt passed to swift via --system.")
    p.add_argument("--enable-thinking", dest="enable_thinking",
                   action="store_true", default=True,
                   help="Enable <think> reasoning in GRPO rollouts (no-think SFT "
                        "-> think GRPO). Native for Qwen3; for Qwen2.5 the think "
                        "must be elicited via the system prompt. Default True.")
    p.add_argument("--no-thinking", dest="enable_thinking", action="store_false",
                   help="Force no-think rollouts.")
    p.add_argument("--single-turn", action="store_true", default=False,
                   help="Use single-turn action matching reward instead of "
                        "multi-turn A2B. Removes multi_turn_func and uses "
                        "appgen_action_match ORM.")
    p.add_argument("--env-pool-resample", action="store_true", default=False,
                   help="reuse pre-generated --env-pool envs with replacement "
                        "for 'new' proposals (no exhaustion); async generation "
                        "only fires for a category with zero pre-generated envs")
    p.add_argument("--dense-reward", action="store_true", default=False,
                   help="Use dense step-level reward instead of binary A2B. "
                        "Scores each step against ground-truth transitions.")

    # Action format
    p.add_argument("--action-format", type=str, default="amex",
                   choices=["amex", "computer_use", "mobile"],
                   help="Action format: amex (tap/swipe), computer_use (click/scroll), or mobile (<tool_call> JSON)")
    p.add_argument("--coord-mode", type=str, default="normalized",
                   choices=["normalized", "absolute"],
                   help="Coordinate space the model emits (mobile/computer_use). "
                        "normalized=0-1000 (Qwen3-VL); absolute=smart_resize pixels (Qwen2.5-VL)")
    p.add_argument("--transcript-format", type=str,
                   default=os.environ.get("APPGEN_TRANSCRIPT_FORMAT", "multi_turn"),
                   choices=["inline_history", "no_history", "multi_turn"],
                   help="Prompt/history format for mobile multi-turn rollouts.")

    # Checkpoint
    p.add_argument("--resume", type=Path, default=None,
                   help="Resume from a previous checkpoint dir")

    return p.parse_args()


def _build_dataset(args, env_dirs, env_ids, **kwargs):
    """Build dataset using the correct format (amex, computer_use, or mobile)."""
    if args.action_format == "mobile":
        return build_dataset_from_envs_mobile(env_dirs, env_ids, **kwargs)
    if args.action_format == "computer_use":
        return build_dataset_from_envs_cu(env_dirs, env_ids, **kwargs)
    return build_dataset_from_envs(env_dirs, env_ids, **kwargs)


def _write_dataset(args, entries, path):
    if args.action_format == "mobile":
        return write_dataset_mobile(entries, path)
    if args.action_format == "computer_use":
        return write_dataset_cu(entries, path)
    return write_dataset(entries, path)


def _env_matches_launcher(ui: dict, mode: str) -> bool:
    # Accept any env that already carries a launcher of the requested kind,
    # keyed on app.launcher.mode (page-id naming varies across generations:
    # current code uses phone_home/app_drawer, older envs use page_0/page_1).
    if mode == "none":
        return True
    env_mode = ((ui.get("app") or {}).get("launcher") or {}).get("mode")
    if mode == "auto":
        return env_mode in ("direct", "drawer", "open_app")
    return env_mode == mode


def _hard_semantic_mismatches(verdict: dict[str, Any]) -> list[dict[str, Any]]:
    hard: list[dict[str, Any]] = []
    for row in verdict.get("mismatches") or []:
        issue = str(row.get("issue") or "")
        if issue.startswith("[page]"):
            continue
        hard.append(row)
    return hard


def _strict_quality_report(
    ui_path: Path,
    *,
    expected_difficulty: dict[str, Any] | None = None,
    launcher: str = "none",
) -> dict[str, Any]:
    structure = audit_ui_structure_path(
        ui_path,
        expected_difficulty=expected_difficulty,
        launcher=launcher,
    )
    image = audit_env_images_path(ui_path)
    return {
        "ok": bool(structure.get("ok")) and bool(image.get("ok")),
        "structure": structure,
        "image": image,
        "issues": [
            *[f"structure: {issue}" for issue in structure.get("issues", [])],
            *[
                f"image:{page.get('page_id')}: {issue}"
                for page in image.get("bad_pages", [])
                for issue in page.get("issues", [])
            ],
        ],
    }


# ── Env generation (same as train.py) ────────────────────────────────

def generate_app(
    proposal: dict,
    catalog: dict,
    output_dir: Path,
    args: argparse.Namespace,
    round_idx: int = -1,
) -> Path | None:
    dir_name = f"{proposal['env_id']}_r{round_idx:04d}" if round_idx >= 0 else proposal["env_id"]
    app_dir = output_dir / "envs" / proposal["category"] / dir_name
    app_dir.mkdir(parents=True, exist_ok=True)
    # Resolve "auto" to a concrete per-env launch style without exposing the
    # target app icon on the root page. Seeded by env for reproducibility.
    env_launcher = args.launcher
    if args.launcher == "auto":
        env_launcher = random.Random(f"{proposal['env_id']}_{round_idx}").choice(
            ["drawer", "open_app"])
    try:
        final_difficulty = normalize_difficulty_for_launcher(
            proposal["difficulty"],
            env_launcher,
        )
        proposal["difficulty"] = final_difficulty
        # The two-stage planner emits task_start_policy=reachable. Launcher
        # pages are part of the rendered MDP, but task episodes may begin at
        # a reachable in-app state, matching AndroidWorld-style benchmarks.
        planner_difficulty = (
            final_difficulty
            if args.two_stage
            else planner_difficulty_for_launcher(final_difficulty, env_launcher)
        )
        # Online GRPO generation delegates task-mode sampling to catalog.py,
        # so mix/invent weights and future curriculum policies live in one
        # place. SFT env generation pins task_mode=reuse via main.py CLI.
        seed = build_seed(
            catalog, proposal["category"],
            difficulty_override=planner_difficulty,
        )
        if args.two_stage:
            config_path = plan_app_config_two_stage_from_dict(
                seed=seed,
                skeleton_template=args.skeleton_prompt,
                elements_template=args.elements_prompt,
                out_path=app_dir / "app_config.generated.yaml",
                model=args.appgen_model,
            )
        else:
            config_path = plan_app_config_from_dict(
                seed=seed,
                template_path=Path("prompts/planner_prompt.txt"),
                out_path=app_dir / "app_config.generated.yaml",
                model=args.appgen_model,
                verifier_template=Path("prompts/verifier_prompt.txt"),
                verifier_model=args.verifier_model,
                verifier_retries=args.verifier_retries,
                verify=not args.no_verify,
            )
        if not args.no_verify and not args.two_stage:
            verdict_file = config_path.with_suffix(
                config_path.suffix + ".verifier.json"
            )
            if verdict_file.exists():
                vdata = json.loads(verdict_file.read_text(encoding="utf-8"))
                hard_mismatches = _hard_semantic_mismatches(vdata)
                if vdata.get("verdict") == "unknown" or hard_mismatches:
                    print(
                        "    [warn] verifier="
                        f"{vdata.get('verdict')}, hard_issues="
                        f"{len(hard_mismatches)}, skipping"
                    )
                    return None

        if env_launcher != "none":
            import yaml
            planned_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
            planned_app = planned_cfg.get("app") or {}
            registry_path = (
                args.launcher_registry
                or (output_dir / "_launcher_registry.yaml")
            )
            registry_apps = load_launcher_registry(registry_path)
            launcher_meta = apply_launcher_to_config_path(
                config_path,
                mode=env_launcher,
                final_difficulty=final_difficulty,
                installed_apps=registry_apps,
            )
            print(f"    launcher wrapper: {launcher_meta}")

        run_pipeline(PipelineOptions(
            config_path=config_path,
            prompt_template=Path("prompts/page_prompt.txt"),
            output_dir=app_dir,
            model=args.appgen_model,
            max_workers=args.appgen_workers,
            render_workers=args.appgen_render_workers,
        ))
        ui_path = app_dir / "ui_structure.json"
        if args.strict_simulator_quality:
            report = _strict_quality_report(
                ui_path,
                expected_difficulty=final_difficulty,
                launcher=env_launcher,
            )
            (app_dir / "quality_audit.json").write_text(
                json.dumps(report, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            if not report["ok"]:
                print(f"    [warn] strict quality audit failed: {report['issues'][:8]}")
                return None
        # AW-style instruction pass: the planner prompt asks for AndroidWorld
        # phrasing but still emits widget-walkthrough sentences; this is the
        # proven SFT rewrite pass (value-preserving, falls back to the
        # original on any dropped value) so training instructions match the
        # warmup/SFT distribution. Failure never fails the env.
        try:
            rw = subprocess.run(
                [sys.executable, "scripts/rewrite_task_descriptions.py",
                 str(app_dir), "--workers", "4"],
                capture_output=True, text=True, timeout=300,
            )
            tail = (rw.stdout or "").strip().splitlines()
            if tail:
                print(f"    [aw-rewrite] {tail[-1] if rw.returncode == 0 else 'failed: ' + tail[-1]}")
        except Exception as e:  # noqa: BLE001
            print(f"    [aw-rewrite] skipped: {e}")
        if env_launcher != "none":
            # Publish only a fully materialised app.  The previous flow wrote
            # an output_dir="" placeholder before rendering and never replaced
            # it, so later launchers displayed icons that could only enter an
            # image-less ext_app_* stub.  register_launcher_app serializes this
            # update across AsyncEnvPool producer threads.
            generated_ui = json.loads(ui_path.read_text(encoding="utf-8"))
            generated_app = generated_ui.get("app") or {}
            generated_launcher = generated_app.get("launcher") or {}
            register_launcher_app(
                registry_path,
                app_id=str(
                    generated_app.get("app_id")
                    or planned_app.get("app_id")
                    or proposal["env_id"]
                ),
                name=str(
                    generated_app.get("name")
                    or planned_app.get("name")
                    or proposal.get("category_name")
                    or proposal["category"]
                ),
                category=str(
                    generated_app.get("category_name")
                    or generated_app.get("category")
                    or proposal.get("category_name")
                    or proposal["category"]
                ),
                root_page=str(
                    generated_launcher.get("app_root_page")
                    or generated_app.get("root_page")
                    or ""
                ),
                output_dir=str(app_dir.resolve()),
            )
        meta = {
            "env_id": proposal["env_id"],
            "category": proposal["category"],
            "difficulty": proposal.get("difficulty"),
            "launcher": env_launcher,
            "round_idx": round_idx,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "mode": "generate",
        }
        (app_dir / "grpo_meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8",
        )
        return ui_path
    except Exception as e:
        print(f"    [ERR] generation failed: {e}")
        return None


_MUTATION_EFFECT_KEYS: dict[str, tuple[str, ...]] = {
    "shuffle_elements": ("elements_shuffled",),
    "shuffle_elements_local": ("elements_shuffled",),
    "add_popup": ("popups_created", "tasks_patched"),
    "add_popup_local": ("popups_created", "tasks_patched"),
    "add_home_page": ("tasks_patched",),
    "add_app_drawer": ("drawer_tasks",),
    "insert_intermediate_page": ("tasks_patched",),
    "add_tasks": ("tasks_added",),
    "parametric_resample": ("resampled",),
}


def _mutation_has_effect(mutation_type: str, meta: dict[str, Any]) -> bool:
    """Reject ACCEL children whose selected operator changed nothing.

    A no-op clone has the parent's score but is counted as a fresh level,
    inflating the buffer and mutation-success telemetry without creating a new
    learning problem.  Operators not listed here retain their own validation.
    """
    keys = _MUTATION_EFFECT_KEYS.get(mutation_type)
    if not keys:
        return True
    return all(float(meta.get(key, 0) or 0) > 0.0 for key in keys)


def mutate_app(
    proposal: dict,
    output_dir: Path,
    args: argparse.Namespace,
    round_idx: int = -1,
) -> Path | None:
    parent_ui = proposal.get("parent_ui_path")
    if not parent_ui or not Path(parent_ui).parent.exists():
        return None
    parent_dir = Path(parent_ui).parent
    dir_name = f"{proposal['env_id']}_r{round_idx:04d}" if round_idx >= 0 else proposal["env_id"]
    child_dir = output_dir / "envs" / proposal["category"] / dir_name
    mutation_type = proposal["mutation_type"]
    try:
        clone_env(parent_dir, child_dir)
        if mutation_type in ("add_tasks", "insert_intermediate_page"):
            try:
                llm = make_client(args.appgen_model)
            except Exception as exc:
                if mutation_type == "add_tasks":
                    raise
                # insert_intermediate_page has a validity-preserving graph
                # fallback, so ACCEL does not depend on API availability.
                print(
                    "    [warn] mutation LLM unavailable; using deterministic "
                    f"fallback ({type(exc).__name__})"
                )
                llm = None
            meta = apply_mutation(
                child_dir, mutation_type,
                llm=llm, n_new=proposal.get("n_new"),
            )
        else:
            meta = apply_mutation(child_dir, mutation_type)
        if not _mutation_has_effect(mutation_type, meta):
            raise ValueError(f"mutation produced no effective change: {meta}")
        print(f"    mutation={mutation_type} meta={meta}")
        config_path = child_dir / "app_config.generated.yaml"
        run_pipeline(PipelineOptions(
            config_path=config_path,
            prompt_template=Path("prompts/page_prompt.txt"),
            output_dir=child_dir,
            model=args.appgen_model,
            max_workers=args.appgen_workers,
            render_workers=args.appgen_render_workers,
            reuse_existing_html=True,
        ))
        ui_path = child_dir / "ui_structure.json"
        if args.strict_simulator_quality:
            report = _strict_quality_report(
                ui_path,
                expected_difficulty=proposal.get("difficulty"),
                launcher=args.launcher,
            )
            (child_dir / "quality_audit.json").write_text(
                json.dumps(report, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            if not report["ok"]:
                print(f"    [warn] strict quality audit failed: {report['issues'][:8]}")
                return None
        grpo_meta = {
            "env_id": proposal["env_id"],
            "category": proposal["category"],
            "difficulty": proposal.get("difficulty"),
            "round_idx": round_idx,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "mode": "mutate",
            "mutation_type": mutation_type,
            "parent_id": proposal.get("parent_id"),
        }
        (child_dir / "grpo_meta.json").write_text(
            json.dumps(grpo_meta, indent=2), encoding="utf-8",
        )
        return ui_path
    except Exception as e:
        print(f"    [ERR] mutation '{mutation_type}' failed: {e}")
        return None


# ── Async background env-generation pool ─────────────────────────────

def _difficulty_bucket(difficulty: dict | None) -> str:
    """Coarse difficulty bucket keyed on max_task_path (the dominant cost).

    DIFFICULTY_SPACE has max_task_path in [3, 20]. We split into three coarse
    buckets so the async producer can fill the pool UNIFORMLY across difficulty
    (generate-until-filled), even though hard envs fail/take longer.
    """
    mtp = int((difficulty or {}).get("max_task_path", 0) or 0)
    if mtp <= 8:
        return "easy"
    if mtp <= 14:
        return "mid"
    return "hard"


# Concrete max_task_path range to sample within each bucket (inclusive),
# clamped to the DIFFICULTY_SPACE bounds [3, 20].
_BUCKET_MTP_RANGE = {
    "easy": (3, 8),
    "mid": (9, 14),
    "hard": (15, 20),
}


class AsyncEnvPool:
    """Background producer that keeps a lock-protected pool of FRESH envs,
    keyed by (category, difficulty-bucket), each filled up to a target depth.

    The producer threads continuously look for the (category, bucket) cell
    that is furthest below target depth, sample a concrete difficulty inside
    that bucket, generate a fresh env using the SAME sync generation code
    (``generate_app``), and append the result. The main loop's 'new' proposals
    pop a ready env matching the proposed (category, bucket); on miss the caller
    falls back to synchronous generation so a round never blocks.

    Only env CONTENT is pre-generated — the teacher's per-round category/
    difficulty selection stays live (PLR freshness preserved).
    """

    def __init__(
        self,
        catalog: dict,
        output_dir: Path,
        teacher: UEDTeacher,
        args: argparse.Namespace,
        *,
        workers: int = 3,
        depth: int = 2,
    ):
        self.catalog = catalog
        self.output_dir = output_dir
        self.teacher = teacher
        # Standing inventory from the STATIC --env-pool, per (category, bucket):
        # counted as "already have" so producers do not over-generate cells the
        # static pool can already serve. Decremented via note_static_pop().
        self._static_counts: dict[tuple[str, str], int] = {}
        self.args = args
        self.workers = max(1, int(workers))
        self.depth = max(1, int(depth))
        self.buckets = list(_BUCKET_MTP_RANGE.keys())
        self._lock = threading.Lock()
        self._stop = threading.Event()
        # (category, bucket) -> deque[(env_id, env_dir, ui_path, difficulty)]
        self._pool: dict[tuple[str, str], collections.deque] = collections.defaultdict(
            collections.deque
        )
        # in-flight gen count per cell, so workers don't all pile on one cell
        self._inflight: dict[tuple[str, str], int] = collections.defaultdict(int)
        self._executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._threads: list[threading.Thread] = []

    # ── lifecycle ────────────────────────────────────────────────────
    def start(self) -> None:
        self._stop.clear()
        for i in range(self.workers):
            t = threading.Thread(
                target=self._worker_loop, name=f"async-env-pool-{i}", daemon=True,
            )
            t.start()
            self._threads.append(t)
        print(
            f"[async-pool] started {self.workers} producer threads "
            f"(depth={self.depth} per category x bucket)"
        )

    def stop(self, join_timeout: float = 5.0) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=join_timeout)
        self._threads = []
        print("[async-pool] stopped")

    # ── producer ─────────────────────────────────────────────────────
    def set_static_counts(self, counts: dict) -> None:
        with self._lock:
            self._static_counts = dict(counts)

    def note_static_pop(self, category: str, bucket: str) -> None:
        with self._lock:
            key = (category, bucket)
            if self._static_counts.get(key, 0) > 0:
                self._static_counts[key] -= 1

    def _pick_cell(self) -> tuple[str, str] | None:
        """Return the (category, bucket) furthest below target depth (counting
        in-flight generations), or None if every cell is already at depth."""
        best: tuple[str, str] | None = None
        best_deficit = 0
        with self._lock:
            for cat in self.teacher.categories:
                for bucket in self.buckets:
                    key = (cat, bucket)
                    have = (len(self._pool[key]) + self._inflight[key]
                            + self._static_counts.get(key, 0))
                    deficit = self.depth - have
                    if deficit > best_deficit:
                        best_deficit = deficit
                        best = key
            if best is not None:
                self._inflight[best] += 1
        return best

    def _sample_difficulty_in_bucket(self, bucket: str) -> dict:
        """Sample a concrete difficulty whose max_task_path lands in ``bucket``."""
        from src.ued_teacher import random_difficulty
        lo, hi = _BUCKET_MTP_RANGE[bucket]
        for _ in range(20):
            diff = random_difficulty()
            if _difficulty_bucket(diff) == bucket:
                return diff
        # Fallback: force max_task_path into range.
        diff = random_difficulty()
        diff["max_task_path"] = random.randint(lo, hi)
        return diff

    def _worker_loop(self) -> None:
        while not self._stop.is_set():
            cell = self._pick_cell()
            if cell is None:
                # Pool full — back off briefly, then re-check (a consumer pop
                # creates a deficit the next iteration will pick up).
                self._stop.wait(2.0)
                continue
            cat, bucket = cell
            try:
                difficulty = self._sample_difficulty_in_bucket(bucket)
                env_id = self.teacher._new_level_id(cat)
                proposal = {
                    "env_id": env_id,
                    "category": cat,
                    "difficulty": difficulty,
                    "mode": "new",
                }
                # round_idx=-1 -> dir name is just env_id (no round suffix),
                # matching the static --env-pool convention (round = "any").
                ui_path = generate_app(
                    proposal, self.catalog, self.output_dir, self.args, round_idx=-1,
                )
                if ui_path is None:
                    continue  # failed gen just retries on the next loop
                # generate_app may have normalized difficulty in-place.
                final_diff = proposal.get("difficulty", difficulty)
                final_bucket = _difficulty_bucket(final_diff)
                with self._lock:
                    self._pool[(cat, final_bucket)].append(
                        (env_id, ui_path.parent, str(ui_path), final_diff)
                    )
                print(
                    f"[async-pool] ready {cat}/{final_bucket}: {ui_path.parent.name} "
                    f"(cell depth={len(self._pool[(cat, final_bucket)])})"
                )
            except Exception as e:
                print(f"[async-pool] gen failed for {cat}/{bucket}: {e}")
            finally:
                with self._lock:
                    self._inflight[cell] -= 1
                    if self._inflight[cell] <= 0:
                        self._inflight.pop(cell, None)

    # ── consumer ─────────────────────────────────────────────────────
    def pop(self, category: str, bucket: str):
        """Pop one ready env for (category, bucket), or None if the cell is empty.

        Returns (env_id, env_dir, ui_path, difficulty) on hit.
        """
        with self._lock:
            dq = self._pool.get((category, bucket))
            if dq:
                return dq.popleft()
        return None


# ── Materialize proposals ────────────────────────────────────────────

def materialize_proposals(
    proposals: list[dict],
    catalog: dict,
    output_dir: Path,
    teacher: UEDTeacher,
    args: argparse.Namespace,
    round_idx: int = -1,
    env_pool: list | None = None,
    async_pool: "AsyncEnvPool | None" = None,
) -> list[tuple[str, Path]]:
    """Generate / replay / mutate proposed envs. Returns (env_id, env_dir) pairs."""
    results: list[tuple[str, Path]] = []

    for proposal in proposals:
        env_id = proposal["env_id"]
        mode = proposal["mode"]
        if "difficulty" in proposal:
            proposal["difficulty"] = normalize_difficulty_for_launcher(
                proposal["difficulty"],
                args.launcher,
            )
        ui_path_str = proposal.get("ui_structure_path")
        mutation_type = proposal.get("mutation_type")

        # Replay: already on disk
        if ui_path_str and Path(ui_path_str).exists():
            if mode == "replay":
                action = "replay"
            elif mode == "simple":
                action = "simple-train existing"
            elif getattr(args, "plr_perp", True):
                action = "score-only existing"
            else:
                action = "trainable existing"
            print(
                f"  [{env_id}] {action} from {Path(ui_path_str).parent.name}"
            )
            results.append((env_id, Path(ui_path_str).parent))
            continue

        # Try env pool before generating (only use envs from >= current round)
        if env_pool and not mutation_type:
            cat = proposal["category"]
            bucket = _difficulty_bucket(proposal["difficulty"])
            if getattr(args, "env_pool_resample", False):
                # Resample WITH replacement: 'new' proposals reuse the
                # pre-generated pool randomly and never exhaust it, so no new
                # generation happens while a category has any env. Generation
                # (async-pool) stays available only as a fallback for a
                # category/bucket cell with zero pre-generated envs.
                cands = [e for e in env_pool if e[0] == cat and e[4] == bucket]
                if cands:
                    _, pool_dir, pool_ui, _, _ = teacher.rng.choice(cands)
                    print(f"  [{env_id}] resampling pooled env from {pool_dir.name} "
                          f"({len(cands)} {cat}/{bucket} candidates)")
                    ui_path = Path(pool_ui)
                    teacher.register_env(
                        env_id=env_id, category=cat,
                        difficulty=proposal["difficulty"],
                        ui_structure_path=str(ui_path),
                    )
                    results.append((env_id, pool_dir))
                    continue
            else:
                pool_match = None
                for i, (pc, pd, pp, pr, pb) in enumerate(env_pool):
                    if pc == cat and pb == bucket and (pr < 0 or pr >= round_idx):
                        pool_match = i
                        break
                if pool_match is not None:
                    _, pool_dir, pool_ui, _, _pb = env_pool.pop(pool_match)
                    if async_pool is not None:
                        async_pool.note_static_pop(cat, _pb)
                    print(
                        f"  [{env_id}] using pooled env from {pool_dir.name} "
                        f"({cat}/{bucket}, {len(env_pool)} left)"
                    )
                    ui_path = Path(pool_ui)
                    teacher.register_env(
                        env_id=env_id,
                        category=cat,
                        difficulty=proposal["difficulty"],
                        ui_structure_path=str(ui_path),
                    )
                    results.append((env_id, pool_dir))
                    continue

        # Async pool: pop a FRESH pre-generated env matching the proposed
        # (category, difficulty-bucket) before falling back to sync generation.
        if async_pool is not None and not mutation_type:
            bucket = _difficulty_bucket(proposal["difficulty"])
            pooled = async_pool.pop(proposal["category"], bucket)
            if pooled is not None:
                p_env_id, p_dir, p_ui, p_diff = pooled
                print(
                    f"  [{env_id}] using async-pool env from {p_dir.name} "
                    f"({proposal['category']}/{bucket})"
                )
                ui_path = Path(p_ui)
                # Register under the proposal's env_id/difficulty exactly as the
                # sync path does, so PLR scoring/freshness is preserved.
                teacher.register_env(
                    env_id=env_id,
                    category=proposal["category"],
                    difficulty=proposal["difficulty"],
                    ui_structure_path=str(ui_path),
                    parent_id=proposal.get("parent_id"),
                    mutation_type=mutation_type,
                )
                results.append((env_id, ui_path.parent))
                continue

        if getattr(args, "offline_pool_only", False):
            raise RuntimeError(
                f"No unused offline environment matches {proposal['category']}/"
                f"{_difficulty_bucket(proposal['difficulty'])}; supply more pool entries "
                "or explicitly enable live generation"
            )

        # Mutation
        if mutation_type and mutation_type in MUTATION_TYPES:
            print(f"  [{env_id}] mutating via {mutation_type}...")
            ui_path = mutate_app(proposal, output_dir, args, round_idx=round_idx)
        else:
            ui_path = None
            attempts = max(1, int(getattr(args, "generation_attempts", 1)))
            for attempt in range(1, attempts + 1):
                suffix = f" attempt {attempt}/{attempts}" if attempts > 1 else ""
                print(f"  [{env_id}] generating new app{suffix}...")
                ui_path = generate_app(
                    proposal, catalog, output_dir, args, round_idx=round_idx,
                )
                if ui_path is not None:
                    break

        if ui_path is None:
            continue

        teacher.register_env(
            env_id=env_id,
            category=proposal["category"],
            difficulty=proposal["difficulty"],
            ui_structure_path=str(ui_path),
            parent_id=proposal.get("parent_id"),
            mutation_type=mutation_type,
        )
        results.append((env_id, ui_path.parent))

    return results


# ── Swift launch ─────────────────────────────────────────────────────

_SWIFT_WRAPPER_TEMPLATE = """\
\"\"\"Auto-generated wrapper — registers appgen plugins then runs swift GRPO.\"\"\"
import sys, os
sys.path.insert(0, {project_root!r})
os.chdir({project_root!r})

import torch
import trl.trainer.utils as _trl_utils
_orig_sls = _trl_utils.selective_log_softmax
def _patched_sls(logits, index, *a, **kw):
    if logits.shape[-2] != index.shape[-1]:
        min_len = min(logits.shape[-2], index.shape[-1])
        logits = logits[..., :min_len, :]
        index = index[..., :min_len]
    return _orig_sls(logits, index, *a, **kw)
_trl_utils.selective_log_softmax = _patched_sls

from swift.trainers.rlhf_trainer import grpo_trainer as _gt
# trl renamed `_get_per_token_logps` -> `get_per_token_logps` in 0.24 (the
# Qwen3 stack: ms-swift 3.12.6 / trl 0.24.0). Patch whichever name this trl
# exposes and pass through any extra args a newer signature adds, so the same
# code runs on both the Qwen2.5 (old trl) and Qwen3 (trl 0.24) images.
_logps_name = ("_get_per_token_logps"
               if hasattr(_gt.GRPOTrainer, "_get_per_token_logps")
               else "get_per_token_logps")
_orig_get_logps = getattr(_gt.GRPOTrainer, _logps_name)
def _patched_get_logps(self, model, inputs, *a, **kw):
    result = _orig_get_logps(self, model, inputs, *a, **kw)
    expected = inputs['completion_mask'].shape[-1]
    if result.shape[-1] != expected:
        if result.shape[-1] > expected:
            result = result[..., :expected]
        else:
            pad = torch.zeros(*result.shape[:-1], expected - result.shape[-1],
                              dtype=result.dtype, device=result.device)
            result = torch.cat([result, pad], dim=-1)
    return result
setattr(_gt.GRPOTrainer, _logps_name, _patched_get_logps)

# Debug-only wrapper; guard it so a renamed/absent method on a newer trl does
# not crash training (this patch is non-essential telemetry).
if hasattr(_gt.GRPOTrainer, "_infer_single_or_multi_turn"):
    _orig_infer_mt = _gt.GRPOTrainer._infer_single_or_multi_turn
    def _debug_infer_mt(self, inputs, request_config, is_global_inputs=False, *a, **kw):
        import torch.distributed as dist
        if not dist.is_initialized() or dist.get_rank() == 0:
            if inputs:
                inp = inputs[0]
                msgs = inp.get('messages', [])
                print('[DEBUG] _infer_mt: ' + str(len(inputs)) + ' inputs, msgs roles=' + str([m['role'] for m in msgs]), flush=True)
                for m in msgs:
                    print('[DEBUG]   ' + m['role'] + ': ' + m['content'][:80], flush=True)
        return _orig_infer_mt(self, inputs, request_config, is_global_inputs, *a, **kw)
    _gt.GRPOTrainer._infer_single_or_multi_turn = _debug_infer_mt

_step_offset = int(os.environ.get('WANDB_STEP_OFFSET', '0'))
if _step_offset > 0:
    try:
        from transformers.integrations import WandbCallback
        _orig_on_log = WandbCallback.on_log
        def _offset_on_log(self, args, state, control, model=None, logs=None, **kwargs):
            state.global_step += _step_offset
            result = _orig_on_log(self, args, state, control, model=model, logs=logs, **kwargs)
            state.global_step -= _step_offset
            return result
        WandbCallback.on_log = _offset_on_log
    except Exception:
        pass

from src.swift_plugin import register_plugins
register_plugins()
from src.swift_plugin_cu import register_plugins_cu
register_plugins_cu()
from src.swift_plugin_mobile import register_plugins_mobile
register_plugins_mobile()
try:
    from swift.cli.rlhf import rlhf_main
except ImportError:
    from swift.llm import rlhf_main  # ms-swift 3.12.6 (Qwen3 stack) moved it here
rlhf_main()
"""


def _multi_turn_flag_name() -> str:
    """Pick the multi-turn CLI flag for the INSTALLED ms-swift.

    ms-swift 3.5 (Qwen2.5 stack) parses ``--multi_turn_func``; 3.12+ (Qwen3
    stack) removed it in favor of ``--multi_turn_scheduler`` (passing the old
    flag raises ``remaining_argv``). Probe the rlhf argument dataclasses for
    whichever field exists so the same train_swift runs on both images.
    """
    try:
        import dataclasses
        from swift.llm.argument import rlhf_args as _ra
        found: set[str] = set()
        for obj in vars(_ra).values():
            if dataclasses.is_dataclass(obj):
                found |= set(getattr(obj, "__dataclass_fields__", {}))
        if "multi_turn_scheduler" in found:
            return "--multi_turn_scheduler"
        if "multi_turn_func" in found:
            return "--multi_turn_func"
    except Exception:
        pass
    return "--multi_turn_func"


def build_swift_args(
    args: argparse.Namespace,
    dataset_path: Path,
    model_path: str,
    output_dir: Path,
    max_steps: int,
    ref_model_path: str | None = None,
    lr_override: float | None = None,
) -> list[str]:
    """Build the swift rlhf CLI arguments (without the swift/torchrun prefix)."""
    swift_args = [
        "--rlhf_type", "grpo",
        "--model", model_path,
        "--train_type", "full",
        "--torch_dtype", "bfloat16",
        # flash_attn = EXACT attention, just faster fwd/bwd (no result change);
        # ms-swift maps "flash_attn" to the model's flash_attention_2. Requires
        # the flash-attn wheel baked into the image (Dockerfile.q25grpo).
        "--attn_impl", "flash_attn",
        "--dataset", str(dataset_path),
        "--max_steps", str(max_steps),
        "--per_device_train_batch_size", str(args.per_device_batch_size),
        "--per_device_eval_batch_size", str(args.per_device_batch_size),
        "--gradient_accumulation_steps", str(args.gradient_accumulation_steps),
        "--gradient_checkpointing", str(args.gradient_checkpointing).lower(),
        "--deepspeed", args.deepspeed,
        "--learning_rate", str(args.lr if lr_override is None else lr_override),
        "--num_generations", str(args.num_generations),
        "--temperature", str(args.temperature),
        "--max_completion_length", str(args.max_completion_length),
        "--max_length", str(args.max_length),
        "--max_pixels", str(args.max_pixels),
        "--reward_funcs",
        (
            {
                "mobile": "appgen_action_match_mobile appgen_coordinate_match_mobile appgen_format_mobile",
                "computer_use": "appgen_action_match_cu appgen_coordinate_match_cu appgen_intent_match_cu appgen_format_cu",
            }.get(args.action_format, "appgen_action_match appgen_coordinate_match appgen_intent_match appgen_format")
        ) if args.single_turn else (
            (
                {
                    "mobile": "appgen_a2b_dense_mobile",
                    "computer_use": "appgen_a2b_dense_cu",
                }.get(args.action_format, "appgen_a2b_dense")
            ) if getattr(args, "dense_reward", False) else
            {
                "mobile": "appgen_a2b_mobile",
                "computer_use": "appgen_a2b_cu",
            }.get(args.action_format, "appgen_a2b")
        ),
        "--reward_weights",
        ("0.34 0.33 0.33" if args.action_format == "mobile" else "0.25 0.25 0.25 0.25") if args.single_turn else "1.0",
        *([] if args.single_turn else [
            # ms-swift renamed the flag: 3.5 (Qwen2.5 stack) = --multi_turn_func
            # (plain function plugin); 3.12+ (Qwen3 stack) = --multi_turn_scheduler
            # (MultiTurnScheduler class plugin). The plugin registry key is the
            # same either way; register_plugins_mobile registers the right kind.
            _multi_turn_flag_name(),
            {
                "mobile": "appgen_multi_turn_mobile",
                "computer_use": "appgen_multi_turn_cu",
            }.get(args.action_format, "appgen_multi_turn"),
        ]),
        "--output_dir", str(output_dir),
        "--save_strategy", "steps",
        "--save_steps", str(max_steps),
        "--save_total_limit", "1",
        "--save_only_model", "true",
        "--logging_steps", "1",
        "--dataloader_num_workers", "4",
        "--dataset_num_proc", "4",
        "--add_version", "False",
        "--report_to", "none",
        "--log_completions", "true",
        "--eval_strategy", "no",
        "--split_dataset_ratio", "0",
        "--warmup_ratio", "0",
        "--lr_scheduler_type", "constant",
        "--max_grad_norm", "1.0",
    ]
    # vLLM colocate for rollout generation — the single biggest throughput lever
    # for multi-turn vision GRPO. sleep_level=1 puts vLLM to sleep during the
    # optimizer step and offload_* swaps the training model/optimizer to CPU
    # during generation, so the engine and trainer time-share GPU memory.
    if getattr(args, "use_vllm", True):
        swift_args.extend([
            "--use_vllm", "true",
            "--vllm_mode", "colocate",
            "--vllm_gpu_memory_utilization",
            str(getattr(args, "vllm_gpu_memory_utilization", 0.5)),
            "--vllm_max_model_len", str(args.max_length),
            "--vllm_enable_prefix_caching", "true",
            "--sleep_level", "1",
            "--offload_model", "true",
            "--offload_optimizer", "true",
        ])
    if args.beta > 0:
        swift_args.extend(["--beta", str(args.beta)])
    if ref_model_path:
        if ref_model_path != model_path:
            swift_args.extend(["--ref_model", ref_model_path])
        elif args.beta > 0:
            swift_args.extend(["--ref_model", ref_model_path])
    if args.system:
        swift_args.extend(["--system", args.system])
    # Qwen3-native thinking controls. Emit ONLY when thinking is requested:
    # these flags exist in newer ms-swift (3.12.6, the Qwen3 stack) to enable
    # <think> and stop swift from injecting an empty "<think>\n\n</think>" block
    # that suppresses reasoning. The Qwen2.5 stack (ms-swift 3.5.0) does not know
    # these flags and rejects them ("remaining_argv"); for Qwen2.5 the <think> is
    # learned from the SFT data + system prompt, so --no-thinking simply omits
    # the flags here — a true no-op for the model, while keeping the run on the
    # Qwen2.5-native image (same preprocessing as its SFT checkpoint).
    if args.enable_thinking:
        swift_args.extend([
            "--enable_thinking", "true",
            "--add_non_thinking_prefix", "false",
        ])
    return swift_args


def run_swift_training(
    args: argparse.Namespace,
    dataset_path: Path,
    model_path: str,
    round_idx: int,
    *,
    max_steps: int | None = None,
    ref_model_path: str | None = None,
    lr_override: float | None = None,
) -> Path:
    """Run one swift GRPO training round via torchrun.

    Each worker process registers appgen plugins (appgen_a2b,
    appgen_multi_turn) before swift starts, so the reward function
    and multi-turn env step are available in every rank.
    """
    if max_steps is None:
        max_steps = args.steps_per_round or 20

    label = f"round_{round_idx:04d}" if round_idx >= 0 else f"warmup_{-round_idx:04d}"
    _ckpt_base = getattr(args, "ckpt_dir", None) or args.output_dir
    round_output = _ckpt_base / "swift_runs" / label
    round_output.mkdir(parents=True, exist_ok=True)

    project_root = str(args.swift_dir) if args.swift_dir else str(Path.cwd())

    # Write a small wrapper that each torchrun worker executes
    wrapper_path = round_output / "_swift_wrapper.py"
    wrapper_path.write_text(
        _SWIFT_WRAPPER_TEMPLATE.format(project_root=project_root),
        encoding="utf-8",
    )

    swift_args = build_swift_args(
        args, dataset_path, model_path, round_output,
        max_steps=max_steps,
        ref_model_path=ref_model_path,
        lr_override=lr_override,
    )

    cmd = [
        "torchrun",
        "--nproc_per_node", str(args.num_gpus),
        str(wrapper_path),
        *swift_args,
    ]

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(args.num_gpus))
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["MT_RL_MAX_TURNS"] = os.environ.get("MT_RL_MAX_TURNS", "20")  # fallback; per-task cap = path_length + MT_RL_TURN_SLACK
    env["GRPO_TRAJECTORY_DIR"] = str(round_output)
    if args.action_format in ("mobile", "computer_use"):
        env["COORD_MODE"] = args.coord_mode
    if args.action_format == "mobile":
        env["APPGEN_TRANSCRIPT_FORMAT"] = args.transcript_format
        env["MT_RL_TRANSCRIPT_FORMAT"] = args.transcript_format

    pythonpath = project_root
    env["PYTHONPATH"] = pythonpath + ":" + env.get("PYTHONPATH", "")

    print(f"\n  [swift] launching {args.num_gpus}-GPU GRPO "
          f"({max_steps} steps)...")
    print(f"  [swift] cmd: torchrun --nproc_per_node {args.num_gpus} ...")

    log_file = round_output / "swift.log"
    with open(log_file, "w") as lf:
        proc = subprocess.Popen(
            cmd,
            cwd=project_root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1,
            text=True,
        )
        for line in proc.stdout:
            lf.write(line)
            lf.flush()
            stripped = line.strip()
            if any(k in stripped for k in (
                "'loss'", "'reward'", "Train:", "OutOfMemory",
                "Size does not match", "RuntimeError",
                "completed_ratio", "completion",
                "[A2B_DENSE]", "[DEBUG]",
            )):
                print(f"  [swift] {stripped}", flush=True)
        proc.wait()
        result = proc

    if result.returncode != 0:
        print(f"  [swift] WARNING: exited with code {result.returncode}")
        print(f"  [swift] see log: {log_file}")
    else:
        print(f"  [swift] round {round_idx} done")

    return round_output


def run_periodic_eval(args, model_path: str, round_idx: int) -> None:
    """Held-out AppGen eval at milestone rounds (round 0 + every N).

    Calls eval/eval_appgen.py as a subprocess on the current checkpoint, parses
    its JSON summary, and appends overall success_rate / avg_reward (plus a
    per-category breakdown) to ``<output_dir>/eval_curve.jsonl`` and wandb.
    Best-effort: any failure is logged and never interrupts training."""
    import subprocess as _sp
    import sys as _sys

    every = int(getattr(args, "eval_every_n_rounds", 0) or 0)
    if round_idx == 0 and getattr(args, "skip_baseline_eval", False):
        print("  [eval] round 0 baseline skipped (--skip-baseline-eval)")
        return
    if every <= 0 or round_idx % every != 0:
        return
    eval_dir = getattr(args, "eval_env_dir", None)
    if not eval_dir:
        print(f"  [eval] round {round_idx}: --eval-env-dir not set, skipping")
        return

    out_json = args.output_dir / "evals" / f"eval_round{round_idx:04d}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    print(f"  [eval] round {round_idx}: evaluating {model_path} on {eval_dir}")
    try:
        _sp.run(
            [_sys.executable, "eval/eval_appgen.py",
             "--model_path", str(model_path),
             "--env_dir", str(eval_dir),
             "--num_gpus", str(getattr(args, "num_gpus", 1)),
             "--output_file", str(out_json)],
            check=True, timeout=5400,
        )
        with open(out_json, "r", encoding="utf-8") as f:
            summary = (json.load(f) or {}).get("summary", {})
        overall = summary.get("overall", {}) or {}
        rec = {
            "round": round_idx,
            "model": str(model_path),
            "success_rate": overall.get("success_rate"),
            "avg_reward": overall.get("avg_reward"),
            "by_category": {
                k: v.get("success_rate")
                for k, v in (summary.get("by_category") or {}).items()
            },
        }
        with open(args.output_dir / "eval_curve.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"  [eval] round {round_idx}: success={overall.get('success_rate')} "
              f"avg_reward={overall.get('avg_reward')}")
        try:
            import wandb
            if wandb.run is not None:
                wandb.log({
                    "eval/success_rate": overall.get("success_rate"),
                    "eval/avg_reward": overall.get("avg_reward"),
                }, step=round_idx)
        except Exception:
            pass
    except Exception as e:
        print(f"  [eval] round {round_idx} eval FAILED (non-fatal): {e}")


def find_latest_checkpoint(round_output: Path) -> str | None:
    """Find the latest checkpoint dir from a swift training run.

    Accepts either a single round dir (checkpoint-* directly inside) or a
    run root (checkpoints nested under swift_runs/<label>/). Picks
    DETERMINISTICALLY by (round number, checkpoint step) parsed from the path
    — NOT mtime — so the same logical round always maps to the same physical
    checkpoint (mtime selection made eval non-reproducible: the same 'round
    150' resolved to round_0147 vs round_0148 across runs). mtime is only a
    final tie-break.
    """
    cands = list(round_output.glob("checkpoint-*"))
    cands += list(round_output.glob("swift_runs/*/checkpoint-*"))
    cands = [c for c in cands if c.is_dir()]
    if not cands:
        return None

    def _key(c: Path):
        s = str(c)
        rnd = re.search(r"round_(\d+)", s)
        stp = re.search(r"checkpoint-(\d+)", s)
        return (
            int(rnd.group(1)) if rnd else -1,
            int(stp.group(1)) if stp else -1,
            c.stat().st_mtime,
        )

    return str(max(cands, key=_key))


def _upload_checkpoint_to_hf(round_output: Path, round_idx: int) -> None:
    hf_repo = os.environ.get("HF_REPO_ID")
    if not hf_repo:
        return
    ckpt_dirs = sorted(round_output.glob("checkpoint-*"))
    if not ckpt_dirs:
        return
    ckpt = ckpt_dirs[-1]
    repo_name = f"{hf_repo}-grpo-round{round_idx}"
    print(f"  [hf] uploading round {round_idx} checkpoint to {repo_name}...")
    try:
        subprocess.run(
            ["huggingface-cli", "upload", repo_name, str(ckpt), ".",
             "--repo-type", "model",
             "--commit-message", f"grpo round {round_idx}"],
            check=True, timeout=1800,
        )
        print(f"  [hf] upload done: {repo_name}")
    except Exception as e:
        print(f"  [hf] upload failed: {e}")


# ── Debug: print one rollout ─────────────────────────────────────────

def _print_sample_rollout(round_output: Path, action_format: str = "amex"):
    """Print one trajectory from the round for sanity-checking."""
    traj_filename = {
        "mobile": "trajectories_mobile.jsonl",
    }.get(action_format, "trajectories.jsonl")
    traj_path = round_output / traj_filename
    if not traj_path.exists():
        return
    try:
        first_line = ""
        with open(traj_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    first_line = line.strip()
                    break
        if not first_line:
            return
        entry = json.loads(first_line)
        traj = entry.get("trajectory", [])
        print("\n" + "=" * 60)
        print(" [ROLLOUT] Sample trajectory from this round")
        print("=" * 60)
        print(f"  env_id:      {entry.get('env_id', '?')}")
        print(f"  task:        {entry.get('task', '?')}")
        print(f"  start_page:  {entry.get('start_page', '?')}")
        print(f"  target_page: {entry.get('target_page', '?')}")
        print(f"  final_page:  {entry.get('final_page', '?')}")
        print(f"  success:     {entry.get('success', '?')}")
        print(f"  num_turns:   {entry.get('num_turns', len(traj))}")
        for i, step in enumerate(traj):
            action = step.get("action", "?")
            pb = step.get("page_before", "")
            pa = step.get("page_after", "")
            hit = step.get("hit")
            coords = step.get("coords", step.get("start_coord", ""))
            parts = [f"    step {i+1}: {action}"]
            if coords:
                parts.append(f"coord={coords}")
            parts.append(f"{pb} -> {pa}")
            if hit is not None:
                parts.append("HIT" if hit else "MISS")
            extra = {}
            if "direction" in step:
                extra["dir"] = step["direction"]
            if "text" in step:
                extra["text"] = step["text"]
            if "status" in step:
                extra["status"] = step["status"]
            if "button" in step:
                extra["button"] = step["button"]
            if extra:
                parts.append(str(extra))
            print(" ".join(parts))
        gt = entry.get("ground_truth", {})
        if gt:
            print(f"  ground_truth path: {' -> '.join(gt.get('path', []))}")
        print("=" * 60)
    except Exception as e:
        print(f"  [rollout debug] failed: {e}")


# ── Reward parsing ───────────────────────────────────────────────────

def parse_rewards_from_log(log_path: Path) -> dict[str, float]:
    """Parse mean reward from swift's log output."""
    metrics: dict[str, float] = {}
    if not log_path.exists():
        return metrics
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
        import re
        for m in re.finditer(r"'reward':\s*(-?[\d.]+)", text):
            metrics["mean_reward"] = float(m.group(1))
        for m in re.finditer(r"'loss':\s*(-?[\d.]+)", text):
            metrics["loss"] = float(m.group(1))
    except Exception:
        pass
    return metrics


def _checkpoint_weights_sane(ckpt: Path, tensors_per_shard: int = 10) -> bool:
    """Cheap weight-corruption canary for a saved checkpoint.

    Samples tensors from every safetensors shard and rejects the checkpoint
    when any sampled tensor contains non-finite values, or when large
    weight matrices come back entirely zero (the two observed corruption
    signatures of an fp16 optimizer overflow). Returns True when sane.
    """
    try:
        import torch
        from safetensors import safe_open
        shards = sorted(ckpt.glob("*.safetensors"))
        if not shards:
            return False
        for shard in shards:
            # torch framework handles bf16 shards (numpy cannot decode bf16).
            with safe_open(str(shard), framework="pt") as f:
                names = list(f.keys())
                if not names:
                    return False
                step = max(1, len(names) // tensors_per_shard)
                for name in names[::step][:tensors_per_shard]:
                    sl = f.get_slice(name)
                    shape = sl.get_shape()
                    # slice-read only the first row/chunk (a few MB at most)
                    # — overflow corruption pervades the tensor, so a prefix
                    # sample is sufficient and keeps memory tiny.
                    sample = (sl[0:1] if len(shape) > 1 else sl[: min(shape[0], 65536)])
                    sample = sample.reshape(-1).float()
                    numel = 1
                    for d in shape:
                        numel *= int(d)
                    if not torch.isfinite(sample).all():
                        print(f"  [canary] non-finite values in {shard.name}:{name}")
                        return False
                    if numel > 1_000_000 and sample.numel() >= 1024 and float(sample.abs().max()) == 0.0:
                        print(f"  [canary] all-zero large tensor {shard.name}:{name}")
                        return False
        return True
    except Exception as e:  # noqa: BLE001 - never block training on canary bugs
        print(f"  [canary][warn] scan failed ({e}); assuming checkpoint OK")
        return True


def parse_per_env_rewards(
    round_output: Path,
    dataset_path: Path,
    action_format: str = "amex",
) -> dict[str, dict[str, float]]:
    """Compute per-env reward stats from trajectories.jsonl.

    Returns ``{env_id: {"mean_reward": float, "learning_signal": float}}``
    where ``learning_signal = E[max(0, r_i - r_bar)]`` (positive advantage)
    computed per-task generation group, then averaged across tasks per env.
    """
    traj_filename = {
        "mobile": "trajectories_mobile.jsonl",
        "computer_use": "trajectories.jsonl",
    }.get(action_format, "trajectories.jsonl")
    traj_path = round_output / traj_filename
    if not traj_path.exists():
        return {}

    def _ued_competence(entry: dict) -> float:
        """Return a [0, 1] competence signal for UED/PLR.

        This is deliberately not the GRPO terminal reward. GRPO can use
        negative reward for wrong terminal actions, but PLR needs a bounded
        estimate of how much of the level is currently learnable. We use the
        maximum demonstrated-path prefix reached by the trajectory.
        """
        if entry.get("success", False):
            return 1.0
        path = ((entry.get("ground_truth") or {}).get("path") or [])
        if len(path) < 2:
            return 0.0
        pos = {pid: i for i, pid in enumerate(path)}
        best = pos.get(entry.get("start_page", ""), 0)
        for step in entry.get("trajectory", []) or []:
            page_after = step.get("page_after")
            if page_after in pos:
                best = max(best, pos[page_after])
        return max(0.0, min(1.0, best / max(len(path) - 1, 1)))

    # (env_id, task) -> [bounded competence per generation]
    task_rewards: dict[tuple[str, str], list[float]] = {}
    env_diag: dict[str, dict[str, float]] = {}

    try:
        for line in traj_path.read_text(encoding="utf-8").strip().split("\n"):
            if not line.strip():
                continue
            entry = json.loads(line)
            env_id = entry.get("env_id", "")
            task = entry.get("task", "")
            if not env_id:
                continue
            competence = _ued_competence(entry)
            task_rewards.setdefault((env_id, task), []).append(competence)
            diag = env_diag.setdefault(env_id, {
                "n": 0.0,
                "completed": 0.0,
                "wrong_complete": 0.0,
                "early_complete": 0.0,
            })
            diag["n"] += 1.0
            diag["success"] = diag.get("success", 0.0) + float(bool(entry.get("success", False)))
            diag["completed"] += float(bool(entry.get("completed", False)))
            diag["wrong_complete"] += float(bool(entry.get("wrong_complete", False)))
            diag["early_complete"] += float(
                bool(entry.get("completed", False)) and int(entry.get("num_turns", 999)) <= 4
            )
    except Exception:
        pass

    # Aggregate per env: mean reward + positive advantage per task group
    env_task_groups: dict[str, list[list[float]]] = {}
    for (env_id, _task), rs in task_rewards.items():
        env_task_groups.setdefault(env_id, []).append(rs)

    result: dict[str, dict[str, float]] = {}
    for env_id, groups in env_task_groups.items():
        all_rewards = [r for g in groups for r in g]
        mean_r = sum(all_rewards) / len(all_rewards) if all_rewards else 0.0

        pos_advs: list[float] = []
        for group in groups:
            if not group:
                continue
            r_bar = sum(group) / len(group)
            pos_adv = sum(max(0.0, r - r_bar) for r in group) / len(group)
            pos_advs.append(pos_adv)

        learning_signal = (
            sum(pos_advs) / len(pos_advs) if pos_advs else 0.0
        )
        diag = env_diag.get(env_id, {})
        n = max(diag.get("n", 0.0), 1.0)
        result[env_id] = {
            "mean_reward": mean_r,
            "learning_signal": learning_signal,
            "success_rate": diag.get("success", 0.0) / n,
            "completed_rate": diag.get("completed", 0.0) / n,
            "wrong_complete_rate": diag.get("wrong_complete", 0.0) / n,
            "early_complete_rate": diag.get("early_complete", 0.0) / n,
        }

    return result


# ── Wandb trajectory logging ────────────────────────────────────────

def _init_wandb_main(args):
    if not os.environ.get("WANDB_API_KEY"):
        return None
    try:
        import wandb
        return wandb.init(
            project=os.environ.get("WANDB_PROJECT", "appgen-grpo"),
            name="curriculum-trajectories",
            config={k: str(v) for k, v in vars(args).items()},
            reinit=True,
        )
    except Exception as e:
        print(f"[wandb] main run init failed: {e}")
        return None


def _log_trajectories_to_wandb(round_output: Path, round_idx: int, action_format: str = "amex"):
    traj_filename = {
        "mobile": "trajectories_mobile.jsonl",
    }.get(action_format, "trajectories.jsonl")
    traj_path = round_output / traj_filename
    if not traj_path.exists():
        return
    try:
        import wandb
        if wandb.run is None:
            return
        rows = []
        for line in traj_path.read_text(encoding="utf-8").strip().split("\n"):
            if not line.strip():
                continue
            entry = json.loads(line)
            traj_steps = entry.get("trajectory", [])
            steps_str = []
            for s in traj_steps:
                action = s.get("action", "?")
                pb = s.get("page_before", "")
                pa = s.get("page_after", "")
                hit = s.get("hit")
                coords = s.get("coords")
                desc = action
                if coords:
                    desc += f"({coords})"
                desc += f" {pb}->{pa}"
                if hit is not None:
                    desc += " HIT" if hit else " MISS"
                steps_str.append(desc)

            gt = entry.get("ground_truth", {})
            rows.append([
                round_idx,
                entry.get("env_id", ""),
                entry.get("task", "")[:100],
                entry.get("success", False),
                entry.get("num_turns", 0),
                entry.get("start_page", ""),
                entry.get("target_page", ""),
                entry.get("final_page", ""),
                "\n".join(steps_str),
                " -> ".join(gt.get("path", [])),
            ])

        if rows:
            table = wandb.Table(
                columns=["round", "env_id", "task", "success", "num_turns",
                         "start_page", "target_page", "final_page",
                         "trajectory", "gt_path"],
                data=rows,
            )
            wandb.log({"trajectories": table}, step=round_idx)
    except Exception as e:
        print(f"  [wandb] trajectory log failed: {e}")


# ── Main curriculum loop ────────────────────────────────────────────

def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(" UED + Swift Multi-GPU GRPO")
    print("=" * 60)
    print(f"  Model:             {args.model_name}")
    print(f"  GPUs:              {args.num_gpus}")
    print(f"  DeepSpeed:         {args.deepspeed}")
    print(f"  Curriculum rounds: {args.curriculum_rounds}")
    print(f"  Envs per round:    {args.envs_per_round}")
    print(f"  Steps per round:   {args.steps_per_round}")
    print(f"  PLR strategy:      {args.plr_strategy}")
    print(f"  P(replay):         {args.replay_prob}")
    print(f"  P(edit|new):       {args.edit_prob}")
    print(f"  Warmup levels:     {args.warmup_levels}")
    print(f"  LR:                {args.lr}")
    print(f"  Beta (KL coef):    {args.beta}")
    print(f"  Save every N:      {args.save_every_n_rounds} rounds")
    print("=" * 60)

    wb_run = _init_wandb_main(args)

    cumulative_steps = 0
    trained_rounds = 0  # gradient-update rounds only (for periodic KL ref refresh)

    # Register plugins so swift can find them
    try:
        from src.swift_plugin import register_plugins
        register_plugins()
        print("[init] swift plugins registered (appgen_multi_turn, appgen_a2b)")
    except ImportError as e:
        print(f"[init] WARNING: could not register plugins: {e}")
        print("       Make sure ms-swift is installed: pip install ms-swift")

    catalog = load_catalog(args.catalog)

    ued_kwargs: dict = dict(
        plr_strategy=args.plr_strategy,
        sampling_scope=args.sampling_scope,
        replay_prob=args.replay_prob,
        edit_prob=args.edit_prob,
        warmup_levels=args.warmup_levels,
        category_temperature=args.category_temperature,
        instance_temperature=args.instance_temperature,
        category_staleness_coef=args.staleness_coef,
        instance_staleness_coef=args.staleness_coef,
        buffer_capacity=args.replay_buffer_size,
    )
    if args.no_mutations:
        ued_kwargs["mutation_weights"] = {"perturb_difficulty": 1.0}
    if args.no_adaptive_replay:
        # Canonical Robust-PLR setting: fixed replay rate p (default 0.5)
        # instead of the buffer-fullness adaptive ramp.
        ued_kwargs["adaptive_replay"] = False
    teacher = UEDTeacher(catalog, UEDConfig(**ued_kwargs))

    model_path = args.sft_checkpoint or args.model_name
    ref_model_path = model_path
    start_round = 0
    last_milestone_bucket = -1
    if args.sft_checkpoint:
        print(f"[init] starting from SFT checkpoint: {args.sft_checkpoint}")

    if args.resume:
        ckpt = find_latest_checkpoint(args.resume)
        # Prefer the teacher_state PAIRED with the checkpoint round (saved next
        # to it) so the PLR buffer matches the resumed model's training
        # history; fall back to the run-root state (latest) with a note.
        teacher_state = None
        if ckpt:
            paired = Path(ckpt).parent / "teacher_state.json"
            if paired.exists():
                teacher_state = paired
        if teacher_state is None:
            root_state = args.resume / "teacher_state.json"
            if root_state.exists():
                teacher_state = root_state
                if ckpt:
                    print("[resume][note] no paired teacher_state next to the "
                          "checkpoint; using run-root state (may contain scores "
                          "from rounds after the resumed model)")
        if teacher_state is not None:
            teacher.load(teacher_state)
            print(f"[resume] teacher loaded from {teacher_state}")
        if ckpt:
            model_path = ckpt
            print(f"[resume] model from {ckpt}")
            # Persist GLOBAL round numbering across restarts: continue from
            # the resumed checkpoint's round instead of renumbering from 0.
            # This keeps round dirs / PVC milestone mirrors / eval cadence
            # globally unique — a re-numbered run would otherwise collide
            # with the old run's mirror names (mirror copy is skip-if-exists,
            # so the new milestone would silently NOT be mirrored while its
            # paired teacher_state overwrote the old one = corrupted pair).
            _m = re.search(r"round_(\d+)", str(ckpt))
            if _m:
                start_round = int(_m.group(1)) + 1
                last_milestone_bucket = int(_m.group(1)) // args.save_every_n_rounds
                print(f"[resume] continuing global round numbering at {start_round}")

    # Canonical catalog slugs — the single source of truth for category labels.
    # Env pools encode the category in the directory PATH (env metadata carries
    # none), but layouts vary: some pools nest the canonical slug below a short
    # outer folder (e.g. maps/g0/maps_and_navigation/<app>). Resolving to the
    # catalog slug found in the path keeps every ingested env's label matching
    # teacher.categories, so PLR replay can actually select it (no orphans).
    # ── Preload pre-generated environments into PLR buffer ──────────
    if args.preload_envs:
        preload_roots = [
            Path(part)
            for part in str(args.preload_envs).split(os.pathsep)
            if part.strip()
        ]
        print(
            "[preload] scanning "
            f"{','.join(str(root) for root in preload_roots)} for environments..."
        )
        preload_count = 0
        seen_preload_paths: set[str] = set()
        preload_candidates: list[
            tuple[Path, Path, dict[str, Any], tuple[str, ...]]
        ] = []
        for preload_root in preload_roots:
            for ui_path in sorted(preload_root.rglob("ui_structure.json")):
                real_ui_path = os.path.realpath(str(ui_path))
                if real_ui_path in seen_preload_paths:
                    continue
                env_dir = ui_path.parent
                try:
                    ui = json.loads(ui_path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                tasks = ui.get("tasks", [])
                if not tasks:
                    continue
                if not _env_matches_launcher(ui, args.launcher):
                    continue
                seen_preload_paths.add(real_ui_path)
                rel = env_dir.relative_to(preload_root)
                preload_candidates.append((ui_path, env_dir, ui, rel.parts))

        preload_categories = resolve_category_paths_or_raise(
            catalog,
            ((ui_path, parts) for ui_path, _env_dir, _ui, parts in preload_candidates),
            context="preload environment scan",
        )
        for (ui_path, env_dir, ui, _parts), category in zip(
            preload_candidates, preload_categories
        ):
            env_id = teacher._new_level_id(category)
            cfg_diff = ((ui.get("app") or {}).get("difficulty")
                        or ui.get("difficulty") or {})
            measured_diff = measured_difficulty_from_ui(ui)
            difficulty = {
                "avg_elements_per_page": int(
                    cfg_diff.get(
                        "avg_elements_per_page",
                        measured_diff["avg_elements_per_page"],
                    )
                ),
                "task_count": int(cfg_diff.get(
                    "task_count", measured_diff["task_count"])),
                "max_task_path": int(cfg_diff.get(
                    "max_task_path", measured_diff["max_task_path"])),
            }
            if args.strict_simulator_quality:
                report = _strict_quality_report(
                    ui_path,
                    expected_difficulty=difficulty,
                    launcher=args.launcher,
                )
                if not report["ok"]:
                    print(
                        f"[preload][skip] {env_dir}: "
                        f"strict quality audit failed: {report['issues'][:8]}"
                    )
                    continue
            teacher.register_env(
                env_id=env_id,
                category=category,
                difficulty=difficulty,
                ui_structure_path=str(ui_path),
            )
            preload_count += 1
        print(f"[preload] loaded {preload_count} envs into PLR buffer")
        # Override warmup to 0 since buffer is already populated
        if preload_count >= teacher.config.warmup_levels:
            print(f"[preload] buffer ({preload_count}) >= warmup_levels "
                  f"({teacher.config.warmup_levels}) — warmup skipped")

    # ── Load env pool (pre-generated envs for 'new' proposals) ────
    env_pool: list[tuple[str, Path, str, int]] = []  # (category, env_dir, ui_path, round)
    if args.env_pool:
        pool_root = Path(args.env_pool)
        buffer_ui_paths = {rec.ui_path for rec in teacher.buffer.values() if rec.ui_path}
        pool_candidates: list[
            tuple[Path, Path, dict[str, Any], tuple[str, ...]]
        ] = []
        for ui_path in sorted(pool_root.rglob("ui_structure.json")):
            if str(ui_path) in buffer_ui_paths:
                continue
            env_dir = ui_path.parent
            try:
                ui = json.loads(ui_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not ui.get("tasks"):
                continue
            if not _env_matches_launcher(ui, args.launcher):
                continue
            if args.strict_simulator_quality:
                report = _strict_quality_report(
                    ui_path,
                    launcher=args.launcher,
                )
                if not report["ok"]:
                    print(
                        f"[pool][skip] {env_dir}: "
                        f"strict quality audit failed: {report['issues'][:8]}"
                    )
                    continue
            rel = env_dir.relative_to(pool_root)
            pool_candidates.append((ui_path, env_dir, ui, rel.parts))

        pool_categories = resolve_category_paths_or_raise(
            catalog,
            ((ui_path, parts) for ui_path, _env_dir, _ui, parts in pool_candidates),
            context="new-level environment-pool scan",
        )
        for (ui_path, env_dir, ui, _parts), category in zip(
            pool_candidates, pool_categories
        ):
            pool_round = -1
            import re as _re
            m = _re.search(r"_r(\d+)", env_dir.name)
            if m:
                pool_round = int(m.group(1))
            # Bucket so the async producer can count this entry as standing
            # inventory for its (category, bucket) cell.
            _mtp = int(((ui.get("difficulty") or {}).get("max_task_path") or 0) or 0)
            if not _mtp:
                _t0 = (ui.get("tasks") or [{}])[0]
                _mtp = len(_t0.get("transitions") or []) or 1
            _bucket = _difficulty_bucket({"max_task_path": _mtp})
            env_pool.append((category, env_dir, str(ui_path), pool_round, _bucket))
        random.shuffle(env_pool)
        print(f"[pool] loaded {len(env_pool)} pre-generated envs for 'new' proposals")

    # ── Async background env-generation pool (fresh 'new' envs) ────
    async_pool: AsyncEnvPool | None = None
    if args.async_pool:
        async_pool = AsyncEnvPool(
            catalog, args.output_dir, teacher, args,
            workers=args.async_pool_workers,
            depth=args.async_pool_depth,
        )
        if env_pool:
            from collections import Counter as _Counter
            async_pool.set_static_counts(_Counter((e[0], e[4]) for e in env_pool))
        async_pool.start()

    # ── Warmup: single combined run on all preloaded envs ──────────
    # All envs are combined into one dataset for a single training run
    # (no model reloading between envs). Per-env rewards are parsed from
    # completions.jsonl afterwards to seed PLR scores.
    warmup_envs = [
        (eid, rec) for eid, rec in teacher.buffer.items()
        if rec.ui_path is not None
    ]
    if warmup_envs and not args.skip_warmup:
        t0 = time.time()
        valid_envs = []
        for env_id, rec in warmup_envs:
            env_dir = Path(rec.ui_path).parent
            if not (env_dir / "ui_structure.json").exists():
                continue
            if rec.n_visits > 0:
                # already scored (e.g., crash-restart mid-warmup) — skip
                continue
            valid_envs.append((env_id, env_dir, rec))

        print(f"\n{'='*60}")
        print(f" Warmup: {len(valid_envs)} envs (per-env training)")
        print(f"{'='*60}")

        effective_batch = args.num_gpus * args.per_device_batch_size
        min_samples = effective_batch

        for wi, (env_id, env_dir, rec) in enumerate(valid_envs):
            dataset_entries = _build_dataset(
                args, [env_dir], [env_id],
                max_tasks_per_env=args.max_tasks_per_env,
                system_prompt=args.system,
            )
            if not dataset_entries:
                print(f"  [{wi+1}/{len(valid_envs)}] {env_id}: no tasks, skipping")
                continue

            orig_count = len(dataset_entries)
            if orig_count < min_samples:
                reps = (min_samples // orig_count) + 1
                dataset_entries = (dataset_entries * reps)[:min_samples]
                for i, e in enumerate(dataset_entries):
                    e["idx"] = i

            dataset_path = args.output_dir / "datasets" / f"warmup_{wi:03d}.json"
            _write_dataset(args, dataset_entries, dataset_path)

            if args.steps_per_round is not None:
                round_steps = args.steps_per_round
            else:
                round_steps = max(4, math.ceil(orig_count / effective_batch))

            if args.plr_perp:
                round_steps = max(1, args.scoring_steps)
            round_output = run_swift_training(
                args, dataset_path, model_path,
                round_idx=-(wi + 1),
                max_steps=round_steps,
                ref_model_path=ref_model_path,
                lr_override=0.0 if args.plr_perp else None,
            )
            cumulative_steps += round_steps

            if args.plr_perp:
                # PLR-perp warmup: rollout-scored only — model stays the SFT
                # policy; discard the (identical-weights) checkpoint.
                import shutil as _sh
                for _cd in round_output.glob("checkpoint-*"):
                    _sh.rmtree(_cd, ignore_errors=True)
                print(f"  [plr-perp] warmup {wi+1}: scoring-only (no gradient)")
            else:
                ckpt = find_latest_checkpoint(round_output)
                if ckpt:
                    model_path = ckpt

            per_env_rewards = parse_per_env_rewards(round_output, dataset_path, action_format=args.action_format)
            if per_env_rewards:
                for eid, stats in per_env_rewards.items():
                    r = teacher.buffer.get(eid)
                    if r:
                        teacher.report_result(
                            eid, stats["mean_reward"], r.category,
                            learning_signal=stats["learning_signal"],
                        )
                mr = list(per_env_rewards.values())[0]
                reward_val = mr["mean_reward"]
                signal_val = mr["learning_signal"]
                print(f"  [{wi+1}/{len(valid_envs)}] {env_id}: "
                      f"reward={reward_val:.3f} pos_adv={signal_val:.4f}")
            else:
                log_path = round_output / "swift.log"
                reward_metrics = parse_rewards_from_log(log_path)
                reward_val = reward_metrics.get("mean_reward", 0.0)
                signal_val = reward_val * (1 - reward_val)
                teacher.report_result(
                    env_id, reward_val, rec.category,
                    learning_signal=signal_val,
                )
                print(f"  [{wi+1}/{len(valid_envs)}] {env_id}: "
                      f"reward={reward_val:.3f} (fallback)")

            # Print sample rollout for sanity check
            _print_sample_rollout(round_output, action_format=args.action_format)

            # Log metrics to main wandb run
            _log_trajectories_to_wandb(round_output, cumulative_steps, action_format=args.action_format)
            if wb_run:
                try:
                    import wandb
                    log_data = {
                        "train/reward": reward_val,
                        "train/pos_advantage": signal_val,
                        "train/env_id": env_id,
                    }
                    logging_path = round_output / "logging.jsonl"
                    if logging_path.exists():
                        lines = logging_path.read_text(encoding="utf-8").strip().split("\n")
                        last = json.loads(lines[-1]) if lines else {}
                        for entry in last.get("log_history", []):
                            for k in ("loss", "reward", "reward_std", "kl", "grad_norm"):
                                if k in entry:
                                    log_data[f"train/{k}"] = entry[k]
                    wandb.log(log_data, step=cumulative_steps)
                except Exception:
                    pass

        teacher.save(args.output_dir / "teacher_state.json")
        elapsed = time.time() - t0
        print(f"[warmup] done — {len(valid_envs)} envs, {elapsed:.1f}s")

        if round_output is not None:
            _upload_checkpoint_to_hf(round_output, 0)

    # ── Outer curriculum loop ────────────────────────────────────────
    prev_round_output: Path | None = None
    prev_prev_round_output: Path | None = None
    for round_idx in range(start_round, args.curriculum_rounds):
        t0 = time.time()
        print(f"\n{'='*60}")
        print(f" Curriculum round {round_idx}/{args.curriculum_rounds}")
        print(f"{'='*60}")

        # 0. Held-out eval at milestone rounds (round 0 = SFT baseline, then
        #    every --eval-every-n-rounds). Evaluates the CURRENT model_path.
        run_periodic_eval(args, model_path, round_idx)

        # 1. UED proposes K envs
        # Release prior-round instance/category reservations.  Category UCB then
        # selects distinct pending categories within this proposal batch.
        teacher.clear_pending_scores()
        proposals = [teacher.propose() for _ in range(args.envs_per_round)]
        modes = {}
        for p in proposals:
            m = p["mode"]
            modes[m] = modes.get(m, 0) + 1
        print(f"  proposals: {modes}")
        for p in proposals:
            print(f"  [{p['mode']}] env={p.get('env_id','?')} cat={p.get('category','?')}")

        # 2. Materialize (generate / replay / mutate)
        materialized = materialize_proposals(
            proposals, catalog, args.output_dir, teacher, args,
            round_idx=round_idx,
            env_pool=env_pool,
            async_pool=async_pool,
        )
        if not materialized:
            print("  no envs materialized, skipping round")
            continue
        print(f"  materialized: {len(materialized)} envs")

        # 3. Build swift dataset
        env_dirs = [ed for _, ed in materialized]
        env_ids = [eid for eid, _ in materialized]
        dataset_entries = _build_dataset(
            args, env_dirs, env_ids,
            max_tasks_per_env=args.max_tasks_per_env,
            system_prompt=args.system,
        )
        if not dataset_entries:
            for proposal in proposals:
                if proposal.get("mode") != "replay":
                    teacher.cancel_generated_env(str(proposal["env_id"]))
            print("  empty dataset, skipping round")
            continue

        usable_env_ids = {
            str(entry.get("env_id"))
            for entry in dataset_entries
            if entry.get("env_id") is not None
        }
        for proposal in proposals:
            if proposal.get("mode") == "replay":
                continue
            env_id = str(proposal["env_id"])
            if env_id in usable_env_ids:
                teacher.commit_generated_env(env_id)
            else:
                teacher.cancel_generated_env(env_id)

        # Replicate entries so distributed GRPO has enough samples.
        # Minimum: num_gpus * num_generations * gradient_accumulation_steps
        min_samples = args.num_gpus * args.per_device_batch_size
        orig_count = len(dataset_entries)
        if orig_count < min_samples:
            reps = (min_samples // orig_count) + 1
            dataset_entries = (dataset_entries * reps)[:min_samples]
            for i, e in enumerate(dataset_entries):
                e["idx"] = i

        dataset_path = args.output_dir / "datasets" / f"round_{round_idx:04d}.json"
        _write_dataset(args, dataset_entries, dataset_path)

        # Print one dataset entry for sanity check (first round only)
        if round_idx == 0 and dataset_entries:
            e = dataset_entries[0]
            print("\n  " + "-" * 56)
            print("  [DATASET] RL dataset sample (round 0, idx=0)")
            print("  " + "-" * 56)
            print(f"    env_id:      {e.get('env_id', '?')}")
            print(f"    task:        {e.get('task', '?')}")
            print(f"    start_page:  {e.get('start_page')} -> target: {e.get('target_page')}")
            print(f"    path_length: {e.get('path_length')}")
            print(f"    image:       {e.get('images', [''])[0]}")
            for m in e.get("messages", []):
                print(f"    [{m['role']}]: {m['content'][:200]}")
            print("  " + "-" * 56)

        effective_batch = args.num_gpus * args.per_device_batch_size
        if args.steps_per_round is not None:
            round_steps = args.steps_per_round
        else:
            round_steps = max(4, math.ceil(orig_count / effective_batch))
        print(f"  dataset: {orig_count} tasks → {len(dataset_entries)} entries, "
              f"{round_steps} steps (batch={effective_batch})")

        # 4. Run swift GRPO training (multi-GPU)
        # PLR-perp: gradient updates happen ONLY on replay rounds. New/edit
        # rounds run the same 16-generation rollout machinery (needed for the
        # pos_adv learning-signal estimate) with lr=0, purely to score the
        # level for buffer admission — the provably-robust Robust-PLR setup.
        # envs_per_round=1 in our runs; with multiple proposals a round is
        # scored-only iff NO replay env is present in its dataset.
        scored_only = bool(getattr(args, "plr_perp", False)) and all(
            p.get("mode") != "replay" for p in proposals)
        if scored_only:
            round_steps = max(1, args.scoring_steps)
        round_output = run_swift_training(
            args, dataset_path, model_path, round_idx,
            max_steps=round_steps,
            ref_model_path=ref_model_path,
            lr_override=0.0 if scored_only else None,
        )
        cumulative_steps += round_steps

        if scored_only:
            # Discard the identical-weights checkpoint; keep model/prev
            # pointers untouched and fall through to reward parsing so the
            # teacher still receives this level's score.
            import shutil as _sh
            for _cd in round_output.glob("checkpoint-*"):
                _sh.rmtree(_cd, ignore_errors=True)
            _modes = ",".join(sorted({p.get("mode", "?") for p in proposals}))
            print(f"  [plr-perp] round {round_idx}: scoring-only "
                  f"({_modes}) — no gradient, model unchanged")
        # 5. Update model path to latest checkpoint
        ckpt = None if scored_only else find_latest_checkpoint(round_output)
        # NaN canary: an fp16 optimizer overflow can poison the weights
        # (observed: grad_norm -> sqrt(2) sentinel, then every rollout decodes
        # token 0 = "!"). A poisoned checkpoint must NEVER be promoted — every
        # later round inherits it. Scan a sample of tensors per shard; on
        # corruption, quarantine the dir and fall through to the existing
        # failed-round path (keep previous ckpt, skip teacher report).
        if ckpt and not _checkpoint_weights_sane(Path(ckpt)):
            poisoned = Path(ckpt)
            quarantined = poisoned.with_name(poisoned.name + "_POISONED")
            try:
                poisoned.rename(quarantined)
            except Exception:
                pass
            print(f"  [ALARM] round {round_idx}: checkpoint weights corrupted "
                  f"(NaN/zeroed) — quarantined {quarantined.name}, keeping previous model")
            ckpt = None
        if ckpt:
            model_path = ckpt
            print(f"  new model checkpoint: {ckpt}")

            # Periodic KL reference refresh: re-pin the reference to the current
            # policy every --ref-refresh-rounds trained rounds so the KL term
            # measures RECENT drift, not unbounded drift from the frozen SFT init.
            trained_rounds += 1
            if args.ref_refresh_rounds > 0 and trained_rounds % args.ref_refresh_rounds == 0:
                ref_model_path = ckpt
                print(f"  [kl-refresh] reference re-pinned to current policy "
                      f"after {trained_rounds} trained rounds: {ckpt}")

            # 5b. Milestone snapshot keyed on the GLOBAL round bucket.
            # Under PLR-perp only ~half the rounds train, so the old
            # "round_idx-2" indexing (which assumed consecutive trained
            # rounds) misaligned the milestone and silently skipped uploads.
            # Instead: whenever a freshly-trained checkpoint crosses into a
            # new save_every bucket, mirror+upload THIS round's checkpoint
            # (guaranteed present, since we're in the `if ckpt:` branch).
            _bucket = round_idx // args.save_every_n_rounds
            if _bucket > last_milestone_bucket:
                last_milestone_bucket = _bucket
                _upload_checkpoint_to_hf(round_output, round_idx)
                if getattr(args, "ckpt_dir", None):
                    import shutil
                    _mirror = args.output_dir / "swift_runs" / round_output.name
                    try:
                        _mirror.mkdir(parents=True, exist_ok=True)
                        for _ck in round_output.glob("checkpoint-*"):
                            _dst = _mirror / _ck.name
                            if not _dst.exists():
                                shutil.copytree(_ck, _dst)
                        # pair the teacher snapshot with the mirrored
                        # checkpoint so a resume restores the exact
                        # (model, PLR-buffer) pair.
                        _ts = round_output / "teacher_state.json"
                        if _ts.exists():
                            shutil.copy2(_ts, _mirror / "teacher_state.json")
                        print(f"  [ckpt] milestone round {round_idx} mirrored to PVC: {_mirror}")
                    except Exception as e:
                        print(f"  [ckpt][warn] PVC mirror failed for round {round_idx}: {e}")

            # Disk hygiene: delete the checkpoint from two trained rounds ago
            # (keep the previous one as a same-disk fallback) UNLESS it was a
            # milestone we just mirrored to PVC.
            if prev_prev_round_output is not None:
                import shutil
                _pp_bucket = None
                _ppm = re.search(r"round_(\d+)", prev_prev_round_output.name)
                if _ppm:
                    _pp_bucket = int(_ppm.group(1)) // args.save_every_n_rounds
                # don't delete if that round's mirror is the milestone for its bucket
                _mirrored = (args.output_dir / "swift_runs" / prev_prev_round_output.name)
                if not _mirrored.exists():
                    for ckpt_dir in prev_prev_round_output.glob("checkpoint-*"):
                        shutil.rmtree(ckpt_dir, ignore_errors=True)
                    print(f"  [cleanup] deleted checkpoint from {prev_prev_round_output.name}")
            prev_prev_round_output = prev_round_output
            prev_round_output = round_output
        elif not scored_only:
            print(f"  WARNING: no checkpoint produced for round {round_idx}, keeping previous")
            # CONTRACT GUARD: a round whose TRAINING failed must not feed the
            # teacher — its rollout rewards were measured but no learning
            # happened, so reporting them would poison PLR scores with
            # results from a policy update that never occurred. The env stays
            # registered (content is valid) but unscored until a real round
            # uses it.
            print(f"  [ued] round {round_idx}: skipping report_result (training failed)")
            prev_prev_round_output = prev_round_output
            prev_round_output = round_output
            continue

        # 6. Parse per-env rewards from trajectories and report to UED teacher
        per_env_rewards = parse_per_env_rewards(round_output, dataset_path, action_format=args.action_format)

        if per_env_rewards:
            for env_id, stats in per_env_rewards.items():
                rec = teacher.buffer.get(env_id)
                if rec:
                    teacher.report_result(
                        env_id, stats["mean_reward"], rec.category,
                        learning_signal=stats["learning_signal"],
                    )
        else:
            log_path = round_output / "swift.log"
            reward_metrics = parse_rewards_from_log(log_path)
            mean_reward = reward_metrics.get("mean_reward", 0.0)
            for env_id, _ in materialized:
                proposal = next(
                    (p for p in proposals if p["env_id"] == env_id), None
                )
                if proposal:
                    teacher.report_result(
                        env_id, mean_reward, proposal["category"],
                        learning_signal=mean_reward * (1 - mean_reward),
                    )

        # 7. Save teacher state
        teacher.save(args.output_dir / "teacher_state.json")
        # Pair-snapshot: keep this round's teacher state NEXT TO its checkpoint
        # so a milestone mirror (and any resume from it) restores the EXACT
        # (model, PLR-buffer) pair — resuming round N's model with round M>N
        # scores would guide PLR with measurements from policies that the
        # resumed model has not reached yet.
        try:
            teacher.save(round_output / "teacher_state.json")
        except Exception:
            pass

        # Parse and log per-step metrics from logging.jsonl
        logging_path = round_output / "logging.jsonl"
        if logging_path.exists():
            try:
                lines = logging_path.read_text(encoding="utf-8").strip().split("\n")
                last = json.loads(lines[-1]) if lines else {}
                log_history = last.get("log_history", [])
                for entry in log_history:
                    step = entry.get("global_step", "?")
                    loss = entry.get("loss", "?")
                    reward_val = entry.get("reward", "?")
                    compl_len = entry.get("mean_completion_length", "?")
                    print(f"  [metrics] step={step} loss={loss} reward={reward_val} completion_len={compl_len}")
                    if wb_run:
                        try:
                            import wandb
                            metrics = {}
                            for k in ("loss", "reward", "reward_std", "kl",
                                       "grad_norm", "mean_completion_length"):
                                if k in entry:
                                    metrics[f"train/{k}"] = entry[k]
                            if metrics:
                                wandb.log(metrics, step=cumulative_steps)
                        except Exception:
                            pass
            except Exception:
                pass

        # Print sample rollout for sanity check
        _print_sample_rollout(round_output, action_format=args.action_format)

        # Log trajectories to wandb
        _log_trajectories_to_wandb(round_output, cumulative_steps, action_format=args.action_format)

        elapsed = time.time() - t0
        stats = teacher.get_stats()
        if per_env_rewards:
            mean_rewards = [s["mean_reward"] for s in per_env_rewards.values()]
            overall_reward = sum(mean_rewards) / len(mean_rewards)
            mean_signals = [s["learning_signal"] for s in per_env_rewards.values()]
            overall_signal = sum(mean_signals) / len(mean_signals)
        else:
            overall_reward = 0.0
            overall_signal = 0.0
        print(f"  reward={overall_reward:.3f} pos_adv={overall_signal:.4f} "
              f"buffer={stats['buffer_size']} "
              f"({elapsed:.1f}s)")

        # Log round-level metrics to main wandb run
        if wb_run:
            try:
                import wandb
                proposal_mode = list(modes.keys())[0] if len(modes) == 1 else "mixed"
                selected_env_ids = [eid for eid, _ in materialized]
                wandb.log({
                    "round/reward": overall_reward,
                    "round/pos_advantage": overall_signal,
                    "round/buffer_size": stats["buffer_size"],
                    "round/elapsed_s": elapsed,
                    "round/round_idx": round_idx,
                    "round/mode": proposal_mode,
                    "round/env_ids": ", ".join(selected_env_ids),
                }, step=cumulative_steps)
            except Exception:
                pass

    # Stop the background env producer before final save.
    if async_pool is not None:
        async_pool.stop()

    # Final save
    teacher.save(args.output_dir / "teacher_state.json")
    if wb_run:
        try:
            import wandb
            wandb.finish()
        except Exception:
            pass
    print(f"\n[done] {args.curriculum_rounds} rounds complete")
    print(f"  final model: {model_path}")
    print(f"  teacher state: {args.output_dir / 'teacher_state.json'}")


if __name__ == "__main__":
    main()
