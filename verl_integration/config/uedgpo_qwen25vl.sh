#!/usr/bin/env bash
# UED-GRPO launch for the mobile-GUI VLM agent (Qwen2.5-VL) on verl-agent.
#
# Mirrors the verl-agent gigpo example launcher
#   /private/tmp/verl-agent-src/examples/gigpo_trainer/run_sokoban_qwen3vl.sh
# (the VLM/visual gigpo script) and run_search.sh (the dispatch-by-substring
# env that forwards per-row env_kwargs). Deltas vs those scripts are noted
# inline; every flag below is a real verl key verified against
#   /private/tmp/verl-agent-src/verl/trainer/config/ppo_trainer.yaml
# and the env block + make_envs dispatch in
#   /private/tmp/verl-agent-src/agent_system/environments/env_manager.py:602.
#
# TARGET BEHAVIOR (per GOAL):
#   * Per-step bounded single-turn rows: train input == AndroidWorld single-turn
#     eval input. Our MobileGUIEnvironmentManager builds the text obs as
#     "<image> " + AppGenEnv._make_obs()["instruction"] (byte-parity with the
#     SFT inline-history string; src/environment.py:_make_obs:1004,
#     src/history_format.py). The literal "<image>" token is replaced by the
#     Qwen-VL vision tokens by the rollout (matches data_preprocess "<image>"
#     convention, examples/data_preprocess/prepare.py).
#   * GRPO/GiGPO credit is reward-configurable: sparse uses trajectory-only
#       credit (step_advantage_w=0); strict PBRS dense mode uses delta emission
#       with step credit (default step_advantage_w=1) so shaping does not vanish
#       after telescoping. Custom mode preserves the historical value.
#   * think-in-loss: AUTOMATIC in verl — the actor trains on the raw sampled
#     response tokens (incl. <think>...</think>), so we do NOT strip think and
#     we do NOT pass enable_thinking=False (unlike run_sokoban_qwen3vl.sh:28
#     which sets +data.apply_chat_template_kwargs.enable_thinking=False).
#   * UED (PLR/ACCEL): per-round level generation + score-based selection is
#     driven by our UEDTeacher (src/ued_teacher.py) via the UEDBridge wired into
#     ray_trainer by patch_verl_agent.py (propose_env_kwargs() injects one level
#     row per dataset row, report() feeds PLR regret back). Each dataset row
#     carries one env_kwargs level dict and one uid-group of env.rollout.n
#     trajectories = one clean regret signal (rollout_loop.py:316-320
#     uid-per-rollout.n). The patched make_envs builds our worker via
#     verl_integration.mobilegui.build_appgen_envs + AppGenEnvironmentManager.
#
# env_kwargs SCHEMA (per dataset row, forwarded by our manager.reset ->
# worker._sync_reset, mirrors SearchEnvironmentManager kwargs forwarding at
# env_manager.py:53-54 and AppGenEnv.reset signature src/environment.py:495):
#   {env_id, ui_structure_path, start_page, target_page, target_state,
#    task_description, mode, score_only}
#   score_only = plr_perp && (mode not in {"replay", "simple"})
# Adaptive PLR-perp trains replay rows; simple_path and non-PLR rows train directly.
#
# Usage:
#   bash verl_integration/config/uedgpo_qwen25vl.sh [extra hydra overrides...]
set -e

# ---------------------------------------------------------------------------
# Sizes / group config (mirror run_sokoban_qwen3vl.sh:5-8).
# ---------------------------------------------------------------------------
num_cpus_per_env_worker=0.25   # CPU per env worker (our env is CPU/IO-bound:
                               # PIL render + JSON state machine, no GPU).

# One dataset row == one UED task row == one uid-group of `group_size`
# trajectories == one task-level regret signal (rollout_loop.py:504 repeat
# interleave). In the main all-task recipe, the bridge selects
# `levels_per_round` envs and expands every task in each env into dataset rows;
# padding rows only fill verl's fixed batch shape and are masked from UED/loss.
# train_data_size = fixed row budget per round (== data.train_batch_size).
# verl forces real_train_batch_size(=train_batch_size*actor.rollout.n=train_batch_size,
# since actor.rollout.n is pinned to 1) % n_gpus == 0 (ray_trainer.py:466,469-470),
# so train_data_size MUST be divisible by the GPU count.
train_data_size=${TRAIN_DATA_SIZE:-6}
# The parquet is inert geometry. Keeping its old length on a reduced-batch
# checkpoint recovery preserves StatefulDataLoader's saved sampler cursor,
# while train_data_size remains the actual per-step UED/rollout row budget.
train_dataset_size=${TRAIN_DATASET_SIZE:-$train_data_size}
val_data_size=${VAL_DATA_SIZE:-$train_data_size}
levels_per_round=${LEVELS_PER_ROUND:-$train_data_size}
all_tasks_per_level=${ALL_TASKS_PER_LEVEL:-False}
# Optional cap for diversified all-task batches. 0 preserves legacy expansion
# to every task; e.g. TRAIN_DATA_SIZE=16 LEVELS_PER_ROUND=8
# ALL_TASKS_PER_LEVEL=True TASKS_PER_LEVEL=2 yields 8 levels x 2 tasks.
tasks_per_level=${TASKS_PER_LEVEL:-0}
group_size=${GROUP_SIZE:-16}    # env.rollout.n: GRPO group (trajectories/task), v3 --num-generations 16.
mode="${GIGPO_MODE:-mean_norm}" # algorithm.gigpo.mode (mean_norm | mean_std_norm).
n_gpus_per_node=${N_GPUS_PER_NODE:-6}
ACTOR_LR=${ACTOR_LR:-1e-6}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-24}

# SFT HF checkpoint handed off to the verl actor (SFT stays in ms-swift; we do
# NOT touch SFT). Override on the CLI / in the Job yaml to point at the PVC
# checkpoint, e.g. /path/to/checkpoint
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen2.5-VL-7B-Instruct}

# COORDINATE SPACE — MODEL-DEPENDENT (consumed by our mobilegui projection,
# verl_integration/mobilegui/projection.py, via +env.coord_space below):
#   * Qwen2.5-VL  => "absolute"   (raw pixels; mobile_use ABS action space)
#   * Qwen3-VL    => "normalized" (0-1000 normalized coords)
# This script's DEFAULT target is Qwen2.5-VL-7B, so coord_space defaults to
# absolute. Override COORD_SPACE (+ MODEL_PATH) on the CLI / Job yaml for Qwen3.
COORD_SPACE=${COORD_SPACE:-absolute}
COORD_MODE=${COORD_MODE:-$COORD_SPACE}
if [ "$COORD_MODE" != "$COORD_SPACE" ]; then
  echo "[uedgpo] coordinate contract mismatch: COORD_SPACE=$COORD_SPACE COORD_MODE=$COORD_MODE" >&2
  exit 1
fi
export COORD_SPACE COORD_MODE
TRANSCRIPT_FORMAT=${TRANSCRIPT_FORMAT:-multi_turn}
export APPGEN_TRANSCRIPT_FORMAT="$TRANSCRIPT_FORMAT"
APPGEN_PROMPT_PROFILE=${APPGEN_PROMPT_PROFILE:-sft_exact}
if [ -z "${POLICY_HISTORY_LENGTH:-}" ]; then
  if [ "$APPGEN_PROMPT_PROFILE" = "androidworld_legacy" ]; then
    POLICY_HISTORY_LENGTH=10
  else
    POLICY_HISTORY_LENGTH=25
  fi
fi
case "$POLICY_HISTORY_LENGTH" in
  ''|*[!0-9]*)
    echo "[uedgpo] POLICY_HISTORY_LENGTH must be a non-negative integer: $POLICY_HISTORY_LENGTH" >&2
    exit 1
    ;;
esac
export APPGEN_PROMPT_PROFILE POLICY_HISTORY_LENGTH
#
# ── Qwen3-VL VARIANT (flip both, nothing else changes) ───────────────────────
# To run the SAME UED-GRPO recipe on a Qwen3-VL SFT checkpoint, launch with:
#   COORD_SPACE=normalized \
#   MODEL_PATH=/path/to/checkpoint \
#   bash verl_integration/config/uedgpo_qwen25vl.sh \
#       trainer.experiment_name=uedgpo_qwen3vl_8b
# Qwen3-VL's thinking is still ON (we never pass enable_thinking=False — the
# actor trains on the raw sampled tokens incl. <think>...</think>; same as 2.5).
# Everything else (GiGPO flags, env_kwargs SCHEMA, UED keys) is model-agnostic.
# ─────────────────────────────────────────────────────────────────────────────

# UED env_name MUST contain "appgen" or "mobilegui" so make_envs dispatches to
# our added MobileGUIEnvironmentManager branch (env_manager.py make_envs:602,
# substring match on config.env.env_name.lower()).
ENV_NAME=${ENV_NAME:-appgen/MobileGUI}

# Per-task turn cap = optimal path length + slack (matches our ms-swift run:
# MT_RL_MAX_TURNS=25 / MT_RL_TURN_SLACK=10). env.max_steps is the hard cap.
MAX_STEPS=${MAX_STEPS:-25}

# The level pool / UED dirs (read by our UEDTeacher + AsyncEnvPool inside the
# manager). Override in the Job yaml to the PVC paths.
PRELOAD_ENVS=${PRELOAD_ENVS:-/data/appgen/sft_v2_shared}
# Optional unified SFT JSON. When set, preload task goals are recovered from
# the exact SFT user prompts by (env basename, task id, start, target).
# Generated and held-out levels keep their canonical UI descriptions.
SFT_GOAL_DATASET_PATH=${SFT_GOAL_DATASET_PATH:-}
OUTPUT_DIR=${OUTPUT_DIR:-/data/appgen/verl_ued_pool}
LAUNCHER_REGISTRY=${LAUNCHER_REGISTRY:-/data/appgen/training_env_pool/_launcher_registry.yaml}
# Pre-generated env pool used as a finite bootstrap for 'new' proposals. With
# env_pool_resample=False, entries are popped until the pool is exhausted, then
# the async/sync generation path supplies true fresh envs.
ENV_POOL=${ENV_POOL:-/data/appgen/training_env_pool/envs}
ENV_POOL_RESAMPLE=${ENV_POOL_RESAMPLE:-False}
PLR_PERP=${PLR_PERP:-True}
APPGEN_SAMPLING_STRATEGY=${APPGEN_SAMPLING_STRATEGY:-curriculum}
REPLAY_PROB=${REPLAY_PROB:-0.5}
UPFRONT_SCORE=${UPFRONT_SCORE:-True}
# Rollout sampling temperature. verl's default is 1.0, which turns ~85-90%
# greedy per-step accuracy into ~75-85% sampled and geometrically crushes
# episode success on long tasks (measured: greedy 21% vs temp-1.0 rollouts
# 2-4%). Set per-run from the offline sweep; GRPO still needs within-group
# variance, so do not push below ~0.7 without re-measuring mixed-group rate.
ROLLOUT_TEMPERATURE=${ROLLOUT_TEMPERATURE:-1.0}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-8192}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-256}
# Adaptive replay is the better default for verl UED-GRPO: early rounds keep
# enough score-only new levels for curriculum growth, later rounds spend more
# samples on replay levels that actually produce PLR-perp policy gradients.
NO_ADAPTIVE_REPLAY=${NO_ADAPTIVE_REPLAY:-False}
# Curriculum switch. ``adaptive`` preserves the historical PLR/UCB teacher.
# ``simple_path`` ignores learnability for selection, draws categories by an
# exact uniform deficit schedule, and advances task-path difficulty in stages.
UED_CURRICULUM_MODE=${UED_CURRICULUM_MODE:-adaptive}
SIMPLE_PATH_START=${SIMPLE_PATH_START:-4}
SIMPLE_PATH_END=${SIMPLE_PATH_END:-20}
SIMPLE_PATH_STAGE_STEPS=${SIMPLE_PATH_STAGE_STEPS:-10}
SIMPLE_PATH_INCREMENT=${SIMPLE_PATH_INCREMENT:-2}
# Active band is [ceiling-window+1, ceiling]; 0 means cumulative <= ceiling.
SIMPLE_PATH_WINDOW=${SIMPLE_PATH_WINDOW:-4}
UED_USE_UCB=${UED_USE_UCB:-False}
UED_CATEGORY_SAMPLING=${UED_CATEGORY_SAMPLING:-adaptive}
# Curriculum arm scope. ``flat`` makes application envs the only adaptive PLR
# arms; semantic category remains the fixed new-generation context.
UED_SAMPLING_SCOPE=${UED_SAMPLING_SCOPE:-hierarchical}
PLR_STALENESS_COEF=${PLR_STALENESS_COEF:-0.3}
UED_UCB_VARIANT=${UED_UCB_VARIANT:-stationary}
UED_UCB_DISCOUNT_CATEGORY=${UED_UCB_DISCOUNT_CATEGORY:-0.97}
UED_UCB_DISCOUNT_INSTANCE=${UED_UCB_DISCOUNT_INSTANCE:-0.97}
UED_UCB_EPSILON=${UED_UCB_EPSILON:-1e-8}
UED_SEPARATE_GENERATION_PRIOR=${UED_SEPARATE_GENERATION_PRIOR:-False}
UED_CURRICULUM_SCORE_MODE=${UED_CURRICULUM_SCORE_MODE:-positive_advantage}
DENSE_COMPETENCE_PARTIAL_CAP=${DENSE_COMPETENCE_PARTIAL_CAP:-0.5}
UED_FRONTIER_VARIANCE_REWARD_MIN=${UED_FRONTIER_VARIANCE_REWARD_MIN:-0.0}
UED_FRONTIER_VARIANCE_REWARD_MAX=${UED_FRONTIER_VARIANCE_REWARD_MAX:-1.0}

# Actor reward is independent of curriculum selection. Convenience modes:
#   custom (default): preserve REWARD_SHAPING and historical settings
#   sparse: exact verified terminal completion bit
#   dense: strict route-neutral PBRS with delta emission + step credit
# Dense actor reward uses:
#   total = (outcome + alpha * potential_progress) / (1 + alpha)
# where potential is graph-distance based and valid-route-neutral.
APPGEN_REWARD_MODE=${APPGEN_REWARD_MODE:-custom}
REWARD_SHAPING=${REWARD_SHAPING:-potential}
DENSE_REWARD_EMISSION=${DENSE_REWARD_EMISSION:-terminal}
STEP_ADVANTAGE_W=${STEP_ADVANTAGE_W:-}
case "$APPGEN_REWARD_MODE" in
  custom)
    STEP_ADVANTAGE_W=${STEP_ADVANTAGE_W:-0}
    ;;
  sparse)
    REWARD_SHAPING=gated_spa
    SPA_ALPHA=0.0
    DENSE_REWARD_EMISSION=terminal
    STEP_ADVANTAGE_W=0
    ;;
  dense)
    REWARD_SHAPING=potential_pbrs
    POTENTIAL_ALPHA=${POTENTIAL_ALPHA:-0.5}
    DENSE_REWARD_EMISSION=delta
    STEP_ADVANTAGE_W=${STEP_ADVANTAGE_W:-1.0}
    ;;
  *)
    echo "invalid APPGEN_REWARD_MODE=$APPGEN_REWARD_MODE (custom|sparse|dense)" >&2
    exit 2
    ;;
esac

case "$UED_CURRICULUM_MODE" in
  adaptive)
    ;;
  simple_path)
    # These are defining invariants of the control, not tunable PLR knobs.
    UED_USE_UCB=False
    UED_CATEGORY_SAMPLING=target_prior
    UED_UCB_VARIANT=stationary
    UED_SEPARATE_GENERATION_PRIOR=False
    NO_ADAPTIVE_REPLAY=True
    UPFRONT_SCORE=False
    ;;
  *)
    echo "invalid UED_CURRICULUM_MODE=$UED_CURRICULUM_MODE (adaptive|simple_path)" >&2
    exit 2
    ;;
esac
case "$APPGEN_SAMPLING_STRATEGY" in
  curriculum) ;;
  random_pool)
    if [ "$UED_CURRICULUM_MODE" != "adaptive" ]; then
      echo "random_pool requires UED_CURRICULUM_MODE=adaptive" >&2
      exit 2
    fi
    ;;
  *)
    echo "invalid APPGEN_SAMPLING_STRATEGY=$APPGEN_SAMPLING_STRATEGY (curriculum|random_pool)" >&2
    exit 2
    ;;
esac
export REWARD_SHAPING DENSE_REWARD_EMISSION STEP_ADVANTAGE_W
export SPA_ALPHA POTENTIAL_ALPHA
export APPGEN_REWARD_MODE UED_CURRICULUM_MODE
export PLR_PERP APPGEN_SAMPLING_STRATEGY
export SIMPLE_PATH_START SIMPLE_PATH_END SIMPLE_PATH_STAGE_STEPS
export SIMPLE_PATH_INCREMENT SIMPLE_PATH_WINDOW ACTOR_LR PPO_MINI_BATCH_SIZE
export MODEL_PATH COORD_SPACE COORD_MODE TRANSCRIPT_FORMAT
export PRELOAD_ENVS ENV_POOL SFT_GOAL_DATASET_PATH LAUNCHER_REGISTRY OUTPUT_DIR
export GROUP_SIZE="$group_size" TRAIN_DATA_SIZE="$train_data_size"
export TRAIN_DATASET_SIZE="$train_dataset_size" VAL_DATA_SIZE="$val_data_size"
export LEVELS_PER_ROUND="$levels_per_round"

echo "[uedgpo-config] curriculum=$UED_CURRICULUM_MODE "\
"path_start=$SIMPLE_PATH_START path_end=$SIMPLE_PATH_END "\
"stage_steps=$SIMPLE_PATH_STAGE_STEPS increment=$SIMPLE_PATH_INCREMENT "\
"window=$SIMPLE_PATH_WINDOW category_sampling=$UED_CATEGORY_SAMPLING "\
"use_ucb=$UED_USE_UCB upfront_score=$UPFRONT_SCORE "\
"reward_mode=$APPGEN_REWARD_MODE reward_shaping=$REWARD_SHAPING "\
"dense_emission=$DENSE_REWARD_EMISSION step_advantage_w=$STEP_ADVANTAGE_W "\
"actor_lr=$ACTOR_LR ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE "\
"sampling_strategy=$APPGEN_SAMPLING_STRATEGY plr_perp=$PLR_PERP"

if [ -n "${APPGEN_CONFIG_JSON:-}" ]; then
  python3 - "$APPGEN_CONFIG_JSON" <<'PY'
import hashlib
import json
import os
from pathlib import Path

def value(name, default=""):
    return os.environ.get(name, default)

prompt_path = Path(value("MOBILE_SYSTEM_PROMPT_PATH"))
prompt_bytes = prompt_path.read_bytes() if prompt_path.is_file() else b""
payload = {
    "experiment": value("EXPERIMENT_NAME"),
    "model_path": value("MODEL_PATH"),
    "model_revision": value("MODEL_REVISION"),
    "system_prompt_path": str(prompt_path),
    "system_prompt_bytes": len(prompt_bytes),
    "system_prompt_sha256": hashlib.sha256(prompt_bytes).hexdigest() if prompt_bytes else "",
    "coord_space": value("COORD_SPACE"),
    "coord_mode": value("COORD_MODE"),
    "transcript_format": value("TRANSCRIPT_FORMAT"),
    "appgen_reward_mode": value("APPGEN_REWARD_MODE"),
    "reward_shaping": value("REWARD_SHAPING"),
    "dense_reward_emission": value("DENSE_REWARD_EMISSION"),
    "potential_alpha": value("POTENTIAL_ALPHA"),
    "spa_alpha": value("SPA_ALPHA"),
    "step_advantage_w": value("STEP_ADVANTAGE_W"),
    "actor_lr": value("ACTOR_LR"),
    "ppo_mini_batch_size": value("PPO_MINI_BATCH_SIZE"),
    "group_size": value("GROUP_SIZE"),
    "train_data_size": value("TRAIN_DATA_SIZE"),
    "val_data_size": value("VAL_DATA_SIZE"),
    "levels_per_round": value("LEVELS_PER_ROUND"),
    "curriculum_mode": value("UED_CURRICULUM_MODE"),
    "simple_path_start": value("SIMPLE_PATH_START"),
    "sampling_strategy": value("APPGEN_SAMPLING_STRATEGY"),
    "plr_perp": value("PLR_PERP"),
    "simple_path_end": value("SIMPLE_PATH_END"),
    "simple_path_stage_steps": value("SIMPLE_PATH_STAGE_STEPS"),
    "simple_path_increment": value("SIMPLE_PATH_INCREMENT"),
    "simple_path_window": value("SIMPLE_PATH_WINDOW"),
    "preload_envs": value("PRELOAD_ENVS"),
    "env_pool": value("ENV_POOL"),
    "heldout_envs": value("HELDOUT_ENVS"),
    "sft_goal_dataset_path": value("SFT_GOAL_DATASET_PATH"),
    "total_training_steps": value("TOTAL_TRAINING_STEPS"),
    "save_freq": value("SAVE_FREQ"),
    "test_freq": value("TEST_FREQ"),
}
target = Path(os.environ["APPGEN_CONFIG_JSON"])
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(f"[uedgpo-config] wrote reproducibility contract: {target}")
PY
fi

# Parse and validate the complete flag contract without importing verl or
# launching GPUs. Used by CI and by operators before submitting a long run.
if [ "${APPGEN_CONFIG_ONLY:-0}" = "1" ]; then
  exit 0
fi

# Completion-first group-gated advantages are an explicit final-arm opt-in.
# Historical sparse/dense runs remain byte-for-byte disabled by default.
APPGEN_GROUP_GATED_CREDIT=${APPGEN_GROUP_GATED_CREDIT:-False}
APPGEN_GROUP_GATED_CREDIT_EPS=${APPGEN_GROUP_GATED_CREDIT_EPS:-1e-6}
export APPGEN_GROUP_GATED_CREDIT APPGEN_GROUP_GATED_CREDIT_EPS

# The AppGen bridge injects the actual per-task rows at rollout time.
if [ -n "${APPGEN_PARQUET_DIR:-}" ]; then
    parquet_dir="$APPGEN_PARQUET_DIR"
    python3 -m training.placeholder "$parquet_dir" "$train_dataset_size" "$val_data_size"
else
    parquet_dir="$HOME/data/verl-agent/visual"
    python3 -m examples.data_preprocess.prepare --mode visual \
        --train_data_size "$train_dataset_size" --val_data_size "$val_data_size"
fi

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=gigpo \
    algorithm.gamma=1.0 \
    algorithm.gigpo.step_advantage_w="$STEP_ADVANTAGE_W" \
    algorithm.gigpo.mode="$mode" \
    algorithm.use_kl_in_reward=False \
    data.train_files="$parquet_dir/train.parquet" \
    data.val_files="$parquet_dir/test.parquet" \
    data.train_batch_size="$train_data_size" \
    data.val_batch_size="$val_data_size" \
    data.max_prompt_length="$MAX_PROMPT_LENGTH" \
    data.max_response_length="$MAX_RESPONSE_LENGTH" \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.image_key=images \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.actor.optim.lr="$ACTOR_LR" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size="$PPO_MINI_BATCH_SIZE" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${ACTOR_PPO_MICRO_BATCH_SIZE_PER_GPU:-1}" \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.05 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="${ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-2}" \
    actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TENSOR_MODEL_PARALLEL_SIZE:-2}" \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.4}" \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.temperature="$ROLLOUT_TEMPERATURE" \
    actor_rollout_ref.rollout.val_kwargs.temperature=0 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=False \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="${REF_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-2}" \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=False \
    reward_model.reward_manager=episode \
    env.env_name="$ENV_NAME" \
    env.seed="${UED_SEED:-0}" \
    env.max_steps="$MAX_STEPS" \
    env.rollout.n="$group_size" \
    env.history_length="$POLICY_HISTORY_LENGTH" \
    env.resources_per_worker.num_cpus="$num_cpus_per_env_worker" \
    +env.coord_space="$COORD_SPACE" \
    +env.transcript_format="$TRANSCRIPT_FORMAT" \
    +env.prompt_profile="$APPGEN_PROMPT_PROFILE" \
    +env.turn_slack=10 \
    +env.preload_envs="$PRELOAD_ENVS" \
    +env.preload_seed_manifest="${PRELOAD_SEED_MANIFEST:-}" \
    +env.sft_goal_dataset_path="$SFT_GOAL_DATASET_PATH" \
    +env.output_dir="$OUTPUT_DIR" \
    +env.launcher=auto \
    +env.launcher_registry="$LAUNCHER_REGISTRY" \
    +env.appgen_model=gemini-3-flash-preview \
    +env.replay_prob="$REPLAY_PROB" \
    +env.replay_buffer_size="${REPLAY_BUFFER_SIZE:-500}" \
    +env.staleness_coef="$PLR_STALENESS_COEF" \
    +env.curriculum_mode="$UED_CURRICULUM_MODE" \
    +env.simple_path_start="$SIMPLE_PATH_START" \
    +env.simple_path_end="$SIMPLE_PATH_END" \
    +env.simple_path_stage_steps="$SIMPLE_PATH_STAGE_STEPS" \
    +env.simple_path_increment="$SIMPLE_PATH_INCREMENT" \
    +env.simple_path_window="$SIMPLE_PATH_WINDOW" \
    +env.use_ucb="$UED_USE_UCB" \
    +env.category_sampling="$UED_CATEGORY_SAMPLING" \
    +env.adaptive_replay_strategy="${ADAPTIVE_REPLAY_STRATEGY:-capacity}" \
    +env.replay_prob_min="${REPLAY_PROB_MIN:-0.5}" \
    +env.replay_prob_max="${REPLAY_PROB_MAX:-0.8}" \
    +env.gradient_support_eps="${GRADIENT_SUPPORT_EPS:-0.01}" \
    +env.level_score_mode="${UED_LEVEL_SCORE_MODE:-max}" \
    +env.sampling_scope="$UED_SAMPLING_SCOPE" \
    +env.ucb_variant="$UED_UCB_VARIANT" \
    +env.ucb_discount_category="$UED_UCB_DISCOUNT_CATEGORY" \
    +env.ucb_discount_instance="$UED_UCB_DISCOUNT_INSTANCE" \
    +env.ucb_epsilon="$UED_UCB_EPSILON" \
    +env.separate_generation_prior="$UED_SEPARATE_GENERATION_PRIOR" \
    +env.curriculum_score_mode="$UED_CURRICULUM_SCORE_MODE" \
    +env.dense_competence_partial_cap="$DENSE_COMPETENCE_PARTIAL_CAP" \
    +env.frontier_variance_reward_min="$UED_FRONTIER_VARIANCE_REWARD_MIN" \
    +env.frontier_variance_reward_max="$UED_FRONTIER_VARIANCE_REWARD_MAX" \
    +env.dense_reward_emission="$DENSE_REWARD_EMISSION" \
    +env.envs_per_round="$levels_per_round" \
    +env.levels_per_round="$levels_per_round" \
    +env.all_tasks_per_level="$all_tasks_per_level" \
    +env.tasks_per_level="$tasks_per_level" \
    +env.plr_perp="$PLR_PERP" \
    +env.sampling_strategy="$APPGEN_SAMPLING_STRATEGY" \
    +env.async_pool_workers="${ASYNC_POOL_WORKERS:-2}" \
    +env.async_pool_depth="${ASYNC_POOL_DEPTH:-1}" \
    +env.edit_prob=0 \
    +env.no_adaptive_replay="$NO_ADAPTIVE_REPLAY" \
    +env.no_mutations=True \
    +env.env_pool="$ENV_POOL" \
    +env.env_pool_resample="$ENV_POOL_RESAMPLE" \
    +env.upfront_score="$UPFRONT_SCORE" \
    +env.ref_refresh=False \
    trainer.critic_warmup=0 \
    "trainer.logger=${TRAINER_LOGGERS:-[console]}" \
    trainer.project_name="${WANDB_PROJECT:-appgen-ued-grpo}" \
    trainer.experiment_name='uedgpo_qwen25vl_7b' \
    trainer.n_gpus_per_node="$n_gpus_per_node" \
    trainer.nnodes=1 \
    trainer.save_freq=25 \
    trainer.test_freq=25 \
    trainer.total_epochs=500 \
    trainer.resume_mode=auto \
    trainer.val_before_train="${VAL_BEFORE_TRAIN:-True}" "$@"
