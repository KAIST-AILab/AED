#!/usr/bin/env bash
# Run the reproducible Qwen3-VL simple-path GRPO control inside the verl image.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VERL_ROOT="${VERL_ROOT:-$ROOT_DIR}"
DATA_ROOT="${DATA_ROOT:-/data/appgen}"

: "${MODEL_PATH:=$DATA_ROOT/eval_models/qwen3_sft_seed}"
: "${MODEL_REVISION:?set MODEL_REVISION to the immutable SFT initializer revision}"
: "${MOBILE_SYSTEM_PROMPT_PATH:=$ROOT_DIR/prompts/system_prompt_mobile_use_sft_v1.txt}"
: "${PRELOAD_ENVS:=$DATA_ROOT/preload_v5}"
: "${ENV_POOL:=$DATA_ROOT/training_env_pool_v5/envs}"
: "${HELDOUT_ENVS:=$DATA_ROOT/eval_v1_30}"
: "${SFT_GOAL_DATASET_PATH:=$DATA_ROOT/sft_qwen3.json}"
: "${LAUNCHER_REGISTRY:=$DATA_ROOT/training_env_pool/_launcher_registry.yaml}"
: "${OUTPUT_DIR:=$DATA_ROOT/verl_q3_simple_path_pool}"
: "${CHECKPOINT_DIR:=$DATA_ROOT/verl_q3_simple_path_ckpts}"

: "${UED_CURRICULUM_MODE:=simple_path}"
: "${APPGEN_REWARD_MODE:=dense}"
: "${SIMPLE_PATH_START:=4}"
: "${SIMPLE_PATH_END:=20}"
: "${SIMPLE_PATH_STAGE_STEPS:=10}"
: "${SIMPLE_PATH_INCREMENT:=2}"
: "${SIMPLE_PATH_WINDOW:=4}"

: "${COORD_SPACE:=normalized}"
: "${COORD_MODE:=normalized}"
: "${TRANSCRIPT_FORMAT:=inline_history}"
: "${APPGEN_PROMPT_PROFILE:=sft_exact}"
: "${POLICY_HISTORY_LENGTH:=25}"
: "${TRAIN_DATA_SIZE:=32}"
: "${TRAIN_DATASET_SIZE:=$TRAIN_DATA_SIZE}"
: "${VAL_DATA_SIZE:=107}"
: "${LEVELS_PER_ROUND:=$TRAIN_DATA_SIZE}"
: "${ALL_TASKS_PER_LEVEL:=False}"
: "${TASKS_PER_LEVEL:=1}"
: "${GROUP_SIZE:=8}"
: "${N_GPUS_PER_NODE:=8}"
: "${ACTOR_LR:=5e-7}"
: "${PPO_MINI_BATCH_SIZE:=128}"
: "${ROLLOUT_TEMPERATURE:=0.7}"
: "${MAX_PROMPT_LENGTH:=8192}"
: "${MAX_RESPONSE_LENGTH:=256}"
: "${STEP_ADVANTAGE_W:=0.5}"
: "${POTENTIAL_ALPHA:=0.5}"
: "${ASYNC_POOL_WORKERS:=0}"
: "${ASYNC_POOL_DEPTH:=0}"
: "${TOTAL_TRAINING_STEPS:=100}"
: "${SAVE_FREQ:=10}"
: "${TEST_FREQ:=5}"
: "${EXPERIMENT_NAME:=uedgpo_q3_simple_path_dense}"
: "${WANDB_PROJECT:=appgen-ued-grpo}"
: "${VAL_BEFORE_TRAIN:=True}"
: "${RESUME_MODE:=disable}"
: "${APPGEN_CONFIG_JSON:=$OUTPUT_DIR/run_contract.json}"

export MODEL_PATH MODEL_REVISION MOBILE_SYSTEM_PROMPT_PATH PRELOAD_ENVS ENV_POOL HELDOUT_ENVS
export SFT_GOAL_DATASET_PATH LAUNCHER_REGISTRY OUTPUT_DIR
export UED_CURRICULUM_MODE APPGEN_REWARD_MODE
export SIMPLE_PATH_START SIMPLE_PATH_END SIMPLE_PATH_STAGE_STEPS
export SIMPLE_PATH_INCREMENT SIMPLE_PATH_WINDOW
export COORD_SPACE COORD_MODE TRANSCRIPT_FORMAT APPGEN_PROMPT_PROFILE
export POLICY_HISTORY_LENGTH TRAIN_DATA_SIZE TRAIN_DATASET_SIZE VAL_DATA_SIZE
export LEVELS_PER_ROUND ALL_TASKS_PER_LEVEL TASKS_PER_LEVEL GROUP_SIZE
export N_GPUS_PER_NODE ACTOR_LR PPO_MINI_BATCH_SIZE ROLLOUT_TEMPERATURE
export MAX_PROMPT_LENGTH MAX_RESPONSE_LENGTH STEP_ADVANTAGE_W POTENTIAL_ALPHA
export ASYNC_POOL_WORKERS ASYNC_POOL_DEPTH WANDB_PROJECT VAL_BEFORE_TRAIN
export TOTAL_TRAINING_STEPS SAVE_FREQ TEST_FREQ EXPERIMENT_NAME RESUME_MODE
export APPGEN_CONFIG_JSON

for required in \
  "$MOBILE_SYSTEM_PROMPT_PATH" \
  "$PRELOAD_ENVS" \
  "$ENV_POOL" \
  "$HELDOUT_ENVS" \
  "$SFT_GOAL_DATASET_PATH" \
  "$LAUNCHER_REGISTRY"; do
  if [ ! -e "$required" ]; then
    echo "[q3-simple-path] missing required asset: $required" >&2
    echo "Run INCLUDE_Q3_ASSETS=1 bash scripts/download_training_data.sh first." >&2
    exit 2
  fi
done

python3 - "$PRELOAD_ENVS" "$HELDOUT_ENVS" "$VAL_DATA_SIZE" <<'PY'
import json
import sys
from pathlib import Path

preload_root = Path(sys.argv[1])
heldout_root = Path(sys.argv[2])
expected_tasks = int(sys.argv[3])
preload_files = sorted(preload_root.rglob("ui_structure.json"))
heldout_files = sorted(heldout_root.rglob("ui_structure.json"))
heldout_tasks = sum(
    len(json.loads(path.read_text(encoding="utf-8")).get("tasks") or [])
    for path in heldout_files
)
if not preload_files:
    raise SystemExit(f"preload contract mismatch: no ui_structure.json under {preload_root}")
if len(heldout_files) != 30 or heldout_tasks != expected_tasks:
    raise SystemExit(
        f"held-out contract mismatch: envs={len(heldout_files)} "
        f"tasks={heldout_tasks} expected_tasks={expected_tasks}"
    )
print(
    f"[q3-simple-path] data_contract=ok preload_envs={len(preload_files)} "
    f"heldout_envs={len(heldout_files)} heldout_tasks={heldout_tasks}"
)
PY

python3 - "$MOBILE_SYSTEM_PROMPT_PATH" <<'PY'
import hashlib
import sys
from pathlib import Path

path = Path(sys.argv[1])
data = path.read_bytes()
expected_bytes = 3702
expected_sha = "59ac91119c8b6f2aa92395b6a8507f5a6a82e407799b5104a7d3b82368f8caba"
actual_sha = hashlib.sha256(data).hexdigest()
if len(data) != expected_bytes or actual_sha != expected_sha:
    raise SystemExit(
        f"prompt contract mismatch: bytes={len(data)} sha256={actual_sha}"
    )
print(f"[q3-simple-path] prompt_contract=ok bytes={len(data)} sha256={actual_sha}")
PY

if [ ! -f "$MODEL_PATH/config.json" ]; then
  echo "[q3-simple-path] MODEL_PATH has no config.json: $MODEL_PATH" >&2
  exit 2
fi
if [ ! -f "$MODEL_PATH/.appgen_revision" ]; then
  echo "[q3-simple-path] MODEL_PATH lacks .appgen_revision: $MODEL_PATH" >&2
  exit 2
fi
actual_model_revision="$(tr -d '[:space:]' < "$MODEL_PATH/.appgen_revision")"
if [ "$actual_model_revision" != "$MODEL_REVISION" ]; then
  echo "[q3-simple-path] model revision mismatch: expected=$MODEL_REVISION actual=$actual_model_revision" >&2
  exit 2
fi
echo "[q3-simple-path] model_revision=ok revision=$actual_model_revision"

if ! (cd "$VERL_ROOT" && python3 -c 'import verl, agent_system'); then
  echo "[q3-simple-path] verl-agent runtime unavailable under VERL_ROOT=$VERL_ROOT" >&2
  echo "Build the documented verl training image and run this wrapper inside it." >&2
  exit 2
fi

mkdir -p "$OUTPUT_DIR" "$CHECKPOINT_DIR"
cd "$VERL_ROOT"
exec bash "$ROOT_DIR/verl_integration/config/uedgpo_qwen25vl.sh" \
  trainer.experiment_name="$EXPERIMENT_NAME" \
  trainer.default_local_dir="$CHECKPOINT_DIR" \
  trainer.save_freq="$SAVE_FREQ" \
  trainer.test_freq="$TEST_FREQ" \
  trainer.total_training_steps="$TOTAL_TRAINING_STEPS" \
  trainer.resume_mode="$RESUME_MODE" \
  "$@"
