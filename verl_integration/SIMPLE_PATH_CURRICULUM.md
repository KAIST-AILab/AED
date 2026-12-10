# Simple Path Curriculum

`simple_path` is a flag-gated, non-adaptive GRPO control. The default remains
`adaptive`, so existing PLR/D-UCB/ACCEL recipes are unchanged.

## Selection rule

- Categories follow a deterministic weighted-deficit schedule with a uniform
  target. For every prefix, category row counts differ by at most one.
- Environments within a category are selected least-visited first; reward and
  learnability never affect this control.
- Exactly one task row is taken from each selected environment, even when the
  legacy `all_tasks_per_level` flag is enabled. This keeps row-level category
  allocation exact.
- At simple training round `t`:

  ```text
  stage   = floor(t / SIMPLE_PATH_STAGE_STEPS)
  ceiling = min(SIMPLE_PATH_END,
                SIMPLE_PATH_START + stage * SIMPLE_PATH_INCREMENT)
  band    = [max(1, ceiling - SIMPLE_PATH_WINDOW + 1), ceiling]
  ```

  A task's difficulty is the number of verified task transitions. A task
  outside the active band is never selected.
- Startup audits the full category-by-stage Cartesian product and fails closed
  unless every category has at least one verified task in every scheduled
  path band. This prevents an apparent curriculum from silently falling back
  to easier tasks after the frontier advances.
- Simple rows receive actor gradient immediately. PLR upfront scoring, UCB,
  ACCEL edits, and learnability-based admission are disabled in this mode.

The default schedule is `4 -> 6 -> 8 -> ... -> 20`, advancing every 10
successfully materialized train batches with a four-length active window. Once
the final ceiling is reached, longer runs remain on that final validated band.

## Runtime prerequisite

The launcher is a verl-agent launcher, not a standalone Python entry point.
Run it inside an image built from
`verl_integration/Dockerfile.verl_training` (Python 3.12, verl-agent,
vLLM, and the AppGen runtime patches). The root `requirements.txt` is for app
generation/SFT and is not a substitute for this image.

Download the public training pools and fixed 107-task Qwen3 held-out first:

```bash
pip install huggingface_hub hf_transfer
export HF_TRAIN_REPO=<training-dataset-id>
export HF_SFT_REPO=<sft-dataset-id>
export HF_EVAL_REPO=<held-out-dataset-id>
export SEED_MODEL_REPO=<seed-model-id>
export SEED_MODEL_REVISION=<immutable-revision>
export Q3_MODEL_REPO=<qwen3-sft-model-id>
export Q3_MODEL_REVISION=<immutable-revision>
INCLUDE_Q3_ASSETS=1 DATA_ROOT=/data/appgen \
  bash scripts/download_training_data.sh
```

Build the runtime image and run its build-time regression gates:

```bash
BASE_IMAGE=your-registry/appgen@sha256:<digest> \
IMAGE=your-registry/appgen:q3-simple-path \
  bash scripts/docker_build_verl_training.sh
```

Mount `DATA_ROOT` at the same path in the container and launch the pinned Qwen3
recipe with:

```bash
DATA_ROOT=/data/appgen \
MODEL_REVISION=<immutable-revision> \
WANDB_PROJECT=appgen-ued-grpo \
bash scripts/run_q3_simple_path_grpo.sh
```

Set `Q3_MODEL_REPO` and `Q3_MODEL_REVISION` while downloading the SFT
initializer, then pass the same immutable revision as `MODEL_REVISION` when
launching. The wrapper pins that local initializer,
normalized coordinates, `inline_history`, and the exact checked-in 3702-byte
system prompt. It fails before allocating GPUs if the prompt SHA, preload pool,
107-task held-out, SFT goal data, launcher registry, or verl runtime is absent.
Defaults reproduce the intended control: 32 task rows, group size 8, eight
GPUs, actor LR `5e-7`, PPO mini-batch 128, validation every 5 steps, checkpoint
every 10 steps, and 100 total steps. Every value remains explicitly
overridable through an environment variable.

## Generic flag interface

For an already configured verl-agent runtime, the underlying flag interface is:

Dense, route-neutral PBRS:

```bash
UED_CURRICULUM_MODE=simple_path \
APPGEN_REWARD_MODE=dense \
SIMPLE_PATH_START=4 \
SIMPLE_PATH_END=20 \
SIMPLE_PATH_STAGE_STEPS=10 \
SIMPLE_PATH_INCREMENT=2 \
SIMPLE_PATH_WINDOW=4 \
bash verl_integration/config/uedgpo_qwen25vl.sh
```

Exact sparse completion reward:

```bash
UED_CURRICULUM_MODE=simple_path \
APPGEN_REWARD_MODE=sparse \
bash verl_integration/config/uedgpo_qwen25vl.sh
```

Reward modes are independent of curriculum selection:

- `sparse`: `REWARD_SHAPING=gated_spa`, `SPA_ALPHA=0`, terminal emission,
  `step_advantage_w=0`.
- `dense`: `REWARD_SHAPING=potential_pbrs`, delta emission, default
  `POTENTIAL_ALPHA=0.5`, `step_advantage_w=1`.
- `custom` (default): preserves the existing reward environment variables.

Validate flag resolution without importing verl or launching a GPU:

```bash
APPGEN_CONFIG_ONLY=1 \
UED_CURRICULUM_MODE=simple_path \
APPGEN_REWARD_MODE=dense \
ACTOR_LR=5e-7 \
PPO_MINI_BATCH_SIZE=128 \
bash verl_integration/config/uedgpo_qwen25vl.sh
```

Runtime telemetry includes `curriculum_mode`, `simple_curriculum_step`,
`simple_path_stage`, `simple_path_band_lower`, and `simple_path_ceiling`.
Checkpoints persist the exact
stage and per-level task rotation; resuming with a different mode or schedule
fails rather than silently changing the experiment.
The pinned wrapper also writes a secret-free resolved configuration to
`$OUTPUT_DIR/run_contract.json`, including model/prompt revisions, reward,
optimizer, data paths, and curriculum schedule.

Run the focused local contract tests with:

```bash
python3 -m unittest \
  verl_integration.tests.test_simple_path_curriculum \
  verl_integration.tests.test_simple_path_launcher \
  verl_integration.tests.test_potential_pbrs_v32
```
