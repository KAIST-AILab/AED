# Training and evaluation

The commands use a separate image for each stack. Read [data acquisition](data.md) and [the validation status](release_status.md) before running a full recipe.

Build from the repository root in tmux. The training images target Linux amd64.

```bash
docker build --platform linux/amd64 -f Dockerfile.training --target generation -t aed-generation:local .
docker build --platform linux/amd64 -f Dockerfile.training --target sft -t aed-sft:local .
docker build --platform linux/amd64 -f Dockerfile.training --target grpo -t aed-grpo:local .
```

Use absolute host paths and keep the mounts stable when resuming.

```bash
export DATA_DIR="$PWD/.repro/training-inputs"
export RUN_DIR="$PWD/.repro/training-runs"
export CACHE_DIR="$PWD/.repro/training-cache"
mkdir -p "$DATA_DIR" "$RUN_DIR" "$CACHE_DIR"
```

## Generate one AppGen environment

The pre-generated pool works without a provider account. To generate an environment, explicitly pass a provider credential and use a fresh writable output directory. Run generation in tmux.

```bash
docker run --rm -e GOOGLE_API_KEY -v "$RUN_DIR:/runs" aed-generation:local \
  python main.py --category shopping --two-stage --task-count 1 --workers 1 \
  --seed 42 --model gemini-3-flash-preview --out /runs/new-shopping
```

## Supervised fine-tuning

The plan command resolves the recipe on CPU.

```bash
python -m training.sft --base /inputs/base --bundle /inputs/ngc --output /runs/sft --plan
```

Use two assigned H200 GPUs. The full recipe uses 4 examples per GPU and 4 accumulation steps. The runner verifies the base checkpoint and NGC bundle, builds the Swift JSONL, then writes a local run manifest and trains. A full run should produce `checkpoint-113` with the exact SFT prompt sidecar.

```bash
docker run --rm --gpus '"device=0,1"' --shm-size=8g \
  -v "$DATA_DIR:/inputs:ro" -v "$RUN_DIR:/runs" -v "$CACHE_DIR:/cache" aed-sft:local \
  python -m training.sft --base /inputs/base --bundle /inputs/ngc --output /runs/sft
```

Resume with the same mounts and command plus `--resume /runs/sft/checkpoint-25`. Keep the DeepSpeed files, trainer state, and prepared dataset. This recipe saves optimizer and RNG state. The historical arm E args sidecar records model-only saves.

## Adaptive UED-GRPO

The release configuration uses the pinned arm E initializer by default. Pass `--local-sft` with `--model /runs/sft/checkpoint-113` for a run initialized from newly trained weights.

```bash
python -m training.grpo --model /inputs/sft --environments /inputs/envs --output /runs/aed --plan
docker run --rm --gpus all --shm-size=32g \
  -v "$DATA_DIR:/inputs:ro" -v "$RUN_DIR:/runs" -v "$CACHE_DIR:/cache" aed-grpo:local \
  python -m training.grpo --model /inputs/sft --environments /inputs/envs --output /runs/aed
```

Use `--gpus all` only on a dedicated host with exactly eight assigned H200s, or explicitly list the eight authorized GPU IDs. The two-GPU SFT and eight-GPU GRPO commands are for assigned training hosts; do not run them on this server, where only GPU 2 is authorized. The runner checks the visible world size. The default finite pool stops if an unseen category/difficulty cell is exhausted. An explicit `--live-generation` with `-e GOOGLE_API_KEY` enables background replenishment and synchronous fallback. The exact provider responses and background timing can vary.

Run controls in separate output directories.

| `--arm` | Change |
| --- | --- |
| `adaptive` | Hierarchical discounted UCB and PBRS |
| `sparse` | Verified terminal completion and trajectory-only advantage |
| `random-replay` | Uniform category then scored environment at replay time |
| `stale-replay` | Highest elapsed time since the last completed selection |
| `stationary-ucb` | Same hierarchical UCB with undiscounted statistics |

These Table 10 and Table 11 controls are reconstructed from the available sources. The historical fixed path control has its own [launcher contract](../verl_integration/SIMPLE_PATH_CURRICULUM.md). It changes new/replay semantics. The shared launcher's `random_pool` option always samples trainable fixed levels and implements a different comparison.

Resume by appending `--resume /runs/aed/checkpoints/global_step_40` to the original command. Keep the complete model, optimizer, extra state, dataloader, teacher state, generated environments, and run manifest. Use the same output directory, mount paths, source and world size. The static-pool order and task-rotation state are restored. In-flight external generation and distributed rollout sampling have no bitwise replay guarantee.

## Export

The export process checks the saved FSDP shards, model config, tokenizer, processor outputs, and the prompt sidecar. It accepts the public run manifest and defaults to local export. Adjust `--base-model-dir` to the initializer actually used.

```bash
docker run --rm -v "$DATA_DIR:/inputs:ro" -v "$RUN_DIR:/runs" aed-grpo:local \
  python scripts/export_verl_fsdp_to_hf.py \
  --checkpoint-root /runs/aed/checkpoints --base-model-dir /inputs/sft \
  --output-root /runs/aed-hf --steps 100 --run-manifest /runs/aed/grpo-run.json \
  --system-prompt prompts/system_prompt_mobile_use_sft_v1.txt
```

## Evaluate

For the released checkpoint and the nine benchmark suites, follow the [existing checkpoint evaluation guide](../repro/README.md). The evaluation launcher and frozen adapter retain the original checkpoint identity checks. Static evaluators retain their 1000 denominator and Android keeps the archived 999 projection.

Run synthetic held-out evaluation of a local export using the exact exported prompt and normalized AppGen projection. The standalone evaluator and v32's in-training deterministic validation are separate execution paths. Record each output independently.

```bash
docker run --rm --gpus 'device=0' -v "$DATA_DIR:/inputs:ro" -v "$RUN_DIR:/runs" aed-grpo:local \
  python eval/eval_appgen.py --model_path /runs/aed-hf/adaptive-step100 \
  --env_dir /inputs/envs/eval_v1_30 --launcher_registry /inputs/envs/launcher_registry.yaml \
  --transcript_format inline_history --max_turns 25 --max_new_tokens 512 \
  --max_pixels 2629536 --output_file /runs/appgen-heldout.json
```

Run `--plan` or the documented CPU tests before a training job. The checkpoint evaluation campaign has completed. On the development server GPU 2 remains the only assigned GPU, with the resident model service loaded. Keep multi-GPU jobs off this host while that restriction applies.
