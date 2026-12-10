"""Run the paper-shaped, reconstructed Qwen3-v32 training configuration."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from scripts.build_seed12_v32 import upgrade
from training.inputs import file_digest, load_lock, verify

ROOT = Path(__file__).resolve().parents[1]
PROMPT = ROOT / "prompts/system_prompt_mobile_use_sft_v1.txt"
PROMPT_SHA256 = "59ac91119c8b6f2aa92395b6a8507f5a6a82e407799b5104a7d3b82368f8caba"
SELECTORS = {
    "adaptive": "discounted_ucb",
    "sparse": "discounted_ucb",
    "random-replay": "uniform",
    "stale-replay": "staleness",
    "stationary-ucb": "stationary_ucb",
}


def launch_config(args, seed_manifest):
    output = args.output
    data = args.environments
    settings = {
        "MODEL_PATH": str(args.model),
        "MOBILE_SYSTEM_PROMPT_PATH": str(PROMPT),
        "TRAIN_DATA_SIZE": "32",
        "TRAIN_DATASET_SIZE": "32",
        "VAL_DATA_SIZE": "107",
        "LEVELS_PER_ROUND": "4",
        "ALL_TASKS_PER_LEVEL": "True",
        "GROUP_SIZE": "8",
        "N_GPUS_PER_NODE": "8",
        "ACTOR_LR": "5e-7",
        "PPO_MINI_BATCH_SIZE": "128",
        "ROLLOUT_TEMPERATURE": "0.7",
        "MAX_PROMPT_LENGTH": "8192",
        "MAX_RESPONSE_LENGTH": "256",
        "MAX_STEPS": "25",
        "MT_RL_MAX_TURNS": "25",
        "MT_RL_STRIP_PAST_THINK": "1",
        "MAX_PIXELS": "2629536",
        "POLICY_HISTORY_LENGTH": "25",
        "TRANSCRIPT_FORMAT": "inline_history",
        "COORD_SPACE": "normalized",
        "APPGEN_REWARD_MODE": "sparse" if args.arm == "sparse" else "dense",
        "POTENTIAL_ALPHA": "0.5",
        "STEP_ADVANTAGE_W": "0.5",
        "UED_SEED": "0",
        "UED_USE_UCB": "True",
        "UED_UCB_VARIANT": "discounted",
        "UED_CATEGORY_SAMPLING": "target_prior",
        "UED_SEPARATE_GENERATION_PRIOR": "True",
        "UED_CURRICULUM_SCORE_MODE": "binary_frontier",
        "UED_LEVEL_SCORE_MODE": "episode",
        "PLR_STALENESS_COEF": "0.0",
        "REPLAY_BUFFER_SIZE": "100",
        "ADAPTIVE_REPLAY_STRATEGY": "gradient_support",
        "REPLAY_PROB_MIN": "0.5",
        "REPLAY_PROB_MAX": "0.7",
        "ASYNC_POOL_WORKERS": "2" if args.live_generation else "0",
        "ASYNC_POOL_DEPTH": "1" if args.live_generation else "0",
        "APPGEN_ASYNC_EXPECTED_SERVERS": "4",
        "APPGEN_ASYNC_MAX_INFLIGHT": "32",
        "APPGEN_ASYNC_PER_SERVER": "8",
        "APPGEN_PARQUET_DIR": str(output / "geometry"),
        "PRELOAD_SEED_MANIFEST": str(seed_manifest),
        "PRELOAD_ENVS": os.pathsep.join(str(data / name) for name in ("preload_v5/base", "preload_v5/easy")),
        "ENV_POOL": os.pathsep.join(str(data / name) for name in (
            "grpo_env_pool_v5", "preload_v5/easy", "preload_v5/uniform",
        )),
        "HELDOUT_ENVS": str(data / "eval_v1_30"),
        "LAUNCHER_REGISTRY": str(args.registry or data / "launcher_registry.yaml"),
        "OUTPUT_DIR": str(output / "generated"),
        "APPGEN_GROUP_GATED_CREDIT": "False",
        "TRAINER_LOGGERS": "[console]",
        "TOTAL_TRAINING_STEPS": "100",
        "SAVE_FREQ": "10",
        "TEST_FREQ": "5",
    }
    overrides = [
        "+env.warmup_levels=12",
        "+env.ucb_beta_category=0.1",
        "+env.ucb_beta_instance=0.1",
        f"+env.offline_pool_only={not args.live_generation}",
        f"+env.replay_selector={SELECTORS[args.arm]}",
        "actor_rollout_ref.actor.ppo_epochs=1",
        "actor_rollout_ref.rollout.dtype=bfloat16",
        "trainer.experiment_name=aed_" + args.arm.replace("-", "_"),
        f"trainer.default_local_dir={output / 'checkpoints'}",
        f"hydra.run.dir={output / 'hydra'}",
        f"trainer.total_training_steps={settings['TOTAL_TRAINING_STEPS']}",
        f"trainer.save_freq={settings['SAVE_FREQ']}",
        f"trainer.test_freq={settings['TEST_FREQ']}",
        "trainer.resume_mode=resume_path" if args.resume else "trainer.resume_mode=disable",
    ]
    if args.resume:
        overrides.append(f"trainer.resume_from_path={args.resume}")
    return settings, overrides


def verify_resume(checkpoint):
    if not re.fullmatch(r"global_step_[1-9][0-9]*", checkpoint.name):
        raise ValueError("Resume from a complete global_step_N directory")
    required = [checkpoint / name for name in ("teacher_state.json", "data.pt")]
    for rank in range(8):
        required.extend(checkpoint / "actor" / f"{part}_world_size_8_rank_{rank}.pt"
                        for part in ("model", "optim", "extra_state"))
    missing = [str(path) for path in required if not path.is_file() or not path.stat().st_size]
    if missing:
        raise ValueError(f"Resume checkpoint is incomplete: {missing}")


def prepare_seed(root):
    source = ROOT / "config/grpo_curriculum_seed_category10_v28.json"
    payload = upgrade(json.loads(source.read_text()))
    for row in payload["environments"]:
        row["path"] = str(root / Path(row["path"]).relative_to("/data/appgen"))
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--environments", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--output", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--registry", type=lambda value: Path(value).resolve())
    parser.add_argument("--arm", choices=SELECTORS, default="adaptive")
    parser.add_argument("--live-generation", action="store_true")
    parser.add_argument("--resume", type=lambda value: Path(value).resolve())
    parser.add_argument("--local-sft", action="store_true", help="Use a newly trained local initializer")
    parser.add_argument("--plan", action="store_true", help="Print the configuration without using GPUs")
    args = parser.parse_args()
    seed = prepare_seed(args.environments)
    seed_bytes = (json.dumps(seed, indent=2) + "\n").encode()
    settings, overrides = launch_config(args, args.output / "seed12.json")
    if file_digest(PROMPT, "sha256") != PROMPT_SHA256:
        raise ValueError("Qwen3 v32 prompt changed")
    manifest = {
        "schema_version": 1,
        "status": "reconstructed",
        "arm": args.arm,
        "system_prompt_sha256": PROMPT_SHA256,
        "system_prompt_bytes": PROMPT.stat().st_size,
        "environment": settings,
        "hydra_overrides": overrides,
        "seed_sha256": hashlib.sha256(seed_bytes).hexdigest(),
        "pool_revision": load_lock("pools")["revision"],
        "initialization": "local SFT" if args.local_sft else load_lock("sft")["revision"],
        "source_files": {
            name: file_digest(ROOT / name, "sha256")
            for name in ("verl_integration/config/uedgpo_qwen25vl.sh", "verl_integration/ued_bridge.py",
                         "verl_integration/mobilegui/envs.py", "src/ued_teacher.py")
        },
    }
    if args.plan:
        print(json.dumps(manifest, indent=2))
        return
    import torch

    from training.pools import inventory, validate_splits

    if torch.cuda.device_count() != 8:
        raise ValueError("The paper-shaped configuration requires exactly 8 visible GPUs")
    if args.local_sft:
        if not (args.model / "model.safetensors.index.json").is_file():
            raise ValueError("Expected an exported local SFT model")
    else:
        verify(load_lock("sft"), args.model)
    manifest["model_index_sha256"] = file_digest(args.model / "model.safetensors.index.json", "sha256")
    for partition in ("train", "heldout"):
        verify(inventory(partition), args.environments)
    validate_splits(
        [Path(root) for root in (settings["PRELOAD_ENVS"] + os.pathsep + settings["ENV_POOL"]).split(os.pathsep)],
        Path(settings["HELDOUT_ENVS"]),
    )
    if not Path(settings["LAUNCHER_REGISTRY"]).is_file():
        raise FileNotFoundError(settings["LAUNCHER_REGISTRY"])
    for item in seed["environments"]:
        graph = json.loads(Path(item["path"]).read_text())
        lengths = sorted(len(task["transitions"]) for task in graph["tasks"])
        if lengths != sorted(item["task_lengths"]):
            raise ValueError(f"Seed task-count/length mismatch: {item['path']}")
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "grpo-run.json"
    if args.resume:
        if args.resume.parent != args.output / "checkpoints":
            raise ValueError("Resume in the original run directory")
        verify_resume(args.resume)
        original = json.loads(path.read_text())
        comparable = lambda data: data | {"hydra_overrides": [
            option for option in data["hydra_overrides"] if not option.startswith("trainer.resume")
        ]}
        if comparable(original) != comparable(manifest):
            raise ValueError("Resolved run contract differs from the original run")
    else:
        with path.open("x", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)
            handle.write("\n")
        (args.output / "seed12.json").write_bytes(seed_bytes)
    env = {key: value for key, value in os.environ.items() if key in {
        "PATH", "HOME", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES",
        "HF_HOME", "HF_HUB_CACHE", "HF_DATASETS_CACHE", "TMPDIR", "PLAYWRIGHT_BROWSERS_PATH",
        "PYTHONPATH", "LANG", "LC_ALL",
    }}
    if args.live_generation:
        env.update({key: os.environ[key] for key in ("GOOGLE_API_KEY", "GEMINI_API_KEY") if key in os.environ})
        if not (env.get("GOOGLE_API_KEY") or env.get("GEMINI_API_KEY")):
            raise ValueError("Live Gemini generation requires GOOGLE_API_KEY or GEMINI_API_KEY")
    subprocess.run(["bash", str(ROOT / "verl_integration/config/uedgpo_qwen25vl.sh"), *overrides],
                   env=env | settings, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
