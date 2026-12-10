#!/usr/bin/env python3
"""Export verl FSDP actors to validated Hugging Face model directories."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SHARD_RE = re.compile(r"model_world_size_(\d+)_rank_(\d+)\.pt$")
DEFAULT_STEPS = (0, 10, 25, 50)
SCIENTIFIC_MANIFEST_KEYS = (
    "experiment",
    "model_path",
    "model_revision",
    "model_repo_id",
    "model_config_sha256",
    "model_index_sha256",
    "model_shard_sha256s",
    "sft_args_revision",
    "sft_args_sha256",
    "sft_learning_rate",
    "sft_dataset_basename",
    "sft_goal_dataset_basename",
    "sft_goal_dataset_revision",
    "sft_goal_dataset_sha256",
    "sft_goal_dataset_rows",
    "system_prompt_bytes",
    "system_prompt_sha256",
    "coord_space",
    "coord_mode",
    "transcript_format",
    "appgen_reward_mode",
    "reward_shaping",
    "dense_reward",
    "dense_reward_emission",
    "potential_alpha",
    "spa_alpha",
    "actor_lr",
    "kl_loss_coef",
    "rollout_temperature",
    "max_prompt_length",
    "max_response_length",
    "max_steps",
    "ppo_mini_batch_size",
    "actor_ppo_epochs",
    "group_size",
    "train_data_size",
    "val_data_size",
    "levels_per_round",
    "all_tasks_per_level",
    "tasks_per_level",
    "curriculum_mode",
    "simple_path_start",
    "simple_path_end",
    "simple_path_stage_steps",
    "simple_path_increment",
    "simple_path_window",
    "simple_curriculum_step",
    "simple_path_stage",
    "simple_path_ceiling",
    "simple_path_band_lower",
    "replay_prob",
    "adaptive_replay_strategy",
    "replay_prob_min",
    "replay_prob_max",
    "no_adaptive_replay",
    "use_ucb",
    "category_sampling",
    "ucb_beta_category",
    "ucb_beta_instance",
    "ucb_variant",
    "ucb_discount_category",
    "ucb_discount_instance",
    "ucb_epsilon",
    "separate_generation_prior",
    "curriculum_score_mode",
    "level_score_mode",
    "gradient_support_eps",
    "replay_buffer_size",
    "upfront_score",
    "async_pool_workers",
    "async_pool_depth",
    "preload_audit_root",
    "preload_seed_manifest_sha256",
    "sampling_scope",
    "plr_staleness_coef",
    "ued_seed",
    "gamma",
    "step_advantage_w",
    "gigpo_mode",
    "total_training_steps",
    "save_freq",
    "test_freq",
    "val_before_train",
    "trainer_resume_mode",
    "trainer_resume_from_path",
    "wandb_project",
    "wandb_group",
    "wandb_job_type",
    "wandb_name",
    "wandb_tags",
    "appgen_launcher_sha256",
    "ued_bridge_sha256",
    "mobile_env_sha256",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--base-model-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--steps", type=int, nargs="+", default=list(DEFAULT_STEPS))
    parser.add_argument("--run-manifest", type=Path)
    parser.add_argument("--run-name")
    parser.add_argument("--system-prompt", type=Path)
    parser.add_argument("--expected-prompt-sha256")
    parser.add_argument("--expected-prompt-bytes", type=int)
    parser.add_argument(
        "--model-merger",
        type=Path,
        default=Path(os.environ.get("VERL_MODEL_MERGER", "/opt/verl-agent/scripts/model_merger.py")),
    )
    parser.add_argument("--merger-python", default=sys.executable)
    parser.add_argument("--expected-world-size", type=int, default=8)
    parser.add_argument("--stability-seconds", type=float, default=5.0)
    parser.add_argument("--repo-prefix", help="HF repo prefix; each repo is <prefix>-step<N>.")
    parser.add_argument("--upload", action="store_true", help="Create private repos and upload validated models.")
    parser.add_argument("--public", action="store_true", help="Make uploaded repos public instead of private.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="Revalidate and reuse existing export directories instead of merging again.",
    )
    parser.add_argument("--plan", action="store_true", help="Validate inputs and print work without copying/merging.")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_blob_sha1(path: Path) -> str:
    """Return the Git blob id used by the Hub for a non-LFS file."""
    size = path.stat().st_size
    digest = hashlib.sha1(usedforsecurity=False)
    digest.update(f"blob {size}\0".encode("ascii"))
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_shell_manifest(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"{path}:{line_number}: malformed manifest line")
        key, encoded = line.split("=", 1)
        decoded = shlex.split(encoded, posix=True)
        if len(decoded) != 1:
            raise ValueError(f"{path}:{line_number}: expected one shell-quoted value")
        values[key] = decoded[0]
    return values


def prompt_contract(args: argparse.Namespace, manifest: dict[str, str]) -> tuple[Path, str, int]:
    prompt = args.system_prompt
    if prompt is None and manifest.get("system_prompt_path"):
        prompt = Path(manifest["system_prompt_path"])
    if prompt is None:
        raise ValueError("system prompt is required via --system-prompt or run manifest")
    prompt = prompt.resolve()
    if not prompt.is_file():
        raise FileNotFoundError(f"system prompt does not exist: {prompt}")

    expected_sha = args.expected_prompt_sha256 or manifest.get("system_prompt_sha256")
    expected_bytes_raw: Any = args.expected_prompt_bytes or manifest.get("system_prompt_bytes")
    if not expected_sha or expected_bytes_raw is None:
        raise ValueError("expected prompt SHA256 and byte length are required")
    expected_bytes = int(expected_bytes_raw)
    actual_sha = sha256_file(prompt)
    actual_bytes = prompt.stat().st_size
    if actual_sha != expected_sha or actual_bytes != expected_bytes:
        raise ValueError(
            "system prompt contract mismatch: "
            f"expected={expected_bytes}/{expected_sha} actual={actual_bytes}/{actual_sha}"
        )
    return prompt, expected_sha, expected_bytes


def actor_shards(actor_dir: Path, expected_world_size: int, stability_seconds: float) -> list[Path]:
    shards = sorted(actor_dir.glob("model_world_size_*_rank_*.pt"))
    parsed: list[tuple[Path, int, int]] = []
    for shard in shards:
        match = SHARD_RE.match(shard.name)
        if match:
            parsed.append((shard, int(match.group(1)), int(match.group(2))))
    world_sizes = {world_size for _, world_size, _ in parsed}
    ranks = {rank for _, _, rank in parsed}
    if world_sizes != {expected_world_size} or ranks != set(range(expected_world_size)):
        raise RuntimeError(
            f"incomplete FSDP actor at {actor_dir}: world_sizes={sorted(world_sizes)} "
            f"ranks={sorted(ranks)} expected=0..{expected_world_size - 1}"
        )
    if any(path.stat().st_size == 0 for path, _, _ in parsed):
        raise RuntimeError(f"zero-byte FSDP shard under {actor_dir}")
    if stability_seconds > 0:
        before = {path: (path.stat().st_size, path.stat().st_mtime_ns) for path, _, _ in parsed}
        time.sleep(stability_seconds)
        after = {path: (path.stat().st_size, path.stat().st_mtime_ns) for path, _, _ in parsed}
        if before != after:
            raise RuntimeError(f"FSDP shards changed during stability window: {actor_dir}")
    return [path for path, _, _ in parsed]


def copy_base_model(base_model: Path, target: Path) -> None:
    def ignore(_directory: str, names: list[str]) -> set[str]:
        ignored: set[str] = set()
        for name in names:
            lower = name.lower()
            if lower.startswith(("optimizer", "scheduler", "rng_state")):
                ignored.add(name)
            elif lower in {"trainer_state.json", "training_args.bin", ".env"}:
                ignored.add(name)
            elif lower.startswith("checkpoint-"):
                ignored.add(name)
        return ignored

    shutil.copytree(base_model, target, symlinks=False, ignore=ignore)


def copy_model_support_files(base_model: Path, target: Path) -> None:
    weight_suffixes = (".safetensors", ".bin", ".pt", ".pth")
    excluded_names = {"args.json", "trainer_state.json", "training_args.bin", ".env"}
    for source in base_model.iterdir():
        if not source.is_file() or source.name.startswith("."):
            continue
        lower = source.name.lower()
        if lower in excluded_names or lower.endswith(weight_suffixes):
            continue
        if source.stat().st_size > 32 * 1024 * 1024:
            continue
        destination = target / source.name
        if not destination.exists():
            shutil.copy2(source, destination)


def config_signature(config: dict[str, Any]) -> dict[str, Any]:
    text_config = config.get("text_config") or {}
    vision_config = config.get("vision_config") or {}
    return {
        "model_type": config.get("model_type"),
        "architectures": config.get("architectures"),
        "vocab_size": config.get("vocab_size", text_config.get("vocab_size")),
        "hidden_size": config.get("hidden_size", text_config.get("hidden_size")),
        "vision_model_type": vision_config.get("model_type"),
        "vision_hidden_size": vision_config.get("hidden_size"),
    }


def validate_config(base_model: Path, target: Path) -> dict[str, Any]:
    base_path = base_model / "config.json"
    target_path = target / "config.json"
    if not base_path.is_file() or not target_path.is_file():
        raise FileNotFoundError("base and exported model must both contain config.json")
    base_config = json.loads(base_path.read_text(encoding="utf-8"))
    target_config = json.loads(target_path.read_text(encoding="utf-8"))
    base_signature = config_signature(base_config)
    target_signature = config_signature(target_config)
    if base_signature != target_signature:
        raise ValueError(f"model config changed during export: base={base_signature} target={target_signature}")
    weights = sorted(target.glob("*.safetensors"))
    if not weights:
        raise FileNotFoundError(f"no safetensors weights in {target}")
    return target_signature


TOKENIZER_CONTRACT_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
)


def validate_tokenizer_file_parity(base_model: Path, target: Path) -> dict[str, int]:
    """Require every tokenizer contract file in the seed model to be byte-identical."""
    compared = 0
    for name in TOKENIZER_CONTRACT_FILES:
        base_path = base_model / name
        if not base_path.is_file():
            continue
        target_path = target / name
        if not target_path.is_file():
            raise FileNotFoundError(f"exported model is missing tokenizer contract file: {name}")
        if sha256_file(base_path) != sha256_file(target_path):
            raise ValueError(f"tokenizer contract changed during export: {name}")
        compared += 1
    if compared == 0:
        raise FileNotFoundError(f"base model has no recognized tokenizer contract files: {base_model}")
    return {"tokenizer_contract_files": compared}


def validate_processor_parity(base_model: Path, target: Path) -> dict[str, int]:
    """Compare real text/image processor outputs, including defaults added on save."""
    import torch
    from PIL import Image
    from transformers import AutoProcessor

    base_processor = AutoProcessor.from_pretrained(base_model, trust_remote_code=True)
    target_processor = AutoProcessor.from_pretrained(target, trust_remote_code=True)
    image = Image.new("RGB", (96, 64), (17, 99, 201))
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": "Tap the blue button, then type 테스트 123."},
            ],
        }
    ]
    base_text = base_processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    target_text = target_processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    if base_text != target_text:
        raise ValueError("processor chat template changed during export")
    base_batch = base_processor(
        text=[base_text],
        images=[image],
        padding=True,
        return_tensors="pt",
    )
    target_batch = target_processor(
        text=[target_text],
        images=[image],
        padding=True,
        return_tensors="pt",
    )
    if set(base_batch) != set(target_batch):
        raise ValueError(
            "processor output fields changed during export: "
            f"base={sorted(base_batch)} target={sorted(target_batch)}"
        )
    tensor_values = 0
    for name in sorted(base_batch):
        base_value = base_batch[name]
        target_value = target_batch[name]
        if not isinstance(base_value, torch.Tensor) or not isinstance(target_value, torch.Tensor):
            if base_value != target_value:
                raise ValueError(f"processor output changed during export: {name}")
            continue
        if (
            base_value.shape != target_value.shape
            or base_value.dtype != target_value.dtype
            or not torch.equal(base_value, target_value)
        ):
            raise ValueError(
                f"processor tensor changed during export: {name} "
                f"base={tuple(base_value.shape)}/{base_value.dtype} "
                f"target={tuple(target_value.shape)}/{target_value.dtype}"
            )
        tensor_values += base_value.numel()
    return {
        "processor_probe_fields": len(base_batch),
        "processor_probe_tensor_values": tensor_values,
    }


def validate_transformers_load(target: Path) -> dict[str, int]:
    import torch
    import transformers
    from transformers import AutoConfig, AutoProcessor

    AutoConfig.from_pretrained(target, trust_remote_code=True)
    try:
        AutoProcessor.from_pretrained(target, trust_remote_code=True)
    except Exception:
        from transformers import AutoTokenizer

        AutoTokenizer.from_pretrained(target, trust_remote_code=True)

    model_class = getattr(transformers, "AutoModelForImageTextToText", None)
    if model_class is None:
        model_class = getattr(transformers, "AutoModelForVision2Seq", None)
    if model_class is None:
        raise RuntimeError("installed transformers has no image-text auto model class")
    model = model_class.from_pretrained(
        target,
        torch_dtype="auto",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    parameter_count = 0
    sampled_tensors = 0
    for parameter in model.parameters():
        if parameter.device.type == "meta":
            raise RuntimeError("exported model still contains meta-device parameters")
        parameter_count += parameter.numel()
        if sampled_tensors < 32 and parameter.numel():
            sample = parameter.detach().reshape(-1)[:1024].float().cpu()
            if not torch.isfinite(sample).all().item():
                raise RuntimeError("exported model contains non-finite sampled weights")
            sampled_tensors += 1
    if parameter_count == 0:
        raise RuntimeError("exported model has no parameters")
    del model
    gc.collect()
    return {"parameter_count": parameter_count, "sampled_tensors": sampled_tensors}


def write_export_manifest(
    target: Path,
    run_name: str,
    step: int,
    prompt: Path,
    prompt_sha: str,
    prompt_bytes: int,
    source_kind: str,
    source_manifest: Path | None,
    run_values: dict[str, str],
    model_signature: dict[str, Any],
    load_stats: dict[str, int],
) -> None:
    shutil.copy2(prompt, target / "appgen_system_prompt.txt")
    scientific_values = {
        key: (Path(value).name if key == "model_path" else value)
        for key in SCIENTIFIC_MANIFEST_KEYS
        if (value := run_values.get(key)) is not None
    }
    payload = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_name": run_name,
        "global_step": step,
        "source": source_kind,
        "system_prompt": {
            "filename": "appgen_system_prompt.txt",
            "bytes": prompt_bytes,
            "sha256": prompt_sha,
        },
        "run_manifest_sha256": sha256_file(source_manifest) if source_manifest else None,
        "training_contract": scientific_values,
        "model_config": model_signature,
        "load_validation": load_stats,
    }
    (target / "appgen_grpo_manifest.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def validate_existing_export(
    target: Path,
    base_model: Path,
    run_name: str,
    step: int,
    prompt_sha: str,
    prompt_bytes: int,
) -> dict[str, int]:
    exported_prompt = target / "appgen_system_prompt.txt"
    export_manifest = target / "appgen_grpo_manifest.json"
    if not exported_prompt.is_file() or not export_manifest.is_file():
        raise FileNotFoundError(f"existing export lacks AppGen prompt/manifest files: {target}")
    if exported_prompt.stat().st_size != prompt_bytes or sha256_file(exported_prompt) != prompt_sha:
        raise ValueError(f"existing export has the wrong system prompt: {target}")
    payload = json.loads(export_manifest.read_text(encoding="utf-8"))
    if payload.get("run_name") != run_name or payload.get("global_step") != step:
        raise ValueError(f"existing export manifest does not match run/step: {target}")
    recorded_prompt = payload.get("system_prompt") or {}
    if recorded_prompt.get("sha256") != prompt_sha or recorded_prompt.get("bytes") != prompt_bytes:
        raise ValueError(f"existing export manifest has the wrong prompt contract: {target}")
    validate_config(base_model, target)
    stats = validate_tokenizer_file_parity(base_model, target)
    stats.update(validate_processor_parity(base_model, target))
    stats.update(validate_transformers_load(target))
    return stats


def validate_remote_upload(api: Any, repo_id: str, target: Path, public: bool) -> dict[str, int]:
    """Validate a Hub upload from metadata without downloading model weights."""
    local_files: dict[str, Path] = {}
    for path in sorted(target.rglob("*")):
        if path.is_symlink():
            raise RuntimeError(f"export contains a symlink that cannot be validated: {path}")
        if path.is_file():
            local_files[path.relative_to(target).as_posix()] = path
    if not local_files:
        raise RuntimeError(f"export directory has no files: {target}")

    index_path = target / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"exported model is missing model.safetensors.index.json: {target}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"invalid or empty safetensors weight map: {index_path}")
    indexed_shards = {str(name) for name in weight_map.values()}
    local_shards = {name for name in local_files if name.endswith(".safetensors")}
    if indexed_shards != local_shards:
        raise RuntimeError(
            "safetensors index/file mismatch: "
            f"indexed={sorted(indexed_shards)} local={sorted(local_shards)}"
        )

    info = api.model_info(repo_id, files_metadata=True)
    siblings = list(info.siblings)
    remote_files = {item.rfilename: item for item in siblings}
    if len(remote_files) != len(siblings):
        raise RuntimeError(f"remote repository contains duplicate file names: {repo_id}")
    remote_names = set(remote_files)
    local_names = set(local_files)
    allowed_hub_files = {".gitattributes"}
    missing = local_names - remote_names
    unexpected = remote_names - local_names - allowed_hub_files
    if missing or unexpected:
        raise RuntimeError(
            f"remote file-set mismatch for {repo_id}: "
            f"missing={sorted(missing)} unexpected={sorted(unexpected)}"
        )

    lfs_files = 0
    remote_bytes = 0
    for name, path in local_files.items():
        sibling = remote_files[name]
        local_size = path.stat().st_size
        remote_size = getattr(sibling, "size", None)
        if remote_size != local_size:
            raise RuntimeError(
                f"remote size mismatch for {repo_id}/{name}: "
                f"local={local_size} remote={remote_size}"
            )
        remote_bytes += local_size
        lfs = getattr(sibling, "lfs", None)
        if lfs is not None:
            lfs_files += 1
            lfs_size = getattr(lfs, "size", None)
            lfs_sha = getattr(lfs, "sha256", None)
            if lfs_size != local_size or not isinstance(lfs_sha, str) or not re.fullmatch(
                r"[0-9a-f]{64}", lfs_sha
            ):
                raise RuntimeError(f"invalid remote LFS metadata for {repo_id}/{name}")
            # Full weight re-hashing would reread many GB from the training filesystem.
            # Hub LFS is content addressed, so require its oid and compare content hashes
            # for every smaller LFS support file while validating weight size/index exactly.
            if not name.endswith(".safetensors") and sha256_file(path) != lfs_sha:
                raise RuntimeError(f"remote LFS digest mismatch for {repo_id}/{name}")
        else:
            blob_id = getattr(sibling, "blob_id", None)
            if not isinstance(blob_id, str) or git_blob_sha1(path) != blob_id:
                raise RuntimeError(f"remote Git blob mismatch for {repo_id}/{name}")

    if bool(info.private) != (not public):
        raise RuntimeError(
            f"remote visibility mismatch for {repo_id}: expected_private={not public} "
            f"actual_private={info.private}"
        )
    if public and bool(getattr(info, "gated", False)):
        raise RuntimeError(f"public repository is unexpectedly gated: {repo_id}")
    if bool(getattr(info, "disabled", False)):
        raise RuntimeError(f"remote repository is disabled: {repo_id}")
    return {
        "remote_files": len(remote_names),
        "remote_bytes": remote_bytes,
        "weight_shards": len(local_shards),
        "indexed_tensors": len(weight_map),
        "lfs_files": lfs_files,
    }


def upload_models(targets: dict[int, Path], repo_prefix: str, public: bool) -> None:
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    api = HfApi(token=token)
    api.whoami()
    for step, target in targets.items():
        repo_id = f"{repo_prefix}-step{step}"
        print(f"[hf-export] uploading validated step {step} -> {repo_id} private={not public}")
        api.create_repo(repo_id, repo_type="model", private=not public, exist_ok=True)
        api.upload_folder(
            folder_path=str(target),
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"AppGen GRPO global step {step}",
        )
        stats = validate_remote_upload(api, repo_id, target, public)
        print(
            f"[hf-export] remote validation passed: {repo_id} "
            f"files={stats['remote_files']} weights={stats['weight_shards']} "
            f"bytes={stats['remote_bytes']}"
        )


def main() -> int:
    args = parse_args()
    checkpoint_root = args.checkpoint_root.resolve()
    base_model = args.base_model_dir.resolve()
    output_root = args.output_root.resolve()
    source_manifest = args.run_manifest.resolve() if args.run_manifest else None
    run_values = {}
    if source_manifest:
        if source_manifest.suffix == ".json":
            payload = json.loads(source_manifest.read_text(encoding="utf-8"))
            run_values = {
                "run_name": payload["arm"],
                "system_prompt_sha256": payload["system_prompt_sha256"],
                "system_prompt_bytes": payload["system_prompt_bytes"],
                "model_revision": payload["initialization"],
                "model_index_sha256": payload["model_index_sha256"],
            }
            for key, value in payload["environment"].items():
                if key.lower() in SCIENTIFIC_MANIFEST_KEYS and key != "MODEL_PATH":
                    run_values[key.lower()] = value
        else:
            run_values = parse_shell_manifest(source_manifest)
    run_name = args.run_name or run_values.get("run_name")
    if not run_name:
        raise ValueError("run name is required via --run-name or run manifest")
    if source_manifest and run_values.get("run_name") not in {None, run_name}:
        raise ValueError("--run-name does not match run_manifest.env")
    if not base_model.is_dir():
        raise FileNotFoundError(f"base model directory does not exist: {base_model}")
    prompt, prompt_sha, prompt_bytes = prompt_contract(args, run_values)
    steps = list(dict.fromkeys(args.steps))
    if not steps or any(step < 0 for step in steps):
        raise ValueError("--steps must contain non-negative integers")
    if args.upload and not args.repo_prefix:
        raise ValueError("--repo-prefix is required with --upload")
    if args.overwrite and args.reuse:
        raise ValueError("--overwrite and --reuse are mutually exclusive")

    work: list[tuple[int, Path | None, Path, str]] = []
    for step in steps:
        actor = checkpoint_root / f"global_step_{step}" / "actor"
        source_kind = f"global_step_{step}/actor"
        if step == 0 and not any(actor.glob("model_world_size_*_rank_*.pt")):
            actor = None
            source_kind = "base_sft_checkpoint"
        elif not actor.is_dir():
            raise FileNotFoundError(f"missing actor checkpoint: {actor}")
        target = output_root / f"{run_name}-step{step}"
        work.append((step, actor, target, source_kind))
        print(f"[hf-export] step={step} source={actor or base_model} target={target}")

    actor_work = [(step, actor) for step, actor, _, _ in work if actor is not None]
    if actor_work and not args.model_merger.is_file():
        raise FileNotFoundError(f"verl model merger does not exist: {args.model_merger}")
    if args.plan:
        for step, actor in actor_work:
            shards = actor_shards(
                actor,
                args.expected_world_size,
                args.stability_seconds,
            )
            print(
                f"[hf-export] plan actor validated step={step} "
                f"shards={len(shards)}/{args.expected_world_size}"
            )
        print(
            "[hf-export] plan validated actor shards and model merger; "
            "no merge or upload performed"
        )
        return 0

    output_root.mkdir(parents=True, exist_ok=True)
    exported: dict[int, Path] = {}
    for step, actor, target, source_kind in work:
        if target.exists():
            if args.reuse:
                load_stats = validate_existing_export(
                    target,
                    base_model,
                    run_name,
                    step,
                    prompt_sha,
                    prompt_bytes,
                )
                exported[step] = target
                print(
                    f"[hf-export] reused validated step={step} "
                    f"parameters={load_stats['parameter_count']}"
                )
                continue
            if not args.overwrite:
                raise FileExistsError(f"target already exists; pass --overwrite to replace it: {target}")
            shutil.rmtree(target)
        temporary = output_root / f".{target.name}.tmp-{os.getpid()}"
        if temporary.exists():
            shutil.rmtree(temporary)
        try:
            if actor is None:
                copy_base_model(base_model, temporary)
            else:
                actor_shards(actor, args.expected_world_size, args.stability_seconds)
                temporary.mkdir(parents=True)
                subprocess.run(
                    [
                        args.merger_python,
                        str(args.model_merger),
                        "merge",
                        "--backend",
                        "fsdp",
                        "--local_dir",
                        str(actor),
                        "--target_dir",
                        str(temporary),
                    ],
                    check=True,
                )
                copy_model_support_files(base_model, temporary)
            model_signature = validate_config(base_model, temporary)
            load_stats = validate_tokenizer_file_parity(base_model, temporary)
            load_stats.update(validate_processor_parity(base_model, temporary))
            load_stats.update(validate_transformers_load(temporary))
            write_export_manifest(
                temporary,
                run_name,
                step,
                prompt,
                prompt_sha,
                prompt_bytes,
                source_kind,
                source_manifest,
                run_values,
                model_signature,
                load_stats,
            )
            temporary.rename(target)
            exported[step] = target
            print(
                f"[hf-export] validated step={step} parameters={load_stats['parameter_count']} "
                f"prompt={prompt_bytes}/{prompt_sha}"
            )
        except Exception:
            if temporary.exists():
                shutil.rmtree(temporary)
            raise

    if args.upload:
        upload_models(exported, args.repo_prefix, args.public)
    else:
        print("[hf-export] local export complete; no network upload performed (add --upload explicitly)")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        FileExistsError,
        FileNotFoundError,
        ImportError,
        RuntimeError,
        ValueError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"[hf-export][error] {exc}", file=sys.stderr)
        raise SystemExit(1)
