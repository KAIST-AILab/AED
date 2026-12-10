"""Run the simulator-only Qwen3 SFT recipe using the published NGC bundle."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

from training.inputs import file_digest, load_lock, verify
from training.prepare_sft import prepare

ROOT = Path(__file__).resolve().parents[1]
PROMPT = ROOT / "prompts/system_prompt_qwen3_ngc_sft.txt"
PROMPT_SHA = "67ff8adb0e78a617f3d0edcf196d4e4cc3239967a8c30619fc5afc14484ee8c0"


def get_options(args, dataset):
    return {
        "model": str(args.base), "use_hf": "true", "model_type": "qwen3_vl",
        "template": "qwen3_vl", "dataset": str(dataset), "output_dir": str(args.output),
        "system": PROMPT.read_text(encoding="utf-8"), "train_type": "full",
        "freeze_vit": "true", "freeze_aligner": "true", "freeze_llm": "false",
        "torch_dtype": "bfloat16", "attn_impl": "flash_attn",
        "gradient_checkpointing": "true", "vit_gradient_checkpointing": "false",
        "loss_scale": "default", "max_length": "8192", "max_pixels": "2629536",
        "packing": "false", "lazy_tokenize": "true", "truncation_strategy": "delete",
        "split_dataset_ratio": "0", "eval_strategy": "no", "dataset_num_proc": "1",
        "per_device_train_batch_size": "4", "gradient_accumulation_steps": "4",
        "num_train_epochs": "1", "learning_rate": "2.5e-7", "weight_decay": "0.1",
        "adam_beta1": "0.9", "adam_beta2": "0.95", "adam_epsilon": "1e-8",
        "max_grad_norm": "1", "lr_scheduler_type": "cosine", "warmup_ratio": "0.05",
        "optim": "adamw_torch", "optimizer": "aed_arm_e_adamw",
        "external_plugins": str(ROOT / "training/optimizer.py"),
        "deepspeed": str(ROOT / "training/zero2.json"), "seed": "42", "data_seed": "42",
        "report_to": "none", "push_to_hub": "false", "add_version": "false",
        "save_strategy": "steps", "save_steps": "25", "save_total_limit": "6",
        "save_only_model": "false",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "bundle", "output"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--resume", type=lambda value: Path(value).resolve())
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    if file_digest(PROMPT, "sha256") != PROMPT_SHA:
        raise ValueError("SFT prompt changed")
    dataset = args.output / "ngc-train.jsonl"
    options = get_options(args, dataset)
    manifest = {
        "status": "reconstructed", "options": options | {"system": PROMPT.name},
        "system_prompt_sha256": PROMPT_SHA, "world_size": 2,
        "base_revision": load_lock("base")["revision"],
        "ngc_revision": load_lock("ngc")["revision"],
        "optimizer_sha256": file_digest(ROOT / "training/optimizer.py", "sha256"),
        "deepspeed_sha256": file_digest(ROOT / "training/zero2.json", "sha256"),
    }
    if args.plan:
        print(json.dumps(manifest, indent=2))
        return

    import torch

    if torch.cuda.device_count() != 2:
        raise ValueError("The paper SFT geometry requires exactly 2 visible GPUs")
    verify(load_lock("base"), args.base)
    path = args.output / "sft-run.json"
    if args.resume:
        if args.resume.parent != args.output:
            raise ValueError("Resume from a checkpoint in the original output directory")
        if not (args.resume / "trainer_state.json").is_file() or not list(args.resume.rglob("*optim_states.pt")):
            raise ValueError("Resume requires the complete DeepSpeed checkpoint")
        manifest["prepared_data_sha256"] = file_digest(dataset, "sha256")
        if json.loads(path.read_text()) != manifest:
            raise ValueError("Resolved training contract differs from the original run")
        verify(load_lock("ngc"), args.bundle)
        options["resume_from_checkpoint"] = str(args.resume)
    else:
        if args.output.exists() and any(args.output.iterdir()):
            raise ValueError("Use an empty output directory")
        prepare(args.bundle, dataset)
        manifest["prepared_data_sha256"] = file_digest(dataset, "sha256")
        path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    command = ["swift", "sft"]
    for name, value in options.items():
        command.extend((f"--{name}", value))
    env = os.environ | {"NPROC_PER_NODE": "2", "MAX_PIXELS": "2629536", "WANDB_MODE": "disabled"}
    subprocess.run(command, cwd=ROOT, env=env, check=True)
    final = args.output / "checkpoint-113"
    if not final.is_dir():
        raise FileNotFoundError("Expected the final SFT checkpoint at step 113")
    shutil.copyfile(PROMPT, final / "appgen_system_prompt.txt")
    shutil.copyfile(path, final / "appgen_sft_manifest.json")


if __name__ == "__main__":
    main()
