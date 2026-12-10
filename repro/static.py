"""Run the existing static evaluators with pinned inputs and recorded provenance."""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

from repro.serve import MODEL_ID, MODEL_REVISION, verified_prompt
from repro.data import load_pinned_dataset

ROOT = Path(__file__).resolve().parents[1]
RELEASE = json.loads((ROOT / "repro/release.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["all", *RELEASE["static_suites"]], default="all")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="Smoke test only; never treated as a full result")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.suite == "all":
        for suite in RELEASE["static_suites"]:
            command = [sys.executable, "-m", "repro.static", "--suite", suite,
                       "--output", str(args.output / suite)]
            if args.limit:
                command += ["--limit", str(args.limit)]
            subprocess.run(command, check=True)
        return

    import datasets
    import torch
    from huggingface_hub import snapshot_download
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one evaluation GPU")
    spec = RELEASE["static_suites"][args.suite]
    args.output.mkdir(parents=True, exist_ok=True)
    receipt_path = args.output / "run.json"
    if receipt_path.exists():
        raise FileExistsError(f"Refusing to mix runs in {args.output}; use a new output directory")
    model_dir = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION))
    verified_prompt(model_dir)
    script = ROOT / "eval" / f"eval_{args.suite}_aw.py"
    receipt = {
        "status": "running", "suite": args.suite, "dataset": spec,
        "model": RELEASE["model"], "limit": args.limit,
        "full_benchmark": args.limit is None,
        "protocol": RELEASE["static_protocol"],
        "evaluator_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "prediction_writer_sha256": hashlib.sha256((ROOT / 'eval/aw_prediction_records.py').read_bytes()).hexdigest(),
        "packages": {name: version(name) for name in ["torch", "transformers", "datasets", "Pillow", "qwen-vl-utils"]},
        "gpu": torch.cuda.get_device_name(0),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "dataset_loader_sha256": hashlib.sha256((ROOT / 'repro/data.py').read_bytes()).hexdigest(),
    }
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    original_load = datasets.load_dataset

    def pinned_load(path, *positional, **kwargs):
        data, method = load_pinned_dataset(spec, original_load, path, *positional, **kwargs)
        receipt['dataset_loading'] = method
        receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
        return data.select(range(min(args.limit, len(data)))) if args.limit else data

    datasets.load_dataset = pinned_load
    os.environ["APPGEN_AW_PROMPT_PATH"] = str(model_dir / "appgen_system_prompt.txt")
    sys.path.insert(0, str(ROOT / "eval"))
    sys.argv = [str(script), "--model_path", str(model_dir), "--num_gpus", "1",
                "--cache_dir", str(Path(os.environ.get("HF_HOME", "/cache/huggingface")) / "datasets"),
                "--dataset-revision", spec["revision"],
                "--output_file", str(args.output / "metrics.json"),
                "--predictions-output", str(args.output / "predictions.jsonl")]
    try:
        runpy.run_path(str(script), run_name="__main__")
        metrics = json.loads((args.output / "metrics.json").read_text())
        expected = min(args.limit, spec["rows"]) if args.limit else spec["rows"]
        if metrics["total"] != expected:
            raise ValueError("Evaluator denominator differs from the pinned run size")
        receipt.update(status="completed", metrics=metrics)
    except BaseException as exc:
        receipt.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        datasets.load_dataset = original_load
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
