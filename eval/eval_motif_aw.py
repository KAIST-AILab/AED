"""
MoTIF benchmark evaluation using Qwen3-VL's computer_use guided generation.

Qwen3-VL uses absolute pixel coordinates and <tool_call> XML tags.

Usage:
    python eval/eval_motif_qwen3.py \
        --model_path Qwen/Qwen3-VL-8B-Instruct \
        --num_gpus 2
"""

import argparse
import os as _os
_DEFAULT_AW_PROMPT = _os.path.join(
    _os.path.dirname(_os.path.abspath(__file__)), "..", "prompts", "system_prompt_androidworld.txt"
)
_AW_PROMPT_PATH = _os.environ.get("APPGEN_AW_PROMPT_PATH", _DEFAULT_AW_PROMPT)
with open(_AW_PROMPT_PATH, encoding="utf-8") as _prompt_file:
    _AW_PROMPT = _prompt_file.read()

import json
import os
import re

import torch
import torch.multiprocessing as mp
from PIL import Image
from tqdm import tqdm
from datasets import load_dataset
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    GenerationConfig,
)
from qwen_vl_utils import smart_resize
from aw_prediction_records import collect_worker_results, make_record, write_records


def get_computer_use_prompt(instruction, screen_width=None, screen_height=None):
    return [
        {"role": "system", "content": [{"type": "text", "text": _AW_PROMPT}]},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": instruction}]},
    ]


NON_THINKING_PREFIX = "<think>\n\n</think>\n\n"
GUIDED_PREFIX = '<tool_call>\n{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": ['


_GUIDED_MOBILE = '<tool_call>\n{"name": "mobile_use", "arguments": {"action": "click", "coordinate": ['


def _eval_chunk(
    gpu_id,
    model_path,
    samples,
    result_queue,
    norm_coords=False,
    guided=False,
    sample_offset=0,
    prediction_namespace=None,
):
    device = f"cuda:{gpu_id}"
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, device_map=device, torch_dtype=torch.bfloat16,
    ).eval()
    processor = AutoProcessor.from_pretrained(model_path)
    model.generation_config = GenerationConfig(
        max_new_tokens=(24 if guided else 220), do_sample=False,
    )

    correct = 0
    total = 0
    wrong_format = 0
    predictions = []

    for local_index, sample in enumerate(tqdm(samples, desc=f"MoTIF:GPU{gpu_id}")):
        img = sample["image"].convert("RGB")
        instruction = sample["instr"]
        screen_bbox = sample["ui_pos_obj_screen_bbox"]
        img_w, img_h = img.size

        if screen_bbox is None or len(screen_bbox) < 4:
            if prediction_namespace is not None:
                namespace_suite, revision = prediction_namespace
                predictions.append(
                    make_record(
                        namespace_suite,
                        revision,
                        sample_offset + local_index,
                        normalized_coordinate=None,
                        correct=False,
                        evaluated=False,
                    )
                )
            total += 1
            continue

        gt_bbox = [screen_bbox[0]/img_w, screen_bbox[1]/img_h,
                    screen_bbox[2]/img_w, screen_bbox[3]/img_h]

        patch_size = getattr(processor.image_processor, "patch_size", 14)
        merge_size = getattr(processor.image_processor, "merge_size", 2)
        min_pixels = 2629536

        resized_h, resized_w = smart_resize(
            img.height, img.width,
            factor=patch_size * merge_size,
            min_pixels=min_pixels,
            max_pixels=2629536,
        )
        resized_img = img.resize((resized_w, resized_h))

        messages = get_computer_use_prompt(instruction, resized_w, resized_h)
        text_input = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
        if guided:
            # The exported template ignores enable_thinking. This explicit
            # prefix, not that flag, constrains the one-step response.
            text_input = text_input + _GUIDED_MOBILE
        
        inputs = processor(
            text=[text_input], images=[resized_img],
            padding=True, return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            output_ids = model.generate(**inputs)

        generated = output_ids[:, inputs.input_ids.shape[1]:]
        response = processor.batch_decode(generated, skip_special_tokens=False)[0]
        for stop in ["</tool_call>", "<|im_end|>", "<|endoftext|>"]:
            if stop in response:
                response = response[:response.index(stop)]
                break

        predicted_coordinate = None
        sample_correct = False
        try:
            if guided:
                nums = [float(n) for n in re.findall(r'[\d.]+', response.split(']')[0] if ']' in response else response)]
                if len(nums) < 2:
                    raise ValueError('No coordinates found')
                px, py = nums[0], nums[1]
            else:
                mm = re.search(r'"coordinate\d?"\s*:\s*\[\s*([\d.]+)\s*,\s*([\d.]+)', response)
                if mm:
                    px, py = float(mm.group(1)), float(mm.group(2))
                else:
                    tail = response.split('<tool_call>',1)[1] if '<tool_call>' in response else response
                    nums = [float(n) for n in re.findall(r'[\d.]+', tail.split(']')[0] if ']' in tail else tail)]
                    if len(nums) < 2:
                        raise ValueError('No coordinates found')
                    px, py = nums[0], nums[1]
            if norm_coords:
                norm_x = px / 1000
                norm_y = py / 1000
            else:
                norm_x = px / resized_w
                norm_y = py / resized_h
            predicted_coordinate = (norm_x, norm_y)
            sample_correct = (
                gt_bbox[0] <= norm_x <= gt_bbox[2]
                and gt_bbox[1] <= norm_y <= gt_bbox[3]
            )
            if sample_correct:
                correct += 1
        except Exception:
            wrong_format += 1

        if prediction_namespace is not None:
            namespace_suite, revision = prediction_namespace
            predictions.append(
                make_record(
                    namespace_suite,
                    revision,
                    sample_offset + local_index,
                    normalized_coordinate=predicted_coordinate,
                    correct=sample_correct,
                )
            )

        total += 1

    result = {"correct": correct, "total": total, "wrong_format": wrong_format}
    if prediction_namespace is not None:
        result["predictions"] = predictions
    result_queue.put(result)


def main():
    parser = argparse.ArgumentParser(description="MoTIF eval with Qwen3-VL guided generation")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--num_gpus", type=int, default=1)
    parser.add_argument("--cache_dir", default="None")
    parser.add_argument("--dataset-revision", default=None,
                        help="Immutable Hugging Face dataset commit to load.")
    parser.add_argument("--output_file", default=None)
    parser.add_argument(
        "--predictions-output",
        default=None,
        help="Optional privacy-safe JSONL per-sample output (no prompts or target boxes).",
    )
    parser.add_argument("--norm_coords", action="store_true", default=True,
                        help="Model outputs 0-1000 normalized coords instead of pixel coords")
    parser.add_argument("--guided", action="store_true", default=False)
    parser.add_argument("--abs-coords", dest="abs_coords", action="store_true", default=False)
    args = parser.parse_args()

    print(f"Loading MoTIF dataset...")
    ds = load_dataset("HongxinLi/MOTIF-EVAL", split="test_au_tu",
                       cache_dir=args.cache_dir, revision=args.dataset_revision,
                       trust_remote_code=True)
    all_samples = list(ds)
    print(f"Samples: {len(all_samples)}, GPUs: {args.num_gpus}")
    if args.predictions_output and not args.dataset_revision:
        raise ValueError("--predictions-output requires --dataset-revision")
    prediction_namespace = ("motif", args.dataset_revision) if args.predictions_output else None

    mp.set_start_method("spawn", force=True)
    q = mp.Queue()

    if args.num_gpus == 1:
        _eval_chunk(
            0,
            args.model_path,
            all_samples,
            q,
            norm_coords=(args.norm_coords and not args.abs_coords),
            guided=args.guided,
            prediction_namespace=prediction_namespace,
        )
    else:
        chunk_size = (len(all_samples) + args.num_gpus - 1) // args.num_gpus
        processes = []
        for gpu_id in range(args.num_gpus):
            start = gpu_id * chunk_size
            end = min(start + chunk_size, len(all_samples))
            if start >= end:
                continue
            p = mp.Process(
                target=_eval_chunk,
                args=(
                    gpu_id,
                    args.model_path,
                    all_samples[start:end],
                    q,
                    (args.norm_coords and not args.abs_coords),
                    args.guided,
                    start,
                    prediction_namespace,
                ),
            )
            p.start()
            processes.append(p)
        worker_results = collect_worker_results(q, processes, label="motif")

    if args.num_gpus == 1:
        worker_results = [q.get()]
    result = {"correct": 0, "total": 0, "wrong_format": 0}
    prediction_records = []
    for worker_result in worker_results:
        result["correct"] += worker_result["correct"]
        result["total"] += worker_result["total"]
        result["wrong_format"] += worker_result["wrong_format"]
        prediction_records.extend(worker_result.get("predictions", []))

    if args.predictions_output:
        write_records(
            args.predictions_output,
            prediction_records,
            suite="motif",
            revision=args.dataset_revision,
            expected_total=len(all_samples),
        )

    accuracy = result["correct"] / result["total"] * 100 if result["total"] > 0 else 0
    result["accuracy"] = accuracy

    print(f"\n{'='*50}")
    print(f"MoTIF Results")
    print(f"{'='*50}")
    print(f"Accuracy:     {accuracy:.2f}%")
    print(f"Correct:      {result['correct']}/{result['total']}")
    print(f"Wrong format: {result['wrong_format']}")

    if args.output_file:
        os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)
        with open(args.output_file, "w") as f:
            json.dump(result, f, indent=2)
        print(f"Results saved to {args.output_file}")


if __name__ == "__main__":
    main()
