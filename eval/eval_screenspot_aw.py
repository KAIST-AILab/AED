"""
ScreenSpot evaluation using Qwen3-VL's computer_use guided generation.

Qwen3-VL uses absolute pixel coordinates and <tool_call> XML tags.

Usage:
    python eval/eval_screenspot_qwen3.py \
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

    for i, sample in enumerate(tqdm(samples, desc=f"GPU{gpu_id}")):
        img = sample["image"].convert("RGB")
        instruction = sample["instruction"]
        bbox_01 = sample["bbox"]
        img_w, img_h = img.size

        if bbox_01[2] < 1.5 and bbox_01[3] < 1.5:
            gt_bbox = bbox_01
        else:
            gt_bbox = [bbox_01[0]/img_w, bbox_01[1]/img_h, bbox_01[2]/img_w, bbox_01[3]/img_h]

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
                # prefilled "...coordinate": [" -> response begins with "x, y]..."
                nums = [float(n) for n in re.findall(r'[\d.]+', response.split(']')[0] if ']' in response else response)]
                if len(nums) < 2:
                    raise ValueError('No coordinates found')
                px, py = nums[0], nums[1]
            else:
                mm = re.search(r'"coordinate\d?"\s*:\s*\[\s*([\d.]+)\s*,\s*([\d.]+)', response)
                if mm:
                    px, py = float(mm.group(1)), float(mm.group(2))
                else:
                    tail = response.split('<tool_call>', 1)[1] if '<tool_call>' in response else response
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
            suite, revision = prediction_namespace
            predictions.append(
                make_record(
                    suite,
                    revision,
                    sample_offset + i,
                    normalized_coordinate=predicted_coordinate,
                    correct=sample_correct,
                )
            )

        total += 1

    result = {"correct": correct, "total": total, "wrong_format": wrong_format}
    if prediction_namespace is not None:
        result["predictions"] = predictions
    result_queue.put(result)


def evaluate_screenspot(model_path, num_gpus, cache_dir, dataset_name="rootsautomation/ScreenSpot",
                        dataset_revision=None, norm_coords=False, guided=False,
                        predictions_output=None):
    import torch.multiprocessing as mp

    print(f"Loading dataset: {dataset_name}")
    ds = load_dataset(dataset_name, split="test", cache_dir=cache_dir,
                      revision=dataset_revision, trust_remote_code=True)
    all_samples = list(ds)
    print(f"Samples: {len(all_samples)}, GPUs: {num_gpus}")
    if predictions_output and not dataset_revision:
        raise ValueError("--predictions-output requires --dataset-revision")
    prediction_namespace = ("screenspot", dataset_revision) if predictions_output else None

    if num_gpus == 1:
        mp.set_start_method("spawn", force=True)
        q = mp.Queue()
        _eval_chunk(
            0, model_path, all_samples, q,
            norm_coords=norm_coords,
            guided=guided,
            prediction_namespace=prediction_namespace,
        )
        result = q.get()
    else:
        mp.set_start_method("spawn", force=True)
        q = mp.Queue()
        chunk_size = (len(all_samples) + num_gpus - 1) // num_gpus
        processes = []
        for gpu_id in range(num_gpus):
            start = gpu_id * chunk_size
            end = min(start + chunk_size, len(all_samples))
            if start >= end:
                continue
            p = mp.Process(
                target=_eval_chunk,
                args=(
                    gpu_id,
                    model_path,
                    all_samples[start:end],
                    q,
                    norm_coords,
                    guided,
                    start,
                    prediction_namespace,
                ),
            )
            p.start()
            processes.append(p)

        worker_results = collect_worker_results(q, processes, label="screenspot")
        result = {"correct": 0, "total": 0, "wrong_format": 0}
        prediction_records = []
        for r in worker_results:
            result["correct"] += r["correct"]
            result["total"] += r["total"]
            result["wrong_format"] += r["wrong_format"]
            prediction_records.extend(r.get("predictions", []))
        if predictions_output:
            result["predictions"] = prediction_records

    prediction_records = result.pop("predictions", [])
    if predictions_output:
        write_records(
            predictions_output,
            prediction_records,
            suite="screenspot",
            revision=dataset_revision,
            expected_total=len(all_samples),
        )

    accuracy = result["correct"] / result["total"] * 100 if result["total"] > 0 else 0
    result["accuracy"] = accuracy

    print(f"\n{'='*50}")
    print(f"ScreenSpot Results")
    print(f"{'='*50}")
    print(f"Accuracy:     {accuracy:.2f}%")
    print(f"Correct:      {result['correct']}/{result['total']}")
    print(f"Wrong format: {result['wrong_format']}")
    return result


def main():
    parser = argparse.ArgumentParser(description="ScreenSpot eval with Qwen3-VL guided generation")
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
    parser.add_argument("--guided", action="store_true", default=False,
                        help="Prefill the tool_call coordinate prefix (skip Thought) — apples-to-apples vs prior eval")
    parser.add_argument("--abs-coords", dest="abs_coords", action="store_true", default=False,
                        help="model emits ABSOLUTE pixel coords (resized space) -> divide by resized_w/h, not 1000 (Qwen2.5-VL)")
    args = parser.parse_args()

    norm = args.norm_coords and not args.abs_coords
    results = evaluate_screenspot(args.model_path, args.num_gpus, args.cache_dir,
                                  dataset_revision=args.dataset_revision,
                                  norm_coords=norm, guided=args.guided,
                                  predictions_output=args.predictions_output)

    if args.output_file:
        os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)
        with open(args.output_file, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to {args.output_file}")


if __name__ == "__main__":
    main()
