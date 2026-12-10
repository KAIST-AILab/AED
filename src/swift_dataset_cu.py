"""Build swift-compatible dataset JSON (computer_use format) for GRPO.

Same logic as swift_dataset.py but outputs computer_use action format:
  click/scroll/type/press/finished instead of tap/swipe/type/press_enter/complete.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from PIL import Image

from .sft_data_generator import _to_instruction, _id_to_readable
from .sft_data_generator_cu import _ensure_bbox, _fmt_box


def build_dataset_from_envs(
    env_dirs: list[Path | str],
    env_ids: list[str] | None = None,
    max_tasks_per_env: int | None = None,
    shuffle: bool = True,
    system_prompt: str | None = None,
) -> list[dict[str, Any]]:
    entries: list[dict] = []

    for i, env_dir in enumerate(env_dirs):
        env_dir = Path(env_dir)
        eid = env_ids[i] if env_ids and i < len(env_ids) else env_dir.name
        ui_path = env_dir / "ui_structure.json"
        if not ui_path.exists():
            continue

        ui = json.loads(ui_path.read_text(encoding="utf-8"))
        pages = ui.get("pages", {})
        tasks = ui.get("tasks", [])

        if max_tasks_per_env and len(tasks) > max_tasks_per_env:
            tasks = random.sample(tasks, max_tasks_per_env)

        for task in tasks:
            path_pids = task.get("path", [])
            if len(path_pids) < 2:
                continue

            start_pid = path_pids[0]
            target_pid = path_pids[-1]

            start_page = pages.get(start_pid, {})
            image_rel = start_page.get("image", "")
            image_abs = str(env_dir / image_rel) if image_rel else ""
            if not image_abs or not Path(image_abs).exists():
                continue

            try:
                img = Image.open(image_abs)
                w, h = img.size
                img.close()
            except Exception:
                w, h = 1080, 2400

            transitions_list = task.get("transitions", [])
            first_step = transitions_list[0] if transitions_list else {}
            first_element_raw = first_step.get("target_element", "")
            first_element = (first_step.get("target_element_label") or "").strip() or _id_to_readable(first_element_raw)
            first_coord = first_step.get("action_coord") or [0, 0]
            first_bbox_raw = first_step.get("icon_bbox", [0, 0, 0, 0])
            first_bbox = _ensure_bbox(first_bbox_raw, first_coord, w, h)
            first_action = (first_step.get("action") or "tap").lower()

            task_desc = _to_instruction(task.get(
                "description", "Navigate to the target page"
            ))

            if first_action == "swipe":
                direction = first_step.get("swipe_direction", "up")
                solution = (
                    f"Thought: scroll {direction} to reveal {first_element}.\n"
                    f"Action: scroll(start_box='{_fmt_box(first_bbox)}', "
                    f"direction='{direction}')"
                )
                action_label = "SCROLL"
            else:
                solution = (
                    f"Thought: click {first_element}.\n"
                    f"Action: click(start_box='{_fmt_box(first_bbox)}')"
                )
                action_label = "CLICK"

            msgs = []
            if system_prompt:
                msgs.append({"role": "system", "content": system_prompt})
            msgs.append({"role": "user", "content": f"<image> Goal: {task_desc}"})
            entries.append({
                "action_type": action_label,
                "idx": 0,
                "images": [image_abs],
                "messages": msgs,
                "source": "appgen_sft_cu",
                "task": task_desc,
                "env_dir": str(env_dir),
                "env_id": eid,
                "task_id": task.get("id", ""),
                "start_page": start_pid,
                "target_page": target_pid,
                "current_page": start_pid,
                "path_length": len(path_pids) - 1,
                "step": 0,
                "bbox": first_bbox,
            })

    if shuffle:
        random.shuffle(entries)
    for i, e in enumerate(entries):
        e["idx"] = i
    return entries


def write_dataset(entries: list[dict], path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
