"""Build swift-compatible dataset JSON from appgen environments.

Each appgen env dir contains ``ui_structure.json`` with pages, transitions,
and tasks. This module converts them into the AMEX-compatible format that
swift's GRPO trainer consumes::

    [
      {
        "action_type": "TAP",
        "idx": 0,
        "images": ["/abs/path/to/env/images/page_0.png"],
        "messages": [
          {"role": "user", "content": "<image> Goal: Navigate to the shopping cart."},
          {"role": "assistant", "content": "Explain: tap btn_shop.\\tAction: tap(...)"}
        ],
        "source": "appgen_sft",
        "task": "Navigate to the shopping cart."
      },
      ...
    ]
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

from PIL import Image

from .sft_data_generator import _to_instruction, _id_to_readable, _normalize_coord


def build_dataset_from_envs(
    env_dirs: list[Path | str],
    env_ids: list[str] | None = None,
    max_tasks_per_env: int | None = None,
    shuffle: bool = True,
    system_prompt: str | None = None,
    normalize_coords: bool = False,
) -> list[dict[str, Any]]:
    """Convert a list of appgen env dirs into AMEX-format dataset entries.

    Each task in each env becomes one dataset entry. The entry's
    ``images`` is the start page screenshot, ``messages`` contains the
    navigation goal, and the assistant message is the gold first-step
    action (derived from the task's first transition).

    Parameters
    ----------
    env_dirs:
        Paths to appgen env directories (each containing
        ``ui_structure.json``).
    env_ids:
        Optional parallel list of env identifiers (e.g. PLR level ids).
    max_tasks_per_env:
        Cap tasks per env (random subset). None = all.
    shuffle:
        Shuffle the final dataset.
    """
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

            transitions_list = task.get("transitions", [])
            first_step = transitions_list[0] if transitions_list else {}
            first_element_raw = first_step.get("target_element", "")
            first_element = (first_step.get("target_element_label") or "").strip() or _id_to_readable(first_element_raw)
            first_coord = first_step.get("action_coord") or [0, 0]
            first_bbox = first_step.get("icon_bbox", [0, 0, 0, 0])
            first_action = (first_step.get("action") or "tap").lower()

            if normalize_coords:
                try:
                    img = Image.open(image_abs)
                    w, h = img.size
                    img.close()
                except Exception:
                    w, h = 1080, 2400
                first_coord = _normalize_coord(first_coord, w, h)

            task_desc = _to_instruction(task.get(
                "description", "Navigate to the target page"
            ))

            if first_action == "swipe":
                x1 = int(first_step.get("x1", 540))
                y1 = int(first_step.get("y1", 0))
                x2 = int(first_step.get("x2", 540))
                y2 = int(first_step.get("y2", 0))
                if normalize_coords:
                    x1 = round(x1 / w * 1000)
                    y1 = round(y1 / h * 1000)
                    x2 = round(x2 / w * 1000)
                    y2 = round(y2 / h * 1000)
                direction = first_step.get(
                    "swipe_direction",
                    "up" if y2 < y1 else "down",
                )
                solution = (
                    f"Explain: swipe {direction} to reveal "
                    f"{first_element}.\t"
                    f"Action: swipe(start_box='<|box_start|>"
                    f"({x1},{y1})<|box_end|>', "
                    f"end_box='<|box_start|>({x2},{y2})<|box_end|>')"
                )
                action_label = "SWIPE"
            else:
                solution = (
                    f"Explain: tap {first_element}.\t"
                    f"Action: tap(start_box='<|box_start|>"
                    f"({first_coord[0]},{first_coord[1]})<|box_end|>')"
                )
                action_label = "TAP"

            msgs = []
            if system_prompt:
                msgs.append({"role": "system", "content": system_prompt})
            msgs.append({"role": "user", "content": f"<image> Goal: {task_desc}"})
            entries.append({
                "action_type": action_label,
                "idx": 0,
                "images": [image_abs],
                "messages": msgs,
                "source": "appgen_sft",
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
    """Write dataset entries to a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
