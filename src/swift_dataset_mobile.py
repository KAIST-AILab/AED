"""Build swift-compatible dataset JSON (mobile_use tool_call format) for GRPO RL.

For RL training we only need the *initial* user turn (screenshot + goal).
The swift multi-turn plugin handles subsequent interaction turns, and the
model explores freely — no gold solution is included.

Each entry uses the ``mobile_use`` ``<tool_call>`` action vocabulary:
TAP, LONG_PRESS, SWIPE, TYPE, PRESS_ENTER, PRESS_BACK, PRESS_HOME, etc.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from .sft_data_generator import _to_instruction, _id_to_readable


# ---------------------------------------------------------------------------
# Action mapping: ui_structure transition verb -> mobile_use action_type
# ---------------------------------------------------------------------------
_ACTION_MAP = {
    "tap": "TAP",
    "swipe": "SWIPE",
    "long_press": "LONG_PRESS",
    "type": "TAP",            # first action is tapping the input field
}


def build_dataset_from_envs(
    env_dirs: list[Path | str],
    env_ids: list[str] | None = None,
    max_tasks_per_env: int | None = None,
    shuffle: bool = True,
    system_prompt: str | None = None,
) -> list[dict[str, Any]]:
    """Create RL dataset entries from appgen environments.

    For each environment directory that contains a ``ui_structure.json``,
    iterate over tasks and emit one entry per task containing only the
    first user message (screenshot + goal).  Metadata fields (env_dir,
    task_id, path_length, …) are attached so that the RL pipeline can
    track provenance and compute curriculum statistics.

    Parameters
    ----------
    env_dirs:
        Paths to environment directories.
    env_ids:
        Optional human-readable IDs corresponding to *env_dirs*.
        Falls back to ``env_dir.name`` when not supplied.
    max_tasks_per_env:
        Cap the number of tasks sampled from each environment.
    shuffle:
        Whether to shuffle the final entry list.
    system_prompt:
        If provided, prepend a system message to every conversation.

    Returns
    -------
    list[dict]
        Dataset entries ready for ``write_dataset``.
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

            # Resolve the screenshot for the start page
            start_page = pages.get(start_pid, {})
            image_rel = start_page.get("image", "")
            image_abs = str(env_dir / image_rel) if image_rel else ""
            if not image_abs or not Path(image_abs).exists():
                continue

            task_desc = _to_instruction(
                task.get("description", "Navigate to the target page")
            )

            # Determine action_type from the first transition
            first_step = (
                (task.get("transitions") or [{}])[0]
                if task.get("transitions")
                else {}
            )
            first_action = (first_step.get("action") or "tap").lower()
            action_type = _ACTION_MAP.get(first_action, "TAP")

            # Build conversation (initial turn only)
            msgs: list[dict[str, str]] = []
            if system_prompt:
                msgs.append({"role": "system", "content": system_prompt})
            msgs.append({"role": "user", "content": f"<image> Goal: {task_desc}"})

            entries.append({
                "action_type": action_type,
                "idx": 0,
                "images": [image_abs],
                "messages": msgs,
                "source": "appgen_sft_mobile",
                "task": task_desc,
                "env_dir": str(env_dir),
                "env_id": eid,
                "task_id": task.get("id", ""),
                "start_page": start_pid,
                "target_page": target_pid,
                "current_page": start_pid,
                "path_length": len(path_pids) - 1,
                "step": 0,
            })

    if shuffle:
        random.shuffle(entries)
    for i, e in enumerate(entries):
        e["idx"] = i
    return entries


def write_dataset(entries: list[dict], path: Path | str) -> Path:
    """Serialise *entries* to a JSON file, creating parent dirs as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return path
