"""SFT dataset generator — computer_use action format.

Same harvest logic as sft_data_generator.py but uses computer_use format:
  - click(start_box='<|box_start|>(x1,y1),(x2,y2)<|box_end|>') instead of tap
  - scroll(..., direction='...') instead of swipe with start/end coords
  - type(content='...') instead of type(text='...')
  - press(key='enter|back|home') instead of press_enter/back/home
  - Thought: ... \\n Action: ... instead of Explain: ... \\t Action: ...
  - finished instead of complete
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import networkx as nx
from PIL import Image

from .sft_data_generator import (
    _build_graph,
    _element_label,
    _find_all_transitions,
    _find_transition,
    _id_to_readable,
    _normalize_bbox,
    _to_instruction,
)


_BBOX_PAD = 30
_BBOX_PAD_NORM = 15  # pad in 0-1000 space


def _ensure_bbox(bbox: list | None, coord: list, w: int, h: int, *, normalize: bool = False) -> list[int]:
    """Return a valid bbox; if missing/zero, create one from center coord."""
    if bbox and bbox != [0, 0, 0, 0]:
        raw = [int(v) for v in bbox]
        if normalize:
            return _normalize_bbox(raw, w, h)
        return raw
    cx, cy = int(coord[0]), int(coord[1])
    if normalize:
        ncx = round(cx / w * 1000)
        ncy = round(cy / h * 1000)
        return [
            max(0, ncx - _BBOX_PAD_NORM),
            max(0, ncy - _BBOX_PAD_NORM),
            min(1000, ncx + _BBOX_PAD_NORM),
            min(1000, ncy + _BBOX_PAD_NORM),
        ]
    return [
        max(0, cx - _BBOX_PAD),
        max(0, cy - _BBOX_PAD),
        min(w, cx + _BBOX_PAD),
        min(h, cy + _BBOX_PAD),
    ]


def _fmt_box(bbox: list[int]) -> str:
    return f"<|box_start|>({bbox[0]},{bbox[1]}),({bbox[2]},{bbox[3]})<|box_end|>"


# ── Action formatting (computer_use) ─────────────────────────────────

def _fmt_click(explain: str, bbox: list[int]) -> str:
    return f"Thought: {explain}.\nAction: click(start_box='{_fmt_box(bbox)}')"


def _fmt_scroll(explain: str, bbox: list[int], direction: str) -> str:
    return (
        f"Thought: {explain}.\n"
        f"Action: scroll(start_box='{_fmt_box(bbox)}', direction='{direction}')"
    )


def _fmt_type(explain: str, content: str) -> str:
    safe = content.replace("'", r"\'")
    return f"Thought: {explain}.\nAction: type(content='{safe}')"


def _fmt_press(explain: str, key: str) -> str:
    return f"Thought: {explain}.\nAction: press(key='{key}')"


def _fmt_long_press(explain: str, bbox: list[int]) -> str:
    return f"Thought: {explain}.\nAction: long_press(start_box='{_fmt_box(bbox)}')"


def _fmt_finished() -> str:
    return "Thought: the task is complete.\nAction: finished"


# ── Sample builder ───────────────────────────────────────────────────

def _make_sample(
    action_type: str,
    task_desc: str,
    image_abs: str,
    assistant_content: str,
    *,
    env_dir: str = "",
    task_id: str = "",
    source: str = "appgen_sft_cu",
    current_page: str = "",
    start_page: str = "",
    target_page: str = "",
    step: int = 0,
    path_length: int = 0,
    bbox: list | None = None,
    history: str = "",
) -> dict[str, Any]:
    if history:
        user_content = f"<image> Goal: {task_desc} History: {history}"
    else:
        user_content = f"<image> Goal: {task_desc}"
    entry: dict[str, Any] = {
        "action_type": action_type,
        "idx": 0,
        "images": [image_abs],
        "messages": [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ],
        "source": source,
        "task": task_desc,
        "env_dir": env_dir,
        "task_id": task_id,
        "current_page": current_page,
        "start_page": start_page,
        "target_page": target_page,
        "step": step,
        "path_length": path_length,
    }
    if bbox and bbox != [0, 0, 0, 0]:
        entry["bbox"] = bbox
    return entry


# ── Harvest from one env ────────────────────────────────────────────

def harvest_env(
    env_dir: Path | str,
    *,
    max_tasks: int | None = None,
    use_task_paths: bool = True,
    normalize_coords: bool = False,
) -> list[dict[str, Any]]:
    env_dir = Path(env_dir)
    ui_path = env_dir / "ui_structure.json"
    if not ui_path.exists():
        return []

    ui = json.loads(ui_path.read_text(encoding="utf-8"))
    pages = ui.get("pages", {})
    tasks = ui.get("tasks", [])
    if not pages or not tasks:
        return []

    G = _build_graph(pages)

    if max_tasks and len(tasks) > max_tasks:
        tasks = random.sample(tasks, max_tasks)

    samples: list[dict] = []

    for task in tasks:
        task_path = task.get("path", [])
        if len(task_path) < 2:
            continue

        start_pid = task_path[0]
        target_pid = task_path[-1]

        if use_task_paths and len(task_path) >= 2:
            path = task_path
        else:
            try:
                path = nx.shortest_path(G, start_pid, target_pid)
            except nx.NetworkXNoPath:
                continue

        if not all(p in pages for p in path):
            continue

        task_desc = _to_instruction(task.get("description", "Navigate to the target page"))
        task_id = task.get("id", "")
        path_len = len(path) - 1
        has_steps = False
        sample_step = 0
        history_parts: list[str] = []

        common = dict(
            env_dir=str(env_dir), task_id=task_id,
            start_page=start_pid, target_page=target_pid,
            path_length=path_len,
        )

        for step_idx in range(len(path) - 1):
            curr_pid = path[step_idx]
            next_pid = path[step_idx + 1]

            all_transitions = _find_all_transitions(pages, curr_pid, next_pid)
            if not all_transitions:
                break

            image_rel = pages[curr_pid].get("image", "")
            image_abs = str(env_dir / image_rel)
            if not Path(image_abs).exists():
                break

            try:
                img = Image.open(image_abs)
                w, h = img.size
                img.close()
            except Exception:
                break

            input_transitions = [t for t in all_transitions if t.get("action") == "type"]
            tap_transitions = [t for t in all_transitions if t.get("action") == "tap"]
            other_transitions = [t for t in all_transitions
                                 if t.get("action") not in ("type", "tap")]

            if input_transitions:
                history_str = ".".join(history_parts) if history_parts else ""
                for inp_t in input_transitions:
                    inp_coord = inp_t.get("action_coord", [0, 0])
                    inp_bbox_raw = inp_t.get("icon_bbox", [0, 0, 0, 0])
                    inp_bbox = _ensure_bbox(inp_bbox_raw, inp_coord, w, h, normalize=normalize_coords)
                    inp_label = _element_label(inp_t)
                    match_content = inp_t.get("match_content") or "input"

                    samples.append(_make_sample(
                        "CLICK", task_desc, image_abs,
                        _fmt_click(f"click the {inp_label} field", inp_bbox),
                        current_page=curr_pid, step=sample_step,
                        bbox=inp_bbox, history=history_str, **common,
                    ))
                    sample_step += 1
                    has_steps = True
                    history_parts.append(f"step{len(history_parts)+1}: click the {inp_label} field")
                    history_str = ".".join(history_parts)

                    samples.append(_make_sample(
                        "TYPE", task_desc, image_abs,
                        _fmt_type(f'type "{match_content}" into the {inp_label} field', match_content),
                        current_page=curr_pid, step=sample_step,
                        bbox=inp_bbox, history=history_str, **common,
                    ))
                    sample_step += 1
                    history_parts.append(f"step{len(history_parts)+1}: type '{match_content}' into {inp_label}")
                    history_str = ".".join(history_parts)

                samples.append(_make_sample(
                    "PRESS_KEY", task_desc, image_abs,
                    _fmt_press("press enter to confirm", "enter"),
                    current_page=curr_pid, step=sample_step,
                    history=history_str, **common,
                ))
                sample_step += 1
                history_parts.append(f"step{len(history_parts)+1}: press enter")
                continue

            from .pipeline import _pick_best_edge
            transition = _pick_best_edge(
                tap_transitions or other_transitions or all_transitions,
                next_pid,
            )
            if transition is None:
                transition = all_transitions[0] if all_transitions else None
            if transition is None:
                continue

            action_coord = transition.get("action_coord", [0, 0])
            icon_bbox_raw = transition.get("icon_bbox", [0, 0, 0, 0])
            icon_bbox = _ensure_bbox(icon_bbox_raw, action_coord, w, h, normalize=normalize_coords)
            label = _element_label(transition)
            action_verb = transition.get("action", "tap")

            history_str = ".".join(history_parts) if history_parts else ""

            if action_verb == "swipe":
                swipe_dir = transition.get("swipe_direction", "left")
                samples.append(_make_sample(
                    "SCROLL", task_desc, image_abs,
                    _fmt_scroll(f"scroll {swipe_dir} on {label}", icon_bbox, swipe_dir),
                    current_page=curr_pid, step=sample_step,
                    bbox=icon_bbox, history=history_str, **common,
                ))
                sample_step += 1
                has_steps = True
                history_parts.append(f"step{len(history_parts)+1}: scroll {swipe_dir} on {label}")

            elif action_verb == "long_press":
                samples.append(_make_sample(
                    "LONG_PRESS", task_desc, image_abs,
                    _fmt_long_press(f"long press on {label}", icon_bbox),
                    current_page=curr_pid, step=sample_step,
                    bbox=icon_bbox, history=history_str, **common,
                ))
                sample_step += 1
                has_steps = True
                history_parts.append(f"step{len(history_parts)+1}: long press on {label}")

            else:
                samples.append(_make_sample(
                    "CLICK", task_desc, image_abs,
                    _fmt_click(f"click on {label}", icon_bbox),
                    current_page=curr_pid, step=sample_step,
                    bbox=icon_bbox, history=history_str, **common,
                ))
                sample_step += 1
                has_steps = True
                history_parts.append(f"step{len(history_parts)+1}: click on {label}")

        if has_steps:
            history_str = ".".join(history_parts) if history_parts else ""
            target_image_rel = pages[target_pid].get("image", "")
            target_image_abs = str(env_dir / target_image_rel)
            if Path(target_image_abs).exists():
                samples.append(_make_sample(
                    "FINISHED", task_desc, target_image_abs,
                    _fmt_finished(),
                    current_page=target_pid, step=sample_step,
                    history=history_str, **common,
                ))

    for i, s in enumerate(samples):
        s["idx"] = i
    return samples


# ── Harvest from multiple envs ──────────────────────────────────────

def harvest_grounding(
    env_dir: Path | str,
    *,
    normalize_coords: bool = False,
) -> list[dict[str, Any]]:
    """Generate icon grounding samples: given label, find bbox."""
    env_dir = Path(env_dir)
    ui_path = env_dir / "ui_structure.json"
    if not ui_path.exists():
        return []

    ui = json.loads(ui_path.read_text(encoding="utf-8"))
    pages = ui.get("pages", {})
    samples: list[dict] = []
    seen: set[tuple[str, str]] = set()

    for pid, pdata in pages.items():
        image_rel = pdata.get("image", "")
        image_abs = str(env_dir / image_rel)
        if not Path(image_abs).exists():
            continue
        try:
            img = Image.open(image_abs)
            w, h = img.size
            img.close()
        except Exception:
            continue

        for t in pdata.get("transitions", []):
            label = _element_label(t)
            bbox_raw = t.get("icon_bbox", [0, 0, 0, 0])
            coord = t.get("action_coord", [0, 0])
            bbox = _ensure_bbox(bbox_raw, coord, w, h, normalize=normalize_coords)
            key = (pid, label)
            if key in seen:
                continue
            seen.add(key)

            user_content = f"<image> Click on {label} in the image."
            assistant_content = f"Action: click(start_box='{_fmt_box(bbox)}')"
            samples.append({
                "action_type": "GROUNDING",
                "idx": 0,
                "images": [image_abs],
                "messages": [
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": assistant_content},
                ],
                "source": "appgen_grounding_cu",
                "task": f"Click on {label}",
                "env_dir": str(env_dir),
                "current_page": pid,
                "bbox": bbox,
            })
    return samples


def harvest_captioning(
    env_dir: Path | str,
    *,
    normalize_coords: bool = False,
) -> list[dict[str, Any]]:
    """Generate icon understanding samples: given point, identify element."""
    env_dir = Path(env_dir)
    ui_path = env_dir / "ui_structure.json"
    if not ui_path.exists():
        return []

    ui = json.loads(ui_path.read_text(encoding="utf-8"))
    pages = ui.get("pages", {})
    samples: list[dict] = []
    seen: set[tuple[str, str]] = set()

    for pid, pdata in pages.items():
        image_rel = pdata.get("image", "")
        image_abs = str(env_dir / image_rel)
        if not Path(image_abs).exists():
            continue

        try:
            img = Image.open(image_abs)
            w, h = img.size
            img.close()
        except Exception:
            continue

        for t in pdata.get("transitions", []):
            label = _element_label(t)
            coord = t.get("action_coord", [0, 0])
            if not coord or coord == [0, 0]:
                continue
            key = (pid, label)
            if key in seen:
                continue
            seen.add(key)

            cx, cy = int(coord[0]), int(coord[1])
            if normalize_coords:
                cx = round(cx / w * 1000)
                cy = round(cy / h * 1000)
            user_content = f"<image> What is the icon at point ({cx}, {cy}) in the image?"
            assistant_content = label
            samples.append({
                "action_type": "CAPTIONING",
                "idx": 0,
                "images": [image_abs],
                "messages": [
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": assistant_content},
                ],
                "source": "appgen_captioning_cu",
                "task": f"Identify icon at ({cx}, {cy})",
                "env_dir": str(env_dir),
                "current_page": pid,
            })
    return samples


def harvest_all(
    env_root: Path | str,
    *,
    max_tasks_per_env: int | None = None,
    shuffle: bool = True,
    normalize_coords: bool = False,
    include_grounding: bool = False,
    include_captioning: bool = False,
    max_grounding: int | None = None,
    max_captioning: int | None = None,
) -> list[dict[str, Any]]:
    env_root = Path(env_root)
    nav_samples: list[dict] = []
    grnd_samples: list[dict] = []
    cap_samples: list[dict] = []

    for ui_path in sorted(env_root.rglob("ui_structure.json")):
        env_dir = ui_path.parent
        samples = harvest_env(env_dir, max_tasks=max_tasks_per_env, normalize_coords=normalize_coords)
        if samples:
            print(f"  [{env_dir.relative_to(env_root)}] {len(samples)} nav samples")
            nav_samples.extend(samples)
        if include_grounding:
            g_samples = harvest_grounding(env_dir, normalize_coords=normalize_coords)
            if g_samples:
                print(f"  [{env_dir.relative_to(env_root)}] {len(g_samples)} grounding samples")
                grnd_samples.extend(g_samples)
        if include_captioning:
            c_samples = harvest_captioning(env_dir, normalize_coords=normalize_coords)
            if c_samples:
                print(f"  [{env_dir.relative_to(env_root)}] {len(c_samples)} captioning samples")
                cap_samples.extend(c_samples)

    # Cap grounding/captioning to match nav count by default
    nav_count = len(nav_samples)
    g_cap = max_grounding if max_grounding is not None else nav_count
    c_cap = max_captioning if max_captioning is not None else nav_count

    if grnd_samples and len(grnd_samples) > g_cap:
        random.shuffle(grnd_samples)
        grnd_samples = grnd_samples[:g_cap]
        print(f"  [cap] grounding: {len(grnd_samples)}/{g_cap} (capped to nav count)")
    if cap_samples and len(cap_samples) > c_cap:
        random.shuffle(cap_samples)
        cap_samples = cap_samples[:c_cap]
        print(f"  [cap] captioning: {len(cap_samples)}/{c_cap} (capped to nav count)")

    all_samples = nav_samples + grnd_samples + cap_samples
    if shuffle:
        random.shuffle(all_samples)
    for i, s in enumerate(all_samples):
        s["idx"] = i
    return all_samples


def write_sft_dataset(samples: list[dict], output_path: Path | str) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(samples, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[sft_data_generator_cu] wrote {len(samples)} samples → {output_path}")
    return output_path


def main():
    import argparse
    p = argparse.ArgumentParser(description="Harvest SFT data (computer_use format)")
    p.add_argument("env_root", type=Path)
    p.add_argument("--output", "-o", type=Path, default=Path("output/sft_data_cu.json"))
    p.add_argument("--max-tasks-per-env", type=int, default=None)
    p.add_argument("--no-shuffle", action="store_true")
    p.add_argument("--normalize-coords", action="store_true",
                   help="Use 0-1000 normalized coordinates instead of absolute pixel")
    p.add_argument("--include-grounding", action="store_true",
                   help="Add icon grounding samples (label → bbox)")
    p.add_argument("--include-captioning", action="store_true",
                   help="Add icon captioning samples (coord → label)")
    p.add_argument("--max-grounding", type=int, default=None,
                   help="Cap grounding samples (default: match nav count)")
    p.add_argument("--max-captioning", type=int, default=None,
                   help="Cap captioning samples (default: match nav count)")
    args = p.parse_args()

    samples = harvest_all(
        args.env_root,
        max_tasks_per_env=args.max_tasks_per_env,
        shuffle=not args.no_shuffle,
        normalize_coords=args.normalize_coords,
        include_grounding=args.include_grounding,
        include_captioning=args.include_captioning,
        max_grounding=args.max_grounding,
        max_captioning=args.max_captioning,
    )
    write_sft_dataset(samples, args.output)
    print(f"Total: {len(samples)} SFT samples (computer_use format)")


if __name__ == "__main__":
    main()
