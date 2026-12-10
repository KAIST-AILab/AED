"""SFT dataset generator — Qwen3-VL <tool_call> mobile_use format.

Emits the AndroidWorld-aligned `mobile_use` action space with 0-1000 normalized
coordinates (resolution-independent), so the trained model's output maps ~1:1
to AndroidWorld / AndroidControl:
  <tool_call>
  {"name": "mobile_use", "arguments": {"action": "click", "coordinate": [x, y]}}
  </tool_call>
Actions: click, long_press, swipe, type, system_button, open_app, terminate.
The launcher/home step is emitted as `open_app`. Pair with
prompts/system_prompt_qwen3_mobile.txt (SFT) / ..._mobile_think.txt (GRPO).
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import networkx as nx
from PIL import Image

from .sft_data_generator import (
    _build_graph,
    _element_label,
    _find_all_transitions,
    _to_instruction,
)
from .mobile_transcript import (
    convert_nav_samples_to_transcript,
    normalize_transcript_format,
)


# ── Coordinate normalization ─────────────────────────────────────────
# Default: 0-1000 normalized (Qwen3-VL native, resolution-independent).
# ABS mode: absolute pixel coords in the smart_resize'd image space
# (Qwen2.5-VL native — it grounds far better with absolute coords).
_ABS_COORDS = False
_QWEN_FACTOR = 28  # patch_size(14) * merge_size(2)
_MAXPIX = 2629536

def _resized_dims(w: int, h: int) -> tuple[int, int]:
    from qwen_vl_utils import smart_resize
    rh, rw = smart_resize(h, w, factor=_QWEN_FACTOR,
                          min_pixels=_MAXPIX, max_pixels=_MAXPIX)
    return rw, rh


def _pixel_to_1000(x: int, y: int, w: int, h: int) -> tuple[int, int]:
    if _ABS_COORDS:
        rw, rh = _resized_dims(w, h)
        ax = max(0, min(rw - 1, round(x / w * rw)))
        ay = max(0, min(rh - 1, round(y / h * rh)))
        return ax, ay
    nx_ = max(0, min(1000, round(x / w * 1000)))
    ny_ = max(0, min(1000, round(y / h * 1000)))
    return nx_, ny_


# ── Action formatting (<tool_call> XML) ──────────────────────────────

def _tool_call(action: str, **kwargs) -> str:
    args = {"action": action}
    args.update(kwargs)
    return f'<tool_call>\n{{"name": "mobile_use", "arguments": {json.dumps(args)}}}\n</tool_call>'


def _fmt_tap(cx: int, cy: int, w: int, h: int) -> str:
    nx_, ny_ = _pixel_to_1000(cx, cy, w, h)
    return _tool_call("click", coordinate=[nx_, ny_])


def _fmt_long_press(cx: int, cy: int, w: int, h: int) -> str:
    nx_, ny_ = _pixel_to_1000(cx, cy, w, h)
    return _tool_call("long_press", coordinate=[nx_, ny_], time=1)


def _fmt_swipe(sx: int, sy: int, ex: int, ey: int, w: int, h: int) -> str:
    nsx, nsy = _pixel_to_1000(sx, sy, w, h)
    nex, ney = _pixel_to_1000(ex, ey, w, h)
    return _tool_call("swipe", coordinate=[nsx, nsy], coordinate2=[nex, ney])


def _fmt_type(text: str) -> str:
    return _tool_call("type", text=text)


def _fmt_open_app(app_name: str) -> str:
    return _tool_call("open_app", text=app_name)


_SYS_BUTTON = {"return": "Enter", "enter": "Enter", "back": "Back",
               "home": "Home", "menu": "Menu"}


def _fmt_key(key: str) -> str:
    return _tool_call("system_button", button=_SYS_BUTTON.get(str(key).lower(), "Enter"))


def _fmt_complete() -> str:
    return _tool_call("terminate", status="success")


def _fmt_impossible() -> str:
    return _tool_call("terminate", status="failure")


# ── Sample builder ───────────────────────────────────────────────────

def _make_sample(
    action_type: str,
    task_desc: str,
    image_abs: str,
    assistant_content: str,
    *,
    env_dir: str = "",
    task_id: str = "",
    source: str = "appgen_sft_qwen3",
    current_page: str = "",
    start_page: str = "",
    target_page: str = "",
    step: int = 0,
    path_length: int = 0,
    history: str = "",
    target_label: str = "",
) -> dict[str, Any]:
    if history:
        user_content = f"<image> Goal: {task_desc} History: {history}"
    else:
        user_content = f"<image> Goal: {task_desc}"
    return {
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
        "target_label": target_label,
    }


# ── Harvest from one env ────────────────────────────────────────────

def harvest_env(
    env_dir: Path | str,
    *,
    max_tasks: int | None = None,
    use_task_paths: bool = True,
    transcript_format: str = "inline_history",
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

    app = ui.get("app") or {}
    root_page = str(app.get("root_page", ""))      # launcher / home
    app_name = str(app.get("name", "") or "the app")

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

        if use_task_paths:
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
                history_str = "; ".join(history_parts) if history_parts else ""
                for inp_t in input_transitions:
                    inp_coord = inp_t.get("action_coord", [0, 0])
                    inp_label = _element_label(inp_t)
                    match_content = inp_t.get("match_content") or "input"

                    # Tap input field
                    samples.append(_make_sample(
                        "TAP", task_desc, image_abs,
                        _fmt_tap(inp_coord[0], inp_coord[1], w, h),
                        current_page=curr_pid, step=sample_step,
                        history=history_str, target_label=inp_label, **common,
                    ))
                    sample_step += 1
                    has_steps = True
                    history_parts.append(f"step{len(history_parts)+1}: tap {inp_label}")
                    history_str = "; ".join(history_parts)

                    # Type text
                    samples.append(_make_sample(
                        "TYPE", task_desc, image_abs,
                        _fmt_type(match_content),
                        current_page=curr_pid, step=sample_step,
                        history=history_str, target_label=inp_label, **common,
                    ))
                    sample_step += 1
                    history_parts.append(f"step{len(history_parts)+1}: type '{match_content}'")
                    history_str = "; ".join(history_parts)

                # Press enter after inputs
                samples.append(_make_sample(
                    "PRESS_ENTER", task_desc, image_abs,
                    _fmt_key("Return"),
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
            label = _element_label(transition)
            action_verb = transition.get("action", "tap")

            history_str = "; ".join(history_parts) if history_parts else ""

            if action_verb == "swipe":
                cx, cy = action_coord[0], action_coord[1]
                swipe_dir = transition.get("swipe_direction", "left")
                offset_x = round(w * 0.3)
                offset_y = round(h * 0.3)
                if swipe_dir == "right":
                    ex, ey = min(w, cx + offset_x), cy
                elif swipe_dir == "up":
                    ex, ey = cx, max(0, cy - offset_y)
                elif swipe_dir == "down":
                    ex, ey = cx, min(h, cy + offset_y)
                else:
                    ex, ey = max(0, cx - offset_x), cy
                samples.append(_make_sample(
                    "SWIPE", task_desc, image_abs,
                    _fmt_swipe(cx, cy, ex, ey, w, h),
                    current_page=curr_pid, step=sample_step,
                    history=history_str, target_label=label, **common,
                ))
                sample_step += 1
                has_steps = True
                history_parts.append(f"step{len(history_parts)+1}: swipe {swipe_dir}")

            elif curr_pid == root_page:
                # launcher / home screen -> open the app by name (open_app action)
                samples.append(_make_sample(
                    "OPEN_APP", task_desc, image_abs,
                    _fmt_open_app(app_name),
                    current_page=curr_pid, step=sample_step,
                    history=history_str, target_label=app_name, **common,
                ))
                sample_step += 1
                has_steps = True
                history_parts.append(f"step{len(history_parts)+1}: open {app_name}")

            elif action_verb == "long_press":
                samples.append(_make_sample(
                    "LONG_PRESS", task_desc, image_abs,
                    _fmt_long_press(action_coord[0], action_coord[1], w, h),
                    current_page=curr_pid, step=sample_step,
                    history=history_str, target_label=label, **common,
                ))
                sample_step += 1
                has_steps = True
                history_parts.append(f"step{len(history_parts)+1}: long press {label}")

            else:
                # Tap (default)
                samples.append(_make_sample(
                    "TAP", task_desc, image_abs,
                    _fmt_tap(action_coord[0], action_coord[1], w, h),
                    current_page=curr_pid, step=sample_step,
                    history=history_str, target_label=label, **common,
                ))
                sample_step += 1
                has_steps = True
                history_parts.append(f"step{len(history_parts)+1}: tap {label}")

        # Complete action on target page
        if has_steps:
            history_str = "; ".join(history_parts) if history_parts else ""
            target_image_rel = pages[target_pid].get("image", "")
            target_image_abs = str(env_dir / target_image_rel)
            if Path(target_image_abs).exists():
                samples.append(_make_sample(
                    "TASK_COMPLETE", task_desc, target_image_abs,
                    _fmt_complete(),
                    current_page=target_pid, step=sample_step,
                    history=history_str, **common,
                ))

    samples = convert_nav_samples_to_transcript(samples, transcript_format)

    for i, s in enumerate(samples):
        s["idx"] = i
    return samples


# ── Grounding samples ────────────────────────────────────────────────

def harvest_grounding(env_dir: Path | str) -> list[dict[str, Any]]:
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

            nx_, ny_ = _pixel_to_1000(int(coord[0]), int(coord[1]), w, h)
            samples.append({
                "action_type": "GROUNDING",
                "idx": 0,
                "images": [image_abs],
                "messages": [
                    {"role": "user", "content": f"<image> Tap on {label} in the image."},
                    {"role": "assistant", "content": _tool_call("click", coordinate=[nx_, ny_])},
                ],
                "source": "appgen_grounding_qwen3",
                "task": f"Tap on {label}",
                "env_dir": str(env_dir),
                "current_page": pid,
            })
    return samples


# ── Captioning samples ───────────────────────────────────────────────

def harvest_captioning(env_dir: Path | str) -> list[dict[str, Any]]:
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

            nx_, ny_ = _pixel_to_1000(int(coord[0]), int(coord[1]), w, h)
            samples.append({
                "action_type": "CAPTIONING",
                "idx": 0,
                "images": [image_abs],
                "messages": [
                    {"role": "user", "content": f"<image> What is the icon at point ({nx_}, {ny_}) in the image?"},
                    {"role": "assistant", "content": label.replace("_", " ")},
                ],
                "source": "appgen_captioning_qwen3",
                "task": f"Identify icon at ({nx_}, {ny_})",
                "env_dir": str(env_dir),
                "current_page": pid,
            })
    return samples


# ── Harvest all envs ─────────────────────────────────────────────────

def harvest_all(
    env_root: Path | str,
    *,
    max_tasks_per_env: int | None = None,
    shuffle: bool = True,
    include_grounding: bool = False,
    include_captioning: bool = False,
    max_grounding: int | None = None,
    max_captioning: int | None = None,
    transcript_format: str = "inline_history",
) -> list[dict[str, Any]]:
    env_root = Path(env_root)
    nav_samples: list[dict] = []
    grnd_samples: list[dict] = []
    cap_samples: list[dict] = []
    transcript_format = normalize_transcript_format(transcript_format)

    for ui_path in sorted(env_root.rglob("ui_structure.json")):
        # Skip ``.staging`` intermediates (killed/in-progress generations) — they
        # are not finalized envs and would pollute the dataset.
        if ".staging" in ui_path.parts:
            continue
        env_dir = ui_path.parent
        samples = harvest_env(
            env_dir,
            max_tasks=max_tasks_per_env,
            transcript_format=transcript_format,
        )
        if samples:
            print(f"  [{env_dir.relative_to(env_root)}] {len(samples)} nav samples")
            nav_samples.extend(samples)
        if include_grounding:
            g = harvest_grounding(env_dir)
            if g:
                print(f"  [{env_dir.relative_to(env_root)}] {len(g)} grounding samples")
                grnd_samples.extend(g)
        if include_captioning:
            c = harvest_captioning(env_dir)
            if c:
                print(f"  [{env_dir.relative_to(env_root)}] {len(c)} captioning samples")
                cap_samples.extend(c)

    nav_count = len(nav_samples)
    g_cap = max_grounding if max_grounding is not None else nav_count
    c_cap = max_captioning if max_captioning is not None else nav_count

    if grnd_samples and len(grnd_samples) > g_cap:
        random.shuffle(grnd_samples)
        grnd_samples = grnd_samples[:g_cap]
    if cap_samples and len(cap_samples) > c_cap:
        random.shuffle(cap_samples)
        cap_samples = cap_samples[:c_cap]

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
    print(f"[sft_data_generator_qwen3] wrote {len(samples)} samples → {output_path}")
    return output_path


# ── CLI ─────────────────────────────────────────────────────────────

def main():
    import argparse
    p = argparse.ArgumentParser(
        description="Harvest SFT data in Qwen3-VL <tool_call> format (0-1000 coords)"
    )
    p.add_argument("env_root", type=Path)
    p.add_argument("--output", "-o", type=Path, default=Path("output/sft_data_qwen3.json"))
    p.add_argument("--max-tasks-per-env", type=int, default=None)
    p.add_argument("--no-shuffle", action="store_true")
    p.add_argument("--include-grounding", action="store_true")
    p.add_argument("--include-captioning", action="store_true")
    p.add_argument("--max-grounding", type=int, default=None)
    p.add_argument("--max-captioning", type=int, default=None)
    p.add_argument("--transcript-format",
                   choices=["inline_history", "no_history", "multi_turn"],
                   default=os.environ.get("SFT_TRANSCRIPT_FORMAT", "inline_history"),
                   help="Navigation sample prompt format")
    p.add_argument("--abs-coords", action="store_true",
                   help="emit absolute pixel coords in the smart_resize'd space "
                        "(Qwen2.5-VL native) instead of 0-1000 normalized")
    args = p.parse_args()

    if args.abs_coords:
        global _ABS_COORDS
        _ABS_COORDS = True
        print("[coords] ABSOLUTE pixel mode (resized space, Qwen2.5-VL native)")

    samples = harvest_all(
        args.env_root,
        max_tasks_per_env=args.max_tasks_per_env,
        shuffle=not args.no_shuffle,
        include_grounding=args.include_grounding,
        include_captioning=args.include_captioning,
        max_grounding=args.max_grounding,
        max_captioning=args.max_captioning,
        transcript_format=args.transcript_format,
    )
    write_sft_dataset(samples, args.output)
    print(
        f"Total: {len(samples)} SFT samples "
        f"(Qwen3 <tool_call> format, 0-1000 coords, "
        f"transcript={normalize_transcript_format(args.transcript_format)})"
    )


if __name__ == "__main__":
    main()
