"""SFT dataset generator — extract gold trajectories from appgen environments.

Given a list of env directories (each with ``ui_structure.json`` + rendered
page images), this module synthesizes supervised fine-tuning data by:

  1. For each task, follow the gold path from start → target using
     the ground-truth transition graph.
  2. At each step along the path, look up the element/bbox that leads to the
     next page.
  3. Emit a (screenshot, goal, gold action) training sample.

**Zero LLM calls.** All information comes from ``ui_structure.json``, which
already contains page images, transitions with ``action_coord`` and
``icon_bbox``, and task paths.

Output format matches AMEX dataset schema::

    {
      "action_type": "TAP",
      "idx": 0,
      "images": ["/abs/path/to/images/page_0.png"],
      "messages": [
        {"role": "user", "content": "<image> Goal: Navigate to the shopping cart."},
        {"role": "assistant", "content": "Explain: tap element.\\tAction: tap(...)"}
      ],
      "source": "appgen_sft",
      "task": "Navigate to the shopping cart."
    }
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

import networkx as nx
from PIL import Image

_STRUCTURAL_PREFIXES = ("btn_", "nav_", "tab_", "icon_", "link_", "img_",
                        "set_", "lang_", "opt_", "toggle_", "switch_",
                        "menu_", "bar_", "card_", "item_", "row_")


def _id_to_readable(element_id: str) -> str:
    """Convert a programmatic element ID to readable text.

    ``btn_shop`` → ``shop``, ``nav_contacts`` → ``contacts``.
    """
    s = element_id or "element"
    for prefix in _STRUCTURAL_PREFIXES:
        if s.lower().startswith(prefix):
            s = s[len(prefix):]
            break
    return s.replace("_", " ").strip() or "element"


def _element_label(transition: dict) -> str:
    """Return a human-readable label for the transition's element.

    Prefers the explicit ``target_element_label`` stored by the pipeline;
    falls back to a cleaned-up version of the programmatic element id.
    """
    label = (transition.get("target_element_label") or "").strip()
    if label:
        return label
    return _id_to_readable(transition.get("target_element", ""))


_THIRD_PERSON_RE = re.compile(
    r"^(?:the\s+)?user\s+", re.IGNORECASE
)
_TRAILING_PAGE_RE = re.compile(
    r",?\s*and\s+(?:ends?|arrives?|lands?)\s+(?:at|on)\s+\w+\.?$",
    re.IGNORECASE,
)


def _to_instruction(desc: str) -> str:
    """Convert third-person task description to imperative instruction.

    ``"User selects 'Lasagna' and ends at order_confirmation"``
    → ``"Select 'Lasagna'"``
    """
    s = _THIRD_PERSON_RE.sub("", desc).strip()
    s = _TRAILING_PAGE_RE.sub("", s).strip()
    if s and s[0].islower():
        s = s[0].upper() + s[1:]
    return s or desc


_APP_NAME_PATTERNS = [
    lambda name: f"using {name}",
    lambda name: f"in {name}",
    lambda name: f"in the {name} app",
]


def _append_app_name(desc: str, app_name: str, task_id: str = "") -> str:
    """Append app name with a varied preposition (using/in/in the X app).

    Deterministic per task via hash so eval is reproducible and the same
    task always gets the same pattern across GRPO rounds.
    """
    if not app_name or app_name.lower() in desc.lower():
        return desc
    h = hashlib.md5((task_id or desc).encode()).digest()
    pattern = _APP_NAME_PATTERNS[h[0] % len(_APP_NAME_PATTERNS)]
    stripped = desc.rstrip(". ")
    return f"{stripped} {pattern(app_name)}."


# ── Coordinate normalization (optional) ───────────────────────────

def _normalize_bbox(bbox: list, width: int, height: int) -> list[int]:
    x_min, y_min, x_max, y_max = bbox
    return [
        round(x_min / width * 1000),
        round(y_min / height * 1000),
        round(x_max / width * 1000),
        round(y_max / height * 1000),
    ]


def _normalize_coord(coord: list, width: int, height: int) -> list[int]:
    return [
        round(coord[0] / width * 1000),
        round(coord[1] / height * 1000),
    ]


# ── Action formatting (AMEX-compatible) ────────────────────────────

def _fmt_tap(explain: str, cx: int, cy: int) -> str:
    return (
        f"Explain: {explain}.\t"
        f"Action: tap(start_box='<|box_start|>({cx},{cy})<|box_end|>')"
    )


def _fmt_swipe(explain: str, x1: int, y1: int, x2: int, y2: int) -> str:
    return (
        f"Explain: {explain}.\t"
        f"Action: swipe(start_box='<|box_start|>({x1},{y1})<|box_end|>', "
        f"end_box='<|box_start|>({x2},{y2})<|box_end|>')"
    )


def _fmt_type(explain: str, content: str) -> str:
    safe = content.replace("'", r"\'")
    return f"Explain: {explain}.\tAction: type(text='{safe}')"


def _fmt_press_enter(explain: str) -> str:
    return f"Explain: {explain}.\tAction: press_enter()"


def _fmt_long_press(explain: str, cx: int, cy: int) -> str:
    return (
        f"Explain: {explain}.\t"
        f"Action: long_press(start_box='<|box_start|>({cx},{cy})<|box_end|>')"
    )


def _fmt_complete() -> str:
    return "Explain: task is complete.\tAction: complete"


def _make_sample(
    action_type: str,
    task_desc: str,
    image_abs: str,
    assistant_content: str,
    *,
    env_dir: str = "",
    task_id: str = "",
    source: str = "appgen_sft",
    current_page: str = "",
    start_page: str = "",
    target_page: str = "",
    step: int = 0,
    path_length: int = 0,
    bbox: list | None = None,
    history: str = "",
) -> dict[str, Any]:
    """Build one AMEX-format dataset entry with metadata."""
    if history:
        user_content = f"<image> Goal: {task_desc} History: {history}"
    else:
        user_content = f"<image> Goal: {task_desc}"
    entry: dict[str, Any] = {
        "action_type": action_type,
        "idx": 0,  # assigned later in bulk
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


# ── Graph building ──────────────────────────────────────────────────

def _build_graph(pages: dict) -> nx.DiGraph:
    """Build a directed graph from ui_structure.json pages."""
    G = nx.DiGraph()
    for pid in pages:
        G.add_node(pid)
    for pid, pdata in pages.items():
        for t in pdata.get("transitions", []):
            target = t.get("target_page")
            if target and target in pages:
                G.add_edge(pid, target, transition=t)
    return G


def _find_transition(pages: dict, from_pid: str, to_pid: str) -> dict | None:
    """Find the first transition from from_pid to to_pid."""
    for t in pages.get(from_pid, {}).get("transitions", []):
        if t.get("target_page") == to_pid:
            return t
    return None


def _find_all_transitions(pages: dict, from_pid: str, to_pid: str) -> list[dict]:
    """Find ALL transitions from from_pid to to_pid."""
    return [
        t for t in pages.get(from_pid, {}).get("transitions", [])
        if t.get("target_page") == to_pid
    ]


# ── Harvest from one env ────────────────────────────────────────────

def harvest_env(
    env_dir: Path | str,
    *,
    max_tasks: int | None = None,
    use_task_paths: bool = True,
    normalize_coords: bool = False,
) -> list[dict[str, Any]]:
    """Extract SFT training samples from a single appgen environment.

    Parameters
    ----------
    env_dir:
        Path to the env directory containing ``ui_structure.json``.
    max_tasks:
        Cap number of tasks to harvest from this env. None = all.
    use_task_paths:
        If True, use the task's predefined path. If False, compute
        BFS shortest path (may differ from the planner's path).

    Returns
    -------
    List of AMEX-format dataset entries.
    """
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
                print(f"[sft_data_generator] WARNING: task '{task_id}': "
                      f"no path {start_pid} → {target_pid}, skipping")
                continue

        if not all(p in pages for p in path):
            missing = [p for p in path if p not in pages]
            print(f"[sft_data_generator] WARNING: task '{task_id}': "
                  f"missing pages {missing}, skipping")
            continue

        task_desc = _to_instruction(task.get("description", "Navigate to the target page"))
        task_id = task.get("id", "")
        path_len = len(path) - 1
        has_steps = False
        sample_step = 0
        history_parts: list[str] = []

        # Common kwargs for _make_sample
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
                print(f"[sft_data_generator] WARNING: task '{task_id}' step {step_idx}: "
                      f"no transition {curr_pid} → {next_pid}")
                break

            image_rel = pages[curr_pid].get("image", "")
            image_abs = str(env_dir / image_rel)
            if not Path(image_abs).exists():
                print(f"[sft_data_generator] WARNING: task '{task_id}' step {step_idx}: "
                      f"image not found: {image_abs}")
                break

            try:
                img = Image.open(image_abs)
                w, h = img.size
                img.close()
            except Exception as e:
                print(f"[sft_data_generator] WARNING: task '{task_id}' step {step_idx}: "
                      f"cannot open image: {e}")
                break

            # Separate input transitions from others
            input_transitions = [t for t in all_transitions if t.get("action") == "type"]
            tap_transitions = [t for t in all_transitions if t.get("action") == "tap"]
            other_transitions = [t for t in all_transitions
                                 if t.get("action") not in ("type", "tap")]

            if input_transitions:
                # Form flow: fill ALL inputs, then submit
                history_str = ".".join(history_parts) if history_parts else ""
                for inp_t in input_transitions:
                    inp_coord = inp_t.get("action_coord", [0, 0])
                    inp_bbox = inp_t.get("icon_bbox", [0, 0, 0, 0])
                    if normalize_coords:
                        inp_coord = _normalize_coord(inp_coord, w, h)
                    inp_label = _element_label(inp_t)
                    match_content = inp_t.get("match_content") or "input"

                    # Sub-step: tap input field to focus
                    samples.append(_make_sample(
                        "TAP", task_desc, image_abs,
                        _fmt_tap(f"tap the {inp_label} field", inp_coord[0], inp_coord[1]),
                        current_page=curr_pid, step=sample_step,
                        bbox=inp_bbox, history=history_str, **common,
                    ))
                    sample_step += 1
                    has_steps = True
                    history_parts.append(f"step{len(history_parts)+1}: tap the {inp_label} field")
                    history_str = ".".join(history_parts)

                    # Sub-step: type text
                    samples.append(_make_sample(
                        "TYPE", task_desc, image_abs,
                        _fmt_type(f'type "{match_content}" into the {inp_label} field', match_content),
                        current_page=curr_pid, step=sample_step,
                        bbox=inp_bbox, history=history_str, **common,
                    ))
                    sample_step += 1
                    history_parts.append(f"step{len(history_parts)+1}: type '{match_content}' into {inp_label}")
                    history_str = ".".join(history_parts)

                # Submit: press_enter after filling inputs (no bbox)
                samples.append(_make_sample(
                    "PRESS_ENTER", task_desc, image_abs,
                    _fmt_press_enter("press enter to confirm"),
                    current_page=curr_pid, step=sample_step,
                    history=history_str, **common,
                ))
                sample_step += 1
                history_parts.append(f"step{len(history_parts)+1}: press_enter")
                continue

            # Non-form transition: pick the best edge using semantic +
            # viewport scoring (prefer visible, action-oriented elements)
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
            icon_bbox = transition.get("icon_bbox", [0, 0, 0, 0])
            if normalize_coords:
                action_coord = _normalize_coord(action_coord, w, h)
            label = _element_label(transition)
            action_verb = transition.get("action", "tap")

            history_str = ".".join(history_parts) if history_parts else ""

            if action_verb == "swipe":
                cx, cy = action_coord[0], action_coord[1]
                swipe_dir = transition.get("swipe_direction", "left")
                bound_x = 1000 if normalize_coords else w
                bound_y = 1000 if normalize_coords else h
                offset_x = 300 if normalize_coords else round(w * 0.3)
                offset_y = 300 if normalize_coords else round(h * 0.3)
                if swipe_dir == "right":
                    ex, ey = min(bound_x, cx + offset_x), cy
                elif swipe_dir == "up":
                    ex, ey = cx, max(0, cy - offset_y)
                elif swipe_dir == "down":
                    ex, ey = cx, min(bound_y, cy + offset_y)
                else:  # left (default)
                    ex, ey = max(0, cx - offset_x), cy
                samples.append(_make_sample(
                    "SWIPE", task_desc, image_abs,
                    _fmt_swipe(f"swipe {swipe_dir} on {label}", cx, cy, ex, ey),
                    current_page=curr_pid, step=sample_step,
                    bbox=icon_bbox, history=history_str, **common,
                ))
                sample_step += 1
                has_steps = True
                history_parts.append(f"step{len(history_parts)+1}: swipe {swipe_dir} on {label}")

            elif action_verb == "long_press":
                samples.append(_make_sample(
                    "LONG_PRESS", task_desc, image_abs,
                    _fmt_long_press(f"long press on {label}", action_coord[0], action_coord[1]),
                    current_page=curr_pid, step=sample_step,
                    bbox=icon_bbox, history=history_str, **common,
                ))
                sample_step += 1
                has_steps = True
                history_parts.append(f"step{len(history_parts)+1}: long press on {label}")

            else:
                # Normal tap
                samples.append(_make_sample(
                    "TAP", task_desc, image_abs,
                    _fmt_tap(f"tap on {label}", action_coord[0], action_coord[1]),
                    current_page=curr_pid, step=sample_step,
                    bbox=icon_bbox, history=history_str, **common,
                ))
                sample_step += 1
                has_steps = True
                history_parts.append(f"step{len(history_parts)+1}: tap on {label}")

        # "complete" action on the target page (no bbox)
        if has_steps:
            history_str = ".".join(history_parts) if history_parts else ""
            target_image_rel = pages[target_pid].get("image", "")
            target_image_abs = str(env_dir / target_image_rel)
            if Path(target_image_abs).exists():
                samples.append(_make_sample(
                    "TASK_COMPLETE", task_desc, target_image_abs,
                    _fmt_complete(),
                    current_page=target_pid, step=sample_step,
                    history=history_str, **common,
                ))

    # Assign sequential idx
    for i, s in enumerate(samples):
        s["idx"] = i

    return samples


# ── Harvest from multiple envs ──────────────────────────────────────

def harvest_grounding(
    env_dir: Path | str,
    *,
    normalize_coords: bool = False,
) -> list[dict[str, Any]]:
    """Generate icon grounding samples: given label, find coords."""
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
                cx, cy = _normalize_coord([cx, cy], w, h)

            user_content = f"<image> Click on {label} in the image."
            assistant_content = (
                f"Action: tap(start_box='<|box_start|>({cx},{cy})<|box_end|>')"
            )
            samples.append({
                "action_type": "GROUNDING",
                "idx": 0,
                "images": [image_abs],
                "messages": [
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": assistant_content},
                ],
                "source": "appgen_grounding",
                "task": f"Click on {label}",
                "env_dir": str(env_dir),
                "current_page": pid,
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
                cx, cy = _normalize_coord([cx, cy], w, h)

            user_content = f"<image> What is the icon at point ({cx}, {cy}) in the image?"
            samples.append({
                "action_type": "CAPTIONING",
                "idx": 0,
                "images": [image_abs],
                "messages": [
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": label},
                ],
                "source": "appgen_captioning",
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
) -> list[dict[str, Any]]:
    """Walk ``env_root`` recursively, find all ``ui_structure.json`` files,
    and harvest SFT data from each.

    Typical layout::

        env_root/
          books_and_reference/
            lexicona/
              ui_structure.json
              images/
            readflow/
              ui_structure.json
              images/
          shopping/
            ...
    """
    env_root = Path(env_root)
    all_samples: list[dict] = []

    for ui_path in sorted(env_root.rglob("ui_structure.json")):
        # Skip ``.staging`` intermediates: a killed/in-progress generation leaves
        # a staging ui_structure.json that is NOT a finalized env. Harvesting it
        # would inject an incomplete/duplicate env into the dataset.
        if ".staging" in ui_path.parts:
            continue
        env_dir = ui_path.parent
        samples = harvest_env(env_dir, max_tasks=max_tasks_per_env, normalize_coords=normalize_coords)
        if samples:
            print(f"  [{env_dir.relative_to(env_root)}] {len(samples)} nav samples")
            all_samples.extend(samples)
        if include_grounding:
            g_samples = harvest_grounding(env_dir, normalize_coords=normalize_coords)
            if g_samples:
                print(f"  [{env_dir.relative_to(env_root)}] {len(g_samples)} grounding samples")
                all_samples.extend(g_samples)
        if include_captioning:
            c_samples = harvest_captioning(env_dir, normalize_coords=normalize_coords)
            if c_samples:
                print(f"  [{env_dir.relative_to(env_root)}] {len(c_samples)} captioning samples")
                all_samples.extend(c_samples)

    if shuffle:
        random.shuffle(all_samples)

    # Re-assign idx after shuffle
    for i, s in enumerate(all_samples):
        s["idx"] = i

    return all_samples


def write_sft_dataset(
    samples: list[dict],
    output_path: Path | str,
) -> Path:
    """Write harvested samples as a JSON file for swift sft/rlhf."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(samples, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[sft_data_generator] wrote {len(samples)} samples → {output_path}")
    return output_path


# ── CLI ─────────────────────────────────────────────────────────────

def main():
    import argparse

    p = argparse.ArgumentParser(
        description="Harvest SFT data from appgen environments"
    )
    p.add_argument("env_root", type=Path,
                   help="Root directory containing env subdirs")
    p.add_argument("--output", "-o", type=Path,
                   default=Path("output/sft_data.json"),
                   help="Output JSON path")
    p.add_argument("--max-tasks-per-env", type=int, default=None)
    p.add_argument("--no-shuffle", action="store_true")
    p.add_argument("--normalize-coords", action="store_true",
                   help="Use 0-1000 normalized coordinates instead of absolute pixel values")
    p.add_argument("--include-grounding", action="store_true",
                   help="Add icon grounding samples (label → coord)")
    p.add_argument("--include-captioning", action="store_true",
                   help="Add icon captioning samples (coord → label)")
    args = p.parse_args()

    samples = harvest_all(
        args.env_root,
        max_tasks_per_env=args.max_tasks_per_env,
        shuffle=not args.no_shuffle,
        normalize_coords=args.normalize_coords,
        include_grounding=args.include_grounding,
        include_captioning=args.include_captioning,
    )
    write_sft_dataset(samples, args.output)
    print(f"Total: {len(samples)} SFT samples from {args.env_root}")


if __name__ == "__main__":
    main()
