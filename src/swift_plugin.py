"""Swift plugin: multi-turn env step + A2B reward for appgen environments.

Unlike gelab's plugins which hardcode a single ``datas/ui_structure.json``,
these plugins support **multiple environments** simultaneously — each dataset
entry carries an ``env_dir`` field pointing to its own ``ui_structure.json``.

Registration
------------
Import this module before swift starts training::

    from src.swift_plugin import register_plugins
    register_plugins()

This injects ``appgen_multi_turn`` into swift's ``multi_turns`` dict and
``AppGenA2B`` into swift's ``orms`` dict.
"""
from __future__ import annotations

import json
import os
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List


# ── Helpers ─────────────────────────────────────────────────────────

_ui_cache: dict[str, dict] = {}
_trajectory_lock = None
_TAP_COMPATIBLE_TRANSITION_ACTIONS = (
    "tap", "", "dropdown", "toggle", "checkbox", "scroll_find",
)

def _get_trajectory_lock():
    global _trajectory_lock
    if _trajectory_lock is None:
        import threading
        _trajectory_lock = threading.Lock()
    return _trajectory_lock


def _save_trajectory(inp: dict) -> None:
    traj_dir = os.environ.get("GRPO_TRAJECTORY_DIR")
    if not traj_dir:
        return
    traj = inp.get("_trajectory", [])
    if not traj:
        return

    env_dir = inp.get("env_dir", "")
    ground_truth = None
    if env_dir:
        try:
            ui = _load_ui_structure(env_dir)
            start_page = inp.get("start_page", "")
            target_page = inp.get("target_page", "")
            for t in ui.get("tasks", []):
                path = t.get("path", [])
                if path and path[0] == start_page and path[-1] == target_page:
                    ground_truth = {
                        "path": path,
                        "transitions": t.get("transitions", []),
                        "description": t.get("description", ""),
                    }
                    break
        except Exception:
            pass

    last = traj[-1] if traj else {}
    completed = last.get("action") == "complete"
    final_page = inp.get("curr_page", "")
    target_page = inp.get("target_page", "")
    entry = {
        "env_dir": env_dir,
        "env_id": inp.get("env_id", ""),
        "task": inp.get("task", ""),
        "start_page": inp.get("start_page", ""),
        "target_page": target_page,
        "final_page": final_page,
        "completed": completed,
        "wrong_complete": completed and final_page != target_page,
        "success": completed and final_page == target_page,
        "num_turns": len(traj),
        "trajectory": traj,
    }
    if ground_truth:
        entry["ground_truth"] = ground_truth

    traj_path = Path(traj_dir) / "trajectories.jsonl"
    lock = _get_trajectory_lock()
    with lock:
        with open(traj_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _load_ui_structure(env_dir: str) -> dict:
    """Load and cache a ui_structure.json for an env directory."""
    if env_dir not in _ui_cache:
        path = Path(env_dir) / "ui_structure.json"
        _ui_cache[env_dir] = json.loads(path.read_text(encoding="utf-8"))
    return _ui_cache[env_dir]


def _find_task(ui: dict, task_id: str, start_page: str, target_page: str) -> dict | None:
    """Find a task from ui_structure by task_id, falling back to path match."""
    tasks = ui.get("tasks", [])
    if task_id:
        for t in tasks:
            if t.get("id") == task_id:
                return t
    for t in tasks:
        path = t.get("path", [])
        if path and path[0] == start_page and path[-1] == target_page:
            return t
    return None


def _normalize_bbox(bbox: list, width: int, height: int) -> list[int]:
    x_min, y_min, x_max, y_max = bbox
    return [
        round(x_min / width * 1000),
        round(y_min / height * 1000),
        round(x_max / width * 1000),
        round(y_max / height * 1000),
    ]


def _get_image_dimensions(image_path: str) -> tuple[int, int]:
    from PIL import Image
    with Image.open(image_path) as img:
        return img.size


def _use_normalized_coords() -> bool:
    return os.environ.get("COORD_MODE", "pixel") == "normalized"


_coord_debug_count = 0


def _resized_dims_qwen(w: int, h: int) -> tuple[int, int]:
    """smart_resize dims matching the Qwen2.5-VL abs-coord harvester
    (factor=28, fixed pixels=2629536). Returns (rw, rh)."""
    from qwen_vl_utils import smart_resize
    rh, rw = smart_resize(h, w, factor=28, min_pixels=2629536, max_pixels=2629536)
    return rw, rh


def _find_transition_by_coord(
    transitions: list[dict],
    tap_x: int,
    tap_y: int,
    image_path: str,
    coord_mode: str | None = None,
) -> dict | None:
    """Find which transition bbox contains the tap coordinate.

    ``coord_mode`` is explicit on the GRPO dense-replay path so the replay
    scorer cannot silently disagree with the live environment's
    ``env.coord_space``.  Legacy callers may omit it and retain the historical
    ``COORD_MODE`` environment fallback.
    """
    global _coord_debug_count
    mode = str(
        coord_mode
        if coord_mode is not None
        else os.environ.get("COORD_MODE", "pixel")
    ).strip().lower()
    if mode not in {"pixel", "normalized", "absolute"}:
        raise ValueError(
            "coord_mode must be one of pixel/normalized/absolute, "
            f"got {mode!r}"
        )
    if mode == "absolute":
        # Qwen2.5-VL emits absolute pixel coords in the smart_resize'd image
        # space. Convert to 0-1000 so the normalized bbox comparison applies.
        try:
            w, h = _get_image_dimensions(image_path)
            rw, rh = _resized_dims_qwen(w, h)
            tap_x = round(tap_x / rw * 1000)
            tap_y = round(tap_y / rh * 1000)
        except Exception:
            return None
    if mode in ("normalized", "absolute"):
        try:
            w, h = _get_image_dimensions(image_path)
        except Exception:
            return None
        if _coord_debug_count < 20:
            _coord_debug_count += 1
            print(f"[COORD_DEBUG mode={mode}] tap=({tap_x},{tap_y}) img={w}x{h} "
                  f"transitions={len(transitions)} path={Path(image_path).name}")
        for t in transitions:
            bbox = t.get("icon_bbox")
            if not bbox:
                continue
            nx_min, ny_min, nx_max, ny_max = _normalize_bbox(bbox, w, h)
            if nx_min <= tap_x <= nx_max and ny_min <= tap_y <= ny_max:
                return t
    else:
        for t in transitions:
            bbox = t.get("icon_bbox")
            if not bbox:
                continue
            x_min, y_min, x_max, y_max = bbox
            if x_min <= tap_x <= x_max and y_min <= tap_y <= y_max:
                return t
    return None


# ── Multi-turn function ─────────────────────────────────────────────

def _truncate_action(text: str) -> str:
    """Truncate a model response to just the Explain+Action part.

    The model may generate junk tokens after the action when it fails to
    produce EOS. This strips everything after the first valid action.
    """
    m = re.search(
        r"(Explain:.*?\tAction:\s*(?:complete|impossible))\b",
        text, re.DOTALL | re.IGNORECASE,
    )
    if m:
        return m.group(1)
    m = re.search(
        r"(Explain:.*?\tAction:\s*\w+\()",
        text, re.DOTALL | re.IGNORECASE,
    )
    if m:
        start = m.end() - 1
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "(":
                depth += 1
            elif text[i] == ")":
                depth -= 1
                if depth == 0:
                    return text[: i + 1]
    return text


_MU_COORD_RE = re.compile(r'\[\s*(\d+)\s*,\s*(\d+)\s*\]')


def _canonicalize_action(text: str) -> str:
    """Convert a Qwen3-VL ``mobile_use`` <tool_call> action into the legacy
    ``Explain: <r>\\tAction: ...`` string this plugin's parsers expect.

    The SFT model emits mobile_use tool_calls, but the env-step and replay
    logic below parse the older ``tap(start_box=...)`` grammar. Canonicalizing
    at the entry points keeps that logic unchanged. Returns the text unmodified
    when no mobile_use call is present (legacy outputs still work).

    IMPORTANT: callers must use the result ONLY for parsing — never write it
    back into the trained assistant message (that must stay as the tool_call).
    Coordinates pass through unchanged (0-1000 or pixel); downstream scaling is
    governed by COORD_MODE (``_use_normalized_coords``).
    """
    if "mobile_use" not in text and '"coordinate"' not in text:
        return text
    am = re.search(r'"action"\s*:\s*"([^"]+)"', text)
    action = (am.group(1).lower() if am else "")
    coords = _MU_COORD_RE.findall(text)

    def _box(xy):
        return "start_box='<|box_start|>(%s,%s)<|box_end|>'" % (xy[0], xy[1])

    if action in ("type", "input"):
        tm = re.search(r'"text"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
        t = (tm.group(1) if tm else "").replace("\\", "\\\\").replace("'", "\\'")
        return "Explain: type\tAction: type(text='%s')" % t
    if action == "system_button":
        bm = re.search(r'"button"\s*:\s*"([^"]+)"', text)
        b = (bm.group(1).lower() if bm else "")
        if "back" in b:
            return "Explain: back\tAction: press_back()"
        if "home" in b:
            return "Explain: home\tAction: press_home()"
        if "enter" in b:
            return "Explain: enter\tAction: press_enter()"
    if action in ("terminate", "complete", "finished"):
        return "Explain: done\tAction: complete"
    if action in ("swipe", "scroll") and len(coords) >= 2:
        return ("Explain: swipe\tAction: swipe(%s, "
                "end_box='<|box_start|>(%s,%s)<|box_end|>')"
                % (_box(coords[0]), coords[1][0], coords[1][1]))
    if action == "long_press" and coords:
        return "Explain: long press\tAction: long_press(%s)" % _box(coords[0])
    if action in ("click", "left_click", "tap") and coords:
        return "Explain: tap\tAction: tap(%s)" % _box(coords[0])
    return text


def appgen_multi_turn(inputs: List[Dict]) -> List[Dict]:
    """Swift multi_turn_func plugin for appgen environments.

    Each input dict must contain:
      - ``messages``: conversation so far (system? + user + assistant)
      - ``images``: ``[{"bytes": None, "path": "..."}]``
      - ``env_dir``: path to the appgen env directory

    The function:
      1. Parses the agent's last action (tap coords or "complete")
      2. Looks up the transition in that env's ``ui_structure.json``
      3. Updates the image to the next page (or marks finished)
      4. Appends the action to the history in the user message
    """
    outputs = []
    max_turns = int(os.environ.get("MT_RL_MAX_TURNS", "12"))

    for inp in inputs:
        inp["finished"] = False
        if "_trajectory" not in inp:
            inp["_trajectory"] = []
        env_dir = inp.get("env_dir", "")
        curr_action = inp["messages"][-1]["content"]
        page_before = Path(inp["images"][0]["path"]).stem

        # Truncate junk after the action (model may not produce EOS)
        truncated = _truncate_action(curr_action)
        if truncated != curr_action:
            inp["messages"][-1]["content"] = truncated
            curr_action = truncated

        # Canonicalize mobile_use <tool_call> -> legacy action string for parsing
        # only. The trained assistant message (messages[-1]) is left untouched.
        curr_action = _canonicalize_action(curr_action)

        # Override finish_reason='length' so multi-turn can continue
        if inp.get("finish_reason") == "length":
            inp["finish_reason"] = "stop"

        # Find the LAST user message (the one with current history)
        user_idx = 0
        for i in range(len(inp["messages"]) - 1, -1, -1):
            if inp["messages"][i]["role"] == "user":
                user_idx = i
                break

        user_content = inp["messages"][user_idx]["content"]

        # --- "complete" action ---
        if "complete" in curr_action.lower():
            inp["finished"] = True
            img_path = inp["images"][0]["path"]
            inp["curr_page"] = Path(img_path).stem
            inp["finish_reason"] = "stop"
            target_page = inp.get("target_page", "")
            complete_correct = inp["curr_page"] == target_page
            inp["_trajectory"].append({
                "action": "complete", "page_before": page_before,
                "page_after": page_before, "transition": "finish",
                "correct": complete_correct,
            })
            _save_trajectory(inp)
            outputs.append(deepcopy(inp))
            continue

        # --- check max turns ---
        history_match = re.search(r"History: (.*?)(?:\. State:|$)", user_content)
        history = history_match.group(1) if history_match else ""
        num_turns = len(re.findall(r"step\d+:", history))
        if num_turns >= max_turns:
            inp["finished"] = True
            inp["curr_page"] = Path(inp["images"][0]["path"]).stem
            inp["finish_reason"] = "stop"
            inp["_trajectory"].append({
                "action": curr_action[:150], "page_before": page_before,
                "page_after": page_before, "transition": "max_turns",
            })
            _save_trajectory(inp)
            outputs.append(deepcopy(inp))
            continue

        # --- press_enter action ---
        if re.search(r"Action:\s*press_enter(?:\(\))?", curr_action, re.IGNORECASE):
            curr_image_path = inp["images"][0]["path"]
            try:
                ui = _load_ui_structure(env_dir)
            except Exception as e:
                print(f"[appgen_multi_turn] WARNING: cannot load env '{env_dir}': {e}")
                inp["_trajectory"].append({
                    "action": "press_enter", "page_before": page_before,
                    "page_after": page_before, "hit": False,
                })
                inp = _append_history(inp, user_idx, curr_action, same_page=True)
                outputs.append(deepcopy(inp))
                continue

            curr_page_id = Path(curr_image_path).stem
            page_data = ui.get("pages", {}).get(curr_page_id, {})
            transitions = page_data.get("transitions", [])

            # Find the input/type transition to submit
            input_t = None
            for t in transitions:
                if (t.get("action") or "").lower() in ("type", "input"):
                    input_t = t
                    break

            if input_t:
                # Check match_content branching
                typed_text = inp.get("_typed_text", "").lower()
                match_kw = (input_t.get("match_content") or "").lower()
                fallback = input_t.get("fallback_page")
                if match_kw and fallback and match_kw not in typed_text:
                    target_pid = fallback
                else:
                    target_pid = input_t["target_page"]
                new_image_path = curr_image_path.replace(
                    Path(curr_image_path).name, f"{target_pid}.png"
                )
                inp["images"] = [{"bytes": None, "path": new_image_path}]
                inp.pop("_typed_text", None)

            page_after = Path(inp["images"][0]["path"]).stem
            inp["_trajectory"].append({
                "action": "press_enter", "page_before": page_before,
                "page_after": page_after, "hit": input_t is not None,
            })
            inp = _append_history(inp, user_idx, curr_action, same_page=(input_t is None))
            outputs.append(deepcopy(inp))
            continue

        # --- type action (focus input + type text, stay on same page) ---
        type_match = re.search(
            r"Action:\s*type\(text='((?:[^'\\]|\\.)*)'\)",
            curr_action, re.IGNORECASE,
        )
        if type_match:
            inp["_typed_text"] = type_match.group(1)
            inp["_trajectory"].append({
                "action": "type", "text": type_match.group(1),
                "page_before": page_before, "page_after": page_before,
            })
            inp = _append_history(inp, user_idx, curr_action, same_page=True)
            outputs.append(deepcopy(inp))
            continue

        # --- parse swipe before tap (has two coordinate pairs) ---
        swipe_match = re.search(
            r"Action:\s*swipe\(start_box='<\|box_start\|>"
            r"\((\d+),\s*(\d+)\)<\|box_end\|>'\s*,\s*"
            r"end_box='<\|box_start\|>"
            r"\((\d+),\s*(\d+)\)<\|box_end\|>'\)",
            curr_action, re.IGNORECASE,
        )
        if swipe_match:
            x1n = int(swipe_match.group(1))
            y1n = int(swipe_match.group(2))
            x2n = int(swipe_match.group(3))
            y2n = int(swipe_match.group(4))
            curr_image_path = inp["images"][0]["path"]
            try:
                ui = _load_ui_structure(env_dir)
            except Exception as e:
                print(f"[appgen_multi_turn] WARNING: cannot load env '{env_dir}': {e}")
                inp["_trajectory"].append({
                    "action": "swipe", "page_before": page_before,
                    "page_after": page_before, "hit": False,
                    "coords": [x1n, y1n, x2n, y2n],
                })
                inp = _append_history(inp, user_idx, curr_action, same_page=True)
                outputs.append(deepcopy(inp))
                continue
            curr_page_id = Path(curr_image_path).stem
            page_data = ui.get("pages", {}).get(curr_page_id, {})
            transitions = page_data.get("transitions", [])
            # Fixed-viewport model: swipe is a carousel/page-flip or the
            # reveal half of scroll_find. scroll_find reveal itself stays on
            # the same logical page; the following tap selects the found row.
            hit = _find_transition_by_coord(
                [t for t in transitions if (t.get("action") or "").lower() == "swipe"],
                x1n, y1n, curr_image_path,
            )
            if hit:
                target_pid = hit["target_page"]
                new_image_path = curr_image_path.replace(
                    Path(curr_image_path).name, f"{target_pid}.png"
                )
                inp["images"] = [{"bytes": None, "path": new_image_path}]
            else:
                reveal_hit = _find_transition_by_coord(
                    [
                        t for t in transitions
                        if (t.get("action") or "").lower() == "scroll_find"
                        or (t.get("semantic_action") or "").lower() == "scroll_find"
                    ],
                    x1n, y1n, curr_image_path,
                )
            page_after = Path(inp["images"][0]["path"]).stem
            inp["_trajectory"].append({
                "action": "swipe", "page_before": page_before,
                "page_after": page_after, "hit": hit is not None,
                "revealed": bool(not hit and reveal_hit),
                "coords": [x1n, y1n, x2n, y2n],
            })
            inp = _append_history(inp, user_idx, curr_action, same_page=(not hit))
            outputs.append(deepcopy(inp))
            continue

        # --- parse tap coordinates (tap / long_press) ---
        coord_match = re.search(r"\((\d+),\s*(\d+)\)", curr_action)
        if not coord_match:
            inp["_trajectory"].append({
                "action": "invalid", "page_before": page_before,
                "page_after": page_before, "raw": curr_action[:100],
            })
            inp = _append_history(inp, user_idx, curr_action, same_page=True)
            outputs.append(deepcopy(inp))
            continue

        is_long_press = bool(
            re.search(r"Action:\s*long_press\(", curr_action, re.IGNORECASE)
        )
        verbs: tuple[str, ...] = (
            ("long_press",) if is_long_press else _TAP_COMPATIBLE_TRANSITION_ACTIONS
        )

        tap_x, tap_y = int(coord_match.group(1)), int(coord_match.group(2))
        curr_image_path = inp["images"][0]["path"]

        # --- load env and find transition ---
        try:
            ui = _load_ui_structure(env_dir)
        except Exception as e:
            print(f"[appgen_multi_turn] WARNING: cannot load env '{env_dir}': {e}")
            inp["_trajectory"].append({
                "action": "long_press" if is_long_press else "tap",
                "page_before": page_before, "page_after": page_before,
                "hit": False, "coords": [tap_x, tap_y],
            })
            inp = _append_history(inp, user_idx, curr_action, same_page=True)
            outputs.append(deepcopy(inp))
            continue

        curr_page_id = Path(curr_image_path).stem
        page_data = ui.get("pages", {}).get(curr_page_id, {})
        transitions = page_data.get("transitions", [])

        def _filter_by_verb(ts: list[dict], allowed: tuple[str, ...]) -> list[dict]:
            return [
                t for t in ts
                if (t.get("action") or "").lower() in allowed
            ]

        hit = _find_transition_by_coord(
            _filter_by_verb(transitions, verbs),
            tap_x, tap_y, curr_image_path,
        )

        if hit:
            target_pid = hit["target_page"]
            new_image_path = curr_image_path.replace(
                Path(curr_image_path).name, f"{target_pid}.png"
            )
            inp["images"] = [{"bytes": None, "path": new_image_path}]
        elif not is_long_press:
            # Tap on an input element: focus only (stay on same page).
            input_hit = _find_transition_by_coord(
                _filter_by_verb(transitions, ("type", "input")),
                tap_x, tap_y, curr_image_path,
            )
            if input_hit:
                inp["_focused_input"] = input_hit.get("target_element", "")
        # else: stay on same page (invalid action)

        page_after = Path(inp["images"][0]["path"]).stem
        inp["_trajectory"].append({
            "action": "long_press" if is_long_press else "tap",
            "page_before": page_before, "page_after": page_after,
            "hit": hit is not None, "coords": [tap_x, tap_y],
        })

        inp = _append_history(inp, user_idx, curr_action, same_page=(hit is None))
        outputs.append(deepcopy(inp))

    return outputs


def _append_history(
    inp: dict,
    user_idx: int,
    action: str,
    *,
    same_page: bool = False,
) -> dict:
    """Append the latest action to the history and add a new user turn.

    Keeps all previous messages (including assistant turns) so SWIFT can
    compute loss on every generated action. Only the newest user message
    carries the ``<image>`` tag; earlier ones are stripped so the
    conversation always has exactly one image placeholder.
    """
    user_content = inp["messages"][user_idx]["content"]
    history_match = re.search(r"History: (.*?)(?:\. State:|$)", user_content)
    history = history_match.group(1) if history_match else ""

    step_count = len(re.findall(r"step\d+:", history))

    # Determine action description from the raw action string
    if re.search(r"Action:\s*press_enter(?:\(\))?", action, re.IGNORECASE):
        next_step = f"step{step_count + 1}: press_enter"
    elif re.search(r"Action:\s*type\(", action, re.IGNORECASE):
        text_m = re.search(r"text='((?:[^'\\]|\\.)*)'", action)
        if not text_m:
            text_m = re.search(r"content='((?:[^'\\]|\\.)*)'", action)
        typed = text_m.group(1) if text_m else "text"
        explain_m = re.search(r"Explain:\s*(.+?)(?:\t|$)", action)
        elem = "input"
        if explain_m:
            explain_txt = explain_m.group(1).strip()
            into_m = re.search(r"into\s+(?:the\s+)?(\S+)", explain_txt)
            if into_m:
                elem = into_m.group(1).rstrip(".")
        next_step = f"step{step_count + 1}: type '{typed}' into {elem}"
    else:
        explain_m = re.search(r"Explain:\s*(.+?)(?:\t|$)", action)
        coord_m = re.search(r"\((\d+),\s*(\d+)\)", action)
        if explain_m:
            desc = explain_m.group(1).strip().rstrip(".")
            if len(desc) > 60:
                desc = desc[:57] + "..."
            next_step = f"step{step_count + 1}: {desc}"
        elif coord_m:
            action_type = "tap"
            if re.search(r"Action:\s*long_press", action, re.IGNORECASE):
                action_type = "long_press"
            elif re.search(r"Action:\s*swipe", action, re.IGNORECASE):
                action_type = "swipe"
            next_step = f"step{step_count + 1}: {action_type} ({coord_m.group(1)},{coord_m.group(2)})"
        else:
            next_step = f"step{step_count + 1}: unknown action"

    new_history = f"{history}.{next_step}" if history and history != "Null" else next_step

    # Extract the base goal text (without <image> and History)
    parts = user_content.split(" History: ")
    base_raw = parts[0]
    base_goal = re.sub(r"<image>\s*", "", base_raw).strip()

    # Strip <image> from the previous user message so only the new one has it
    inp["messages"][user_idx]["content"] = re.sub(
        r"<image>\s*", "", inp["messages"][user_idx]["content"],
    )

    # Append a new user message with <image> for the next turn
    inp["messages"].append({
        "role": "user",
        "content": f"<image> {base_goal} History: {new_history}",
    })
    return inp


# ── A2B reward ──────────────────────────────────────────────────────


_replay_debug_count = 0


def _replay_navigation(env_dir: str, start_page: str, messages: list[dict], debug: bool = False) -> str:
    """Replay assistant actions from messages to determine the final page."""
    try:
        ui = _load_ui_structure(env_dir)
    except Exception:
        return start_page

    curr_page = start_page
    pages = ui.get("pages", {})
    typed_text = ""

    for msg in messages:
        if msg["role"] != "assistant":
            continue
        action = _canonicalize_action(msg["content"])

        if re.search(r"Action:\s*press_enter(?:\(\))?", action, re.IGNORECASE):
            page_data = pages.get(curr_page, {})
            transitions = page_data.get("transitions", [])
            input_t = None
            for t in transitions:
                if (t.get("action") or "").lower() in ("type", "input"):
                    input_t = t
                    break
            old = curr_page
            if input_t:
                match_kw = (input_t.get("match_content") or "").lower()
                fallback = input_t.get("fallback_page")
                if match_kw and fallback and match_kw not in typed_text.lower():
                    curr_page = fallback
                else:
                    curr_page = input_t["target_page"]
            if debug:
                print(f"    [replay] press_enter typed='{typed_text}' {old}->{curr_page}")
            typed_text = ""
            continue

        type_match = re.search(
            r"Action:\s*type\(text='((?:[^'\\]|\\.)*)'\)",
            action, re.IGNORECASE,
        )
        if type_match:
            typed_text = type_match.group(1)
            if debug:
                print(f"    [replay] type('{typed_text}') stay={curr_page}")
            continue

        swipe_match = re.search(
            r"Action:\s*swipe\(start_box='<\|box_start\|>"
            r"\((\d+),\s*(\d+)\)<\|box_end\|>'\s*,\s*"
            r"end_box='<\|box_start\|>"
            r"\((\d+),\s*(\d+)\)<\|box_end\|>'\)",
            action, re.IGNORECASE,
        )
        if swipe_match:
            x1 = int(swipe_match.group(1))
            y1 = int(swipe_match.group(2))
            page_data = pages.get(curr_page, {})
            transitions = page_data.get("transitions", [])
            swipe_ts = [t for t in transitions if (t.get("action") or "").lower() == "swipe"]
            image_path = str(Path(env_dir) / "images" / f"{curr_page}.png")
            hit = _find_transition_by_coord(swipe_ts, x1, y1, image_path)
            old = curr_page
            if hit:
                curr_page = hit["target_page"]
            else:
                reveal_ts = [
                    t for t in transitions
                    if (t.get("action") or "").lower() == "scroll_find"
                    or (t.get("semantic_action") or "").lower() == "scroll_find"
                ]
                _find_transition_by_coord(reveal_ts, x1, y1, image_path)
            if debug:
                print(f"    [replay] swipe({x1},{y1}) {'HIT' if hit else 'MISS'} {old}->{curr_page}")
            continue

        coord_match = re.search(r"\((\d+),\s*(\d+)\)", action)
        if not coord_match:
            if debug and "complete" not in action.lower():
                print(f"    [replay] no-coord action: {action[:60]}")
            continue

        is_long_press = bool(re.search(r"Action:\s*long_press\(", action, re.IGNORECASE))
        verbs: tuple[str, ...] = (
            ("long_press",) if is_long_press else _TAP_COMPATIBLE_TRANSITION_ACTIONS
        )

        tap_x, tap_y = int(coord_match.group(1)), int(coord_match.group(2))
        page_data = pages.get(curr_page, {})
        transitions = page_data.get("transitions", [])
        filtered = [t for t in transitions if (t.get("action") or "").lower() in verbs]
        image_path = str(Path(env_dir) / "images" / f"{curr_page}.png")
        hit = _find_transition_by_coord(filtered, tap_x, tap_y, image_path)
        old = curr_page
        if hit:
            curr_page = hit["target_page"]
        if debug:
            print(f"    [replay] tap({tap_x},{tap_y}) {'HIT' if hit else 'MISS'} {old}->{curr_page}")

    return curr_page


class AppGenA2B:
    """Sparse A2B reward for appgen multi-env training.

    reward = 1.0 if the agent says "complete" on the target page, else 0.0.
    Determines current page by replaying navigation actions from the
    conversation messages against the environment's ui_structure.
    """

    def __call__(
        self,
        completions: List[str],
        **kwargs,
    ) -> List[float]:
        global _replay_debug_count
        rewards = []
        for idx, completion in enumerate(completions):
            if "complete" not in completion.lower():
                rewards.append(0.0)
                continue

            target_page = ""
            if "target_page" in kwargs:
                target_page = kwargs["target_page"][idx]

            env_dir = kwargs.get("env_dir", [""])[idx]
            start_page = kwargs.get("start_page", ["page_0"])[idx]
            messages = kwargs.get("messages", [[]])[idx]

            do_debug = _replay_debug_count < 20
            if do_debug:
                _replay_debug_count += 1
                n_ast = sum(1 for m in messages if m["role"] == "assistant")
                print(f"[A2B_DEBUG] idx={idx} env={Path(env_dir).name} "
                      f"start={start_page} target={target_page} "
                      f"n_msgs={len(messages)} n_assistant={n_ast}")

            curr_page = _replay_navigation(env_dir, start_page, messages, debug=do_debug)

            reward = 1.0 if curr_page == target_page else 0.0
            if do_debug:
                print(f"  => curr_page={curr_page} reward={reward}")
            rewards.append(reward)

        return rewards


# ── Single-turn ORMs (ported from GE-Lab) ──────────────────────────

from typing import Optional, Tuple


def _strip_reasoning(text: str) -> str:
    text = text.strip()
    if "</think>" in text:
        text = text.split("</think>")[-1]
    return text.strip()


def _extract_action(text: str) -> Optional[str]:
    match = re.search(r"\tAction:\s*([a-z_]+)", text)
    if not match:
        return None
    return match.group(1).strip().lower()


def _extract_explain(text: str) -> str:
    match = re.search(r"[Ee]xplain:(.*?)\tAction:", text, re.DOTALL)
    if not match:
        return ""
    explain = match.group(1).strip()
    explain = re.sub(r"\s+", " ", explain)
    return explain.rstrip(". ").lower()


def _extract_points(text: str) -> List[Tuple[int, int]]:
    matches = re.findall(r"\((\d+),\s*(\d+)\)", text)
    return [(int(x), int(y)) for x, y in matches]


def _extract_type_text(text: str) -> Optional[str]:
    match = re.search(r"text='((?:\\\\|\\'|[^'])*)'", text)
    if not match:
        return None
    value = match.group(1)
    value = value.replace("\\'", "'").replace("\\\\", "\\")
    return value


def _valid_box(box) -> bool:
    return isinstance(box, (list, tuple)) and len(box) == 4 and any(int(v) != 0 for v in box)


def _point_in_box(point: Tuple[int, int], box) -> bool:
    x, y = point
    x1, y1, x2, y2 = [int(v) for v in box]
    return x1 <= x <= x2 and y1 <= y <= y2


def _coord_proximity(tap_x: int, tap_y: int, bbox, image_path: str,
                     scale: float | None = None) -> float:
    """Continuous grounding score for a tap vs a target bbox.

    Returns 1.0 when the tap lands inside the box, then decays LINEARLY with
    distance (in 0-1000 normalized space) to the nearest box edge, reaching
    0.0 at ``scale`` units away. Unlike the binary in/out-of-box check, this
    gives the policy a gradient for near-misses so it can learn to refine
    coordinates — the missing signal that kept grounding flat under the
    sparse / binary-coord reward. ``scale`` defaults to env
    COORD_PROXIMITY_SCALE or 250 (~25% of the screen)."""
    if not bbox:
        return 0.0
    if scale is None:
        try:
            scale = float(os.environ.get("COORD_PROXIMITY_SCALE", "250"))
        except Exception:
            scale = 250.0
    mode = os.environ.get("COORD_MODE", "pixel")
    try:
        w, h = _get_image_dimensions(image_path)
    except Exception:
        return 0.0
    if mode == "absolute":
        try:
            rw, rh = _resized_dims_qwen(w, h)
            tap_x = round(tap_x / rw * 1000)
            tap_y = round(tap_y / rh * 1000)
        except Exception:
            return 0.0
    if mode in ("normalized", "absolute"):
        x1, y1, x2, y2 = _normalize_bbox(bbox, w, h)
    else:
        try:
            x1, y1, x2, y2 = [int(v) for v in bbox]
        except Exception:
            return 0.0
    dx = max(x1 - tap_x, 0, tap_x - x2)
    dy = max(y1 - tap_y, 0, tap_y - y2)
    dist = (dx * dx + dy * dy) ** 0.5
    return max(0.0, 1.0 - dist / max(scale, 1.0))


def _coalesce_boxes(primary, fallback, size: int) -> List:
    if primary is not None:
        return primary
    if fallback is not None:
        return fallback
    return [[0, 0, 0, 0]] * size


def _normalize_action_name(action: str) -> str:
    mapping = {
        "TAP": "tap", "CLICK": "tap",
        "DROPDOWN": "tap", "TOGGLE": "tap", "CHECKBOX": "tap",
        "SCROLL_FIND": "tap",
        "SWIPE": "swipe", "SCROLL": "swipe",
        "TYPE": "type", "TEXT": "type",
        "PRESS_ENTER": "press_enter",
        "PRESS_BACK": "press_back",
        "PRESS_HOME": "press_home",
        "TASK_COMPLETE": "complete", "COMPLETE": "complete",
        "TASK_IMPOSSIBLE": "impossible", "IMPOSSIBLE": "impossible",
    }
    return mapping.get(str(action).strip().upper(), str(action).strip().lower())


def _same_action(pred_action: Optional[str], gold_action: Optional[str], action_type: Optional[str]) -> bool:
    gold = _normalize_action_name(gold_action or action_type or "")
    return pred_action is not None and gold is not None and pred_action == gold


def _requires_coordinate(action: Optional[str], solution: str, bbox, start_box, end_box) -> bool:
    if action in {"press_enter", "complete", "impossible"}:
        return False
    return bool(_extract_points(solution))


class AppGenActionMatchORM:
    """Reward 1.0 if predicted action type matches ground truth."""

    def __call__(self, completions, solution, action_type=None, **kwargs) -> List[float]:
        rewards = []
        action_type = action_type or [None] * len(completions)
        for content, sol, gold_action_type in zip(completions, solution, action_type):
            content = _strip_reasoning(content)
            sol = _strip_reasoning(sol)
            pred_action = _extract_action(content)
            sol_action = _extract_action(sol)
            rewards.append(float(_same_action(pred_action, sol_action, gold_action_type)))
        return rewards


class AppGenCoordinateMatchORM:
    """Reward 1.0 if predicted coordinate is within ground-truth bbox."""

    def __call__(
        self, completions, solution,
        bbox=None, bbox_norm=None, action_type=None, **kwargs,
    ) -> List[float]:
        rewards = []
        bbox_boxes = _coalesce_boxes(bbox, bbox_norm, len(completions))
        action_type = action_type or [None] * len(completions)

        for content, sol, bbox, gold_action_type in zip(
                completions, solution, bbox_boxes, action_type):
            content = _strip_reasoning(content)
            sol = _strip_reasoning(sol)
            pred_action = _extract_action(content)
            sol_action = _extract_action(sol)

            if not _same_action(pred_action, sol_action, gold_action_type):
                rewards.append(0.0)
                continue

            points = _extract_points(content)

            if pred_action == "tap":
                if not points:
                    rewards.append(0.0)
                else:
                    rewards.append(float(_valid_box(bbox) and _point_in_box(points[0], bbox)))
            elif pred_action == "swipe":
                if len(points) < 2:
                    rewards.append(0.0)
                else:
                    rewards.append(1.0)
            elif pred_action in {"type", "press_enter", "complete", "impossible"}:
                rewards.append(1.0)
            else:
                rewards.append(0.0)

        return rewards


class AppGenIntentMatchORM:
    """Reward 1.0 if the intent (explain text) matches ground truth."""

    def __call__(self, completions, solution, action_type=None, **kwargs) -> List[float]:
        rewards = []
        action_type = action_type or [None] * len(completions)

        for content, sol, gold_action_type in zip(completions, solution, action_type):
            content = _strip_reasoning(content)
            sol = _strip_reasoning(sol)
            pred_action = _extract_action(content)
            sol_action = _extract_action(sol)

            if not _same_action(pred_action, sol_action, gold_action_type):
                rewards.append(0.0)
                continue

            pred_explain = _extract_explain(content)
            sol_explain = _extract_explain(sol)

            if pred_action == "tap":
                # Check if tap target matches
                pred_m = re.match(r"tap\s+(.+)", pred_explain)
                sol_m = re.match(r"tap\s+(.+)", sol_explain)
                if pred_m and sol_m:
                    rewards.append(float(pred_m.group(1).strip() == sol_m.group(1).strip()))
                else:
                    rewards.append(0.0)

            elif pred_action == "swipe":
                pred_dir = re.search(r"swipe\s+(up|down|left|right)", pred_explain)
                sol_dir = re.search(r"swipe\s+(up|down|left|right)", sol_explain)
                if pred_dir and sol_dir:
                    rewards.append(float(pred_dir.group(1) == sol_dir.group(1)))
                else:
                    rewards.append(0.0)

            elif pred_action == "type":
                pred_text = _extract_type_text(content)
                sol_text = _extract_type_text(sol)
                if pred_text and sol_text:
                    rewards.append(float(pred_text.lower() == sol_text.lower()))
                else:
                    rewards.append(0.0)

            elif pred_action in ("complete", "impossible", "press_enter"):
                rewards.append(1.0)

            else:
                rewards.append(0.0)

        return rewards


class AppGenFormatORM:
    """Reward 1.0 if output matches expected format."""

    def __init__(self):
        prefix = r"^(?:<think>.*?</think>\s*)?[Ee]xplain:.*?\tAction:\s*"
        point = r"'<\|box_start\|>\(\d+,\s*\d+\)<\|box_end\|>'"
        self.patterns = [
            re.compile(prefix + rf"tap\(start_box={point}\)$"),
            re.compile(prefix + rf"swipe\(start_box={point},\s*end_box={point}\)$"),
            re.compile(prefix + r"type\(text='[^']*'\)$"),
            re.compile(prefix + r"press_enter\(\)$"),
            re.compile(prefix + r"press_back\(\)$"),
            re.compile(prefix + r"press_home\(\)$"),
            re.compile(prefix + r"complete$"),
            re.compile(prefix + r"impossible$"),
        ]

    def __call__(self, completions, **kwargs) -> List[float]:
        rewards = []
        for completion in completions:
            text = completion.strip()
            rewards.append(float(any(p.fullmatch(text) for p in self.patterns)))
        return rewards


# ── Dense step-level reward ────────────────────────────────────────

_dense_debug_count = 0


def _id_to_readable_local(element_id: str) -> str:
    """Convert element id to readable text (e.g. btn_shop → shop)."""
    s = element_id or "element"
    for prefix in ("btn_", "nav_", "tab_", "icon_", "link_", "card_",
                   "img_", "input_", "row_", "item_", "el_"):
        if s.lower().startswith(prefix):
            s = s[len(prefix):]
            break
    return s.replace("_", " ").strip() or "element"


def _score_single_step(
    action_text: str,
    gt_transition: dict,
    env_dir: str,
    page_id: str,
    return_components: bool = False,
) -> "float | tuple[float, dict[str, float]]":
    """Score one agent action against a ground-truth transition.

    Returns a grounding score for a transition that actually advanced
    along the task path. This is only a tie-breaker under equal progress.
    """
    action_text = _strip_reasoning(action_text)
    gt_action = _normalize_action_name(gt_transition.get("action", "tap"))
    pred_action = _extract_action(action_text)

    # action match
    action_score = float(pred_action == gt_action) if pred_action else 0.0

    # coordinate match
    coord_score = 0.0
    if action_score > 0 and pred_action in ("tap", "long_press"):
        points = _extract_points(action_text)
        gt_bbox = gt_transition.get("icon_bbox", [0, 0, 0, 0])
        if points and _valid_box(gt_bbox):
            coord_score = float(_point_in_box(points[0], gt_bbox))
    elif action_score > 0 and pred_action == "swipe":
        coord_score = 1.0
    elif action_score > 0 and pred_action in ("type", "press_enter", "complete"):
        coord_score = 1.0

    # Intent is still computed for diagnostics/debugging extensions, but the
    # dense reward below uses transition progress as the primary signal.
    intent_score = 0.0
    if action_score > 0:
        if pred_action in ("tap", "long_press"):
            pred_explain = _extract_explain(action_text)
            gt_label = (gt_transition.get("target_element_label") or "").strip()
            if not gt_label:
                gt_label = _id_to_readable_local(gt_transition.get("target_element", ""))
            if gt_label and gt_label.lower() in pred_explain:
                intent_score = 1.0
        elif pred_action == "swipe":
            pred_explain = _extract_explain(action_text)
            gt_dir = gt_transition.get("swipe_direction", "")
            if gt_dir and gt_dir.lower() in pred_explain:
                intent_score = 1.0
        elif pred_action == "type":
            pred_text = _extract_type_text(action_text)
            gt_text = gt_transition.get("match_content", "")
            if pred_text and gt_text and gt_text.lower() in pred_text.lower():
                intent_score = 1.0
        elif pred_action in ("press_enter", "complete"):
            intent_score = 1.0

    # format match
    format_checker = AppGenFormatORM()
    format_score = format_checker([action_text])[0]

    total = 0.25 * action_score + 0.50 * coord_score + 0.25 * format_score
    if return_components:
        return total, {"action": action_score, "coord": coord_score, "format": format_score}
    return total


def _replay_and_score_steps(
    env_dir: str,
    start_page: str,
    messages: list[dict],
    gt_transitions: list[dict],
    return_components: bool = False,
) -> "float | tuple[float, dict[str, float]]":
    """Replay agent actions, score each step against ground truth."""
    try:
        ui = _load_ui_structure(env_dir)
    except Exception:
        if return_components:
            return 0.0, {"action": 0.0, "coord": 0.0, "format": 0.0}
        return 0.0

    pages = ui.get("pages", {})
    curr_page = start_page
    gt_idx = 0
    step_scores: list[float] = []
    comp_accum: dict[str, list[float]] = {"action": [], "coord": [], "format": []}
    typed_text = ""
    saw_complete = False
    complete_step = 0
    assistant_steps = 0

    for msg in messages:
        if msg["role"] != "assistant":
            continue

        action_text = msg["content"]
        page_before = curr_page
        assistant_steps += 1

        if "complete" in action_text.lower():
            saw_complete = True
            complete_step = assistant_steps
            break

        # type() actions don't advance pages — skip from scoring
        type_match = re.search(
            r"Action:\s*type\(text='((?:[^'\\]|\\.)*)'\)",
            action_text, re.IGNORECASE,
        )
        if type_match:
            typed_text = type_match.group(1)
            continue

        expected_t = gt_transitions[gt_idx] if gt_idx < len(gt_transitions) else None

        # Replay navigation to update curr_page
        if re.search(r"Action:\s*press_enter(?:\(\))?", action_text, re.IGNORECASE):
            page_data = pages.get(curr_page, {})
            transitions = page_data.get("transitions", [])
            input_t = None
            for t in transitions:
                if (t.get("action") or "").lower() in ("type", "input"):
                    input_t = t
                    break
            if input_t:
                match_kw = (input_t.get("match_content") or "").lower()
                fallback = input_t.get("fallback_page")
                if match_kw and fallback and match_kw not in typed_text.lower():
                    curr_page = fallback
                else:
                    curr_page = input_t["target_page"]
            typed_text = ""
        elif re.search(r"Action:\s*swipe\(", action_text, re.IGNORECASE):
            swipe_match = re.search(
                r"start_box='<\|box_start\|>\((\d+),\s*(\d+)\)<\|box_end\|>'",
                action_text, re.IGNORECASE,
            )
            if swipe_match:
                sx, sy = int(swipe_match.group(1)), int(swipe_match.group(2))
                page_data = pages.get(curr_page, {})
                transitions = page_data.get("transitions", [])
                swipe_ts = [t for t in transitions if (t.get("action") or "").lower() == "swipe"]
                image_path = str(Path(env_dir) / "images" / f"{curr_page}.png")
                hit = _find_transition_by_coord(swipe_ts, sx, sy, image_path)
                if hit:
                    curr_page = hit["target_page"]
                else:
                    reveal_ts = [
                        t for t in transitions
                        if (t.get("action") or "").lower() == "scroll_find"
                        or (t.get("semantic_action") or "").lower() == "scroll_find"
                    ]
                    _find_transition_by_coord(reveal_ts, sx, sy, image_path)
        else:
            coord_match = re.search(r"\((\d+),\s*(\d+)\)", action_text)
            if coord_match:
                is_lp = bool(re.search(r"Action:\s*long_press\(", action_text, re.IGNORECASE))
                verbs = (
                    ("long_press",) if is_lp else _TAP_COMPATIBLE_TRANSITION_ACTIONS
                )
                tx, ty = int(coord_match.group(1)), int(coord_match.group(2))
                page_data = pages.get(curr_page, {})
                transitions = page_data.get("transitions", [])
                filtered = [t for t in transitions if (t.get("action") or "").lower() in verbs]
                image_path = str(Path(env_dir) / "images" / f"{curr_page}.png")
                hit = _find_transition_by_coord(filtered, tx, ty, image_path)
                if hit:
                    curr_page = hit["target_page"]

        if expected_t is not None and page_before == expected_t.get("from", ""):
            reached_expected_next = curr_page == expected_t.get("to", "")
            if reached_expected_next:
                if return_components:
                    score, comps = _score_single_step(
                        action_text, expected_t, env_dir, page_before,
                        return_components=True,
                    )
                    for k in comp_accum:
                        comp_accum[k].append(comps[k])
                else:
                    score = _score_single_step(action_text, expected_t, env_dir, page_before)
                step_scores.append(score)
                gt_idx += 1
            else:
                step_scores.append(0.0)
                if return_components:
                    for k in comp_accum:
                        comp_accum[k].append(0.0)
        else:
            step_scores.append(0.0)
            if return_components:
                for k in comp_accum:
                    comp_accum[k].append(0.0)

    # Penalize unfinished ground-truth steps
    remaining = len(gt_transitions) - gt_idx
    step_scores.extend([0.0] * remaining)
    if return_components:
        for k in comp_accum:
            comp_accum[k].extend([0.0] * remaining)

    if not step_scores:
        if return_components:
            return 0.0, {"action": 0.0, "coord": 0.0, "format": 0.0}
        return 0.0

    progress = gt_idx / max(len(gt_transitions), 1)
    imitation = sum(step_scores) / len(step_scores)
    target_pid = gt_transitions[-1].get("to", "") if gt_transitions else ""
    complete_correct = saw_complete and curr_page == target_pid
    if complete_correct:
        total = 1.0
    elif saw_complete:
        total = 0.0
    else:
        # Potential-style dense signal: reward the fraction of the
        # demonstrated path actually reached, with action grounding as a
        # secondary tie-breaker only after progress is fixed.
        total = 0.8 * progress + 0.2 * imitation
    if return_components:
        comp_means = {k: (sum(v) / len(v) if v else 0.0) for k, v in comp_accum.items()}
        comp_means.update({
            "progress": float(progress),
            "imitation": float(imitation),
            "complete": float(saw_complete),
            "complete_correct": float(complete_correct),
            "wrong_complete": float(saw_complete and not complete_correct),
            "complete_step": float(complete_step),
            "final_page_match": float(curr_page == target_pid),
        })
        return total, comp_means
    return total


class AppGenA2BDense:
    """Dense step-level reward for appgen multi-turn training.

    Uses terminal correctness as the primary MDP objective:
    correct complete = 1, wrong complete = 0. Non-terminal rollouts get
    potential-style shaping from demonstrated path progress, with action
    grounding only as a secondary tie-breaker.
    """

    def __call__(self, completions: List[str], **kwargs) -> List[float]:
        global _dense_debug_count
        rewards = []
        for idx, completion in enumerate(completions):
            env_dir = kwargs.get("env_dir", [""])[idx]
            start_page = kwargs.get("start_page", ["page_0"])[idx]
            target_page = kwargs.get("target_page", [""])[idx]
            task_id = kwargs.get("task_id", [""])[idx]
            messages = kwargs.get("messages", [[]])[idx]

            try:
                ui = _load_ui_structure(env_dir)
            except Exception:
                rewards.append(0.0)
                continue

            task = _find_task(ui, task_id, start_page, target_page)
            if not task:
                rewards.append(0.0)
                continue

            gt_transitions = task.get("transitions", [])
            if not gt_transitions:
                rewards.append(0.0)
                continue

            reward, comps = _replay_and_score_steps(
                env_dir, start_page, messages, gt_transitions,
                return_components=True,
            )

            if _dense_debug_count < 50:
                _dense_debug_count += 1
                n_ast = sum(1 for m in messages if m["role"] == "assistant")
                print(f"[A2B_DENSE] idx={idx} env={Path(env_dir).name} "
                      f"start={start_page} target={target_page} "
                      f"n_steps={n_ast} gt_steps={len(gt_transitions)} "
                      f"reward={reward:.3f} "
                      f"progress={comps['progress']:.2f} "
                      f"act={comps['action']:.2f} coord={comps['coord']:.2f} "
                      f"fmt={comps['format']:.2f} "
                      f"wrong_complete={comps['wrong_complete']:.0f}")

            rewards.append(reward)

        return rewards


# ── Registration ────────────────────────────────────────────────────

def register_plugins():
    """Register appgen plugins with swift's plugin registries.

    Call this before swift's training starts. Safe to call multiple times.
    """
    try:
        from swift.plugin.multi_turn import multi_turns
        from swift.plugin.orm import orms
    except ImportError as e:
        raise ImportError(
            "Cannot import swift plugins — is ms-swift installed? "
            "Run: pip install ms-swift"
        ) from e

    multi_turns["appgen_multi_turn"] = appgen_multi_turn
    orms["appgen_a2b"] = AppGenA2B
    orms["appgen_a2b_dense"] = AppGenA2BDense
    orms["appgen_action_match"] = AppGenActionMatchORM
    orms["appgen_coordinate_match"] = AppGenCoordinateMatchORM
    orms["appgen_intent_match"] = AppGenIntentMatchORM
    orms["appgen_format"] = AppGenFormatORM
