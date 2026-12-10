"""Swift plugin: multi-turn env step + A2B reward (computer_use format).

Computer-use format actions:
  click(start_box='<|box_start|>(x1,y1),(x2,y2)<|box_end|>')
  scroll(start_box='...', direction='up|down|left|right')
  type(content='...')
  press(key='enter|back|home')
  long_press(start_box='...')
  finished
  impossible

Registration: call register_plugins_cu() before swift training starts.
"""
from __future__ import annotations

import json
import os
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List

from .swift_plugin import (
    _load_ui_structure,
    _find_transition_by_coord,
    _get_image_dimensions,
)


# ── Action regex (computer_use format) ────────────────────────────────

_RE_FINISHED = re.compile(r"Action:\s*finished", re.IGNORECASE)
_RE_IMPOSSIBLE = re.compile(r"Action:\s*impossible", re.IGNORECASE)

_RE_CLICK = re.compile(
    r"Action:\s*click\(start_box='<\|box_start\|>"
    r"\((\d+),\s*(\d+)\),\s*\((\d+),\s*(\d+)\)<\|box_end\|>'\)",
    re.IGNORECASE,
)
_RE_LONG_PRESS_CU = re.compile(
    r"Action:\s*long_press\(start_box='<\|box_start\|>"
    r"\((\d+),\s*(\d+)\),\s*\((\d+),\s*(\d+)\)<\|box_end\|>'\)",
    re.IGNORECASE,
)
_RE_SCROLL = re.compile(
    r"Action:\s*scroll\(start_box='<\|box_start\|>"
    r"\((\d+),\s*(\d+)\),\s*\((\d+),\s*(\d+)\)<\|box_end\|>'\s*,\s*"
    r"direction='(\w+)'\)",
    re.IGNORECASE,
)
_RE_TYPE_CU = re.compile(
    r"Action:\s*type\(content='((?:[^'\\]|\\.)*)'\)",
    re.IGNORECASE,
)
_RE_PRESS_KEY = re.compile(
    r"Action:\s*press\(key='(\w+)'\)",
    re.IGNORECASE,
)


def _bbox_center(x1: int, y1: int, x2: int, y2: int) -> tuple[int, int]:
    return (x1 + x2) // 2, (y1 + y2) // 2


def _truncate_action(text: str) -> str:
    for pattern in [_RE_FINISHED, _RE_IMPOSSIBLE, _RE_CLICK, _RE_LONG_PRESS_CU,
                    _RE_SCROLL, _RE_TYPE_CU, _RE_PRESS_KEY]:
        m = pattern.search(text)
        if m:
            depth = 0
            end = m.end()
            for i in range(m.start(), len(text)):
                if text[i] == "(":
                    depth += 1
                elif text[i] == ")":
                    depth -= 1
                    if depth == 0:
                        return text[: i + 1]
            return text[:end]
    return text


# ── Multi-turn plugin ────────────────────────────────────────────────

def appgen_multi_turn_cu(inputs: List[Dict]) -> List[Dict]:
    """Swift multi_turn_func plugin for computer_use format."""
    outputs = []
    max_turns = int(os.environ.get("MT_RL_MAX_TURNS", "12"))

    for inp in inputs:
        inp["finished"] = False
        env_dir = inp.get("env_dir", "")
        curr_action = inp["messages"][-1]["content"]

        truncated = _truncate_action(curr_action)
        if truncated != curr_action:
            inp["messages"][-1]["content"] = truncated
            curr_action = truncated

        if inp.get("finish_reason") == "length":
            inp["finish_reason"] = "stop"

        user_idx = 0
        for i in range(len(inp["messages"]) - 1, -1, -1):
            if inp["messages"][i]["role"] == "user":
                user_idx = i
                break

        user_content = inp["messages"][user_idx]["content"]

        # --- "finished" action ---
        if _RE_FINISHED.search(curr_action):
            inp["finished"] = True
            img_path = inp["images"][0]["path"]
            inp["curr_page"] = Path(img_path).stem
            inp["finish_reason"] = "stop"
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
            outputs.append(deepcopy(inp))
            continue

        # --- press(key='...') ---
        press_match = _RE_PRESS_KEY.search(curr_action)
        if press_match:
            key = press_match.group(1).lower()
            if key == "enter":
                curr_image_path = inp["images"][0]["path"]
                try:
                    ui = _load_ui_structure(env_dir)
                except Exception:
                    inp = _append_history_cu(inp, user_idx, curr_action, same_page=True)
                    outputs.append(deepcopy(inp))
                    continue

                curr_page_id = Path(curr_image_path).stem
                page_data = ui.get("pages", {}).get(curr_page_id, {})
                transitions = page_data.get("transitions", [])

                input_t = None
                for t in transitions:
                    if (t.get("action") or "").lower() in ("type", "input"):
                        input_t = t
                        break

                if input_t:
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

                inp = _append_history_cu(inp, user_idx, curr_action, same_page=(input_t is None))
            else:
                inp = _append_history_cu(inp, user_idx, curr_action, same_page=True)
            outputs.append(deepcopy(inp))
            continue

        # --- type(content='...') ---
        type_match = _RE_TYPE_CU.search(curr_action)
        if type_match:
            inp["_typed_text"] = type_match.group(1)
            inp = _append_history_cu(inp, user_idx, curr_action, same_page=True)
            outputs.append(deepcopy(inp))
            continue

        # --- scroll(start_box='...', direction='...') ---
        scroll_match = _RE_SCROLL.search(curr_action)
        if scroll_match:
            x1 = int(scroll_match.group(1))
            y1 = int(scroll_match.group(2))
            cx, cy = _bbox_center(x1, y1, int(scroll_match.group(3)), int(scroll_match.group(4)))
            curr_image_path = inp["images"][0]["path"]
            try:
                ui = _load_ui_structure(env_dir)
            except Exception:
                inp = _append_history_cu(inp, user_idx, curr_action, same_page=True)
                outputs.append(deepcopy(inp))
                continue

            curr_page_id = Path(curr_image_path).stem
            page_data = ui.get("pages", {}).get(curr_page_id, {})
            transitions = page_data.get("transitions", [])
            swipe_ts = [t for t in transitions if (t.get("action") or "").lower() == "swipe"]
            hit = _find_transition_by_coord(swipe_ts, cx, cy, curr_image_path)
            if hit:
                target_pid = hit["target_page"]
                new_image_path = curr_image_path.replace(
                    Path(curr_image_path).name, f"{target_pid}.png"
                )
                inp["images"] = [{"bytes": None, "path": new_image_path}]
            inp = _append_history_cu(inp, user_idx, curr_action, same_page=(not hit))
            outputs.append(deepcopy(inp))
            continue

        # --- click / long_press ---
        click_match = _RE_CLICK.search(curr_action)
        lp_match = _RE_LONG_PRESS_CU.search(curr_action)
        coord_match = click_match or lp_match
        if not coord_match:
            inp = _append_history_cu(inp, user_idx, curr_action, same_page=True)
            outputs.append(deepcopy(inp))
            continue

        is_long_press = bool(lp_match and not click_match)
        verbs: tuple[str, ...] = ("long_press",) if is_long_press else ("tap", "")

        cx, cy = _bbox_center(
            int(coord_match.group(1)), int(coord_match.group(2)),
            int(coord_match.group(3)), int(coord_match.group(4)),
        )
        curr_image_path = inp["images"][0]["path"]

        try:
            ui = _load_ui_structure(env_dir)
        except Exception:
            inp = _append_history_cu(inp, user_idx, curr_action, same_page=True)
            outputs.append(deepcopy(inp))
            continue

        curr_page_id = Path(curr_image_path).stem
        page_data = ui.get("pages", {}).get(curr_page_id, {})
        transitions = page_data.get("transitions", [])

        filtered = [t for t in transitions if (t.get("action") or "").lower() in verbs]
        hit = _find_transition_by_coord(filtered, cx, cy, curr_image_path)
        if not hit and filtered != transitions:
            hit = _find_transition_by_coord(transitions, cx, cy, curr_image_path)

        if hit:
            target_pid = hit["target_page"]
            new_image_path = curr_image_path.replace(
                Path(curr_image_path).name, f"{target_pid}.png"
            )
            inp["images"] = [{"bytes": None, "path": new_image_path}]

        inp = _append_history_cu(inp, user_idx, curr_action, same_page=(hit is None))
        outputs.append(deepcopy(inp))

    return outputs


def _append_history_cu(
    inp: dict,
    user_idx: int,
    action: str,
    *,
    same_page: bool = False,
) -> dict:
    user_content = inp["messages"][user_idx]["content"]
    history_match = re.search(r"History: (.*?)(?:\. State:|$)", user_content)
    history = history_match.group(1) if history_match else ""
    step_count = len(re.findall(r"step\d+:", history))

    if _RE_PRESS_KEY.search(action):
        key_m = _RE_PRESS_KEY.search(action)
        key = key_m.group(1) if key_m else "key"
        next_step = f"step{step_count + 1}: press {key}"
    elif _RE_TYPE_CU.search(action):
        text_m = _RE_TYPE_CU.search(action)
        typed = text_m.group(1) if text_m else "text"
        thought_m = re.search(r"Thought:\s*(.+?)(?:\n|$)", action)
        elem = "input"
        if thought_m:
            into_m = re.search(r"into\s+(?:the\s+)?(\S+)", thought_m.group(1))
            if into_m:
                elem = into_m.group(1).rstrip(".")
        next_step = f"step{step_count + 1}: type '{typed}' into {elem}"
    elif _RE_SCROLL.search(action):
        scroll_m = _RE_SCROLL.search(action)
        direction = scroll_m.group(5) if scroll_m else "down"
        next_step = f"step{step_count + 1}: scroll {direction}"
    else:
        thought_m = re.search(r"Thought:\s*(.+?)(?:\n|$)", action)
        if thought_m:
            desc = thought_m.group(1).strip().rstrip(".")
            if len(desc) > 60:
                desc = desc[:57] + "..."
            next_step = f"step{step_count + 1}: {desc}"
        else:
            click_m = _RE_CLICK.search(action) or _RE_LONG_PRESS_CU.search(action)
            if click_m:
                action_type = "long_press" if _RE_LONG_PRESS_CU.search(action) else "click"
                cx, cy = _bbox_center(
                    int(click_m.group(1)), int(click_m.group(2)),
                    int(click_m.group(3)), int(click_m.group(4)),
                )
                next_step = f"step{step_count + 1}: {action_type} ({cx},{cy})"
            else:
                next_step = f"step{step_count + 1}: unknown action"

    new_history = f"{history}.{next_step}" if history and history != "Null" else next_step

    parts = user_content.split(" History: ")
    base_raw = parts[0]
    base_goal = re.sub(r"<image>\s*", "", base_raw).strip()

    inp["messages"][user_idx]["content"] = re.sub(
        r"<image>\s*", "", inp["messages"][user_idx]["content"],
    )
    inp["messages"].append({
        "role": "user",
        "content": f"<image> {base_goal} History: {new_history}",
    })
    return inp


# ── A2B reward ──────────────────────────────────────────────────────

_replay_debug_count = 0


def _replay_navigation_cu(env_dir: str, start_page: str, messages: list[dict], debug: bool = False) -> str:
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
        action = msg["content"]

        # press(key='enter')
        press_m = _RE_PRESS_KEY.search(action)
        if press_m and press_m.group(1).lower() == "enter":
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
                print(f"    [replay_cu] press enter typed='{typed_text}' {old}->{curr_page}")
            typed_text = ""
            continue

        # type(content='...')
        type_m = _RE_TYPE_CU.search(action)
        if type_m:
            typed_text = type_m.group(1)
            if debug:
                print(f"    [replay_cu] type('{typed_text}') stay={curr_page}")
            continue

        # scroll
        scroll_m = _RE_SCROLL.search(action)
        if scroll_m:
            cx, cy = _bbox_center(
                int(scroll_m.group(1)), int(scroll_m.group(2)),
                int(scroll_m.group(3)), int(scroll_m.group(4)),
            )
            page_data = pages.get(curr_page, {})
            transitions = page_data.get("transitions", [])
            swipe_ts = [t for t in transitions if (t.get("action") or "").lower() == "swipe"]
            image_path = str(Path(env_dir) / "images" / f"{curr_page}.png")
            hit = _find_transition_by_coord(swipe_ts, cx, cy, image_path)
            old = curr_page
            if hit:
                curr_page = hit["target_page"]
            if debug:
                print(f"    [replay_cu] scroll({cx},{cy}) {'HIT' if hit else 'MISS'} {old}->{curr_page}")
            continue

        # click / long_press
        click_m = _RE_CLICK.search(action)
        lp_m = _RE_LONG_PRESS_CU.search(action)
        coord_m = click_m or lp_m
        if not coord_m:
            if debug and not _RE_FINISHED.search(action):
                print(f"    [replay_cu] unrecognized: {action[:60]}")
            continue

        is_lp = bool(lp_m and not click_m)
        verbs = ("long_press",) if is_lp else ("tap", "")

        cx, cy = _bbox_center(
            int(coord_m.group(1)), int(coord_m.group(2)),
            int(coord_m.group(3)), int(coord_m.group(4)),
        )
        page_data = pages.get(curr_page, {})
        transitions = page_data.get("transitions", [])
        filtered = [t for t in transitions if (t.get("action") or "").lower() in verbs]
        image_path = str(Path(env_dir) / "images" / f"{curr_page}.png")
        hit = _find_transition_by_coord(filtered, cx, cy, image_path)
        old = curr_page
        if hit:
            curr_page = hit["target_page"]
        if debug:
            action_type = "long_press" if is_lp else "click"
            print(f"    [replay_cu] {action_type}({cx},{cy}) {'HIT' if hit else 'MISS'} {old}->{curr_page}")

    return curr_page


class AppGenA2BCU:
    """Sparse A2B reward for computer_use format."""

    def __call__(self, completions: List[str], **kwargs) -> List[float]:
        global _replay_debug_count
        rewards = []
        for idx, completion in enumerate(completions):
            if not _RE_FINISHED.search(completion):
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
                print(f"[A2B_CU_DEBUG] idx={idx} env={Path(env_dir).name} "
                      f"start={start_page} target={target_page} "
                      f"n_msgs={len(messages)} n_assistant={n_ast}")

            curr_page = _replay_navigation_cu(env_dir, start_page, messages, debug=do_debug)

            reward = 1.0 if curr_page == target_page else 0.0
            if do_debug:
                print(f"  => curr_page={curr_page} reward={reward}")
            rewards.append(reward)

        return rewards


# ── Single-turn ORMs (computer_use format) ───────────────────────────

from typing import Optional, Tuple


def _strip_reasoning(text: str) -> str:
    text = text.strip()
    if "</think>" in text:
        text = text.split("</think>")[-1]
    return text.strip()


def _extract_action_cu(text: str) -> Optional[str]:
    """Extract action name from CU format: 'Action: click(...)'."""
    m = re.search(r"Action:\s*([a-z_]+)", text)
    if not m:
        return None
    raw = m.group(1).strip().lower()
    mapping = {
        "click": "click",
        "long_press": "long_press",
        "scroll": "scroll",
        "type": "type",
        "press": "press",
        "finished": "finished",
        "impossible": "impossible",
    }
    return mapping.get(raw, raw)


def _extract_thought(text: str) -> str:
    m = re.search(r"[Tt]hought:\s*(.+?)(?:\n|$)", text, re.DOTALL)
    if not m:
        return ""
    thought = m.group(1).strip()
    thought = re.sub(r"\s+", " ", thought)
    return thought.rstrip(". ").lower()


def _extract_bbox_points(text: str) -> list[tuple[int, int, int, int]]:
    matches = re.findall(
        r"<\|box_start\|>\((\d+),\s*(\d+)\),\s*\((\d+),\s*(\d+)\)<\|box_end\|>",
        text,
    )
    return [(int(x1), int(y1), int(x2), int(y2)) for x1, y1, x2, y2 in matches]


def _extract_content_text(text: str) -> Optional[str]:
    m = re.search(r"content='((?:\\\\|\\'|[^'])*)'", text)
    if not m:
        return None
    value = m.group(1)
    value = value.replace("\\'", "'").replace("\\\\", "\\")
    return value


def _extract_key(text: str) -> Optional[str]:
    m = re.search(r"key='(\w+)'", text)
    return m.group(1) if m else None


def _extract_direction(text: str) -> Optional[str]:
    m = re.search(r"direction='(\w+)'", text)
    return m.group(1) if m else None


def _valid_box(box) -> bool:
    return isinstance(box, (list, tuple)) and len(box) == 4 and any(int(v) != 0 for v in box)


def _point_in_box(point: tuple[int, int], box) -> bool:
    x, y = point
    x1, y1, x2, y2 = [int(v) for v in box]
    return x1 <= x <= x2 and y1 <= y <= y2


def _coalesce_boxes(primary, fallback, size: int) -> list:
    if primary is not None:
        return primary
    if fallback is not None:
        return fallback
    return [[0, 0, 0, 0]] * size


def _normalize_action_cu(action: str) -> str:
    mapping = {
        "CLICK": "click", "TAP": "click",
        "SCROLL": "scroll", "SWIPE": "scroll",
        "TYPE": "type", "INPUT_TEXT": "type",
        "PRESS": "press",
        "LONG_PRESS": "long_press",
        "FINISHED": "finished", "COMPLETE": "finished",
        "IMPOSSIBLE": "impossible",
    }
    return mapping.get(str(action).strip().upper(), str(action).strip().lower())


def _same_action_cu(pred: Optional[str], gold: Optional[str], action_type: Optional[str]) -> bool:
    gold_norm = gold or _normalize_action_cu(action_type or "")
    return pred is not None and gold_norm is not None and pred == gold_norm


class AppGenActionMatchCU:
    """Reward 1.0 if predicted action type matches ground truth (CU format)."""

    def __call__(self, completions, solution, action_type=None, **kwargs) -> List[float]:
        rewards = []
        action_type = action_type or [None] * len(completions)
        for content, sol, gold_at in zip(completions, solution, action_type):
            content = _strip_reasoning(content)
            sol = _strip_reasoning(sol)
            pred = _extract_action_cu(content)
            gold = _extract_action_cu(sol)
            rewards.append(float(_same_action_cu(pred, gold, gold_at)))
        return rewards


class AppGenCoordinateMatchCU:
    """Reward 1.0 if predicted bbox center is within ground-truth bbox (CU format)."""

    def __call__(
        self, completions, solution,
        bbox=None, bbox_norm=None, action_type=None, **kwargs,
    ) -> List[float]:
        rewards = []
        bbox_boxes = _coalesce_boxes(bbox, bbox_norm, len(completions))
        action_type = action_type or [None] * len(completions)

        for content, sol, gt_bbox, gold_at in zip(
                completions, solution, bbox_boxes, action_type):
            content = _strip_reasoning(content)
            sol = _strip_reasoning(sol)
            pred = _extract_action_cu(content)
            gold = _extract_action_cu(sol)

            if not _same_action_cu(pred, gold, gold_at):
                rewards.append(0.0)
                continue

            if pred == "click" or pred == "long_press":
                bboxes = _extract_bbox_points(content)
                if not bboxes:
                    rewards.append(0.0)
                else:
                    cx = (bboxes[0][0] + bboxes[0][2]) // 2
                    cy = (bboxes[0][1] + bboxes[0][3]) // 2
                    rewards.append(float(_valid_box(gt_bbox) and _point_in_box((cx, cy), gt_bbox)))
            elif pred == "scroll":
                bboxes = _extract_bbox_points(content)
                if not bboxes:
                    rewards.append(0.0)
                else:
                    rewards.append(1.0)
            elif pred in {"type", "press", "finished", "impossible"}:
                rewards.append(1.0)
            else:
                rewards.append(0.0)

        return rewards


class AppGenIntentMatchCU:
    """Reward 1.0 if the intent (Thought text) matches ground truth (CU format)."""

    def __call__(self, completions, solution, action_type=None, **kwargs) -> List[float]:
        rewards = []
        action_type = action_type or [None] * len(completions)

        for content, sol, gold_at in zip(completions, solution, action_type):
            content = _strip_reasoning(content)
            sol = _strip_reasoning(sol)
            pred = _extract_action_cu(content)
            gold = _extract_action_cu(sol)

            if not _same_action_cu(pred, gold, gold_at):
                rewards.append(0.0)
                continue

            if pred == "click" or pred == "long_press":
                pred_thought = _extract_thought(content)
                sol_thought = _extract_thought(sol)
                pred_m = re.match(r"(?:click|long press)\s+(?:on\s+)?(.+)", pred_thought)
                sol_m = re.match(r"(?:click|long press)\s+(?:on\s+)?(.+)", sol_thought)
                if pred_m and sol_m:
                    rewards.append(float(pred_m.group(1).strip() == sol_m.group(1).strip()))
                else:
                    rewards.append(0.0)

            elif pred == "scroll":
                pred_dir = _extract_direction(content)
                sol_dir = _extract_direction(sol)
                if pred_dir and sol_dir:
                    rewards.append(float(pred_dir == sol_dir))
                else:
                    rewards.append(0.0)

            elif pred == "type":
                pred_text = _extract_content_text(content)
                sol_text = _extract_content_text(sol)
                if pred_text and sol_text:
                    rewards.append(float(pred_text.lower() == sol_text.lower()))
                else:
                    rewards.append(0.0)

            elif pred in ("finished", "impossible", "press"):
                rewards.append(1.0)

            else:
                rewards.append(0.0)

        return rewards


class AppGenFormatCU:
    """Reward 1.0 if output matches expected CU format."""

    def __init__(self):
        prefix = r"^(?:<think>.*?</think>\s*)?[Tt]hought:.*?\nAction:\s*"
        bbox = r"'<\|box_start\|>\(\d+,\s*\d+\),\s*\(\d+,\s*\d+\)<\|box_end\|>'"
        self.patterns = [
            re.compile(prefix + rf"click\(start_box={bbox}\)$"),
            re.compile(prefix + rf"long_press\(start_box={bbox}\)$"),
            re.compile(prefix + rf"scroll\(start_box={bbox},\s*direction='\w+'\)$"),
            re.compile(prefix + r"type\(content='[^']*'\)$"),
            re.compile(prefix + r"press\(key='\w+'\)$"),
            re.compile(prefix + r"finished$"),
            re.compile(prefix + r"impossible$"),
        ]

    def __call__(self, completions, **kwargs) -> List[float]:
        rewards = []
        for completion in completions:
            text = completion.strip()
            rewards.append(float(any(p.fullmatch(text) for p in self.patterns)))
        return rewards


# ── Dense step-level reward (CU format) ───────────────────────────

_dense_debug_count_cu = 0


def _score_single_step_cu(
    action_text: str,
    gt_transition: dict,
    env_dir: str,
    page_id: str,
) -> float:
    """Score one agent action against ground truth (CU format)."""
    action_text = _strip_reasoning(action_text)
    gt_action_raw = gt_transition.get("action", "tap")
    gt_action = _normalize_action_cu(gt_action_raw)
    pred_action = _extract_action_cu(action_text)

    # action match
    action_score = float(pred_action == gt_action) if pred_action else 0.0

    # coordinate match
    coord_score = 0.0
    if action_score > 0 and pred_action in ("click", "long_press"):
        bboxes = _extract_bbox_points(action_text)
        gt_bbox = gt_transition.get("icon_bbox", [0, 0, 0, 0])
        if bboxes and _valid_box(gt_bbox):
            cx = (bboxes[0][0] + bboxes[0][2]) // 2
            cy = (bboxes[0][1] + bboxes[0][3]) // 2
            coord_score = float(_point_in_box((cx, cy), gt_bbox))
    elif action_score > 0 and pred_action == "scroll":
        coord_score = 1.0
    elif action_score > 0 and pred_action in ("type", "press", "finished"):
        coord_score = 1.0

    # intent match
    intent_score = 0.0
    if action_score > 0:
        if pred_action in ("click", "long_press"):
            pred_thought = _extract_thought(action_text)
            gt_label = (gt_transition.get("target_element_label") or "").strip()
            if not gt_label:
                el_id = gt_transition.get("target_element", "")
                gt_label = el_id.replace("_", " ").strip() if el_id else ""
            if gt_label and gt_label.lower() in pred_thought:
                intent_score = 1.0
        elif pred_action == "scroll":
            pred_dir = _extract_direction(action_text)
            gt_dir = gt_transition.get("swipe_direction", "")
            if pred_dir and gt_dir and pred_dir.lower() == gt_dir.lower():
                intent_score = 1.0
        elif pred_action == "type":
            pred_text = _extract_content_text(action_text)
            gt_text = gt_transition.get("match_content", "")
            if pred_text and gt_text and gt_text.lower() in pred_text.lower():
                intent_score = 1.0
        elif pred_action in ("press", "finished"):
            intent_score = 1.0

    # format match
    format_checker = AppGenFormatCU()
    format_score = format_checker([action_text])[0]

    return 0.25 * action_score + 0.25 * coord_score + 0.25 * intent_score + 0.25 * format_score


def _replay_and_score_steps_cu(
    env_dir: str,
    start_page: str,
    messages: list[dict],
    gt_transitions: list[dict],
) -> float:
    """Replay agent actions, score each step against ground truth (CU format)."""
    try:
        ui = _load_ui_structure(env_dir)
    except Exception:
        return 0.0

    pages = ui.get("pages", {})
    curr_page = start_page
    gt_idx = 0
    step_scores: list[float] = []
    typed_text = ""

    for msg in messages:
        if msg["role"] != "assistant":
            continue

        action_text = msg["content"]
        page_before = curr_page

        if _RE_FINISHED.search(action_text):
            break

        # type() actions don't advance pages — skip from scoring
        type_m = _RE_TYPE_CU.search(action_text)
        if type_m:
            typed_text = type_m.group(1)
            continue

        # Score this step
        if gt_idx < len(gt_transitions):
            gt_t = gt_transitions[gt_idx]
            if page_before == gt_t.get("from", ""):
                score = _score_single_step_cu(action_text, gt_t, env_dir, page_before)
                step_scores.append(score)
                gt_idx += 1
            else:
                step_scores.append(0.0)
        else:
            step_scores.append(0.0)

        # Replay navigation to update curr_page
        press_m = _RE_PRESS_KEY.search(action_text)
        if press_m and press_m.group(1).lower() == "enter":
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
        elif _RE_SCROLL.search(action_text):
            scroll_m = _RE_SCROLL.search(action_text)
            cx, cy = _bbox_center(
                int(scroll_m.group(1)), int(scroll_m.group(2)),
                int(scroll_m.group(3)), int(scroll_m.group(4)),
            )
            page_data = pages.get(curr_page, {})
            transitions = page_data.get("transitions", [])
            swipe_ts = [t for t in transitions if (t.get("action") or "").lower() == "swipe"]
            image_path = str(Path(env_dir) / "images" / f"{curr_page}.png")
            hit = _find_transition_by_coord(swipe_ts, cx, cy, image_path)
            if hit:
                curr_page = hit["target_page"]
        else:
            click_m = _RE_CLICK.search(action_text)
            lp_m = _RE_LONG_PRESS_CU.search(action_text)
            coord_m = click_m or lp_m
            if coord_m:
                is_lp = bool(lp_m and not click_m)
                verbs = ("long_press",) if is_lp else ("tap", "")
                cx, cy = _bbox_center(
                    int(coord_m.group(1)), int(coord_m.group(2)),
                    int(coord_m.group(3)), int(coord_m.group(4)),
                )
                page_data = pages.get(curr_page, {})
                transitions = page_data.get("transitions", [])
                filtered = [t for t in transitions if (t.get("action") or "").lower() in verbs]
                image_path = str(Path(env_dir) / "images" / f"{curr_page}.png")
                hit = _find_transition_by_coord(filtered, cx, cy, image_path)
                if hit:
                    curr_page = hit["target_page"]

    # Penalize unfinished ground-truth steps
    remaining = len(gt_transitions) - gt_idx
    step_scores.extend([0.0] * remaining)

    if not step_scores:
        return 0.0

    return sum(step_scores) / len(step_scores)


class AppGenA2BDenseCU:
    """Dense step-level reward for computer_use format."""

    def __call__(self, completions: List[str], **kwargs) -> List[float]:
        global _dense_debug_count_cu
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

            from .swift_plugin import _find_task
            task = _find_task(ui, task_id, start_page, target_page)
            if not task:
                rewards.append(0.0)
                continue

            gt_transitions = task.get("transitions", [])
            if not gt_transitions:
                rewards.append(0.0)
                continue

            reward = _replay_and_score_steps_cu(
                env_dir, start_page, messages, gt_transitions,
            )

            if _dense_debug_count_cu < 20:
                _dense_debug_count_cu += 1
                n_ast = sum(1 for m in messages if m["role"] == "assistant")
                print(f"[A2B_DENSE_CU] idx={idx} env={Path(env_dir).name} "
                      f"start={start_page} target={target_page} "
                      f"n_steps={n_ast} gt_steps={len(gt_transitions)} "
                      f"reward={reward:.3f}")

            rewards.append(reward)

        return rewards


# ── Registration ────────────────────────────────────────────────────

def register_plugins_cu():
    try:
        from swift.plugin.multi_turn import multi_turns
        from swift.plugin.orm import orms
    except ImportError as e:
        raise ImportError("Cannot import swift plugins — is ms-swift installed?") from e

    multi_turns["appgen_multi_turn_cu"] = appgen_multi_turn_cu
    orms["appgen_a2b_cu"] = AppGenA2BCU
    orms["appgen_a2b_dense_cu"] = AppGenA2BDenseCU
    orms["appgen_action_match_cu"] = AppGenActionMatchCU
    orms["appgen_coordinate_match_cu"] = AppGenCoordinateMatchCU
    orms["appgen_intent_match_cu"] = AppGenIntentMatchCU
    orms["appgen_format_cu"] = AppGenFormatCU
