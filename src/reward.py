"""Reward functions for GUI agent training.

All coordinates are raw pixel values (no normalization).

Reward functions:
  - ActionMatch:       predicted tap coords close to ground truth
  - CoordinateMatch:   predicted tap coords fall within reference bbox
  - IntentMatch:       predicted intent (tap vs complete) matches
  - FormatConstraint:  output follows the expected format
  - A2B:               sparse trajectory reward (reached target + said complete)
"""
from __future__ import annotations

import re
from typing import Any


def _parse_action_type(text: str) -> str:
    if re.search(r"Action:\s*complete", text, re.IGNORECASE):
        return "complete"
    if re.search(r"Action:\s*tap\(", text, re.IGNORECASE):
        return "tap"
    if re.search(r"Action:\s*swipe\(", text, re.IGNORECASE):
        return "swipe"
    if re.search(r"Action:\s*type\(", text, re.IGNORECASE):
        return "type"
    if re.search(r"Action:\s*press_enter", text, re.IGNORECASE):
        return "press_enter"
    if re.search(r"Action:\s*press_back", text, re.IGNORECASE):
        return "press_back"
    if re.search(r"Action:\s*press_home", text, re.IGNORECASE):
        return "press_home"
    return "unknown"


def _parse_tap_coords(text: str) -> tuple[int, int] | None:
    match = re.search(
        r"tap\(start_box='<\|box_start\|>\((\d+),(\d+)\)<\|box_end\|>'\)",
        text,
    )
    if match:
        return int(match.group(1)), int(match.group(2))
    return None


def _point_in_bbox(x: int, y: int, bbox: list[int]) -> bool:
    """Check if pixel (x, y) is within [x1, y1, x2, y2] bbox."""
    if len(bbox) != 4:
        return False
    return bbox[0] <= x <= bbox[2] and bbox[1] <= y <= bbox[3]


# ── Reward functions ─────────────────────────────────────────────────

class ActionMatch:
    """Check if predicted action matches ground truth.

    For tap: compares raw pixel coordinates with tolerance.
    """

    def __init__(self, tolerance: int = 50):
        self.tolerance = tolerance

    def __call__(self, completions: list[str], solution: list[str], **kwargs) -> list[float]:
        rewards = []
        for comp, sol in zip(completions, solution):
            pred_type = _parse_action_type(comp)
            sol_type = _parse_action_type(sol)
            if pred_type != sol_type:
                rewards.append(0.0)
                continue
            if pred_type == "complete":
                rewards.append(1.0)
                continue
            pred_coords = _parse_tap_coords(comp)
            sol_coords = _parse_tap_coords(sol)
            if pred_coords and sol_coords:
                dx = abs(pred_coords[0] - sol_coords[0])
                dy = abs(pred_coords[1] - sol_coords[1])
                rewards.append(1.0 if dx <= self.tolerance and dy <= self.tolerance else 0.0)
            else:
                rewards.append(0.0)
        return rewards


class CoordinateMatch:
    """Check if predicted tap pixel coords fall within the reference bbox."""

    def __call__(self, completions: list[str], solution: list[str], **kwargs) -> list[float]:
        bbox_list = kwargs.get("bbox", [None] * len(completions))
        if not isinstance(bbox_list, list):
            bbox_list = [bbox_list] * len(completions)

        rewards = []
        for comp, bbox in zip(completions, bbox_list):
            coords = _parse_tap_coords(comp)
            if coords is None:
                rewards.append(1.0 if _parse_action_type(comp) == "complete" else 0.0)
                continue
            if bbox and len(bbox) == 4:
                rewards.append(1.0 if _point_in_bbox(coords[0], coords[1], bbox) else 0.0)
            else:
                rewards.append(0.0)
        return rewards


class IntentMatch:
    """Check if predicted intent (tap/complete) matches ground truth."""

    def __call__(self, completions: list[str], solution: list[str], **kwargs) -> list[float]:
        return [
            1.0 if _parse_action_type(c) == _parse_action_type(s) else 0.0
            for c, s in zip(completions, solution)
        ]


class FormatConstraint:
    """Check if the output follows the expected AMEX format."""

    _PATTERN = re.compile(
        r"Explain:\s*.+\t"
        r"Action:\s*(?:"
        r"tap\(start_box='<\|box_start\|>\(\d+,\d+\)<\|box_end\|>'\)"
        r"|long_press\(start_box='<\|box_start\|>\(\d+,\d+\)<\|box_end\|>'\)"
        r"|swipe\(start_box='<\|box_start\|>\(\d+,\d+\)<\|box_end\|>',\s*end_box='<\|box_start\|>\(\d+,\d+\)<\|box_end\|>'\)"
        r"|type\(text='[^']*'\)"
        r"|press_enter\(\)"
        r"|press_back\(\)"
        r"|press_home\(\)"
        r"|complete"
        r")",
        re.IGNORECASE,
    )

    def __call__(self, completions: list[str], solution: list[str], **kwargs) -> list[float]:
        return [1.0 if self._PATTERN.search(c) else 0.0 for c in completions]


class A2B:
    """Sparse trajectory-level reward: 1.0 if reached target + said complete."""

    def __call__(self, completions: list[str], solution: list[str], **kwargs) -> list[float]:
        current_pages = kwargs.get("current_page", [None] * len(completions))
        target_pages = kwargs.get("target_page", [None] * len(completions))
        rewards = []
        for comp, curr, tgt in zip(completions, current_pages, target_pages):
            is_complete = _parse_action_type(comp) == "complete"
            at_target = curr == tgt if curr and tgt else False
            rewards.append(1.0 if is_complete and at_target else 0.0)
        return rewards


# ── Registry ─────────────────────────────────────────────────────────

REWARD_REGISTRY = {
    "action_match": ActionMatch,
    "coordinate_match": CoordinateMatch,
    "intent_match": IntentMatch,
    "format_constraint": FormatConstraint,
    "a2b": A2B,
}

ST_RL_REWARD_FUNCS = ["action_match", "coordinate_match", "intent_match", "format_constraint"]
ST_RL_REWARD_WEIGHTS = [0.35, 0.25, 0.25, 0.15]
MT_RL_REWARD_FUNCS = ["a2b"]
MT_RL_REWARD_WEIGHTS = [1.0]


def build_reward_funcs(names: list[str]) -> list:
    return [REWARD_REGISTRY[n]() for n in names]


def compute_weighted_reward(
    completions: list[str],
    solution: list[str],
    reward_funcs: list,
    weights: list[float],
    **kwargs,
) -> list[float]:
    n = len(completions)
    combined = [0.0] * n
    for func, w in zip(reward_funcs, weights):
        scores = func(completions, solution, **kwargs)
        for i in range(n):
            combined[i] += w * scores[i]
    return combined
