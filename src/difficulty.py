"""Shared difficulty normalization helpers."""
from __future__ import annotations

from typing import Any, Mapping


INT_DIFFICULTY_LIMITS: dict[str, tuple[int, int]] = {
    "avg_elements_per_page": (3, 10),
    "task_count": (2, 8),
    "max_task_path": (3, 20),
}

_DEFAULTS: dict[str, Any] = {
    "avg_elements_per_page": 5,
    "task_count": 4,
    "max_task_path": 8,
}


def _clamp_int(name: str, value: Any) -> int:
    lo, hi = INT_DIFFICULTY_LIMITS[name]
    try:
        ivalue = int(value)
    except (TypeError, ValueError):
        ivalue = int(_DEFAULTS[name])
    return max(lo, min(hi, ivalue))


def horizon_floor(max_task_path: int) -> int:
    """Task paths must be exactly max_task_path (strict equality)."""
    return max(2, max_task_path)


def repair_difficulty_dict(
    difficulty: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Clamp the difficulty vector while preserving explicit settings."""
    raw = dict(difficulty or {})
    fixed: dict[str, Any] = dict(raw)

    for name in INT_DIFFICULTY_LIMITS:
        fixed[name] = _clamp_int(name, raw.get(name, _DEFAULTS[name]))

    for legacy in ("include_bottom_nav", "include_signin", "include_popup"):
        fixed.pop(legacy, None)

    return fixed
