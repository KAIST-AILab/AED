"""Shared legacy inline-History formatting.

The old qwen2.5-VL nav SFT data trained the model on a SINGLE user turn of
the form::

    <image> Goal: {task} History: step1: tap {label}; step2: swipe up; ...

i.e. an inline, **label-based** text history of the agent's past actions
(separator ``"; "``, 1-based ``step{N}:`` numbering, the ``" History: "``
prefix omitted entirely when there is no history yet).

New multi-turn transcript experiments use ``src.mobile_transcript`` instead:
previous user turns become placeholders, previous assistant actions remain chat
turns, and only the newest user turn carries ``<image> Goal: ...``. This module
is retained so legacy inline-history runs can still be reproduced exactly.

``_id_to_readable`` / ``_element_label`` are copied **verbatim** from
``sft_data_generator.py`` (the SFT generator) so labels match exactly. This is
a leaf module (stdlib only) importable from both ``src.environment`` and
``src.swift_plugin_mobile`` without an import cycle.
"""
from __future__ import annotations

# Verbatim from src/sft_data_generator.py — DO NOT diverge: the SFT history
# labels are produced by exactly this prefix list + replacement.
_STRUCTURAL_PREFIXES = ("btn_", "nav_", "tab_", "icon_", "link_", "img_",
                        "set_", "lang_", "opt_", "toggle_", "switch_",
                        "menu_", "bar_", "card_", "item_", "row_")


def id_to_readable(element_id: str) -> str:
    """``btn_shop`` → ``shop`` (verbatim from sft_data_generator._id_to_readable)."""
    s = element_id or "element"
    for prefix in _STRUCTURAL_PREFIXES:
        if s.lower().startswith(prefix):
            s = s[len(prefix):]
            break
    return s.replace("_", " ").strip() or "element"


def element_label(transition: dict) -> str:
    """Human label of a transition (verbatim from sft_data_generator._element_label):
    explicit ``target_element_label`` first, else a cleaned ``target_element`` id."""
    label = (transition.get("target_element_label") or "").strip()
    if label:
        return label
    return id_to_readable(transition.get("target_element", ""))


def step_fragment(
    action: str,
    *,
    label: str | None = None,
    direction: str | None = None,
    text: str | None = None,
    app: str | None = None,
) -> str | None:
    """One inline-History fragment (WITHOUT the ``step{N}: `` prefix), matching
    the SFT templates exactly. Returns ``None`` for actions the SFT generator
    never recorded in History (press_back / press_home / drag / wait / answer /
    terminate / invalid) — callers must then leave the prior history unchanged.

    Templates (verbatim from sft_data_generator_qwen3):
      tap        -> ``tap {label}``
      long_press -> ``long press {label}``
      swipe      -> ``swipe {direction}``
      type       -> ``type '{text}'``   (single quotes, no escaping)
      press_enter-> ``press enter``
      open_app   -> ``open {app}``
    """
    if action == "tap":
        return f"tap {label or 'screen'}"
    if action == "long_press":
        return f"long press {label or 'screen'}"
    if action == "swipe":
        return f"swipe {(direction or '').strip() or 'up'}"
    if action == "type":
        return "type '%s'" % (text if text is not None else "")
    if action == "press_enter":
        return "press enter"
    if action == "open_app":
        return f"open {(app or '').strip() or 'the app'}"
    return None


def append_step(history: str, fragment: str | None) -> str:
    """Append ``fragment`` to an existing inline-History string with correct
    1-based ``step{N}:`` numbering and ``"; "`` separation. ``fragment`` of
    ``None`` returns ``history`` unchanged (non-recorded action)."""
    if not fragment:
        return history
    history = history.strip()
    # Number = (count of existing "stepN:" markers) + 1, matching the SFT
    # generator's len(history_parts)+1.
    import re
    n = len(re.findall(r"step\d+:", history)) + 1
    step = f"step{n}: {fragment}"
    return f"{history}; {step}" if history else step
