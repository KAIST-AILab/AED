"""Mobile-GUI transcript formatting helpers.

The navigation policy can be trained/evaluated in three prompt formats:

``inline_history``
    Legacy single-turn rows. The current user message carries
    ``<image> Goal: ... History: step1: ...``.

``no_history``
    Single-turn rows with no inline History. The model sees only the current
    screenshot and goal.

``multi_turn``
    One supervised target per row, but previous gold turns are represented as
    actual chat messages. Previous user screenshots are replaced by a short
    placeholder and only the newest user message carries ``<image>``.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

INLINE_HISTORY = "inline_history"
NO_HISTORY = "no_history"
MULTI_TURN = "multi_turn"

_ALIASES = {
    "inline": INLINE_HISTORY,
    "single": INLINE_HISTORY,
    "single_turn": INLINE_HISTORY,
    "history": INLINE_HISTORY,
    "none": NO_HISTORY,
    "strip_history": NO_HISTORY,
    "nohistory": NO_HISTORY,
    "no-history": NO_HISTORY,
    "multiturn": MULTI_TURN,
    "multi-turn": MULTI_TURN,
    "messages": MULTI_TURN,
    "transcript": MULTI_TURN,
}

PREVIOUS_USER_PLACEHOLDER = "** Screen Info **"


def normalize_transcript_format(value: str | None, default: str = INLINE_HISTORY) -> str:
    fmt = (value or default or INLINE_HISTORY).strip().lower()
    fmt = _ALIASES.get(fmt, fmt)
    if fmt not in {INLINE_HISTORY, NO_HISTORY, MULTI_TURN}:
        raise ValueError(
            "unknown transcript format %r; expected one of: %s"
            % (value, ", ".join([INLINE_HISTORY, NO_HISTORY, MULTI_TURN]))
        )
    return fmt


def uses_multiturn_transcript(value: str | None) -> bool:
    return normalize_transcript_format(value) == MULTI_TURN


def strip_inline_history(text: str) -> str:
    """Remove the legacy inline ``History:`` suffix from a user prompt."""
    text = str(text or "").strip()
    if " History: " in text:
        text = text.split(" History: ", 1)[0].rstrip()
    lines = [
        line for line in text.splitlines()
        if not line.strip().lower().startswith("history:")
    ]
    return "\n".join(lines).strip()


def current_user_text(task_desc: str) -> str:
    return f"<image> Goal: {str(task_desc or '').strip()}"


def previous_user_text(task_desc: str | None = None) -> str:
    return PREVIOUS_USER_PLACEHOLDER


def convert_nav_samples_to_transcript(
    samples: list[dict[str, Any]],
    transcript_format: str | None,
) -> list[dict[str, Any]]:
    """Convert sequential navigation SFT samples to the requested format.

    ``samples`` must be in gold trajectory order as emitted by the harvesters.
    Grounding/captioning auxiliary rows should not be passed here.
    """
    fmt = normalize_transcript_format(transcript_format)
    if fmt == INLINE_HISTORY:
        return samples

    out: list[dict[str, Any]] = []
    prev_key: tuple[Any, ...] | None = None
    prior_assistant: list[str] = []

    for sample in samples:
        s = deepcopy(sample)
        key = (
            s.get("env_dir"),
            s.get("task_id"),
            s.get("start_page"),
            s.get("target_page"),
        )
        if key != prev_key or int(s.get("step") or 0) == 0:
            prior_assistant = []
            prev_key = key

        messages = s.get("messages") or []
        current_assistant = ""
        if messages and isinstance(messages[-1], dict):
            current_assistant = str(messages[-1].get("content") or "")

        task_desc = str(s.get("task") or "")
        current_user = current_user_text(task_desc)

        if fmt == NO_HISTORY:
            new_messages = [
                {"role": "user", "content": current_user},
                {"role": "assistant", "content": current_assistant},
            ]
        else:
            new_messages = []
            for prev in prior_assistant:
                new_messages.append({
                    "role": "user",
                    "content": previous_user_text(task_desc),
                })
                new_messages.append({"role": "assistant", "content": prev})
            new_messages.append({"role": "user", "content": current_user})
            new_messages.append({"role": "assistant", "content": current_assistant})

        s["messages"] = new_messages
        s["transcript_format"] = fmt
        out.append(s)
        prior_assistant.append(current_assistant)

    return out
