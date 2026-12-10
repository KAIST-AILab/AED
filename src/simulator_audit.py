"""Quality gates for generated AppGen simulator environments.

The audit operates on the final ``ui_structure.json`` consumed by GRPO, not
only the planner YAML. This catches mismatches introduced by rendering,
element extraction, launcher wrapping, or mutation replay before a bad level
enters the PLR buffer.
"""
from __future__ import annotations

import json
import re
from collections import deque
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from .difficulty import horizon_floor, repair_difficulty_dict


_LAUNCHER_PAGE_IDS = {"phone_home", "app_drawer"}
_NON_TARGET_PREFIXES = ("external_app_", "ext_app_")
_INPUT_TYPES = {"input", "type", "text_input"}
_TWO_ACTION_TYPES = {"dropdown", "scroll_find"}
_GENERIC_OPTION_VALUES = {
    "option a", "option b", "option c", "option d",
    "result a", "result b", "item 1", "item 2",
}
_FILLER_TASK_WORDS = {
    "navigate", "navigation", "go", "open", "visit", "reach", "screen",
    "page", "section", "tab", "menu", "details", "destination",
}
_TERMINAL_STATE_WORDS = {
    "confirm", "confirmation", "confirmed", "success", "submitted", "saved",
    "complete", "completed", "review", "receipt", "summary", "result",
    "results", "sent", "scheduled", "booked", "exported", "updated",
    "created", "added", "applied", "filtered", "selected", "report",
    "order", "checkout", "goal", "progress", "history", "detail",
}
_TASK_META_WORDING = (
    "confirm the",
    "verify the",
    "correctly displayed",
    "make sure",
    "in your workspace",
)
_MOBILE_META_TEXT_RE = re.compile(
    r"\b("
    r"workflow stage|state thread|ledger|visible evidence|terminal proof|"
    r"reference information|workspace note|supporting detail|"
    r"selector context|picker context"
    r")\b",
    re.IGNORECASE,
)
_MONTH_YEAR_RE = re.compile(
    r"^\s*(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
    r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|"
    r"nov(?:ember)?|dec(?:ember)?)\s+\d{4}\s*$",
    re.IGNORECASE,
)
_DATE_CONTEXT_RE = re.compile(
    r"\b(date|due|deadline|calendar|month|year|weekday|schedule)\b",
    re.IGNORECASE,
)
# A browsable collection is recognised by GENERIC collection/browse vocabulary
# (domain-agnostic) — NOT by enumerating one domain's entity plurals
# (orders/transactions/products/accounts/...). The structural fallback in
# `_page_is_list_context` (>=3 row-like elements via `_ROW_CONTEXT_RE`) covers
# any domain whose collection isn't named with these generic words.
_LIST_CONTEXT_RE = re.compile(
    r"\b(list|feed|results?|directory|catalog|history|browse|queue|"
    r"items?|inbox|search)\b",
    re.IGNORECASE,
)
_ROW_CONTEXT_RE = re.compile(
    r"\b(row|card|item|result|entry|record|tile|cell)\b",
    re.IGNORECASE,
)
_FAKE_SCROLL_LABEL_RE = re.compile(
    r"^\s*(scroll|swipe|find|locate|search)\s+(to|for|down|up)\b",
    re.IGNORECASE,
)


def _norm_title(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()


# The pipeline wires the visible commit pill rendered next to a text input
# as a real tap control ``<input_id>_submit`` aliasing the input's
# press_enter hop (an ALTERNATIVE trigger for the SAME hop). Audits must
# treat the (input ↔ alias) pair as one control: the alias is excluded from
# duplicate-hop detection, coverage ratios, and layout/transition symmetry.
_INPUT_COMMIT_ALIAS_SUFFIX = "_submit"


def _input_commit_alias_ids(page: dict[str, Any]) -> set[str]:
    """Ids of wired input commit-button aliases on ``page``.

    An alias is a ``tap`` transition whose target_element is
    ``<base>_submit`` where a type/input transition for ``<base>`` performs
    the same hop (same target_page) on the same page.
    """
    transitions = [
        t for t in page.get("transitions") or [] if isinstance(t, dict)
    ]
    out: set[str] = set()
    for tr in transitions:
        if str(tr.get("action") or "tap").lower() != "tap":
            continue
        eid = str(tr.get("target_element") or "")
        if not eid.endswith(_INPUT_COMMIT_ALIAS_SUFFIX):
            continue
        base = eid[: -len(_INPUT_COMMIT_ALIAS_SUFFIX)]
        if not base:
            continue
        for other in transitions:
            if (
                str(other.get("target_element") or "") == base
                and str(other.get("action") or "").lower() in _INPUT_TYPES
                and other.get("target_page") == tr.get("target_page")
            ):
                out.add(eid)
                break
    return out


def _same_screen_context_ids(
    page: dict[str, Any],
    *,
    acted_element: str = "",
    transition: dict[str, Any] | None = None,
) -> set[str]:
    """Return stable, non-filler visible ids that should survive local state.

    Same-screen dropdown/toggle/checkbox transitions are allowed to mutate the
    acted control and directly-related CTA/status rows, but the surrounding
    entity/form/list context should remain visible. This gives the audit a
    structural signal instead of accepting a role string that merely says
    "same-screen".
    """
    skip_tokens = (
        "back", "home", "nav", "tab", "close",
        "density_evidence", "advance_to_", "spinner",
    )
    cta_tokens = (
        "btn", "button", "continue", "next", "submit", "save", "confirm",
        "done", "finish", "apply", "review",
    )
    transient_dropdown_tokens = ()
    if str((transition or {}).get("action") or "").lower() == "dropdown":
        # Open dropdown/menu rows are transient choices. They should not be
        # required to survive after one option has been selected; only the
        # surrounding form/list/entity context should remain stable.
        transient_dropdown_tokens = (
            "opt_", "option_", "menu_opt", "menu_item", "dropdown_option",
        )
    acted = str(acted_element or "")
    out: set[str] = set()
    for eid, meta in (page.get("layout") or {}).items():
        sid = str(eid)
        low = sid.lower()
        if sid == acted:
            continue
        if any(tok in low for tok in skip_tokens):
            continue
        if any(tok in low for tok in cta_tokens):
            continue
        if transient_dropdown_tokens and any(
            tok in low for tok in transient_dropdown_tokens
        ):
            continue
        if str((meta or {}).get("type") or "").lower() == "system":
            continue
        out.add(sid)
    return out


def _same_screen_state_issue(
    src_page: dict[str, Any],
    dst_page: dict[str, Any],
    transition: dict[str, Any],
) -> str | None:
    src_name = _norm_title(
        src_page.get("page_name")
        or src_page.get("name")
        or src_page.get("semantic_id")
    )
    dst_name = _norm_title(
        dst_page.get("page_name")
        or dst_page.get("name")
        or dst_page.get("semantic_id")
    )
    if src_name and dst_name and src_name != dst_name:
        return (
            f"page title changed {src_page.get('page_name')!r}->"
            f"{dst_page.get('page_name')!r}"
        )

    acted = str(transition.get("target_element") or "")
    src_context = _same_screen_context_ids(
        src_page, acted_element=acted, transition=transition
    )
    dst_context = _same_screen_context_ids(dst_page)
    if not src_context:
        return None
    preserved = src_context & dst_context
    # A single stable context id is too thin a signal to judge "same screen"
    # (one dropped row should not discard the env), so only enforce preservation
    # once there are >=2 context ids. 2 -> keep >=1, 3+ -> keep >= half.
    if len(src_context) <= 1:
        return None
    required = 1 if len(src_context) == 2 else max(2, int(len(src_context) * 0.5))
    if len(preserved) < required:
        missing = sorted(src_context - dst_context)[:5]
        return (
            "surrounding same-screen context not preserved; "
            f"kept {len(preserved)}/{len(src_context)} stable context ids, "
            f"missing {missing}"
        )
    return None


def _is_generic_option(value: Any) -> bool:
    return str(value or "").strip().lower() in _GENERIC_OPTION_VALUES


def _tokens(text: Any) -> set[str]:
    return {
        t for t in re.findall(r"[a-z0-9]+", str(text or "").lower())
        if len(t) >= 3
    }


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / max(1, len(a | b))


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _task_action_sequence(task: dict[str, Any]) -> tuple[str, ...]:
    return tuple(
        str(t.get("action") or "")
        for t in (task.get("transitions") or [])
        if t.get("resolved") and t.get("action") not in {"press_back", ""}
    )


def _norm_value(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()


def _retyped_dropdown_value_issue(task: dict[str, Any]) -> str:
    """Catch a broken interaction grammar: select an option, then type it.

    Choosing an already-visible dropdown option and then immediately typing
    the same value into the next step is not a realistic mobile workflow; it
    usually means the planner spent horizon by converting a selection state
    into an unrelated text-entry state.
    """
    tid = task.get("id") or "?"
    resolved = [
        tr for tr in (task.get("transitions") or [])
        if tr.get("resolved") and tr.get("action") not in {"press_back", ""}
    ]
    for prev, cur in zip(resolved, resolved[1:]):
        if prev.get("action") != "dropdown" or cur.get("action") not in _INPUT_TYPES:
            continue
        selected = _norm_value(prev.get("match_content"))
        typed = _norm_value(cur.get("match_content"))
        if selected and typed and selected == typed:
            return (
                f"{tid}: dropdown selected {prev.get('match_content')!r} "
                f"then immediately typed the same value"
            )
        option_values = {
            _norm_value(opt)
            for opt in (prev.get("dropdown_options") or [])
            if _norm_value(opt)
        }
        if typed and typed in option_values:
            return (
                f"{tid}: dropdown option {cur.get('match_content')!r} "
                "was immediately typed instead of selected/confirmed"
            )
    return ""


def _task_page_text(page: dict[str, Any], *, static_only: bool = False) -> str:
    bits: list[str] = [
        str(page.get("id") or ""),
        str(page.get("semantic_id") or ""),
        str(page.get("name") or ""),
        str(page.get("page_name") or ""),
        str(page.get("role") or ""),
        str(page.get("_html_static_text" if static_only else "_html_text") or ""),
    ]
    transition_ids = _page_transition_element_ids(page) if static_only else set()
    for el in page.get("elements") or []:
        if isinstance(el, dict) and str(el.get("id") or "") not in transition_ids:
            bits.extend([
                str(el.get("id") or ""),
                str(el.get("label") or ""),
                str(el.get("type") or ""),
            ])
    for eid, meta in (page.get("layout") or {}).items():
        if isinstance(meta, dict) and str(eid) not in transition_ids:
            bits.extend([
                str(eid),
                str(meta.get("label") or ""),
                str(meta.get("text") or ""),
                str(meta.get("type") or ""),
            ])
    for eid, meta in (page.get("observations") or {}).items():
        if isinstance(meta, dict):
            bits.extend([
                str(eid),
                str(meta.get("label") or ""),
                str(meta.get("text") or ""),
                str(meta.get("type") or ""),
            ])
    return " ".join(bits).lower()


def _page_visible_text_records(page: dict[str, Any]) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    for el in page.get("elements") or []:
        if isinstance(el, dict):
            records.append((
                str(el.get("id") or ""),
                " ".join([
                    str(el.get("id") or ""),
                    str(el.get("label") or ""),
                    str(el.get("text") or ""),
                    str(el.get("type") or ""),
                ]),
            ))
    for eid, meta in (page.get("layout") or {}).items():
        if isinstance(meta, dict):
            records.append((
                str(eid),
                " ".join([
                    str(eid),
                    str(meta.get("label") or ""),
                    str(meta.get("text") or ""),
                    str(meta.get("type") or ""),
                ]),
            ))
    for eid, meta in (page.get("observations") or {}).items():
        if isinstance(meta, dict):
            records.append((
                str(eid),
                " ".join([
                    str(eid),
                    str(meta.get("label") or ""),
                    str(meta.get("text") or ""),
                    str(meta.get("type") or ""),
                ]),
            ))
    html_text = str(page.get("_html_static_text") or page.get("_html_text") or "")
    if html_text:
        records.append(("_html", html_text))
    return records


def _visible_meta_text_issue(src: str, page: dict[str, Any]) -> str:
    for eid, text in _page_visible_text_records(page):
        m = _MOBILE_META_TEXT_RE.search(text)
        if m:
            return (
                f"{src}:{eid or '?'} exposes simulator/planner wording "
                f"{m.group(1)!r} as app UI text"
            )
    return ""


def _transition_label(page: dict[str, Any], transition: dict[str, Any]) -> str:
    target_element = str(transition.get("target_element") or "")
    parts = [
        target_element,
        str(transition.get("target_element_label") or ""),
        str(transition.get("match_content") or ""),
    ]
    meta = (page.get("layout") or {}).get(target_element) or {}
    if isinstance(meta, dict):
        parts.extend([
            str(meta.get("label") or ""),
            str(meta.get("text") or ""),
            str(meta.get("type") or ""),
        ])
    return " ".join(p for p in parts if p).strip()


def _page_is_list_context(page: dict[str, Any]) -> bool:
    text = _task_page_text(page)
    if _LIST_CONTEXT_RE.search(text):
        return True
    row_like = 0
    for eid, label in _page_visible_text_records(page):
        if _ROW_CONTEXT_RE.search(f"{eid} {label}"):
            row_like += 1
    return row_like >= 3


def _scroll_find_transition_issue(
    src: str,
    page: dict[str, Any],
    transition: dict[str, Any],
) -> str:
    action = str(transition.get("action") or "tap").lower()
    semantic = str(transition.get("semantic_action") or "").lower()
    is_scroll_find = action == "scroll_find" or semantic == "scroll_find"
    is_scroll_phase = action == "swipe" and str(transition.get("target_page") or "") == src
    if not (is_scroll_find or is_scroll_phase):
        return ""

    label = _transition_label(page, transition)
    target_element = str(transition.get("target_element") or "")
    meta = (page.get("layout") or {}).get(target_element) or {}
    label_fields = [
        str(transition.get("target_element_label") or ""),
        str(transition.get("match_content") or ""),
    ]
    if isinstance(meta, dict):
        label_fields.extend([
            str(meta.get("label") or ""),
            str(meta.get("text") or ""),
        ])
    if any(_FAKE_SCROLL_LABEL_RE.search(field) for field in label_fields if field):
        return (
            f"{src}:{transition.get('target_element')} is an instruction row "
            f"{label!r}; scroll_find must reveal/tap a real list item"
        )
    if is_scroll_find and not str(transition.get("match_content") or "").strip():
        return (
            f"{src}:{transition.get('target_element')} is scroll_find without "
            "a concrete match_content; scroll_find must bind to the specific "
            "list item being found"
        )

    if not _page_is_list_context(page):
        return (
            f"{src}:{transition.get('target_element')} uses scroll/swipe "
            "outside a real list/feed/results context"
        )

    visible = _page_visible_layout_ids(page)
    interactive = _page_interactive_ids(page)
    if len(visible) < 4 or len(interactive) < 2:
        return (
            f"{src}:{transition.get('target_element')} uses scroll/swipe on "
            f"a sparse screen (visible={len(visible)}, interactive={len(interactive)})"
        )

    if is_scroll_phase:
        start = transition.get("swipe_start")
        end = transition.get("swipe_end")
        if not (
            isinstance(start, list) and isinstance(end, list)
            and len(start) == 2 and len(end) == 2
            and abs(int(end[1]) - int(start[1])) >= 120
        ):
            return (
                f"{src}:{transition.get('target_element')} has a zero/invalid "
                "scroll gesture; swipe must have non-zero start/end distance"
            )
    return ""


def _date_picker_transition_issue(
    src: str,
    page: dict[str, Any],
    transition: dict[str, Any],
) -> str:
    action = str(transition.get("action") or "tap").lower()
    if action not in {"tap", "dropdown"}:
        return ""
    page_text = _task_page_text(page)
    label = _transition_label(page, transition)
    if not _DATE_CONTEXT_RE.search(f"{page_text} {label}"):
        return ""
    label_norm = re.sub(r"\s+", " ", label).strip()
    target_id = str(transition.get("target_element") or "").lower()
    if action == "tap" and (
        _MONTH_YEAR_RE.match(label_norm)
        or any(tok in target_id for tok in ("month_header", "calendar_header", "year_header"))
    ):
        return (
            f"{src}:{transition.get('target_element')} taps calendar header "
            f"{label_norm!r}; date flows must choose month/year via picker "
            "controls if needed, then tap a day cell/apply control"
        )
    return ""


def _html_visible_text(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", raw or "")
    raw = re.sub(r"(?is)<br\s*/?>|</(p|div|li|tr|h[1-6]|section|article|button)>", "\n", raw)
    raw = re.sub(r"(?is)<[^>]+>", " ", raw)
    raw = raw.replace("&nbsp;", " ")
    raw = re.sub(r"[ \t\r\f\v]+", " ", raw)
    raw = re.sub(r"\n+", "\n", raw)
    return raw.strip()


class _StaticTextHTMLParser(HTMLParser):
    """Extract visible text while ignoring actionable controls/options.

    The state audit needs to read stable summaries and captions, not the
    label text inside the control the user is about to manipulate. A dropdown
    may legitimately show "Current: Normal" plus a selectable "High Priority"
    row, and a checkbox row may contain the word "Checked" as the target
    action label. Those labels are UI affordances, not committed page state.
    """

    _BLOCK_TAGS = {"p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "button", "br"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_names = {name.lower() for name, _ in attrs}
        if self._skip_depth or "data-action-id" in attr_names or "data-action-type" in attr_names:
            self._skip_depth += 1
            return
        if tag.lower() in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if self._skip_depth:
            self._skip_depth -= 1
            return
        if tag.lower() in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self._parts.append(data)

    def text(self) -> str:
        raw = " ".join(self._parts)
        raw = raw.replace("&nbsp;", " ")
        raw = re.sub(r"[ \t\r\f\v]+", " ", raw)
        raw = re.sub(r"\n+", "\n", raw)
        return raw.strip()


def _html_static_visible_text(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", raw or "")
    parser = _StaticTextHTMLParser()
    try:
        parser.feed(raw)
        return parser.text()
    except Exception:
        # Fall back to the full visible text if the generated markup is too
        # malformed for HTMLParser; other audits will still catch bad controls.
        return _html_visible_text(raw)


def _attach_html_text(ui: dict[str, Any], base_dir: Path | None) -> None:
    if base_dir is None:
        return
    for page in (ui.get("pages") or {}).values():
        if not isinstance(page, dict):
            continue
        rel = page.get("html")
        if not isinstance(rel, str) or not rel:
            continue
        html_path = base_dir / rel
        if not html_path.exists():
            continue
        try:
            raw = html_path.read_text(encoding="utf-8", errors="ignore")
            page["_html_text"] = _html_visible_text(raw)
            page["_html_static_text"] = _html_static_visible_text(raw)
        except OSError:
            continue


def _invalid_date_picker_input_issue(
    task: dict[str, Any],
    pages: dict[str, Any],
) -> str:
    """Reject calendar flows that turn date selection into text entry.

    A generated page can explicitly choose manual text entry by using an
    input source page as the primary control. But once the flow has entered
    a calendar/date-picker state, the next action should select a visible
    date or apply the picker, not type the same date into a synthetic text
    mode.
    """
    tid = task.get("id") or "?"
    path = [str(p) for p in (task.get("path") or [])]
    resolved = [
        tr for tr in (task.get("transitions") or [])
        if tr.get("resolved") and tr.get("action") not in {"press_back", ""}
    ]
    date_picker_tokens = (
        "calendar", "date picker", "date selection", "due date",
        "deadline", "month", "weekday",
    )
    date_field_tokens = (
        "date", "due", "deadline", "calendar", "schedule",
        "appointment", "delivery", "time",
    )
    manual_tokens = ("manual", "keyboard", "typed date", "text entry")
    def _has_date_field_token(text: str) -> bool:
        for tok in date_field_tokens:
            pat = r"\b" + re.escape(tok).replace(r"\ ", r"\s+") + r"\b"
            if re.search(pat, text):
                return True
        return False

    for idx, cur in enumerate(resolved):
        if cur.get("action") not in _INPUT_TYPES:
            continue
        from_pid = str(cur.get("from") or (path[idx] if idx < len(path) else ""))
        src_page = pages.get(from_pid) or {}
        src_text = _task_page_text(src_page)
        match_text = str(cur.get("match_content") or "").lower()
        action_id = str(cur.get("element") or cur.get("action_id") or "").lower()
        source_hint = " ".join([
            action_id,
            match_text,
        ])
        is_date_input = (
            _has_date_field_token(source_hint)
            or bool(re.search(r"\b(?:jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b", match_text))
            or bool(re.search(r"\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b", match_text))
        )
        is_picker = is_date_input and any(tok in src_text for tok in date_picker_tokens)
        is_explicit_manual = any(tok in src_text for tok in manual_tokens)
        if is_picker and not is_explicit_manual:
            return (
                f"{tid}: date/calendar picker state {from_pid!r} uses "
                "text input instead of selecting a visible date/apply control"
            )
    return ""


_STATE_ACTIONS = {"dropdown", "toggle", "checkbox"}
_FIELD_OR_STATE_ACTIONS = _INPUT_TYPES | {"dropdown", "toggle", "checkbox"}


def _state_action_commit_issue(task: dict[str, Any]) -> str:
    """Reject state controls that jump straight into the next form control.

    Real mobile flows usually apply a dropdown/toggle/checkbox in-place, show
    the changed value on the same screen family, and then require a separate
    Continue/Next/Apply/Review tap before the next field or state control.
    Without that tap, task overlays look like the option/check/toggle itself
    teleports the app into the next editor screen.
    """
    tid = task.get("id") or "?"
    resolved = [
        tr for tr in (task.get("transitions") or [])
        if tr.get("resolved") and tr.get("action") not in {"press_back", ""}
    ]
    for idx, (prev, cur) in enumerate(zip(resolved, resolved[1:])):
        prev_action = str(prev.get("action") or "").lower()
        cur_action = str(cur.get("action") or "").lower()
        if prev_action not in _STATE_ACTIONS:
            continue
        next_is_input_sequence = False
        if cur_action == "tap" and idx + 2 < len(resolved):
            nxt = resolved[idx + 2]
            next_is_input_sequence = (
                str(nxt.get("action") or "").lower() in _INPUT_TYPES
                and cur.get("from") == cur.get("to") == nxt.get("from")
                and cur.get("target_element") == nxt.get("target_element")
            )
        if (
            cur_action in _FIELD_OR_STATE_ACTIONS
            or next_is_input_sequence
        ) and prev.get("to") == cur.get("from"):
            next_action = "input" if next_is_input_sequence else cur_action
            return (
                f"{tid}: {prev_action} on {prev.get('from')}->{prev.get('to')} "
                f"is followed immediately by {next_action} on {cur.get('from')}; "
                "insert a separate tap CTA from the applied-state page before "
                "the next field/state control"
            )
    return ""


def _task_instruction_wording_issue(task: dict[str, Any]) -> str:
    """Reject QA-script phrasing that is not AndroidWorld-style.

    AndroidWorld tasks are concise user goals. The simulator terminal
    state proves success, so the instruction should not tell the agent to
    inspect its own proof screen with phrases like "confirm correctly
    displayed".
    """
    tid = task.get("id") or "?"
    desc = str(task.get("description") or "").lower()
    for phrase in _TASK_META_WORDING:
        if phrase in desc:
            return f"{tid}: instruction contains tester/meta wording {phrase!r}"
    return ""


def _typed_value_instruction_issue(task: dict[str, Any]) -> str:
    """Reject task paths that invent free text not requested by the goal.

    For AndroidWorld-style tasks the instruction must contain the concrete
    value the agent is expected to type. Otherwise a generated simulator can
    pad horizon with arbitrary text fields that are impossible to infer from
    the user goal.
    """
    tid = task.get("id") or "?"
    desc_norm = _norm_value(task.get("description"))
    if not desc_norm:
        return ""
    for tr in task.get("transitions") or []:
        if tr.get("action") not in _INPUT_TYPES:
            continue
        typed = _norm_value(tr.get("match_content"))
        if typed and typed not in desc_norm:
            return (
                f"{tid}: typed value {tr.get('match_content')!r} is not "
                "explicitly required by the task instruction"
            )
    return ""


_NEGATIVE_STATE_WORDS = {"disabled", "off", "inactive", "unchecked"}
_POSITIVE_STATE_WORDS = {
    "enabled", "active", "on", "checked", "included", "accepted",
    "selected",
}
_STATE_GENERIC_WORDS = {
    "status", "state", "setting", "settings", "value", "current", "ready",
    "configuration", "target", "updated", "update", "category", "option",
    "screen", "page",
}


def _state_word_windows(text: str, words: set[str]) -> dict[str, set[str]]:
    toks = re.findall(r"[a-z0-9_]+", text.lower())
    out: dict[str, set[str]] = {}
    for i, tok in enumerate(toks):
        if tok not in words:
            continue
        if tok == "off" and i > 0 and toks[i - 1] in {"sign", "signed", "logging", "log"}:
            continue
        ctx = {
            t for t in toks[max(0, i - 5): i + 1]
            if len(t) >= 3 and t not in words and t not in _STATE_GENERIC_WORDS
        }
        out.setdefault(tok, set()).update(ctx)
    return out


def _state_contradiction_issue(page_id: str, page: dict[str, Any]) -> str:
    """Detect stale old/new values displayed on the same page."""
    text = _task_page_text(page, static_only=True)
    if not text:
        return ""
    neg = _state_word_windows(text, _NEGATIVE_STATE_WORDS)
    pos = _state_word_windows(text, _POSITIVE_STATE_WORDS)
    for n_word, n_ctx in neg.items():
        for p_word, p_ctx in pos.items():
            overlap = sorted(n_ctx & p_ctx)
            if overlap:
                return (
                    f"{page_id}: contradictory state text for {overlap[:3]} "
                    f"({n_word} and {p_word})"
                )

    page_hint = " ".join([
        str(page_id),
        str(page.get("semantic_id") or ""),
        str(page.get("name") or page.get("page_name") or ""),
        str(page.get("role") or ""),
    ]).lower()
    multi_record_page = any(
        tok in page_hint
        for tok in (
            "list", "directory", "queue", "results", "search", "browse",
            "catalog", "feed", "table", "grid", "overview", "hub",
            "selection", "picker", "choose",
        )
    )
    if multi_record_page:
        return ""

    return ""


def _transition_semantic_issue(
    src: str,
    page: dict[str, Any],
    transition: dict[str, Any],
    pages: dict[str, Any],
) -> str:
    action = str(transition.get("action") or "tap").lower()
    dst = str(transition.get("target_page") or "")
    target_element = str(transition.get("target_element") or "").lower()
    dst_page = pages.get(dst) or {}
    dst_name = _norm_value(
        dst_page.get("page_name")
        or dst_page.get("name")
        or dst_page.get("semantic_id")
        or ""
    )
    src_name = _norm_value(
        page.get("page_name")
        or page.get("name")
        or page.get("semantic_id")
        or ""
    )
    if action == "tap" and target_element.startswith("advance_to_"):
        return (
            f"{src}->{dst}: synthetic bridge control {target_element!r} "
            "used instead of a real mobile control"
        )
    return ""


def _duplicate_hop_controls_issue(src: str, page: dict[str, Any]) -> str:
    # The input commit-button alias deliberately shares its hop with the
    # input's press_enter — a legitimate alias pair, not an ambiguity.
    alias_ids = _input_commit_alias_ids(page)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for tr in page.get("transitions") or []:
        action = str(tr.get("action") or "tap").lower()
        if action in _SYSTEM_TRANSITION_ACTIONS or not tr.get("target_page"):
            continue
        if str(tr.get("target_element") or "") in alias_ids:
            continue
        grouped.setdefault(str(tr.get("target_page")), []).append(tr)
    for dst, trs in grouped.items():
        if len(trs) <= 1:
            continue
        return (
            f"{src}->{dst}: multiple controls perform the same hop "
            f"{[(t.get('target_element'), t.get('action')) for t in trs]}"
        )
    return ""


def _terminal_text(task: dict[str, Any], pages: dict[str, Any]) -> str:
    path = task.get("path") or []
    terminal = path[-1] if path else ""
    page = pages.get(terminal) or {}
    return " ".join([
        str(terminal),
        str(page.get("semantic_id") or ""),
        str(page.get("page_name") or ""),
    ]).lower()


def _action_cost_for_transition(action: str) -> int:
    """Cost per rendered transition step.

    The pipeline expands compound actions into sub-steps:
    - input → 3 transitions: tap(1) + type(1) + submit(1) = 3 total
    - dropdown/scroll_find → 2 transitions: open(1) + select(1) = 2 total
    Each sub-step costs 1 so the sum matches the planner DFS edge cost.
    """
    return 1


def _action_cost_for_task(
    task: dict[str, Any],
    skip_from: frozenset[str] | set[str] = frozenset(),
) -> int:
    """Sum weighted action costs for resolved transitions.

    ``skip_from`` excludes transitions leaving launcher pages
    (phone_home/app_drawer): the strict cost contract budgets the IN-APP
    workflow only — the same convention as launcher.py's
    _validate_strict_difficulty and main.py's config preflight.
    """
    return sum(
        _action_cost_for_transition(tr.get("action", "tap"))
        for tr in (task.get("transitions") or [])
        if tr.get("resolved")
        and tr.get("action") != "press_back"
        and str(tr.get("from") or "") not in skip_from
    )


def _logical_page_id(page_id: str, page: dict[str, Any] | None = None) -> str:
    if not isinstance(page, dict):
        return page_id
    return str(
        page.get("semantic_id")
        or page.get("id")
        or page.get("page_semantic")
        or page.get("page_id")
        or page_id
    )


def _is_density_page(page_id: str, page: dict[str, Any] | None = None) -> bool:
    """Return true for pages that should count toward target-app density.

    Launcher wrapper pages and generated external-app distractors are part of
    the Android-like entry MDP, but they are not target application UI. Counting
    twenty one-action distractor app pages against avg_elements_per_page makes
    strict audit reject otherwise valid launcher-first simulator samples.
    """
    # Auto-minted leaf detail pages (card-wiring) are deterministic, simple
    # by design, and not LLM-authored; they must not drag the target-app
    # density average.
    if page and page.get("auto_detail"):
        return False
    logical_id = _logical_page_id(page_id, page)
    return (
        logical_id not in _LAUNCHER_PAGE_IDS
        and not logical_id.startswith("home_open_")
        and not any(logical_id.startswith(p) for p in _NON_TARGET_PREFIXES)
    )


def _edge_set(ui: dict[str, Any]) -> set[tuple[str, str]]:
    edges: set[tuple[str, str]] = set()
    pages = ui.get("pages") or {}
    for src, page in pages.items():
        for t in page.get("transitions") or []:
            dst = t.get("target_page")
            if dst:
                edges.add((src, dst))
            fallback = t.get("fallback_page")
            if fallback:
                edges.add((src, fallback))
    return edges


def _reachable_pages(ui: dict[str, Any]) -> set[str]:
    pages = ui.get("pages") or {}
    root = (ui.get("app") or {}).get("root_page") or ""
    if root not in pages:
        return set()
    adj: dict[str, set[str]] = {pid: set() for pid in pages}
    for src, dst in _edge_set(ui):
        if src in pages and dst in pages:
            adj[src].add(dst)
    seen = {root}
    q: deque[str] = deque([root])
    while q:
        cur = q.popleft()
        for nxt in adj.get(cur, set()):
            if nxt not in seen:
                seen.add(nxt)
                q.append(nxt)
    return seen


def _task_start_policy(ui: dict[str, Any]) -> str:
    app = ui.get("app") or {}
    policy = str(
        app.get("task_start_policy")
        or ui.get("task_start_policy")
        or ("root" if app.get("launcher") else "reachable")
    ).strip().lower()
    return policy if policy in {"root", "reachable"} else "reachable"


def _bbox_ok(bbox: Any) -> bool:
    if not isinstance(bbox, list) or len(bbox) != 4:
        return False
    try:
        x1, y1, x2, y2 = [int(v) for v in bbox]
    except (TypeError, ValueError):
        return False
    return x2 > x1 and y2 > y1


_DISPLAY_LAYOUT_TYPES = {"display", "chip", "rating", "badge"}
_SYSTEM_TRANSITION_ACTIONS = {
    "press_back", "press_home", "press_enter", "open_app",
}
_ASSISTIVE_SEARCH_TOKENS = (
    "search", "query", "filter", "sort", "find", "lookup",
)
_TRANSIENT_DROPDOWN_OPTION_TOKENS = (
    "opt_", "option_", "menu_opt", "menu_item", "dropdown_option",
)


def _page_visible_layout_ids(page: dict[str, Any]) -> set[str]:
    layout = page.get("layout") or {}
    ids = {
        str(eid)
        for eid, meta in layout.items()
        if str((meta or {}).get("type") or "normal") != "system"
    }
    ids.update(
        str(eid)
        for eid, meta in (page.get("observations") or {}).items()
        if isinstance(meta, dict)
    )
    return ids


def _page_actionable_layout_ids(page: dict[str, Any]) -> set[str]:
    layout = page.get("layout") or {}
    has_scroll_find = any(
        str((t or {}).get("action") or "").lower() in {"swipe", "scroll_find"}
        or str((t or {}).get("semantic_action") or "").lower() == "scroll_find"
        for t in page.get("transitions") or []
        if isinstance(t, dict)
    )
    has_dropdown = any(
        str((t or {}).get("action") or "").lower() == "dropdown"
        or str((t or {}).get("semantic_action") or "").lower() == "dropdown"
        for t in page.get("transitions") or []
        if isinstance(t, dict)
    )
    transition_ids = _page_non_system_transition_element_ids(page)
    out: set[str] = set()
    for eid, meta in layout.items():
        sid = str(eid)
        m = meta or {}
        typ = str(m.get("type") or "normal").lower()
        if typ == "system" or typ in _DISPLAY_LAYOUT_TYPES:
            continue
        label = str(m.get("label") or m.get("text") or "")
        searchable_hint = f"{sid} {label}".lower()
        # Stage-B can render a passive search/filter affordance beside the
        # real scroll_find/list-row control. The planner neutralizes that
        # duplicate to display, but some page HTML still exposes it as an
        # input. Treat that as inert evidence only when the page already has
        # the real scroll_find transition; otherwise a search input without a
        # transition remains a hard dead-control failure.
        if (
            sid not in transition_ids
            and has_scroll_find
            and any(tok in searchable_hint for tok in _ASSISTIVE_SEARCH_TOKENS)
        ):
            continue
        # Rendered dropdown menus may expose individual option rows in the
        # layout (for example opt_monthly) while the simulator transition is
        # intentionally attached to the dropdown control itself. A dropdown
        # action already models open+select, so transient option rows are not
        # separate required simulator transitions.
        if has_dropdown and any(tok in sid.lower() for tok in _TRANSIENT_DROPDOWN_OPTION_TOKENS):
            continue
        out.add(sid)
    return out


def _page_navigation_layout_ids(page: dict[str, Any]) -> set[str]:
    layout = page.get("layout") or {}
    nav_tokens = ("back", "home", "nav", "tab", "close", "done", "finish")
    out: set[str] = set()
    for eid, meta in layout.items():
        sid = str(eid).lower()
        label = str((meta or {}).get("label") or (meta or {}).get("text") or "").lower()
        if any(tok in sid or tok in label for tok in nav_tokens):
            out.add(str(eid))
    return out


def _page_transition_element_ids(page: dict[str, Any]) -> set[str]:
    # Commit-button aliases are alternative triggers for an input hop that
    # is already counted via its base element; excluding them keeps
    # coverage/density/symmetry measurements identical to the pre-alias
    # action space.
    return {
        str(t.get("target_element"))
        for t in page.get("transitions") or []
        if t.get("target_element") and (t.get("target_page") or t.get("fallback_page"))
    } - _input_commit_alias_ids(page)


def _page_non_system_transition_element_ids(page: dict[str, Any]) -> set[str]:
    return {
        str(t.get("target_element"))
        for t in page.get("transitions") or []
        if (
            t.get("target_element")
            and (t.get("target_page") or t.get("fallback_page"))
            and str(t.get("action") or "tap").lower()
            not in _SYSTEM_TRANSITION_ACTIONS
        )
    } - _input_commit_alias_ids(page)


def _page_interactive_ids(page: dict[str, Any]) -> set[str]:
    """Return controls that can change simulator state.

    Density averages intentionally exclude system controls such as Android
    Back, but the zero-action gate is stricter and more literal: a page with
    only a working back button is still navigable and should not be reported
    as completely dead.
    """
    return (
        _page_actionable_layout_ids(page)
        | _page_transition_element_ids(page)
        | _page_navigation_layout_ids(page)
    )


_ENTITY_TOKENS_RE = __import__("re").compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*")

_GENERIC_TOKENS = frozenset({
    "the", "a", "an", "to", "for", "of", "in", "on", "at", "by",
    "and", "or", "with", "from", "your", "my", "its",
    "after", "before", "then", "later", "while", "when", "where",
    "first", "second", "third", "last", "again",
    "page", "detail", "view", "form", "confirm", "success", "result",
    "home", "hub", "main", "app", "screen", "section", "tab",
    "settings", "list", "menu", "drawer", "back", "next", "done",
    "new", "edit", "add", "update", "updated", "updates", "delete",
    "remove", "save", "submit",
    "send", "check",
    "search", "filter", "sort", "browse", "find", "open", "navigate",
    "review", "inspect", "explore", "look", "up", "prepare", "execute",
    "enable", "disable", "toggle", "turn", "set", "select", "choose",
    # Cross-domain common nouns only. Single-category entity vocabulary
    # (stock/crypto/portfolio/product/cart/checkout/payment/market/trading…)
    # was removed: a stop-word list curated to one domain is itself
    # category-specific. These remaining words are generic across app types.
    "item", "account", "order",
    "notification", "alert", "message", "chat", "email",
    "refine",
})


def _extract_named_entities(text: str) -> set[str]:
    """Extract likely named entities (proper nouns, tickers) from text.

    Looks for capitalized words and known ticker-like patterns.
    """
    import re
    entities: set[str] = set()
    for word in re.findall(r"\b[A-Z][a-zA-Z]{2,}\b", text):
        if word.lower() not in _GENERIC_TOKENS:
            entities.add(word.lower())
    for word in re.findall(r"\b[A-Z]{2,5}\b", text):
        if word.lower() not in _GENERIC_TOKENS and len(word) >= 3:
            entities.add(word.lower())
    return entities


def _check_task_entity_consistency(
    task: dict[str, Any],
    pages: dict[str, Any],
) -> str:
    """Check if entities in task description match entities in path pages.

    Returns an issue string if mismatch found, empty string if ok.
    """
    desc = task.get("description") or ""
    path = task.get("path") or []
    tid = task.get("id") or "?"
    if not desc or len(path) < 2:
        return ""

    desc_entities = _extract_named_entities(desc)
    if not desc_entities:
        return ""

    path_text_parts: list[str] = []
    for pid in path:
        page = pages.get(pid, {})
        path_text_parts.append(page.get("page_name") or "")
        path_text_parts.append(pid.replace("_", " "))
        for tr in page.get("transitions") or []:
            path_text_parts.append(tr.get("target_element_label") or "")
            path_text_parts.append(str(tr.get("match_content") or ""))
    path_text = " ".join(path_text_parts)
    path_entities = _extract_named_entities(path_text)
    path_text_lower = path_text.lower()

    unmatched = []
    for ent in desc_entities:
        if ent in path_entities:
            continue
        if ent in path_text_lower:
            continue
        unmatched.append(ent)

    if unmatched and len(unmatched) >= len(desc_entities) * 0.5:
        return (
            f"{tid}: desc mentions {unmatched} "
            f"but path pages contain {sorted(path_entities)[:5]}"
        )
    return ""


def audit_config_task_entities(config_path: str | Path) -> list[str]:
    """Pre-render task/entity audit for planner YAML.

    The strict simulator audit runs on rendered ``ui_structure.json``. This
    cheaper check catches task description/path entity mismatches before page
    HTML and screenshots are generated.
    """
    import yaml

    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    pages = cfg.get("pages") or {}
    issues: list[str] = []
    for task in cfg.get("tasks") or []:
        desc = task.get("description") or ""
        path = task.get("path") or []
        tid = task.get("id") or "?"
        desc_entities = _extract_named_entities(desc)
        if not desc_entities or len(path) < 2:
            continue

        path_text_parts: list[str] = []
        for i, pid in enumerate(path):
            page = pages.get(pid, {}) or {}
            path_text_parts.append(str(page.get("name") or ""))
            path_text_parts.append(str(page.get("role") or ""))
            path_text_parts.append(str(pid).replace("_", " "))
            next_pid = path[i + 1] if i + 1 < len(path) else None
            for el in page.get("elements") or []:
                tgt = el.get("target") or el.get("toggle_off_target")
                if next_pid is not None and tgt != next_pid:
                    continue
                path_text_parts.append(str(el.get("label") or ""))
                path_text_parts.append(str(el.get("match") or ""))
        path_text = " ".join(path_text_parts)
        path_entities = _extract_named_entities(path_text)
        path_text_lower = path_text.lower()
        unmatched = [
            ent for ent in desc_entities
            if ent not in path_entities and ent not in path_text_lower
        ]
        if unmatched and len(unmatched) >= len(desc_entities) * 0.5:
            issues.append(
                f"{tid}: desc mentions {unmatched} "
                f"but config path contains {sorted(path_entities)[:5]}"
            )
    return issues


def audit_config_task_entities_path(path: str | Path) -> list[str]:
    return audit_config_task_entities(Path(path))


def measured_difficulty_from_ui(ui: dict[str, Any]) -> dict[str, int]:
    """Infer the three canonical difficulty axes from final ui_structure.

    This is intentionally based on the rendered action space, not planner YAML.
    Launcher pages are excluded from density because they are wrapper chrome,
    while task paths keep their launcher prefix and therefore remain part of
    the measured horizon.
    """
    pages = ui.get("pages") or {}
    tasks = ui.get("tasks") or []
    density_pages = {
        pid: page
        for pid, page in pages.items()
        if _is_density_page(pid, page)
    } or pages
    counts = [
        len(_page_visible_layout_ids(page))
        for page in density_pages.values()
    ]
    path_lens = [len(t.get("path") or []) for t in tasks] or [0]
    avg_elements = int(round(sum(counts) / len(counts))) if counts else 0
    return repair_difficulty_dict({
        "avg_elements_per_page": avg_elements or 3,
        "task_count": len(tasks),
        "max_task_path": max(path_lens),
    })


def _difficulty_alignment_score(
    measured: dict[str, Any],
    target: dict[str, Any],
) -> float:
    """Return a smooth 0..1 score for preserving requested difficulty."""
    scores: list[float] = []
    for key in ("avg_elements_per_page", "task_count", "max_task_path"):
        try:
            m = float(measured.get(key, 0))
            t = float(target.get(key, 0))
        except (TypeError, ValueError):
            scores.append(0.0)
            continue
        denom = max(1.0, abs(t))
        scores.append(_clamp01(1.0 - abs(m - t) / denom))
    return sum(scores) / len(scores) if scores else 0.0


def audit_ui_structure(
    ui: dict[str, Any],
    *,
    expected_difficulty: dict[str, Any] | None = None,
    launcher: str = "none",
    strict_horizon_floor: bool = True,
    min_tappable_coverage: float = 0.5,
) -> dict[str, Any]:
    """Return a JSON-serializable audit report.

    ``report["ok"]`` is false when an environment should not be admitted to
    GRPO. Difficulty is checked against ``expected_difficulty`` when supplied,
    otherwise the app's embedded difficulty block is used.
    """
    pages: dict[str, Any] = ui.get("pages") or {}
    tasks: list[dict[str, Any]] = ui.get("tasks") or []
    app = ui.get("app") or {}
    embedded_diff = app.get("difficulty") or ui.get("difficulty") or {}
    diff = repair_difficulty_dict(expected_difficulty or embedded_diff)
    issues: list[str] = []

    root = app.get("root_page") or ""
    start_policy = _task_start_policy(ui)
    if not pages:
        issues.append("no pages")
    elif root not in pages:
        issues.append(f"root_page {root!r} missing from pages")

    reachable = _reachable_pages(ui)
    task_path_pages: set[str] = set()
    task_edges_for_audit: set[tuple[str, str]] = set()
    for task in tasks:
        path = task.get("path") or []
        if not isinstance(path, list):
            continue
        task_path_pages.update(str(pid) for pid in path if isinstance(pid, str))
        task_edges_for_audit.update(
            (src, dst)
            for src, dst in zip(path, path[1:])
            if isinstance(src, str) and isinstance(dst, str)
        )
    unreachable = sorted((task_path_pages & set(pages)) - reachable)
    if unreachable:
        issues.append(f"task path pages unreachable from root: {unreachable[:8]}")

    edges = _edge_set(ui)
    invalid_transitions: list[str] = []
    dead_bboxes: list[str] = []
    layout_without_transition: list[str] = []
    transition_without_layout: list[str] = []
    action_counts: dict[str, int] = {}
    generic_dropdowns: list[str] = []
    for src, page in pages.items():
        meta_text_issue = _visible_meta_text_issue(src, page)
        if meta_text_issue:
            issues.append(f"invalid mobile app text: {meta_text_issue}")
        contradiction = _state_contradiction_issue(src, page)
        if contradiction:
            issues.append(f"contradictory page state: {contradiction}")
        duplicate_hop = _duplicate_hop_controls_issue(src, page)
        if duplicate_hop:
            issues.append(f"ambiguous mobile action graph: {duplicate_hop}")
        layout_ids = _page_actionable_layout_ids(page)
        transition_ids = _page_transition_element_ids(page)
        non_system_transition_ids = _page_non_system_transition_element_ids(page)
        for eid in sorted(layout_ids - transition_ids):
            layout_without_transition.append(f"{src}:{eid}")
        for eid in sorted(non_system_transition_ids - layout_ids):
            transition_without_layout.append(f"{src}:{eid}")
        for t in page.get("transitions") or []:
            action = str(t.get("action") or "tap")
            action_counts[action] = action_counts.get(action, 0) + 1
            semantic_issue = _transition_semantic_issue(src, page, t, pages)
            if semantic_issue:
                issues.append(f"invalid mobile transition semantics: {semantic_issue}")
            scroll_issue = _scroll_find_transition_issue(src, page, t)
            if scroll_issue:
                issues.append(f"invalid mobile scroll semantics: {scroll_issue}")
            target_page = t.get("target_page")
            if (
                action in {"dropdown", "toggle", "checkbox"}
                and isinstance(target_page, str)
                and target_page in pages
                and (src, target_page) in task_edges_for_audit
            ):
                same_screen_issue = _same_screen_state_issue(
                    page, pages.get(target_page) or {}, t
                )
                if same_screen_issue:
                    issues.append(
                        f"{action} transition changes screen context instead of "
                        f"in-place state: {src}->{target_page} "
                        f"({same_screen_issue})"
                    )
            if (
                (
                    action == "scroll_find"
                    or str(t.get("semantic_action") or "").lower() == "scroll_find"
                )
                and isinstance(target_page, str)
                and target_page != src
                and (src, target_page) in task_edges_for_audit
            ):
                issues.append(
                    f"scroll_find transition navigates directly: {src}->{target_page}; "
                    "scroll_find must reveal an item before a separate tap opens it"
                )
            for key in ("target_page", "fallback_page"):
                dst = t.get(key)
                if dst and dst not in pages:
                    invalid_transitions.append(f"{src}->{dst}")
            if not _bbox_ok(t.get("icon_bbox")):
                dead_bboxes.append(f"{src}:{t.get('target_element')}")
            if action == "dropdown":
                match = t.get("match_content")
                options = t.get("dropdown_options")
                if _is_generic_option(match):
                    generic_dropdowns.append(
                        f"{src}:{t.get('target_element')} match={match!r}"
                    )
                if not isinstance(options, list) or not options:
                    generic_dropdowns.append(
                        f"{src}:{t.get('target_element')} missing options"
                    )
                elif any(_is_generic_option(opt) for opt in options):
                    generic_dropdowns.append(
                        f"{src}:{t.get('target_element')} options={options!r}"
                    )
    if invalid_transitions:
        issues.append(f"transitions target missing pages: {invalid_transitions[:8]}")
    if dead_bboxes:
        issues.append(f"transitions with empty/invalid bbox: {dead_bboxes[:8]}")
    if generic_dropdowns:
        issues.append(
            "dropdowns with generic/missing semantic options: "
            f"{generic_dropdowns[:8]}"
        )
    if layout_without_transition:
        issues.append(
            "visible actionable layout elements without simulator transition: "
            f"{layout_without_transition[:8]}"
        )
    if transition_without_layout:
        for twl in transition_without_layout[:5]:
            print(f"[audit][warn] transition without layout bbox (non-blocking): {twl}")

    # Per-page tappable coverage: ratio of elements with transitions
    # to total layout elements. Low ratio means many dead controls.
    low_coverage_pages: list[str] = []
    page_coverages: dict[str, float] = {}
    total_density_layout = 0
    total_density_transitions = 0
    for src, page in pages.items():
        if not _is_density_page(src, page):
            continue
        layout_count = len(_page_actionable_layout_ids(page))
        transition_count = len(_page_transition_element_ids(page))
        total_density_layout += layout_count
        total_density_transitions += transition_count
        if layout_count == 0:
            continue
        ratio = transition_count / layout_count
        page_coverages[src] = round(ratio, 2)
        if ratio < min_tappable_coverage:
            low_coverage_pages.append(
                f"{src} ({transition_count}/{layout_count}={ratio:.0%})"
            )
    if low_coverage_pages:
        issues.append(
            f"pages with low tappable coverage (<{min_tappable_coverage:.0%}): "
            f"{low_coverage_pages[:8]}"
        )

    task_count_target = int(diff["task_count"])
    if len(tasks) != task_count_target:
        issues.append(f"task_count {len(tasks)} != target {task_count_target}")

    max_task_path = int(diff["max_task_path"])
    path_lengths: list[int] = []
    task_action_costs: list[int] = []
    terminal_pairs: set[tuple[str, str]] = set()
    cost_mismatch_tasks: list[str] = []
    unresolved_tasks: list[str] = []
    interaction_grammar_tasks: list[str] = []
    _launcher_pids = {
        pid for pid, pg in pages.items()
        if _logical_page_id(pid, pg) in _LAUNCHER_PAGE_IDS
    }
    for task in tasks:
        tid = task.get("id") or "?"
        path = list(task.get("path") or [])
        path_lengths.append(len(path))
        ac = _action_cost_for_task(task, skip_from=_launcher_pids)
        task_action_costs.append(ac)
        if len(path) < 2:
            issues.append(f"task {tid!r} path too short")
            continue
        if start_policy == "root" and path[0] != root:
            issues.append(f"task {tid!r} starts at {path[0]!r}, not root {root!r}")
        elif start_policy == "reachable" and path[0] not in reachable:
            issues.append(
                f"task {tid!r} starts at unreachable page {path[0]!r} "
                f"from root {root!r}"
            )
        if any(pid not in pages for pid in path):
            issues.append(f"task {tid!r} references missing page")
        hops = [(src, dst) for src, dst in zip(path, path[1:])]
        repeated_hops = sorted({h for h in hops if hops.count(h) > 1})
        if repeated_hops:
            issues.append(f"task {tid!r} repeats hop(s) {repeated_hops[:3]}")
        if ac != max_task_path:
            cost_mismatch_tasks.append(f"{tid}(cost={ac},target={max_task_path})")
        for src, dst in zip(path, path[1:]):
            if (src, dst) not in edges:
                issues.append(f"task {tid!r} disconnected hop {src}->{dst}")
                break
        pair = (path[-2], path[-1])
        if pair in terminal_pairs:
            issues.append(f"task {tid!r} duplicates terminal hop {pair[0]}->{pair[1]}")
        terminal_pairs.add(pair)

        # Unresolved transitions (action=None)
        for tr in task.get("transitions") or []:
            if not tr.get("resolved") or tr.get("action") is None:
                unresolved_tasks.append(tid)
                break
        grammar_issue = _retyped_dropdown_value_issue(task)
        if grammar_issue:
            interaction_grammar_tasks.append(grammar_issue)
        date_issue = _invalid_date_picker_input_issue(task, pages)
        if date_issue:
            interaction_grammar_tasks.append(date_issue)
        commit_issue = _state_action_commit_issue(task)
        if commit_issue:
            interaction_grammar_tasks.append(commit_issue)
        wording_issue = _task_instruction_wording_issue(task)
        if wording_issue:
            interaction_grammar_tasks.append(wording_issue)
        typed_value_issue = _typed_value_instruction_issue(task)
        if typed_value_issue:
            interaction_grammar_tasks.append(typed_value_issue)

    if cost_mismatch_tasks:
        issues.append(
            f"action cost mismatch; expected exactly {max_task_path}: "
            f"{cost_mismatch_tasks[:5]}"
        )
    if unresolved_tasks:
        issues.append(
            f"tasks with unresolved transitions (action=None): "
            f"{unresolved_tasks[:5]}"
        )
    if interaction_grammar_tasks:
        issues.append(
            "invalid mobile interaction grammar: "
            f"{interaction_grammar_tasks[:5]}"
        )
    # --- Action diversity: reject only environments where every task is tap-only.
    env_action_types: set[str] = set()
    all_tap_tasks: list[str] = []
    task_action_profiles: list[tuple[str, ...]] = []
    task_non_tap_counts: dict[str, int] = {}
    task_token_sets: list[set[str]] = []
    generic_goal_tasks: list[str] = []
    press_back_tasks: list[str] = []
    weak_terminal_tasks: list[str] = []
    for task in tasks:
        tid = task.get("id") or "?"
        task_actions: set[str] = set()
        transitions = task.get("transitions") or []
        for t in transitions:
            if t.get("resolved") and t.get("action") != "press_back":
                action = t.get("action", "tap")
                env_action_types.add(action)
                task_actions.add(action)
            if t.get("resolved") and t.get("action") == "press_back":
                press_back_tasks.append(tid)
        if task_actions == {"tap"}:
            all_tap_tasks.append(tid)
        profile = _task_action_sequence(task)
        if profile:
            task_action_profiles.append(profile)
            task_non_tap_counts[tid] = len([a for a in profile if a != "tap"])
        desc_tokens = _tokens(task.get("description"))
        task_token_sets.append(desc_tokens)
        if desc_tokens and len(desc_tokens - _FILLER_TASK_WORDS) < 3:
            generic_goal_tasks.append(tid)
        term_tokens = _tokens(_terminal_text(task, pages))
        if term_tokens and term_tokens.isdisjoint(_TERMINAL_STATE_WORDS):
            weak_terminal_tasks.append(tid)
    if all_tap_tasks and len(all_tap_tasks) == len(tasks):
        issues.append(
            f"all tasks are tap-only (no input/toggle/dropdown/scroll): "
            f"{all_tap_tasks[:5]}"
        )
    if task_non_tap_counts:
        no_non_tap = [
            tid for tid, n in task_non_tap_counts.items()
            if n == 0
        ]
        if len(no_non_tap) > max(1, len(tasks) // 2):
            issues.append(
                f"too many tasks lack non-tap interactions: {no_non_tap[:5]}"
            )
    if len(task_action_profiles) > 1 and len(set(task_action_profiles)) == 1:
        issues.append(
            "task diversity weak: every task has the same action sequence "
            f"{list(task_action_profiles[0])}"
        )
    if len(task_token_sets) > 1:
        overlaps = [
            _jaccard(task_token_sets[i], task_token_sets[j])
            for i in range(len(task_token_sets))
            for j in range(i + 1, len(task_token_sets))
        ]
        high = [x for x in overlaps if x >= 0.72]
        if overlaps and len(high) == len(overlaps):
            issues.append(
                "task diversity weak: task descriptions are near-duplicates "
                f"(min pairwise Jaccard={min(overlaps):.2f})"
            )
    if generic_goal_tasks:
        issues.append(
            f"generic navigation-like task descriptions: {generic_goal_tasks[:5]}"
        )
    if press_back_tasks:
        issues.append(
            f"task paths use press_back recovery/filler actions: "
            f"{sorted(set(press_back_tasks))[:5]}"
        )
    if weak_terminal_tasks and len(weak_terminal_tasks) == len(tasks):
        issues.append(
            "task reality weak: all tasks terminate on pages without clear "
            f"result/review/confirmation state: {weak_terminal_tasks[:5]}"
        )

    density_pages = {
        pid: page
        for pid, page in pages.items()
        if _is_density_page(pid, page)
    } or pages

    def _authored_visible_ids(page: dict[str, Any]) -> set[str]:
        # Exclude auto-wired card actions (those whose transition targets a
        # minted leaf detail page) from the density count: they are a uniform
        # navigability layer added on top of the LLM-authored layout, not part
        # of the per-page `avg_elements_per_page` difficulty contract.
        wired = {
            str(t.get("target_element"))
            for t in (page.get("transitions") or [])
            if isinstance(t, dict) and t.get("target_element")
            and (pages.get(t.get("target_page")) or {}).get("auto_detail")
        }
        return _page_visible_layout_ids(page) - wired

    visible_counts = [
        len(_authored_visible_ids(page))
        for page in density_pages.values()
    ]
    measured_avg = (
        sum(visible_counts) / len(visible_counts)
        if visible_counts else 0.0
    )
    target_avg = int(diff["avg_elements_per_page"])
    density_bin = int(measured_avg + 0.5)
    if visible_counts and density_bin != target_avg:
        issues.append(
            f"avg visible elements/page {measured_avg:.2f} outside "
            f"integer target bin {target_avg} for "
            f"avg_elements_per_page={target_avg}"
        )

    if launcher != "none" and start_policy == "root":
        launcher_meta = app.get("launcher") if isinstance(app.get("launcher"), dict) else {}
        # app.launcher.app_root_page is resolved to a pid in the final
        # ui_structure. It is the app's REAL first page, reachable by ANY valid
        # launcher route: (a) tap the target icon on phone_home -> app_root,
        # (b) open_app by the target app's name -> app_root, (c) swipe up ->
        # app_drawer -> tap the app -> app_root (drawer only). Validate on the
        # RESOLVED pid path: the first NON-launcher page must be the app root.
        # _launcher_pids holds phone_home/app_drawer pids, so any route's chrome
        # prefix is tolerated; tapping a non-target icon lands on an ext_app_*
        # stub (NOT app_root), so it is not credited.
        app_root_pid = str(launcher_meta.get("app_root_page") or "")
        bad = []
        for t in tasks:
            path = list(t.get("path") or [])
            if not path:
                bad.append(t.get("id") or "?")
                continue
            if _logical_page_id(path[0], pages.get(path[0])) != "phone_home":
                bad.append(t.get("id") or "?")
                continue
            i = 0
            while i < len(path) and path[i] in _launcher_pids:
                i += 1
            first_in_app = path[i] if i < len(path) else ""
            if app_root_pid:
                ok = first_in_app == app_root_pid
            else:
                ok = bool(first_in_app) and not first_in_app.startswith(_NON_TARGET_PREFIXES)
            if not ok:
                bad.append(t.get("id") or "?")
        if bad:
            issues.append(
                f"tasks do not reach app root {app_root_pid!r} via a valid "
                f"launcher route: {bad[:8]}"
            )

    dead_element_count = len(layout_without_transition)
    overall_coverage = (
        total_density_transitions / total_density_layout
        if total_density_layout > 0
        else 1.0
    )

    # --- Orphan interactive controls ---
    orphan_count = (ui.get("env_metadata") or {}).get(
        "orphan_interactive_controls", 0
    )
    if orphan_count > 0:
        issues.append(
            f"orphan interactive controls: {orphan_count} unwired "
            f"button/link visible but not clickable"
        )

    # --- Sparse page check ---
    terminal_page_ids = {
        str((task.get("path") or [""])[-1])
        for task in tasks
        if isinstance(task.get("path"), list) and task.get("path")
    }
    zero_action_pages: list[str] = []
    sparse_pages: list[str] = []
    for pid, page in pages.items():
        if not _is_density_page(pid, page):
            continue
        if pid not in task_path_pages:
            continue
        n_interactive = len(_page_interactive_ids(page))
        if n_interactive == 0:
            zero_action_pages.append(pid)
        if n_interactive <= 1 and pid not in terminal_page_ids:
            sparse_pages.append(f"{pid}({n_interactive})")
    if zero_action_pages:
        issues.append(
            "target-app page(s) with no actionable elements: "
            f"{zero_action_pages[:8]}"
        )
    # A multi-step mobile workflow naturally contains some transient states
    # with one meaningful action: review, processing, receipt, confirmation.
    # Treat sparse pages as a systemic quality failure only when they dominate
    # the target app, while zero-action target pages remain a hard failure.
    if len(sparse_pages) > max(3, len(density_pages) // 3):
        issues.append(
            f"too many sparse pages (<=1 actionable element): "
            f"{sparse_pages[:8]}"
        )

    measured_difficulty = measured_difficulty_from_ui(ui)
    unique_actions = {
        action for action in action_counts
        if action not in _SYSTEM_TRANSITION_ACTIONS and action
    }
    task_non_tap_fraction = (
        sum(1 for n in task_non_tap_counts.values() if n > 0)
        / max(1, len(tasks))
    )
    terminal_reality = (
        1.0 - (len(set(weak_terminal_tasks)) / max(1, len(tasks)))
        if tasks else 0.0
    )
    sparse_penalty = len(sparse_pages) / max(1, len(density_pages))
    quality_components = {
        "hard_gate": 1.0 if not issues else _clamp01(1.0 - len(issues) / 12.0),
        "root_reachability": _clamp01(len(reachable) / max(1, len(pages))),
        "tappable_coverage": _clamp01(overall_coverage),
        "difficulty_alignment": _difficulty_alignment_score(
            measured_difficulty, diff
        ),
        "action_diversity": _clamp01(len(unique_actions) / 6.0),
        "non_tap_task_fraction": _clamp01(task_non_tap_fraction),
        "terminal_reality": _clamp01(terminal_reality),
        "density_health": _clamp01(1.0 - sparse_penalty),
        "dead_control_health": _clamp01(
            1.0 - dead_element_count / max(1, total_density_layout)
        ),
    }
    quality_weights = {
        "hard_gate": 0.24,
        "root_reachability": 0.12,
        "tappable_coverage": 0.14,
        "difficulty_alignment": 0.16,
        "action_diversity": 0.10,
        "non_tap_task_fraction": 0.08,
        "terminal_reality": 0.08,
        "density_health": 0.04,
        "dead_control_health": 0.04,
    }
    quality_score = sum(
        quality_components[k] * quality_weights[k]
        for k in quality_weights
    )

    return {
        "ok": not issues,
        "issues": issues,
        "root_page": root,
        "task_start_policy": start_policy,
        "n_pages": len(pages),
        "n_reachable_pages": len(reachable),
        "n_tasks": len(tasks),
        "difficulty": diff,
        "measured_difficulty": measured_difficulty,
        "quality_score": round(quality_score, 4),
        "quality_components": {
            k: round(v, 4) for k, v in quality_components.items()
        },
        "avg_visible_elements_per_page": round(measured_avg, 2),
        "visible_elements_per_page": visible_counts,
        "path_lengths": path_lengths,
        "task_action_costs": task_action_costs,
        "action_counts": action_counts,
        "task_action_profiles": [list(p) for p in task_action_profiles],
        "task_non_tap_counts": task_non_tap_counts,
        "dead_element_count": dead_element_count,
        "tappable_coverage": round(overall_coverage, 3),
        "page_tappable_coverages": page_coverages,
    }


def audit_ui_structure_path(
    path: str | Path,
    *,
    expected_difficulty: dict[str, Any] | None = None,
    launcher: str = "none",
    strict_horizon_floor: bool = True,
    min_tappable_coverage: float = 0.5,
) -> dict[str, Any]:
    ui_path = Path(path)
    ui = json.loads(ui_path.read_text(encoding="utf-8"))
    _attach_html_text(ui, ui_path.parent)
    report = audit_ui_structure(
        ui,
        expected_difficulty=expected_difficulty,
        launcher=launcher,
        strict_horizon_floor=strict_horizon_floor,
        min_tappable_coverage=min_tappable_coverage,
    )
    report["path"] = str(ui_path)
    return report
