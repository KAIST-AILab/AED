"""Environment for AppGen-generated apps.

Uses raw pixel coordinates (no normalization).

Supported action space (AMEX-compatible):
  - tap(start_box='<|box_start|>(x,y)<|box_end|>')
  - long_press(start_box='<|box_start|>(x,y)<|box_end|>')
  - type(text='...')
  - swipe(start_box='<|box_start|>(x1,y1)<|box_end|>',
          end_box='<|box_start|>(x2,y2)<|box_end|>')
  - press_back()
  - press_home()
  - open_app(app_name='...')
  - press_enter()
  - complete

Every action is expected to be prefixed with an "Explain:" field, e.g.
  Explain: open shopping cart\tAction: tap(start_box='<|box_start|>(540,1200)<|box_end|>')

The navigation graph is built from ui_structure.json transitions, where each
transition carries an ``action`` verb. Tap actions only fire on elements
whose verb is "tap"; swipe-triggered navigation only fires on elements
whose verb is "swipe"; and so on. This matches the way the generator
emits `data-action-type` attributes.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import networkx as nx

from .history_format import element_label, step_fragment
from .launcher import (
    external_mountable_page_ids,
    namespace_external_page_state,
    neutralize_unmounted_external_transitions,
    resolve_launcher_output_dir,
    rewrite_external_transitions,
)


_DEFAULT_PROMPT_PROFILE = "sft_exact"
_ANDROIDWORLD_LEGACY_PROMPT_PROFILE = "androidworld_legacy"
_SUPPORTED_PROMPT_PROFILES = frozenset({
    _DEFAULT_PROMPT_PROFILE,
    _ANDROIDWORLD_LEGACY_PROMPT_PROFILE,
})
_LEGACY_HISTORY_LENGTH = 10


def normalize_prompt_profile(value: str | None = None) -> str:
    """Return the explicit AppGen rollout prompt profile."""
    profile = (
        value
        if value is not None
        else os.environ.get("APPGEN_PROMPT_PROFILE", _DEFAULT_PROMPT_PROFILE)
    )
    profile = str(profile or _DEFAULT_PROMPT_PROFILE).strip().lower()
    if profile not in _SUPPORTED_PROMPT_PROFILES:
        raise ValueError(
            "APPGEN_PROMPT_PROFILE must be one of "
            f"{sorted(_SUPPORTED_PROMPT_PROFILES)}, got {profile!r}"
        )
    return profile


def normalized_coord_denominator(
    raw_value: str | int | None = None,
    *,
    prompt_profile: str | None = None,
) -> int:
    """Resolve the denominator used to execute normalized coordinates."""
    profile = normalize_prompt_profile(prompt_profile)
    if raw_value is None:
        raw_value = os.environ.get("APPGEN_COORD_DENOMINATOR")
    if raw_value is None or str(raw_value).strip() == "":
        return 999 if profile == _ANDROIDWORLD_LEGACY_PROMPT_PROFILE else 1000
    text = str(raw_value).strip()
    if not re.fullmatch(r"[1-9]\d*", text):
        raise ValueError(
            "APPGEN_COORD_DENOMINATOR must be a finite positive integer, "
            f"got {raw_value!r}"
        )
    return int(text)


def _extract_legacy_thought(response: str) -> str:
    match = re.search(
        r"<think>\s*(.+?)\s*</think>",
        response,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if not match:
        match = re.search(
            r"Thought:\s*(.+?)(?=\nAction:|$)",
            response,
            flags=re.DOTALL | re.IGNORECASE,
        )
    return re.sub(r"\s+", " ", match.group(1)).strip() if match else ""


def _legacy_action_repr(action: dict[str, Any]) -> str:
    """Reproduce AndroidWorld ``str(JSONAction)`` for prompt history."""
    action_type = action.get("type")
    if action_type == "tap":
        fields = f"action_type='click', x={action.get('x')}, y={action.get('y')}"
    elif action_type == "long_press":
        fields = (
            "action_type='long_press', "
            f"x={action.get('x')}, y={action.get('y')}"
        )
    elif action_type == "type":
        fields = f"action_type='input_text', text={action.get('content', '')!r}"
    elif action_type == "swipe":
        dx = int(action.get("x2", 0)) - int(action.get("x1", 0))
        dy = int(action.get("y2", 0)) - int(action.get("y1", 0))
        if abs(dy) > abs(dx):
            direction = "down" if dy < 0 else "up"
        else:
            direction = "right" if dx < 0 else "left"
        fields = f"action_type='scroll', direction={direction!r}"
    elif action_type == "scroll":
        fields = (
            "action_type='scroll', "
            f"direction={str(action.get('direction', '')).lower()!r}"
        )
    elif action_type == "press_back":
        fields = "action_type='navigate_back'"
    elif action_type == "press_home":
        fields = "action_type='navigate_home'"
    elif action_type == "press_enter":
        fields = "action_type='keyboard_enter'"
    elif action_type == "open_app":
        fields = (
            "action_type='open_app', "
            f"app_name={action.get('app_name', '')!r}"
        )
    elif action_type == "complete":
        fields = "action_type='status', goal_status='complete'"
    elif action_type == "wait":
        fields = "action_type='wait'"
    else:
        fields = "action_type='wait'"
    return f"JSONAction({fields})"


def legacy_user_instruction(
    task_description: str,
    history: list[dict[str, Any]],
    history_length: int = _LEGACY_HISTORY_LENGTH,
) -> str:
    """Build the exact text used by the recorded AndroidWorld legacy policy."""
    try:
        history_length = int(history_length)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "POLICY_HISTORY_LENGTH must be a non-negative integer"
        ) from exc
    if history_length < 0:
        raise ValueError("POLICY_HISTORY_LENGTH must be a non-negative integer")

    recent = history[-history_length:] if history_length else []
    parts = []
    for index, entry in enumerate(recent):
        thought = str(
            entry.get("legacy_thought")
            or _extract_legacy_thought(str(entry.get("response", "")))
        ).strip()
        action = str(entry.get("legacy_action") or "").strip()
        if not action:
            action = _legacy_action_repr(
                parse_action(str(entry.get("response", "")))
            )
        description = re.sub(r"\s+", " ", f"{thought} {action}").strip()
        if description:
            parts.append(f"Step {index + 1}: {description};")
    history_text = " ".join(parts) if parts else "No previous actions."
    return (
        f"The user query: {task_description}.\n"
        "Task progress (You have done the following operation on the current "
        f"device): {history_text}\n"
        "When the target app is known, use action=open_app with app_name "
        "instead of searching the app drawer."
    )


def format_user_prompt_with_image(
    instruction: str,
    prompt_profile: str | None = None,
) -> str:
    """Place the rollout's literal image token in profile-specific order."""
    profile = normalize_prompt_profile(prompt_profile)
    if profile == _ANDROIDWORLD_LEGACY_PROMPT_PROFILE:
        return f"{instruction}\n<image>"
    return "<image> " + instruction


# ── Pixel coordinate helpers ─────────────────────────────────────────

def bbox_center(bbox: list[int]) -> tuple[int, int]:
    """Center of [x1, y1, x2, y2] bbox in raw pixels."""
    return (int(bbox[0]) + int(bbox[2])) // 2, (int(bbox[1]) + int(bbox[3])) // 2


def point_in_bbox(x: int, y: int, bbox: list[int]) -> bool:
    """Check if pixel (x, y) is inside [x1, y1, x2, y2] bbox."""
    return bbox[0] <= x <= bbox[2] and bbox[1] <= y <= bbox[3]


# ── Action formatting ────────────────────────────────────────────────

def format_tap_action(explain: str, cx: int, cy: int) -> str:
    return (
        f"Explain: {explain}\t"
        f"Action: tap(start_box='<|box_start|>({cx},{cy})<|box_end|>')"
    )




def format_long_press_action(explain: str, cx: int, cy: int) -> str:
    return (
        f"Explain: {explain}\t"
        f"Action: long_press(start_box='<|box_start|>({cx},{cy})<|box_end|>')"
    )


def format_type_action(explain: str, content: str) -> str:
    safe = content.replace("'", r"\'")
    return (
        f"Explain: {explain}\t"
        f"Action: type(text='{safe}')"
    )


def format_swipe_action(
    explain: str, x1: int, y1: int, x2: int, y2: int
) -> str:
    return (
        f"Explain: {explain}\t"
        f"Action: swipe(start_box='<|box_start|>({x1},{y1})<|box_end|>', "
        f"end_box='<|box_start|>({x2},{y2})<|box_end|>')"
    )


def format_system_action(explain: str, key: str) -> str:
    """key ∈ {'press_back', 'press_home', 'press_enter'}"""
    return f"Explain: {explain}\tAction: {key}()"


def format_open_app_action(explain: str, app_name: str) -> str:
    safe = app_name.replace("'", r"\'")
    return f"Explain: {explain}\tAction: open_app(app_name='{safe}')"


def format_complete_action() -> str:
    return "Explain: task is complete.\tAction: complete"


# ── Action parsing ───────────────────────────────────────────────────

_RE_COMPLETE = re.compile(r"Action:\s*complete", re.IGNORECASE)
_RE_TAP = re.compile(
    r"Action:\s*tap\(start_box='<\|box_start\|>"
    r"\((\d+),\s*(\d+)\)<\|box_end\|>'\)",
    re.IGNORECASE,
)
_RE_LONG_PRESS = re.compile(
    r"Action:\s*long_press\(start_box='<\|box_start\|>"
    r"\((\d+),\s*(\d+)\)<\|box_end\|>'\)",
    re.IGNORECASE,
)
_RE_TYPE = re.compile(
    r"Action:\s*type\(text='((?:[^'\\]|\\.)*)'\)",
    re.IGNORECASE,
)
_RE_SWIPE = re.compile(
    r"Action:\s*swipe\(start_box='<\|box_start\|>"
    r"\((\d+),\s*(\d+)\)<\|box_end\|>'\s*,\s*"
    r"end_box='<\|box_start\|>"
    r"\((\d+),\s*(\d+)\)<\|box_end\|>'\)",
    re.IGNORECASE,
)
_RE_PRESS_BACK = re.compile(r"Action:\s*press_back(?:\(\))?", re.IGNORECASE)
_RE_PRESS_HOME = re.compile(r"Action:\s*press_home(?:\(\))?", re.IGNORECASE)
_RE_PRESS_ENTER = re.compile(r"Action:\s*press_enter(?:\(\))?", re.IGNORECASE)
_RE_OPEN_APP = re.compile(
    r"Action:\s*open_app\(app_name='((?:[^'\\]|\\.)*)'\)",
    re.IGNORECASE,
)

_TAP_COMPATIBLE_TRANSITION_ACTIONS = (
    "tap", "", "dropdown", "toggle", "checkbox", "scroll_find",
)

# Suffix of the wired input commit-button alias (`<input_id>_submit`):
# a tap control performing the SAME hop as the input's press_enter.
_INPUT_COMMIT_ALIAS_SUFFIX = "_submit"


def _is_input_commit_alias_transition(
    t: dict[str, Any],
    transitions: list[dict[str, Any]],
) -> bool:
    """True when ``t`` is the commit-button alias of an input on the same
    page (same target_page, base element has a type/input transition)."""
    if str(t.get("action") or "tap").lower() != "tap":
        return False
    eid = str(t.get("target_element") or "")
    if not eid.endswith(_INPUT_COMMIT_ALIAS_SUFFIX):
        return False
    base = eid[: -len(_INPUT_COMMIT_ALIAS_SUFFIX)]
    if not base:
        return False
    for other in transitions:
        if (
            isinstance(other, dict)
            and str(other.get("target_element") or "") == base
            and str(other.get("action") or "").lower()
            in ("type", "input", "text_input")
            and other.get("target_page") == t.get("target_page")
        ):
            return True
    return False


_MOBILE_NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"


def _mobile_coord_match(response: str, key: str = "coordinate"):
    """Match a mobile_use coordinate pair with valid numeric tokens only.

    The policy occasionally emits malformed values such as ``50...`` while it is
    still weak. Those must become invalid/no-op actions, not env crashes.
    """
    return re.search(
        rf'"{key}"\s*:\s*\[\s*({_MOBILE_NUM})(?![\d.])\s*,\s*'
        rf'({_MOBILE_NUM})(?![\d.])',
        response,
    )


def _mobile_pair(match) -> tuple[int, int] | None:
    if not match:
        return None
    try:
        return int(float(match.group(1))), int(float(match.group(2)))
    except (TypeError, ValueError, OverflowError):
        return None


def _parse_mobile_use(response: str) -> dict[str, Any] | None:
    """Parse the Qwen3-VL ``mobile_use`` <tool_call> training format.

        <tool_call>{"name": "mobile_use", "arguments":
            {"action": "click", "coordinate": [x, y]}}</tool_call>

    Coordinates are 0-1000 normalized (same as the legacy tap() parse), so the
    returned x/y stay in 0-1000 space. Returns None if no mobile_use call is
    present (lets parse_action fall through to the legacy grammar).
    """
    if "mobile_use" not in response and "coordinate" not in response:
        return None
    am = re.search(r'"action"\s*:\s*"([^"]+)"', response)
    action = (am.group(1).lower() if am else "")
    cm = _mobile_coord_match(response, "coordinate")

    if action in ("click", "left_click", "tap"):
        pair = _mobile_pair(cm)
        if pair:
            return {"type": "tap", "x": pair[0], "y": pair[1]}
    if action == "long_press":
        pair = _mobile_pair(cm)
        if pair:
            return {"type": "long_press", "x": pair[0], "y": pair[1]}
    if action in ("type", "input", "text"):
        tm = re.search(r'"text"\s*:\s*"((?:[^"\\]|\\.)*)"', response)
        content = tm.group(1).encode("utf-8").decode("unicode_escape", "ignore") if tm else ""
        return {"type": "type", "content": content}
    if action == "swipe":
        c2 = _mobile_coord_match(response, "coordinate2")
        pair1 = _mobile_pair(cm)
        pair2 = _mobile_pair(c2)
        if pair1 and pair2:
            return {"type": "swipe",
                    "x1": pair1[0], "y1": pair1[1],
                    "x2": pair2[0], "y2": pair2[1]}
    if action == "scroll":
        # The exact Qwen3/reference tool schema exposes direction-only scrolls,
        # whereas older prompts encoded them as two-coordinate swipes.
        c2 = _mobile_coord_match(response, "coordinate2")
        pair1 = _mobile_pair(cm)
        pair2 = _mobile_pair(c2)
        if pair1 and pair2:
            return {"type": "swipe",
                    "x1": pair1[0], "y1": pair1[1],
                    "x2": pair2[0], "y2": pair2[1]}
        dm = re.search(r'"direction"\s*:\s*"([^"]+)"', response)
        direction = (dm.group(1).lower() if dm else "")
        if direction in ("up", "down", "left", "right"):
            return {"type": "scroll", "direction": direction}
    if action == "system_button":
        bm = re.search(r'"button"\s*:\s*"([^"]+)"', response)
        b = (bm.group(1).lower() if bm else "")
        if "back" in b:
            return {"type": "press_back"}
        if "home" in b:
            return {"type": "press_home"}
        if "enter" in b:
            return {"type": "press_enter"}
        if "menu" in b:
            return {"type": "press_menu"}
    if action == "navigate_back":
        # Backward-compatible alias emitted by the original legacy-policy
        # wrapper before the schema standardized on system_button/Back.
        return {"type": "press_back"}
    if action == "terminate":
        sm = re.search(r'"status"\s*:\s*"([^"]+)"', response)
        status = (sm.group(1).lower() if sm else "success")
        if status in ("failure", "fail", "failed", "impossible"):
            return {"type": "terminate_failure", "status": status}
        return {"type": "complete", "status": status}
    if action in ("complete", "finished"):
        return {"type": "complete"}
    if action in ("open", "open_app"):
        nm = re.search(r'"(?:text|app_name|app)"\s*:\s*"([^"]+)"', response)
        return {"type": "open_app", "app_name": (nm.group(1) if nm else "")}
    if action == "wait":
        tm = re.search(r'"time"\s*:\s*(' + _MOBILE_NUM + r')', response)
        try:
            duration = max(0.0, float(tm.group(1))) if tm else 0.0
        except (TypeError, ValueError, OverflowError):
            duration = 0.0
        return {"type": "wait", "time": duration}
    if action == "answer":
        tm = re.search(r'"text"\s*:\s*"((?:[^"\\]|\\.)*)"', response)
        content = tm.group(1).encode("utf-8").decode("unicode_escape", "ignore") if tm else ""
        return {"type": "answer", "text": content}
    return None


def parse_action(response: str) -> dict[str, Any]:
    """Parse a model response into an action dict.

    Handles BOTH the Qwen3-VL ``mobile_use`` <tool_call> training format and
    the legacy ``Explain:/Action: tap(...)`` grammar.

    Returns one of:
      {"type": "tap"|"long_press", "x": int, "y": int}
      {"type": "type", "content": str}
      {"type": "swipe", "x1": int, "y1": int, "x2": int, "y2": int}
      {"type": "scroll", "direction": "up"|"down"|"left"|"right"}
      {"type": "press_back"|"press_home"|"press_enter"|"press_menu"}
      {"type": "open_app", "app_name": str}
      {"type": "complete"}
      {"type": "terminate_failure", "status": str}
      {"type": "wait", "time": float}
      {"type": "answer", "text": str}
      {"type": "invalid"}
    """
    tc = _parse_mobile_use(response)
    if tc is not None:
        return tc

    if _RE_COMPLETE.search(response):
        return {"type": "complete"}

    m = _RE_TYPE.search(response)
    if m:
        content = m.group(1).encode("utf-8").decode("unicode_escape", "ignore")
        return {"type": "type", "content": content}

    m = _RE_SWIPE.search(response)
    if m:
        return {
            "type": "swipe",
            "x1": int(m.group(1)), "y1": int(m.group(2)),
            "x2": int(m.group(3)), "y2": int(m.group(4)),
        }

    m = _RE_LONG_PRESS.search(response)
    if m:
        return {"type": "long_press", "x": int(m.group(1)), "y": int(m.group(2))}

    m = _RE_TAP.search(response)
    if m:
        return {"type": "tap", "x": int(m.group(1)), "y": int(m.group(2))}

    if _RE_PRESS_BACK.search(response):
        return {"type": "press_back"}
    if _RE_PRESS_HOME.search(response):
        return {"type": "press_home"}
    if _RE_PRESS_ENTER.search(response):
        return {"type": "press_enter"}
    m = _RE_OPEN_APP.search(response)
    if m:
        app_name = m.group(1).encode("utf-8").decode("unicode_escape", "ignore")
        return {"type": "open_app", "app_name": app_name}

    return {"type": "invalid"}


# ── Environment ──────────────────────────────────────────────────────

@dataclass
class AppGenEnv:
    """Environment backed by an AppGen ui_structure.json.

    Coordinates emitted by the agent are in Qwen2.5-VL's native 0-1000
    normalized space (matching the SFT/Swift data conventions). The env
    converts them to raw device pixels at ``step()`` before doing bbox
    lookups against ``ui_structure.json`` (which stores raw pixel bboxes).
    """

    canvas_w: int = 1080
    canvas_h: int = 2400
    max_turns: int = 12

    # Internal state (set on load / reset)
    _ui: dict[str, Any] = field(default=None, repr=False)
    _pages: dict[str, Any] = field(default=None, repr=False)
    _graph: nx.DiGraph = field(default=None, repr=False)
    _output_dir: Path = field(default=None, repr=False)
    _root_page: str = ""
    # Cross-app rollout (registry namespace-mount): pages from OTHER installed
    # apps are mounted under a ``{app_id}::page_id`` prefix so a launcher icon
    # tap lands on that app's real first page and ``press_back`` returns to the
    # launcher. Each mounted page's images live in a different output_dir, so we
    # track the resolution dir per page. Empty for single-app (legacy) envs →
    # every page resolves against ``_output_dir`` exactly as before.
    _page_dir: dict[str, Path] = field(default_factory=dict, repr=False)
    # All mounted pages belonging to a different app.  The namespace marker is
    # also discovered for already-baked pools so Back can cross the app
    # boundary to the primary phone_home in one action.
    _external_page_ids: set[str] = field(default_factory=set, repr=False)

    # Episode state
    _current_page: str = ""
    _target_page: str = ""
    _task_desc: str = ""
    _history: list[dict[str, Any]] = field(default_factory=list)
    _nav_stack: list[str] = field(default_factory=list)
    _focused_input: str = ""
    _typed_text: dict[str, str] = field(default_factory=dict)
    _turn: int = 0
    _done: bool = False
    # App-global state flags (logged_in, cart_count, …). Drives conditional
    # transitions (branch `when` guards) and state-dependent observation
    # images (`state_images`). Empty for legacy envs → behaves exactly as
    # before (single `target_page` per transition, static page image).
    _state: dict[str, Any] = field(default_factory=dict)
    _initial_state: dict[str, Any] = field(default_factory=dict)
    _external_initial_state: dict[str, Any] = field(default_factory=dict)
    # Optional terminal STATE predicate (D3): success requires reaching
    # `_target_page` AND the app state satisfying `_target_state`. Empty →
    # page-only success (backward compatible). Lets one page represent both
    # the pre- and post-action state (e.g. a toggle screen) without a
    # duplicate sibling page: the terminal is (page, state), not page alone.
    _target_state: dict[str, Any] = field(default_factory=dict)

    # ── Loading ──────────────────────────────────────────────────────

    def load(self, ui_structure_path: str | Path):
        """Load an AppGen ui_structure.json and build the navigation graph."""
        path = Path(ui_structure_path)
        self._output_dir = path.parent
        with open(path, "r", encoding="utf-8") as f:
            self._ui = json.load(f)

        # Launcher multi-route credit: add tap->app_root AND open_app->app_root to
        # the launcher chrome pages so ANY natural app entry (tap-icon OR open_app)
        # opens the app — mirrors swift_plugin_mobile._ui_xapp:158 (called BEFORE the
        # graph is built) so this env's SPARSE reward matches the dense scorer and
        # the project_launcher_env_gate_fix. Single enforcement point: both the verl
        # rollout AND eval/eval_appgen go through AppGenEnv.load, so this credits
        # open_app entries in BOTH. Lazy import avoids any import cycle; idempotent,
        # no-op when launcher mode==none.
        try:
            from .swift_plugin_mobile import _inject_launcher_routes
            _inject_launcher_routes(self._ui)
        except Exception:
            pass

        app_info = self._ui.get("app", {})
        device = app_info.get("device", {})
        self.canvas_w = device.get("width", 1080)
        self.canvas_h = device.get("height", 2400)
        self._root_page = app_info.get("root_page", "")
        init_state = app_info.get("initial_state")
        self._initial_state = dict(init_state) if isinstance(init_state, dict) else {}
        self._external_initial_state = {}

        self._pages = self._ui.get("pages", {})
        self._page_dir = {}
        self._external_page_ids = {
            str(pid) for pid in self._pages if "::" in str(pid)
        }
        self._mount_ext_apps()
        self._build_graph()

    def _mount_ext_apps(self) -> None:
        """Cross-app rollout: namespace-mount every OTHER installed app's pages.

        The launcher wrapper records, on the primary app, the set of external
        apps it links to (``app.launcher.ext_app_pages[ext_id] = {app_id,
        output_dir, ...}``) plus a stub landing page ``ext_app_<id>`` that the
        primary graph points its icon taps at. Here we resolve each external
        app's own ``ui_structure.json``, mount its pages under a
        ``{app_id}::page_id`` prefix (rewriting every internal target so the
        sub-graph stays self-consistent), and re-point the primary icon tap from
        the ``ext_app_<id>`` stub to that app's real first page. The existing
        ``_nav_stack`` then makes ``press_back`` cross the app boundary back to
        the launcher for free; success/reward stay anchored to the primary
        app's task target. Back/Home explicitly cross that boundary to the
        primary launcher and clear external history. Best-effort: any external app whose output_dir,
        ui_structure.json, or first-screen image is missing/unreadable is
        skipped and its launcher transition is neutralized.  A tap then stays
        on the current launcher screen instead of entering an empty stub."""
        launcher = (self._ui.get("app") or {}).get("launcher") or {}
        ext_pages = launcher.get("ext_app_pages") or {}
        if not isinstance(ext_pages, dict) or not ext_pages:
            return
        base_dir = self._output_dir
        mounted_ext_ids: set[str] = set()

        for ext_id, meta in ext_pages.items():
            if not isinstance(meta, dict):
                continue
            app_id = str(meta.get("app_id") or "").strip()
            out_dir = resolve_launcher_output_dir(meta)
            if not app_id or not out_dir:
                continue
            uipath = Path(out_dir) / "ui_structure.json"
            if not uipath.is_file():
                continue
            try:
                with open(uipath, "r", encoding="utf-8") as f:
                    ext_ui = json.load(f)
            except (OSError, ValueError):
                continue
            ext_app = ext_ui.get("app") or {}
            ext_launcher = ext_app.get("launcher") or {}
            # The external app's REAL first page (pre-launcher root), not its
            # own phone_home wrapper — that is the page a real launch lands on.
            ext_root = str(
                ext_launcher.get("app_root_page")
                or ext_app.get("root_page")
                or ""
            ).strip()
            ext_app_pages = ext_ui.get("pages") or {}
            mountable_page_ids = external_mountable_page_ids(
                ext_app_pages, out_dir
            )
            if not ext_root or ext_root not in mountable_page_ids:
                continue

            prefix = f"{app_id}::"
            ext_initial_state = ext_app.get("initial_state") or {}
            if isinstance(ext_initial_state, dict):
                for key, value in ext_initial_state.items():
                    self._external_initial_state[f"{prefix}{key}"] = (
                        copy.deepcopy(value)
                    )

            def _ns(pid: str) -> str:
                return f"{prefix}{pid}"

            # Mount every page of the external app under the prefix, rewriting
            # all internal destinations (transition target_page + branch
            # targets) so the sub-graph references its own namespaced ids. We
            # deliberately skip the external app's OWN launcher chrome
            # (phone_home / app_drawer / its ext_app_* stubs) to avoid nesting
            # a launcher inside a launcher — one level of cross-app is enough.
            for raw_pid, pdata in ext_app_pages.items():
                pid = str(raw_pid)
                if pid not in mountable_page_ids:
                    continue
                new_page = copy.deepcopy(pdata)
                namespace_external_page_state(new_page, prefix)
                new_page["transitions"] = rewrite_external_transitions(
                    new_page.get("transitions", []),
                    prefix=prefix,
                    mountable_page_ids=mountable_page_ids,
                    home_target=self._root_page,
                    state_prefix=prefix,
                )
                npid = _ns(pid)
                self._pages[npid] = new_page
                self._page_dir[npid] = Path(out_dir)
                self._external_page_ids.add(npid)

            # Re-point the primary launcher icon: every transition that targeted
            # the inert ``ext_app_<id>`` stub now lands on the external app's
            # real first page. The stub page itself is left in place (now
            # unreferenced) so nothing else breaks.
            dest = _ns(ext_root)
            for pdata in self._pages.values():
                if not isinstance(pdata, dict):
                    continue
                for t in pdata.get("transitions", []):
                    if not isinstance(t, dict):
                        continue
                    if t.get("target_page") == ext_id:
                        t["target_page"] = dest
                    for b in t.get("branches") or []:
                        if isinstance(b, dict) and b.get("target_page") == ext_id:
                            b["target_page"] = dest
            mounted_ext_ids.add(str(ext_id))

        neutralize_unmounted_external_transitions(
            self._pages,
            {str(ext_id) for ext_id in ext_pages} - mounted_ext_ids,
        )

        # Keep image resolution anchored to the primary dir for primary pages.
        self._output_dir = base_dir

    def _build_graph(self):
        """Build a NetworkX directed graph from page transitions.

        Branch-aware: a transition with conditional `branches` contributes an
        edge for *every* branch target, so reachability / shortest-path stay
        correct under any app state. Legacy single-`target_page` transitions
        contribute one edge as before.
        """
        self._graph = nx.DiGraph()
        for pid, pdata in self._pages.items():
            self._graph.add_node(pid)
            transitions = pdata.get("transitions", [])
            for t in transitions:
                for target in self._transition_targets(t):
                    if not target:
                        continue
                    # The input commit-button alias shares its hop with the
                    # input's press_enter; never let it overwrite the
                    # canonical edge attrs (path ground truth stays on the
                    # input element).
                    if self._graph.has_edge(
                        pid, target
                    ) and _is_input_commit_alias_transition(t, transitions):
                        continue
                    self._graph.add_edge(
                        pid, target,
                        action=t.get("action", "tap"),
                        element=t.get("target_element", ""),
                        bbox=t.get("icon_bbox", []),
                    )

    @staticmethod
    def _transition_targets(t: dict[str, Any]) -> list[str]:
        """All possible destination page ids for a transition (every branch
        target, or the single legacy `target_page`)."""
        branches = t.get("branches")
        if isinstance(branches, list) and branches:
            return [str(b.get("target_page")) for b in branches if b.get("target_page")]
        tgt = t.get("target_page")
        return [str(tgt)] if tgt else []

    @staticmethod
    def _gesture_direction(
        x1: int, y1: int, x2: int, y2: int
    ) -> str | None:
        """Return the semantic scroll direction of a coordinate swipe.

        The public ``mobile_use`` contract describes a free screen gesture,
        not a tap on a small swipe affordance.  Use the dominant delta axis;
        this matches the generated ``swipe_direction`` labels and keeps
        diagonal gestures deterministic.
        """
        dx = int(x2) - int(x1)
        dy = int(y2) - int(y1)
        if dx == 0 and dy == 0:
            return None
        if abs(dy) > abs(dx):
            return "down" if dy > 0 else "up"
        return "right" if dx > 0 else "left"

    @staticmethod
    def _point_bbox_distance_sq(
        transition: Mapping[str, Any], x: int, y: int
    ) -> float:
        """Squared point-to-bbox distance used only for deterministic ties."""
        box = transition.get("icon_bbox") or []
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            return float("inf")
        x1, y1, x2, y2 = (float(value) for value in box)
        dx = max(x1 - x, 0.0, x - x2)
        dy = max(y1 - y, 0.0, y - y2)
        return dx * dx + dy * dy

    def _resolve_directional_transition(
        self,
        direction: str | None,
        *,
        start: tuple[int, int] | None = None,
    ) -> dict[str, Any] | None:
        """Resolve both coordinate swipes and direction-only scrolls.

        A bbox hit remains the strongest disambiguator.  When the gesture
        begins outside every action bbox (normal for full-screen scrolling),
        fall back to the generated direction label.  Multiple same-direction
        candidates are ordered by point-to-bbox distance and then stable spec
        order.  With no coordinate, spec order is the deterministic tie-break.
        """
        normalized = str(direction or "").lower()
        if normalized not in {"up", "down", "left", "right"}:
            return None
        pdata = self._pages.get(self._current_page, {})
        candidates = [
            transition
            for transition in pdata.get("transitions", [])
            if str(transition.get("action") or "").lower()
            in ("swipe", "scroll_find")
        ]
        exact = [
            transition
            for transition in candidates
            if str(transition.get("swipe_direction") or "").lower()
            == normalized
        ]
        if start is not None:
            x, y = start
            hit = self._find_element_at(x, y, ("swipe", "scroll_find"))
            if hit is not None and (
                not hit.get("swipe_direction")
                or str(hit.get("swipe_direction")).lower() == normalized
            ):
                return hit
            if exact:
                return min(
                    enumerate(exact),
                    key=lambda item: (
                        self._point_bbox_distance_sq(item[1], x, y),
                        item[0],
                    ),
                )[1]
        if exact:
            return exact[0]
        return candidates[0] if len(candidates) == 1 else None

    def _apply_directional_transition(
        self, transition: dict[str, Any] | None, info: dict[str, Any]
    ) -> None:
        """Apply the shared swipe/scroll resolution result."""
        if transition is None:
            info["navigated_to"] = None
        elif str(transition.get("action") or "").lower() == "swipe":
            self._commit_transition(transition, info)
        else:
            info["revealed_scroll_find"] = transition.get(
                "target_element", ""
            )
            info["navigated_to"] = self._current_page

    # ── Episode API ──────────────────────────────────────────────────

    def reset(
        self,
        start_page: str,
        target_page: str,
        initial_state: dict[str, Any] | None = None,
        target_state: dict[str, Any] | None = None,
        task_description: str = "",
    ) -> dict[str, Any]:
        """Start a new episode: navigate from start_page to target_page.

        ``initial_state`` (optional) overrides the app's declared
        ``app.initial_state`` for this episode — e.g. a task that must start
        logged-out sets ``{"logged_in": False}``.
        ``target_state`` (optional) makes success require the app state to
        satisfy this predicate at ``complete`` (in addition to being on
        ``target_page``) — e.g. a "turn round-up on" task ends at the settings
        page with ``{"roundup": True}``.
        ``task_description`` (optional) is the human-readable goal used in the
        observation instruction ("Goal: ..."); falls back to a page-id form.
        """
        self._current_page = start_page
        self._target_page = target_page
        self._task_desc = task_description or f"from {start_page} to {target_page}"
        self._history = []
        self._nav_stack = []
        self._focused_input = ""
        self._typed_text = {}
        self._turn = 0
        self._done = False
        base = initial_state if isinstance(initial_state, dict) else self._initial_state
        self._state = copy.deepcopy(base) if base else {}
        for key, value in self._external_initial_state.items():
            self._state.setdefault(key, copy.deepcopy(value))
        self._target_state = dict(target_state) if isinstance(target_state, dict) else {}
        return self._make_obs()

    def step(
        self, response: str, coord_space: str = "normalized"
    ) -> tuple[dict[str, Any], float, bool, dict]:
        """Process the agent's text response.

        ``coord_space`` declares the coordinate convention of the agent:
          - "normalized": coords are Qwen2.5-VL 0-1000 normalized (legacy
            SFT/Swift data) and are converted to raw device pixels here.
          - anything else ("absolute"/"pixel"): coords are already raw
            device pixels (the mobile_use ABS training format) — no scaling.
        """
        if self._done:
            raise RuntimeError("Episode already done. Call reset().")

        action = parse_action(response)
        if coord_space == "normalized":
            # Agent emits coords in 0-1000 normalized space (Qwen2.5-VL
            # native, matching SFT/Swift data). Convert to raw device
            # pixels before bbox lookup against ui_structure.
            denominator = normalized_coord_denominator()
            sx = self.canvas_w / float(denominator)
            sy = self.canvas_h / float(denominator)
            for kx, ky in (("x", "y"), ("x1", "y1"), ("x2", "y2")):
                if kx in action: action[kx] = round(action[kx] * sx)
                if ky in action: action[ky] = round(action[ky] * sy)
        elif coord_space == "absolute":
            # Qwen2.5-VL ABS emits pixel coords in the smart_resize'd image
            # space (factor-28 grid: 1092x2408 for a 1080x2400 canvas) while
            # ui_structure bboxes are raw canvas pixels — the same contract
            # swift_plugin._find_transition_by_coord's "absolute" mode
            # converts for. Without this the tap frame drifts up to 12px
            # toward the bottom-right; hit-testing is zero-tolerance, so
            # every validator must compare in the same space.
            try:
                from qwen_vl_utils import smart_resize
                rh, rw = smart_resize(self.canvas_h, self.canvas_w, factor=28,
                                      min_pixels=2629536, max_pixels=2629536)
                if rw and rh and (rw, rh) != (self.canvas_w, self.canvas_h):
                    sx = self.canvas_w / rw
                    sy = self.canvas_h / rh
                    for kx, ky in (("x", "y"), ("x1", "y1"), ("x2", "y2")):
                        if kx in action: action[kx] = round(action[kx] * sx)
                        if ky in action: action[ky] = round(action[ky] * sy)
            except Exception:
                pass  # best-effort: raw coords are within 12px regardless
        self._turn += 1
        reward = 0.0
        info: dict[str, Any] = {"action": action, "prev_page": self._current_page}

        a_type = action["type"]
        # SFT-format inline-History fragment for this action (label-based),
        # built where the matched transition is known; stored on the history
        # entry and replayed into the next obs's "Goal: ... History: ..." so the
        # eval prompt matches the single-turn SFT format byte-for-byte.
        hist_summary: str | None = None

        if a_type == "complete":
            self._done = True
            page_ok = self._current_page == self._target_page
            state_ok = self._state_matches(self._target_state)
            if page_ok and state_ok:
                reward = 1.0
                info["success"] = True
            else:
                reward = 0.0
                info["success"] = False
                if page_ok and not state_ok:
                    info["state_mismatch"] = {
                        "want": dict(self._target_state),
                        "have": {k: self._state.get(k) for k in self._target_state},
                    }

        elif a_type == "terminate_failure":
            # A declared failure is terminal, but must never be aliased to the
            # verified-success completion action even when already at target.
            self._done = True
            reward = 0.0
            info["success"] = False
            info["terminate_status"] = action.get("status", "failure")

        elif a_type == "tap":
            t = self._find_element_at(
                action["x"], action["y"], _TAP_COMPATIBLE_TRANSITION_ACTIONS
            )
            if t:
                self._commit_transition(t, info)
                semantic_action = (t.get("semantic_action") or t.get("action") or "").lower()
                if semantic_action and semantic_action != "tap":
                    info["semantic_action"] = semantic_action
            else:
                t = self._find_element_at(
                    action["x"], action["y"], ("type", "input")
                )
                if t:
                    eid = t.get("target_element", "")
                    self._focused_input = eid
                    info["focused_input"] = eid
                else:
                    info["navigated_to"] = None
            # t = the tapped element / focused input / None (dead tap -> "screen")
            hist_summary = step_fragment(
                "tap", label=element_label(t) if t else None
            )

        elif a_type == "long_press":
            t = self._find_element_at(
                action["x"], action["y"], ("long_press",)
            )
            if t:
                self._commit_transition(t, info)
            else:
                info["navigated_to"] = None
            hist_summary = step_fragment(
                "long_press", label=element_label(t) if t else None
            )

        elif a_type == "type":
            # AMEX format: type(text='...') — no coordinates.
            # Stores text in the currently focused input (set by a prior tap).
            content = action.get("content", "")
            hist_summary = step_fragment("type", text=content)
            if self._focused_input:
                self._typed_text[self._focused_input] = content
                info["focused_input"] = self._focused_input
                info["typed"] = content
            else:
                # No focused input — try the first input on the page
                pdata = self._pages.get(self._current_page, {})
                for t in pdata.get("transitions", []):
                    if (t.get("action") or "").lower() in ("type", "input"):
                        eid = t.get("target_element", "")
                        self._focused_input = eid
                        self._typed_text[eid] = content
                        info["focused_input"] = eid
                        info["typed"] = content
                        break
                else:
                    info["invalid"] = True

        elif a_type == "swipe":
            x1, y1 = action["x1"], action["y1"]
            direction = self._gesture_direction(
                x1, y1, action["x2"], action["y2"]
            )
            t = self._resolve_directional_transition(
                direction, start=(x1, y1)
            )
            self._apply_directional_transition(t, info)
            hist_summary = step_fragment(
                "swipe", direction=direction
            )

        elif a_type == "scroll":
            direction = str(action.get("direction") or "up").lower()
            t = self._resolve_directional_transition(direction)
            self._apply_directional_transition(t, info)
            hist_summary = step_fragment("swipe", direction=direction)

        elif a_type == "press_back":
            if self._current_page in self._external_page_ids and self._root_page:
                # Crossing out of another app is a launcher-level operation,
                # not ordinary in-app history traversal.  One Back always
                # returns to the primary phone_home and discards the external
                # app's internal page history so the agent can open another
                # app immediately.
                self._current_page = self._root_page
                self._nav_stack.clear()
                self._focused_input = ""
                info["navigated_to"] = self._root_page
                info["returned_to_launcher"] = True
            elif self._nav_stack:
                prev = self._nav_stack.pop()
                self._current_page = prev
                self._focused_input = ""
                info["navigated_to"] = prev
            else:
                info["navigated_to"] = None

        elif a_type == "press_home":
            if self._root_page and self._current_page != self._root_page:
                self._current_page = self._root_page
                self._nav_stack.clear()
                self._focused_input = ""
                info["navigated_to"] = self._root_page
                info["returned_to_launcher"] = True
            else:
                info["navigated_to"] = None

        elif a_type == "press_menu":
            pdata = self._pages.get(self._current_page, {})
            candidates = [
                t for t in pdata.get("transitions", [])
                if str(t.get("action") or "").lower() in ("press_menu", "menu")
            ]
            if len(candidates) == 1:
                self._commit_transition(candidates[0], info)
            else:
                # Menu is still a valid Android hardware action on pages whose
                # generated specification has no corresponding transition.
                info["navigated_to"] = None

        elif a_type == "wait":
            # AppGen pages are static; wait is a valid no-op.
            info["waited"] = action.get("time", 0.0)
            info["navigated_to"] = self._current_page

        elif a_type == "answer":
            # Navigation tasks have no QA verifier. Answer is well-formed and
            # terminal, but can never claim navigation success.
            self._done = True
            reward = 0.0
            info["success"] = False
            info["answer"] = action.get("text", "")

        elif a_type == "open_app":
            requested = (action.get("app_name") or "").strip().lower()
            pdata = self._pages.get(self._current_page, {})
            candidates = [
                t for t in pdata.get("transitions", [])
                if (t.get("action") or "").lower() == "open_app"
            ]
            chosen = None
            for t in candidates:
                label = str(t.get("target_element_label") or "").lower()
                if requested and requested in label:
                    chosen = t
                    break
            if chosen is None and len(candidates) == 1:
                chosen = candidates[0]
            if chosen:
                self._commit_transition(chosen, info)
            else:
                info["invalid"] = True
            # SFT recorded "open {app_name}" (the app the agent opened).
            hist_summary = step_fragment("open_app", app=action.get("app_name"))

        elif a_type == "press_enter":
            # Look for a transition whose element is the currently focused
            # input, or any input on this page that exposes a target_page.
            # Route by content: if the typed text contains match_content,
            # follow target_page (success branch); otherwise follow
            # fallback_page (wrong-query branch). When the transition
            # carries no match metadata we fall back to target_page
            # unconditionally (legacy single-target inputs).
            t = self._find_input_submit_transition()
            if t:
                focused_id = t.get("target_element", "") or self._focused_input
                typed = (self._typed_text.get(focused_id, "") or "").lower()
                match_kw = (t.get("match_content") or "").lower()
                fallback = t.get("fallback_page")
                if match_kw and fallback:
                    if match_kw in typed:
                        dest = t["target_page"]
                        info["input_branch"] = "match"
                    else:
                        dest = fallback
                        info["input_branch"] = "fallback"
                else:
                    dest = t["target_page"]
                self._commit_transition(t, info, explicit_dest=dest)
            else:
                info["invalid"] = True
            hist_summary = step_fragment("press_enter")

        else:
            info["invalid"] = True

        self._history.append({
            "turn": self._turn,
            "page": self._current_page,
            "response": response,
            "summary": hist_summary,
            "legacy_thought": _extract_legacy_thought(response),
            "legacy_action": _legacy_action_repr(action),
        })

        if self._turn >= self.max_turns and not self._done:
            self._done = True
            info["truncated"] = True

        if self._state:
            info["state"] = dict(self._state)
        obs = self._make_obs()
        return obs, reward, self._done, info

    # ── Path finding ─────────────────────────────────────────────────

    def get_shortest_path(self, start: str, end: str) -> list[str] | None:
        try:
            return nx.shortest_path(self._graph, start, end)
        except nx.NetworkXNoPath:
            return None

    def get_path_with_actions(
        self, start: str, end: str
    ) -> list[tuple[str, str, list[int]]] | None:
        """Return [(page_id, action_element, bbox_pixels), ...] for shortest path.

        bbox_pixels is the raw [x1, y1, x2, y2] from the ui_structure.
        """
        path = self.get_shortest_path(start, end)
        if path is None or len(path) < 2:
            return None

        result = []
        for i in range(len(path) - 1):
            src, dst = path[i], path[i + 1]
            edge = self._graph.edges[src, dst]
            bbox = edge.get("bbox", [0, 0, 0, 0])
            result.append((src, edge.get("element", ""), bbox))
        return result

    # ── Data generation helpers ──────────────────────────────────────

    def get_all_page_ids(self) -> list[str]:
        return list(self._pages.keys())

    def _dir_for(self, page_id: str) -> Path | None:
        """Output dir an image path for ``page_id`` resolves against. Cross-app
        mounted pages live in their own app's dir; everything else (the common
        case) uses the primary ``_output_dir``."""
        return self._page_dir.get(page_id, self._output_dir)

    def get_page_image_path(self, page_id: str) -> str | None:
        pdata = self._pages.get(page_id, {})
        img = pdata.get("image", "")
        base = self._dir_for(page_id)
        if img and base:
            return str(base / img)
        return None

    def get_page_transitions(self, page_id: str) -> list[dict[str, Any]]:
        """Get transitions for a page with raw pixel coordinates."""
        pdata = self._pages.get(page_id, {})
        result = []
        for t in pdata.get("transitions", []):
            bbox = t.get("icon_bbox", [0, 0, 0, 0])
            cx, cy = bbox_center(bbox)
            # For branched transitions resolve the destination against the
            # current state (falls back to the first branch target when this
            # page isn't the current one). Legacy entries use target_page.
            if page_id == self._current_page:
                dest, _ = self._resolve_transition(t)
            else:
                dest = None
            if not dest:
                targets = self._transition_targets(t)
                dest = targets[0] if targets else ""
            result.append({
                "target_page": dest,
                "action": t.get("action", "tap"),
                "element": t.get("target_element", ""),
                "icon_bbox": bbox,
                "center": (cx, cy),
            })
        return result

    # ── Internals ────────────────────────────────────────────────────

    def _goto(self, page_id: str) -> None:
        self._nav_stack.append(self._current_page)
        self._current_page = page_id
        self._focused_input = ""

    # ── State engine (conditional transitions) ───────────────────────

    @staticmethod
    def _cmp(cur: Any, expected: Any) -> bool:
        """Match ``cur`` against a guard ``expected``: a plain value (equality)
        or an operator dict like ``{">=": 1}`` / ``{"!=": "none"}``."""
        if isinstance(expected, dict):
            for op, rhs in expected.items():
                try:
                    if op in (">", "gt") and not (cur > rhs): return False
                    elif op in (">=", "gte") and not (cur >= rhs): return False
                    elif op in ("<", "lt") and not (cur < rhs): return False
                    elif op in ("<=", "lte") and not (cur <= rhs): return False
                    elif op in ("==", "eq") and not (cur == rhs): return False
                    elif op in ("!=", "ne") and not (cur != rhs): return False
                except TypeError:
                    return False
            return True
        return cur == expected

    def _state_matches(self, when: Any) -> bool:
        """True if the current app state satisfies every key in ``when``.
        An empty/None guard always matches (it is the default branch)."""
        if not when or not isinstance(when, dict):
            return True
        for key, expected in when.items():
            if not self._cmp(self._state.get(key), expected):
                return False
        return True

    def _apply_effect(self, effect: Any) -> None:
        """Mutate app state per a `set` dict. Values may be plain (assign) or
        an operator dict ``{"+": 1}`` / ``{"-": 1}`` for counters."""
        if not effect or not isinstance(effect, dict):
            return
        for key, val in effect.items():
            if isinstance(val, dict):
                cur = self._state.get(key, 0)
                if "+" in val:
                    self._state[key] = (cur or 0) + val["+"]
                elif "-" in val:
                    self._state[key] = (cur or 0) - val["-"]
                else:
                    self._state[key] = val
            else:
                self._state[key] = val

    def _resolve_transition(self, t: dict[str, Any]) -> tuple[str | None, dict]:
        """Resolve a transition to (target_page, effect) honoring state guards.

        Legacy entries (no `branches`) return (target_page, top-level `set`).
        Branched entries return the first branch whose `when` matches; if none
        match and there is no default branch, target is None (state-blocked)."""
        branches = t.get("branches")
        if not (isinstance(branches, list) and branches):
            return t.get("target_page"), (t.get("set") or {})
        for b in branches:
            if self._state_matches(b.get("when")):
                return b.get("target_page"), (b.get("set") or {})
        return None, {}

    def _commit_transition(
        self,
        t: dict[str, Any],
        info: dict[str, Any],
        explicit_dest: str | None = None,
    ) -> bool:
        """Navigate per a resolved transition and apply its state effect.

        ``explicit_dest`` lets callers (press_enter match/fallback routing)
        force the destination while still applying any `set` effect. Returns
        True if navigation happened, False if the element is state-blocked."""
        if explicit_dest is not None:
            dest, effect = explicit_dest, (t.get("set") or {})
        else:
            dest, effect = self._resolve_transition(t)
        if not dest:
            info["blocked_by_state"] = True
            return False
        if not self._page_has_observation_image(str(dest)):
            # A generated/baked edge must never move the simulator onto a page
            # that cannot produce an observation.  Treat it as a dead tap so
            # online rollout can recover with another action rather than
            # entering a blank frame or crashing the evaluator.
            info["unavailable_target"] = str(dest)
            info["navigated_to"] = None
            return False
        self._goto(dest)
        self._apply_effect(effect)
        info["navigated_to"] = self._current_page
        return True

    def _page_has_observation_image(self, page_id: str) -> bool:
        pdata = self._pages.get(page_id)
        if not isinstance(pdata, dict):
            return False
        candidates: list[str] = []
        image = pdata.get("image")
        if image:
            candidates.append(str(image))
        for entry in pdata.get("state_images") or []:
            if isinstance(entry, dict) and entry.get("image"):
                candidates.append(str(entry["image"]))
        filled = pdata.get("filled_images") or {}
        if isinstance(filled, dict):
            candidates.extend(str(value) for value in filled.values() if value)
        base = self._dir_for(page_id)
        return bool(
            base
            and any((base / candidate).is_file() for candidate in candidates)
        )

    def _find_element_at(
        self,
        px: int,
        py: int,
        action_filter: tuple[str, ...] | None = None,
    ) -> dict | None:
        """Find a transition on the current page whose bbox contains (px,py)
        and whose action verb is in ``action_filter`` (empty string in the
        filter matches legacy entries with no ``action`` field)."""
        pdata = self._pages.get(self._current_page, {})
        for t in pdata.get("transitions", []):
            bbox = t.get("icon_bbox", [0, 0, 0, 0])
            if not point_in_bbox(px, py, bbox):
                continue
            if action_filter is None:
                return t
            verb = (t.get("action") or "").lower()
            if verb in action_filter:
                return t
        return None

    def _find_input_submit_transition(self) -> dict | None:
        """Pick a transition that represents 'submit the focused input'.

        If an input was explicitly focused via a prior `type` action, we use
        that element's transition. Otherwise, fall back to the first
        type/input transition on the page that has a target."""
        pdata = self._pages.get(self._current_page, {})
        if self._focused_input:
            for t in pdata.get("transitions", []):
                if t.get("target_element") == self._focused_input:
                    return t
        for t in pdata.get("transitions", []):
            if (t.get("action") or "").lower() in ("type", "input"):
                return t
        return None

    def _current_page_image(self) -> str | None:
        """Observation image for the current page, resolved against app state.

        Precedence: (1) a filled-input variant if an input on this page has
        been typed and the page declares `filled_images[input_id]`; (2) the
        first `state_images` entry whose `when` matches current state (toggle
        on/off, dropdown/selection states — the D7 fix); (3) the static
        `image`. All optional → legacy pages return the static image."""
        pid = self._current_page
        pdata = self._pages.get(pid, {})

        base = self._dir_for(pid)

        def _join(img: str) -> str:
            return str(base / img) if base else img

        filled = pdata.get("filled_images")
        if isinstance(filled, dict) and self._typed_text:
            for eid in reversed(list(self._typed_text.keys())):
                img = filled.get(eid)
                if img:
                    return _join(str(img))

        state_imgs = pdata.get("state_images")
        if isinstance(state_imgs, list):
            for entry in state_imgs:
                if isinstance(entry, dict) and self._state_matches(entry.get("when")):
                    img = entry.get("image")
                    if img:
                        return _join(str(img))

        return self.get_page_image_path(pid)

    @staticmethod
    def _summarize_response(response: str) -> str:
        """One-line action summary for the history string (training format)."""
        a = parse_action(response)
        t = a.get("type")
        if t == "tap":
            return "tap"
        if t == "long_press":
            return "long press"
        if t == "type":
            return f"type '{a.get('content', '')}'"
        if t == "swipe":
            return "swipe"
        if t == "press_enter":
            return "press enter"
        if t == "press_back":
            return "press back"
        if t == "press_home":
            return "press home"
        if t == "open_app":
            return f"open {a.get('app_name', '')}"
        if t == "complete":
            return "complete"
        return "tap"

    def _make_obs(self) -> dict[str, Any]:
        prompt_profile = normalize_prompt_profile()
        if prompt_profile == _ANDROIDWORLD_LEGACY_PROMPT_PROFILE:
            history_length = os.environ.get(
                "POLICY_HISTORY_LENGTH", str(_LEGACY_HISTORY_LENGTH)
            )
            instruction = legacy_user_instruction(
                self._task_desc,
                self._history,
                history_length=history_length,
            )
        else:
            # Reproduce the SFT single-turn prompt exactly:
            #   "Goal: <task> History: step1: tap X; step2: swipe up; ..."
            # Only actions the SFT logged carry a label-based `summary` (set in
            # step()); number them contiguously 1-based. " History: " is
            # omitted entirely when nothing is recorded.
            frags = [h["summary"] for h in self._history if h.get("summary")]
            if not frags:
                instruction = f"Goal: {self._task_desc}"
            else:
                steps = "; ".join(
                    f"step{i + 1}: {frag}" for i, frag in enumerate(frags)
                )
                instruction = f"Goal: {self._task_desc} History: {steps}"

        image_path = self._current_page_image() or ""
        transitions = self.get_page_transitions(self._current_page)

        # GiGPO needs a history-free identity for the simulator state.  A page
        # id alone is insufficient for stateful screens (toggle on/off, typed
        # input, focused field, ...), so hash a canonical JSON payload of the
        # state that can change action semantics or terminal correctness.  The
        # navigation stack is simulator state too: the same rendered page can
        # have a different Back destination depending on how it was reached.
        # Do
        # not include transcript history, turn, task, target, or done: two
        # rollouts at the same simulator state must share an anchor regardless
        # of how they arrived there.
        state_payload = {
            "page_id": self._current_page,
            "state": self._state,
            "typed_text": self._typed_text,
            "focused_input": self._focused_input,
            "navigation_stack": self._nav_stack,
        }
        canonical_state = json.dumps(
            state_payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        state_fingerprint = "appgen-state-v1:" + hashlib.sha256(
            canonical_state.encode("utf-8")
        ).hexdigest()

        return {
            "page_id": self._current_page,
            "state_fingerprint": state_fingerprint,
            "target_page": self._target_page,
            "image": image_path,
            "instruction": instruction,
            "transitions": transitions,
            "turn": self._turn,
            "done": self._done,
        }

    def save_env_meta(self, out_path: str | Path):
        meta = {
            "canvas_size": [self.canvas_w, self.canvas_h],
            "num_pages": len(self._pages),
            "num_edges": self._graph.number_of_edges(),
            "page_ids": list(self._pages.keys()),
            "root_page": self._root_page,
        }
        Path(out_path).write_text(json.dumps(meta, indent=2), encoding="utf-8")
