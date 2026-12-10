"""Swift plugin: multi-turn env step + rewards for mobile_use tool_call format.

Model output format::

    <tool_call>
    {"name": "mobile_use", "arguments": {"action": "tap", "coordinate": [540, 800]}}
    </tool_call>

Or with Qwen3 thinking::

    <think>
    I need to tap the Settings icon.
    </think>

    <tool_call>
    {"name": "mobile_use", "arguments": {"action": "tap", "coordinate": [540, 800]}}
    </tool_call>

All coordinates are 0-1000 normalized. ``_find_transition_by_coord`` handles
the normalization when ``COORD_MODE=normalized`` is set in the environment.

Registration: call ``register_plugins_mobile()`` before swift training starts.
"""
from __future__ import annotations

import json
import os
import re
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

from .swift_plugin import (
    _load_ui_structure,
    _find_transition_by_coord,
    _find_task,
    _get_image_dimensions,
)
from .history_format import element_label, step_fragment, append_step
from .launcher import (
    external_mountable_page_ids,
    namespace_external_page_state,
    neutralize_unmounted_external_transitions,
    resolve_launcher_output_dir,
    rewrite_external_transitions,
)
from .mobile_transcript import (
    MULTI_TURN,
    current_user_text,
    normalize_transcript_format,
    previous_user_text,
    strip_inline_history,
)


_MOBILE_TAP_COMPATIBLE_TRANSITION_ACTIONS = (
    "tap", "", "dropdown", "toggle", "checkbox", "scroll_find",
)

# ── Regex for parsing <tool_call> blocks ──────────────────────────────

_RE_TOOL_CALL = re.compile(
    r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL
)
_RE_THINK = re.compile(r"(<think>.*?</think>)", re.DOTALL)


# ── Cross-app mounting (in-memory, reference — no disk baking) ─────────
#
# The launcher wrapper records, on the primary app, every OTHER installed
# app it links to (``app.launcher.ext_app_pages[ext_id] = {app_id,
# output_dir, ...}``) plus an inert stub page ``ext_app_<id>`` that the
# primary graph points its icon taps at. ``_ui_xapp`` mounts each external
# app's REAL pages in-memory under a ``{app_id}::page_id`` namespace
# (rewriting internal targets so the sub-graph stays self-consistent) and
# re-points the primary icon tap from the inert stub to that app's real
# first page. Images for namespaced pages resolve against the external
# app's own ``images/`` dir via the returned ``page_dir`` map; primary pages
# keep resolving against ``env_dir``. This mirrors ``AppEnvironment.
# _mount_ext_apps`` so rollout, reward replay, and the env all agree.
# Nothing is written to disk (the prior symlink-baking approach cascaded);
# this is pure in-memory reference.

# env_dir -> {namespaced_pid: (external_output_dir, declared_image_path)}
_xapp_cache: dict[str, dict[str, tuple[str, str]]] = {}


def _inject_launcher_routes(ui: dict) -> None:
    """Expose the target app from every launcher chrome page.

    Drawer-mode fixtures keep the real target icon on ``app_drawer`` while an
    episode may begin on ``phone_home``. Discover the target route globally,
    then add ``open_app`` on every launcher page. A tap route is added only
    when that same page already contains a target-app icon geometry template;
    this avoids synthesizing invisible icons on phone_home.
    """
    app = ui.get("app") or {}
    launcher = app.get("launcher") or {}
    if not isinstance(launcher, dict):
        return
    app_root = str(launcher.get("app_root_page") or "").strip()
    if not app_root:
        return
    app_name = str(launcher.get("target_app_name") or app.get("name") or "").strip()
    pages = ui.get("pages") or {}
    if app_root not in pages:
        return

    launcher_pages = [
        page
        for page in pages.values()
        if isinstance(page, dict)
        and str(page.get("semantic_id") or "") in {"phone_home", "app_drawer"}
    ]
    global_target = next(
        (
            transition
            for page in launcher_pages
            for transition in page.get("transitions", [])
            if isinstance(transition, dict)
            and transition.get("target_page") == app_root
            and str(transition.get("action") or "").lower() in {"tap", "open_app"}
        ),
        None,
    )
    if global_target is None:
        return
    label = (
        global_target.get("target_element_label")
        or global_target.get("label")
        or app_name
    )

    for page in launcher_pages:
        transitions = page.setdefault("transitions", [])
        local_icon = next(
            (
                transition
                for transition in transitions
                if isinstance(transition, dict)
                and transition.get("target_page") == app_root
                and str(transition.get("action") or "").lower() in {"tap", "open_app"}
                and (transition.get("icon_bbox") or transition.get("action_coord"))
            ),
            None,
        )
        has_open = any(
            isinstance(transition, dict)
            and str(transition.get("action") or "").lower() == "open_app"
            and transition.get("target_page") == app_root
            for transition in transitions
        )
        if not has_open:
            transitions.append(
                {
                    "action": "open_app",
                    "target_page": app_root,
                    "label": label,
                    "target_element": global_target.get("target_element"),
                    "target_element_label": label,
                    "_launcher_injected": True,
                }
            )

        has_tap = any(
            isinstance(transition, dict)
            and str(transition.get("action") or "").lower() == "tap"
            and transition.get("target_page") == app_root
            for transition in transitions
        )
        if not has_tap and local_icon is not None:
            tap_transition = dict(local_icon)
            tap_transition["action"] = "tap"
            tap_transition["_launcher_injected"] = True
            transitions.append(tap_transition)


def _ui_xapp(env_dir: str) -> tuple[dict, dict[str, tuple[str, str]]]:
    """Load ``ui_structure.json`` (cached) with every linked external app's
    pages mounted in-memory under a ``{app_id}::`` namespace. Returns the ui
    dict and a ``page_dir`` map (namespaced_pid -> (ext_output_dir, image_rel))
    used by :func:`_img_path` to resolve cross-app images. Idempotent and
    cached per env_dir (the underlying ui dict from ``_load_ui_structure`` is
    itself cached and shared, so the mount runs at most once per env)."""
    ui = _load_ui_structure(env_dir)
    cached = _xapp_cache.get(env_dir)
    if cached is not None:
        return ui, cached

    # Add the tap-icon + open_app routes to app_root on the launcher chrome
    # pages (idempotent, in-memory) BEFORE the ext-app mount, so rollout / sparse
    # / dense all see "any natural app-entry opens the app".
    _inject_launcher_routes(ui)

    page_dir: dict[str, tuple[str, str]] = {}
    pages = ui.get("pages", {})
    primary_app = ui.get("app")
    if not isinstance(primary_app, dict):
        primary_app = {}
        ui["app"] = primary_app
    launcher = primary_app.get("launcher") or {}
    primary_initial_state = primary_app.get("initial_state")
    if not isinstance(primary_initial_state, dict):
        primary_initial_state = {}
        primary_app["initial_state"] = primary_initial_state
    ext_pages = launcher.get("ext_app_pages") or {}
    mounted_ext_ids: set[str] = set()
    if isinstance(ext_pages, dict):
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
                ext_ui = json.loads(uipath.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            ext_app = ext_ui.get("app") or {}
            ext_launcher = ext_app.get("launcher") or {}
            # The external app's REAL first page (pre-launcher root), not its
            # own phone_home wrapper — that's where a real launch lands.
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
                    primary_initial_state.setdefault(
                        f"{prefix}{key}", deepcopy(value)
                    )
            # Mount every page of the external app under the prefix, rewriting
            # all internal destinations so the sub-graph references its own
            # namespaced ids. Skip the external app's OWN launcher chrome
            # (phone_home / app_drawer / its ext_app_* stubs) — one level of
            # cross-app is enough; press_back crosses the boundary via the
            # nav stack instead.
            home_target = str((ui.get("app") or {}).get("root_page") or "")
            for raw_pid, pdata in ext_app_pages.items():
                pid = str(raw_pid)
                if pid not in mountable_page_ids:
                    continue
                npid = f"{prefix}{pid}"
                if npid in pages:
                    continue
                new_page = deepcopy(pdata)
                namespace_external_page_state(new_page, prefix)
                new_page["transitions"] = rewrite_external_transitions(
                    new_page.get("transitions", []),
                    prefix=prefix,
                    mountable_page_ids=mountable_page_ids,
                    home_target=home_target,
                    state_prefix=prefix,
                )
                pages[npid] = new_page
                page_dir[npid] = (
                    out_dir,
                    str(new_page.get("image") or f"images/{pid}.png"),
                )

            # Re-point the primary launcher icon: every transition that
            # targeted the inert ``ext_app_<id>`` stub now lands on the
            # external app's real first page.
            dest = f"{prefix}{ext_root}"
            for pdata in pages.values():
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
            pages,
            {str(ext_id) for ext_id in ext_pages} - mounted_ext_ids,
        )

    _xapp_cache[env_dir] = page_dir
    return ui, page_dir


def _img_path(env_dir: str, page_dir: dict, pid: str) -> str:
    """On-disk image path for a (possibly cross-app namespaced) page id.
    Namespaced pages resolve against their own app's ``images/`` dir; primary
    pages resolve against ``env_dir/images``."""
    info = page_dir.get(pid)
    if info:
        out_dir, image_rel = info
        return str(Path(out_dir) / image_rel)
    return str(Path(env_dir) / "images" / f"{pid}.png")


def _imaged(env_dir: str, page_dir: dict, pid: str) -> bool:
    """True if a page has a rendered image on disk. Pages whose image is
    missing (e.g. an unmounted ext stub) are unreachable no-ops so rollout and
    reward replay agree."""
    return os.path.exists(_img_path(env_dir, page_dir, pid))


def _rollout_goto(inp: dict, env_dir: str, page_dir: dict, target_pid: str,
                  *, push: bool = True) -> bool:
    """Advance the rollout to ``target_pid`` iff its image exists on disk,
    updating ``inp['curr_page']`` and the served image. Forward navigations
    push the page we leave onto ``inp['_nav_stack']`` (mirrors
    ``AppEnvironment._goto``) so ``press_back`` can pop it — this is what lets
    press_back cross an app boundary back to the launcher. Returns True iff the
    page actually changed."""
    if not target_pid:
        return False
    new_path = _img_path(env_dir, page_dir, target_pid)
    if not os.path.exists(new_path):
        return False
    if push:
        inp.setdefault("_nav_stack", []).append(inp.get("curr_page"))
    inp["images"] = [{"bytes": None, "path": new_path}]
    inp["curr_page"] = target_pid
    return True


def _rollout_back(inp: dict, env_dir: str, page_dir: dict,
                  declared_target: str, home_target: str = "") -> bool:
    """Apply Back with an explicit external-app boundary.

    From a mounted external app, one Back returns to the primary launcher and
    clears that app's history.  Otherwise it pops ordinary in-app history and
    falls back to the page's declared Back transition.  Never pushes.
    """
    current = str(inp.get("curr_page") or "")
    stack = inp.setdefault("_nav_stack", [])
    if (current in page_dir or "::" in current) and home_target:
        stack.clear()
        return _rollout_goto(
            inp, env_dir, page_dir, home_target, push=False
        )
    while stack:
        prev = stack.pop()
        if prev and _rollout_goto(inp, env_dir, page_dir, prev, push=False):
            return True
    if declared_target:
        return _rollout_goto(inp, env_dir, page_dir, declared_target, push=False)
    return False


def _rollout_home(inp: dict, env_dir: str, page_dir: dict,
                  home_target: str) -> bool:
    """Return to the primary launcher without leaving an app in Back history."""
    inp.setdefault("_nav_stack", []).clear()
    if not home_target:
        return False
    return _rollout_goto(inp, env_dir, page_dir, home_target, push=False)


def _mobile_state_cmp(current: Any, expected: Any) -> bool:
    if isinstance(expected, dict):
        for operator, rhs in expected.items():
            try:
                if operator in (">", "gt") and not (current > rhs):
                    return False
                if operator in (">=", "gte") and not (current >= rhs):
                    return False
                if operator in ("<", "lt") and not (current < rhs):
                    return False
                if operator in ("<=", "lte") and not (current <= rhs):
                    return False
                if operator in ("==", "eq") and not (current == rhs):
                    return False
                if operator in ("!=", "ne") and not (current != rhs):
                    return False
            except TypeError:
                return False
        return True
    return current == expected


def _mobile_state_matches(state: dict[str, Any], when: Any) -> bool:
    if not when or not isinstance(when, dict):
        return True
    return all(
        _mobile_state_cmp(state.get(key), expected)
        for key, expected in when.items()
    )


def _mobile_page_image_path(
    env_dir: str,
    page_dir: dict,
    page_id: str,
    pages: dict,
    state: dict[str, Any],
) -> str:
    """Select a state-aware observation image like AppGenEnv."""
    page = pages.get(page_id) or {}
    base = Path(page_dir[page_id][0]) if page_id in page_dir else Path(env_dir)
    state_images = page.get("state_images")
    if isinstance(state_images, list):
        for entry in state_images:
            if not isinstance(entry, dict):
                continue
            if not _mobile_state_matches(state, entry.get("when")):
                continue
            image = str(entry.get("image") or "").strip()
            candidate = base / image if image else None
            if candidate is not None and candidate.is_file():
                return str(candidate)
    return _img_path(env_dir, page_dir, page_id)


def _mobile_apply_effect(state: dict[str, Any], effect: Any) -> None:
    if not effect or not isinstance(effect, dict):
        return
    for key, value in effect.items():
        if isinstance(value, dict) and "+" in value:
            state[key] = (state.get(key, 0) or 0) + value["+"]
        elif isinstance(value, dict) and "-" in value:
            state[key] = (state.get(key, 0) or 0) - value["-"]
        else:
            state[key] = value


def _mobile_resolve_transition(
    transition: dict[str, Any], state: dict[str, Any]
) -> tuple[str, dict]:
    branches = transition.get("branches")
    if not (isinstance(branches, list) and branches):
        return (
            str(transition.get("target_page") or ""),
            transition.get("set") or {},
        )
    for branch in branches:
        if (
            isinstance(branch, dict)
            and _mobile_state_matches(state, branch.get("when"))
        ):
            return str(branch.get("target_page") or ""), branch.get("set") or {}
    return "", {}


def _rollout_transition(
    inp: dict,
    env_dir: str,
    page_dir: dict,
    transition: dict[str, Any],
    state: dict[str, Any],
    *,
    pages: dict | None = None,
    explicit_target: str | None = None,
) -> bool:
    if explicit_target is None:
        target, effect = _mobile_resolve_transition(transition, state)
    else:
        target, effect = explicit_target, transition.get("set") or {}
    if not target or not _rollout_goto(inp, env_dir, page_dir, target):
        return False
    _mobile_apply_effect(state, effect)
    if isinstance(pages, dict):
        state_image = _mobile_page_image_path(
            env_dir, page_dir, target, pages, state
        )
        if os.path.isfile(state_image):
            inp["images"] = [{"bytes": None, "path": state_image}]
    return True


# ── Parsing helpers ───────────────────────────────────────────────────

def _parse_action(text: str) -> dict | None:
    """Parse mobile_use tool call from model output. Returns arguments dict or None."""
    m = _RE_TOOL_CALL.search(text)
    if not m:
        return None
    try:
        data = json.loads(m.group(1))
        args = data.get("arguments", {})
    except (json.JSONDecodeError, AttributeError):
        return None
    # mobile_use spec (prompt + SFT data) uses "click" / "system_button"; the
    # reward/replay code path keys on legacy names ("tap" / "press_*").
    # Normalize so transitions are matched correctly.
    if isinstance(args, dict):
        act = args.get("action")
        if act == "click":
            args["action"] = "tap"
        elif act == "system_button":
            btn = str(args.get("button", "")).lower()
            args["action"] = {
                "back": "press_back",
                "home": "press_home",
                "enter": "press_enter",
                "menu": "press_menu",
            }.get(btn, act)
    return args


def _truncate_action(text: str) -> str:
    """Truncate to first valid <tool_call>...</tool_call> block.

    Preserves any ``<think>...</think>`` prefix before the tool call.
    """
    m = re.search(r"<tool_call>.*?</tool_call>", text, re.DOTALL)
    if m:
        prefix = text[: m.start()]
        think_m = _RE_THINK.search(prefix)
        if think_m:
            return think_m.group(1) + "\n\n" + m.group(0)
        return m.group(0)
    return text


# ── History helpers ───────────────────────────────────────────────────

def _action_description(args: dict) -> str:
    """Build a human-readable one-liner for a parsed action."""
    action = args.get("action", "unknown")
    if action in ("tap", "long_press"):
        coord = args.get("coordinate", [])
        if len(coord) == 2:
            return f"{action} ({coord[0]},{coord[1]})"
        return action
    if action == "swipe":
        direction = args.get("direction", "unknown")
        coord = args.get("coordinate", [])
        if len(coord) == 2:
            return f"swipe {direction} at ({coord[0]},{coord[1]})"
        return f"swipe {direction}"
    if action == "type":
        return f"type '{args.get('text', '')}'"
    if action in ("press_back", "press_home", "press_enter"):
        return action.replace("_", " ")
    if action == "terminate":
        return f"terminate ({args.get('status', 'unknown')})"
    if action == "answer":
        return f"answer '{args.get('text', '')[:30]}'"
    if action == "wait":
        return "wait"
    if action == "drag":
        sc = args.get("start_coordinate", [])
        ec = args.get("end_coordinate", [])
        return f"drag ({sc})->({ec})"
    return action


# Print the first few populated inline-History user turns so the rollout's
# SFT-parity prompt is visible in the console (sanity check); self-limits.
_HIST_EXAMPLE_COUNT = 0


def _append_history_mobile(
    inp: dict,
    user_idx: int,
    args: dict | None,
    *,
    same_page: bool = False,
    label: str | None = None,
    direction: str | None = None,
) -> dict:
    """Append a new user turn after the latest assistant action.

    ``APPGEN_TRANSCRIPT_FORMAT=multi_turn`` uses a transcript-style prompt:
    previous assistant turns remain in ``messages``, previous user turns are
    collapsed to a screen-info placeholder, and the newest user turn contains
    only ``<image> Goal: ...``. The legacy path appends the latest action to an
    inline label-based History string and adds a new user turn, reproducing the
    SFT prompt format

        ``<image> Goal: {goal} History: step1: tap X; step2: swipe up; ...``

    The model was SFT'd single-turn on this exact string (see
    :mod:`src.history_format`); the newest user turn must therefore be
    self-contained (carry the full inline history) or the model cannot see its
    own past actions and repeats / dead-taps. ``label`` (for tap/long_press)
    and ``direction`` (for swipe) come from the matched transition resolved by
    the caller; everything else derives from ``args``.

    Only the newest user message carries the ``<image>`` tag; earlier ones are
    stripped so the conversation always has exactly one image placeholder.
    """
    user_content = inp["messages"][user_idx]["content"]
    transcript_format = normalize_transcript_format(
        os.environ.get("APPGEN_TRANSCRIPT_FORMAT")
        or os.environ.get("MT_RL_TRANSCRIPT_FORMAT")
        or "inline_history"
    )

    # Prior inline history (text after " History: ") + clean base goal (which
    # still carries its "Goal:" prefix, matching the SFT/rollout seed turn).
    base_raw, _, prior_history = user_content.partition(" History: ")
    base_goal = re.sub(r"<image>\s*", "", base_raw).strip()
    task_desc = inp.get("task") or strip_inline_history(base_goal).removeprefix("Goal:").strip()

    # This action's fragment (None for actions the SFT never logged in History,
    # e.g. press_back/press_home/drag/wait — prior history then stays unchanged).
    action = (args or {}).get("action", "")
    frag = step_fragment(
        action,
        label=label,
        direction=direction,
        text=(args or {}).get("text"),
        app=(args or {}).get("text"),
    )
    new_history = append_step(prior_history, frag)

    # Strip <image> from previous user message (keep exactly one image).
    inp["messages"][user_idx]["content"] = re.sub(
        r"<image>\s*", "", inp["messages"][user_idx]["content"]
    )

    # Compact PAST assistant turns: drop their <think> chain-of-thought,
    # keeping only the <tool_call> action. The agent's state is its prior
    # ACTIONS, not its verbose reasoning; retaining <think> from every turn
    # was the dominant driver of context growth and made long-horizon tasks
    # overflow the model context (the crash that silently dropped hard-env
    # training rounds). Only already-completed assistant messages are
    # compacted — the freshly generated/scored turn keeps its full content.
    if os.environ.get("MT_RL_STRIP_PAST_THINK", "1") == "1":
        for _m in inp["messages"]:
            if _m.get("role") == "assistant" and "<think>" in _m.get("content", ""):
                _m["content"] = re.sub(
                    r"<think>.*?</think>\s*", "", _m["content"], flags=re.DOTALL
                ).strip()

    if transcript_format == MULTI_TURN:
        inp["messages"][user_idx]["content"] = previous_user_text(task_desc)
        inp["messages"].append({
            "role": "user",
            "content": current_user_text(task_desc),
        })
        return inp

    # New user turn: inline History reproduces the SFT single-turn format; the
    # " History: " prefix is omitted entirely when there is no history yet.
    if new_history:
        new_content = f"<image> {base_goal} History: {new_history}"
    else:
        new_content = f"<image> {strip_inline_history(base_goal)}"
    global _HIST_EXAMPLE_COUNT
    if new_history and _HIST_EXAMPLE_COUNT < 3:
        _HIST_EXAMPLE_COUNT += 1
        print(f"[hist-example] {new_content[:500]}", flush=True)
    inp["messages"].append({"role": "user", "content": new_content})
    return inp


# ── Trajectory saving (reuse lock from swift_plugin) ─────────────────

def _save_trajectory_mobile(inp: dict) -> None:
    traj_dir = os.environ.get("GRPO_TRAJECTORY_DIR")
    if not traj_dir:
        return
    traj = inp.get("_trajectory", [])
    if not traj:
        return

    from .swift_plugin import _get_trajectory_lock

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

    entry = {
        "env_dir": env_dir,
        "env_id": inp.get("env_id", ""),
        "task": inp.get("task", ""),
        "start_page": inp.get("start_page", ""),
        "target_page": inp.get("target_page", ""),
        "final_page": inp.get("curr_page", ""),
        "success": inp.get("curr_page", "") == inp.get("target_page", ""),
        "num_turns": len(traj),
        "trajectory": traj,
    }
    if ground_truth:
        entry["ground_truth"] = ground_truth

    traj_path = Path(traj_dir) / "trajectories_mobile.jsonl"
    lock = _get_trajectory_lock()
    with lock:
        with open(traj_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


# ── Multi-turn plugin ────────────────────────────────────────────────

def appgen_multi_turn_mobile(inputs: List[Dict]) -> List[Dict]:
    """Swift multi_turn_func plugin for appgen environments (mobile_use format).

    Each input dict must contain:
      - ``messages``: conversation so far (system? + user + assistant)
      - ``images``: ``[{"bytes": None, "path": "..."}]``
      - ``env_dir``: path to the appgen env directory

    The function:
      1. Parses the agent's last ``<tool_call>`` action
      2. Looks up the transition in that env's ``ui_structure.json``
      3. Updates the image to the next page (or marks finished)
      4. Appends the action to the history in the user message
    """
    outputs = []
    global_max_turns = int(os.environ.get("MT_RL_MAX_TURNS", "12"))
    turn_slack = int(os.environ.get("MT_RL_TURN_SLACK", "10"))

    for inp in inputs:
        inp["finished"] = False
        if "_trajectory" not in inp:
            inp["_trajectory"] = []
        # Per-task turn budget: the task's optimal path length + recovery slack,
        # so long tasks get enough turns to complete and short ones aren't padded.
        pl = inp.get("path_length")
        max_turns = (int(pl) + turn_slack) if pl else global_max_turns
        env_dir = inp.get("env_dir", "")
        curr_content = inp["messages"][-1]["content"]
        # Track the current page explicitly. Cross-app pages are namespaced
        # ``app_id::pid`` and their served image filename cannot carry the
        # namespace, so the image stem is NOT a reliable page id. First turn:
        # seed from the primary start-page image stem.
        page_before = inp.get("curr_page") or Path(inp["images"][0]["path"]).stem
        inp["curr_page"] = page_before

        # Truncate junk after </tool_call>
        truncated = _truncate_action(curr_content)
        if truncated != curr_content:
            inp["messages"][-1]["content"] = truncated
            curr_content = truncated

        # Override finish_reason='length' so multi-turn can continue
        if inp.get("finish_reason") == "length":
            inp["finish_reason"] = "stop"

        # Find the LAST user message
        user_idx = 0
        for i in range(len(inp["messages"]) - 1, -1, -1):
            if inp["messages"][i]["role"] == "user":
                user_idx = i
                break

        user_content = inp["messages"][user_idx]["content"]

        # Parse action
        args = _parse_action(curr_content)
        action_type = args.get("action", "") if args else ""

        # --- terminate action ---
        if action_type == "terminate":
            inp["finished"] = True
            inp["curr_page"] = page_before
            inp["finish_reason"] = "stop"
            inp["_trajectory"].append({
                "action": "terminate",
                "status": args.get("status", "unknown") if args else "unknown",
                "page_before": page_before,
                "page_after": page_before,
                "transition": "finish",
            })
            _save_trajectory_mobile(inp)
            outputs.append(deepcopy(inp))
            continue

        # --- check max turns ---
        # The training user message is goal-only, so use assistant messages as
        # the completed-turn counter.
        num_turns = sum(1 for m in inp["messages"] if m["role"] == "assistant")
        if num_turns >= max_turns:
            inp["finished"] = True
            inp["curr_page"] = page_before
            inp["finish_reason"] = "stop"
            inp["_trajectory"].append({
                "action": action_type or curr_content[:100],
                "page_before": page_before,
                "page_after": page_before,
                "transition": "max_turns",
            })
            _save_trajectory_mobile(inp)
            outputs.append(deepcopy(inp))
            continue

        # --- no valid parse: treat as invalid action, stay on page ---
        if args is None or not action_type:
            inp["_trajectory"].append({
                "action": "invalid",
                "page_before": page_before,
                "page_after": page_before,
                "raw": curr_content[:150],
            })
            inp = _append_history_mobile(inp, user_idx, args, same_page=True)
            outputs.append(deepcopy(inp))
            continue

        # --- load env (with cross-app pages mounted in-memory) ---
        try:
            ui, page_dir = _ui_xapp(env_dir)
        except Exception as e:
            print(f"[appgen_multi_turn_mobile] WARNING: cannot load env '{env_dir}': {e}")
            inp["_trajectory"].append({
                "action": action_type,
                "page_before": page_before,
                "page_after": page_before,
                "hit": False,
            })
            inp = _append_history_mobile(inp, user_idx, args, same_page=True)
            outputs.append(deepcopy(inp))
            continue

        curr_image_path = inp["images"][0]["path"]
        curr_page_id = page_before
        pages = ui.get("pages", {})
        page_data = pages.get(curr_page_id, {})
        transitions = page_data.get("transitions", [])
        home_target = str((ui.get("app") or {}).get("root_page") or "")
        state = inp.get("_app_state")
        if not isinstance(state, dict):
            ui_initial = (ui.get("app") or {}).get("initial_state")
            state = deepcopy(ui_initial) if isinstance(ui_initial, dict) else {}
            task_initial = inp.get("initial_state")
            if isinstance(task_initial, dict):
                # Task state overrides primary keys but must not discard the
                # namespaced initial states mounted for external apps.
                state.update(deepcopy(task_initial))
            inp["_app_state"] = state

        hit = None

        # --- tap / long_press ---
        if action_type in ("tap", "long_press"):
            coord = args.get("coordinate", [])
            input_hit = None
            if len(coord) == 2:
                tap_x, tap_y = int(coord[0]), int(coord[1])
                verbs = (
                    ("long_press",) if action_type == "long_press"
                    else _MOBILE_TAP_COMPATIBLE_TRANSITION_ACTIONS
                )
                filtered = [
                    t for t in transitions
                    if (t.get("action") or "").lower() in verbs
                ]
                hit = _find_transition_by_coord(
                    filtered, tap_x, tap_y, curr_image_path
                )

                if hit:
                    _rollout_transition(
                        inp,
                        env_dir,
                        page_dir,
                        hit,
                        state,
                        pages=pages,
                    )
                elif action_type == "tap":
                    # Maybe tapped on an input field: focus only
                    input_hit = _find_transition_by_coord(
                        [t for t in transitions if (t.get("action") or "").lower() in ("type", "input")],
                        tap_x, tap_y, curr_image_path,
                    )
                    if input_hit:
                        inp["_focused_input"] = input_hit.get("target_element", "")

            page_after = inp.get("curr_page")
            inp["_trajectory"].append({
                "action": action_type,
                "page_before": page_before,
                "page_after": page_after,
                "hit": hit is not None,
                "coords": list(args.get("coordinate", [])),
            })
            # SFT-format history label = the element the rollout credited (or
            # the focused input field); a dead tap (no hit) -> step_fragment
            # falls back to "tap screen" so the model still records the action.
            tap_label = (
                element_label(hit) if hit
                else element_label(input_hit) if input_hit
                else None
            )
            inp = _append_history_mobile(
                inp,
                user_idx,
                args,
                same_page=(page_after == page_before),
                label=tap_label,
            )
            outputs.append(deepcopy(inp))
            continue

        # --- swipe ---
        if action_type == "swipe":
            direction = args.get("direction", "")
            coord = args.get("coordinate", [])
            swipe_ts = [
                t for t in transitions
                if (t.get("action") or "").lower() == "swipe"
            ]

            if len(coord) == 2 and swipe_ts:
                sx, sy = int(coord[0]), int(coord[1])
                hit = _find_transition_by_coord(
                    swipe_ts, sx, sy, curr_image_path
                )
            elif swipe_ts:
                # No coordinate provided: pick first swipe transition
                hit = swipe_ts[0]

            if hit:
                _rollout_transition(
                    inp,
                    env_dir,
                    page_dir,
                    hit,
                    state,
                    pages=pages,
                )

            page_after = inp.get("curr_page")
            inp["_trajectory"].append({
                "action": "swipe",
                "direction": direction,
                "page_before": page_before,
                "page_after": page_after,
                "hit": hit is not None,
                "coords": list(coord) if coord else [],
            })
            # SFT history used the transition's swipe_direction; fall back to the
            # model-emitted direction (step_fragment defaults to "up" if empty).
            swipe_dir = ((hit or {}).get("swipe_direction") or direction)
            inp = _append_history_mobile(
                inp,
                user_idx,
                args,
                same_page=(page_after == page_before),
                direction=swipe_dir,
            )
            outputs.append(deepcopy(inp))
            continue

        # --- type ---
        if action_type == "type":
            typed_text = args.get("text", "")
            inp["_typed_text"] = typed_text
            inp["_trajectory"].append({
                "action": "type",
                "text": typed_text,
                "page_before": page_before,
                "page_after": page_before,
            })
            inp = _append_history_mobile(inp, user_idx, args, same_page=True)
            outputs.append(deepcopy(inp))
            continue

        # --- press_enter ---
        if action_type == "press_enter":
            input_t = None
            for t in transitions:
                if (t.get("action") or "").lower() in ("type", "input", "press_enter"):
                    input_t = t
                    break
            if input_t:
                typed_text = inp.get("_typed_text", "").lower()
                match_kw = (input_t.get("match_content") or "").lower()
                fallback = input_t.get("fallback_page")
                if match_kw and fallback and match_kw not in typed_text:
                    target_pid = fallback
                    _rollout_transition(
                        inp,
                        env_dir,
                        page_dir,
                        input_t,
                        state,
                        pages=pages,
                        explicit_target=target_pid,
                    )
                elif match_kw and input_t.get("target_page"):
                    _rollout_transition(
                        inp,
                        env_dir,
                        page_dir,
                        input_t,
                        state,
                        pages=pages,
                        explicit_target=str(input_t["target_page"]),
                    )
                else:
                    _rollout_transition(
                        inp,
                        env_dir,
                        page_dir,
                        input_t,
                        state,
                        pages=pages,
                    )
                inp.pop("_typed_text", None)

            page_after = inp.get("curr_page")
            inp["_trajectory"].append({
                "action": "press_enter",
                "page_before": page_before,
                "page_after": page_after,
                "hit": page_after != page_before,
            })
            inp = _append_history_mobile(
                inp, user_idx, args, same_page=(page_after == page_before)
            )
            outputs.append(deepcopy(inp))
            continue

        # --- press_back ---
        if action_type == "press_back":
            press_back_ts = [
                t for t in transitions
                if (t.get("action") or "").lower() == "press_back"
            ]
            declared, _ = (
                _mobile_resolve_transition(press_back_ts[0], state)
                if press_back_ts else ("", {})
            )
            _rollout_back(
                inp, env_dir, page_dir, declared, home_target=home_target
            )

            page_after = inp.get("curr_page")
            inp["_trajectory"].append({
                "action": "press_back",
                "page_before": page_before,
                "page_after": page_after,
                "hit": page_after != page_before,
            })
            inp = _append_history_mobile(
                inp, user_idx, args, same_page=(page_after == page_before)
            )
            outputs.append(deepcopy(inp))
            continue

        # --- press_home ---
        if action_type == "press_home":
            _rollout_home(inp, env_dir, page_dir, home_target)

            page_after = inp.get("curr_page")
            inp["_trajectory"].append({
                "action": "press_home",
                "page_before": page_before,
                "page_after": page_after,
                "hit": page_after != page_before,
            })
            inp = _append_history_mobile(
                inp, user_idx, args, same_page=(page_after == page_before)
            )
            outputs.append(deepcopy(inp))
            continue

        # --- open_app ---
        # Launch another app from the launcher (phone_home / app_drawer). The
        # cross-app mount has already re-pointed the matching open_app
        # transition from its inert ``ext_app_<id>`` stub to the external app's
        # real (namespaced) first page, so this navigates INTO that app.
        if action_type == "open_app":
            name = str(
                args.get("text") or args.get("app_name") or ""
            ).lower()
            open_ts = [
                t for t in transitions
                if (t.get("action") or "").lower() == "open_app"
            ]
            chosen = _choose_open_app_transition(open_ts, name)
            if chosen:
                _rollout_transition(
                    inp,
                    env_dir,
                    page_dir,
                    chosen,
                    state,
                    pages=pages,
                )
            page_after = inp.get("curr_page")
            inp["_trajectory"].append({
                "action": "open_app",
                "app": name,
                "page_before": page_before,
                "page_after": page_after,
                "hit": page_after != page_before,
            })
            inp = _append_history_mobile(
                inp, user_idx, args, same_page=(page_after == page_before)
            )
            outputs.append(deepcopy(inp))
            continue

        # --- drag ---
        if action_type == "drag":
            start_coord = args.get("start_coordinate", [])
            end_coord = args.get("end_coordinate", [])
            # Treat drag like swipe: check start coordinate against swipe transitions
            swipe_ts = [
                t for t in transitions
                if (t.get("action") or "").lower() == "swipe"
            ]
            if len(start_coord) == 2 and swipe_ts:
                sx, sy = int(start_coord[0]), int(start_coord[1])
                hit = _find_transition_by_coord(
                    swipe_ts, sx, sy, curr_image_path
                )
            elif swipe_ts:
                hit = swipe_ts[0]

            if hit:
                _rollout_transition(
                    inp,
                    env_dir,
                    page_dir,
                    hit,
                    state,
                    pages=pages,
                )

            page_after = inp.get("curr_page")
            inp["_trajectory"].append({
                "action": "drag",
                "page_before": page_before,
                "page_after": page_after,
                "hit": hit is not None,
                "start_coord": list(start_coord),
                "end_coord": list(end_coord),
            })
            inp = _append_history_mobile(
                inp, user_idx, args, same_page=(page_after == page_before)
            )
            outputs.append(deepcopy(inp))
            continue

        # --- wait / answer / other ---
        # These do not change the page
        inp["_trajectory"].append({
            "action": action_type,
            "page_before": page_before,
            "page_after": page_before,
        })
        inp = _append_history_mobile(inp, user_idx, args, same_page=True)
        outputs.append(deepcopy(inp))

    return outputs


# ── Replay function ──────────────────────────────────────────────────

_replay_debug_count_mobile = 0


def _replay_navigation_mobile(
    env_dir: str,
    start_page: str,
    messages: list[dict],
    debug: bool = False,
) -> str:
    """Replay assistant actions from messages to determine the final page.

    Walks through all assistant messages, parses each ``<tool_call>`` action,
    and updates the current page based on transitions in ui_structure.json.
    """
    try:
        ui, page_dir = _ui_xapp(env_dir)
    except Exception:
        return start_page

    curr_page = start_page
    pages = ui.get("pages", {})
    home_target = str((ui.get("app") or {}).get("root_page") or "")
    typed_text = ""
    declared_initial = (ui.get("app") or {}).get("initial_state")
    state = deepcopy(declared_initial) if isinstance(
        declared_initial, dict
    ) else {}
    # Nav stack mirrors the rollout (and AppEnvironment): forward navigations
    # push the page we leave, press_back pops it. This is what makes a
    # press_back cross an app boundary back to the launcher.
    nav_stack: list[str] = []

    def _advance_transition(
        transition: dict[str, Any],
        explicit_target: str | None = None,
        *,
        push: bool = True,
    ) -> bool:
        nonlocal curr_page
        if explicit_target is None:
            target, effect = _mobile_resolve_transition(transition, state)
        else:
            target, effect = explicit_target, transition.get("set") or {}
        if not target or not _imaged(env_dir, page_dir, target):
            return False
        if push:
            nav_stack.append(curr_page)
        curr_page = target
        _mobile_apply_effect(state, effect)
        return True

    for msg in messages:
        if msg["role"] != "assistant":
            continue
        content = msg["content"]
        args = _parse_action(content)
        if args is None:
            if debug:
                print(f"    [replay_mobile] no parse: {content[:80]}")
            continue

        action_type = args.get("action", "")

        # --- tap / long_press ---
        if action_type in ("tap", "long_press"):
            coord = args.get("coordinate", [])
            if len(coord) == 2:
                tap_x, tap_y = int(coord[0]), int(coord[1])
                verbs = (
                    ("long_press",) if action_type == "long_press"
                    else _MOBILE_TAP_COMPATIBLE_TRANSITION_ACTIONS
                )
                page_data = pages.get(curr_page, {})
                transitions = page_data.get("transitions", [])
                filtered = [
                    t for t in transitions
                    if (t.get("action") or "").lower() in verbs
                ]
                image_path = _img_path(env_dir, page_dir, curr_page)
                hit = _find_transition_by_coord(filtered, tap_x, tap_y, image_path)
                old = curr_page
                if hit:
                    _advance_transition(hit)
                if debug:
                    print(
                        f"    [replay_mobile] {action_type}({tap_x},{tap_y}) "
                        f"{'HIT' if hit else 'MISS'} {old}->{curr_page}"
                    )
            continue

        # --- swipe ---
        if action_type == "swipe":
            coord = args.get("coordinate", [])
            page_data = pages.get(curr_page, {})
            transitions = page_data.get("transitions", [])
            swipe_ts = [
                t for t in transitions
                if (t.get("action") or "").lower() == "swipe"
            ]
            hit = None
            if len(coord) == 2 and swipe_ts:
                sx, sy = int(coord[0]), int(coord[1])
                image_path = _img_path(env_dir, page_dir, curr_page)
                hit = _find_transition_by_coord(swipe_ts, sx, sy, image_path)
            elif swipe_ts:
                hit = swipe_ts[0]
            old = curr_page
            if hit:
                _advance_transition(hit)
            if debug:
                print(
                    f"    [replay_mobile] swipe "
                    f"{'HIT' if hit else 'MISS'} {old}->{curr_page}"
                )
            continue

        # --- drag ---
        if action_type == "drag":
            start_coord = args.get("start_coordinate", [])
            page_data = pages.get(curr_page, {})
            transitions = page_data.get("transitions", [])
            swipe_ts = [
                t for t in transitions
                if (t.get("action") or "").lower() == "swipe"
            ]
            hit = None
            if len(start_coord) == 2 and swipe_ts:
                sx, sy = int(start_coord[0]), int(start_coord[1])
                image_path = _img_path(env_dir, page_dir, curr_page)
                hit = _find_transition_by_coord(swipe_ts, sx, sy, image_path)
            elif swipe_ts:
                hit = swipe_ts[0]
            old = curr_page
            if hit:
                _advance_transition(hit)
            if debug:
                print(
                    f"    [replay_mobile] drag "
                    f"{'HIT' if hit else 'MISS'} {old}->{curr_page}"
                )
            continue

        # --- type ---
        if action_type == "type":
            typed_text = args.get("text", "")
            if debug:
                print(f"    [replay_mobile] type('{typed_text}') stay={curr_page}")
            continue

        # --- press_enter ---
        if action_type == "press_enter":
            page_data = pages.get(curr_page, {})
            transitions = page_data.get("transitions", [])
            input_t = None
            for t in transitions:
                if (t.get("action") or "").lower() in ("type", "input", "press_enter"):
                    input_t = t
                    break
            old = curr_page
            if input_t:
                match_kw = (input_t.get("match_content") or "").lower()
                fallback = input_t.get("fallback_page")
                if match_kw and fallback and match_kw not in typed_text.lower():
                    target = fallback
                    _advance_transition(input_t, str(target))
                elif match_kw and input_t.get("target_page"):
                    _advance_transition(
                        input_t, str(input_t["target_page"])
                    )
                else:
                    _advance_transition(input_t)
            if debug:
                print(
                    f"    [replay_mobile] press_enter typed='{typed_text}' "
                    f"{old}->{curr_page}"
                )
            typed_text = ""
            continue

        # --- press_back ---
        if action_type == "press_back":
            page_data = pages.get(curr_page, {})
            transitions = page_data.get("transitions", [])
            back_ts = [
                t for t in transitions
                if (t.get("action") or "").lower() == "press_back"
            ]
            old = curr_page
            popped = False
            if ((curr_page in page_dir or "::" in curr_page)
                    and home_target
                    and _imaged(env_dir, page_dir, home_target)):
                nav_stack.clear()
                curr_page = home_target
                popped = True
            else:
                while nav_stack:
                    prev = nav_stack.pop()
                    if prev and _imaged(env_dir, page_dir, prev):
                        curr_page = prev
                        popped = True
                        break
            if not popped and back_ts:
                popped = _advance_transition(back_ts[0], push=False)
            if debug:
                print(
                    f"    [replay_mobile] press_back "
                    f"{'HIT' if popped else 'MISS'} {old}->{curr_page}"
                )
            continue

        # --- press_home ---
        if action_type == "press_home":
            old = curr_page
            hit_home = bool(
                home_target and _imaged(env_dir, page_dir, home_target)
            )
            if hit_home:
                nav_stack.clear()
                curr_page = home_target
            if debug:
                print(
                    f"    [replay_mobile] press_home "
                    f"{'HIT' if hit_home else 'MISS'} {old}->{curr_page}"
                )
            continue

        # --- open_app ---
        if action_type == "open_app":
            name = args.get("text") or args.get("app_name") or ""
            page_data = pages.get(curr_page, {})
            transitions = page_data.get("transitions", [])
            open_ts = [
                t for t in transitions
                if (t.get("action") or "").lower() == "open_app"
            ]
            nl = str(name).lower()
            chosen = _choose_open_app_transition(open_ts, nl)
            old = curr_page
            if chosen:
                _advance_transition(chosen)
            if debug:
                print(
                    f"    [replay_mobile] open_app('{name}') "
                    f"{'HIT' if chosen else 'MISS'} {old}->{curr_page}"
                )
            continue

        # --- terminate ---
        if action_type == "terminate":
            if debug:
                print(f"    [replay_mobile] terminate status={args.get('status')}")
            break

        # --- wait / answer / other: no page change ---
        if debug:
            print(f"    [replay_mobile] {action_type} stay={curr_page}")

    return curr_page


# ── A2B reward ────────────────────────────────────────────────────────


class AppGenA2BMobile:
    """Sparse A2B reward for appgen multi-env training (mobile_use format).

    reward = 1.0 if the agent calls terminate(status="success") on the
    target page, else 0.0.
    """

    def __call__(
        self,
        completions: List[str],
        **kwargs,
    ) -> List[float]:
        global _replay_debug_count_mobile
        rewards = []
        for idx, completion in enumerate(completions):
            # Reward requires the LAST action to be terminate while on the
            # target page. The terminate `status` value is NOT required to be
            # "success": after SFT the policy may emit other status strings
            # (e.g. failure/incomplete) — reaching the target and terminating
            # is the objective; the page check below is the source of truth.
            args = _parse_action(completion)
            if args is None or args.get("action") != "terminate":
                rewards.append(0.0)
                continue

            target_page = ""
            if "target_page" in kwargs:
                target_page = kwargs["target_page"][idx]

            env_dir = kwargs.get("env_dir", [""])[idx]
            start_page = kwargs.get("start_page", ["page_0"])[idx]
            messages = kwargs.get("messages", [[]])[idx]

            do_debug = _replay_debug_count_mobile < 20
            if do_debug:
                _replay_debug_count_mobile += 1
                n_ast = sum(1 for m in messages if m["role"] == "assistant")
                print(
                    f"[A2B_MOBILE_DEBUG] idx={idx} env={Path(env_dir).name} "
                    f"start={start_page} target={target_page} "
                    f"n_msgs={len(messages)} n_assistant={n_ast}"
                )

            curr_page = _replay_navigation_mobile(
                env_dir, start_page, messages, debug=do_debug
            )

            reward = 1.0 if curr_page == target_page else 0.0
            if do_debug:
                print(f"  => curr_page={curr_page} reward={reward}")
            rewards.append(reward)

        return rewards


# ── Format reward ─────────────────────────────────────────────────────

_RE_FORMAT_VALID = re.compile(
    r"^(?:<think>.*?</think>\s*)?"
    r"<tool_call>\s*\{.*?\}\s*</tool_call>\s*$",
    re.DOTALL,
)


class AppGenFormatMobile:
    """Reward 1.0 if output is a well-formed mobile_use tool call."""

    def __call__(self, completions: List[str], **kwargs) -> List[float]:
        rewards = []
        for completion in completions:
            text = completion.strip()
            if not _RE_FORMAT_VALID.match(text):
                rewards.append(0.0)
                continue
            # Verify JSON parses and has "name": "mobile_use"
            m = _RE_TOOL_CALL.search(text)
            if not m:
                rewards.append(0.0)
                continue
            try:
                data = json.loads(m.group(1))
                if data.get("name") == "mobile_use" and "arguments" in data:
                    rewards.append(1.0)
                else:
                    rewards.append(0.0)
            except (json.JSONDecodeError, AttributeError):
                rewards.append(0.0)
        return rewards


# ── Single-turn ORMs ─────────────────────────────────────────────────


class AppGenActionMatchMobile:
    """Reward 1.0 if predicted action type matches ground truth."""

    def __call__(
        self,
        completions: List[str],
        solution: List[str],
        **kwargs,
    ) -> List[float]:
        rewards = []
        for content, sol in zip(completions, solution):
            pred_args = _parse_action(content)
            sol_args = _parse_action(sol)
            if pred_args is None or sol_args is None:
                rewards.append(0.0)
                continue
            pred_action = pred_args.get("action", "")
            sol_action = sol_args.get("action", "")
            rewards.append(float(pred_action == sol_action))
        return rewards


class AppGenCoordinateMatchMobile:
    """Reward 1.0 if predicted coordinate is within ground truth bbox.

    The ground truth bbox is expected as pixel values in ``bbox`` or
    ``bbox_norm`` kwarg. If both are missing, falls back to parsing the
    solution's coordinate. Bboxes are normalized to 0-1000 using the
    image dimensions from ``image_path`` or ``env_dir`` + ``page_id``.
    """

    def __call__(
        self,
        completions: List[str],
        solution: List[str],
        bbox: List | None = None,
        bbox_norm: List | None = None,
        image_path: List[str] | None = None,
        **kwargs,
    ) -> List[float]:
        from .swift_plugin import _normalize_bbox, _valid_box, _point_in_box

        rewards = []
        bbox_list = bbox or bbox_norm
        for i, (content, sol) in enumerate(zip(completions, solution)):
            pred_args = _parse_action(content)
            sol_args = _parse_action(sol)
            if pred_args is None or sol_args is None:
                rewards.append(0.0)
                continue

            pred_action = pred_args.get("action", "")
            sol_action = sol_args.get("action", "")

            # Action must match first
            if pred_action != sol_action:
                rewards.append(0.0)
                continue

            # Actions without coordinates: reward 1.0 if action matches
            if pred_action in (
                "terminate", "wait", "answer", "type",
                "press_back", "press_home", "press_enter",
            ):
                rewards.append(1.0)
                continue

            # Need coordinate
            pred_coord = pred_args.get("coordinate", [])
            if pred_action == "drag":
                pred_coord = pred_args.get("start_coordinate", [])
            if not pred_coord or len(pred_coord) < 2:
                rewards.append(0.0)
                continue

            px, py = int(pred_coord[0]), int(pred_coord[1])

            # Get bbox for hit-testing
            if bbox_list is not None and i < len(bbox_list):
                gt_bbox = bbox_list[i]
                if _valid_box(gt_bbox):
                    # Normalize pixel bbox to 0-1000 if image_path is available
                    if image_path and i < len(image_path) and bbox is not None:
                        try:
                            w, h = _get_image_dimensions(image_path[i])
                            gt_bbox = _normalize_bbox(gt_bbox, w, h)
                        except Exception:
                            pass
                    rewards.append(float(_point_in_box((px, py), gt_bbox)))
                else:
                    rewards.append(0.0)
            else:
                # No bbox: check if predicted coord is "close" to solution coord
                sol_coord = sol_args.get("coordinate", [])
                if sol_coord and len(sol_coord) >= 2:
                    # Within 50/1000 = 5% tolerance
                    dist = max(
                        abs(px - int(sol_coord[0])),
                        abs(py - int(sol_coord[1])),
                    )
                    rewards.append(float(dist <= 50))
                else:
                    rewards.append(0.0)

        return rewards


# ── Registration ─────────────────────────────────────────────────────

# ── Dense reward (mobile_use) ────────────────────────────────────────

def _launcher_label(t: dict) -> str:
    """App name carried by a launcher transition (field name varies)."""
    return str(
        t.get("label") or t.get("text") or t.get("app_name")
        or t.get("name") or t.get("match_content") or ""
    ).lower()


def _choose_open_app_transition(
    transitions: list[dict], requested_name: str
) -> dict | None:
    """Match an app name without silently launching a different app."""
    requested = str(requested_name or "").strip().lower()
    if requested:
        matched = [
            transition
            for transition in transitions
            if requested in _launcher_label(transition)
        ]
        if matched:
            return matched[0]
    return transitions[0] if len(transitions) == 1 else None


def _format_score_mobile(content: str) -> float:
    """Format quality of one assistant turn: parseable <tool_call> (+ <think>)."""
    if _parse_action(content) is None:
        return 0.0
    return 1.0 if _RE_THINK.search(content) else 0.7


def _score_single_step_mobile(
    args: dict,
    gt_transition: dict,
    image_path: str,
    content: str,
    coord_mode: str | None = None,
) -> float:
    """Grounding score for one step that advanced along the gt path:
    ``0.25*action + 0.50*coord + 0.25*format`` — mirrors the amex
    ``_score_single_step`` blend, but parses the mobile <tool_call> action."""
    gt_action = (gt_transition.get("action") or "tap").lower()
    pred_action = (args.get("action") or "").lower()
    if pred_action == "tap" and gt_action in _MOBILE_TAP_COMPATIBLE_TRANSITION_ACTIONS:
        action_score = 1.0
    else:
        action_score = float(pred_action == gt_action)

    coord_score = 0.0
    if action_score > 0 and pred_action in ("tap", "long_press"):
        coord = args.get("coordinate", [])
        if len(coord) == 2 and _find_transition_by_coord(
            [gt_transition],
            int(coord[0]),
            int(coord[1]),
            image_path,
            coord_mode=coord_mode,
        ):
            # Binary in/out-of-box (standard GUI-agent ORM, e.g. UI-R1): a
            # click either lands on the target element or not.
            coord_score = 1.0
    elif action_score > 0:
        # swipe/type/press_*/open_app/terminate carry no clickable bbox — the
        # action-type match already implies the right control was used.
        coord_score = 1.0

    format_score = _format_score_mobile(content)
    return 0.25 * action_score + 0.50 * coord_score + 0.25 * format_score


def _advance_page_mobile(
    args: dict,
    action_type: str,
    curr_page: str,
    pages: dict,
    env_dir: str,
    typed_text: str,
    page_dir: dict,
    state: dict[str, Any] | None = None,
    coord_mode: str | None = None,
) -> tuple:
    """Apply one parsed mobile action; return (new_page, new_typed_text).

    Mirrors the live rollout (``_rollout_goto``): pages come from the cross-app
    mounted graph (``_ui_xapp``) and a transition only advances when the target
    page image exists on disk (``_imaged``) — resolving cross-app images via
    ``_img_path``. This keeps the dense scorer's page walk identical to what the
    agent actually saw (previously it used the primary-only graph + raw image
    path, so cross-app / imageless-target trajectories were mis-scored).
    """
    page_data = pages.get(curr_page, {})
    transitions = page_data.get("transitions", [])
    image_path = _img_path(env_dir, page_dir, curr_page)
    state = state if isinstance(state, dict) else {}

    def _go(target: str) -> str:
        # Advance only to a page whose image exists (mirrors _rollout_goto).
        if target and _imaged(env_dir, page_dir, target):
            return target
        return curr_page

    def _go_transition(
        transition: dict[str, Any], explicit_target: str | None = None
    ) -> str:
        if explicit_target is None:
            target, effect = _mobile_resolve_transition(transition, state)
        else:
            target, effect = explicit_target, transition.get("set") or {}
        next_page = _go(target)
        if target and next_page == target:
            _mobile_apply_effect(state, effect)
        return next_page

    if action_type in ("tap", "long_press"):
        coord = args.get("coordinate", [])
        if len(coord) == 2:
            verbs = (("long_press",) if action_type == "long_press"
                     else _MOBILE_TAP_COMPATIBLE_TRANSITION_ACTIONS)
            filtered = [t for t in transitions if (t.get("action") or "").lower() in verbs]
            hit = _find_transition_by_coord(
                filtered,
                int(coord[0]),
                int(coord[1]),
                image_path,
                coord_mode=coord_mode,
            )
            if hit:
                return _go_transition(hit), typed_text
    elif action_type in ("swipe", "drag"):
        coord = (args.get("coordinate", []) if action_type == "swipe"
                 else args.get("start_coordinate", []))
        swipe_ts = [t for t in transitions if (t.get("action") or "").lower() == "swipe"]
        hit = None
        if len(coord) == 2 and swipe_ts:
            hit = _find_transition_by_coord(
                swipe_ts,
                int(coord[0]),
                int(coord[1]),
                image_path,
                coord_mode=coord_mode,
            )
        elif swipe_ts:
            hit = swipe_ts[0]
        if hit:
            return _go_transition(hit), typed_text
    elif action_type == "type":
        return curr_page, args.get("text", "")
    elif action_type == "press_enter":
        input_t = next((t for t in transitions
                        if (t.get("action") or "").lower() in ("type", "input", "press_enter")), None)
        if input_t:
            match_kw = (input_t.get("match_content") or "").lower()
            fallback = input_t.get("fallback_page")
            if match_kw and fallback and match_kw not in typed_text.lower():
                return _go_transition(input_t, str(fallback)), ""
            if match_kw and input_t.get("target_page"):
                return _go_transition(
                    input_t, str(input_t["target_page"])
                ), ""
            return _go_transition(input_t), ""
        return curr_page, ""
    elif action_type == "press_back":
        back_ts = [t for t in transitions if (t.get("action") or "").lower() == "press_back"]
        if back_ts:
            return _go_transition(back_ts[0]), typed_text
    elif action_type == "press_home":
        home_ts = [t for t in transitions if (t.get("action") or "").lower() == "press_home"]
        if home_ts:
            return _go_transition(home_ts[0]), typed_text
    elif action_type == "open_app":
        name = str(
            args.get("text") or args.get("app_name") or ""
        ).lower()
        open_ts = [t for t in transitions if (t.get("action") or "").lower() == "open_app"]
        chosen = _choose_open_app_transition(open_ts, name)
        if chosen:
            return _go_transition(chosen), typed_text
    return curr_page, typed_text


def _page_graph_distance(pages: dict, src: str, dst: str) -> int | None:
    """Shortest-path distance (edge count) between two pages.
    Returns None if unreachable. Builds a lightweight DiGraph on the fly
    (typically <20 nodes, sub-ms)."""
    import networkx as nx
    G = nx.DiGraph()
    for pid, pdata in pages.items():
        G.add_node(pid)
        for t in pdata.get("transitions", []):
            branches = t.get("branches")
            if isinstance(branches, list) and branches:
                targets = [str(b.get("target_page")) for b in branches if b.get("target_page")]
            else:
                tgt = t.get("target_page")
                targets = [str(tgt)] if tgt else []
            for tgt in targets:
                G.add_edge(pid, tgt)
    try:
        return len(nx.shortest_path(G, src, dst)) - 1
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None


def _primary_app_id(ui: dict) -> str:
    app = ui.get("app") or {}
    return str(app.get("app_id") or app.get("application_id") or "").strip()


def _page_application_id(pages: dict, page_id: str) -> str:
    pdata = pages.get(page_id) or {}
    return str(pdata.get("application_id") or "").strip()


def _has_entered_primary_app(ui: dict, pages: dict, page_id: str) -> bool:
    """True only after leaving launcher chrome for the primary application."""
    app = ui.get("app") or {}
    primary_app_id = _primary_app_id(ui)
    if not primary_app_id or _page_application_id(pages, page_id) != primary_app_id:
        return False
    launcher = app.get("launcher") or {}
    app_root = str(launcher.get("app_root_page") or "").strip()
    if not app_root:
        return True
    if page_id == app_root:
        return True
    page = pages.get(page_id) or {}
    semantic_id = str(page.get("semantic_id") or "").strip()
    root_page = str(app.get("root_page") or "").strip()
    if root_page and root_page != app_root and page_id == root_page:
        return False
    if semantic_id in {"phone_home", "app_drawer"}:
        return False
    if semantic_id.startswith("ext_app_") or page.get("ext_app_id"):
        return False
    return True


def _verified_progress_score(components: dict) -> float:
    """Simulator-verified bootstrap progress.

    Ordering: success > target reached > target-app entry > partial path progress.
    Wrong completion is penalized so the policy cannot improve by stopping early.
    """
    complete = float(components.get("complete_correct", 0.0))
    target = float(components.get("target_reach", components.get("final_page_match", 0.0)))
    entry = float(components.get("app_entry", 0.0))
    progress = max(
        0.0,
        float(components.get("progress_potential", 0.0)),
        0.5 * float(components.get("process", 0.0)),
    )
    if complete > 0.0:
        score = 1.0
    elif target > 0.0:
        score = 0.65
    elif entry > 0.0:
        score = 0.25
    else:
        score = min(0.20, 0.20 * progress)
    if float(components.get("wrong_complete", 0.0)) > 0.0:
        score -= 0.20
    return max(0.0, min(1.0, score))


def _replay_and_score_steps_mobile(
    env_dir: str,
    start_page: str,
    messages: list,
    gt_transitions: list,
    return_components: bool = False,
    coord_mode: str | None = None,
    terminal_complete_correct: bool | None = None,
    trajectory_final: bool = False,
):
    """TRUE dense reward: per-step grounding + path progress ALWAYS contribute,
    with a terminal modifier (not a terminal-dominant override).

        base  = 0.5*progress + 0.5*imitation            (always-on dense signal)
        total = 0.6 + 0.4*base   if terminate correctly  -> [0.6, 1.0]
              = max(0, 0.4*base - 0.1)  if terminate wrong (soft penalty, keeps
                                         earned credit instead of zeroing it)
              = 0.5*base         if no terminate (timeout, capped below correct)

    progress  = fraction of the demonstrated path reached.
    imitation = mean per-step quality where the per-step coord score is a
    CONTINUOUS proximity (1.0 in box, decaying with distance) and steps that
    land on the right page but fail to advance still earn PARTIAL grounding
    credit — so coordinate precision gets a gradient on every episode, the
    signal that was missing under the old terminal-dominant / binary-coord
    reward.
    """
    try:
        ui, page_dir = _ui_xapp(env_dir)
    except Exception:
        return (0.0, {}) if return_components else 0.0
    pages = ui.get("pages", {})
    # Launcher prefix = "reach the target app's app_root by ANY route" (tap the
    # home icon, open_app, or swipe->drawer->tap). Credit keys on REACHING
    # app_root (a pid), NOT on app_drawer existing; no-op when there is no
    # launcher (app_root_page empty). in_app_start_idx = index of the first GT
    # transition that ENTERS the app (its .to == app_root); everything before it
    # is the launcher prefix.
    app_root_page = str(
        ((ui.get("app") or {}).get("launcher") or {}).get("app_root_page") or ""
    ).strip()
    in_app_start_idx = next(
        (i for i, t in enumerate(gt_transitions)
         if isinstance(t, dict) and t.get("to", "") == app_root_page),
        None,
    ) if app_root_page else None
    curr_page = start_page
    reached_target_app = _has_entered_primary_app(ui, pages, start_page)
    gt_idx = 0
    step_scores: list = []
    typed_text = ""
    declared_initial = (ui.get("app") or {}).get("initial_state")
    state = deepcopy(declared_initial) if isinstance(
        declared_initial, dict
    ) else {}
    saw_terminate = False
    term_success = False
    n_steps = 0  # trajectory length T = count of agent action steps (incl. terminate)

    for msg in messages:
        if msg["role"] != "assistant":
            continue
        n_steps += 1
        content = msg["content"]
        args = _parse_action(content)
        page_before = curr_page

        if args is None:
            step_scores.append(0.0)
            continue
        action_type = args.get("action", "")

        if action_type == "terminate":
            saw_terminate = True
            term_success = args.get("status") == "success"
            break

        expected_t = gt_transitions[gt_idx] if gt_idx < len(gt_transitions) else None
        curr_page, typed_text = _advance_page_mobile(
            args,
            action_type,
            curr_page,
            pages,
            env_dir,
            typed_text,
            page_dir,
            state,
            coord_mode=coord_mode,
        )
        if _has_entered_primary_app(ui, pages, curr_page):
            reached_target_app = True

        # Reached the TARGET app's real first page by ANY valid launcher route
        # (tap-icon, open_app, or swipe->drawer->tap): fast-forward gt_idx PAST
        # the launcher prefix, crediting those skipped launcher steps, then keep
        # scoring the in-app task from app_root. Only fires while still inside
        # the prefix; only the TARGET app_root counts (a non-target ext_app_*
        # icon lands on an ext_app stub, never app_root_page).
        if (in_app_start_idx is not None
                and gt_idx <= in_app_start_idx
                and curr_page == app_root_page
                and page_before != app_root_page):
            skipped = (in_app_start_idx + 1) - gt_idx
            if skipped > 0:
                # Launcher routing is intentionally route-neutral: once the
                # agent reaches the target app root, credit the whole launcher
                # prefix. After this point, in-app transitions are still scored
                # strictly against the demonstrated path.
                step_scores.extend([1.0] * skipped)
                gt_idx = in_app_start_idx + 1
            continue

        if (expected_t is not None
                and page_before == expected_t.get("from", "")
                and curr_page == expected_t.get("to", "")):
            # advanced along the gt path → grounding score (action+coord+format)
            img_path = _img_path(env_dir, page_dir, page_before)
            step_scores.append(
                _score_single_step_mobile(
                    args,
                    expected_t,
                    img_path,
                    content,
                    coord_mode=coord_mode,
                )
            )
            gt_idx += 1
        else:
            step_scores.append(0.0)

    # Standard process + outcome dense reward (linear combination):
    #   process = quality-weighted path coverage in [0,1]. Each GT transition
    #             the agent performs contributes its execution quality
    #             (action + continuous-coord-proximity + format); transitions
    #             never reached contribute 0; near-misses add partial grounding
    #             credit. Normalised by GT path length, so it rewards getting
    #             both FAR (coverage) and WELL (per-step quality).
    #   outcome = 1.0 iff the agent terminates correctly on the target page.
    #   reward  = w_o * outcome + w_p * process   (default 0.5 / 0.5)
    progress = gt_idx / max(len(gt_transitions), 1)            # coverage only
    process = min(1.0, sum(step_scores) / max(len(gt_transitions), 1))
    imitation = (sum(step_scores) / len(step_scores)) if step_scores else 0.0
    target_pid = gt_transitions[-1].get("to", "") if gt_transitions else ""
    reached_target_page = curr_page == target_pid
    # Route-neutral diagnostic progress: compare shortest-path distance on the
    # full cross-app page graph, independent of the demonstrated route and the
    # selected reward-shaping mode.  This is deliberately components-only and
    # must never affect ``total``.
    initial_route_dist = _page_graph_distance(pages, start_page, target_pid)
    final_route_dist = _page_graph_distance(pages, curr_page, target_pid)
    if initial_route_dist is None or final_route_dist is None:
        route_progress = 0.0
    elif initial_route_dist == 0:
        route_progress = 1.0 if curr_page == target_pid else 0.0
    else:
        route_progress = (
            initial_route_dist - final_route_dist
        ) / initial_route_dist
        route_progress = max(0.0, min(1.0, route_progress))
    # Success = ENV STATE (reached the target page) + the agent decided to stop,
    # NOT the agent's self-reported status string. A self-declared status=='success'
    # is a reward-hacking surface and a --no-thinking policy may not emit it; the
    # field-standard (AndroidWorld is_successful(env), OSWorld/WebArena checkers,
    # ARPO/Mobile-R1/MobileGUI-RL) rewards on the verified terminal state. This also
    # matches the sparse reward, which already uses page==target as the source of
    # truth and does NOT require status=='success'.
    complete_correct = saw_terminate and curr_page == target_pid
    # The live AppGenEnv is authoritative for stateful tasks: success may
    # require both the target page and target_state.  The lightweight replay
    # scorer deliberately does not reimplement the entire state engine, so the
    # GRPO worker passes the verified live terminal result explicitly.
    if terminal_complete_correct is not None:
        complete_correct = bool(terminal_complete_correct)
    outcome = 1.0 if complete_correct else 0.0

    # REWARD_SHAPING selects the reward form:
    #   "gated_spa" -> completion-gated shortest-path efficiency (MobileRL SPA):
    #       r = outcome * (1 - alpha * max(0, T - T_min) / T)
    #     Non-completing trajectories get 0 (gate) -> no partial-progress hacking,
    #     no GT-path imitation, maximal completion pressure. Among completions,
    #     fewer steps = higher reward, rewarding SHORTNESS (any route), NOT
    #     GT-path matching -> AW-transfer safe; keeps a gradient even in
    #     all-success GRPO groups. T = agent action steps (incl. terminate);
    #     T_min = optimal length = GT path edges + 1 terminate.
    #   default (unset) -> linear w_o*outcome + w_p*process (legacy dense).
    shaping = os.environ.get("REWARD_SHAPING", "").strip().lower()
    spa_eff = 0.0
    progress_potential = 0.0
    if shaping == "gated_spa":
        if not complete_correct:
            total = 0.0
        else:
            try:
                alpha = float(os.environ.get("SPA_ALPHA", "0.5"))
            except Exception:
                alpha = 0.5
            T = max(n_steps, 1)
            T_min = len(gt_transitions) + 1
            spa_eff = 1.0 - alpha * max(0, T - T_min) / T
            spa_eff = max(0.0, spa_eff)
            total = spa_eff
    elif shaping == "potential_pbrs":
        # Strict potential-based reward shaping (Ng et al., 1999).
        #
        #   Phi(s) = -d(s, goal) / d(s_0, goal)
        #   F_t    = gamma * Phi(s_{t+1}) - Phi(s_t), gamma = 1
        #   r'_t   = (r_goal,t + alpha * F_t) / (1 + alpha)
        #
        # This scorer returns the cumulative shaped score for the observed
        # prefix.  ``dense_reward_emission=delta`` in AppGenMultiProcessEnv
        # differences consecutive cumulative scores, recovering F_t exactly.
        # At a real terminal transition (including an external time-limit
        # truncation) the absorbing-state potential is zero.  Consequently the
        # shaping return is policy-invariant; step-level GiGPO credit, rather
        # than a changed terminal task objective, supplies the dense signal.
        try:
            alpha = float(os.environ.get("POTENTIAL_ALPHA", "0.5"))
        except Exception:
            alpha = 0.5
        alpha = max(0.0, alpha)
        initial_dist = _page_graph_distance(pages, start_page, target_pid)
        if initial_dist is not None and initial_dist > 0:
            final_dist = _page_graph_distance(pages, curr_page, target_pid)
            if final_dist is None:
                final_dist = initial_dist
            phi_start = -1.0
            phi_current = -float(final_dist) / float(initial_dist)
            phi_current = max(-2.0, min(0.0, phi_current))
            is_terminal = terminal_complete_correct is not None or trajectory_final
            phi_effective = 0.0 if is_terminal else phi_current
            progress_potential = phi_effective - phi_start
        else:
            progress_potential = 0.0
        total = (outcome + alpha * progress_potential) / (1.0 + alpha)
    elif shaping == "potential":
        # Potential-based reward shaping (Ng et al., 1999):
        #   Φ(s) = -dist(s, goal) / dist(s_0, goal)   (normalised potential)
        #   F_ep = Φ(s_T) - Φ(s_0) = 1 - final_dist / initial_dist
        #   R'   = (outcome + α · F_ep) / (1 + α)
        # Positive affine scaling preserves the shaped policy ordering while
        # keeping the reward on a sparse-compatible 0..1 scale when the agent
        # reaches the target and terminates. Failed episodes can still receive
        # partial navigation credit (unlike gated_spa which zeros on failure).
        try:
            alpha = float(os.environ.get("POTENTIAL_ALPHA", "0.5"))
        except Exception:
            alpha = 0.5
        initial_dist = len(gt_transitions)
        if initial_dist > 0:
            final_dist = _page_graph_distance(pages, curr_page, target_pid)
            if final_dist is None:
                final_dist = initial_dist
            progress_potential = (initial_dist - final_dist) / initial_dist
            progress_potential = max(-1.0, min(1.0, progress_potential))
        else:
            progress_potential = 0.0
        total = (outcome + alpha * progress_potential) / (1.0 + alpha)
    elif shaping == "potential_gated":
        # Terminate-gated progress credit. Plain "potential" pays progress
        # credit to trajectories that never self-terminate; under trajectory-
        # level GRPO the group-normalised episode scalar is broadcast onto
        # every token, so the reward ORDERING between trajectory types is the
        # only signal the policy sees — and plain potential orders
        # "wander to timeout" (up to alpha/(1+alpha)) ABOVE "terminate with
        # partial progress" locked at its stop point, teaching the policy to
        # stop emitting complete (observed: held-out complete-call rate
        # 64% -> 0% by step 50). Gating on saw_terminate restores the order
        # success(1.0) > terminate-with-progress > timeout(0):
        #   R = (outcome + alpha * P) / (1 + alpha)  if agent terminated
        #   R = 0                                     otherwise (timeout)
        # Episode-level scalar, so the trajectory-level GRPO structure is
        # unchanged.
        try:
            alpha = float(os.environ.get("POTENTIAL_ALPHA", "0.5"))
        except Exception:
            alpha = 0.5
        if not saw_terminate:
            total = 0.0
        elif not complete_correct:
            # A terminate on a simulator-verified wrong state must never earn
            # positive page-progress credit.  In particular, target-page but
            # target-state-mismatch episodes used to receive
            # alpha/(1+alpha), making an incorrect stop rank above a timeout.
            # Keep this legacy mode otherwise unchanged; the stricter explicit
            # negative ordering lives in ``completion_ordered`` below.
            total = 0.0
        else:
            initial_dist = len(gt_transitions)
            if initial_dist > 0:
                final_dist = _page_graph_distance(pages, curr_page, target_pid)
                if final_dist is None:
                    final_dist = initial_dist
                progress_potential = (initial_dist - final_dist) / initial_dist
                progress_potential = max(-1.0, min(1.0, progress_potential))
            else:
                progress_potential = 0.0
            total = (outcome + alpha * progress_potential) / (1.0 + alpha)
    elif shaping == "completion_ordered":
        # Completion-first objective with an ordering that cannot be inverted
        # by page/process shaping:
        #
        #   correct complete (1.0) > bounded prefix progress (>0)
        #       > timeout (0.0) > wrong complete (negative).
        #
        # ``terminal_complete_correct is None`` is the delta-emission prefix
        # call made before an episode has ended, where a small navigation
        # credit is useful.  At the final worker call it is a bool from the live
        # simulator, allowing timeout and target-state mismatch to correct the
        # telescoping return to exactly 0 or the negative wrong-stop reward.
        # The lightweight replay scorer never adds progress to a wrong stop.
        try:
            wrong_complete_reward = float(
                os.environ.get("COMPLETION_ORDERED_WRONG_REWARD", "-0.2")
            )
        except Exception:
            wrong_complete_reward = -0.2
        # Misconfiguration must not turn a wrong completion into a reward.
        wrong_complete_reward = max(-1.0, min(-1e-6, wrong_complete_reward))

        try:
            progress_cap = float(
                os.environ.get("COMPLETION_ORDERED_PROGRESS_CAP", "0.1")
            )
        except Exception:
            progress_cap = 0.1
        # Keep auxiliary credit small enough that it remains diagnostic and
        # can never approach terminal success.
        progress_cap = max(0.0, min(0.1, progress_cap))

        initial_dist = len(gt_transitions)
        if initial_dist > 0:
            final_dist = _page_graph_distance(pages, curr_page, target_pid)
            if final_dist is None:
                final_dist = initial_dist
            progress_potential = (initial_dist - final_dist) / initial_dist
            progress_potential = max(-1.0, min(1.0, progress_potential))
        else:
            progress_potential = 0.0

        if complete_correct:
            total = 1.0
        elif saw_terminate:
            total = wrong_complete_reward
        elif terminal_complete_correct is False or trajectory_final:
            # The live worker only supplies False on the final non-successful
            # step. Standalone replay reward calls mark the whole trajectory
            # with trajectory_final. With no terminate either case is a
            # turn-budget timeout, never a progress-rewarded episode.
            total = 0.0
        else:
            progress_signal = max(
                0.0,
                float(progress_potential),
                0.5 * float(process),
            )
            total = progress_cap * min(1.0, progress_signal)
    elif shaping in ("verified_progress", "component_progress"):
        initial_dist = len(gt_transitions)
        if initial_dist > 0:
            final_dist = _page_graph_distance(pages, curr_page, target_pid)
            if final_dist is None:
                final_dist = initial_dist
            progress_potential = (initial_dist - final_dist) / initial_dist
            progress_potential = max(-1.0, min(1.0, progress_potential))
        else:
            progress_potential = 0.0
        total = _verified_progress_score({
            "complete_correct": outcome,
            "target_reach": float(reached_target_page),
            "app_entry": float(reached_target_app),
            "wrong_complete": float(saw_terminate and not complete_correct),
            "progress_potential": float(progress_potential),
            "process": float(process),
        })
    else:
        try:
            w_o = float(os.environ.get("REWARD_W_OUTCOME", "0.5"))
            w_p = float(os.environ.get("REWARD_W_PROCESS", "0.5"))
        except Exception:
            w_o, w_p = 0.5, 0.5
        total = w_o * outcome + w_p * process

    if return_components:
        return total, {
            "process": float(process),
            "outcome": float(outcome),
            "progress": float(progress),
            "imitation": float(imitation),
            "terminate": float(saw_terminate),
            "complete": float(saw_terminate),
            "app_entry": float(reached_target_app),
            "target_reach": float(reached_target_page),
            "complete_correct": float(complete_correct),
            "wrong_complete": float(saw_terminate and not complete_correct),
            "final_page_match": float(curr_page == target_pid),
            "target_reached_no_complete": float(reached_target_page and not complete_correct),
            # The replay scorer has no live task target_state.  The rollout
            # worker overwrites this component from the authoritative AppGenEnv.
            "stateful_same_page": 0.0,
            "n_steps": float(n_steps),
            "spa_eff": float(spa_eff),
            "route_progress": float(route_progress),
            "progress_potential": (float(progress_potential)
                                   if shaping in (
                                       "potential",
                                       "potential_pbrs",
                                       "potential_gated",
                                       "completion_ordered",
                                       "verified_progress",
                                       "component_progress",
                                   )
                                   else 0.0),
            "verified_progress": (
                float(total)
                if shaping in (
                    "verified_progress",
                    "component_progress",
                    "completion_ordered",
                )
                else 0.0
            ),
        }
    return total


_dense_debug_count_mobile = 0


class AppGenA2BMobileDense:
    """Dense process+outcome reward for appgen mobile_use multi-turn training.

    reward = w_o*outcome + w_p*process (standard linear combination):
    process = quality-weighted GT-path coverage (per-step action + continuous
    coordinate proximity + format), outcome = correct task completion.

    (legacy doc) Terminal correctness primary; non-terminal rollouts get potential-style
    shaping from demonstrated path progress. Parses mobile <tool_call> actions
    (with optional <think> prefixes via _parse_action).
    """

    def __call__(self, completions: List[str], **kwargs) -> List[float]:
        global _dense_debug_count_mobile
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

            reward, comps = _replay_and_score_steps_mobile(
                env_dir, start_page, messages, gt_transitions,
                return_components=True,
                trajectory_final=True,
            )

            if _dense_debug_count_mobile < 50:
                _dense_debug_count_mobile += 1
                n_ast = sum(1 for m in messages if m["role"] == "assistant")
                print(f"[A2B_DENSE_MOBILE] idx={idx} env={Path(env_dir).name} "
                      f"start={start_page} target={target_page} "
                      f"n_steps={n_ast} gt_steps={len(gt_transitions)} "
                      f"reward={reward:.3f} process={comps.get('process',0):.2f} "
                      f"outcome={comps.get('outcome',0):.0f} "
                      f"progress={comps.get('progress',0):.2f} "
                      f"imit={comps.get('imitation',0):.2f}")
            rewards.append(reward)
        return rewards


def _make_mobile_scheduler_class():
    """Build the ms-swift >= 3.12 MultiTurnScheduler adapter (Qwen3 stack).

    Newer ms-swift replaced the ``multi_turn_func`` function API with a
    ``MultiTurnScheduler`` class (``check_finished``/``step`` per turn, driven
    by ``rollout_mixin._colocate_multi_turn_infer`` in colocate mode). The env
    logic is unchanged — this adapter builds the legacy ``inp`` dict view a
    request, runs the existing ``appgen_multi_turn_mobile`` on it, and writes
    the advanced state back onto the request:

      - ``request.messages``  <-> ``inp["messages"]``  (same schema)
      - ``request.images``    (List[str] paths) <-> ``inp["images"]``
        (``[{"bytes": None, "path": ...}]``)
      - ``request.data_dict`` carries every extra dataset column (``env_dir``,
        ``path_length``, ...) plus rolling state (``curr_page``,
        ``_trajectory``, ``_focused_input``) across turns.

    The framework appends the assistant completion to ``messages`` BEFORE
    calling ``check_finished`` — exactly the state the legacy function expects
    (it reads the last assistant message). All env work happens once per turn
    in ``check_finished``; ``step`` then just returns the already-advanced
    request.
    """
    from swift.plugin.multi_turn import MultiTurnScheduler

    class AppGenMobileScheduler(MultiTurnScheduler):
        _STATE_EXCLUDE = ("messages", "images", "finished", "finish_reason")

        def _advance(self, infer_request, response_choice) -> bool:
            data = dict(infer_request.data_dict or {})
            inp = {
                "messages": infer_request.messages,
                "images": [
                    {"bytes": None, "path": p}
                    for p in (infer_request.images or [])
                ],
                "finish_reason": getattr(response_choice, "finish_reason", None),
                **data,
            }
            out = appgen_multi_turn_mobile([inp])[0]
            # Write the advanced state back (out is a deepcopy of inp).
            infer_request.messages[:] = out["messages"]
            infer_request.images = [
                im.get("path") for im in (out.get("images") or [])
                if isinstance(im, dict) and im.get("path")
            ]
            infer_request.data_dict = {
                k: v for k, v in out.items() if k not in self._STATE_EXCLUDE
            }
            return bool(out.get("finished"))

        def check_finished(self, infer_request, response_choice,
                           current_turn) -> bool:
            return self._advance(infer_request, response_choice)

        def step(self, infer_request, response_choice, current_turn):
            # Env transition already applied in check_finished this turn.
            #
            # THINK-IN-LOSS (ms-swift >=3.8): return this turn's RAW generated
            # token_ids + a per-token loss_mask so the trainer trains on the
            # tokens the policy actually sampled (INCLUDING <think>), instead of
            # RE-ENCODING the messages — which _append_history_mobile has stripped
            # of <think>, silently excluding all reasoning from the loss. The
            # whole assistant generation for one turn is the agent's own
            # <think>+<tool_call> (observations live in the separate user turns,
            # which ms-swift masks), so the per-turn loss_mask is all-ones.
            # This decouples context compaction (strip past <think> from the
            # prompt) from the loss target (raw sampled tokens) — the verl /
            # ARPO / UI-TARS-2 standard.
            out = {"infer_request": infer_request}
            tok = getattr(response_choice, "token_ids", None)
            if tok:
                tok = list(tok)
                out["response_token_ids"] = tok
                out["response_loss_mask"] = [1] * len(tok)
            return out

    return AppGenMobileScheduler


def register_plugins_mobile():
    """Register mobile_use format plugins with swift's plugin registries.

    Call this before swift's training starts. Safe to call multiple times.
    """
    try:
        from swift.plugin.multi_turn import multi_turns
        from swift.plugin.orm import orms
    except ImportError as e:
        raise ImportError(
            "Cannot import swift plugins -- is ms-swift installed? "
            "Run: pip install ms-swift"
        ) from e

    # Newer ms-swift (3.12+, the Qwen3 stack) consumes MultiTurnScheduler
    # CLASSES from this dict; older ms-swift (3.5, the Qwen2.5 stack) consumes
    # plain functions. Register whichever this installation supports.
    try:
        scheduler_cls = _make_mobile_scheduler_class()
        multi_turns["appgen_multi_turn_mobile"] = scheduler_cls
    except ImportError:
        multi_turns["appgen_multi_turn_mobile"] = appgen_multi_turn_mobile
    orms["appgen_a2b_mobile"] = AppGenA2BMobile
    orms["appgen_a2b_dense_mobile"] = AppGenA2BMobileDense
    orms["appgen_format_mobile"] = AppGenFormatMobile
    orms["appgen_action_match_mobile"] = AppGenActionMatchMobile
    orms["appgen_coordinate_match_mobile"] = AppGenCoordinateMatchMobile
