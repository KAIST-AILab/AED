"""Three-stage decomposed planner: graph → tasks → verified simulator config.

Stage 1: LLM generates page/element graph (validated for structure)
Stage 2: LLM generates realistic tasks and paths
Stage 3: Code validates exact difficulty, connectivity, and diversity
"""
from __future__ import annotations

import re
import json
import copy
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from string import Template
from typing import Any

import yaml

from .config_loader import AppConfig, load_config
from .difficulty import horizon_floor as _shared_horizon_floor, repair_difficulty_dict
from .llm_client import LLMClient, make_client
from .verifier import Mismatch, VerifierReport, verify_semantic_connectivity

def _is_hard_verifier_mismatch(m: Mismatch) -> bool:
    return m.severity == "critical"


_FENCE_RE = re.compile(r"^```(?:yaml)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)
_BACK_TYPES = frozenset({"press_back", "press_home", "back"})
_CHROME_TYPES = frozenset({"press_back", "press_home", "press_enter"})
_INPUT_TYPES = frozenset({"input", "type", "text_input"})
_TWO_ACTION_TYPES = frozenset({"dropdown", "scroll_find"})
_STATE_DELTA_TYPES = frozenset({"input", "type", "text_input", "dropdown", "checkbox", "toggle"})


# ── D3.3: collapse same-screen sibling state pages ────────────────────


def _ss_state_key_value(el: dict[str, Any]) -> tuple[str, Any]:
    """Derive the (state_key, post_value) a same-screen control commits.

    toggle/checkbox → boolean True (on / checked). dropdown/input → the typed
    or selected value (`match`). The key is a slug of the control's label/id so
    it is stable and human-readable in the env state dict."""
    et = str(el.get("type") or "tap").lower()
    raw = str(el.get("label") or el.get("id") or "state")
    key = re.sub(r"[^a-z0-9]+", "_", raw.lower()).strip("_") or "state"
    if et in ("toggle", "checkbox"):
        return key, True
    match = str(el.get("match") or "").strip()
    return key, (match or "set")


def _is_same_screen_state_page(src_page: dict[str, Any], dst_page: dict[str, Any]) -> bool:
    """True if dst is a same-screen state variant of src (toggle/select post
    state) — mirrors skeleton._same_screen_state_intent without the import:
    matching neutral title (D7 makes siblings share a title) or a same-screen
    role marker."""
    if not isinstance(src_page, dict) or not isinstance(dst_page, dict):
        return False
    src_name = str(src_page.get("name") or "").strip().lower()
    dst_name = str(dst_page.get("name") or "").strip().lower()
    dst_role = str(dst_page.get("role") or "").strip().lower()
    if src_name and src_name == dst_name:
        return True
    return (
        "same-screen" in dst_role
        or "same screen" in dst_role
        or "preserve the previous page title" in dst_role
    )


def _collapse_same_screen_states(merged: dict[str, Any]) -> list[str]:
    """Collapse a same-screen sibling state page into one page + app state (D3.3).

    A toggle/checkbox/dropdown/input control whose target is a same-screen
    variant of its own page (e.g. `roundup_off --toggle--> roundup_on`) is
    rewritten so the control stays on the SAME page (target = self) and carries
    a `set` effect; the page records a `state_variants` directive (rendered by
    the pipeline into `state_images`); the sibling's own post-state CTAs move
    onto the page guarded by `when`; everything that pointed at the sibling is
    redirected to the page; and any task that ended on the sibling now ends at
    `(page, target_state)` using the env's page+state terminal reward. The
    duplicate sibling page is removed. Deterministic; only same-screen pairs
    detected by role/title are touched. Returns log strings.
    """
    pages = merged.get("pages")
    tasks = merged.get("tasks") or []
    if not isinstance(pages, dict):
        return []
    actions: list[str] = []

    # 1. Detect collapse pairs (src, dst, control element). A dst collapsed by
    #    exactly one src; skip ambiguous (multiple same-screen parents) or the
    #    root.
    root = str((merged.get("app") or {}).get("root_page") or "")
    parents: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for src, page in pages.items():
        if not isinstance(page, dict):
            continue
        for el in page.get("elements") or []:
            if not isinstance(el, dict):
                continue
            if str(el.get("type") or "tap").lower() not in _STATE_DELTA_TYPES:
                continue
            dst = str(el.get("target") or "")
            if not dst or dst == src or dst not in pages or dst == root:
                continue
            if _is_same_screen_state_page(pages[src], pages[dst]):
                parents.setdefault(dst, []).append((src, el))

    collapse: list[tuple[str, str, dict[str, Any]]] = []
    for dst, plist in parents.items():
        if len(plist) != 1:
            continue  # ambiguous — leave as separate pages
        src, el = plist[0]
        if src == dst:
            continue
        collapse.append((src, dst, el))

    if not collapse:
        return []

    removed: set[str] = set()
    for src, dst, el in collapse:
        if dst in removed or src not in pages or dst not in pages:
            continue
        key, post = _ss_state_key_value(el)
        src_page = pages[src]
        dst_page = pages[dst]
        src_elements = src_page.setdefault("elements", [])

        # a. control becomes an in-place state change (self-target + set)
        el["target"] = src
        el["set"] = {key: post}
        el.pop("toggle_off_target", None)

        # b. redirect everything that targeted dst -> src
        for pid2, page2 in pages.items():
            if not isinstance(page2, dict):
                continue
            for e2 in page2.get("elements") or []:
                if isinstance(e2, dict) and e2.get("target") == dst:
                    e2["target"] = src

        # c. move dst's own post-state CTAs onto src, guarded by when:{key:post};
        #    drop back controls and the toggle-back to src (the control already
        #    flips state in place).
        existing_ids = {str(x.get("id")) for x in src_elements if isinstance(x, dict)}
        for de in dst_page.get("elements") or []:
            if not isinstance(de, dict):
                continue
            det = str(de.get("type") or "tap").lower()
            if det in _BACK_TYPES:
                continue
            dtgt = str(de.get("target") or "")
            if dtgt in ("", dst, src):
                continue  # toggle-back / self — already handled in place
            moved = dict(de)
            moved.setdefault("when", {})[key] = post
            mid = str(moved.get("id") or "")
            if mid in existing_ids:
                moved["id"] = f"{mid}_{key}"
            existing_ids.add(str(moved.get("id")))
            src_elements.append(moved)

        # d. state-variant render directive for the pipeline (D3.4)
        variants = src_page.setdefault("state_variants", [])
        variants.append({
            "when": {key: post},
            "control_id": str(el.get("id") or ""),
            "kind": str(el.get("type") or "").lower(),
            "value": post,
        })

        # e. tasks: replace dst with src in paths; if dst was the terminal, set
        #    the task's target_state so success requires the post state.
        for task in tasks:
            if not isinstance(task, dict):
                continue
            path = [str(p) for p in (task.get("path") or [])]
            if dst not in path:
                continue
            if path and path[-1] == dst:
                ts = task.setdefault("target_state", {})
                if isinstance(ts, dict):
                    ts[key] = post
            task["path"] = [src if p == dst else p for p in path]

        # f. remove the duplicate sibling page
        pages.pop(dst, None)
        removed.add(dst)
        actions.append(
            f"collapsed same-screen state '{dst}' into '{src}' "
            f"(state {key}={post!r})"
        )

    return actions


# ── Difficulty ────────────────────────────────────────────────────────

@dataclass
class Difficulty:
    avg_elements_per_page: int = 5
    task_count: int = 4
    max_task_path: int = 8

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "Difficulty":
        d = repair_difficulty_dict(d)
        return cls(
            avg_elements_per_page=int(d.get("avg_elements_per_page", 5)),
            task_count=int(d.get("task_count", 4)),
            max_task_path=int(d.get("max_task_path", 8)),
        )


def _horizon_floor(max_task_path: int) -> int:
    return max(2, max_task_path - 1) if max_task_path <= 6 else max_task_path


# ── Utilities ─────────────────────────────────────────────────────────

def _state_delta_page(
    source_page: dict[str, Any],
    source_pid: str,
    element: dict[str, Any],
    target_pid: str,
    *,
    self_target_redirect: str | None = None,
) -> dict[str, Any]:
    """Create a same-screen state page for input/dropdown/toggle actions."""
    el_type = str(element.get("type") or "tap").lower()
    label = str(element.get("label") or element.get("id") or "Action")
    match = str(element.get("match") or "").strip()
    state_bits = [f"{label} applied"]
    if match:
        state_bits.append(f"value {match!r} visible")
    if el_type == "checkbox":
        state_bits.append("checkbox checked")
    if el_type == "toggle":
        state_bits.append(f"toggle state {match or 'on'} visible")
    if el_type == "dropdown":
        state_bits.append("selected option retained")

    copied: list[dict[str, Any]] = []
    for other in source_page.get("elements") or []:
        if other is element:
            continue
        other_type = str(other.get("type") or "tap").lower()
        if other_type in _BACK_TYPES:
            copied.append({
                "id": f"back_from_{target_pid}",
                "type": "press_back",
                "label": "Back",
                "target": source_pid,
            })
            continue
        cloned = copy.deepcopy(other)
        if cloned.get("target") == target_pid and self_target_redirect:
            cloned["target"] = self_target_redirect
        if cloned.get("target") == source_pid:
            cloned["target"] = target_pid
        if cloned.get("toggle_off_target") == target_pid and self_target_redirect:
            cloned["toggle_off_target"] = self_target_redirect
        if cloned.get("toggle_off_target") == source_pid:
            cloned["toggle_off_target"] = target_pid
        copied.append(cloned)

    if not any(str(e.get("type") or "").lower() in _BACK_TYPES for e in copied):
        copied.insert(0, {
            "id": f"back_from_{target_pid}",
            "type": "press_back",
            "label": "Back",
            "target": source_pid,
        })

    return {
        "name": source_page.get("name") or source_pid,
        "role": (
            f"Updated state of {source_page.get('name') or source_pid} - "
            + "; ".join(state_bits)
            + ". Preserve the same screen, entity, surrounding controls, "
              "and workflow context."
        ),
        "workflow_scope": source_page.get("workflow_scope"),
        "entity_keys": source_page.get("entity_keys"),
        "state_values": [match] if match else [],
        "elements": copied[:12],
    }


def _looks_like_message_entry(
    source_pid: str,
    source_page: dict[str, Any],
    element: dict[str, Any],
) -> bool:
    text = " ".join([
        source_pid,
        str(source_page.get("name") or ""),
        str(source_page.get("role") or ""),
        str(element.get("id") or ""),
        str(element.get("label") or ""),
    ])
    text = re.sub(r"[_\-]+", " ", text.lower())
    if any(x in text for x in ("search", "filter", "find")):
        return False
    return any(
        x in text
        for x in (
            "chat", "message", "reply", "conversation", "thread",
            "comment", "note", "email", "composer",
        )
    )


def _message_state_page(
    source_page: dict[str, Any],
    source_pid: str,
    element: dict[str, Any],
    target_pid: str,
) -> dict[str, Any]:
    """Create a same-thread page after text entry/send."""
    match = str(element.get("match") or "").strip() or "Sent message"
    source_context = re.sub(
        r"\s+",
        " ",
        " ".join([
            source_pid,
            str(source_page.get("name") or ""),
            str(source_page.get("role") or ""),
            " ".join(
                f"{e.get('label', '')} {e.get('match', '')}"
                for e in (source_page.get("elements") or [])
                if str(e.get("type") or "").lower() not in _CHROME_TYPES
            ),
        ]),
    ).strip()
    if len(source_context) > 700:
        source_context = source_context[:700].rsplit(" ", 1)[0]
    copied: list[dict[str, Any]] = []
    for other in source_page.get("elements") or []:
        if other is element:
            continue
        other_type = str(other.get("type") or "tap").lower()
        if other_type in _BACK_TYPES:
            copied.append({
                "id": f"back_from_{target_pid}",
                "type": "press_back",
                "label": "Back",
                "target": source_pid,
            })
            continue
        cloned = copy.deepcopy(other)
        if cloned.get("target") == source_pid:
            cloned["target"] = target_pid
        if cloned.get("toggle_off_target") == source_pid:
            cloned["toggle_off_target"] = target_pid
        copied.append(cloned)

    if not any(str(e.get("type") or "").lower() in _BACK_TYPES for e in copied):
        copied.insert(0, {
            "id": f"back_from_{target_pid}",
            "type": "press_back",
            "label": "Back",
            "target": source_pid,
        })

    return {
        "name": source_page.get("name") or source_pid,
        "role": (
            f"Same conversation after sending {match!r}. Preserve every "
            "existing visible message in order, keep the same header/contact "
            "and composer, and append the typed text verbatim as the newest "
            "outgoing bubble at the bottom of the thread. COPY THESE PRIOR "
            f"VISIBLE THREAD DETAILS EXACTLY WHEN RENDERING: {source_context}"
        ),
        "workflow_scope": source_page.get("workflow_scope"),
        "entity_keys": source_page.get("entity_keys"),
        "state_values": [match],
        "elements": copied[:12],
    }


def _page_is_commit_like(pid: str, page: dict[str, Any]) -> bool:
    """Return whether a page is a natural terminal/review state."""
    text = " ".join([
        pid,
        str(page.get("name") or ""),
        str(page.get("role") or ""),
    ]).lower()
    return any(
        tok in text
        for tok in (
            "review", "confirm", "confirmation", "success", "receipt",
            "submitted", "sent", "saved", "scheduled", "complete",
            "completed", "ready", "order", "booking", "payment",
        )
    )


def _append_role_contract(page: dict[str, Any], sentence: str) -> bool:
    role = str(page.get("role") or "").strip()
    if sentence.lower() in role.lower():
        return False
    page["role"] = (role.rstrip() + " " + sentence).strip()
    return True


def _propagate_state_values_raw(parsed: dict[str, Any], *, max_depth: int = 5) -> int:
    """Propagate typed/selected values to downstream terminal states.

    The planner is still free to invent diverse tasks and app structures. This
    pass only enforces simulator physics: if the user typed/selected/found a
    concrete value, later review/success/detail states in that local workflow
    must visibly preserve it so paths can be grounded without prompt hacks.
    """
    pages = parsed.get("pages") or {}
    if not isinstance(pages, dict):
        return 0

    forward: dict[str, list[str]] = {}
    for pid, pdata in pages.items():
        if not isinstance(pdata, dict):
            continue
        for el in pdata.get("elements") or []:
            if not isinstance(el, dict):
                continue
            if str(el.get("type") or "tap").lower() in _BACK_TYPES:
                continue
            for key in ("target", "toggle_off_target"):
                tgt = str(el.get(key) or "")
                if tgt and tgt != pid and tgt in pages:
                    forward.setdefault(pid, []).append(tgt)

    fixed = 0
    for src, pdata in list(pages.items()):
        if not isinstance(pdata, dict):
            continue
        for el in pdata.get("elements") or []:
            if not isinstance(el, dict):
                continue
            et = str(el.get("type") or "tap").lower()
            if et not in (_INPUT_TYPES | {"dropdown", "scroll_find"}):
                continue
            match = str(el.get("match") or "").strip()
            if not match:
                continue
            tgt = str(el.get("target") or "")
            if not tgt or tgt not in pages:
                continue

            label = str(el.get("label") or el.get("id") or "the action")
            direct_sentence = (
                f"This state visibly includes the user-provided value "
                f"{match!r} from {label!r}."
            )
            if _append_role_contract(pages[tgt], direct_sentence):
                fixed += 1
            values = pages[tgt].setdefault("state_values", [])
            if isinstance(values, list) and match not in values:
                values.append(match)

            q: deque[tuple[str, int]] = deque([(tgt, 0)])
            seen = {src, tgt}
            while q:
                cur, depth = q.popleft()
                if depth >= max_depth:
                    continue
                for nxt in forward.get(cur, []):
                    if nxt in seen:
                        continue
                    seen.add(nxt)
                    npage = pages.get(nxt) or {}
                    if not isinstance(npage, dict):
                        continue
                    if _page_is_commit_like(nxt, npage):
                        sentence = (
                            f"Carry forward and visibly display prior value "
                            f"{match!r} from {label!r}."
                        )
                        if _append_role_contract(npage, sentence):
                            fixed += 1
                        nvalues = npage.setdefault("state_values", [])
                        if isinstance(nvalues, list) and match not in nvalues:
                            nvalues.append(match)
                    q.append((nxt, depth + 1))

    if fixed:
        parsed["pages"] = pages
        print(f"[planner][state-propagation] annotated {fixed} value-carrying page(s)")
    return fixed


def _enforce_stateful_action_targets_raw(parsed: dict[str, Any]) -> int:
    """Make state-changing controls render as same-screen state deltas.

    This is an interaction contract, not a category rule: toggles,
    checkboxes, and dropdowns should not become separate destination pages,
    and message entry should stay in the same thread with the new message
    appended as the latest content.
    """
    pages = parsed.get("pages") or {}
    if not isinstance(pages, dict):
        return 0
    fixed = 0
    for pid, pdata in list(pages.items()):
        if not isinstance(pdata, dict):
            continue
        for el in list(pdata.get("elements") or []):
            if not isinstance(el, dict):
                continue
            et = str(el.get("type") or "tap").lower()
            target_keys = ["target"]
            if et == "toggle":
                target_keys.append("toggle_off_target")
            for key in target_keys:
                tgt = str(el.get(key) or "")
                if not tgt or tgt == pid or tgt not in pages:
                    continue
                if et in {"toggle", "checkbox", "dropdown"}:
                    redirect: str | None = None
                    if et == "checkbox":
                        sibling_to_same_target = any(
                            isinstance(other, dict)
                            and other is not el
                            and str(other.get("type") or "tap").lower() == "tap"
                            and other.get("target") == tgt
                            for other in pdata.get("elements") or []
                        )
                        if sibling_to_same_target:
                            redirect = f"{tgt}_commit"
                            if redirect not in pages:
                                pages[redirect] = copy.deepcopy(pages[tgt])
                    pages[tgt] = _state_delta_page(
                        pdata, pid, el, tgt,
                        self_target_redirect=redirect,
                    )
                    fixed += 1
                elif et in _INPUT_TYPES and _looks_like_message_entry(pid, pdata, el):
                    pages[tgt] = _message_state_page(pdata, pid, el, tgt)
                    fixed += 1
                elif et in _INPUT_TYPES:
                    match = str(el.get("match") or "").strip()
                    if match:
                        target_page = pages.get(tgt) or {}
                        role = str(target_page.get("role") or "")
                        if match.lower() not in role.lower():
                            target_page["role"] = (
                                role.rstrip()
                                + f" Arrived after the user entered {match!r} "
                                  f"into {str(el.get('label') or el.get('id') or 'the field')!r}; "
                                  "render that exact value visibly in the target "
                                  "state, form, review, result, or confirmation."
                            ).strip()
                            pages[tgt] = target_page
                            fixed += 1
                elif et == "scroll_find":
                    match = str(el.get("match") or "").strip()
                    if match:
                        target_page = pages.get(tgt) or {}
                        if _append_role_contract(
                            target_page,
                            f"The scroll target visibly contains {match!r}.",
                        ):
                            pages[tgt] = target_page
                            fixed += 1
    if fixed:
        parsed["pages"] = pages
        print(f"[planner][state-contract] normalized {fixed} stateful target page(s)")
    return fixed

def _resolve_self_loops_raw(parsed: dict[str, Any]) -> int:
    """Fix self-loop elements on raw parsed YAML before config loading.

    Must run BEFORE load_config() which drops self-loops. We create
    redirect pages so the config loader sees valid targets.
    """
    pages = parsed.get("pages") or {}
    if not pages:
        return 0
    created = 0
    for pid in list(pages.keys()):
        pdata = pages[pid]
        for el in pdata.get("elements") or []:
            el_type = (el.get("type") or "tap").lower()
            if el_type in _BACK_TYPES:
                continue
            tgt = el.get("target") or ""
            if tgt != pid:
                continue
            eid = el.get("id") or "elem"
            new_pid = f"{pid}_{eid}_dest"
            if new_pid in pages:
                el["target"] = new_pid
                continue
            if el_type in _STATE_DELTA_TYPES:
                pages[new_pid] = _state_delta_page(pdata, pid, el, new_pid)
                el["target"] = new_pid
                created += 1
                continue
            new_elements = [
                {"id": f"back_from_{new_pid}", "type": "press_back",
                 "label": "Back", "target": pid},
            ]
            for other in pdata.get("elements") or []:
                other_tgt = (other.get("target") or "")
                if other_tgt and other_tgt != pid and other_tgt in pages:
                    new_elements.append({
                        "id": f"{new_pid}_nav_{len(new_elements)}",
                        "type": "tap",
                        "label": pages.get(other_tgt, {}).get("name", other_tgt),
                        "target": other_tgt,
                    })
                    if len(new_elements) >= 5:
                        break
            pages[new_pid] = {
                "name": f"{el.get('label', eid)} Result",
                "role": f"Result after {el.get('label', eid)}",
                "task_excluded": True,
                "elements": new_elements,
            }
            el["target"] = new_pid
            created += 1
    if created:
        parsed["pages"] = pages
        print(f"[planner][self-loop-fix] resolved {created} self-loop(s) "
              f"by creating redirect pages")
    return created


def _sanitize_raw_page_elements(parsed: dict[str, Any]) -> int:
    """Drop malformed page/element entries before structural repairs.

    Planner LLMs occasionally return YAML list bullets such as plain strings
    inside ``elements``. Later repair passes expect dict-like elements, so
    normalize once immediately after parsing instead of letting one malformed
    row crash the whole generation attempt.
    """
    pages = parsed.get("pages") or {}
    if not isinstance(pages, dict):
        return 0

    dropped = 0
    for pid, pdata in list(pages.items()):
        if not isinstance(pdata, dict):
            pages.pop(pid, None)
            dropped += 1
            continue
        elements = pdata.get("elements") or []
        if not isinstance(elements, list):
            pdata["elements"] = []
            dropped += 1
            continue
        clean_elements: list[dict[str, Any]] = []
        for el in elements:
            if not isinstance(el, dict):
                dropped += 1
                continue
            clean_elements.append(el)
        if len(clean_elements) != len(elements):
            pdata["elements"] = clean_elements

    if dropped:
        parsed["pages"] = pages
        print(f"[planner][sanitize] dropped {dropped} malformed page/element row(s)")
    return dropped


def _default_input_match(label: str, element_id: str, page_id: str) -> str:
    """Best-effort overlay value for an input the planner left without an
    explicit ``match``. Inference is by UNIVERSAL field FORMAT only (a code, a
    date, a name, a free-text message, a search) — these widget types exist in
    every app category. No domain-content guesses (a money amount, a share
    count, a passenger count): those are category-specific and must come from
    the planner-declared ``match``, not be invented here, so they fall through
    to the neutral default."""
    text = " ".join([label, element_id, page_id]).lower()
    if any(tok in text for tok in ("code", "otp", "verify", "2fa", "two_factor")):
        return "482913"
    if any(tok in text for tok in ("date", "arrival", "depart", "schedule")):
        return "Dec 12"
    if any(tok in text for tok in ("name", "contact")):
        return "Jordan Lee"
    if any(tok in text for tok in ("message", "note", "comment", "reply")):
        return "Sounds good"
    if any(tok in text for tok in ("search", "find", "query")):
        return "target item"
    return "Confirmed value"


def _ensure_form_submit_siblings_raw(parsed: dict[str, Any]) -> int:
    """Normalize typed-value inputs without adding extra graph actions.

    Current Stage B contract is one skeleton edge = one source control. A
    content-entry input edge may advance to a typed-value state directly; any
    later Submit/Save/Review action must be a separate skeleton edge from that
    typed-value state. Older versions added a same-target sibling tap here,
    which created ambiguous action graphs. This pass now only ensures existing
    non-search inputs carry a concrete `match` value for overlays/evidence.
    """
    pages = parsed.get("pages") or {}
    if not isinstance(pages, dict):
        return 0
    fixed = 0
    # list(...) because we may mint a no-results page into `pages` below.
    for pid, pdata in list(pages.items()):
        if not isinstance(pdata, dict):
            continue
        elements = pdata.get("elements") or []
        if not isinstance(elements, list):
            continue
        for el in list(elements):
            if not isinstance(el, dict):
                continue
            et = str(el.get("type") or "").lower()
            if et not in _INPUT_TYPES:
                continue
            tgt = str(el.get("target") or "")
            if not tgt or tgt not in pages:
                continue
            match = str(el.get("match") or "").strip()
            if not match:
                el["match"] = _default_input_match(
                    str(el.get("label") or ""),
                    str(el.get("id") or ""),
                    str(pid),
                )
                fixed += 1
            # A SEARCH input inherently has TWO outcomes (match / no-match), the
            # same way a toggle inherently has two states. So for a declared
            # search input we COMPILE its inherent no-match branch: point the
            # `fallback_target` at a `<page>_no_results` id (the page itself is
            # then compiled with a no-results role by
            # `_materialize_missing_targets_raw`). This is declaration-compile of
            # the search's inherent semantics — the SAME pattern as the
            # toggle-closure — not imposing structure on a non-search input.
            # Identified by generic UI words (search/query/find/filter/lookup) —
            # not domain vocabulary — so a content-entry input (a note, a
            # delivery instruction) is left alone. Content-entry inputs keep
            # whatever fallback the planner declared, or none.
            fb = str(el.get("fallback_target") or "")
            has_fallback = bool(fb and fb != tgt and fb != pid)
            looks_like_search = bool(
                re.search(
                    r"\b(search|query|find|filter|lookup)\b",
                    f"{el.get('id') or ''} {el.get('label') or ''} {pid}".lower(),
                )
            )
            if looks_like_search and not has_fallback:
                base = re.sub(r"[^a-z0-9]+", "_", str(pid).lower()).strip("_") or "search"
                el["fallback_target"] = f"{base}_no_results"
                fixed += 1
        pdata["elements"] = elements
    if fixed:
        parsed["pages"] = pages
        print(f"[planner][form-fix] normalized {fixed} typed input value(s)")
    return fixed


def _materialize_missing_targets_raw(parsed: dict[str, Any]) -> int:
    """Create explicit state pages for dangling element targets.

    The simulator graph is closed-world: config loading deletes elements whose
    targets are absent. For LLM-generated apps this is expensive because one
    missing review/result page can erase the only amount-entry or submit edge.
    Instead, materialize the target as a simple same-workflow state page before
    loading, preserving the intended transition for later audit.
    """
    pages = parsed.get("pages") or {}
    if not isinstance(pages, dict):
        return 0
    created = 0
    for pid, pdata in list(pages.items()):
        if not isinstance(pdata, dict):
            continue
        src_name = str(pdata.get("name") or pid)
        for el in pdata.get("elements") or []:
            if not isinstance(el, dict):
                continue
            if str(el.get("type") or "").lower() in _BACK_TYPES:
                continue
            for key in ("target", "fallback_target", "toggle_off_target"):
                tgt = el.get(key)
                if not isinstance(tgt, str) or not tgt or tgt in pages:
                    continue
                label = str(el.get("label") or tgt).strip() or tgt
                if key == "fallback_target":
                    # A declared `fallback_target` IS, by definition, the
                    # wrong-query branch of a search/filter input — compile it
                    # as a real no-results / closest-matches screen (realising
                    # the declared semantic, not inventing one).
                    page_name = "No results"
                    role = (
                        f"No results / closest matches state for the search on "
                        f"{src_name}. The typed query did not match: show an "
                        "empty-state message that nothing matched, plus a few "
                        "closest-match suggestion rows. Keep the search bar and "
                        "bottom navigation."
                    )
                else:
                    page_name = label[:80]
                    role = (
                        f"State reached from {src_name} after '{label}'. "
                        "Preserve the same workflow context and show the "
                        "changed value, selection, result, or confirmation."
                    )
                pages[tgt] = {
                    "name": page_name,
                    "role": role,
                    "elements": [
                        {
                            "id": f"back_from_{tgt}",
                            "type": "press_back",
                            "label": "Back",
                            "target": pid,
                        }
                    ],
                }
                created += 1
    if created:
        parsed["pages"] = pages
        print(f"[planner][target-fix] materialized {created} missing target page(s)")
    return created


def _strip_fences(text: str) -> str:
    return _FENCE_RE.sub("", text) if "```" in text else text


def _action_cost_for_edge(el_type: str) -> int:
    if el_type in _INPUT_TYPES:
        return 3
    if el_type in _TWO_ACTION_TYPES:
        return 2
    return 1


def _count_agent_actions(path: list[str], pages: dict[str, Any]) -> int:
    n = 0
    for i in range(len(path) - 1):
        src, dst = path[i], path[i + 1]
        best_cost = 1
        for el in pages.get(src, {}).get("elements", []):
            if el.get("task_excluded"):
                continue
            if el.get("target") == dst or el.get("toggle_off_target") == dst:
                et = (el.get("type") or "tap").lower()
                best_cost = _action_cost_for_edge(et)
                break
        n += best_cost
    return n


# ── Prompt builders ──────────────────────────────────────────────────

def _format_visual_requirements(seed: dict[str, Any]) -> str:
    profile = seed.get("visual_profile") or {}
    if not profile:
        return (
            "- Pick a category-specific visual identity that differs clearly "
            "from a generic rounded-card mobile template."
        )
    creative_direction = profile.get("creative_direction")
    if creative_direction:
        return "\n".join([
            f"- CREATIVE DIRECTION: {creative_direction}",
            "- Name your visual reference app in a comment at the top of "
            "style_guide (e.g. '# Inspired by: Robinhood').",
            "- style_guide: 2-3 sentences describing visual identity — "
            "color palette, typography, surface treatment, mood.",
            "- layout_guide: exact layout structure — hero placement, "
            "card sizing, navigation pattern, content density.",
            "- design_system: tokens matching the reference. "
            "radius MUST be 12-24.",
        ])
    lines = [f"- Visual preset: {profile.get('name', 'custom')}."]
    if profile.get("layout"):
        lines.append(f"- Layout idiom: {profile['layout']}.")
    if profile.get("structure"):
        lines.append(f"- App-structure direction: {profile['structure']}.")
    if profile.get("avoid"):
        lines.append(f"- Avoid: {profile['avoid']}.")
    return "\n".join(lines)


def _deep_path_block(max_task_path: int) -> str:
    floor = _horizon_floor(max_task_path)
    if max_task_path >= 10:
        return (
            f"- **DEEP-PATH STRUCTURE ({max_task_path} actions)**:\n"
            "  A typical hub→list→detail→form→confirm chain spans only\n"
            f"  5-6 actions. To reach {max_task_path} you need MULTIPLE\n"
            "  genuine intermediate layers. Build DEEP section subtrees:\n"
            "    * Home → Search/Filter → Results → Detail → Options → Form → Review → Confirm\n"
            "    * Inbox → Thread/List → Entity Detail → Context Action → Review → Confirm\n"
            "    * Dashboard → Portfolio → Stock → Trade → Order Type → Review → Confirm\n"
            "    * Explore → Destination/Stay → Date/Guest Form → Checkout → Receipt\n"
            "  Each intermediate MUST be a real page with its own role,\n"
            f"  {floor}+ outgoing elements, and honest labels.\n\n"
            "  LABEL HONESTY AT DEPTH (CRITICAL): deeper graphs have more\n"
            "  pages so label-target consistency is harder to maintain.\n"
            "  For EVERY element, verify: does the label honestly describe\n"
            "  the target page? A 'Settings' button MUST go to a settings\n"
            "  page, 'Edit Profile' MUST go to an edit form. If you need\n"
            "  to fill depth, add REAL intermediate pages (filter, sort,\n"
            "  review, preferences), not mislabeled shortcuts."
        )
    if max_task_path >= 8:
        return (
            "- **DEEP-PATH STRUCTURE**: a typical "
            "hub→list→detail→form→confirmation chain only spans 5-6 agent "
            f"actions; to reach EXACTLY {max_task_path} agent actions "
            "every task must have genuine intermediate pages:\n"
            "    * filter/sort/scope-select pages BEFORE a list\n"
            "    * multi-step forms broken into successive screens\n"
            "    * preview/review pages BEFORE confirmation\n"
            "  Each intermediate MUST be a real page with its own role "
            "and outgoing taps."
        )
    return (
        f"- At this difficulty most tasks fit a natural "
        f"hub→list→detail→action→confirmation chain (5 agent actions). "
        f"Only insert intermediates when the path-length floor "
        f"({floor}-{max_task_path} actions) demands it."
    )


def _app_primary_episode_contract(seed: dict[str, Any], task_count: int) -> str:
    meta = seed.get("seed", seed)
    catalog_tasks = seed.get("tasks") or []
    task_hints = "; ".join(
        str(t.get("name") or t.get("description") or t.get("id") or "")
        for t in catalog_tasks[: max(1, task_count)]
        if isinstance(t, dict)
    )
    semantic_profile = seed.get("semantic_profile") or {}
    profile_bits = []
    for key in ("operations", "states"):
        vals = semantic_profile.get(key) or []
        if vals:
            profile_bits.append(f"{key}: {', '.join(map(str, vals[:8]))}")
    profile_text = "; ".join(profile_bits)
    return (
        "APP-PRIMARY EPISODE CONTRACT (not a category template):\n"
        "- Infer this app's primary user value from the app description, "
        "catalog task hints, semantic profile, and the concrete entities you "
        "invent. Most emitted tasks must exercise that primary value, not "
        "shared maintenance areas such as settings/help/privacy/history.\n"
        "- Shared maintenance areas should exist as realistic distractors and "
        "occasional tasks, but they must not dominate just because they make "
        "long exact-cost paths easier.\n"
        "- If exact path length is hard, deepen the primary episode itself "
        "with stateful steps: narrow scope, pick entity, inspect details, enter "
        "or copy a value, select an option, confirm, review, receipt/status. "
        "Do not switch to unrelated settings/help/history to satisfy length.\n"
        f"- App description: {meta.get('description') or '(invented by you)'}\n"
        f"- Catalog task hints: {task_hints or '(invent fresh primary app jobs)'}\n"
        f"- Semantic profile: {profile_text or '(infer from app/category)'}\n"
    )


def build_graph_prompt(
    template_path: str | Path,
    seed: dict[str, Any],
) -> str:
    raw = Path(template_path).read_text(encoding="utf-8")
    meta = seed.get("seed", seed)
    diff = Difficulty.from_dict(seed.get("difficulty"))
    device = meta.get("device", {"width": 1080, "height": 2400})
    raw_name = (meta.get("name") or "").strip()
    raw_desc = (meta.get("description") or "").strip()
    fallback_id = (
        raw_name or meta.get("category_name") or "app"
    ).lower().replace(" ", "_")
    return Template(raw).safe_substitute(
        category_name=meta.get("category_name", "") or "(unspecified)",
        app_name=raw_name or "(invent from category)",
        app_id=meta.get("app_id", fallback_id),
        app_description=raw_desc or "(invent from category)",
        device_width=device.get("width", 1080),
        device_height=device.get("height", 2400),
        avg_elements_per_page=diff.avg_elements_per_page,
        max_density=diff.avg_elements_per_page + 2,
        max_task_path=diff.max_task_path,
        task_count=diff.task_count,
        task_path_pages=diff.max_task_path + 1,
        task_path_pages_input1=max(2, diff.max_task_path - 1),
        visual_requirements_block=_format_visual_requirements(seed),
        action_mix_block=(
            f"Use input, swipe, long_press, toggle, dropdown, checkbox, "
            f"and scroll_find only where they are natural for the app and "
            f"task. Do not force them into every task; batch diversity should "
            f"come from realistic workflows, not arbitrary controls. "
            f"Each input hop = 3 actions, each dropdown/scroll_find = 2 "
            f"actions out of the {diff.max_task_path}-action budget — "
            f"plan accordingly."
        ),
        app_primary_episode_contract=_app_primary_episode_contract(seed, diff.task_count),
        deep_path_block=_deep_path_block(diff.max_task_path),
    )


# ── LLM call helpers ─────────────────────────────────────────────────

def _call_planner_once(
    llm: LLMClient,
    prompt: str,
    out_path: Path,
    model: str,
    difficulty: Difficulty | None = None,
) -> AppConfig:
    print(f"[planner] calling {model} to generate page graph")
    yaml_text = _strip_fences(llm.generate_html(prompt)).strip()

    raw_path = out_path.with_suffix(out_path.suffix + ".raw.txt")
    raw_path.write_text(yaml_text, encoding="utf-8")

    try:
        parsed = yaml.safe_load(yaml_text)
    except yaml.YAMLError as e:
        raise ValueError(f"Invalid YAML: {e}") from e

    if not isinstance(parsed, dict) or "pages" not in parsed or "app" not in parsed:
        raise ValueError("YAML missing required keys ('app', 'pages')")

    if difficulty is not None:
        parsed["difficulty"] = {
            "avg_elements_per_page": difficulty.avg_elements_per_page,
            "task_count": difficulty.task_count,
            "max_task_path": difficulty.max_task_path,
        }

    _sanitize_raw_page_elements(parsed)
    _materialize_missing_targets_raw(parsed)
    _resolve_self_loops_raw(parsed)
    _materialize_missing_targets_raw(parsed)
    _ensure_form_submit_siblings_raw(parsed)
    _enforce_stateful_action_targets_raw(parsed)
    _propagate_state_values_raw(parsed)

    out_path.write_text(
        yaml.safe_dump(parsed, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return load_config(out_path)


def _call_planner_safe(
    llm: LLMClient,
    prompt: str,
    out_path: Path,
    model: str,
    difficulty: Difficulty | None,
    label: str = "[planner]",
) -> AppConfig:
    last_err: Exception | None = None
    retry_prompt = prompt
    raw_path = out_path.with_suffix(out_path.suffix + ".raw.txt")
    for attempt in range(3):
        try:
            return _call_planner_once(
                llm, retry_prompt, out_path, model, difficulty=difficulty,
            )
        except Exception as e:
            last_err = e
            raw_text = None
            if raw_path.exists():
                try:
                    raw_text = raw_path.read_text(encoding="utf-8")
                except OSError:
                    pass
            retry_prompt = _build_yaml_retry_prompt(prompt, e, raw_text)
            if attempt < 2:
                print(f"{label} attempt {attempt+1} failed: {e}, retrying...")
            else:
                print(f"{label} all 3 attempts failed")
    raise last_err  # type: ignore[misc]


def _build_yaml_retry_prompt(
    base_prompt: str,
    error: Exception,
    raw_text: str | None,
) -> str:
    parts = [
        base_prompt, "",
        "The previous response was invalid.",
        f"Error: {type(error).__name__}: {error}",
        "Return the COMPLETE YAML again. No markdown fences.",
    ]
    if raw_text:
        parts.extend(["", "Previous tail:", "```yaml", raw_text[-1200:], "```"])
    return "\n".join(parts)


# ── Graph validation ─────────────────────────────────────────────────

def _validate_graph(
    cfg: AppConfig,
    difficulty: Difficulty | None,
) -> list[Mismatch]:
    """Structural checks: dangling refs, density, connectivity.

    Returns a list of issues. Empty list = graph is valid.
    """
    issues: list[Mismatch] = []
    pages = cfg.pages
    page_ids = set(pages.keys())
    root = cfg.root_page

    # 1. Dangling references
    missing: dict[str, int] = {}
    for pid, pdata in pages.items():
        for el in pdata.get("elements", []):
            for key in ("target", "fallback_target", "toggle_off_target"):
                tgt = el.get(key, "")
                if tgt and tgt not in page_ids and tgt != pid:
                    missing[tgt] = missing.get(tgt, 0) + 1
    if missing:
        top = sorted(missing.items(), key=lambda x: -x[1])[:10]
        issues.append(Mismatch(
            page_id="", element_id="", label="", target_page="",
            issue=(
                f"DANGLING REFERENCES: {sum(missing.values())} elements "
                f"target non-existent pages: "
                f"{', '.join(f'{p} ({n}x)' for p, n in top)}"
            ),
            suggested_fix=(
                "Every element target MUST reference an existing page. "
                "Add the missing pages or retarget the elements."
            ),
        ))

    # 2. Reachability from root
    reachable: set[str] = set()
    if root in pages:
        reachable.add(root)
        queue: deque[str] = deque([root])
        while queue:
            node = queue.popleft()
            for el in pages.get(node, {}).get("elements", []):
                for key in ("target", "fallback_target", "toggle_off_target"):
                    tgt = el.get(key)
                    if tgt and tgt in page_ids and tgt not in reachable:
                        reachable.add(tgt)
                        queue.append(tgt)
    orphans = page_ids - reachable
    if orphans:
        issues.append(Mismatch(
            page_id="", element_id="", label="", target_page="",
            issue=(
                f"UNREACHABLE PAGES: {len(orphans)} page(s) not reachable "
                f"from root: {sorted(orphans)[:10]}"
            ),
            suggested_fix="Connect orphan pages to the graph or remove them.",
        ))

    if not difficulty:
        return issues

    # 3. Global average element density
    _LAUNCHER = {"phone_home", "app_drawer"}
    target = max(3, difficulty.avg_elements_per_page)
    densities: list[int] = []
    for pid in reachable:
        if pid in _LAUNCHER or pid.startswith("ext_app_"):
            continue
        n = sum(
            1 for el in pages.get(pid, {}).get("elements", [])
            if (el.get("type") or "").lower() not in _CHROME_TYPES
        )
        densities.append(n)
    if densities:
        avg = sum(densities) / len(densities)
        if avg < target - 1:
            issues.append(Mismatch(
                page_id="", element_id="", label="", target_page="",
                issue=(
                    f"PAGE DENSITY BELOW TARGET: average = {avg:.1f}, "
                    f"target = {target}"
                ),
                suggested_fix=(
                    f"Add more elements to pages. Every page should have "
                    f"~{target} non-chrome interactive elements."
                ),
            ))

    # 4. List-row collapse (per-entity detail pages)
    _GENERIC = {
        "back", "more", "view all", "edit", "delete", "save",
        "cancel", "confirm", "submit", "close", "home",
    }
    for pid, pdata in pages.items():
        by_target: dict[str, list[str]] = {}
        for el in pdata.get("elements", []):
            if (el.get("type") or "").lower() in _BACK_TYPES:
                continue
            tgt = el.get("target", "")
            lbl = (el.get("label") or "").strip()
            if not tgt or not lbl or lbl.lower() in _GENERIC:
                continue
            by_target.setdefault(tgt, []).append(lbl)
        for tgt, labels in by_target.items():
            distinct = {l.lower() for l in labels}
            if len(distinct) >= 3:
                issues.append(Mismatch(
                    page_id=pid, element_id="", label="", target_page=tgt,
                    issue=(
                        f"LIST-ROW COLLAPSE: page '{pid}' has "
                        f"{len(distinct)} distinct-labeled rows all "
                        f"targeting '{tgt}': {sorted(distinct)[:5]}"
                    ),
                    suggested_fix=(
                        "Each specifically-labeled row must navigate to "
                        "its OWN page. Create per-item detail pages."
                    ),
                ))

    # 5. Graph depth check — ensure enough DFS paths exist
    if difficulty and root in pages:
        test_paths = _find_paths_dfs(
            pages, root, difficulty.max_task_path, max_results=20,
        )
        if len(test_paths) < difficulty.task_count:
            issues.append(Mismatch(
                page_id="", element_id="", label="", target_page="",
                issue=(
                    f"INSUFFICIENT GRAPH DEPTH: only {len(test_paths)} "
                    f"paths of {difficulty.max_task_path} actions found, "
                    f"need {difficulty.task_count}. Graph is too shallow "
                    f"or too linear."
                ),
                suggested_fix=(
                    f"Add intermediate pages (filter/sort screens, "
                    f"review pages, settings subsections, multi-step "
                    f"wizards) to create at least {difficulty.task_count} "
                    f"distinct paths of exactly "
                    f"{difficulty.max_task_path} action cost from root."
                ),
            ))

    return issues


def _is_soft_issue(m: Mismatch) -> bool:
    text = m.issue or ""
    return text.startswith((
        "UNREACHABLE PAGES:",
        "LIST-ROW COLLAPSE:",
        "DANGLING REFERENCES:",
        "PAGE DENSITY BELOW TARGET:",
    ))


def _reachable_page_ids(pages: dict[str, Any], root: str) -> set[str]:
    if root not in pages:
        return set()
    reachable: set[str] = {root}
    queue: deque[str] = deque([root])
    while queue:
        node = queue.popleft()
        for el in pages.get(node, {}).get("elements", []):
            for key in ("target", "fallback_target", "toggle_off_target"):
                tgt = el.get(key)
                if isinstance(tgt, str) and tgt in pages and tgt not in reachable:
                    reachable.add(tgt)
                    queue.append(tgt)
    return reachable


def _task_start_policy(raw: dict[str, Any]) -> str:
    policy = str(
        ((raw.get("app") or {}).get("task_start_policy"))
        or raw.get("task_start_policy")
        or "reachable"
    ).strip().lower()
    return policy if policy in {"root", "reachable"} else "reachable"


def _pad_page_density(cfg: AppConfig, difficulty: Difficulty | None) -> int:
    """Pad density only with nearby same-workflow pages.

    Arbitrary cross-app shortcut rows make generated screenshots look unlike
    real app states and can tempt later task selection into fake paths.
    """
    if not difficulty:
        return 0
    pages = cfg.raw.get("pages") or {}
    root = cfg.raw.get("app", {}).get("root_page", "")
    reachable = _reachable_page_ids(pages, root)
    if not reachable:
        return 0

    target = max(3, difficulty.avg_elements_per_page)
    targets = [
        pid for pid in sorted(reachable)
        if pid not in {"phone_home", "app_drawer"} and not pid.startswith("ext_app_")
    ]
    inserted = 0
    for pid in sorted(reachable):
        if pid in {"phone_home", "app_drawer"} or pid.startswith("ext_app_"):
            continue
        pdata = pages.get(pid) or {}
        elems = pdata.setdefault("elements", [])
        n = sum(
            1 for el in elems
            if (el.get("type") or "").lower() not in _CHROME_TYPES
        )
        need = max(0, target - n)
        existing_ids = {str(el.get("id") or "") for el in elems}
        base = re.sub(r"[^a-z0-9]+", "_", pid.lower()).strip("_") or "page"
        existing_target_counts: dict[str, int] = {}
        for el in elems:
            tgt = str(el.get("target") or "")
            if tgt:
                existing_target_counts[tgt] = existing_target_counts.get(tgt, 0) + 1
        page_sig = _workflow_domain_tokens(
            " ".join([
                pid,
                str(pdata.get("name") or ""),
                str(pdata.get("role") or ""),
            ])
        )
        pid_prefix = re.sub(r"(_detail|_form|_review|_confirm|_success|_settings|_list|_hub|_page|_state).*$", "", base)
        candidate_targets = []
        for t in targets:
            if t == pid or existing_target_counts.get(t, 0) >= 2:
                continue
            target_page = pages.get(t) or {}
            target_text = " ".join([
                t,
                str(target_page.get("name") or ""),
                str(target_page.get("role") or ""),
            ])
            target_sig = _workflow_domain_tokens(target_text)
            t_base = re.sub(r"[^a-z0-9]+", "_", t.lower()).strip("_")
            same_prefix = bool(pid_prefix and t_base.startswith(pid_prefix[: max(4, min(10, len(pid_prefix)))]))
            same_domain = bool(page_sig and target_sig and (page_sig & target_sig))
            if same_prefix or same_domain:
                candidate_targets.append(t)
        if len(candidate_targets) < need:
            for t in targets:
                if t == pid or t in candidate_targets:
                    continue
                if existing_target_counts.get(t, 0) >= 1:
                    continue
                target_page = pages.get(t) or {}
                target_role = str(target_page.get("role") or "").lower()
                if any(k in target_role for k in ("help", "privacy", "about", "external")):
                    continue
                candidate_targets.append(t)
                if len(candidate_targets) >= need:
                    break
        for i, tgt in enumerate(candidate_targets[:need]):
            eid = f"{base}_related_{i + 1}"
            if eid in existing_ids:
                continue
            target_page = pages.get(tgt) or {}
            label = str(target_page.get("name") or tgt.replace("_", " ").title())
            elems.append({
                "id": eid,
                "type": "tap",
                "label": label,
                "target": tgt,
                "task_excluded": True,
            })
            existing_ids.add(eid)
            existing_target_counts[tgt] = existing_target_counts.get(tgt, 0) + 1
            inserted += 1
    if inserted:
        cfg.raw["pages"] = pages
        print(f"[planner][density-pad] added {inserted} related action row(s)")
    return inserted


# ── Graph repair loop ────────────────────────────────────────────────

def _build_retry_prompt(
    base_prompt: str,
    prev_yaml: str,
    issues: list[Mismatch],
    difficulty: Difficulty | None = None,
) -> str:
    feedback = "\n".join(
        f"- {m.issue}  (fix: {m.suggested_fix})" for m in issues
    )
    return (
        f"{base_prompt}\n\n"
        f"## Previous attempt had structural issues\n\n"
        f"Fix ALL of these issues in your next response:\n\n"
        f"{feedback}\n\n"
        f"Return the COMPLETE corrected YAML. Do not skip any page.\n\n"
        f"Previous YAML (for reference, do not copy verbatim):\n"
        f"```yaml\n{prev_yaml[-4000:]}\n```"
    )


def _graph_repair_loop(
    cfg: AppConfig,
    llm: LLMClient,
    graph_prompt: str,
    out_path: Path,
    model: str,
    difficulty: Difficulty | None,
    max_retries: int,
) -> tuple[AppConfig, list[Mismatch]]:
    prev_fingerprint: frozenset[str] | None = None
    for attempt in range(max_retries + 1):
        issues = _validate_graph(cfg, difficulty)
        if any((m.issue or "").startswith("PAGE DENSITY BELOW TARGET") for m in issues):
            if _pad_page_density(cfg, difficulty):
                out_path.write_text(
                    yaml.safe_dump(cfg.raw, sort_keys=False, allow_unicode=True),
                    encoding="utf-8",
                )
                cfg = load_config(out_path)
                issues = _validate_graph(cfg, difficulty)

        if not issues:
            print(f"[planner][stage1] graph check passed (attempt {attempt+1})")
            return cfg, []

        hard = [m for m in issues if not _is_soft_issue(m)]
        if not hard:
            print("[planner][stage1] only soft issues remain; accepting")
            return cfg, issues

        print(f"[planner][stage1] {len(issues)} issue(s) "
              f"(attempt {attempt+1}/{max_retries+1})")
        for m in issues:
            print(f"  · {m.issue[:120]}")

        fp = frozenset(m.issue for m in issues)
        if prev_fingerprint is not None and fp == prev_fingerprint:
            print("[planner][stage1] no progress — breaking")
            return cfg, issues
        prev_fingerprint = fp

        if attempt < max_retries:
            prev_yaml = out_path.read_text(encoding="utf-8")
            retry = _build_retry_prompt(
                graph_prompt, prev_yaml, issues, difficulty,
            )
            cfg = _call_planner_safe(
                llm, retry, out_path, model, difficulty,
                label="[planner][stage1-retry]",
            )
            _resolve_self_loops(cfg)
            _materialize_missing_targets_raw(cfg.raw)
            _ensure_form_submit_siblings_raw(cfg.raw)
            _enforce_stateful_action_targets_raw(cfg.raw)
            _propagate_state_values_raw(cfg.raw)
            _fix_list_row_collapse(cfg)
            _fix_toggle_match(cfg)
            _enforce_entity_consistency(cfg)
            _fix_label_target_alignment(cfg)
            _drop_semantic_risk_edges(cfg)
            _resolve_self_loops(cfg)
            _materialize_missing_targets_raw(cfg.raw)
            _ensure_form_submit_siblings_raw(cfg.raw)
            _enforce_stateful_action_targets_raw(cfg.raw)
            _propagate_state_values_raw(cfg.raw)
            _drop_orphan_pages(cfg)
            _pad_page_density(cfg, difficulty)
            out_path.write_text(
                yaml.safe_dump(cfg.raw, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
            cfg = load_config(out_path)

    return cfg, issues


# ── Reachability sweep ───────────────────────────────────────────────

def _drop_orphan_pages(cfg: AppConfig) -> bool:
    pages = cfg.pages
    root = cfg.root_page
    if root not in pages:
        return False

    reachable: set[str] = {root}
    frontier = [root]
    while frontier:
        nxt: list[str] = []
        for pid in frontier:
            for el in pages.get(pid, {}).get("elements", []):
                for key in ("target", "fallback_target", "toggle_off_target"):
                    tgt = el.get(key)
                    if isinstance(tgt, str) and tgt in pages and tgt not in reachable:
                        reachable.add(tgt)
                        nxt.append(tgt)
        frontier = nxt

    dropped = [pid for pid in list(pages.keys()) if pid not in reachable]
    for pid in dropped:
        pages.pop(pid, None)

    for pid, pd in pages.items():
        elems = pd.get("elements") or []
        pd["elements"] = [
            e for e in elems
            if not e.get("target") or e.get("target") in reachable
        ]

    tasks = cfg.raw.get("tasks") or []
    surviving = [
        t for t in tasks
        if isinstance(t, dict)
        and len(t.get("path") or []) >= 2
        and all(p in reachable for p in t.get("path") or [])
    ]
    cfg.raw["tasks"] = surviving

    ok = len(surviving) >= 1 and root in pages
    if dropped:
        print(f"[planner] dropped {len(dropped)} orphan page(s)")
    return ok


# ── Self-loop resolution (structural validity by construction) ──────

def _resolve_self_loops(cfg: AppConfig) -> int:
    """Programmatically fix self-loop elements by creating redirect pages.

    In real apps, actions like "Search" or "Sort" stay on the same page.
    But our page-graph model requires every element to target a DIFFERENT
    page. Instead of relying on the LLM to always get this right, we fix
    it deterministically: for each self-loop element, create a new state
    page (e.g. help_center → help_center_search) and retarget the element.

    This is a structural guarantee, not a heuristic patch — it makes
    self-loop invalidity impossible by construction.
    """
    pages = cfg.raw.get("pages") or {}
    created = 0

    for pid in list(pages.keys()):
        pdata = pages[pid]
        elements = pdata.get("elements") or []
        for el in elements:
            el_type = (el.get("type") or "tap").lower()
            if el_type in _BACK_TYPES:
                continue

            tgt = el.get("target") or ""
            if tgt != pid:
                continue

            eid = el.get("id") or "elem"
            label = el.get("label") or eid
            new_pid = f"{pid}_{eid}_result"
            if new_pid in pages:
                el["target"] = new_pid
                continue
            if el_type in _STATE_DELTA_TYPES:
                pages[new_pid] = _state_delta_page(pdata, pid, el, new_pid)
                el["target"] = new_pid
                created += 1
                continue

            new_page = {
                "name": f"{label} - Result",
                "role": f"Result state after {label} action on {pdata.get('name', pid)}",
                "elements": [
                    {
                        "id": f"back_from_{new_pid}",
                        "type": "press_back",
                        "label": "Back",
                        "target": pid,
                    },
                ],
            }

            sibling_targets = set()
            for other_el in elements:
                other_tgt = other_el.get("target") or ""
                if other_tgt and other_tgt != pid and other_tgt in pages:
                    sibling_targets.add(other_tgt)

            for i, sib_tgt in enumerate(sorted(sibling_targets)[:3]):
                sib_name = pages.get(sib_tgt, {}).get("name", sib_tgt)
                new_page["elements"].append({
                    "id": f"{new_pid}_link_{i}",
                    "type": "tap",
                    "label": sib_name,
                    "target": sib_tgt,
                })

            pages[new_pid] = new_page
            el["target"] = new_pid
            created += 1

    if created:
        cfg.raw["pages"] = pages
        print(f"[planner][self-loop-fix] created {created} redirect page(s)")

    return created


# ── LIST-ROW COLLAPSE auto-fix (structural guarantee) ─────────────

_COLLAPSE_GENERIC = {
    "back", "more", "view all", "edit", "delete", "save",
    "cancel", "confirm", "submit", "close", "home",
}


def _fix_list_row_collapse(cfg: AppConfig) -> int:
    """Fix LIST-ROW COLLAPSE by cloning target pages per element.

    When 3+ distinctly-labeled elements on one page all target the same
    page, the graph lacks per-entity detail pages. Instead of asking the
    LLM to regenerate (which loops forever), we clone the target page
    and retarget each element to its own copy — same pattern as the
    self-loop fix.
    """
    import copy as _copy

    pages = cfg.raw.get("pages") or {}
    fixed = 0

    for pid in list(pages.keys()):
        pdata = pages[pid]
        elements = pdata.get("elements") or []

        by_target: dict[str, list[dict]] = {}
        for el in elements:
            if (el.get("type") or "").lower() in _BACK_TYPES:
                continue
            tgt = el.get("target", "")
            lbl = (el.get("label") or "").strip()
            if not tgt or not lbl or lbl.lower() in _COLLAPSE_GENERIC:
                continue
            by_target.setdefault(tgt, []).append(el)

        for tgt, els in by_target.items():
            distinct = {(e.get("label") or "").lower() for e in els}
            if len(distinct) < 3 or tgt not in pages:
                continue

            tgt_page = pages[tgt]
            for i, el in enumerate(els[1:], 1):
                slug = re.sub(
                    r"[^a-z0-9]+", "_",
                    (el.get("label") or "").lower(),
                ).strip("_")[:20]
                new_pid = f"{tgt}_{slug}"
                if new_pid in pages:
                    new_pid = f"{tgt}_{slug}_{i}"
                if new_pid in pages:
                    continue

                new_page = _copy.deepcopy(tgt_page)
                lbl_text = el.get("label", "")
                new_page["name"] = f"{tgt_page.get('name', tgt)} — {lbl_text}"
                new_page["role"] = (
                    f"Detail view for '{lbl_text}' "
                    f"(from {pdata.get('name', pid)})"
                )
                pages[new_pid] = new_page
                el["target"] = new_pid
                fixed += 1

    if fixed:
        cfg.raw["pages"] = pages
        print(f"[planner][collapse-fix] split {fixed} collapsed row(s) "
              f"into per-item pages")

    return fixed


# ── Toggle match auto-fill ────────────────────────────────────────

def _fix_toggle_match(cfg: AppConfig) -> int:
    """Add missing 'match' values for toggle elements."""
    pages = cfg.raw.get("pages") or {}
    fixed = 0
    for pdata in pages.values():
        for el in pdata.get("elements") or []:
            if (el.get("type") or "").lower() == "toggle" and not el.get("match"):
                el["match"] = "on"
                fixed += 1
    if fixed:
        print(f"[planner][toggle-fix] added default match to {fixed} toggle(s)")
    return fixed


# ── Entity consistency enforcement ──────────────────────────────────

def _extract_entity_families(pages: dict[str, Any]) -> dict[str, set[str]]:
    """Group page IDs by common prefix to find entity families.

    e.g. {entity_detail_alpha, entity_detail_beta} → prefix
    "entity_detail", entities {"alpha", "beta"}.
    """
    from collections import defaultdict
    by_prefix: dict[str, set[str]] = defaultdict(set)
    for pid in pages:
        parts = pid.rsplit("_", 1)
        if len(parts) == 2 and len(parts[1]) >= 2:
            by_prefix[parts[0]].add(parts[1])
    return {prefix: entities for prefix, entities in by_prefix.items()
            if len(entities) >= 2}


def _enforce_entity_consistency(cfg: AppConfig) -> int:
    """Clone missing entity-specific pages and retarget elements.

    If the graph has entity_detail_{alpha,beta} but only action_form_beta,
    this creates action_form_alpha as a clone, then retargets elements whose
    labels mention the correct entity.

    Returns the number of pages cloned.
    """
    import copy

    pages = cfg.raw.get("pages") or {}
    families = _extract_entity_families(pages)
    if not families:
        return 0

    all_entities: set[str] = set()
    for ents in families.values():
        all_entities |= ents

    entity_of_page: dict[str, str] = {}
    for pid in pages:
        parts = pid.rsplit("_", 1)
        if len(parts) == 2 and parts[1] in all_entities:
            entity_of_page[pid] = parts[1]

    target_counts: dict[str, set[str]] = {}
    for pid, pdata in pages.items():
        for el in pdata.get("elements", []):
            tgt = el.get("target", "")
            if tgt and tgt in pages:
                target_counts.setdefault(tgt, set()).add(pid)

    cloned = 0
    for pid, pdata in list(pages.items()):
        src_entity = entity_of_page.get(pid)
        if not src_entity:
            continue

        for el in pdata.get("elements", []):
            if (el.get("type") or "").lower() in _BACK_TYPES:
                continue
            tgt = el.get("target", "")
            if not tgt or tgt not in pages:
                continue

            tgt_entity = entity_of_page.get(tgt)
            if not tgt_entity or tgt_entity == src_entity:
                continue

            tgt_prefix = tgt.rsplit("_", 1)[0]
            correct_pid = f"{tgt_prefix}_{src_entity}"
            if correct_pid in pages:
                el["target"] = correct_pid
                continue

            new_page = copy.deepcopy(pages[tgt])
            old_name = new_page.get("name", "")
            if tgt_entity in old_name.lower():
                new_page["name"] = old_name.replace(
                    tgt_entity, src_entity
                ).replace(
                    tgt_entity.upper(), src_entity.upper()
                ).replace(
                    tgt_entity.title(), src_entity.title()
                )
            new_page["role"] = (new_page.get("role") or "").replace(
                tgt_entity, src_entity
            )
            for child_el in new_page.get("elements", []):
                child_tgt = child_el.get("target", "")
                if child_tgt and child_tgt in entity_of_page:
                    child_tgt_entity = entity_of_page[child_tgt]
                    if child_tgt_entity == tgt_entity:
                        child_prefix = child_tgt.rsplit("_", 1)[0]
                        new_child = f"{child_prefix}_{src_entity}"
                        if new_child in pages or new_child == correct_pid:
                            child_el["target"] = new_child

            pages[correct_pid] = new_page
            entity_of_page[correct_pid] = src_entity
            el["target"] = correct_pid
            cloned += 1

    if cloned:
        cfg.raw["pages"] = pages
        print(f"[planner][entity-fix] cloned {cloned} entity-specific page(s)")

    return cloned


_LABEL_STOP_WORDS = frozenset({
    "a", "an", "the", "to", "for", "of", "in", "on", "at", "by",
    "and", "or", "with", "from", "your", "my", "its", "all",
    "go", "view", "open", "see", "show", "get", "set", "back",
    "new", "edit", "add", "more", "less", "sort", "filter",
    "tap", "click", "press", "swipe", "toggle",
})

_GENERIC_ACTION_TOKENS = frozenset({
    "apply", "archive", "back", "browse", "cancel", "change", "check",
    "choose", "clear", "close", "confirm", "continue", "copy", "create",
    "delete", "dismiss", "done", "download", "edit", "enable", "enter",
    "export", "finish", "hide", "keep", "launch", "leave", "make",
    "manage", "move", "mute", "next", "open", "pay", "pin", "post",
    "remove", "report", "request", "reset", "return", "review", "save",
    "select", "send", "share", "show", "sort", "start", "submit",
    "switch", "toggle", "turn", "update", "upload", "use", "verify",
    "view",
})


def _label_tokens(label: str) -> set[str]:
    """Extract meaningful tokens from element label."""
    return {
        t for t in re.findall(r"[a-z]{3,}", label.lower())
        if t not in _LABEL_STOP_WORDS
    }


def _grounding_tokens(text: str) -> set[str]:
    return _label_tokens(text) - _GENERIC_ACTION_TOKENS


def _page_tokens(pid: str, page: dict[str, Any]) -> set[str]:
    """Extract tokens from page ID + name + role for matching."""
    parts = pid.replace("_", " ")
    name = page.get("name", "")
    role = page.get("role", "")
    text = f"{parts} {name} {role}"
    return {
        t for t in re.findall(r"[a-z]{3,}", text.lower())
        if t not in _LABEL_STOP_WORDS
    }


def _task_edge_set(cfg: AppConfig) -> set[tuple[str, str]]:
    edges: set[tuple[str, str]] = set()
    for task in cfg.raw.get("tasks", []) or []:
        path = list(task.get("path", []) or [])
        for src, dst in zip(path, path[1:]):
            if isinstance(src, str) and isinstance(dst, str):
                edges.add((src, dst))
    return edges


def _fix_label_target_alignment(cfg: AppConfig) -> int:
    """Redirect elements whose label doesn't match their target page.

    For each element, computes token overlap between label and target
    page. If a better-matching page exists in the graph, redirects
    the element to it. This fixes cases like 'Textiles' pointing
    to category_main when category_textiles exists.
    """
    pages = cfg.raw.get("pages") or {}
    task_edges = _task_edge_set(cfg)
    page_token_cache: dict[str, set[str]] = {}
    for pid, pdata in pages.items():
        page_token_cache[pid] = _page_tokens(pid, pdata)

    fixed = 0
    for pid, pdata in pages.items():
        for el in pdata.get("elements") or []:
            el_type = (el.get("type") or "tap").lower()
            if el_type in _BACK_TYPES or el_type in _CHROME_TYPES:
                continue
            label = el.get("label", "")
            tgt = el.get("target", "")
            if not tgt or tgt not in pages or not label:
                continue
            if (pid, tgt) in task_edges:
                continue

            ltokens = _label_tokens(label)
            if not ltokens:
                continue

            tgt_tokens = page_token_cache.get(tgt, set())
            current_overlap = len(ltokens & tgt_tokens)
            min_overlap = min(2, len(ltokens))
            if current_overlap >= min_overlap:
                continue

            best_pid = tgt
            best_overlap = current_overlap
            for candidate_pid, candidate_tokens in page_token_cache.items():
                if candidate_pid == pid or candidate_pid == tgt:
                    continue
                overlap = len(ltokens & candidate_tokens)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_pid = candidate_pid

            if best_pid != tgt and best_overlap >= min_overlap:
                el["target"] = best_pid
                fixed += 1

    if fixed:
        cfg.raw["pages"] = pages
        print(f"[planner][label-align] redirected {fixed} element(s) "
              f"to better-matching target pages")

    return fixed


# ── Stage 2: Forward-only DFS path finding ───────────────────────────

def _find_paths_dfs(
    pages: dict[str, Any],
    root: str,
    target_actions: int,
    max_results: int = 200,
) -> list[list[str]]:
    """Find all acyclic forward-only paths with exact action count."""
    adj: dict[str, list[tuple[str, int]]] = {}
    for pid, page in pages.items():
        if page.get("task_excluded"):
            continue
        edges: list[tuple[str, int]] = []
        seen_targets: set[str] = set()
        for el in page.get("elements") or []:
            el_type = (el.get("type") or "tap").lower()
            if el_type in _BACK_TYPES:
                continue
            if el.get("task_excluded"):
                continue
            cost = _action_cost_for_edge(el_type)
            targets = [el.get("target")]
            if el_type == "toggle":
                off_tgt = el.get("toggle_off_target")
                if off_tgt:
                    targets.append(off_tgt)
            for tgt in targets:
                if not tgt or tgt == pid or tgt not in pages:
                    continue
                if pages.get(tgt, {}).get("task_excluded"):
                    continue
                if _is_generic_result_page(tgt, pages.get(tgt, {})):
                    continue
                if tgt in seen_targets:
                    continue
                seen_targets.add(tgt)
                edges.append((tgt, cost))
        adj[pid] = edges

    results: list[list[str]] = []
    stack: list[tuple[list[str], int, frozenset[str]]] = [
        ([root], 0, frozenset({root}))
    ]
    while stack and len(results) < max_results:
        path, actions, visited = stack.pop()
        if actions == target_actions:
            results.append(path)
            continue
        if actions > target_actions:
            continue
        for tgt, cost in adj.get(path[-1], []):
            if tgt in visited:
                continue
            if actions + cost > target_actions:
                continue
            stack.append((path + [tgt], actions + cost, visited | {tgt}))
    return results


# ── Path scoring & selection ─────────────────────────────────────────

_ERROR_KEYWORDS = frozenset({
    "empty", "error", "not_found", "no_results", "404",
    "search_empty", "cart_empty", "no_match",
})
_GOAL_KEYWORDS = (
    "detail", "confirm", "success", "result", "review", "receipt",
    "checkout", "order", "payment", "status", "preview",
    "summary", "complete", "done", "submitted",
)
_HUB_KEYWORDS = ("home", "dashboard", "feed", "hub", "main", "drawer")
_FORM_KEYWORDS = ("form", "edit", "create", "new", "add", "compose", "write")
_AUTH_KEYWORDS = frozenset({
    "login", "log_in", "signin", "sign_in", "signup", "sign_up",
    "register", "auth", "password", "reset_password", "forgot",
    "verify_email", "otp",
})
_DOC_LABEL_TOKENS = frozenset({
    "1099", "tax", "document", "statement", "receipt", "report",
    "certificate",
})
_MARKET_ENTITY_TOKENS = frozenset({
    "stock", "stocks", "asset", "assets", "market", "markets", "crypto",
    "bitcoin", "btc", "ethereum", "eth", "ticker", "portfolio", "holding",
})
_SECURITY_ENTITY_TOKENS = frozenset({
    "security", "password", "passcode", "biometric", "biometrics",
    "two", "factor", "auth", "authentication", "verify", "verification",
    "code", "privacy",
})
_MONEY_FLOW_TOKENS = frozenset({
    "transfer", "deposit", "withdraw", "payment", "bill", "recipient",
    "bank", "account", "amount",
})
_TRADE_TARGET_TOKENS = frozenset({
    "trade", "buy", "sell", "order", "limit", "market", "shares",
    "asset", "stock",
})
_ENTITY_STOP_TOKENS = (
    _LABEL_STOP_WORDS
    | _GENERIC_ACTION_TOKENS
    | _MARKET_ENTITY_TOKENS
    | _SECURITY_ENTITY_TOKENS
    | _MONEY_FLOW_TOKENS
    | _TRADE_TARGET_TOKENS
    | _DOC_LABEL_TOKENS
    | {
        "page", "screen", "state", "result", "results", "detail", "form",
        "review", "confirm", "confirmation", "success", "receipt", "hub",
        "home", "menu", "settings", "search", "filter", "sort", "list",
        "selected", "visible", "value", "user", "entered", "target", "item",
    }
)


def _is_auth_page_id(pid: str) -> bool:
    pid_lower = pid.lower()
    return any(kw in pid_lower for kw in _AUTH_KEYWORDS)


def _entity_keys_from_text(text: str) -> set[str]:
    low = text.lower().replace("_", " ")
    tokens = re.findall(r"[a-z][a-z0-9]{1,}", low)
    return {
        t for t in tokens
        if t not in _ENTITY_STOP_TOKENS
        and not t.isdigit()
        and not re.fullmatch(r"page_\d+", t)
    }


def _explicit_entity_keys(*items: Any) -> set[str]:
    """Return only declared entity_keys, not guessed text tokens."""
    out: set[str] = set()
    for item in items:
        if isinstance(item, dict):
            out |= _metadata_values(item.get("entity_keys"))
    return out


def _page_text(pid: str, page: dict[str, Any]) -> str:
    element_text = " ".join(
        " ".join([
            str(el.get("id", "")),
            str(el.get("label", "")),
            str(el.get("match", "")),
            " ".join(sorted(_metadata_values(el.get("workflow_scope")))),
            " ".join(sorted(_metadata_values(el.get("entity_keys")))),
            " ".join(sorted(_metadata_values(el.get("state_delta")))),
        ])
        for el in (page.get("elements") or [])
    )
    page_metadata = " ".join([
        " ".join(sorted(_metadata_values(page.get("workflow_scope")))),
        " ".join(sorted(_metadata_values(page.get("workflow_phase")))),
        " ".join(sorted(_metadata_values(page.get("entity_keys")))),
        " ".join(sorted(_metadata_values(page.get("state_keys")))),
    ])
    return f"{pid} {page.get('name', '')} {page.get('role', '')} {page_metadata} {element_text}"


def _page_identity_text(pid: str, page: dict[str, Any]) -> str:
    return f"{pid} {page.get('name', '')} {page.get('role', '')}"


def _value_tokens(text: str) -> set[str]:
    text = str(text or "").lower()
    tokens = {
        t for t in re.findall(r"[a-z0-9]+", text.lower())
        if len(t) >= 3 and t not in _LABEL_STOP_WORDS
        and not (t.isdigit() and set(t) == {"0"})
    }
    for whole, frac in re.findall(r"(?<!\d)(\d{1,9})\.(\d{2})(?!\d)", text):
        if frac == "00" and len(whole) >= 3:
            tokens.add(whole)
    for raw in re.findall(r"\d[\d,._\s]*\d", text):
        if re.fullmatch(r"\d{1,9}\.00", raw.strip()):
            continue
        compact = re.sub(r"\D+", "", raw)
        if len(compact) >= 3:
            tokens.add(compact)
    return tokens


def _page_has_value(page_text: str, value: str) -> bool:
    tokens = _value_tokens(value)
    if not tokens:
        return True
    low = page_text.lower()
    # Exact phrase catches values like "$5,000" after punctuation changes.
    compact_value = re.sub(r"\s+", " ", value.lower()).strip()
    if compact_value and compact_value in low:
        return True
    page_tokens = _value_tokens(low)
    return tokens <= page_tokens


def _meaningful_text_delta(src_text: str, dst_text: str) -> set[str]:
    src_tokens = _value_tokens(src_text)
    dst_tokens = _value_tokens(dst_text)
    ignored = {
        "updated", "state", "applied", "visible", "preserve", "same",
        "screen", "workflow", "context", "value", "selected", "option",
        "toggle", "checkbox", "checked", "after", "from", "back",
    }
    return {t for t in (dst_tokens - src_tokens) if t not in ignored}


def _looks_like_noop_state_hop(src_text: str, dst_text: str) -> bool:
    src_tokens = _value_tokens(src_text)
    dst_tokens = _value_tokens(dst_text)
    if not src_tokens or not dst_tokens:
        return src_text.strip().lower() == dst_text.strip().lower()
    overlap = len(src_tokens & dst_tokens) / max(1, len(src_tokens | dst_tokens))
    return overlap >= 0.96 and not _meaningful_text_delta(src_text, dst_text)


def _conversation_context_tokens(source_page: dict[str, Any]) -> set[str]:
    text = " ".join([
        str(source_page.get("name") or ""),
        str(source_page.get("role") or ""),
    ])
    tokens = _value_tokens(text)
    # Keep content-bearing tokens only; chrome/contact labels can change.
    return {
        t for t in tokens
        if t not in {
            "chat", "message", "messages", "conversation", "thread",
            "reply", "send", "composer", "input", "today", "yesterday",
        }
    }


def _is_generic_result_page(pid: str, page: dict[str, Any]) -> bool:
    """Detect connector pages created to repair graph shape, not app states."""
    name = str(page.get("name") or "").strip().lower()
    role = str(page.get("role") or "").strip().lower()
    if role.startswith("result after "):
        return True
    if role.startswith("state reached from ") and "preserve the same workflow context" in role:
        return True
    if name.endswith(" result"):
        non_back = [
            el for el in (page.get("elements") or [])
            if (el.get("type") or "").lower() not in _BACK_TYPES
        ]
        generated = [
            el for el in non_back
            if any(x in str(el.get("id") or "").lower()
                   for x in ("_nav_", "_related_", "_link_"))
        ]
        if non_back and len(generated) >= max(1, len(non_back) - 1):
            return True
    return False


def _state_transition_contract_issue(
    src: str,
    dst: str,
    el: dict[str, Any],
    pages: dict[str, Any],
) -> str | None:
    """Reject graph-connected hops that do not preserve the action state."""
    et = (el.get("type") or "tap").lower()
    if et in _BACK_TYPES or et in _CHROME_TYPES:
        return None
    dst_page = pages.get(dst, {})
    src_page = pages.get(src, {})
    src_text = _page_text(src, src_page)
    dst_text = _page_text(dst, dst_page)
    dst_role = str(dst_page.get("role") or "")
    explicit_state_delta = dst_role.startswith("Updated state of ")

    if et in _INPUT_TYPES or et in {"dropdown", "scroll_find"}:
        match = str(el.get("match") or "").strip()
        if match and not _page_has_value(dst_text, match):
            return f"{et} match {match!r} not visible in target {dst}"
        if _is_generic_result_page(dst, dst_page):
            return f"{et} routes to generic result page {dst}"
        action_tokens = _label_tokens(
            " ".join([
                str(el.get("label") or ""),
                str(el.get("id") or ""),
            ])
        )
        dst_tokens = _page_tokens(dst, dst_page)
        if (
            et in _INPUT_TYPES
            and action_tokens & {"search", "find", "query"}
            and dst_tokens & {"detail", "buy", "trade", "order", "review"}
            and not (dst_tokens & {"search", "results", "result", "list"})
            and not (match and _page_has_value(dst_text, match))
            and not (
                _entity_keys_from_text(
                    f"{el.get('label') or ''} {el.get('id') or ''} {match}"
                )
                & _entity_keys_from_text(dst_text)
            )
        ):
            return f"search input target {dst} bypasses visible result state"
        if et in _INPUT_TYPES and action_tokens & {"search", "find", "query"}:
            query_tokens = _grounding_tokens(str(match or ""))
            target_identity_tokens = _grounding_tokens(
                " ".join([
                    dst,
                    str(dst_page.get("name") or ""),
                ])
            )
            if (
                query_tokens
                and target_identity_tokens
                and query_tokens.isdisjoint(target_identity_tokens)
                and not (dst_tokens & {"search", "results", "result", "list"})
            ):
                return (
                    f"search query token(s) {sorted(query_tokens)[:4]} "
                    f"do not surface in target identity {sorted(target_identity_tokens)[:6]}"
                )
        if (
            et == "dropdown"
            and not explicit_state_delta
            and _looks_like_noop_state_hop(src_text, dst_text)
        ):
            return f"dropdown target {dst} has no visible state/result change"
        if (
            et in _INPUT_TYPES
            and _looks_like_message_entry(src, src_page, el)
            and "COPY THESE PRIOR VISIBLE THREAD DETAILS" not in str(dst_page.get("role") or "")
        ):
            src_ctx = _conversation_context_tokens(src_page)
            dst_tokens = _value_tokens(dst_text)
            missing_ctx = {t for t in src_ctx if t not in dst_tokens}
            if len(src_ctx) >= 4 and len(missing_ctx) > max(1, len(src_ctx) // 2):
                return f"message target {dst} drops prior conversation context"

    if et in {"checkbox", "toggle"}:
        if _is_generic_result_page(dst, dst_page):
            return f"{et} routes to generic result page {dst}"
        if not explicit_state_delta and _looks_like_noop_state_hop(src_text, dst_text):
            return f"{et} target {dst} has no visible state change"

    return None


_COMMIT_PAGE_TOKENS = frozenset({
    "review", "confirm", "confirmation", "receipt", "success",
    "order", "booking", "schedule", "scheduled", "transfer",
    "payment", "checkout",
})


def _path_unearned_state_issue(path: list[str], pages: dict[str, Any]) -> str | None:
    """Reject review/confirm states containing values never produced by actions."""
    if len(path) < 2:
        return None
    path_action_values: set[str] = set()
    has_input = False
    for src, dst in zip(path, path[1:]):
        el = _edge_for_hop(pages, src, dst) or {}
        et = (el.get("type") or "tap").lower()
        action_label = " ".join([
            str(el.get("label") or ""),
            str(el.get("id") or ""),
        ]).lower()
        if et in _INPUT_TYPES:
            has_input = True
        if et in _INPUT_TYPES:
            # Search/query terms ground the entity/list transition, but they
            # do not need to be repeated verbatim on every downstream picker.
            is_search_entry = (
                et in _INPUT_TYPES
                and any(x in action_label for x in ("search", "query", "find"))
            )
            is_message_entry = _looks_like_message_entry(src, pages.get(src, {}), el)
            if not (is_search_entry or is_message_entry):
                path_action_values |= _value_tokens(str(el.get("match") or ""))

    terminal = path[-1]
    terminal_text = _page_text(terminal, pages.get(terminal, {}))
    terminal_tokens = _value_tokens(terminal_text)
    page_kind_tokens = _label_tokens(terminal_text)

    if not (page_kind_tokens & _COMMIT_PAGE_TOKENS):
        return None

    money_or_quantity = bool(re.search(r"[$¥€£₩₹]\s*\d|\b\d{2,}(?:[,.]\d{3})*\b", terminal_text))
    date_or_time = bool(
        re.search(
            r"\b(today|tomorrow|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|"
            r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
            r"\d{1,2}:\d{2})\b",
            terminal_text.lower(),
        )
    )

    # Prices, counts, dates, and times can be intrinsic readouts in commerce,
    # travel, calendar, and finance apps. Only require preservation for values
    # that were actually typed by the user earlier in the path.

    if path_action_values:
        missing = path_action_values - terminal_tokens
        # A commit/review page that loses the selected/typed value is not a
        # usable supervision target.
        if missing:
            return f"commit page {terminal} does not preserve action value(s) {sorted(missing)[:3]}"
    return None


def _workflow_domain_tokens(text: str) -> set[str]:
    tokens = _label_tokens(text)
    out: set[str] = set()
    if tokens & _MARKET_ENTITY_TOKENS:
        out.add("market")
    if tokens & _SECURITY_ENTITY_TOKENS:
        out.add("security")
    if tokens & _MONEY_FLOW_TOKENS:
        out.add("money_flow")
    if tokens & _DOC_LABEL_TOKENS:
        out.add("document")
    return out


def _metadata_values(value: Any) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, (list, tuple, set)):
        raw = " ".join(str(v) for v in value if str(v).strip())
    else:
        raw = str(value)
    return {
        re.sub(r"[^a-z0-9_.:-]+", "_", tok.lower()).strip("_")
        for tok in re.split(r"[\s,;/|]+", raw)
        if tok and re.sub(r"[^a-z0-9_.:-]+", "_", tok.lower()).strip("_")
    }


def _workflow_scope_for_hop(
    src: str,
    dst: str,
    el: dict[str, Any],
    pages: dict[str, Any],
) -> set[str]:
    values: set[str] = set()
    values |= _metadata_values(el.get("workflow_scope"))
    values |= _metadata_values((pages.get(src, {}) or {}).get("workflow_scope"))
    values |= _metadata_values((pages.get(dst, {}) or {}).get("workflow_scope"))
    return values


def _path_has_workflow_metadata(path: list[str], pages: dict[str, Any]) -> bool:
    for src, dst in zip(path, path[1:]):
        el = _edge_for_hop(pages, src, dst) or {}
        if (
            _metadata_values(el.get("workflow_scope"))
            or _metadata_values(el.get("entity_keys"))
            or _metadata_values(el.get("state_delta"))
            or _metadata_values((pages.get(src, {}) or {}).get("workflow_scope"))
            or _metadata_values((pages.get(dst, {}) or {}).get("workflow_scope"))
            or _metadata_values((pages.get(src, {}) or {}).get("entity_keys"))
            or _metadata_values((pages.get(dst, {}) or {}).get("entity_keys"))
            or _metadata_values((pages.get(src, {}) or {}).get("state_keys"))
            or _metadata_values((pages.get(dst, {}) or {}).get("state_keys"))
        ):
            return True
    return False


def _path_metadata_contract_issue(path: list[str], pages: dict[str, Any]) -> str | None:
    """Validate explicit workflow metadata when the graph provides it.

    This is the non-heuristic path: generated pages/edges declare their
    workflow ledger, and Stage2 rejects paths that switch ledgers or lose
    typed/selected state before a commit/review terminal.
    """
    entity_ledger: set[str] = set()
    state_ledger: set[str] = set()
    workflow_scopes: set[str] = set()
    has_any_metadata = False
    root = path[0]
    for src, dst in zip(path, path[1:]):
        src_page = pages.get(src, {}) or {}
        dst_page = pages.get(dst, {}) or {}
        el = _edge_for_hop(pages, src, dst) or {}
        if src == root:
            hop_scopes = _metadata_values(dst_page.get("workflow_scope"))
        else:
            hop_scopes = (
                _metadata_values(el.get("workflow_scope"))
                | _metadata_values(dst_page.get("workflow_scope"))
            )
        if hop_scopes:
            has_any_metadata = True
            workflow_scopes |= hop_scopes
        before_entities = set(entity_ledger)
        before_state = set(state_ledger)
        entity_ledger |= _metadata_values(src_page.get("entity_keys"))
        entity_ledger |= _metadata_values(el.get("entity_keys"))
        entity_ledger |= _metadata_values(dst_page.get("entity_keys"))
        state_ledger |= _metadata_values(src_page.get("state_keys"))
        state_ledger |= _metadata_values(el.get("state_delta"))
        state_ledger |= _metadata_values(dst_page.get("state_keys"))
        if entity_ledger != before_entities or state_ledger != before_state:
            has_any_metadata = True

    if not has_any_metadata:
        return "missing workflow metadata contract on task path"

    terminal = path[-1]
    terminal_text = _page_text(terminal, pages.get(terminal, {}))
    terminal_tokens = _label_tokens(terminal_text)
    if terminal_tokens & _COMMIT_PAGE_TOKENS:
        terminal_state = _metadata_values((pages.get(terminal, {}) or {}).get("state_keys"))
        missing_state = {
            s for s in state_ledger
            if "=" in s and s not in terminal_state and s not in _metadata_values(terminal_text)
        }
        if missing_state:
            return f"terminal {terminal} does not preserve state_keys {sorted(missing_state)[:4]}"
    return None


def _path_area_jump_issue(path: list[str], pages: dict[str, Any]) -> str | None:
    """Validate task episode continuity through explicit workflow metadata."""
    metadata_issue = _path_metadata_contract_issue(path, pages)
    if metadata_issue:
        return metadata_issue
    return None


def _path_semantic_risk(
    path: list[str],
    pages: dict[str, Any],
    *,
    check_edge_grounding: bool = True,
) -> str | None:
    """Reject candidate paths likely to be dropped or semantically incoherent.

    This is deliberately narrow: it catches known hard-fail classes while
    leaving normal long workflows and repeated operations available.
    """
    auth_pages = [pid for pid in path if _is_auth_page_id(pid)]
    if auth_pages:
        return f"auth pages {auth_pages[:3]}"

    for src, dst in zip(path, path[1:]):
        el = _edge_for_hop(pages, src, dst) or {}
        if check_edge_grounding:
            edge_risk = _edge_semantic_risk(src, dst, el, pages)
            if edge_risk:
                return edge_risk
        state_issue = _state_transition_contract_issue(src, dst, el, pages)
        if state_issue:
            return state_issue

    unearned = _path_unearned_state_issue(path, pages)
    if unearned:
        return unearned
    area_jump = _path_area_jump_issue(path, pages)
    if area_jump:
        return area_jump
    terminal_tokens = _page_tokens(path[-1], pages.get(path[-1], {}))
    return None


def _edge_semantic_risk(
    src: str,
    dst: str,
    el: dict[str, Any],
    pages: dict[str, Any],
) -> str | None:
    if _is_launcher_path_page(src):
        return None
    label = str(el.get("label") or el.get("id") or "")
    match = str(el.get("match") or "")
    src_text = _page_text(src, pages.get(src, {}))
    dst_text = _page_text(dst, pages.get(dst, {}))
    edge_text = f"{label} {match}"

    dst_tokens = _page_tokens(dst, pages.get(dst, {}))
    content_tokens = _grounding_tokens(edge_text)
    if content_tokens:
        dst_entities_for_grounding = _entity_keys_from_text(dst_text)
        if (
            content_tokens.isdisjoint(dst_tokens)
            and not (_explicit_entity_keys(el) and dst_entities_for_grounding)
            and not any(g in dst.lower() for g in _GOAL_KEYWORDS)
        ):
            return (
                f"ungrounded action target: {label!r} does not surface "
                f"{sorted(content_tokens)[:4]} in {dst}"
            )
    # NOTE: the finance-specific guards that used to live here ('document
    # label routes to trade target', 'opposite financial flow' via
    # _OPPOSITE_FLOW_TOKENS) were removed — they only fired for one domain.
    # The domain-agnostic ungrounded-target check above, plus the planner
    # prompt rule ("never wire a control to a page whose purpose contradicts
    # the control's label"), cover the same intent for every category.
    return None


def _drop_semantic_risk_edges(cfg: AppConfig) -> int:
    pages = cfg.raw.get("pages") or {}
    task_edges = _task_edge_set(cfg)
    dropped = 0
    for pid, page in pages.items():
        kept: list[dict[str, Any]] = []
        for el in page.get("elements") or []:
            et = (el.get("type") or "tap").lower()
            dst = el.get("target") or el.get("toggle_off_target") or ""
            if et in _BACK_TYPES or et in _CHROME_TYPES or not dst or dst not in pages:
                kept.append(el)
                continue
            if (pid, dst) in task_edges:
                kept.append(el)
                continue
            if _edge_semantic_risk(pid, dst, el, pages):
                dropped += 1
                continue
            kept.append(el)
        page["elements"] = kept
    if dropped:
        cfg.raw["pages"] = pages
        print(f"[planner][semantic-edge-fix] dropped {dropped} risky edge(s)")
    return dropped


def _is_error_page(pid: str, pages: dict[str, Any]) -> bool:
    if any(kw in pid.lower() for kw in _ERROR_KEYWORDS):
        return True
    role = (pages.get(pid, {}).get("role") or "").lower()
    return any(kw in role for kw in ("no result", "empty", "not found", "error"))


def _page_has_unfilled_required_entry(page: dict[str, Any]) -> bool:
    text = _page_text("", page).lower()
    if re.search(
        r"\b(enter|type|select|choose|add|provide)\b.{0,32}"
        r"\b(amount|date|title|name|guest|quantity|shares|promo|code)\b",
        text,
    ):
        return True
    for el in page.get("elements") or []:
        et = str(el.get("type") or "").lower()
        label_text = " ".join([
            str(el.get("id") or ""),
            str(el.get("label") or ""),
        ]).lower()
        if (
            et in _INPUT_TYPES
            and not str(el.get("match") or "").strip()
            and re.search(r"\b(required|enter|type|input|field)\b", label_text)
        ):
            return True
    return False


def _task_needs_committed_terminal(text: str) -> bool:
    low = text.lower()
    return any(
        x in low
        for x in (
            "buy", "purchase", "order", "trade", "checkout", "pay",
            "book", "reserve", "reservation", "schedule", "meeting",
            "send", "message", "reply",
        )
    )


def _path_has_required_transaction_entry(
    path: list[str],
    pages: dict[str, Any],
) -> bool:
    for src, dst in zip(path, path[1:]):
        el = _edge_for_hop(pages, src, dst) or {}
        et = str(el.get("type") or "tap").lower()
        label_text = " ".join([
            str(el.get("label") or ""),
            str(el.get("id") or ""),
            str(el.get("match") or ""),
        ]).lower()
        if et in _INPUT_TYPES and (
            any(x in label_text for x in ("amount", "quantity", "shares", "usd", "price"))
            or bool(re.search(r"[$¥€£₩₹]\s*\d|\b\d+(?:[,.]\d+)?\b", label_text))
        ):
            return True
    return False


def _bfs_section_map(pages: dict[str, Any], root: str) -> dict[str, str]:
    """Map each page to its first-level section (child of root).

    Paths crossing sections get penalized — real app tasks stay within
    one section (e.g. Settings flow doesn't detour through Send Money).
    """
    fwd: dict[str, list[str]] = {}
    for pid, page in pages.items():
        if page.get("task_excluded"):
            continue
        for el in page.get("elements") or []:
            if (el.get("type") or "").lower() in _BACK_TYPES:
                continue
            if el.get("task_excluded"):
                continue
            for _k in ("target", "toggle_off_target"):
                tgt = el.get(_k) or ""
                if tgt and tgt != pid and tgt in pages:
                    if pages.get(tgt, {}).get("task_excluded"):
                        continue
                    if _is_generic_result_page(tgt, pages.get(tgt, {})):
                        continue
                    fwd.setdefault(pid, []).append(tgt)

    section: dict[str, str] = {root: ""}
    queue: deque[tuple[str, str]] = deque()
    for child in fwd.get(root, []):
        if child not in section:
            section[child] = child
            queue.append((child, child))
    while queue:
        node, sec = queue.popleft()
        for child in fwd.get(node, []):
            if child not in section:
                section[child] = sec
                queue.append((child, sec))
    return section


def _is_launcher_path_page(pid: str) -> bool:
    return pid in {"phone_home", "app_drawer"} or pid.startswith("home_open_")


def _workflow_quality_issue(
    path: list[str],
    pages: dict[str, Any],
    description: str = "",
) -> str | None:
    """Reject paths that are connected but do not read like human workflows."""
    if len(path) < 2:
        return "too short"

    desc_low = description.lower()
    terminal = path[-1]
    terminal_low = terminal.lower()
    terminal_text = _page_text(terminal, pages.get(terminal, {})).lower()
    path_action_text = " ".join(
        " ".join([
            str((_edge_for_hop(pages, src, dst) or {}).get("label") or ""),
            str((_edge_for_hop(pages, src, dst) or {}).get("id") or ""),
            str((_edge_for_hop(pages, src, dst) or {}).get("match") or ""),
        ])
        for src, dst in zip(path, path[1:])
    )
    workflow_text = " ".join([description, " ".join(path), path_action_text]).lower()
    intent_text = " ".join([description, path_action_text]).lower()

    # A task should normally finish at a result/review/detail/state page, not
    # at a global navigation surface created only to maintain connectivity.
    if (
        any(x in terminal_low for x in ("home", "dashboard", "drawer", "hub"))
        and not any(x in terminal_text for x in _GOAL_KEYWORDS)
    ):
        return f"terminal is navigation surface {terminal}"
    if _is_error_page(terminal, pages):
        return f"terminal is error/empty page {terminal}"
    if _is_generic_result_page(terminal, pages.get(terminal, {})):
        return f"terminal is generic connector result page {terminal}"
    if pages.get(terminal, {}).get("task_excluded"):
        return f"terminal is task-excluded helper page {terminal}"
    if _page_has_unfilled_required_entry(pages.get(terminal, {})):
        return f"terminal is incomplete required-entry form {terminal}"
    if (
        _task_needs_committed_terminal(intent_text)
        and _page_has_unfilled_required_entry(pages.get(terminal, {}))
        and not any(x in terminal_text for x in ("review", "confirm", "success", "sent", "saved", "scheduled"))
    ):
        return f"terminal is incomplete required-entry form {terminal}"
    if (
        any(x in intent_text for x in ("buy", "purchase", "order", "trade"))
        and any(x in terminal_text for x in ("enter amount", "investment amount", "amount in"))
    ):
        return f"purchase/order path stops before amount is entered at {terminal}"

    bad_intermediates = []
    for pid in path[1:-1]:
        low = pid.lower()
        if pages.get(pid, {}).get("task_excluded"):
            bad_intermediates.append(pid)
        if _is_generic_result_page(pid, pages.get(pid, {})):
            bad_intermediates.append(pid)
        if "search_empty" in low:
            bad_intermediates.append(pid)
        if any(x in low for x in ("_shortcut_", "_link_", "_nav_")):
            bad_intermediates.append(pid)
        if "logout" in low and "logout" not in desc_low and "sign out" not in desc_low:
            bad_intermediates.append(pid)
    if bad_intermediates:
        return f"unlikely intermediate page(s) {bad_intermediates[:3]}"

    if any(x in terminal_low for x in ("_shortcut_", "_link_", "_nav_")):
        return f"terminal is generated shortcut page {terminal}"

    area_jump = _path_area_jump_issue(path, pages)
    if area_jump:
        return area_jump

    for src, dst in zip(path, path[1:]):
        # For coarse workflow direction, classify the screen from stable page
        # identity only. Role text often mentions CTAs available on the page
        # (for example "Review Order button"), which must not turn an input
        # form into a review screen.
        src_state_tokens = _label_tokens(
            " ".join([
                src,
                str((pages.get(src, {}) or {}).get("name") or ""),
            ])
        )
        dst_state_tokens = _label_tokens(
            " ".join([
                dst,
                str((pages.get(dst, {}) or {}).get("name") or ""),
            ])
        )
        el = _edge_for_hop(pages, src, dst) or {}
        label_tokens = _label_tokens(str(el.get("label") or el.get("id") or ""))
        if (
            src_state_tokens & {"review", "confirm", "confirmation", "checkout"}
            and not src_state_tokens & {"form", "input", "enter"}
            and dst_state_tokens & {"form", "buy", "trade", "order", "settings"}
            and not dst_state_tokens & {"review", "confirm", "confirmation", "success"}
            and not label_tokens & {"edit", "change", "back"}
        ):
            return f"reverse commit-flow hop {src}->{dst}"
        if (
            src_state_tokens & {"withdraw", "deposit", "cash", "transfer"}
            and dst_state_tokens & {"stock", "stocks", "asset", "market", "search"}
            and not (src_state_tokens & dst_state_tokens)
            ):
            return f"cash-flow to market-search jump {src}->{dst}"

    if (
        any(x in intent_text for x in ("buy", "purchase", "order", "trade"))
        and any(x in terminal_text for x in ("review", "confirm", "confirmation", "success", "receipt"))
        and not _path_has_required_transaction_entry(path, pages)
    ):
        return f"transaction path reaches {terminal} without amount/quantity entry"

    return None


def _extend_path_to_exact_cost(
    path: list[str],
    pages: dict[str, Any],
    target_cost: int,
    description: str,
) -> list[str] | None:
    """Extend a valid LLM workflow from its terminal to exact difficulty.

    This is intentionally narrow: it never replaces the LLM's workflow prefix.
    It only appends a short coherent follow-up when the LLM stopped a few
    actions early, such as opening a receipt/detail/status page after submit.
    """
    current_cost = _count_agent_actions(path, pages)
    remaining = target_cost - current_cost
    if remaining <= 0 or remaining > 4:
        return None

    visited = set(path)
    starts = [(path, remaining, visited)]
    candidates: list[list[str]] = []
    while starts and len(candidates) < 20:
        cur_path, left, cur_visited = starts.pop()
        if left == 0:
            if _workflow_quality_issue(cur_path, pages, description) is None:
                candidates.append(cur_path)
            continue
        src = cur_path[-1]
        for el in pages.get(src, {}).get("elements", []) or []:
            et = (el.get("type") or "tap").lower()
            if et in _BACK_TYPES or el.get("task_excluded"):
                continue
            cost = _action_cost_for_edge(et)
            if cost > left:
                continue
            targets = [el.get("target")]
            if et == "toggle":
                targets.append(el.get("toggle_off_target"))
            for tgt in targets:
                if not tgt or tgt == src or tgt not in pages or tgt in cur_visited:
                    continue
                next_path = cur_path + [tgt]
                if _path_semantic_risk(next_path, pages):
                    continue
                # Intermediate extension pages should not introduce obvious
                # unrelated detours. Terminal quality is checked at left == 0.
                if left - cost > 0:
                    partial_issue = _workflow_quality_issue(
                        next_path + [next_path[-1]], pages, description,
                    )
                    if partial_issue and "terminal is" not in partial_issue:
                        continue
                starts.append((next_path, left - cost, cur_visited | {tgt}))

    if not candidates:
        return None
    root = path[0]
    section_map = _bfs_section_map(pages, root)
    candidates.sort(
        key=lambda p: _path_coherence_score(p, pages, section_map),
        reverse=True,
    )
    return candidates[0]


def _repair_path_to_llm_terminal(
    proposed_path: list[str],
    pages: dict[str, Any],
    root: str,
    target_cost: int,
    description: str,
) -> list[str] | None:
    """Find an exact connected path to the terminal chosen by the LLM."""
    if len(proposed_path) < 2:
        return None
    terminal = proposed_path[-1]
    if terminal not in pages or terminal == root:
        return None

    candidates: list[list[str]] = []
    stack: list[tuple[list[str], int, frozenset[str]]] = [
        ([root], 0, frozenset({root}))
    ]
    while stack and len(candidates) < 40:
        cur_path, cost_so_far, visited = stack.pop()
        src = cur_path[-1]
        if cost_so_far == target_cost:
            if src == terminal and _workflow_quality_issue(cur_path, pages, description) is None:
                candidates.append(cur_path)
            continue
        if cost_so_far > target_cost:
            continue
        for el in pages.get(src, {}).get("elements", []) or []:
            et = (el.get("type") or "tap").lower()
            if et in _BACK_TYPES or el.get("task_excluded"):
                continue
            edge_cost = _action_cost_for_edge(et)
            if cost_so_far + edge_cost > target_cost:
                continue
            targets = [el.get("target")]
            if et == "toggle":
                targets.append(el.get("toggle_off_target"))
            for tgt in targets:
                if not tgt or tgt == src or tgt not in pages or tgt in visited:
                    continue
                next_path = cur_path + [tgt]
                if _path_semantic_risk(next_path, pages):
                    continue
                stack.append((next_path, cost_so_far + edge_cost, visited | {tgt}))

    if not candidates:
        return None
    section_map = _bfs_section_map(pages, root)
    candidates.sort(
        key=lambda p: _path_coherence_score(p, pages, section_map),
        reverse=True,
    )
    return candidates[0]


def _path_coherence_score(
    path: list[str],
    pages: dict[str, Any],
    section_map: dict[str, str],
) -> float:
    """Score path quality. Higher = better.

    Rewards: goal-page terminal (+15)
    Penalises: error intermediates (-50), hub terminal (-30),
               form terminal (-25), section crossings (-20 each)
    """
    if len(path) < 2:
        return 0.0

    score = 100.0

    # Error page intermediates
    for pid in path[1:-1]:
        if _is_error_page(pid, pages):
            score -= 50.0

    # Terminal page quality
    terminal = path[-1].lower()
    if any(g in terminal for g in _GOAL_KEYWORDS):
        score += 15.0
    if any(h in terminal for h in _HUB_KEYWORDS):
        score -= 30.0
    if _is_error_page(path[-1], pages):
        score -= 20.0

    # Form terminal: tasks should end at confirmation, not at the form
    if any(f in terminal for f in _FORM_KEYWORDS):
        has_input = any(
            (el.get("type") or "").lower() in _INPUT_TYPES
            for el in pages.get(path[-1], {}).get("elements", [])
        )
        if has_input:
            score -= 40.0
    if _page_has_unfilled_required_entry(pages.get(path[-1], {})):
        score -= 60.0

    # Bonus: path through form ending at confirmation/success
    has_form_intermediate = any(
        any(f in path[j].lower() for f in _FORM_KEYWORDS)
        and any(
            (el.get("type") or "").lower() in _INPUT_TYPES
            for el in pages.get(path[j], {}).get("elements", [])
        )
        for j in range(1, len(path) - 1)
    )
    if has_form_intermediate and any(g in terminal for g in _GOAL_KEYWORDS):
        score += 25.0

    # Section coherence: penalize cross-section navigation
    sections: list[str] = []
    for pid in path:
        sec = section_map.get(pid, "")
        if sec and (not sections or sections[-1] != sec):
            sections.append(sec)
    score -= max(0, len(sections) - 1) * 20.0

    return score


def _select_diverse_paths(
    candidates: list[list[str]],
    pages: dict[str, Any],
    task_count: int,
) -> list[list[str]]:
    """Select diverse, high-quality paths avoiding duplicates."""
    root = candidates[0][0] if candidates else ""
    section_map = _bfs_section_map(pages, root) if root else {}

    def action_types(path: list[str]) -> set[str]:
        types: set[str] = set()
        for i in range(len(path) - 1):
            for el in pages.get(path[i], {}).get("elements", []):
                if el.get("task_excluded"):
                    continue
                tgt = el.get("target") or el.get("toggle_off_target")
                if tgt == path[i + 1]:
                    types.add((el.get("type") or "tap").lower())
        return types

    def signature(path: list[str]) -> tuple[str, str]:
        return (path[-2] if len(path) >= 2 else "", path[-1])

    # Score all candidates
    scored = []
    tap_only_scored = []
    for path in candidates:
        types = action_types(path)
        has_input = bool(types & _INPUT_TYPES)
        has_lp = "long_press" in types
        has_swipe = "swipe" in types
        has_two_act = bool(types & _TWO_ACTION_TYPES)
        has_toggle = "toggle" in types or "checkbox" in types
        non_tap = len(types - {"tap"})
        diversity = (non_tap * 15 + has_input * 20 + has_lp * 15
                     + has_swipe * 5 + has_two_act * 10 + has_toggle * 8)
        coherence = _path_coherence_score(path, pages, section_map)
        entry = (diversity + coherence, types, path)
        if types == {"tap"} or not types:
            tap_only_scored.append(entry)
        else:
            scored.append(entry)
    scored.sort(key=lambda x: -x[0])
    tap_only_scored.sort(key=lambda x: -x[0])

    # Greedy selection with diversity enforcement
    selected: list[list[str]] = []
    used_sigs: set[tuple[str, str]] = set()
    used_terminals: set[str] = set()
    covered_pages: set[str] = set()
    covered_profiles: list[frozenset[str]] = []

    def _pick_best(pool):
        best_path = None
        best_score = -999.0
        for base_score, types, path in pool:
            sig = signature(path)
            if sig in used_sigs or path[-1] in used_terminals:
                continue
            inner = set(path[1:])
            overlap = len(inner & covered_pages)
            novelty = max(0, len(inner) - overlap) * 5.0
            profile = frozenset(types)
            profile_penalty = sum(
                30.0 for prev in covered_profiles if prev == profile
            )
            final = base_score + novelty - overlap * 8.0 - profile_penalty
            if final > best_score:
                best_score = final
                best_path = path
        return best_path

    for _ in range(task_count):
        best_path = _pick_best(scored)
        if best_path is None:
            best_path = _pick_best(tap_only_scored)
        if best_path is None:
            break
        selected.append(best_path)
        used_sigs.add(signature(best_path))
        used_terminals.add(best_path[-1])
        covered_pages.update(best_path[1:])
        covered_profiles.append(frozenset(action_types(best_path)))

    if len(selected) < task_count:
        for _, _, path in scored:
            if signature(path) not in used_sigs:
                selected.append(path)
                used_sigs.add(signature(path))
                if len(selected) >= task_count:
                    break

    return selected


def _path_diversity_tokens(path: list[str], pages: dict[str, Any]) -> set[str]:
    """Tokens used to detect near-duplicate task episodes.

    We intentionally combine page ids, page names, terminal hops, and action
    labels. Page ids catch graph-level duplicates, while labels catch cloned
    pages that expose the same user workflow under slightly different ids.
    """
    tokens: set[str] = set()
    for idx, pid in enumerate(path):
        if idx == 0:
            continue
        page = pages.get(pid, {}) or {}
        name = str(page.get("name") or pid).strip().lower()
        tokens.add(f"p:{pid}")
        if name:
            tokens.add(f"n:{re.sub(r'[^a-z0-9]+', '_', name).strip('_')}")
    for i in range(len(path) - 1):
        src = path[i]
        dst = path[i + 1]
        for el in pages.get(src, {}).get("elements", []) or []:
            if el.get("task_excluded"):
                continue
            targets = [
                el.get("target"),
                el.get("toggle_on_target"),
                el.get("toggle_off_target"),
                el.get("checked_target"),
                el.get("unchecked_target"),
            ]
            if dst not in targets:
                continue
            verb = str(el.get("type") or "tap").lower()
            label = str(el.get("label") or el.get("id") or "").strip().lower()
            label = re.sub(r"[^a-z0-9]+", "_", label).strip("_")
            tokens.add(f"e:{src}->{dst}:{verb}:{label}")
            tokens.add(f"v:{verb}")
            if label:
                tokens.add(f"l:{label}")
            break
    if len(path) >= 2:
        tokens.add(f"terminal:{path[-2]}->{path[-1]}")
    return tokens


def _path_overlap_ratio(
    path_a: list[str],
    path_b: list[str],
    pages: dict[str, Any],
) -> float:
    a = _path_diversity_tokens(path_a, pages)
    b = _path_diversity_tokens(path_b, pages)
    if not a or not b:
        return 0.0
    return len(a & b) / max(1, min(len(a), len(b)))


def _path_is_diverse_enough(
    path: list[str],
    selected: list[list[str]],
    pages: dict[str, Any],
    *,
    threshold: float = 0.55,
) -> bool:
    return all(_path_overlap_ratio(path, prev, pages) <= threshold for prev in selected)


def _select_diverse_task_dicts(
    tasks: list[dict[str, Any]],
    pages: dict[str, Any],
    task_count: int,
    *,
    strict_threshold: float = 0.55,
    relaxed_threshold: float = 0.72,
) -> list[dict[str, Any]]:
    """Pick task dicts whose underlying paths are genuinely different."""
    selected: list[dict[str, Any]] = []
    selected_paths: list[list[str]] = []
    used_exact_paths: set[tuple[str, ...]] = set()
    used_terminals: set[str] = set()
    used_final_hops: set[tuple[str, str]] = set()

    def _try_add(task: dict[str, Any], threshold: float, *, allow_terminal: bool) -> bool:
        path = [str(p) for p in task.get("path") or []]
        if len(path) < 2:
            return False
        key = tuple(path)
        final_hop = (path[-2], path[-1])
        if key in used_exact_paths:
            return False
        if not allow_terminal and (path[-1] in used_terminals or final_hop in used_final_hops):
            return False
        if not _path_is_diverse_enough(path, selected_paths, pages, threshold=threshold):
            return False
        selected.append(task)
        selected_paths.append(path)
        used_exact_paths.add(key)
        used_terminals.add(path[-1])
        used_final_hops.add(final_hop)
        return True

    for task in tasks:
        if len(selected) >= task_count:
            break
        _try_add(task, strict_threshold, allow_terminal=False)

    if len(selected) < task_count:
        for task in tasks:
            if len(selected) >= task_count:
                break
            _try_add(task, relaxed_threshold, allow_terminal=False)

    if len(selected) < task_count:
        for task in tasks:
            if len(selected) >= task_count:
                break
            _try_add(task, relaxed_threshold, allow_terminal=True)

    return selected


def _stage2_find_task_paths(
    cfg: AppConfig,
    difficulty: Difficulty,
) -> list[list[str]]:
    """Stage 2: Find diverse paths with exact action counts via DFS."""
    root = cfg.raw.get("app", {}).get("root_page", "")
    if not root or root not in cfg.pages:
        raise ValueError(f"Invalid root page: {root!r}")

    target = difficulty.max_task_path
    raw_candidates = _find_paths_dfs(cfg.pages, root, target, max_results=500)
    candidates = [
        path for path in raw_candidates
        if _path_semantic_risk(
            path,
            cfg.pages,
            check_edge_grounding=False,
        ) is None
    ]
    print(f"[planner][stage2] DFS found {len(candidates)} candidate paths "
          f"with exactly {target} actions")
    if len(candidates) < len(raw_candidates):
        print(
            f"[planner][stage2] filtered "
            f"{len(raw_candidates) - len(candidates)} semantic-risk path(s)"
        )

    if not candidates:
        raise ValueError(
            f"No paths with {target} actions from root '{root}'. "
            f"Graph needs more depth (pages={len(cfg.pages)})."
        )

    selected = _select_diverse_paths(candidates, cfg.pages, difficulty.task_count)

    # Try ±1 tolerance if we don't have enough
    if len(selected) < difficulty.task_count:
        print(f"[planner][stage2] only {len(selected)}/{difficulty.task_count} "
              f"— trying ±1 tolerance")
        for delta in [1, -1, 2, -2]:
            alt = target + delta
            if alt < 1:
                continue
            extra = _find_paths_dfs(cfg.pages, root, alt, max_results=200)
            if extra:
                candidates.extend(extra)
        selected = _select_diverse_paths(
            candidates, cfg.pages, difficulty.task_count,
        )

    if len(selected) < difficulty.task_count:
        raise ValueError(
            f"Found only {len(selected)} paths, need {difficulty.task_count}."
        )

    for i, path in enumerate(selected):
        ac = _count_agent_actions(path, cfg.pages)
        print(f"[planner][stage2]   task {i+1}: "
              f"{path[0]}→...→{path[-1]} ({ac} actions, {len(path)} pages)")

    return selected


# ── Stage 3: Task description generation ─────────────────────────────

def _describe_task_auto(path: list[str], pages: dict[str, Any]) -> str:
    """Build a task description deterministically from path structure.

    Guaranteed entity-consistent: only uses page names, element labels,
    and match values that actually exist in the path.
    """
    if len(path) < 2:
        return "Navigate to the destination"

    key_actions: list[str] = []
    typed_values: list[tuple[str, str]] = []
    selected_values: list[tuple[str, str]] = []
    for i in range(len(path) - 1):
        src, dst = path[i], path[i + 1]
        for el in pages.get(src, {}).get("elements", []):
            tgt = el.get("target") or el.get("toggle_off_target")
            if tgt != dst:
                continue
            el_type = (el.get("type") or "tap").lower()
            label = el.get("label", "")
            match_val = el.get("match", "")
            if el_type in _INPUT_TYPES and match_val:
                key_actions.append(f"enter '{match_val}' in {label}")
                typed_values.append((str(label), str(match_val)))
            elif el_type == "toggle":
                key_actions.append(f"toggle {label}")
            elif el_type == "dropdown" and match_val:
                key_actions.append(f"select '{match_val}' from {label}")
                selected_values.append((str(label), str(match_val)))
            elif el_type == "scroll_find" and match_val:
                key_actions.append(f"find '{match_val}'")
            break

    last_page = pages.get(path[-1], {})
    dest_name = last_page.get("name", "") or path[-1].replace("_", " ").title()

    values = [v for _label, v in typed_values + selected_values if v]
    value_phrase = ""
    if values:
        value_phrase = " using " + ", ".join(values[:3])

    dest_low = str(dest_name).lower()
    path_text = " ".join(path).lower()
    if "review" in dest_low or "confirm" in dest_low:
        if any(k in path_text for k in ("trade", "order", "stock", "buy", "sell")):
            return f"Prepare the investment order{value_phrase} and stop at {dest_name}"
        if any(k in path_text for k in ("booking", "reserve", "trip", "stay")):
            return f"Prepare the booking{value_phrase} and stop at {dest_name}"
        if any(k in path_text for k in ("transfer", "pay", "payment")):
            return f"Prepare the payment{value_phrase} and stop at {dest_name}"
        return f"Prepare the request{value_phrase} and stop at {dest_name}"
    if "success" in dest_low or "receipt" in dest_low or "sent" in dest_low:
        if any(k in path_text for k in ("chat", "message", "thread", "email")):
            return f"Send the message{value_phrase} and verify it appears in {dest_name}"
        return f"Complete the workflow{value_phrase} and verify {dest_name}"
    if selected_values and any(k in path_text for k in ("search", "result", "filter", "sort")):
        return f"Filter the results{value_phrase} and open {dest_name}"
    if typed_values and any(k in path_text for k in ("search", "result", "find")):
        return f"Search for {typed_values[-1][1]} and open {dest_name}"
    if key_actions:
        return f"Complete the task{value_phrase} and reach {dest_name}"
    return f"Navigate to {dest_name}"


def _describe_task_from_path_context(path: list[str], pages: dict[str, Any]) -> str:
    """Describe an exact path using page context when the LLM leaves gaps."""
    if len(path) < 2:
        return "Complete the workflow"

    page_terms: list[str] = []
    for pid in path[1:]:
        if _is_launcher_path_page(pid):
            continue
        page = pages.get(pid, {})
        name = str(page.get("name") or pid.replace("_", " ")).strip()
        if not name:
            continue
        clean = re.sub(r"\s+", " ", name)
        if clean.lower() not in {p.lower() for p in page_terms}:
            page_terms.append(clean)

    action_bits: list[str] = []
    for src, dst in zip(path, path[1:]):
        el = _edge_for_hop(pages, src, dst)
        if not el:
            continue
        et = (el.get("type") or "tap").lower()
        label = str(el.get("label") or "").strip()
        match_val = str(el.get("match") or "").strip()
        if et in _INPUT_TYPES and match_val:
            action_bits.append(f"enter {match_val}")
        elif et == "toggle" and label:
            action_bits.append(f"toggle {label}")
        elif et == "dropdown" and match_val:
            action_bits.append(f"select {match_val}")
        elif et == "scroll_find" and match_val:
            action_bits.append(f"find {match_val}")

    if page_terms:
        start = page_terms[0]
        end = page_terms[-1]
        middle = page_terms[1:-1]
        if middle:
            context = f"{start}, review {' and '.join(middle[:3])}, then confirm {end}"
        else:
            context = f"{start} and confirm {end}"
    else:
        context = path[-1].replace("_", " ")

    if action_bits:
        return f"Complete {context}; {', '.join(action_bits[:3])}."
    return f"Complete {context}."


def _build_task_desc_prompt(
    cfg: AppConfig,
    paths: list[list[str]],
    seed: dict[str, Any],
) -> str:
    meta = seed.get("seed", seed)
    app = cfg.raw.get("app", {})

    path_blocks = []
    for i, path in enumerate(paths):
        actions = []
        for j in range(len(path) - 1):
            src, dst = path[j], path[j + 1]
            for el in cfg.pages.get(src, {}).get("elements", []):
                tgt = el.get("target")
                if tgt != dst:
                    tgt = el.get("toggle_off_target")
                if tgt == dst:
                    el_type = (el.get("type") or "tap").lower()
                    label = el.get("label") or el.get("id") or ""
                    match_val = el.get("match") or ""
                    if match_val:
                        actions.append(
                            f'{el_type}("{label}", match="{match_val}") '
                            f"on {src} → {dst}"
                        )
                    else:
                        actions.append(f'{el_type}("{label}") on {src} → {dst}')
                    break

        page_roles = []
        for pid in path:
            page = cfg.pages.get(pid, {})
            name = page.get("name", pid)
            role = page.get("role", "")
            page_roles.append(
                f"    {pid}: {name}" + (f" — {role}" if role else "")
            )

        path_entity_set: set[str] = set()
        for pid in path:
            page = cfg.pages.get(pid, {})
            for word in re.findall(r"\b[A-Z][a-zA-Z]{2,}\b",
                                   f"{page.get('name', '')} {page.get('role', '')}"):
                path_entity_set.add(word)
            for el in page.get("elements", []):
                for word in re.findall(r"\b[A-Z][a-zA-Z]{2,}\b",
                                       el.get("label", "")):
                    path_entity_set.add(word)

        entity_line = ""
        if path_entity_set:
            entity_line = (
                f"\n  ALLOWED entities (use ONLY these): "
                f"{sorted(path_entity_set)[:15]}"
            )

        path_blocks.append(
            f"Path {i+1}:\n"
            f"  Pages: {' → '.join(path)}\n"
            f"  Actions:\n    " + "\n    ".join(actions) + "\n"
            f"  Page details:\n" + "\n".join(page_roles)
            + entity_line
        )

    return (
        "You are writing natural task descriptions for a mobile app.\n"
        "Given pre-selected paths through the app's page graph, write a\n"
        "description and ID for each path.\n\n"
        f"## App context\n"
        f"Name:        {app.get('name', '')}\n"
        f"Category:    {meta.get('category_name', '')}\n"
        f"Description: {app.get('description', '')}\n\n"
        f"## Paths to describe\n\n"
        f"{chr(10).join(path_blocks)}\n\n"
        "## Rules\n"
        "- Each task must have ONE clear intent — a single goal.\n"
        "- Focus the description on the FINAL destination page.\n"
        "- Descriptions sound like natural human goals, NOT step-by-step "
        "UI instructions.\n"
        "- Do NOT write operation-log wording like \"select X from Y, "
        "enter Z in W and reach Q\". Convert it into the user's intent: "
        "\"Prepare a $5,000 market order for review\", "
        "\"Find a named contact in messages\", "
        "\"Send a teammate the office update\".\n"
        "- Task IDs: descriptive snake_case (e.g. transfer_savings_balance).\n"
        "- The description must match what the path actually achieves —\n"
        "  if the path ends at a confirmation page, describe the action\n"
        "  being confirmed. If it ends at a settings detail page, describe\n"
        "  viewing/checking that setting, NOT changing it.\n"
        "- If the path goes through a form with input fields, mention\n"
        "  specific values the user types (from the match fields).\n"
        "  Example: 'Transfer $500 to John's savings account'\n"
        "- Tasks should reflect realistic user goals: browsing, searching,\n"
        "  filling forms, configuring settings, completing transactions,\n"
        "  checking status, etc. Vary naturally — don't force artificial\n"
        "  verb diversity.\n"
        "- ENTITY CONSISTENCY (CRITICAL): your description must ONLY\n"
        "  mention entities (company names, tickers, product names,\n"
        "  people names) that actually appear in the path's page names,\n"
        "  roles, or element labels. If the path goes through pages\n"
        "  about Entity A, do NOT describe the task as being about\n"
        "  Entity B. Match the entities exactly.\n"
        "- Each description must be unique and specific to the app.\n\n"
        "## Output — return YAML only, no markdown fences:\n"
        "tasks:\n"
        "  - id: <snake_case_id>\n"
        "    description: <1-2 sentence human goal>\n"
    )


def _stage3_generate_descriptions(
    llm: LLMClient,
    cfg: AppConfig,
    paths: list[list[str]],
    seed: dict[str, Any],
) -> list[dict[str, Any]]:
    prompt = _build_task_desc_prompt(cfg, paths, seed)

    try:
        raw = _strip_fences(llm.generate_html(prompt)).strip()
        parsed = yaml.safe_load(raw)
        tasks_raw = (parsed or {}).get("tasks") or []
    except Exception as e:
        print(f"[planner][stage3] description generation failed: {e}")
        tasks_raw = []

    tasks: list[dict[str, Any]] = []
    for i, path in enumerate(paths):
        if i < len(tasks_raw) and isinstance(tasks_raw[i], dict):
            tid = tasks_raw[i].get("id") or f"task_{i}"
            desc = (
                tasks_raw[i].get("description")
                or _describe_task_auto(path, cfg.pages)
            )
        else:
            tid = f"task_{i}"
            desc = _describe_task_auto(path, cfg.pages)
        tasks.append({"id": tid, "description": desc, "path": path})

    print(f"[planner][stage3] generated {len(tasks)} task descriptions")

    fixed = _validate_task_entity_consistency(tasks, cfg.pages)
    if fixed:
        print(f"[planner][stage3] fixed {fixed} task(s) with entity mismatch")

    return tasks


def _edge_for_hop(
    pages: dict[str, Any],
    src: str,
    dst: str,
) -> dict[str, Any] | None:
    matches: list[dict[str, Any]] = []
    for el in pages.get(src, {}).get("elements", []):
        if el.get("task_excluded"):
            continue
        targets = [el.get("target")]
        if (el.get("type") or "").lower() == "toggle":
            targets.append(el.get("toggle_off_target"))
        if dst in targets:
            matches.append(el)
    if not matches:
        return None
    # A task path stores page ids, not element ids. When several controls
    # reach the same state, prefer the state-changing/high-cost control so
    # exact-horizon task generation does not collapse into tap-only filler.
    return max(
        matches,
        key=lambda el: (
            _action_cost_for_edge((el.get("type") or "tap").lower()),
            1 if el.get("match") else 0,
            len(str(el.get("label") or "")),
        ),
    )


def _action_types_for_path(path: list[str], pages: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for src, dst in zip(path, path[1:]):
        el = _edge_for_hop(pages, src, dst)
        if el is not None:
            out.append((el.get("type") or "tap").lower())
    return out


def _edge_text_for_path(path: list[str], pages: dict[str, Any]) -> str:
    parts: list[str] = []
    for src, dst in zip(path, path[1:]):
        el = _edge_for_hop(pages, src, dst) or {}
        parts.extend([
            str(el.get("id") or ""),
            str(el.get("label") or ""),
            str(el.get("match") or ""),
            str(el.get("type") or ""),
        ])
    for pid in path:
        page = pages.get(pid, {})
        parts.extend([
            pid,
            str(page.get("name") or ""),
            str(page.get("role") or ""),
        ])
    return " ".join(parts).lower()


def _path_structure_bonus(path: list[str], pages: dict[str, Any]) -> float:
    """Prefer richer path structure without task-taxonomy labels."""
    action_types = _action_types_for_path(path, pages)
    unique_action_types = set(action_types)
    bonus = 0.0
    if unique_action_types & _INPUT_TYPES:
        bonus += 14.0
    if {"dropdown", "scroll_find"} & unique_action_types:
        bonus += 10.0
    if "long_press" in action_types:
        bonus += 8.0
    if {"toggle", "checkbox"} & unique_action_types:
        bonus += 10.0
    if "swipe" in action_types:
        bonus += 4.0
    bonus += max(0, len(unique_action_types) - 1) * 4.0
    bonus += max(0, len(set(path[1:])) - 2) * 2.0
    return bonus


def _path_text_signature(path: list[str], pages: dict[str, Any]) -> frozenset[str]:
    return frozenset(_label_tokens(_edge_text_for_path(path, pages)))


def _signature_overlap(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / max(1, len(a | b))


def _format_task_generation_graph(cfg: AppConfig) -> str:
    blocks: list[str] = []
    for pid, page in cfg.pages.items():
        rows: list[str] = []
        for el in page.get("elements", []) or []:
            et = (el.get("type") or "tap").lower()
            if et in _BACK_TYPES:
                continue
            if el.get("task_excluded"):
                continue
            label = str(el.get("label") or el.get("id") or "")
            cost = _action_cost_for_edge(et)
            bits = [
                f"{et} {label!r}",
                f"target={el.get('target')!r}",
                f"cost={cost}",
            ]
            if et == "toggle" and el.get("toggle_off_target"):
                bits.append(f"toggle_off_target={el.get('toggle_off_target')!r}")
            if el.get("match"):
                bits.append(f"match={el.get('match')!r}")
            if el.get("fallback_target"):
                bits.append(f"fallback={el.get('fallback_target')!r}")
            rows.append("      - " + ", ".join(bits))
        blocks.append(
            f"  {pid}: {page.get('name', pid)}"
            + (f" — {page.get('role', '')}" if page.get("role") else "")
            + "\n"
            + ("\n".join(rows) if rows else "      - no forward elements")
        )
    return "\n".join(blocks)


def _build_llm_task_prompt(
    cfg: AppConfig,
    difficulty: Difficulty,
    seed: dict[str, Any] | None,
    *,
    candidate_paths: list[list[str]] | None = None,
    previous_issues: list[str] | None = None,
) -> str:
    meta = (seed or {}).get("seed", seed or {})
    app = cfg.raw.get("app", {})
    task_count = difficulty.task_count
    target = difficulty.max_task_path
    primary_contract = _app_primary_episode_contract(seed or {}, task_count)
    deep_task_block = ""
    if target >= 10:
        deep_task_block = (
            "- For this high difficulty, each task must be a coherent long "
            "single-episode workflow, not filler navigation. Prefer chains like "
            "hub -> section -> list/filter -> entity detail -> form -> "
            "review -> confirmation, or settings -> nested subsection -> "
            "toggle/dropdown -> review/result.\n"
            "- Use compound interactions deliberately: one input costs 3 "
            "actions and dropdown/scroll_find cost 2, so they help reach "
            "the horizon without adding meaningless taps.\n"
            "- If a candidate path looks long only because it visits shared "
            "menu/help/history/back-to-top pages, reject it. Long means the "
            "same user episode has more state, not that the user wandered.\n"
        )

    catalog_tasks = (seed or {}).get("tasks") or []
    catalog_lines = []
    for t in catalog_tasks[: task_count]:
        catalog_lines.append(
            f"- {t.get('id', '')}: {t.get('name') or t.get('description') or ''}"
        )
    semantic_profile = (seed or {}).get("semantic_profile") or {}
    profile_lines = []
    for key in ("operations", "states", "distractors"):
        vals = semantic_profile.get(key) or []
        if vals:
            profile_lines.append(f"- {key}: {', '.join(map(str, vals[:8]))}")

    candidate_block = ""
    if candidate_paths:
        candidate_rows: list[str] = []
        for i, path in enumerate(candidate_paths[:80], 1):
            actions: list[str] = []
            action_profile: list[str] = []
            workflow_scopes: set[str] = set()
            for src, dst in zip(path, path[1:]):
                el = _edge_for_hop(cfg.pages, src, dst) or {}
                et = (el.get("type") or "tap").lower()
                action_profile.append(et)
                workflow_scopes |= _workflow_scope_for_hop(src, dst, el, cfg.pages)
                label = str(el.get("label") or el.get("id") or "")
                match = el.get("match")
                cost = _action_cost_for_edge(et)
                extra = f", match={match!r}" if match else ""
                actions.append(f"{et}(cost={cost}, label={label!r}{extra})")
            page_names = [
                f"{pid}={cfg.pages.get(pid, {}).get('name', pid)!r}"
                for pid in path
            ]
            candidate_rows.append(
                f"Candidate {i}:\n"
                f"  source: {path[1] if len(path) > 1 else path[0]}\n"
                f"  terminal: {path[-1]}\n"
                f"  action_profile: {', '.join(sorted(set(action_profile)))}\n"
                f"  workflow_scopes: {', '.join(sorted(workflow_scopes)) or 'not declared'}\n"
                f"  path: [{', '.join(path)}]\n"
                f"  pages: {' -> '.join(page_names)}\n"
                f"  actions: {' -> '.join(actions)}"
            )
        candidate_block = (
            "\n## Exact valid candidate paths\n"
            "Choose candidate_index values ONLY from this filtered candidate list. These "
            "candidates already satisfy exact action cost, graph connectivity, "
            "non-tap diversity, and workflow sanity filters. Your job is to "
            "select the most realistic human workflows and write accurate, "
            "specific goals for them. Do not output or rewrite page paths; "
            "the simulator will attach the exact path for the chosen index.\n"
            "A realistic candidate is one bounded episode: one order, one "
            "booking, one setting family, one chat/thread operation, one "
            "search/filter/detail operation, or the same operation repeated "
            "on related records. Reject candidates that glue unrelated "
            "episodes together to consume actions.\n"
            "Reject any candidate where a dropdown/sort/filter action leads "
            "to a visually identical state, or where a buy/book/schedule/send "
            "goal stops on an empty form instead of a filled review, sent "
            "state, saved state, or confirmation.\n"
            "Reject any candidate where a dropdown/toggle/checkbox option is "
            "followed immediately by the next form/review page. The state "
            "action must first land on an applied-state page that visibly "
            "shows the selected option, switch state, or checked mark; only "
            "then may a separate visible CTA tap continue.\n"
            "Reject candidates that scroll a sparse list or directory when "
            "the target row/card is already visible. In that case the human "
            "would tap the exact visible entity row/card directly.\n"
            "Reject candidates that use Back, Return, Home, Dashboard, or Exit "
            "as filler after a primary episode has started. Those are recovery "
            "actions, not normal UED task progress, unless the candidate's "
            "explicit goal is to return or exit.\n"
            "Pick a diverse set of realistic app jobs when available: avoid "
            "several plain navigation/detail goals. Prefer candidates with "
            "different source, terminal, action_profile, and declared "
            "workflow_scopes. Use the provided path's concrete UI evidence "
            "such as values, statuses, forms, repeated related records, "
            "settings, search/filter results, or final review/confirmation "
            "pages.\n\n"
            + "\n\n".join(candidate_rows)
            + "\n"
        )
    else:
        candidate_block = (
            "\n## Path design mode\n"
            "You must design the task paths yourself from the page graph. "
            "Do NOT concatenate random reachable pages. First choose a human "
            "workflow intent, then trace the exact adjacent element targets "
            "that accomplish that intent. Long tasks should stay within one "
            "coherent app area except for natural launch/home transitions.\n"
        )

    issue_block = ""
    if previous_issues:
        issue_block = (
            "\n## Previous task proposal problems\n"
            + "\n".join(f"- {x}" for x in previous_issues[:20])
            + "\nFix these in the next YAML.\n"
        )

    return (
        "You are generating realistic mobile-app tasks for an already-built "
        "page graph. Return YAML only.\n\n"
        "Important: choose paths ONLY from the graph below. Every adjacent "
        "page pair in a task path must correspond to one listed element target.\n\n"
        f"## App\n"
        f"Name: {app.get('name', '')}\n"
        f"Category: {meta.get('category_name', '')}\n"
        f"Description: {app.get('description', '')}\n"
        f"Root page: {cfg.root_page}\n\n"
        "## Primary Episode Selection Contract\n"
        + primary_contract
        + "- Selection priority: first choose candidates that exercise the "
        "app's primary user value. Diversity is secondary. Do not diversify "
        "into shared maintenance areas when primary-episode candidates exist.\n"
        "- Unless this app is itself a settings/help/admin utility, choose at "
        "most one task whose main work happens in settings/help/privacy/about/"
        "history/notification-preference screens. These screens may appear as "
        "realistic distractors, but they must not dominate the task set.\n"
        "- A candidate that starts as a primary episode and then detours into "
        "settings/help/history is worse than a shorter-looking candidate that "
        "finishes the same primary episode cleanly.\n\n"
        f"## Targets\n"
        f"- Generate exactly {task_count} tasks.\n"
        f"- Each task path must cost EXACTLY {target} agent actions. "
        "This is a hard constraint. Use the explicit cost=<n> shown on "
        "each graph edge and sum the costs; do not count pages.\n"
        f"{deep_task_block}"
        "- A task may be tap-only when that is the natural mobile workflow. "
        "Use input/dropdown/scroll_find/toggle/checkbox/swipe/long_press only "
        "when the task goal and app UI genuinely call for that interaction.\n"
        "- Do not make several tasks that are just different ways to tap into "
        "a detail page.\n"
        "- Use realistic workflows: delete/archive items, repeat a simple "
        "operation on multiple items when the graph supports it, compare two "
        "similar entities, read a visible value/code/status and use it in a "
        "later form field, apply filters/sorts, change settings, submit forms, "
        "checkout/book/pay, recover from confusable choices.\n"
        "- Prefer tasks that require MEMORY across pages: read a visible "
        "amount/code/name/status on one page, then type/select/use that exact "
        "value on a later page; repeat one operation for two related entities; "
        "copy/reuse a value into another form; or delete/archive/report a "
        "specific item after opening its detail/context menu.\n"
        "- Treat each task as one episode. Do not mix chat cleanup, app "
        "settings, help pages, transaction history, and unrelated profile "
        "screens in one path unless the description explicitly requires that "
        "cross-section job.\n"
        "- Before accepting a candidate, perform a causal-hop audit: for "
        "every adjacent hop, the action must make the target page the "
        "expected next state of the same entity, value, setting family, "
        "conversation, order, booking, or result set. If any hop only works "
        "because it is connected in the graph, reject the candidate.\n"
        "- Prefer candidates whose middle pages visibly accumulate state "
        "(typed value shown, selected option retained, row moved/archived, "
        "same entity carried into review/receipt) over candidates that only "
        "visit more screens.\n"
        "- Avoid filler labels and pages such as Back to top, Return to "
        "active, Help, Privacy Policy, Contact Support, About, generic "
        "Settings, Transaction History, or app drawer/menu entries after "
        "launch. They are allowed as distractors in the app, but they should "
        "not be selected for task paths unless they are the user's goal.\n"
        "- For toggles, checkboxes, dropdowns, and inputs, prefer paths where "
        "the next page is a same-screen state delta: the value appears, the "
        "checkbox is checked, the switch remains on/off, a CTA becomes "
        "enabled, or a status/snackbar confirms the action. Do not interpret "
        "these as arbitrary navigation to a new feature.\n"
        "- For dropdowns, toggles, and checkboxes, the state action itself "
        "must not advance the workflow to the next editor/review screen. "
        "The path should be: control action -> applied same-screen state -> "
        "separate CTA tap. The CTA must look like Continue, Next, Apply, "
        "Review, Save, or Submit, not another option row.\n"
        "- For list/directory selection, the tap target must be the exact "
        "visible entity named by the task, not the whole list container. If "
        "a task names a specific record, the action should tap that exact "
        "row/card; other candidates remain visible distractors with no task "
        "transition or their own unrelated detail targets.\n"
        "- Do not use swipe/scroll_find just because a page is a list. Use it "
        "only when the named target is plausibly offscreen in a dense list. "
        "If there is visible whitespace or the target row is already on "
        "screen, direct tap is the natural action.\n"
        "- Preserve state across the whole path. If dark mode is enabled, "
        "later pages in that task should remain dark. If notifications are "
        "turned off, later notification pages should show off. If an amount, "
        "date, name, filter, or order type is entered/selected, later review "
        "and confirmation pages should echo it.\n"
        "- Finance buy/sell/transfer/pay, travel booking, checkout, and "
        "scheduling tasks must include the natural value-entry action before "
        "review or confirmation. Do not describe a buy/book/pay task if the "
        "path reaches review without entering the amount/date/name/quantity.\n"
        "- A path ending on a form with empty placeholders such as Enter "
        "Amount, Event Title, Select Date, Guest, Name, Quantity, or Shares "
        "is not complete enough for a task goal. Select a candidate that "
        "continues to the filled state or describe a narrower non-commit goal "
        "only when the candidate actually ends at a useful detail page.\n"
        "- Message/comment/email send tasks must end in the same thread/editor "
        "with previous visible content preserved and the typed text appended "
        "or posted. Do not accept candidates that replace the thread with a "
        "generic menu/status page.\n"
        "- Sort/filter candidates must visibly expose the selected option "
        "and changed result order/count/scope. Do not select a candidate "
        "where the before and after search/results pages are effectively "
        "the same screen.\n"
        "- Multi-step tasks are preferred over pure navigation. If an input "
        "element has match=<value>, the description must mention that exact "
        "value or a value visibly found earlier on the path.\n"
        "- The terminal page should be the natural result of the goal: "
        "review, confirmation, success, detail, receipt, submitted/status, "
        "or a changed setting state. Do not end at a generic hub, drawer, "
        "home, empty search page, or unrelated dashboard.\n"
        "- Avoid cross-section detours. A task about security settings should "
        "not pass through portfolio/help/privacy/trading unless that is the "
        "actual human goal.\n"
        "- State continuity is mandatory. Each action must make the next page "
        "look like the immediate result of that action, and the next action "
        "must continue the same visible work state. For example, after "
        "\"Switch to video\" the path must stay in the same video/chat call "
        "state, not jump to settings/help/profile unless the task goal says "
        "so explicitly.\n"
        "- Do not choose generated glue pages or generic shortcuts as task "
        "steps unless they are launcher pages. Pages named like *_shortcut_*, "
        "*_link_*, or *_nav_* are support pages, not realistic task states.\n"
        "- Reusing a page is allowed only for realistic repeated work, but do "
        "not repeat the exact same hop twice.\n"
        "- Prefer distinct final hops (penultimate -> terminal); at most two "
        "tasks may share one final hop if the overall goals differ.\n"
        "- Mention only entities that appear in the path page names, roles, "
        "labels, or match values.\n\n"
        "## Optional intent hints\n"
        + ("\n".join(catalog_lines) if catalog_lines else "- Invent fresh intents.")
        + "\n\n"
        "## Category semantic profile\n"
        + ("\n".join(profile_lines) if profile_lines else "- Use category-realistic operations.")
        + "\n"
        + issue_block
        + candidate_block
        + (
            ""
            if candidate_paths
            else "\n## Page graph\n" + _format_task_generation_graph(cfg)
        )
        + "\n\n"
        "## Output schema\n"
        "Return strict JSON only. Do not wrap it in markdown.\n"
        "All string values must be JSON strings with double quotes.\n"
        "{\n"
        "  \"tasks\": [\n"
        "    {\n"
        "      \"id\": \"descriptive_snake_case\",\n"
        "      \"description\": \"natural human goal, not select/enter/tap step log\",\n"
        + (
            "      \"candidate_index\": 1\n"
            if candidate_paths
            else "      \"path\": [\"<reachable_start_page>\", \"<page_id>\"]\n"
        )
        + "    }\n"
        "  ]\n"
        "}\n"
    )


def _validate_llm_tasks(
    tasks_raw: Any,
    cfg: AppConfig,
    difficulty: Difficulty,
    *,
    candidate_paths: list[list[str]] | None = None,
    allow_repair: bool = True,
) -> tuple[list[dict[str, Any]], list[str]]:
    issues: list[str] = []
    if not isinstance(tasks_raw, list):
        return [], ["response did not contain a tasks list"]

    pages = cfg.pages
    root = cfg.root_page
    start_policy = _task_start_policy(cfg.raw)
    reachable_pages = _reachable_page_ids(pages, root)
    target_cost = difficulty.max_task_path
    valid: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_terminal_hops: dict[tuple[str, str], int] = {}
    candidate_set = {
        tuple(str(p) for p in path)
        for path in (candidate_paths or [])
    }

    for idx, task in enumerate(tasks_raw):
        if not isinstance(task, dict):
            issues.append(f"task {idx}: not a mapping")
            continue
        tid = str(task.get("id") or f"task_{idx}").strip()
        tid = re.sub(r"[^a-z0-9_]+", "_", tid.lower()).strip("_") or f"task_{idx}"
        if tid in seen_ids:
            issues.append(f"{tid}: duplicate task id")
            continue
        desc = str(task.get("description") or "").strip()
        path = task.get("path") or []
        if candidate_paths and "candidate_index" in task:
            try:
                cand_idx = int(task.get("candidate_index")) - 1
            except (TypeError, ValueError):
                issues.append(f"{tid}: invalid candidate_index {task.get('candidate_index')!r}")
                continue
            if cand_idx < 0 or cand_idx >= len(candidate_paths):
                issues.append(f"{tid}: candidate_index {cand_idx + 1} out of range")
                continue
            path = list(candidate_paths[cand_idx])
        if not isinstance(path, list):
            issues.append(f"{tid}: path is not a list")
            continue
        path = [str(p) for p in path]
        if len(path) < 2:
            issues.append(f"{tid}: path too short")
            continue
        if start_policy == "root" and path[0] != root:
            issues.append(f"{tid}: path starts at {path[0]!r}, not root {root!r}")
            continue
        if start_policy == "reachable" and path[0] not in reachable_pages:
            issues.append(
                f"{tid}: path starts at unreachable page {path[0]!r} "
                f"from root {root!r}"
            )
            continue
        if candidate_set and tuple(path) not in candidate_set:
            issues.append(f"{tid}: path is not an exact listed candidate")
            continue
        missing = [p for p in path if p not in pages]
        if missing:
            repaired_path = (
                _repair_path_to_llm_terminal(path, pages, root, target_cost, desc)
                if allow_repair else None
            )
            if repaired_path is None:
                issues.append(f"{tid}: missing page(s) {missing}")
                continue
            path = repaired_path
        hops = list(zip(path, path[1:]))
        repeated_hops = sorted({h for h in hops if hops.count(h) > 1})
        if repeated_hops:
            repaired_path = (
                _repair_path_to_llm_terminal(path, pages, root, target_cost, desc)
                if allow_repair else None
            )
            if repaired_path is None:
                issues.append(f"{tid}: repeated hop(s) {repeated_hops}")
                continue
            path = repaired_path
            hops = list(zip(path, path[1:]))
        broken = [
            f"{src}->{dst}"
            for src, dst in hops
            if _edge_for_hop(pages, src, dst) is None
        ]
        if broken:
            repaired_path = (
                _repair_path_to_llm_terminal(path, pages, root, target_cost, desc)
                if allow_repair else None
            )
            if repaired_path is None:
                issues.append(f"{tid}: disconnected hop(s) {broken[:3]}")
                continue
            path = repaired_path
            hops = list(zip(path, path[1:]))
        terminal_hop = hops[-1]
        if seen_terminal_hops.get(terminal_hop, 0) >= 2:
            issues.append(f"{tid}: duplicate final hop {terminal_hop[0]}->{terminal_hop[1]}")
            continue
        action_types = _action_types_for_path(path, pages)
        if not action_types or set(action_types) == {"tap"}:
            repaired_path = (
                _repair_path_to_llm_terminal(path, pages, root, target_cost, desc)
                if allow_repair else None
            )
            if repaired_path is None:
                issues.append(f"{tid}: all-tap path; include a real non-tap interaction")
                continue
            path = repaired_path
            hops = list(zip(path, path[1:]))
            terminal_hop = hops[-1]
            action_types = _action_types_for_path(path, pages)
        action_cost = _count_agent_actions(path, pages)
        if action_cost != target_cost:
            repaired_path = None
            if allow_repair and action_cost < target_cost:
                repaired_path = _extend_path_to_exact_cost(
                    path, pages, target_cost, desc,
                )
            if allow_repair and repaired_path is None:
                repaired_path = _repair_path_to_llm_terminal(
                    path, pages, root, target_cost, desc,
                )
            if repaired_path is None:
                issues.append(
                    f"{tid}: action cost {action_cost} != target {target_cost}"
                )
                continue
            path = repaired_path
            hops = list(zip(path, path[1:]))
            terminal_hop = hops[-1]
            if seen_terminal_hops.get(terminal_hop, 0) >= 2:
                issues.append(
                    f"{tid}: duplicate final hop after extension "
                    f"{terminal_hop[0]}->{terminal_hop[1]}"
                )
                continue
            action_types = _action_types_for_path(path, pages)
        hops = list(zip(path, path[1:]))
        terminal_hop = hops[-1]
        if seen_terminal_hops.get(terminal_hop, 0) >= 2:
            issues.append(f"{tid}: duplicate final hop {terminal_hop[0]}->{terminal_hop[1]}")
            continue
        action_types = _action_types_for_path(path, pages)
        if not action_types or set(action_types) == {"tap"}:
            issues.append(f"{tid}: all-tap path after repair")
            continue
        risk = _path_semantic_risk(
            path,
            pages,
            check_edge_grounding=False,
        )
        is_deterministic_backfill = tid.startswith("auto_task_") or tid.startswith("exact_task_")
        if risk and not is_deterministic_backfill:
            issues.append(f"{tid}: semantic-risk path ({risk})")
            continue
        workflow_issue = _workflow_quality_issue(path, pages, desc)
        if workflow_issue and not is_deterministic_backfill:
            repaired_desc = _describe_task_from_path_context(path, pages)
            if _workflow_quality_issue(path, pages, repaired_desc):
                issues.append(f"{tid}: unrealistic workflow path ({workflow_issue})")
                continue
            desc = repaired_desc
        seen_ids.add(tid)
        seen_terminal_hops[terminal_hop] = seen_terminal_hops.get(terminal_hop, 0) + 1
        valid.append({"id": tid, "description": desc or _describe_task_auto(path, pages), "path": path})

    _validate_task_entity_consistency(valid, pages)
    return valid, issues


def _call_llm_task_generation(
    llm: LLMClient,
    cfg: AppConfig,
    difficulty: Difficulty,
    seed: dict[str, Any] | None,
    *,
    candidate_paths: list[list[str]] | None = None,
    previous_issues: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    prompt = _build_llm_task_prompt(
        cfg,
        difficulty,
        seed,
        candidate_paths=candidate_paths,
        previous_issues=previous_issues,
    )
    try:
        raw = _strip_fences(llm.generate_html(prompt)).strip()
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = yaml.safe_load(raw) or {}
        tasks_raw = parsed.get("tasks") if isinstance(parsed, dict) else None
    except Exception as e:
        return [], [f"task generation parse/call failed: {type(e).__name__}: {e}"]
    return _validate_llm_tasks(
        tasks_raw,
        cfg,
        difficulty,
        candidate_paths=candidate_paths,
    )


def _format_tasks_for_episode_audit(
    tasks: list[dict[str, Any]],
    pages: dict[str, Any],
) -> str:
    blocks: list[str] = []
    for task in tasks:
        path = [str(p) for p in task.get("path") or []]
        actions: list[str] = []
        for src, dst in zip(path, path[1:]):
            el = _edge_for_hop(pages, src, dst) or {}
            bits = [
                f"{src} -> {dst}",
                f"type={(el.get('type') or 'tap')!r}",
                f"label={(el.get('label') or el.get('id') or '')!r}",
            ]
            if el.get("match"):
                bits.append(f"match={el.get('match')!r}")
            actions.append("    - " + ", ".join(bits))
        page_chain = [
            f"{pid}={pages.get(pid, {}).get('name', pid)!r}"
            for pid in path
        ]
        blocks.append(
            f"Task {task.get('id')}:\n"
            f"  description: {task.get('description', '')!r}\n"
            f"  pages: {' -> '.join(page_chain)}\n"
            f"  actions:\n" + "\n".join(actions)
        )
    return "\n\n".join(blocks)


def _llm_audit_episode_tasks(
    llm: LLMClient,
    cfg: AppConfig,
    tasks: list[dict[str, Any]],
    difficulty: Difficulty,
    seed: dict[str, Any] | None,
) -> list[str]:
    """Prompt-based pre-render audit for stitched/non-causal workflows."""
    if not tasks:
        return ["episode audit skipped because no tasks were generated"]
    app = cfg.raw.get("app", {})
    meta = (seed or {}).get("seed", seed or {})
    prompt = (
        "You are auditing mobile simulator tasks before expensive rendering. "
        "Return strict JSON only.\n\n"
        f"App: {app.get('name', '')}\n"
        f"Category: {meta.get('category_name', '')}\n"
        f"Description: {app.get('description', '')}\n"
        f"Target action cost: {difficulty.max_task_path}\n\n"
        "Audit standard:\n"
        "- PASS only if every task is one realistic bounded episode a human "
        "would do in this app.\n"
        "- Every hop must be the expected next state of the same entity, "
        "value, setting family, conversation, order, booking, or result set.\n"
        "- Reject paths that feel stitched together, use settings/help/history/"
        "shortcuts as filler, jump sections after starting a primary task, or "
        "finish at an unrelated support page.\n"
        "- Reject paths that tap a whole list/directory container when the "
        "task names one visible entity row/card. The action must target the "
        "specific visible row/card, not the candidate "
        "list around it.\n"
        "- Reject swipe/scroll_find on sparse lists where the named target is "
        "already visible. Scrolling is realistic only for a genuinely dense "
        "or offscreen target.\n"
        "- Reject buy/book/pay/schedule tasks that reach review/confirmation "
        "without the required typed value such as amount, date, name, guest, "
        "quantity, or title.\n"
        "- IMPORTANT simulator contract: an edge with type='input' and a "
        "match value COUNTS as the user typing that value. It may legitimately "
        "transition directly to a filled form, review, filtered result, or "
        "confirmation state. Do not require a separate Continue/Submit tap "
        "after an input edge unless the path itself claims there is one.\n"
        "- Therefore, for amount/date/code/name requirements, PASS the task "
        "if the path contains an input action with the required match value "
        "before the review/confirmation page, even if no separate submit "
        "button appears in the audited action list.\n"
        "- Reject state-changing paths that do not preserve selected values, "
        "checked boxes, toggle state, filters, or dark mode across later pages.\n"
        "- Reject dropdown/toggle/checkbox paths where the state action itself "
        "jumps directly to the next form/review page. The state action must "
        "first show an applied-state page, then a separate visible CTA tap "
        "may advance.\n"
        "- Do not require all tasks to be long if the path is coherent; exact "
        "cost was already checked by code. Judge realism and causal continuity.\n\n"
        "Tasks to audit:\n"
        + _format_tasks_for_episode_audit(tasks, cfg.pages)
        + "\n\n"
        "Output schema:\n"
        "{\n"
        "  \"verdict\": \"pass\" | \"fail\",\n"
        "  \"issues\": [\"task_id: concise reason\", ...]\n"
        "}\n"
    )
    try:
        raw = _strip_fences(llm.generate_html(prompt)).strip()
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = yaml.safe_load(raw) or {}
    except Exception as e:
        return [f"episode audit call failed: {type(e).__name__}: {e}"]
    if not isinstance(parsed, dict):
        return ["episode audit response was not a JSON object"]
    verdict = str(parsed.get("verdict") or "").strip().lower()
    raw_issues = parsed.get("issues") or []
    issues = [str(x).strip() for x in raw_issues if str(x).strip()]
    # Exact action cost is already checked symbolically before audit. Keep
    # the LLM audit focused on semantic realism and causal continuity.
    issues = [
        issue for issue in issues
        if not re.search(
            r"\b(cost|action count|target action|below the target|above the target)\b",
            issue,
            re.IGNORECASE,
        )
    ]
    if verdict == "pass" and not issues:
        return []
    return issues or ["episode audit failed without specific issues"]


def _tasks_not_flagged_by_audit(
    tasks: list[dict[str, Any]],
    audit_issues: list[str],
) -> list[dict[str, Any]]:
    """Keep tasks not explicitly named by the LLM episode audit."""
    if not audit_issues:
        return tasks
    flagged: set[str] = set()
    for issue in audit_issues:
        head = issue.split(":", 1)[0].strip().lower()
        head = re.sub(r"[^a-z0-9_]+", "_", head).strip("_")
        if head:
            flagged.add(head)
    clean: list[dict[str, Any]] = []
    all_aliases: set[str] = set()
    for idx, task in enumerate(tasks):
        tid = str(task.get("id") or f"task_{idx}").strip().lower()
        tid = re.sub(r"[^a-z0-9_]+", "_", tid).strip("_")
        all_aliases.update({tid, f"task_{idx}"})
    if flagged and not (flagged & all_aliases):
        return []
    for idx, task in enumerate(tasks):
        tid = str(task.get("id") or f"task_{idx}").strip().lower()
        tid = re.sub(r"[^a-z0-9_]+", "_", tid).strip("_")
        aliases = {tid, f"task_{idx}"}
        if aliases & flagged:
            continue
        clean.append(task)
    return clean


def _stage2_llm_generate_tasks(
    llm: LLMClient,
    cfg: AppConfig,
    difficulty: Difficulty,
    seed: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Generate full tasks with an LLM, then validate against the graph."""
    issues: list[str] | None = None
    best_tasks: list[dict[str, Any]] = []
    best_paths: set[tuple[str, ...]] = set()
    best_final_hops: dict[tuple[str, str], int] = {}
    best_selected_paths: list[list[str]] = []

    def _exact_candidate_tasks(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = []
        for idx, task in enumerate(tasks[: difficulty.task_count], 1):
            clone = dict(task)
            clone["id"] = f"exact_task_{idx}"
            normalized.append(clone)
        return normalized

    def _remember(tasks: list[dict[str, Any]]) -> None:
        nonlocal best_tasks, best_paths, best_final_hops, best_selected_paths
        ordered = _select_diverse_task_dicts(
            best_tasks + list(tasks),
            cfg.pages,
            max(difficulty.task_count, len(best_tasks) + len(tasks)),
        )
        # Rebuild bookkeeping from the diversity-aware ordering. This keeps
        # high-quality earlier LLM tasks while rejecting near-duplicate
        # variants that walk the same app backbone.
        best_tasks = []
        best_paths = set()
        best_final_hops = {}
        best_selected_paths = []
        for task in ordered:
            path = [str(p) for p in task.get("path") or []]
            if len(path) < 2:
                continue
            path_key = tuple(path)
            final_hop = (path[-2], path[-1])
            if path_key in best_paths:
                continue
            if best_final_hops.get(final_hop, 0) >= 1:
                continue
            if not _path_is_diverse_enough(
                path, best_selected_paths, cfg.pages, threshold=0.68,
            ):
                continue
            best_tasks.append(task)
            best_paths.add(path_key)
            best_final_hops[final_hop] = best_final_hops.get(final_hop, 0) + 1
            best_selected_paths.append(path)

    def _local_episode_issues(tasks: list[dict[str, Any]]) -> list[str]:
        out: list[str] = []
        for idx, task in enumerate(tasks):
            tid = str(task.get("id") or f"task_{idx}").strip() or f"task_{idx}"
            path = [str(p) for p in task.get("path") or []]
            desc = str(task.get("description") or "")
            if len(path) < 2:
                out.append(f"{tid}: path is too short")
                continue
            semantic = _path_semantic_risk(
                path,
                cfg.pages,
                check_edge_grounding=False,
            )
            if semantic:
                out.append(f"{tid}: semantic-risk path ({semantic})")
                continue
            workflow = _workflow_quality_issue(path, cfg.pages, desc)
            if workflow:
                out.append(f"{tid}: workflow-risk path ({workflow})")
        return out

    def _finalize_tasks(tasks: list[dict[str, Any]], stage: str) -> list[dict[str, Any]]:
        selected = _select_diverse_task_dicts(
            tasks,
            cfg.pages,
            difficulty.task_count,
        )[: difficulty.task_count]
        local_issues = _local_episode_issues(selected)
        if local_issues:
            print(f"[planner][{stage}-local-audit] rejected {len(local_issues)} issue(s)")
            for issue in local_issues[:8]:
                print(f"  · {issue}")
            selected = _tasks_not_flagged_by_audit(selected, local_issues)
        if len(selected) < difficulty.task_count:
            raise ValueError(
                f"{stage} did not leave enough locally coherent tasks: "
                f"{len(selected)}/{difficulty.task_count}"
            )
        audit_issues = _llm_audit_episode_tasks(
            llm, cfg, selected[: difficulty.task_count], difficulty, seed,
        )
        if audit_issues:
            print(f"[planner][{stage}-final-audit] rejected {len(audit_issues)} issue(s)")
            for issue in audit_issues[:8]:
                print(f"  · {issue}")
            selected = _tasks_not_flagged_by_audit(
                selected[: difficulty.task_count], audit_issues,
            )
        if len(selected) < difficulty.task_count:
            raise ValueError(
                f"{stage} did not leave enough final-audited tasks: "
                f"{len(selected)}/{difficulty.task_count}"
            )
        return _exact_candidate_tasks(selected[: difficulty.task_count])

    try:
        graph_tasks = _stage2_use_generated_tasks(cfg, difficulty)
        audit_issues = _llm_audit_episode_tasks(
            llm, cfg, graph_tasks[: difficulty.task_count], difficulty, seed,
        )
        if not audit_issues:
            print("[planner][stage2-graph-tasks] using audited graph-emitted tasks")
            return _finalize_tasks(
                graph_tasks[: difficulty.task_count],
                "stage2-graph-tasks",
            )
        _remember(_tasks_not_flagged_by_audit(graph_tasks, audit_issues))
        print(
            f"[planner][stage2-graph-audit] rejected "
            f"{len(audit_issues)} issue(s)"
        )
        for issue in audit_issues[:8]:
            print(f"  · {issue}")
        issues = audit_issues
    except ValueError as e:
        issues = [str(e)]

    # For robustness and speed, code constructs exact connected candidates
    # after semantic/workflow filtering, then the LLM chooses/describes the
    # most human-realistic tasks. This avoids asking the LLM to count graph
    # edge costs or spell long repaired page ids from a huge graph.
    candidate_paths = _stage2_candidate_paths_for_llm(
        cfg, difficulty, max_candidates=max(80, difficulty.task_count * 20),
    )
    if not candidate_paths:
        raise ValueError(
            "No realistic exact-cost candidate paths survived filtering. "
            f"Recent issues: {(issues or [])[:8]}"
        )
    if len(candidate_paths) < difficulty.task_count:
        raise ValueError(
            f"Only {len(candidate_paths)} realistic exact-cost candidate "
            f"path(s) survived filtering, need {difficulty.task_count}. "
            "Regenerate the graph with more coherent task-completable paths."
        )
    issues = [
        "Choose only from the filtered exact candidate paths, and write "
        "realistic human goals that match the selected path actions."
    ]
    for attempt in range(8):
        tasks, new_issues = _call_llm_task_generation(
            llm,
            cfg,
            difficulty,
            seed,
            candidate_paths=candidate_paths,
            previous_issues=issues,
        )
        print(
            f"[planner][stage2-llm-candidates] attempt {attempt+1}: "
            f"accepted {len(tasks)}/{difficulty.task_count} task(s)"
        )
        if len(tasks) >= difficulty.task_count:
            audit_issues = _llm_audit_episode_tasks(
                llm, cfg, tasks[: difficulty.task_count], difficulty, seed,
            )
            if not audit_issues:
                _remember(tasks)
                return _finalize_tasks(best_tasks, "stage2-llm-candidates")
            _remember(_tasks_not_flagged_by_audit(tasks, audit_issues))
            if len(best_tasks) >= difficulty.task_count:
                return _finalize_tasks(best_tasks, "stage2-llm-candidates")
            print(
                f"[planner][stage2-llm-audit] rejected "
                f"{len(audit_issues)} issue(s)"
            )
            for issue in audit_issues[:8]:
                print(f"  · {issue}")
            issues = audit_issues
            continue
        _remember(tasks)
        if len(best_tasks) >= difficulty.task_count:
            audit_issues = _llm_audit_episode_tasks(
                llm, cfg, best_tasks[: difficulty.task_count], difficulty, seed,
            )
            if not audit_issues:
                return _exact_candidate_tasks(best_tasks)
            clean_best = _tasks_not_flagged_by_audit(
                best_tasks[: difficulty.task_count], audit_issues,
            )
            if len(clean_best) >= difficulty.task_count:
                return _finalize_tasks(clean_best, "stage2-llm-candidates")
            print(
                f"[planner][stage2-llm-audit] rejected "
                f"{len(audit_issues)} issue(s)"
            )
            for issue in audit_issues[:8]:
                print(f"  · {issue}")
            issues = audit_issues
            continue
        issues = new_issues or [f"only {len(tasks)} valid candidate tasks returned"]
        for issue in issues[:8]:
            print(f"  · {issue}")

    if len(best_tasks) < difficulty.task_count:
        print(
            "[planner][stage2-llm-candidates] filling remaining task slots "
            "from pre-filtered exact candidates"
        )
        existing_paths: set[tuple[str, ...]] = set()
        existing_final_hops: set[tuple[str, str]] = set()
        for task in best_tasks:
            task_path = tuple(str(p) for p in (task.get("path") or []))
            existing_paths.add(task_path)
            if len(task_path) >= 2:
                existing_final_hops.add((task_path[-2], task_path[-1]))
        auto_raw: list[dict[str, Any]] = []
        for idx, path in enumerate(candidate_paths, 1):
            path_key = tuple(str(p) for p in path)
            if path_key in existing_paths or len(path_key) < 2:
                continue
            final_hop = (path_key[-2], path_key[-1])
            if final_hop in existing_final_hops:
                continue
            if not _path_is_diverse_enough(
                [str(p) for p in path],
                best_selected_paths,
                cfg.pages,
                threshold=0.68,
            ):
                continue
            auto_raw.append({
                "id": f"auto_task_{idx}",
                "description": _describe_task_from_path_context(path, cfg.pages),
                "path": list(path),
            })
            existing_paths.add(path_key)
            existing_final_hops.add(final_hop)
            best_selected_paths.append([str(p) for p in path])
            if len(best_tasks) + len(auto_raw) >= difficulty.task_count:
                break
        auto_tasks, auto_issues = _validate_llm_tasks(
            auto_raw,
            cfg,
            difficulty,
            allow_repair=False,
        )
        if auto_issues:
            for issue in auto_issues[:8]:
                print(f"  · auto-fill skipped: {issue}")
        _remember(auto_tasks)

    if len(best_tasks) < difficulty.task_count:
        raise ValueError(
            "LLM task generation did not produce enough audited realistic exact-cost "
            f"paths: accepted {len(best_tasks)}/{difficulty.task_count}. "
            f"Recent issues: {(issues or [])[:8]}"
        )
    return _finalize_tasks(best_tasks, "stage2-auto-fill")


def _stage2_use_generated_tasks(
    cfg: AppConfig,
    difficulty: Difficulty,
) -> list[dict[str, Any]]:
    """Use tasks emitted with the page graph; validate without path repair."""
    tasks_raw = cfg.raw.get("tasks") or []
    tasks, issues = _validate_llm_tasks(
        tasks_raw,
        cfg,
        difficulty,
        allow_repair=False,
    )
    print(
        f"[planner][stage2-graph-tasks] accepted "
        f"{len(tasks)}/{difficulty.task_count} generated task(s)"
    )
    if len(tasks) != difficulty.task_count or issues:
        for issue in issues[:8]:
            print(f"  · {issue}")
        dropped = cfg.raw.get("_dropped_tasks") or []
        for item in dropped[:5]:
            print(f"  · dropped {item.get('id')}: {item.get('reason')}")
        raise ValueError(
            "generated graph tasks are not exact valid workflows: "
            f"{len(tasks)}/{difficulty.task_count} valid; "
            f"issues={(issues or [])[:6]}"
        )
    return tasks


def _stage2_candidate_paths_for_llm(
    cfg: AppConfig,
    difficulty: Difficulty,
    *,
    max_candidates: int,
) -> list[list[str]]:
    """Provide exact-cost, non-tap candidates so the LLM picks intents.

    This keeps difficulty/connectivity hard-guaranteed while moving semantic
    task selection and description away from hand-written scoring.
    """
    root = cfg.raw.get("app", {}).get("root_page", "")
    if not root or root not in cfg.pages:
        return []
    raw = _find_paths_dfs(
        cfg.pages,
        root,
        difficulty.max_task_path,
        max_results=max(4000, max_candidates * 60),
    )
    out: list[list[str]] = []
    accepted_pool: list[list[str]] = []
    seen_terminal_hops: set[tuple[str, str]] = set()
    selected_paths: list[list[str]] = []
    rejected_risky = 0
    rejected_workflow = 0
    semantic_reasons: Counter[str] = Counter()
    workflow_reasons: Counter[str] = Counter()

    def _profile(path: list[str]) -> tuple[str, ...]:
        return tuple(sorted(set(_action_types_for_path(path, cfg.pages))))

    def _append_candidate(path: list[str]) -> bool:
        hop = (path[-2], path[-1])
        if hop in seen_terminal_hops:
            return False
        if not _path_is_diverse_enough(
            path, selected_paths, cfg.pages, threshold=0.68,
        ):
            return False
        out.append(path)
        seen_terminal_hops.add(hop)
        selected_paths.append(path)
        return True

    def _candidate_score(path: list[str]) -> float:
        root_for_score = path[0] if path else root
        section_map = _bfs_section_map(cfg.pages, root_for_score)
        action_types = set(_action_types_for_path(path, cfg.pages))
        non_tap = len(action_types - {"tap"})
        return (
            _path_coherence_score(path, cfg.pages, section_map)
            + _path_structure_bonus(path, cfg.pages)
            + non_tap * 12.0
            + len(set(path[1:])) * 2.0
        )

    for path in raw:
        semantic_issue = _path_semantic_risk(
            path,
            cfg.pages,
            check_edge_grounding=False,
        )
        if semantic_issue:
            rejected_risky += 1
            semantic_reasons[semantic_issue.split(":", 1)[0]] += 1
            continue
        desc_hint = " ".join(
            str(cfg.pages.get(pid, {}).get("name") or pid)
            for pid in path
        )
        workflow_issue = _workflow_quality_issue(path, cfg.pages, desc_hint)
        if workflow_issue:
            rejected_workflow += 1
            workflow_reasons[workflow_issue.split(":", 1)[0]] += 1
            continue
        action_types = _action_types_for_path(path, cfg.pages)
        if not action_types or set(action_types) == {"tap"}:
            continue
        accepted_pool.append(path)

    accepted_pool.sort(key=_candidate_score, reverse=True)

    used_profiles: dict[tuple[str, ...], int] = {}
    used_sources: dict[str, int] = {}
    selected_signatures: list[frozenset[str]] = []
    first_pass_profile_quota = max(1, difficulty.task_count // 2)
    first_pass_source_quota = max(1, difficulty.task_count // 2)
    while accepted_pool and len(out) < max_candidates:
        best_idx = None
        best_score = -1e9
        for idx, path in enumerate(accepted_pool):
            profile = _profile(path)
            source = path[1] if len(path) > 1 else path[0]
            if used_profiles.get(profile, 0) >= first_pass_profile_quota:
                continue
            if used_sources.get(source, 0) >= first_pass_source_quota:
                continue
            sig = _path_text_signature(path, cfg.pages)
            max_overlap = max(
                (_signature_overlap(sig, prev) for prev in selected_signatures),
                default=0.0,
            )
            score = _candidate_score(path) - (max_overlap * 35.0)
            if score > best_score:
                best_score = score
                best_idx = idx
        if best_idx is None:
            break
        path = accepted_pool.pop(best_idx)
        if _append_candidate(path):
            profile = _profile(path)
            source = path[1] if len(path) > 1 else path[0]
            used_profiles[profile] = used_profiles.get(profile, 0) + 1
            used_sources[source] = used_sources.get(source, 0) + 1
            selected_signatures.append(_path_text_signature(path, cfg.pages))

    if len(out) < difficulty.task_count:
        # Last-resort expansion: still exact-cost, connected, non-tap, and
        # semantically filtered, but allow the same terminal action shape. This
        # is better than letting downstream config repair disconnected hops.
        for path in raw:
            if len(out) >= max_candidates:
                break
            if tuple(path) in {tuple(p) for p in out}:
                continue
            if _path_semantic_risk(
                path,
                cfg.pages,
                check_edge_grounding=False,
            ):
                continue
            desc_hint = " ".join(
                str(cfg.pages.get(pid, {}).get("name") or pid)
                for pid in path
            )
            if _workflow_quality_issue(path, cfg.pages, desc_hint):
                continue
            action_types = _action_types_for_path(path, cfg.pages)
            if not action_types or set(action_types) == {"tap"}:
                continue
            if not _path_is_diverse_enough(
                path, selected_paths, cfg.pages, threshold=0.72,
            ):
                continue
            out.append(path)
            selected_paths.append(path)
    if len(out) < difficulty.task_count:
        # Audit-backed expansion: candidate construction should not be the
        # final semantic judge. When local filters are too conservative, pass
        # additional exact-cost non-tap paths to the LLM episode audit rather
        # than regenerating the whole graph. The audit still rejects stitched
        # or non-causal tasks before rendering.
        existing = {tuple(p) for p in out}
        relaxed: list[list[str]] = []
        for path in raw:
            key = tuple(path)
            if key in existing:
                continue
            if _path_semantic_risk(
                path,
                cfg.pages,
                check_edge_grounding=False,
            ):
                continue
            desc_hint = " ".join(
                str(cfg.pages.get(pid, {}).get("name") or pid)
                for pid in path
            )
            if _workflow_quality_issue(path, cfg.pages, desc_hint):
                continue
            action_types = _action_types_for_path(path, cfg.pages)
            if not action_types or set(action_types) == {"tap"}:
                continue
            if any(
                (cfg.pages.get(pid, {}).get("name", "") or "").lower()
                in {"phone home", "app drawer"}
                for pid in path[3:]
            ):
                continue
            relaxed.append(path)
        relaxed.sort(key=_candidate_score, reverse=True)
        for path in relaxed:
            if len(out) >= max_candidates:
                break
            if not _path_is_diverse_enough(
                path, selected_paths, cfg.pages, threshold=0.78,
            ):
                continue
            out.append(path)
            selected_paths.append(path)
    print(
        f"[planner][stage2-llm] prepared {len(out)} exact candidate path(s) "
        f"for LLM task selection"
    )
    if rejected_risky:
        print(
            f"[planner][stage2-llm] filtered {rejected_risky} "
            f"semantic-risk candidate path(s)"
        )
        print(
            "[planner][stage2-llm] semantic-risk top reasons: "
            + ", ".join(f"{k}={v}" for k, v in semantic_reasons.most_common(5))
        )
    if rejected_workflow:
        print(
            f"[planner][stage2-llm] filtered {rejected_workflow} "
            f"workflow-risk candidate path(s)"
        )
        print(
            "[planner][stage2-llm] workflow-risk top reasons: "
            + ", ".join(f"{k}={v}" for k, v in workflow_reasons.most_common(5))
        )
    return out


def _validate_task_entity_consistency(
    tasks: list[dict[str, Any]],
    pages: dict[str, Any],
) -> int:
    """Ensure task descriptions only reference entities from their path.

    If an LLM-generated description mentions entities not in the path,
    replace it with a deterministic auto-description (guaranteed safe).
    No LLM regeneration — the auto fallback is correct by construction.
    """
    fixed = 0
    for idx, task in enumerate(tasks):
        desc = task.get("description", "")
        path = task.get("path", [])
        if not desc or len(path) < 2:
            continue

        desc_entities: set[str] = set()
        quoted_values = [
            q.strip()
            for q in re.findall(r"['\"]([^'\"]{3,})['\"]", desc)
            if q.strip()
        ]
        for word in re.findall(r"\b[A-Z][a-zA-Z]{2,}\b", desc):
            desc_entities.add(word)
        for word in re.findall(r"\b[A-Z]{2,5}\b", desc):
            if len(word) >= 3:
                desc_entities.add(word)
        for word in re.findall(r"[#$]\S+|\b\d[\w.-]{2,}\b", desc):
            desc_entities.add(word)

        path_text_parts: list[str] = []
        for i, pid in enumerate(path):
            page = pages.get(pid, {})
            path_text_parts.append(page.get("name", ""))
            path_text_parts.append(page.get("role", ""))
            next_pid = path[i + 1] if i + 1 < len(path) else None
            for el in page.get("elements", []):
                tgt = el.get("target") or el.get("toggle_off_target") or ""
                if next_pid is not None and tgt != next_pid:
                    continue
                path_text_parts.append(el.get("label", ""))
                if el.get("match"):
                    path_text_parts.append(str(el["match"]))
        path_text = " ".join(path_text_parts).lower()

        unmatched = [e for e in desc_entities if e.lower() not in path_text]
        ungrounded_quotes = [
            q for q in quoted_values
            if q.lower() not in path_text
        ]
        path_entities = _entity_keys_from_text(path_text)
        desc_entity_keys = _entity_keys_from_text(desc)
        missing_path_entity = (
            path_entities
            and (
                not desc_entity_keys
                or path_entities.isdisjoint(desc_entity_keys)
            )
        )
        if not unmatched and not ungrounded_quotes and not missing_path_entity:
            continue

        task["description"] = _describe_task_auto(path, pages)
        existing_id = str(task.get("id") or "").strip()
        if not (
            existing_id.startswith("auto_task_")
            or existing_id.startswith("exact_task_")
        ):
            task["id"] = f"task_{idx}"
        fixed += 1

    return fixed


def _filter_to_task_path_issues(
    report: VerifierReport,
    cfg: AppConfig,
) -> None:
    """Downgrade graph-level issues to minor if they don't affect any task path.

    Only elements traversed during a task can corrupt training signal.
    Graph elements not on any task path are cosmetic.
    """
    task_elements: set[tuple[str, str]] = set()
    pages = cfg.raw.get("pages") or {}
    for task in cfg.raw.get("tasks", []):
        path = task.get("path", [])
        for i in range(len(path) - 1):
            src, dst = path[i], path[i + 1]
            for el in (pages.get(src) or {}).get("elements", []):
                tgt = el.get("target") or el.get("toggle_off_target") or ""
                if tgt == dst:
                    task_elements.add((src, el.get("id", "")))

    for m in report.mismatches:
        if m.severity != "critical":
            continue
        if re.match(r"\[task\s+", m.issue):
            continue
        if (m.page_id, m.element_id) not in task_elements:
            m.severity = "minor"

    if not any(m.severity == "critical" for m in report.mismatches):
        report.verdict = "pass"


# ── Stage 3b: Parametric task variation ─────────────────────────────

def _build_parametric_prompt(
    cfg: AppConfig,
    tasks: list[dict[str, Any]],
    n_variants: int,
) -> str:
    """Build a prompt asking the LLM to generate parameter variants."""
    app = cfg.raw.get("app", {})
    task_blocks = []
    for task in tasks:
        path = task.get("path", [])
        inputs = []
        for j in range(len(path) - 1):
            src = path[j]
            dst = path[j + 1]
            for el in cfg.pages.get(src, {}).get("elements", []):
                tgt = el.get("target") or el.get("toggle_off_target")
                if tgt != dst:
                    continue
                et = (el.get("type") or "tap").lower()
                match_val = el.get("match")
                if match_val and et in ("input", "type", "text_input",
                                        "dropdown", "scroll_find"):
                    inputs.append({
                        "element_id": el.get("id", ""),
                        "type": et,
                        "label": el.get("label", ""),
                        "original_match": match_val,
                    })
                break
        if not inputs:
            continue
        task_blocks.append(
            f"Task: {task['id']}\n"
            f"  Description: {task.get('description', '')}\n"
            f"  Parametric elements:\n"
            + "\n".join(
                f"    - {inp['element_id']} ({inp['type']}): "
                f"label=\"{inp['label']}\", match=\"{inp['original_match']}\""
                for inp in inputs
            )
        )

    if not task_blocks:
        return ""

    return (
        "Generate parametric task variants for a mobile app.\n"
        f"App: {app.get('name', '')}\n\n"
        f"For each task below, generate {n_variants} alternative parameter "
        "sets. Each variant changes the input match values AND the task "
        "description to use different but realistic values (different names, "
        "amounts, items, queries). Keep the same task structure/path.\n\n"
        + "\n\n".join(task_blocks) + "\n\n"
        "## Output — return YAML only, no markdown fences:\n"
        "variants:\n"
        "  - task_id: <original_task_id>\n"
        "    variant_index: <1-based>\n"
        "    description: <updated description>\n"
        "    match_values:\n"
        "      <element_id>: <new_match_value>\n"
    )


def _stage3b_parametric_variants(
    llm: LLMClient,
    cfg: AppConfig,
    tasks: list[dict[str, Any]],
    n_variants: int = 3,
) -> list[dict[str, Any]]:
    """Generate parametric variants of tasks with different match values."""
    prompt = _build_parametric_prompt(cfg, tasks, n_variants)
    if not prompt:
        return tasks

    try:
        raw = _strip_fences(llm.generate_html(prompt)).strip()
        parsed = yaml.safe_load(raw)
        variants_raw = (parsed or {}).get("variants") or []
    except Exception as e:
        print(f"[planner][stage3b] parametric generation failed: {e}")
        return tasks

    task_by_id = {t["id"]: t for t in tasks}
    for vr in variants_raw:
        if not isinstance(vr, dict):
            continue
        base_id = vr.get("task_id", "")
        base_task = task_by_id.get(base_id)
        if not base_task:
            continue
        vi = vr.get("variant_index", 0)
        new_desc = vr.get("description") or base_task.get("description", "")
        match_vals = vr.get("match_values") or {}
        tasks.append({
            "id": f"{base_id}_v{vi}",
            "description": new_desc,
            "path": list(base_task["path"]),
            "parametric_variant_of": base_id,
            "match_overrides": match_vals,
        })

    print(f"[planner][stage3b] total tasks after variants: {len(tasks)}")
    return tasks


# ── press_back injection ─────────────────────────────────────────────

def _inject_press_back(cfg: AppConfig) -> int:
    """Add press_back targeting the shallowest forward-edge parent (BFS).

    Real Android back-stack: back returns to the hierarchically correct
    parent, not an arbitrary page that happens to link here.
    """
    pages = cfg.raw.get("pages") or {}
    root = (cfg.raw.get("app") or {}).get("root_page", "")

    fwd_adj: dict[str, list[str]] = {}
    parents_of: dict[str, list[str]] = {}
    for pid, page in pages.items():
        for el in page.get("elements") or []:
            if (el.get("type") or "").lower() in _BACK_TYPES:
                continue
            tgt = el.get("target") or ""
            if tgt and tgt != pid and tgt in pages:
                fwd_adj.setdefault(pid, []).append(tgt)
                parents_of.setdefault(tgt, []).append(pid)

    # BFS depth from root
    depth: dict[str, int] = {root: 0}
    queue: deque[str] = deque([root])
    while queue:
        node = queue.popleft()
        for child in fwd_adj.get(node, []):
            if child not in depth:
                depth[child] = depth[node] + 1
                queue.append(child)

    injected = 0
    for pid, page in pages.items():
        if pid == root:
            continue
        has_back = any(
            (el.get("type") or "").lower() in _BACK_TYPES
            for el in page.get("elements") or []
        )
        if has_back:
            continue
        parents = parents_of.get(pid, [])
        if not parents:
            continue
        parent = min(parents, key=lambda p: depth.get(p, 9999))
        page.setdefault("elements", []).insert(0, {
            "id": f"back_from_{pid}",
            "type": "press_back",
            "label": "Back",
            "target": parent,
        })
        injected += 1

    if injected:
        print(f"[planner] injected press_back on {injected} page(s)")
    return injected


# ── Main orchestrator ────────────────────────────────────────────────

def _build_hint_prompt(base_prompt: str, hint_yaml: str) -> str:
    verifier_section = ""
    if "# VERIFIER ISSUES" in hint_yaml:
        parts = hint_yaml.split("# VERIFIER ISSUES")
        hint_yaml = parts[0].rstrip()
        verifier_section = (
            "\n\n## Semantic verifier issues from the previous attempt\n\n"
            "The following issues MUST be fixed. Each describes a semantic "
            "mismatch (e.g. a label leading to the wrong page, a button "
            "bypassing required steps). Redesign the page graph to avoid "
            "ALL of these:\n\n" + parts[1].strip()
        )
    return (
        f"{base_prompt}\n\n"
        f"## Structural hint from a previous generation attempt\n\n"
        f"The YAML below was generated for a similar request but failed "
        f"quality checks. Use it as a STRUCTURAL STARTING POINT — keep "
        f"its page topology and element wiring where sensible, but fix "
        f"any issues (dangling targets, low density, insufficient depth). "
        f"Do NOT copy it verbatim — improve it.\n\n"
        f"```yaml\n{hint_yaml[-6000:]}\n```"
        f"{verifier_section}"
    )


def _append_stage2_feedback_hint(hint_yaml: str | None, issue: Exception) -> str:
    base = hint_yaml or ""
    return (
        base.rstrip()
        + "\n\n# VERIFIER ISSUES\n"
        + "Stage 2 task episode audit failed before rendering. Redesign the "
        + "page graph and task-critical edges so exact-cost candidate paths "
        + "are causal, stateful, and bounded within one app episode. Specific "
        + f"failure:\n- {issue}\n"
    )


def _plan_with_llm(
    llm: LLMClient,
    prompt: str,
    out_path: str | Path,
    model: str,
    *,
    difficulty: Difficulty | None = None,
    seed: dict[str, Any] | None = None,
    verifier_llm: LLMClient | None = None,
    verifier_template: str | Path | None = None,
    verifier_retries: int = 0,
    category_name: str = "",
    parametric_variants: int = 0,
    previous_graph_hint: str | None = None,
) -> Path:
    """Three-stage decomposed planner pipeline."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    max_gen_attempts = 5
    tasks: list[dict[str, Any]] | None = None
    verifier_hint_yaml: str | None = previous_graph_hint

    for gen_attempt in range(max_gen_attempts):
        # ── Stage 1: Generate page graph ──
        label = "[planner][stage1]"
        effective_prompt = prompt
        if gen_attempt == 0 and verifier_hint_yaml:
            label = "[planner][stage1-seeded]"
            effective_prompt = _build_hint_prompt(prompt, verifier_hint_yaml)
            print("[planner] using previous graph as structural hint")
        elif verifier_hint_yaml and gen_attempt > 0:
            label = f"[planner][stage1-retry-{gen_attempt+1}]"
            effective_prompt = _build_hint_prompt(prompt, verifier_hint_yaml)
            print(f"[planner] retrying Stage 1 with verifier feedback "
                  f"(attempt {gen_attempt+1}/{max_gen_attempts})")
        elif gen_attempt > 0:
            label = "[planner][stage1-fresh]"
            print("[planner] retrying Stage 1 with fresh generation")

        cfg = _call_planner_safe(llm, effective_prompt, out_path, model,
                                 difficulty, label=label)

        # ── Programmatic structural fixes (before repair loop) ──
        _resolve_self_loops(cfg)
        _materialize_missing_targets_raw(cfg.raw)
        _ensure_form_submit_siblings_raw(cfg.raw)
        _enforce_stateful_action_targets_raw(cfg.raw)
        _propagate_state_values_raw(cfg.raw)
        _fix_list_row_collapse(cfg)
        _fix_toggle_match(cfg)
        _enforce_entity_consistency(cfg)
        _fix_label_target_alignment(cfg)
        _drop_semantic_risk_edges(cfg)
        _resolve_self_loops(cfg)
        _materialize_missing_targets_raw(cfg.raw)
        _ensure_form_submit_siblings_raw(cfg.raw)
        _enforce_stateful_action_targets_raw(cfg.raw)
        _propagate_state_values_raw(cfg.raw)
        _drop_orphan_pages(cfg)
        out_path.write_text(
            yaml.safe_dump(cfg.raw, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        cfg = load_config(out_path)

        cfg, issues = _graph_repair_loop(
            cfg, llm, prompt, out_path, model, difficulty,
            max_retries=verifier_retries,
        )

        hard_issues = [m for m in issues if not _is_soft_issue(m)]
        if hard_issues:
            if gen_attempt < max_gen_attempts - 1:
                print(f"[planner][stage1] {len(hard_issues)} hard structural "
                      f"issues — retrying")
                try:
                    verifier_hint_yaml = out_path.read_text(encoding="utf-8")
                except OSError:
                    verifier_hint_yaml = None
                continue
            for m in hard_issues[:10]:
                print(f"  · {m.issue}")
            raise ValueError(
                f"Stage 1 failed ({len(hard_issues)} issue(s)). "
                f"Raw: {out_path}"
            )

        # ── Stage 2: enumerate exact-cost paths, then use the LLM only to
        # choose/describe realistic workflows. This keeps connectivity and
        # horizon exact without regenerating the whole graph when task YAML is
        # imperfect.
        try:
            tasks = _stage2_llm_generate_tasks(llm, cfg, difficulty, seed)
            break
        except ValueError as e:
            if gen_attempt < max_gen_attempts - 1:
                print(f"[planner][stage2] generated task validation failed: {e}")
                try:
                    verifier_hint_yaml = out_path.read_text(encoding="utf-8")
                except OSError:
                    verifier_hint_yaml = None
                verifier_hint_yaml = _append_stage2_feedback_hint(
                    verifier_hint_yaml, e,
                )
                continue
            raise

    assert tasks is not None

    # ── Stage 3b: Parametric variants (optional) ──
    if parametric_variants > 0 and seed is not None:
        tasks = _stage3b_parametric_variants(
            llm, cfg, tasks, n_variants=parametric_variants,
        )

    cfg.raw["tasks"] = tasks
    _validate_task_entity_consistency(cfg.raw["tasks"], cfg.pages)
    _inject_press_back(cfg)
    _pad_page_density(cfg, difficulty)

    out_path.write_text(
        yaml.safe_dump(cfg.raw, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    cfg = load_config(out_path)
    post_tasks, post_issues = _validate_llm_tasks(
        cfg.raw.get("tasks") or [],
        cfg,
        difficulty,
    )
    if len(post_tasks) != difficulty.task_count or post_issues:
        raise ValueError(
            "post-load task validation failed: "
            f"{len(post_tasks)}/{difficulty.task_count} valid task(s); "
            f"issues={post_issues[:6]}"
        )
    cfg.raw["tasks"] = post_tasks

    if cfg.raw.get("tasks"):
        if _drop_orphan_pages(cfg):
            out_path.write_text(
                yaml.safe_dump(cfg.raw, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )

    # ── Semantic verification ──
    import json as _json
    report: VerifierReport | None = None
    if verifier_llm is not None and verifier_template is not None:
        print("[planner] running semantic verifier...")
        report = verify_semantic_connectivity(
            cfg, verifier_template, llm=verifier_llm,
            category_name=category_name,
        )
        _filter_to_task_path_issues(report, cfg)
        if report.passed:
            print("[planner] semantic verification passed")
        else:
            for m in report.mismatches:
                if m.severity == "critical":
                    print(f"  · {m.issue}")

        verdict_path = out_path.with_suffix(out_path.suffix + ".verifier.json")
        verdict_path.write_text(
            _json.dumps(report.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    diff_raw = cfg.raw.get("difficulty") or {}
    print(
        f"[planner] wrote {out_path} "
        f"(pages={len(cfg.pages)}, tasks={len(cfg.tasks)}, "
        f"max_task_path={diff_raw.get('max_task_path')}, "
        f"avg_elements_per_page={diff_raw.get('avg_elements_per_page')})"
    )
    return out_path


# ── Public API ───────────────────────────────────────────────────────

def plan_app_config_from_dict(
    seed: dict[str, Any],
    template_path: str | Path,
    out_path: str | Path,
    model: str = "gpt-5.4-mini",
    *,
    verifier_template: str | Path | None = None,
    verifier_model: str | None = None,
    verifier_retries: int = 2,
    verify: bool = True,
    llm_seed: int | None = None,
    temperature: float = 0.0,
    parametric_variants: int = 0,
    previous_graph_hint: str | None = None,
) -> Path:
    """Run the 3-stage decomposed planner pipeline.

    Stage 1: LLM generates page graph (validated for density/connectivity)
    Stage 2: LLM generates full task descriptions and paths
    Stage 3: Code validates exact action count, graph connectivity, and diversity
    """
    tpl_dir = Path(template_path).parent
    graph_tpl = tpl_dir / "graph_prompt.txt"
    if graph_tpl.exists():
        prompt = build_graph_prompt(graph_tpl, seed)
    else:
        raise FileNotFoundError(
            f"graph_prompt.txt not found in {tpl_dir}. "
            f"The 3-stage pipeline requires graph_prompt.txt."
        )

    llm = make_client(model, seed=llm_seed, temperature=temperature)
    diff = Difficulty.from_dict(seed.get("difficulty"))
    meta = seed.get("seed", seed)
    category_name = meta.get("category_name", "") or ""
    verifier_llm = None
    if verify and verifier_template is not None:
        vmodel = verifier_model or model
        verifier_seed = None if llm_seed is None else (llm_seed ^ 0x5A5A5A5A)
        verifier_llm = make_client(vmodel, seed=verifier_seed, temperature=temperature)
        print(f"[planner] semantic verifier enabled (model={vmodel})")
    return _plan_with_llm(
        llm,
        prompt,
        out_path,
        model,
        difficulty=diff,
        seed=seed,
        verifier_llm=verifier_llm,
        verifier_template=verifier_template if verify else None,
        verifier_retries=verifier_retries,
        category_name=category_name,
        parametric_variants=parametric_variants,
        previous_graph_hint=previous_graph_hint,
    )

# ---------------------------------------------------------------------------
# 2-stage pipeline (Stage A skeleton → Stage B element fill → merge)
# ---------------------------------------------------------------------------


def _normalize_pages(pages: Any) -> dict[str, dict[str, Any]]:
    if isinstance(pages, list):
        out: dict[str, dict[str, Any]] = {}
        for p in pages:
            if isinstance(p, dict) and isinstance(p.get("name"), str):
                out[p["name"]] = p
        return out
    if isinstance(pages, dict):
        return {k: (v if isinstance(v, dict) else {}) for k, v in pages.items()}
    return {}


def merge_skeleton_and_elements(
    skeleton: dict[str, Any],
    elements: dict[str, Any],
    difficulty: Difficulty,
) -> dict[str, Any]:
    """Merge Stage A skeleton (app + pages-with-role + edges + tasks) with
    Stage B element-fill (pages-with-elements). Skeleton is canonical for
    graph (edges, tasks, root_page) and page identity (name, role); Stage B
    contributes the `elements:` list per page."""
    skel_app = dict(skeleton.get("app") or {})
    elem_app = elements.get("app") or {}
    if isinstance(elem_app, dict):
        for k, v in elem_app.items():
            if k not in skel_app and v not in (None, ""):
                skel_app[k] = v

    skel_pages = _normalize_pages(skeleton.get("pages"))
    elem_pages = _normalize_pages(elements.get("pages"))

    merged_pages: dict[str, dict[str, Any]] = {}
    for pid, skel_page in skel_pages.items():
        merged = dict(skel_page)
        elem_page = elem_pages.get(pid) or {}
        merged["elements"] = elem_page.get("elements") or []
        merged_pages[pid] = merged

    out = {
        "app": skel_app,
        "pages": merged_pages,
        "edges": skeleton.get("edges") or [],
        "tasks": skeleton.get("tasks") or [],
        "difficulty": {
            "avg_elements_per_page": difficulty.avg_elements_per_page,
            "task_count": difficulty.task_count,
            "max_task_path": difficulty.max_task_path,
            "task_path": difficulty.max_task_path + 1,
        },
    }
    # Keep Stage B responsible for materializing controls. Post-merge code may
    # validate, normalize passive evidence, and inject declared persistent
    # chrome elsewhere, but it must not invent edge-covering controls or pages:
    # doing so hides the exact dead-affordance failures that make the generated
    # mobile app unusable for online RL.
    for a in _hydrate_elements_from_edge_controls(out):
        print(f"[two-stage][post] {a}")
    for a in _convert_passive_rows_to_contextual_actions(out):
        print(f"[two-stage][post] {a}")
    for a in _synthesize_missing_edge_taps(out):
        print(f"[two-stage][post] {a}")
    # A2: one skeleton edge = one source control. The LLM occasionally emits
    # several same-destination controls (a chrome back + a content CTA, or a
    # picker's options all collapsed onto one target). Deterministically keep
    # the control matching the skeleton edge action and turn the extras into
    # inert display evidence — instead of failing Stage B validation and
    # burning LLM retries. (Declared open_picker options are split into their
    # own pages earlier by skeleton A1, so this handles the genuine-duplicate
    # case, not real multi-option pickers.)
    for a in _dedupe_edge_covering_controls(out):
        print(f"[two-stage][post] {a}")
    # NOTE: deterministic density padding was removed. It injected inert filler
    # rows with generic labels ('Recent activity', 'Related item', '<page>
    # overview', 'Saved note') to silently hit the avg-elements target BEFORE
    # the Stage B density check — which both made pages look unreal (the LLM
    # elaborated those seed labels into fake products) and prevented the LLM
    # from ever being asked to fill density with REAL content. Density is now
    # met by the LLM via `_stage_b_visible_density_feedback`, which already
    # instructs page-specific observable state (selected value, amount, status,
    # total, date, workflow step), and §15a of the page prompt forbids invented
    # filler rows.
    return out


def _hydrate_elements_from_edge_controls(merged: dict[str, Any]) -> list[str]:
    """Copy Stage A edge-control metadata onto Stage B edge elements.

    Stage A is the graph contract owner. When it declares a dropdown/picker
    edge, its control block carries the semantic option set; Stage B is only
    responsible for drawing that declared control. This pass does not invent
    pages, targets, actions, or choices. It transfers the declared metadata to
    the rendered element so the loader and strict audit can preserve it.
    """
    pages = merged.get("pages") or {}
    if not isinstance(pages, dict):
        return []
    actions: list[str] = []
    for edge in merged.get("edges") or []:
        if not isinstance(edge, dict):
            continue
        src = edge.get("from")
        dst = edge.get("to")
        if not isinstance(src, str) or not isinstance(dst, str):
            continue
        control = edge.get("control")
        if not isinstance(control, dict):
            continue
        page = pages.get(src)
        if not isinstance(page, dict):
            continue
        elements = page.get("elements") or []
        if not isinstance(elements, list):
            continue
        matches = [
            el for el in elements
            if isinstance(el, dict) and el.get("target") == dst
        ]
        if len(matches) != 1:
            continue
        el = matches[0]
        copied: list[str] = []
        action = str(edge.get("action") or "").strip().lower()
        if action == "dropdown":
            options = [
                str(v).strip()
                for v in (control.get("options") or [])
                if str(v).strip()
            ]
            match = str(control.get("match") or "").strip()
            if options and not el.get("options"):
                el["options"] = options
                copied.append("options")
            if match and not el.get("match"):
                el["match"] = match
                copied.append("match")
        if copied:
            actions.append(
                f"edge {src}->{dst}: copied control "
                f"{', '.join(copied)} to rendered element"
            )
    return actions


def _ensure_search_input_fallbacks(merged: dict[str, Any]) -> list[str]:
    """Give search/filter text fields an explicit no-match branch.

    Search inputs have two outcomes in the mobile contract: the task match
    branch and an inert no-results branch. Stage B often renders the visible
    search field correctly but omits the fallback target, which makes the
    action graph ambiguous for the simulator. The fallback is not a task hop;
    it is the standard alternate result state for the same search box.
    """
    pages = merged.get("pages") or {}
    if not isinstance(pages, dict):
        return []
    actions: list[str] = []
    for pid, page in list(pages.items()):
        if not isinstance(pid, str) or not isinstance(page, dict):
            continue
        elements = page.get("elements") or []
        if not isinstance(elements, list):
            continue
        for el in elements:
            if not isinstance(el, dict):
                continue
            etype = str(el.get("type") or "").lower()
            if etype not in {"input", "type", "text_input"}:
                continue
            label_text = " ".join(
                str(x or "")
                for x in (
                    el.get("id"),
                    el.get("label"),
                    el.get("hint"),
                    page.get("name"),
                    page.get("role"),
                )
            ).lower()
            if not any(tok in label_text for tok in ("search", "filter", "find")):
                continue
            target = str(el.get("target") or "").strip()
            fallback = str(el.get("fallback_target") or "").strip()
            if fallback and fallback != pid and fallback != target and fallback in pages:
                continue
            base = re.sub(r"[^a-z0-9_]+", "_", f"{pid}_no_results".lower()).strip("_")
            fallback_id = base or f"{pid}_no_results"
            suffix = 2
            while fallback_id in pages and fallback_id in {pid, target}:
                fallback_id = f"{base}_{suffix}"
                suffix += 1
            if fallback_id not in pages:
                match = str(el.get("match") or "query").strip()
                pages[fallback_id] = {
                    "name": "No Results",
                    "role": (
                        "Alternate no-match state for the same search/filter "
                        f"field on {page.get('name') or pid}. The typed query "
                        f"{match!r} remains visible, but no matching task item "
                        "is selected."
                    ),
                    "elements": [
                        {
                            "id": "back",
                            "label": "Back",
                            "type": "press_back",
                            "target": pid,
                        },
                        {
                            "id": "empty_state",
                            "label": f"No results for {match}",
                            "type": "display",
                        },
                    ],
                }
            el["fallback_target"] = fallback_id
            actions.append(
                f"{pid}:{el.get('id') or 'search_input'} fallback_target={fallback_id}"
            )
    return actions


def _task_edge_set_from_raw(raw: dict[str, Any]) -> set[tuple[str, str]]:
    task_edges: set[tuple[str, str]] = set()
    for task in raw.get("tasks") or []:
        if not isinstance(task, dict):
            continue
        path = task.get("path") or []
        if not isinstance(path, list):
            continue
        for src, dst in zip(path, path[1:]):
            if isinstance(src, str) and isinstance(dst, str):
                task_edges.add((src, dst))
    return task_edges


_EDGE_ACTION_PRIORITY = {
    "tap": 1,
    "press_back": 1,
    "swipe": 2,
    "long_press": 3,
    "input": 4,
    "type": 4,
    "text_input": 4,
    "dropdown": 4,
    "scroll_find": 4,
    "toggle": 4,
    "checkbox": 4,
}


def _preferred_edge_action(old: str, new: str) -> str:
    old = str(old or "tap").strip().lower()
    new = str(new or "tap").strip().lower()
    if not old or old == new:
        return new or old
    return (
        new
        if _EDGE_ACTION_PRIORITY.get(new, 1) > _EDGE_ACTION_PRIORITY.get(old, 1)
        else old
    )


def _edge_action_map(raw: dict[str, Any]) -> dict[tuple[str, str], str]:
    """Resolve edge action for a page pair without letting tap overwrite state.

    Some repaired skeletons contain duplicate ``from``/``to`` edges with
    conflicting actions. Task paths still need one action per hop, so prefer
    the task's explicit ``edge_action_plan`` first; for support edges, prefer
    semantic non-tap actions over a later duplicate tap.
    """
    action_by_pair: dict[tuple[str, str], str] = {}
    for task in raw.get("tasks") or []:
        if not isinstance(task, dict):
            continue
        path = task.get("path")
        plan = task.get("edge_action_plan")
        if not isinstance(path, list) or not isinstance(plan, list):
            continue
        for idx, (src, dst) in enumerate(zip(path, path[1:])):
            if not isinstance(src, str) or not isinstance(dst, str):
                continue
            if idx >= len(plan):
                continue
            action = str(plan[idx] or "tap").strip().lower()
            if action:
                action_by_pair[(src, dst)] = action
    for edge in raw.get("edges") or []:
        if not isinstance(edge, dict):
            continue
        src = edge.get("from")
        dst = edge.get("to")
        if not isinstance(src, str) or not isinstance(dst, str):
            continue
        pair = (src, dst)
        action = str(edge.get("action") or "tap").strip().lower()
        if pair in action_by_pair:
            continue
        action_by_pair[pair] = _preferred_edge_action(
            action_by_pair.get(pair, ""),
            action,
        )
    return action_by_pair


def _dedupe_edge_covering_controls(merged: dict[str, Any]) -> list[str]:
    """Enforce the Stage-B invariant that one graph edge has one control.

    The element prompt already states this contract, but LLMs occasionally
    emit both a chrome back button and a content control to the same target,
    or duplicate a row/CTA for the same skeleton edge. Keeping both makes the
    mobile action graph ambiguous. This normalization preserves the control
    whose type matches the skeleton edge and turns extra content affordances
    into inert display evidence; duplicate chrome back controls are removed.
    """
    pages = merged.get("pages") or {}
    edges = merged.get("edges") or []
    if not isinstance(pages, dict) or not isinstance(edges, list):
        return []

    edge_action_by_pair = _edge_action_map(merged)

    actions: list[str] = []

    def _etype(el: dict[str, Any]) -> str:
        return str(el.get("type") or "tap").strip().lower()

    def _matches_action(el: dict[str, Any], action: str) -> bool:
        et = _etype(el)
        if action in {"input", "type", "text_input"}:
            return et in _INPUT_TYPES
        return et == action

    for pid, page in pages.items():
        if not isinstance(pid, str) or not isinstance(page, dict):
            continue
        elements = page.get("elements")
        if not isinstance(elements, list):
            continue

        by_target: dict[str, list[tuple[int, dict[str, Any]]]] = {}
        for idx, el in enumerate(elements):
            if not isinstance(el, dict):
                continue
            tgt = el.get("target")
            if isinstance(tgt, str) and tgt:
                by_target.setdefault(tgt, []).append((idx, el))

        remove_indices: set[int] = set()
        for tgt, items in by_target.items():
            if len(items) <= 1:
                continue
            action = edge_action_by_pair.get((pid, tgt), "tap")

            def _rank(item: tuple[int, dict[str, Any]]) -> tuple[int, int, int]:
                idx, el = item
                et = _etype(el)
                is_back = et in _BACK_TYPES or et in _CHROME_TYPES
                matches = _matches_action(el, action)
                # Prefer an action-matching content control; chrome back is
                # only the keeper when no content control covers the edge.
                return (0 if matches and not is_back else 1,
                        0 if not is_back else 1,
                        idx)

            keep_idx, keep_el = sorted(items, key=_rank)[0]
            for idx, el in items:
                if idx == keep_idx:
                    continue
                et = _etype(el)
                if et in _BACK_TYPES or et in _CHROME_TYPES:
                    remove_indices.add(idx)
                    continue
                el.pop("target", None)
                el["type"] = "display"
                label = str(el.get("label") or el.get("id") or "Reference")
                el["label"] = label
            controls = [
                f"{el.get('id')}:{_etype(el)}"
                for idx, el in items
                if idx != keep_idx
            ]
            actions.append(
                f"{pid}->{tgt}: kept {keep_el.get('id')}:{_etype(keep_el)} "
                f"and neutralized duplicate control(s) {controls}"
            )

        if remove_indices:
            page["elements"] = [
                el for idx, el in enumerate(elements)
                if idx not in remove_indices
            ]

    return actions


def _normalize_typed_value_for_instruction(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()


def _task_descriptions_by_edge(raw: dict[str, Any]) -> dict[tuple[str, str], list[tuple[str, str]]]:
    by_edge: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for task in raw.get("tasks") or []:
        if not isinstance(task, dict):
            continue
        tid = str(task.get("id") or "")
        desc = str(task.get("description") or "")
        path = task.get("path") or []
        if not isinstance(path, list):
            continue
        for src, dst in zip(path, path[1:]):
            if isinstance(src, str) and isinstance(dst, str):
                by_edge.setdefault((src, dst), []).append((tid, desc))
    return by_edge


def _is_strict_task_edge(raw: dict[str, Any], src: str, dst: str) -> bool:
    diff = raw.get("difficulty") or {}
    try:
        target_cost = int(diff.get("max_task_path") or 0)
    except (TypeError, ValueError):
        target_cost = 0
    return target_cost >= 16 and (src, dst) in _task_edge_set_from_raw(raw)



_INPUT_TYPES = ("input", "type", "text_input")

_GENERIC_DETAIL_PID = "_item_detail_generic"

_CHROME_MODAL_RE = re.compile(
    r"\b(modal|sheet|dialog|overlay|popover)\b",
    re.IGNORECASE,
)


def _inject_persistent_chrome(merged: dict[str, Any]) -> list[str]:
    """Append nav-bar tap elements to every non-modal page based on
    `app.shared_ui.bottom_nav`.

    The page renderer paints the persistent bottom strip when it sees
    matching tap entries on a page (each tab = one tap element pointing
    to its target, identified by the chrome slot's `id`). Stage B
    element-fill is unaware of chrome, so we inject the entries
    deterministically here, after merging, so the strip is never
    rendered empty.

    Slots whose `target` equals the current page id are SKIPPED — the
    renderer paints those as the selected (non-interactive) tab. Slots
    are also skipped on:
      * pages whose id is in `shared_ui.excluded_pages`
      * pages whose id starts with `_` (mechanically-minted helpers)
      * pages whose `role` or `name` contains modal / sheet / dialog /
        overlay / popover keywords (composer / confirmation pages
        often DO want persistent chrome — caller can override via
        `shared_ui.excluded_pages`)

    Dedup is by chrome `id` only — content elements that happen to
    target the same hub stay; only the chrome slot itself is
    deduplicated to avoid double-emission across reruns.
    """
    actions: list[str] = []
    app = merged.get("app") or {}
    if not isinstance(app, dict):
        return actions
    shared_ui = app.get("shared_ui") or {}
    if not isinstance(shared_ui, dict):
        return actions
    # If the planner scattered nav tabs as per-page elements (ids like
    # `nav_home`/`nav_accounts`) but never declared a shared `bottom_nav`, the
    # renderer is told there is NO bottom bar — so those tabs render as body
    # list cards (with broken filler icons) on leaf pages and a proper bar on
    # hub pages: inconsistent chrome. Reconstruct the bottom_nav spec from the
    # distinct nav_* page elements that already point to real pages (no target
    # invention) so the renderer paints ONE consistent bottom tab bar.
    if not shared_ui.get("bottom_nav"):
        _all_pages = merged.get("pages") or {}
        _all_pids = set(_all_pages.keys()) if isinstance(_all_pages, dict) else set()
        _recovered: dict[str, dict[str, str]] = {}
        for _pid, _pg in (_all_pages.items() if isinstance(_all_pages, dict) else []):
            if _pid in {"phone_home", "app_drawer"} or str(_pid).startswith("ext_app_"):
                continue
            for _el in ((_pg.get("elements") or []) if isinstance(_pg, dict) else []):
                if not isinstance(_el, dict):
                    continue
                _eid = str(_el.get("id") or "")
                _tgt = str(_el.get("target") or "")
                if _eid.startswith("nav_") and _tgt in _all_pids and _eid not in _recovered:
                    _recovered[_eid] = {
                        "id": _eid,
                        "target": _tgt,
                        "label": str(_el.get("label") or _eid[4:].replace("_", " ").title()),
                    }
        # Only a consistent multi-tab set (3+) is a real bottom bar, not a lone
        # cross-link; fewer than that stays content, not chrome.
        if len(_recovered) >= 3:
            shared_ui["bottom_nav"] = list(_recovered.values())
            app["shared_ui"] = shared_ui
            actions.append(
                "persistent-nav: reconstructed bottom_nav from "
                f"{len(_recovered)} scattered nav tab(s)"
            )
    nav = shared_ui.get("bottom_nav") or []
    if not isinstance(nav, list) or not nav:
        return actions

    pages = merged.get("pages") or {}
    if not isinstance(pages, dict):
        return actions
    page_ids = set(pages.keys())

    slots: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    seen_targets: set[str] = set()
    for tab in nav:
        if not isinstance(tab, dict):
            continue
        tid = str(tab.get("id") or "").strip()
        target = str(tab.get("target") or "").strip()
        label = str(tab.get("label") or "").strip()
        if not (tid and target and label):
            continue
        if target not in page_ids:
            actions.append(
                f"chrome slot {tid!r} drops invalid target {target!r}"
            )
            continue
        if tid in seen_ids or target in seen_targets:
            continue
        seen_ids.add(tid)
        seen_targets.add(target)
        slots.append({"id": tid, "target": target, "label": label})
    if not slots:
        # All declared slots were invalid → drop the whole bar from the spec
        # so the renderer is not told to paint tabs it cannot wire.
        if nav:
            shared_ui["bottom_nav"] = []
            actions.append("chrome spec cleared (no valid bottom_nav targets)")
        return actions

    # Prune the spec itself to the surviving slots. The page renderer paints
    # the tab bar from `shared_ui.bottom_nav`; leaving an invalid-target slot
    # in the spec would render a tab with no backing element (a dead tab). The
    # LLM frequently declares aspirational targets that never became pages, so
    # we keep only the slots we can actually wire — consistent, non-fatal, and
    # no target invention.
    kept_ids = {s["id"] for s in slots}
    pruned_nav = [
        tab for tab in nav
        if isinstance(tab, dict) and str(tab.get("id") or "").strip() in kept_ids
    ]
    if len(pruned_nav) != len([t for t in nav if isinstance(t, dict)]):
        shared_ui["bottom_nav"] = pruned_nav
        actions.append(
            f"chrome spec pruned to {len(pruned_nav)} wired slot(s) "
            f"(dropped {len(nav) - len(pruned_nav)} with absent targets)"
        )

    excluded: set[str] = set()
    for x in shared_ui.get("excluded_pages") or []:
        if isinstance(x, str) and x:
            excluded.add(x)

    injected_total = 0
    skipped_modal = 0
    for pid, page in pages.items():
        if not isinstance(page, dict):
            continue
        if pid in excluded or pid.startswith("_"):
            skipped_modal += 1
            continue
        # The phone launcher home, the app drawer, and external-app landing
        # pages are NOT part of the app — they must not carry the app's bottom
        # nav. Injecting nav tabs there makes the page renderer draw them as
        # extra launcher "app icons" (a fake 'Search'/'Lists' app on the home
        # screen). Skip all launcher-frame pages.
        if _is_launcher_path_page(pid) or pid.startswith("ext_app_"):
            skipped_modal += 1
            continue
        role = str(page.get("role") or "")
        name = str(page.get("name") or "")
        if _CHROME_MODAL_RE.search(role) or _CHROME_MODAL_RE.search(name):
            skipped_modal += 1
            continue
        elements = page.get("elements")
        if not isinstance(elements, list):
            elements = []
            page["elements"] = elements
        existing_ids = {
            str(el.get("id"))
            for el in elements
            if isinstance(el, dict) and el.get("id")
        }
        # Targets this page already reaches via a content control. Injecting a
        # nav tab to the same target would create TWO controls performing the
        # same hop (`page->X`), which the strict simulator audit rejects as an
        # ambiguous action graph. Skip the chrome slot in that case — the
        # content control already provides that navigation.
        existing_targets = {
            str(el.get("target"))
            for el in elements
            if isinstance(el, dict) and el.get("target")
        }
        for slot in slots:
            if slot["target"] == pid:
                continue
            if slot["id"] in existing_ids:
                continue
            if slot["target"] in existing_targets:
                continue
            elements.append({
                "id": slot["id"],
                "type": "tap",
                "target": slot["target"],
                "label": slot["label"],
            })
            existing_ids.add(slot["id"])
            injected_total += 1

    if injected_total:
        actions.append(
            f"chrome injection: {injected_total} nav slot(s) added across "
            f"{len(pages) - skipped_modal} non-modal page(s) "
            f"(skipped {skipped_modal} modal/excluded)"
        )
    return actions


def _finalize_generic_detail_page(merged: dict[str, Any]) -> list[str]:
    """Reconcile the auto-injected `_item_detail_generic` page with what
    Stage B actually emitted.

    The page is always present in the skeleton (mechanically minted by
    ``auto_repair_skeleton``) so Stage B has a guaranteed fallback target
    for peer card-shaped elements on listing/grid pages. After Stage B
    completes:

      * If at least one element on any page targets the generic page,
        synthesize matching ``edges`` entries so the merged config is
        topologically consistent (every element target is backed by an
        edge). The page's own ``press_back`` is also pinned to
        ``app.root_page`` if missing — the static skeleton can't model
        per-arrival history, so root is the safest universal parent.

      * If NO element references the generic page, drop it (and any
        leftover edges to/from it) so the merged config has no orphan.
        Stage B chose not to need it; surfacing an unused page would
        only inflate render output."""
    actions: list[str] = []
    pages = merged.get("pages") or {}
    if not isinstance(pages, dict) or _GENERIC_DETAIL_PID not in pages:
        return actions

    referrers: set[str] = set()
    for pid, page in pages.items():
        if not isinstance(page, dict) or pid == _GENERIC_DETAIL_PID:
            continue
        for el in page.get("elements") or []:
            if isinstance(el, dict) and el.get("target") == _GENERIC_DETAIL_PID:
                referrers.add(pid)
                break

    edges = merged.get("edges")
    if not isinstance(edges, list):
        edges = []
        merged["edges"] = edges

    if not referrers:
        pages.pop(_GENERIC_DETAIL_PID, None)
        merged["edges"] = [
            e for e in edges
            if not (
                isinstance(e, dict)
                and (e.get("to") == _GENERIC_DETAIL_PID
                     or e.get("from") == _GENERIC_DETAIL_PID)
            )
        ]
        actions.append(
            f"dropped unused '{_GENERIC_DETAIL_PID}' "
            f"(no element targeted it)"
        )
        return actions

    existing_edges: set[tuple[str, str]] = set()
    for e in edges:
        if isinstance(e, dict):
            f, t = e.get("from"), e.get("to")
            if isinstance(f, str) and isinstance(t, str):
                existing_edges.add((f, t))
    for src in sorted(referrers):
        if (src, _GENERIC_DETAIL_PID) not in existing_edges:
            edges.append({
                "from": src,
                "to": _GENERIC_DETAIL_PID,
                "hint": "tap any listed item card",
            })
            actions.append(
                f"synthesized edge {src} → {_GENERIC_DETAIL_PID}"
            )

    generic_page = pages.get(_GENERIC_DETAIL_PID)
    if isinstance(generic_page, dict):
        elements = generic_page.get("elements")
        if not isinstance(elements, list):
            elements = []
            generic_page["elements"] = elements
        root_pid = ((merged.get("app") or {}).get("root_page")
                    if isinstance(merged.get("app"), dict) else None)
        if isinstance(root_pid, str) and root_pid in pages:
            has_back = any(
                isinstance(el, dict)
                and str(el.get("type") or "").lower() == "press_back"
                for el in elements
            )
            if not has_back:
                elements.append({
                    "id": "back",
                    "type": "press_back",
                    "target": root_pid,
                })
                actions.append(
                    f"appended press_back on '{_GENERIC_DETAIL_PID}' "
                    f"→ '{root_pid}'"
                )

    return actions


def _synthesize_submit_taps(merged: dict[str, Any]) -> list[str]:
    """Legacy no-op.

    The loader now preserves task-path content-entry inputs when the input
    edge itself is part of the declared skeleton path. Adding an extra
    synthetic submit control here changes the task action budget after Stage A
    has already solved it, which violates strict max_task_path.
    """
    return []


_STATE_COMMIT_ACTIONS = {"dropdown", "toggle", "checkbox"}
_CTA_WORD_RE = re.compile(
    r"\b("
    r"continue|next|apply|done|review|confirm|save|submit|proceed|"
    r"finish|finalize|commit|update|create|allocate|schedule|assign"
    r")\b",
    re.IGNORECASE,
)

def _state_commit_cta_repairs(merged: dict[str, Any]) -> list[str]:
    """Make the hop after a state action an explicit CTA tap.

    A dropdown/toggle/checkbox edge is the state-changing gesture and lands on
    the same screen with the selected/checked/toggled value visible. If the
    workflow continues, the next edge must be a separate Continue/Review/Apply
    style tap, not another option row such as "High" or "Strategy".
    """
    pages = merged.get("pages") or {}
    tasks = merged.get("tasks") or []
    if not isinstance(pages, dict) or not isinstance(tasks, list):
        return []
    actions: list[str] = []
    for task in tasks:
        if not isinstance(task, dict):
            continue
        tid = str(task.get("id") or "task")
        path = task.get("path")
        plan = task.get("edge_action_plan")
        if not isinstance(path, list) or not isinstance(plan, list):
            continue
        norm_plan = [str(a).strip().lower() for a in plan]
        for idx, action in enumerate(norm_plan[:-1]):
            if action not in _STATE_COMMIT_ACTIONS or norm_plan[idx + 1] != "tap":
                continue
            if idx + 2 >= len(path):
                continue
            state_pid = str(path[idx + 1])
            next_pid = str(path[idx + 2])
            page = pages.get(state_pid)
            next_page = pages.get(next_pid)
            if not isinstance(page, dict) or not isinstance(next_page, dict):
                continue
            elements = page.setdefault("elements", [])
            if not isinstance(elements, list):
                elements = []
                page["elements"] = elements
            matching = [
                el for el in elements
                if isinstance(el, dict)
                and str(el.get("target") or "") == next_pid
                and str(el.get("type") or "tap").lower() == "tap"
            ]
            next_name = str(next_page.get("name") or next_pid.replace("_", " ")).strip()
            cta_label = (
                "Review"
                if re.search(r"\breview|summary\b", next_name, re.I)
                else f"Continue to {next_name[:36]}".strip()
            )
            if not matching:
                used_ids = {
                    str(el.get("id") or "")
                    for el in elements
                    if isinstance(el, dict)
                }
                base_id = re.sub(
                    r"[^a-z0-9_]+",
                    "_",
                    f"continue_to_{next_pid}".lower(),
                ).strip("_")[:64] or f"continue_to_{idx + 2}"
                eid = base_id
                suffix = 2
                while eid in used_ids:
                    eid = f"{base_id}_{suffix}"
                    suffix += 1
                elements.append({
                    "id": eid,
                    "label": cta_label,
                    "type": "tap",
                    "target": next_pid,
                })
                actions.append(f"{tid}: added post-{action} CTA {state_pid}->{next_pid}")
            else:
                chosen = matching[0]
                label = str(chosen.get("label") or chosen.get("id") or "")
                if not _CTA_WORD_RE.search(label):
                    chosen["id"] = (
                        re.sub(
                            r"[^a-z0-9_]+",
                            "_",
                            f"continue_to_{next_pid}".lower(),
                        ).strip("_")[:64]
                        or str(chosen.get("id") or "continue")
                    )
                    chosen["label"] = cta_label
                    actions.append(
                        f"{tid}: relabeled post-{action} tap "
                        f"{state_pid}->{next_pid} as CTA"
                    )
            state_label = {
                "dropdown": "Selected value applied",
                "toggle": "Toggle state applied",
                "checkbox": "Checked state applied",
            }[action]
            has_state_evidence = any(
                isinstance(el, dict)
                and str(el.get("type") or "").lower() == "display"
                and re.search(
                    r"\b(selected|checked|enabled|on|applied|active)\b",
                    str(el.get("label") or ""),
                    re.I,
                )
                for el in elements
            )
            if not has_state_evidence:
                elements.insert(0, {
                    "id": f"{action}_applied_state",
                    "label": state_label,
                    "type": "display",
                })
                actions.append(f"{tid}: added post-{action} state evidence on {state_pid}")
    return actions


_AUTO_TRANSITION_HINTS = (
    "automatic",
    "auto-transition",
    "auto transition",
    "spinner",
    "progress",
    "loading",
    "load complete",
    "on success",
    "after delay",
    "timeout",
)


def _label_from_hint(hint: Any) -> str:
    if not isinstance(hint, str):
        return "Continue"
    h = hint.strip().lower()
    if not h:
        return "Continue"
    if any(k in h for k in _AUTO_TRANSITION_HINTS):
        return "Continue"
    # crude verb-phrase shortener: take up to first 4 words, capitalize
    words = hint.strip().split()
    short = " ".join(words[:4])
    return short[:40] if short else "Continue"


def _synthesize_missing_edge_taps(merged: dict[str, Any]) -> list[str]:
    """Do not synthesize generic tap bridges.

    Older runs filled missing plain-tap edges with ``advance_to_*`` buttons.
    That made graphs executable, but it created exactly the unrealistic mobile
    hops the strict audit is meant to reject. Stage B must emit the real
    tab/list row/card/CTA itself; otherwise `_stage_b_action_semantics_feedback`
    retries the element pass for task-path edges and non-task support edges
    simply remain unavailable.
    """
    return []


_DROPDOWN_FIELD_RE = re.compile(
    r"\b("
    r"dropdown|select|selector|picker|choice|option|frequency|interval|"
    r"type|category|sort|filter|period|range|method|strategy|account|"
    r"risk|profile|priority|visibility"
    r")\b",
    re.IGNORECASE,
)

_NON_FIELD_CONTROL_RE = re.compile(
    r"\b("
    r"submit|continue|confirm|save|apply|finish|done|next|back|home|"
    r"row|card|detail|summary|status|total|balance|metric|receipt"
    r")\b",
    re.IGNORECASE,
)


def _element_semantic_text(
    el: dict[str, Any],
    edge: dict[str, Any],
    pages: dict[str, Any],
    src: str,
    dst: str,
) -> str:
    return " ".join([
        src,
        dst,
        str(el.get("id") or ""),
        str(el.get("label") or ""),
        str(el.get("hint") or ""),
        str(edge.get("hint") or ""),
        str((pages.get(src) or {}).get("name") or ""),
        str((pages.get(src) or {}).get("role") or ""),
        str((pages.get(dst) or {}).get("name") or ""),
        str((pages.get(dst) or {}).get("role") or ""),
    ]).lower()


def _element_can_cover_edge_action(
    el: dict[str, Any],
    action: str,
    edge: dict[str, Any],
    pages: dict[str, Any],
    src: str,
    dst: str,
) -> bool:
    old = str(el.get("type") or "tap").lower()
    text = _element_semantic_text(el, edge, pages, src, dst)
    if old == action:
        return True
    if action in {"input", "type", "text_input"}:
        return _element_can_be_input_for_edge(el, edge, pages, src, dst)
    if action == "dropdown":
        return (
            old not in _INPUT_TYPES
            and bool(_DROPDOWN_FIELD_RE.search(text))
            and not bool(_NON_FIELD_CONTROL_RE.search(text))
        )
    if action == "scroll_find":
        if re.search(r"^\s*(scroll|swipe|find|locate|search)\s+(to|for|down|up)\b", text, re.I):
            return False
        return old not in _INPUT_TYPES and bool(
            re.search(r"\b(list|row|results?|saved|items?|browse|directory|feed|catalog|history)\b", text)
        )
    if action in {"toggle", "checkbox"}:
        return old not in _INPUT_TYPES and bool(
            re.search(r"\b(toggle|switch|checkbox|check|enable|allow|agree|alert|notify)\b", text)
        )
    if action in {"tap", "swipe", "long_press"}:
        return old not in _INPUT_TYPES
    return True


def _edge_cover_score(
    el: dict[str, Any],
    action: str,
    edge: dict[str, Any],
    pages: dict[str, Any],
    src: str,
    dst: str,
) -> int:
    old = str(el.get("type") or "tap").lower()
    text = _element_semantic_text(el, edge, pages, src, dst)
    score = 0
    if old == action:
        score += 100
    if action in {"input", "type", "text_input"} and _element_can_be_input_for_edge(
        el, edge, pages, src, dst
    ):
        score += 40
    if action == "dropdown" and _DROPDOWN_FIELD_RE.search(text):
        score += 40
    if action == "scroll_find" and re.search(r"\b(list|row|results?|saved|items?|directory|feed|catalog|history)\b", text):
        score += 35
    if action == "scroll_find" and re.search(r"^\s*(scroll|swipe|find|locate|search)\s+(to|for|down|up)\b", text, re.I):
        score -= 100
    if action in {"toggle", "checkbox"} and re.search(r"\b(toggle|switch|checkbox|check|enable|allow|agree)\b", text):
        score += 35
    if re.search(r"\b(primary|cta|button|continue|confirm|save|apply|finish|done)\b", text):
        score += 12 if action == "tap" else -30
    if re.search(r"\b(display|summary|metric|status|total|balance|receipt)\b", text):
        score -= 35
    if old in {"display", "label"}:
        score -= 50
    return score


def _coerce_elements_to_skeleton_edge_actions(merged: dict[str, Any]) -> list[str]:
    """Make Stage B element types honor Stage A when semantics are compatible.

    This must not turn an entity row/card into an input field just because
    Stage A used an input action. Unsafe mismatches are left for the Stage B
    repair loop to fix with a real field, or for the skeleton to be rejected.
    """
    pages = merged.get("pages") or {}
    if not isinstance(pages, dict):
        return []
    action_by_pair = _edge_action_map(merged)
    edge_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    outgoing_by_src: dict[str, list[dict[str, Any]]] = {}
    for e in merged.get("edges") or []:
        if not isinstance(e, dict):
            continue
        src = e.get("from")
        dst = e.get("to")
        action = str(e.get("action") or "").strip().lower()
        if isinstance(src, str) and isinstance(dst, str) and action:
            if (
                (src, dst) not in edge_by_pair
                or action_by_pair.get((src, dst)) == action
            ):
                edge_by_pair[(src, dst)] = e
            outgoing_by_src.setdefault(src, []).append(e)
    actions: list[str] = []
    for (src, dst), action in sorted(action_by_pair.items()):
        page = pages.get(src)
        if not isinstance(page, dict):
            continue
        candidates = [
            el for el in page.get("elements") or []
            if isinstance(el, dict) and el.get("target") == dst
        ]
        if not candidates:
            continue
        edge = edge_by_pair.get((src, dst)) or {}
        if any(
            str(el.get("type") or "tap").lower() == action
            and _element_can_cover_edge_action(el, action, edge, pages, src, dst)
            for el in candidates
        ):
            continue
        viable = [
            el for el in candidates
            if _element_can_cover_edge_action(el, action, edge, pages, src, dst)
        ]
        if not viable:
            labels = ", ".join(
                str(el.get("id") or el.get("label") or "?")
                for el in candidates[:3]
            )
            actions.append(
                f"edge {src}->{dst}: refused unsafe coercion to {action} "
                f"for candidate(s) {labels}"
            )
            continue
        chosen = max(
            viable,
            key=lambda el: _edge_cover_score(el, action, edge, pages, src, dst),
        )
        old = str(chosen.get("type") or "tap").lower()
        if old == action:
            continue
        chosen["type"] = action
        if action in {"input", "type", "text_input"}:
            chosen["match"] = _safe_input_match_for_edge(chosen, edge, pages, dst)
        elif action == "dropdown":
            options, match = _semantic_dropdown_values(
                chosen,
                edge,
                outgoing_by_src.get(src) or [],
                pages,
                dst,
            )
            chosen["options"] = options
            chosen["match"] = match
        elif action == "scroll_find":
            match = str(chosen.get("match") or chosen.get("label") or "").strip()
            if not match or match.lower() in {"", "target item", "sample"}:
                chosen["match"] = _choice_from_page(dst, pages.get(dst))
        actions.append(
            f"edge {src}->{dst}: coerced only '{chosen.get('id') or chosen.get('label')}' "
            f"from {old} to {action}"
        )
    return actions


def _synthesize_missing_semantic_edge_controls(merged: dict[str, Any]) -> list[str]:
    """Add one real edge-covering control when Stage B omitted the action type.

    This is intentionally narrow: it only fills controls whose semantics are
    already declared by Stage A (input/dropdown/scroll_find/toggle/checkbox)
    and only when a compatible control is absent. It never adds new targets or
    task hops, so strict path length remains unchanged.
    """
    pages = merged.get("pages") or {}
    if not isinstance(pages, dict):
        return []
    actions: list[str] = []
    outgoing_by_src: dict[str, list[dict[str, Any]]] = {}
    for e in merged.get("edges") or []:
        if isinstance(e, dict) and isinstance(e.get("from"), str):
            outgoing_by_src.setdefault(str(e.get("from")), []).append(e)

    for edge in merged.get("edges") or []:
        if not isinstance(edge, dict):
            continue
        src = edge.get("from")
        dst = edge.get("to")
        action = str(edge.get("action") or "").strip().lower()
        if not isinstance(src, str) or not isinstance(dst, str):
            continue
        if action not in {"input", "type", "text_input", "dropdown", "scroll_find", "toggle", "checkbox"}:
            continue
        page = pages.get(src)
        if not isinstance(page, dict):
            continue
        elements = page.setdefault("elements", [])
        if not isinstance(elements, list):
            elements = []
            page["elements"] = elements
        matching = [
            el for el in elements
            if isinstance(el, dict) and el.get("target") == dst
        ]
        compatible_existing = [
            el for el in matching
            if (
                isinstance(el, dict)
                and str(el.get("type") or "tap").lower() == action
                and _element_can_cover_edge_action(el, action, edge, pages, src, dst)
            )
        ]
        if compatible_existing:
            if action == "dropdown":
                for el in compatible_existing:
                    options, match = _semantic_dropdown_values(
                        el,
                        edge,
                        outgoing_by_src.get(src) or [],
                        pages,
                        dst,
                    )
                    el["options"] = options
                    el["match"] = match
            continue

        base_label = (
            _clean_choice_text(edge.get("hint"))
            or _choice_from_page(dst, pages.get(dst))
            or _clean_choice_text(dst.replace("_", " ").title())
        )
        pseudo = {
            "id": _safe_element_id(action, src, dst, base_label),
            "label": base_label,
            "target": dst,
        }
        if not _element_can_cover_edge_action(pseudo, action, edge, pages, src, dst):
            continue

        used_ids = {
            str(el.get("id") or "") for el in elements if isinstance(el, dict)
        }
        eid = str(pseudo["id"])
        suffix = 2
        while eid in used_ids:
            eid = f"{pseudo['id']}_{suffix}"
            suffix += 1
        new_el: dict[str, Any] = {
            "id": eid,
            "label": base_label,
            "type": "input" if action in {"type", "text_input"} else action,
            "target": dst,
        }
        if action in {"input", "type", "text_input"}:
            new_el["match"] = _safe_input_match_for_edge(new_el, edge, pages, dst)
        elif action == "dropdown":
            options, match = _semantic_dropdown_values(
                new_el,
                edge,
                outgoing_by_src.get(src) or [],
                pages,
                dst,
            )
            new_el["options"] = options
            new_el["match"] = match
        elif action == "scroll_find":
            new_el["match"] = base_label
        elements.append(new_el)
        demoted = 0
        for el in matching:
            if not isinstance(el, dict):
                continue
            if el is new_el:
                continue
            if _element_can_cover_edge_action(el, action, edge, pages, src, dst):
                continue
            # The skeleton edge already has exactly one real covering control
            # (`new_el`). Any remaining same-target wrong-type element would
            # create an ambiguous action graph, so keep its text as inert
            # evidence instead of leaving a second control for the same hop.
            for key in (
                "target", "fallback_target", "toggle_off_target",
                "options", "match",
            ):
                el.pop(key, None)
            el["type"] = "display"
            demoted += 1
        actions.append(
            f"edge {src}->{dst}: synthesized missing {new_el['type']} "
            f"control '{eid}'"
        )
        if demoted:
            actions.append(
                f"edge {src}->{dst}: demoted {demoted} wrong-type "
                "same-target control(s) to display evidence"
            )
    return actions


def _safe_element_id(action: str, src: str, dst: str, label: str) -> str:
    seed = f"{action}_{label or dst}"
    eid = re.sub(r"[^a-z0-9_]+", "_", seed.lower()).strip("_")
    if not eid or eid in {"input", "dropdown", "tap"}:
        eid = f"{action}_{dst}"
    return eid[:64].strip("_") or f"{action}_{src}_{dst}"


_GENERIC_DROPDOWN_VALUES = {
    "option a", "option b", "option c", "option d",
    "result a", "result b", "item 1", "item 2", "sample",
}

def _clean_choice_text(value: Any) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip(" -:_\t\n\r")
    text = re.sub(
        r"^(tap|select|choose|open|set|show|filter by|scroll to|"
        r"swipe to|find|locate|search for)\s+",
        "",
        text,
        flags=re.I,
    )
    return text[:48].strip()


def _safe_input_match_for_edge(
    el: dict[str, Any],
    edge: dict[str, Any],
    pages: dict[str, Any],
    dst: str,
) -> str:
    existing = str(el.get("match") or "").strip()
    if existing and existing.lower() not in {"sample", "target item", "confirmed value"}:
        return existing
    text = " ".join([
        str(el.get("id") or ""),
        str(el.get("label") or ""),
        str(edge.get("hint") or ""),
        dst,
        str((pages.get(dst) or {}).get("name") or ""),
        str((pages.get(dst) or {}).get("role") or ""),
    ]).lower()
    dst_name = _clean_choice_text((pages.get(dst) or {}).get("name"))
    # Inference by UNIVERSAL field FORMAT only (date, time, free-text, search
    # filled with the very thing it leads to). No domain-content value guesses
    # (a money amount, a share count, a passenger count, a finance account
    # name): those are category-specific and belong to the planner-declared
    # `match`, not invented here — they fall through to the neutral default.
    if any(k in text for k in ("date", "schedule")):
        return "May 15"
    if "time" in text:
        return "2:30 PM"
    if any(k in text for k in ("message", "note", "comment", "bio")):
        return "Project note"
    if any(k in text for k in ("search", "query", "find")) and dst_name:
        return dst_name
    return "Entered value"


def _element_can_be_input_for_edge(
    el: dict[str, Any],
    edge: dict[str, Any],
    pages: dict[str, Any],
    src: str,
    dst: str,
) -> bool:
    text = " ".join([
        src,
        dst,
        str(el.get("id") or ""),
        str(el.get("label") or ""),
        str(edge.get("hint") or ""),
        str((pages.get(src) or {}).get("name") or ""),
        str((pages.get(src) or {}).get("role") or ""),
    ]).lower()
    # Strongest structural signal: the planner already declared a concrete typed
    # value for this element (it is, by construction, a field the user fills).
    declared = str(el.get("match") or el.get("value") or "").strip().lower()
    if declared and declared not in {"sample", "target item", "confirmed value"}:
        return True
    # Generic, domain-agnostic field words (no domain-noun vocabulary).
    if re.search(r"\b(input|field|form|entry|editor|textarea|composer|textbox|placeholder)\b", text):
        return True
    if re.search(r"\b(search|query)\b", text) and not re.search(
        r"\b(select|choose|open|view|detail|row|card)\b",
        text,
    ):
        return True
    if re.search(r"\b(compose|write|type|enter)\b", text) and re.search(
        r"\b(field|form|text|input)\b",
        text,
    ):
        return True
    return False


def _choice_from_page(page_id: str, page: dict[str, Any] | None) -> str:
    if isinstance(page, dict):
        for key in ("name", "role"):
            choice = _clean_choice_text(page.get(key))
            if choice and choice.lower() not in _GENERIC_DROPDOWN_VALUES:
                return choice
    return _clean_choice_text(page_id.replace("_", " ").title())


def _semantic_dropdown_values(
    element: dict[str, Any],
    edge: dict[str, Any],
    sibling_edges: list[dict[str, Any]],
    pages: dict[str, Any],
    dst: str,
) -> tuple[list[str], str]:
    """Infer non-placeholder dropdown options from graph context.

    Stage A owns the fact that this hop costs like a dropdown. If Stage B
    materialized the same hop as a tap, we preserve that contract while
    deriving choices from the edge fan-out and destination semantics instead
    of falling back to placeholder labels.
    """
    existing_options = [
        _clean_choice_text(v)
        for v in (element.get("options") or [])
        if _clean_choice_text(v)
    ]
    existing_match = _clean_choice_text(element.get("match"))
    if (
        len(existing_options) >= 3
        and existing_match
        and existing_match in existing_options
        and not any(v.lower() in _GENERIC_DROPDOWN_VALUES for v in existing_options)
        and existing_match.lower() not in _GENERIC_DROPDOWN_VALUES
    ):
        return existing_options[:5], existing_match

    candidates: list[str] = []
    for sib in sibling_edges:
        target = sib.get("to")
        if isinstance(target, str) and target in pages:
            candidates.append(_choice_from_page(target, pages.get(target)))
        hint = _clean_choice_text(sib.get("hint"))
        if hint:
            candidates.append(hint)

    for value in (
        existing_match,
        _clean_choice_text(element.get("label")),
        _clean_choice_text(edge.get("hint")),
        _choice_from_page(dst, pages.get(dst)),
    ):
        if value:
            candidates.insert(0, value)

    options: list[str] = []
    seen: set[str] = set()
    for value in candidates:
        value = _clean_choice_text(value)
        key = value.lower()
        if not value or key in seen or key in _GENERIC_DROPDOWN_VALUES:
            continue
        seen.add(key)
        options.append(value)
        if len(options) >= 5:
            break

    if not options:
        base = _choice_from_page(dst, pages.get(dst)) or "Selected value"
        options = [base]

    match = existing_match if existing_match in options else options[0]
    while len(options) < 3:
        base = match or options[0]
        suffix = ["Default", "Alternative", "Later", "Priority"][len(options) - 1]
        candidate = _clean_choice_text(f"{base} {suffix}")
        if candidate.lower() not in {v.lower() for v in options}:
            options.append(candidate)
        else:
            options.append(f"{base} Choice {len(options) + 1}")
    if match.lower() in _GENERIC_DROPDOWN_VALUES:
        match = options[0]
    return options[:5], match


def _convert_passive_rows_to_contextual_actions(merged: dict[str, Any]) -> list[str]:
    """Preserve passive rows as passive evidence.

    Earlier versions converted every Stage-B `display` row into a tap to
    maintain actionable density. That made read-only evidence such as
    amounts, step counters, disclaimers, and passive state rows eligible
    for task execution, producing unnatural paths like "tap Amount: $45.00".
    Density must not outrank UI honesty, so passive rows stay display-only.
    """
    return []


def _balance_actionable_density(merged: dict[str, Any], target_avg: int) -> list[str]:
    """Adjust actionable element count so rounded app density hits target."""
    pages = merged.get("pages") or {}
    if not isinstance(pages, dict) or not pages:
        return []
    page_items = [
        (pid, page)
        for pid, page in pages.items()
        if isinstance(page, dict) and not str(pid).startswith("_")
    ]
    if not page_items:
        return []

    def actionable_count(page: dict[str, Any]) -> int:
        return sum(
            1
            for el in page.get("elements") or []
            if isinstance(el, dict)
            and str(el.get("type") or "tap").lower() not in {"display", "press_back", "press_home", "press_enter"}
        )

    target_total = int(target_avg) * len(page_items)
    current_total = sum(actionable_count(page) for _, page in page_items)
    actions: list[str] = []
    if current_total > target_total:
        to_remove = current_total - target_total
        removed = 0
        for _, page in reversed(page_items):
            elements = page.get("elements")
            if not isinstance(elements, list):
                continue
            kept: list[dict[str, Any]] = []
            for el in elements:
                if (
                    removed < to_remove
                    and isinstance(el, dict)
                    and el.get("density_fill")
                    and str(el.get("type") or "tap").lower() not in {"press_back", "press_home", "press_enter"}
                ):
                    removed += 1
                    continue
                kept.append(el)
            page["elements"] = kept
            if removed >= to_remove:
                break
        if removed:
            actions.append(
                f"density balance: removed {removed} synthetic actionable row(s) "
                f"to hit avg_elements_per_page={target_avg}"
            )
            current_total -= removed
        if current_total >= target_total:
            return actions

    if current_total < target_total:
        actions.append(
            "density balance: left app below actionable target rather than "
            "inventing synthetic related-action taps"
        )
    return actions


def _stage_b_edge_manifest(skeleton: dict[str, Any]) -> str:
    """Compact per-page checklist for Stage B edge materialization."""
    pages = skeleton.get("pages") if isinstance(skeleton.get("pages"), dict) else {}
    task_edges = _task_edge_set_from_raw(skeleton)
    outgoing: dict[str, list[tuple[str, str, str, str, str, str]]] = {}
    for edge in skeleton.get("edges") or []:
        if not isinstance(edge, dict):
            continue
        src = edge.get("from")
        dst = edge.get("to")
        if not isinstance(src, str) or not isinstance(dst, str):
            continue
        if src not in pages or dst not in pages:
            continue
        action = str(edge.get("action") or "tap").strip().lower() or "tap"
        hint = str(edge.get("hint") or edge.get("label") or "").strip()
        if (src, dst) in task_edges:
            hint = (hint + "; " if hint else "") + "task-hop"
        control = edge.get("control") if isinstance(edge.get("control"), dict) else {}
        control_id = str(control.get("id") or "").strip()
        control_label = str(control.get("label") or "").strip()
        component = str(
            control.get("component") or control.get("kind") or ""
        ).strip()
        primitive = str(control.get("primitive") or "").strip()
        behavior = str(control.get("behavior") or "").strip()
        outgoing.setdefault(src, []).append(
            (dst, action, hint, control_id, control_label, component, primitive, behavior)
        )

    if not outgoing:
        return "- no skeleton edges"

    lines: list[str] = []
    for src in sorted(outgoing):
        src_page = pages.get(src) if isinstance(pages.get(src), dict) else {}
        title = str(src_page.get("name") or src)
        lines.append(f"- {src} ({title})")
        for (
            dst,
            action,
            hint,
            control_id,
            control_label,
            component,
            primitive,
            behavior,
        ) in outgoing[src]:
            dst_page = pages.get(dst) if isinstance(pages.get(dst), dict) else {}
            dst_title = str(dst_page.get("name") or dst)
            suffix = f" — {hint}" if hint else ""
            control_bits = []
            if control_id:
                control_bits.append(f"id `{control_id}`")
            if control_label:
                control_bits.append(f"label {control_label!r}")
            if component:
                control_bits.append(f"component {component!r}")
            if primitive:
                control_bits.append(f"primitive `{primitive}`")
            if behavior:
                control_bits.append(f"behavior `{behavior}`")
            control_text = "; " + ", ".join(control_bits) if control_bits else ""
            lines.append(
                f"  - exactly one `{action}` element with target `{dst}` "
                f"({dst_title}){control_text}{suffix}"
            )
    return "\n".join(lines)


def _failing_page_ids_from_feedback(
    feedback: str, skeleton: dict[str, Any],
) -> set[str]:
    """Skeleton page ids referenced by Stage B repair feedback.

    Every Stage B feedback line names the page(s) it concerns — semantic issues
    as ``{pid}:`` / ``{pid}->{tgt}``, density issues as ``{pid}+{n}`` /
    ``{pid}={n}`` — so any page id appearing in the feedback text marks that page
    for an incremental re-fill, letting a retry touch only the flagged pages
    instead of regenerating the whole app. Launcher/ext chrome is excluded
    (Stage B does not own those pages)."""
    pages = skeleton.get("pages") if isinstance(skeleton.get("pages"), dict) else {}
    if not pages or not feedback:
        return set()
    failing: set[str] = set()
    for pid in pages:
        if not isinstance(pid, str) or not pid:
            continue
        if pid in {"phone_home", "app_drawer"} or pid.startswith("ext_app_"):
            continue
        if re.search(r"(?<![\w-])" + re.escape(pid) + r"(?![\w-])", feedback):
            failing.add(pid)
    return failing


def _call_elements_once(
    llm: LLMClient,
    template_path: str | Path,
    skeleton: dict[str, Any],
    avg_elements_per_page: int,
    raw_path: Path,
    feedback: str | None = None,
    only_pages: set[str] | None = None,
) -> dict[str, Any]:
    """One Stage B LLM call → parsed dict {app?, pages: {pid: {elements}}}.

    When ``only_pages`` is given (incremental repair retry), the full skeleton is
    still supplied as context but the model is told to re-emit ONLY those pages'
    elements, and the parsed result is filtered to them — so a retry re-fills the
    few flagged pages instead of regenerating the whole app's element YAML.
    """
    skeleton_yaml = yaml.safe_dump(skeleton, sort_keys=False, allow_unicode=True)
    edge_manifest = _stage_b_edge_manifest(skeleton)
    skel_pages = skeleton.get("pages") if isinstance(skeleton.get("pages"), dict) else {}
    skel_app = skeleton.get("app") if isinstance(skeleton.get("app"), dict) else {}
    root = str((skel_app or {}).get("root_page") or "")
    reachable = _reachable_page_ids(skel_pages, root) if root else set(skel_pages)
    target_pages = [
        pid for pid in reachable
        if pid not in {"phone_home", "app_drawer"} and not str(pid).startswith("ext_app_")
    ]
    target_page_count = max(1, len(target_pages))
    target_visible_total = int(avg_elements_per_page) * target_page_count
    template = Path(template_path).read_text(encoding="utf-8")
    prompt = Template(template).safe_substitute(
        skeleton_yaml=skeleton_yaml,
        edge_manifest=edge_manifest,
        avg_elements_per_page=avg_elements_per_page,
        target_page_count=target_page_count,
        target_visible_total=target_visible_total,
    )
    if feedback:
        prompt = (
            prompt
            + "\n\n## Stage B repair feedback (HARD)\n"
            + feedback.strip()
            + "\n\nReturn the COMPLETE corrected YAML. Preserve every "
              "skeleton page name/role, cover every edge, and do not add "
              "new pages or targets outside the skeleton.\n"
        )
    if only_pages:
        prompt = (
            prompt
            + "\n\n## PARTIAL RE-FILL — emit ONLY these pages\n"
            "Every other page in the app is already correct and is being kept "
            "as-is. Return a YAML `pages:` mapping that contains EXACTLY these "
            "page ids and NOTHING else, fixing the repair feedback above for "
            "them while preserving each one's skeleton name/role and covering "
            "its edges:\n"
            + "\n".join(f"  - {pid}" for pid in sorted(only_pages))
            + "\nDo NOT emit any other page id.\n"
        )
    label = (
        f"Stage B element fill (partial: {len(only_pages)} page(s))"
        if only_pages else "Stage B element fill"
    )
    print(f"[two-stage] calling LLM for {label}")
    yaml_text = _strip_fences(llm.generate_html(prompt)).strip()
    raw_path.write_text(yaml_text, encoding="utf-8")
    try:
        parsed = yaml.safe_load(yaml_text)
    except yaml.YAMLError as e:
        # Stage B occasionally emits a stray unquoted colon inside a `role:` /
        # `label:` value ("role: Prior role: Alert config...") which PyYAML
        # reads as a nested mapping and rejects. Re-prompt ONCE with the exact
        # parser error to fix the quoting, rather than burning a whole Stage B
        # attempt (or failing the category) on a formatting slip.
        print(f"[two-stage] Stage B YAML parse failed ({type(e).__name__}); "
              "retrying once with error feedback")
        fix_prompt = (
            prompt
            + "\n\n## YAML PARSE ERROR — fix and re-emit the COMPLETE YAML\n"
            + f"The previous output failed YAML parsing: {e}\n"
            + "Most likely a string value contains an unescaped colon (e.g. "
            "`role: Prior role: ...`). DOUBLE-QUOTE every `role`, `label`, and "
            "text value that contains a colon or special character. Change "
            "nothing else. Return the full corrected YAML only.\n"
            + "Previous (invalid) output:\n```\n" + yaml_text + "\n```\n"
        )
        retry_text = _strip_fences(llm.generate_html(fix_prompt)).strip()
        retry_raw = raw_path.with_suffix(raw_path.suffix + ".yamlfix.txt")
        retry_raw.write_text(retry_text, encoding="utf-8")
        try:
            parsed = yaml.safe_load(retry_text)
        except yaml.YAMLError as e2:
            raise ValueError(
                f"Stage B returned invalid YAML twice: {e2}\n"
                f"Raw saved to: {raw_path} and {retry_raw}"
            ) from e2
    if not isinstance(parsed, dict):
        raise ValueError(
            f"Stage B output is not a YAML mapping. Raw saved to: {raw_path}"
        )
    if only_pages:
        pp = parsed.get("pages")
        if isinstance(pp, dict):
            parsed["pages"] = {k: v for k, v in pp.items() if k in only_pages}
    return parsed


def _stage_b_visible_density_feedback(
    merged: dict[str, Any],
    difficulty: Difficulty,
) -> str | None:
    """Pre-render density audit for Stage B.

    The strict simulator audit measures rendered layout bboxes. Before
    rendering, the closest source of truth is the declared ``elements`` list:
    every interactive element and every display evidence row should become a
    visible bbox, while press_enter/system are invisible mechanics.
    """
    pages = merged.get("pages") or {}
    if not isinstance(pages, dict) or not pages:
        return "No pages/elements were emitted."

    app = merged.get("app") if isinstance(merged.get("app"), dict) else {}
    root = str((app or {}).get("root_page") or "")
    reachable = _reachable_page_ids(pages, root) if root else set(pages)
    if not reachable:
        reachable = set(pages)

    excluded = {"phone_home", "app_drawer"}
    counts: list[tuple[str, int]] = []
    for pid in sorted(reachable):
        if pid in excluded or pid.startswith("ext_app_"):
            continue
        page = pages.get(pid) or {}
        # Inherently-sparse minted SCAFFOLDING pages (same-screen selection/
        # toggle state overlays, and the search no-results empty state) are not
        # content pages — exempt them from the content-density average so the
        # target bin is driven by real content pages the LLM CAN fill, and so
        # the post-render pass does not pad these legitimately-sparse states.
        _role = str(page.get("role") or "").lower()
        if (
            "same-screen" in _role
            or "same screen" in _role
            or "preserve the previous page title" in _role
            or "preserve the same workflow context" in _role
            or "no results / closest matches" in _role
        ):
            continue
        elems = page.get("elements") or []
        n = 0
        for el in elems:
            if not isinstance(el, dict):
                continue
            et = str(el.get("type") or "tap").lower()
            if et == "display":
                n += 1
                continue
            if et in {"system", "back", "home", "press_back", "press_home", "press_enter", "open_app"}:
                continue
            target = str(el.get("target") or "").strip()
            if not target or target.lower() == "self" or target == pid:
                continue
            n += 1
        counts.append((pid, n))

    if not counts:
        return "No target-app pages with visible elements were emitted."

    target = int(difficulty.avg_elements_per_page)
    avg = sum(n for _, n in counts) / len(counts)
    # Density is a realism knob, not the difficulty axis, and the model cannot
    # hit an exact per-page average — an exact-bin gate just oscillates (e.g.
    # 6.09<->6.26 for target 7) and burns the whole Stage B budget. Accept any
    # average within +/-1 of the target (matches pipeline._density_ok so every
    # density gate stays consistent).
    density_bin = int(avg + 0.5)
    if abs(avg - target) <= 1.0:
        return None

    desired_total = target * len(counts)
    current_total = sum(n for _, n in counts)
    delta = desired_total - current_total
    sparse = sorted(counts, key=lambda item: item[1])[:10]
    dense = sorted(counts, key=lambda item: item[1], reverse=True)[:5]
    if delta > 0:
        per_page_additions: list[str] = []
        remaining = delta
        for pid, n in sparse:
            if remaining <= 0:
                break
            add = min(max(0, target - n), remaining)
            if add:
                per_page_additions.append(f"{pid}+{add}")
                remaining -= add
        direction = (
            f"Add exactly {delta} visible elements total, mostly as "
            "contextual `type: display` evidence rows on sparse pages. "
            "Do not add fake taps or new targets. Recommended allocation: "
            + (", ".join(per_page_additions) if per_page_additions else "spread across sparse pages")
            + "."
        )
    else:
        direction = (
            f"Remove about {-delta} visible elements total from the densest "
            "pages. Preserve edge/task coverage."
        )

    sparse_lines = ", ".join(f"{pid}={n}" for pid, n in sparse)
    dense_lines = ", ".join(f"{pid}={n}" for pid, n in dense)
    return (
        f"Visible density is not render-robust before HTML: declared "
        f"average {avg:.2f}, rounded bin {density_bin}, target bin "
        f"{target}. "
        f"{direction}\n"
        f"Sparse pages: {sparse_lines}\n"
        f"Dense pages: {dense_lines}\n"
        "Visible elements include real controls with concrete targets and "
        "display evidence rows; system/back/enter mechanics do not count. "
        "Display evidence must be page-specific observable "
        "state such as selected value, amount, status, total, account, date, "
        "progress, receipt id, or workflow step."
    )


def _stage_b_loader_feedback(
    merged: dict[str, Any],
    difficulty: Difficulty,
) -> str | None:
    original_tasks = list(merged.get("tasks") or [])
    original_task_pages: set[str] = set()
    original_task_edges: set[tuple[str, str]] = set()
    for task in original_tasks:
        path = [p for p in (task.get("path") or []) if isinstance(p, str)]
        original_task_pages.update(path)
        original_task_edges.update(zip(path, path[1:]))

    cfg = AppConfig(raw=copy.deepcopy(merged))
    warnings = cfg.repair_and_validate()
    issues: list[str] = []
    pages = merged.get("pages") or {}
    for src, dst in sorted(original_task_edges):
        page = pages.get(src) if isinstance(pages, dict) else None
        elements = page.get("elements") if isinstance(page, dict) else None
        has_control = any(
            isinstance(el, dict)
            and el.get("target") == dst
            and str(el.get("type") or "tap").lower() in {
                "tap", "long_press", "swipe", "toggle", "dropdown",
                "checkbox", "scroll_find", "input", "type", "text_input",
            }
            for el in (elements or [])
        )
        if not has_control:
            issues.append(
                f"task path edge {src!r} -> {dst!r} has no concrete "
                "Stage-B control on the source page"
            )
    dropped = cfg.raw.get("_dropped_tasks") or []
    if len(cfg.tasks) != difficulty.task_count:
        issues.append(
            f"loader kept {len(cfg.tasks)}/{difficulty.task_count} tasks"
        )
    for item in dropped[:8]:
        issues.append(
            f"dropped {item.get('id')}: {item.get('reason')}"
        )
    for warning in warnings[:8]:
        if "dropping task" in warning or "dead end in task flow" in warning:
            issues.append(warning)
    for warning in warnings:
        page_match = re.search(r"page '([^']+)'", warning)
        page_id = page_match.group(1) if page_match else ""
        if (
            page_id in original_task_pages
            and (
                "dropping element" in warning
                or "removing orphan page" in warning
                or "self-loops" in warning
            )
        ):
            issues.append(warning)
        edge_match = re.search(
            r"page '([^']+)'.*targets missing page '([^']+)'",
            warning,
        )
        if edge_match and edge_match.groups() in original_task_edges:
            issues.append(warning)
    repaired_pages = set((cfg.raw.get("pages") or {}).keys())
    missing_task_pages = sorted(original_task_pages - repaired_pages)
    if missing_task_pages:
        issues.append(
            "loader removed task-path page(s): "
            + ", ".join(missing_task_pages[:8])
        )
    if not issues:
        return None
    return (
        "Stage B config repair would damage required task paths before "
        "rendering. Fix emitted elements so every skeleton task path remains "
        "live after loader validation; do not reduce task_count or change "
        "task ids.\n"
        + "\n".join(f"- {issue}" for issue in issues[:12])
    )


def _stage_b_action_semantics_feedback(
    merged: dict[str, Any],
) -> str | None:
    pages = merged.get("pages") or {}
    if not isinstance(pages, dict):
        return "No pages were emitted."
    issues: list[str] = []
    edge_action_by_pair = _edge_action_map(merged)
    task_edges = _task_edge_set_from_raw(merged)
    task_desc_by_edge = _task_descriptions_by_edge(merged)

    def _norm_title(value: Any) -> str:
        return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()

    def _element_text(el: dict[str, Any]) -> str:
        return " ".join(
            str(el.get(k) or "")
            for k in ("id", "label", "type", "match")
        )

    def _page_text(pid: str, page: dict[str, Any]) -> str:
        return " ".join([
            pid,
            str(page.get("name") or ""),
            str(page.get("role") or ""),
            *[
                _element_text(el)
                for el in (page.get("elements") or [])
                if isinstance(el, dict)
            ],
        ]).lower()

    def _same_screen_state_ok(src_page: dict[str, Any], dst_page: dict[str, Any]) -> bool:
        src_id = _norm_title(
            src_page.get("semantic_id")
            or src_page.get("id")
            or src_page.get("name")
        )
        dst_id = _norm_title(
            dst_page.get("semantic_id")
            or dst_page.get("id")
            or dst_page.get("name")
        )
        src_name = _norm_title(src_page.get("name"))
        dst_name = _norm_title(dst_page.get("name"))
        dst_role = str(dst_page.get("role") or "").lower()
        if src_id and dst_id and (dst_id == src_id or dst_id.startswith(src_id + " ")):
            return True
        if src_name and dst_name and src_name == dst_name:
            return True
        return (
            "same-screen" in dst_role
            or "same screen" in dst_role
            or "preserve the previous page title" in dst_role
        )

    for pid, page in pages.items():
        if not isinstance(pid, str) or not isinstance(page, dict):
            continue
        elements = page.get("elements") or []
        if not isinstance(elements, list):
            continue
        for el in elements:
            if not isinstance(el, dict):
                continue
            raw_label = _element_text(el)
            if re.search(
                r"\b(workflow stage|state thread|ledger|visible evidence|"
                r"terminal proof|reference information|workspace note|"
                r"supporting detail|selector context|picker context)\b",
                raw_label,
                re.I,
            ):
                issues.append(
                    f"{pid}:{el.get('id') or el.get('label')} exposes "
                    "planner/verifier wording as app UI. Replace it with "
                    "domain-native app content or make the stage role "
                    "more concrete."
                )
            et = str(el.get("type") or "tap").lower()
            if et not in _INPUT_TYPES:
                continue
            tgt = el.get("target")
            if not isinstance(tgt, str) or not tgt:
                continue
            action = edge_action_by_pair.get((pid, tgt))
            if action not in {"input", "type", "text_input"}:
                issues.append(
                    f"{pid}->{tgt} has input element '{el.get('id')}' but "
                    f"the skeleton edge action is {action!r}. Inputs are only "
                    "allowed on input/type/text_input edges; use the declared "
                    "edge action or make the row display evidence."
                )
                continue
            match = str(el.get("match") or "").strip()
            if match.lower() in {"", "sample", "target item", "confirmed value"}:
                issues.append(
                    f"{pid}->{tgt} input '{el.get('id')}' is missing a "
                    "concrete match value. The typed value must be explicit "
                    "in the task description/state ledger and visible "
                    "downstream."
                )
            label_text = " ".join(
                str(x or "")
                for x in (
                    el.get("id"), el.get("label"),
                    page.get("name"), page.get("role"),
                )
            ).lower()
            if any(tok in label_text for tok in ("search", "filter", "find")):
                fb = str(el.get("fallback_target") or "").strip()
                # A `*_no_results` fallback is DECLARATION-COMPILED after the
                # merge (`_materialize_missing_targets_raw` builds it as a real
                # no-results screen), so it legitimately does not exist in the
                # skeleton yet — do not reject it here (that regressed Stage B
                # into a wasted retry/attempt-1 failure on every search input).
                if fb and fb not in pages and not fb.endswith("_no_results"):
                    issues.append(
                        f"{pid}->{tgt} search/filter input '{el.get('id')}' "
                        f"has fallback_target {fb!r}, but that page does "
                        "not exist in the skeleton."
                    )
            # Non-search typed-value inputs are valid whenever the skeleton
            # edge action is input, even if no current task path uses that
            # support edge. The loader preserves graph-sanctioned input edges.

    for edge in merged.get("edges") or []:
        if not isinstance(edge, dict):
            continue
        src = edge.get("from")
        dst = edge.get("to")
        action = str(edge.get("action") or "").lower()
        if not isinstance(src, str) or not isinstance(dst, str) or not action:
            continue
        if action in {"press_back", "press_home", "press_enter", "system"}:
            continue
        src_page = pages.get(src) if isinstance(pages.get(src), dict) else {}
        dst_page = pages.get(dst) if isinstance(pages.get(dst), dict) else {}
        if action in {"dropdown", "toggle", "checkbox"} and not _same_screen_state_ok(src_page, dst_page):
            issues.append(
                f"{src}->{dst} is a {action} state-change edge, but the "
                f"target page title/context changes from "
                f"{src_page.get('name')!r} to {dst_page.get('name')!r}. "
                "State-changing controls must target an in-place updated "
                "state of the same screen; use a separate CTA tap for "
                "review/detail/profile/navigation."
            )
        elements = (pages.get(src) or {}).get("elements") or []
        matching = [
            el for el in elements
            if isinstance(el, dict) and el.get("target") == dst
        ]
        if not matching:
            if (src, dst) in task_edges:
                issues.append(
                    f"{src}->{dst} is on a task path but Stage B emitted "
                    "no visible control targeting that next state. Add the "
                    "real field/button/list row/control on the source page; "
                    "do not rely on synthetic Continue controls."
                )
            continue
        types = {str(el.get("type") or "tap").lower() for el in matching}
        if action in {"input", "type", "text_input"}:
            input_candidates = [
                el for el in matching
                if str(el.get("type") or "").lower() in _INPUT_TYPES
            ]
            if not input_candidates:
                labels = ", ".join(
                    str(el.get("label") or el.get("id") or "?")
                    for el in matching[:3]
                )
                issues.append(
                    f"{src}->{dst} is an input edge but Stage B emitted "
                    f"{sorted(types)} ({labels}); replace the edge-covering "
                    "element with a real text/amount/search field, not a row "
                    "or card."
                )
                continue
            for el in input_candidates:
                match = str(el.get("match") or "").strip()
                if match.lower() in {"", "sample", "target item", "confirmed value"}:
                    issues.append(
                        f"{src}->{dst} input '{el.get('id')}' has generic "
                        f"match {match!r}; use the concrete task value/entity "
                        "that appears downstream."
                    )
                normalized_match = _normalize_typed_value_for_instruction(match)
                for tid, desc in task_desc_by_edge.get((src, dst), []):
                    normalized_desc = _normalize_typed_value_for_instruction(desc)
                    if normalized_match and normalized_match not in normalized_desc:
                        issues.append(
                            f"{src}->{dst} input '{el.get('id')}' types "
                            f"{match!r} for task {tid!r}, but that exact "
                            "typed value is not present in the task "
                            "description. Android-style tasks must tell "
                            "the agent every free-text value to type; use "
                            "a match value copied verbatim from the task "
                            "description or redesign the edge as a "
                            "dropdown/tap selection."
                        )
        elif action in {"tap", "dropdown", "scroll_find", "toggle", "checkbox", "swipe", "long_press"}:
            if not any(str(el.get("type") or "tap").lower() == action for el in matching):
                issues.append(
                    f"{src}->{dst} requires action {action!r} but emitted "
                    f"{sorted(types)}; materialize the control as the same "
                    "real action type instead of changing task semantics."
                )
            if action == "scroll_find":
                for el in matching:
                    match = str(el.get("match") or "").strip()
                    if not match:
                        issues.append(
                            f"{src}->{dst} scroll_find control "
                            f"'{el.get('id') or el.get('label')}' has no "
                            "`match` value. A scroll_find edge must declare "
                            "the concrete list item to find; the renderer "
                            "must materialize that item row/card, not a "
                            "generic scroll helper."
                        )
        if len(matching) > 1:
            controls = [
                f"{el.get('id')}:{str(el.get('type') or 'tap').lower()}"
                for el in matching[:5]
            ]
            issues.append(
                f"{src}->{dst} has multiple edge-covering controls "
                f"{controls}. A skeleton edge is one user action and must "
                "be materialized by exactly one source control. Keep the "
                "real task control and make all other same-destination "
                "rows inert display evidence or target a different "
                "sanctioned edge."
            )
    if not issues:
        return None
    return (
        "Stage B action semantics do not match the skeleton. Fix by "
        "rendering real controls with the declared action type; do not "
        "turn list rows/cards into inputs and do not use generic typed "
        "values.\n"
        + "\n".join(f"- {issue}" for issue in issues[:12])
    )


def plan_app_config_two_stage_from_dict(
    seed: dict[str, Any],
    skeleton_template: str | Path,
    elements_template: str | Path,
    out_path: str | Path,
    model: str = "gemini-3-flash-preview",
    *,
    llm_seed: int | None = None,
    temperature: float = 0.0,
    skeleton_max_retries: int = 6,
) -> Path:
    """Run the 2-stage planner: skeleton-only Stage A → element-fill Stage B
    → merge. Returns the path to the final merged app_config YAML."""
    from .skeleton import (
        build_skeleton_prompt,
        build_task_blueprint_prompt,
        call_skeleton_once,
        call_task_blueprints_once,
        skeleton_repair_loop,
        task_blueprint_repair_loop,
    )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    diff = Difficulty.from_dict(seed.get("difficulty"))
    llm = make_client(model, seed=llm_seed, temperature=temperature)

    # Stage A0 — task blueprint only. This keeps exact action-cost arithmetic
    # out of the large page-graph generation step.
    blueprint_prompt = build_task_blueprint_prompt(seed)
    blueprint_path = out_path.with_name(out_path.stem + ".blueprints.yaml")
    blueprints = call_task_blueprints_once(
        llm, blueprint_prompt, blueprint_path, model,
    )
    blueprints = task_blueprint_repair_loop(
        blueprints,
        llm,
        blueprint_prompt,
        blueprint_path,
        model,
        difficulty=seed.get("difficulty"),
        seed=seed,
        max_retries=3,
    )
    seed = dict(seed)
    seed["task_blueprints"] = blueprints

    # Stage A — skeleton only
    skel_prompt = build_skeleton_prompt(skeleton_template, seed)
    skel_path = out_path.with_name(out_path.stem + ".skeleton.yaml")
    skeleton = call_skeleton_once(llm, skel_prompt, skel_path, model)
    skeleton, skel_report = skeleton_repair_loop(
        skeleton,
        llm,
        skel_prompt,
        skel_path,
        model,
        difficulty=seed.get("difficulty"),
        task_blueprints=blueprints,
        max_retries=skeleton_max_retries,
    )
    if not skel_report.passed:
        input_semantic_issues = [
            str(iss) for iss in skel_report.issues
            if getattr(iss, "code", "") == "task-input-semantics"
        ]
        if input_semantic_issues:
            print(
                "[two-stage] Stage A input semantics failed; regenerating "
                "task blueprints for the same seed"
            )
            prev = yaml.safe_dump(
                {"tasks": blueprints},
                sort_keys=False,
                allow_unicode=True,
            )
            retry_prompt = "\n".join([
                blueprint_prompt,
                "",
                "## RETRY — graph materialization exposed invalid action semantics",
                "The previous blueprint forced `input` actions onto hops "
                "that became row/card/selector navigation in the actual "
                "app skeleton. Redesign the task blueprints for the SAME "
                "seed so every `input` action is a real typed/search/form "
                "field value, and row/card/tab/selector navigation uses "
                "`tap`, `scroll_find`, or `dropdown` as appropriate.",
                *[f"  · {issue}" for issue in input_semantic_issues[:12]],
                "",
                "Previous blueprints:",
                "```yaml",
                prev,
                "```",
            ])
            blueprints = call_task_blueprints_once(
                llm, retry_prompt, blueprint_path, model,
            )
            blueprints = task_blueprint_repair_loop(
                blueprints,
                llm,
                blueprint_prompt,
                blueprint_path,
                model,
                difficulty=seed.get("difficulty"),
                seed=seed,
                max_retries=3,
            )
            seed["task_blueprints"] = blueprints
            skel_prompt = build_skeleton_prompt(skeleton_template, seed)
            skeleton = call_skeleton_once(llm, skel_prompt, skel_path, model)
            skeleton, skel_report = skeleton_repair_loop(
                skeleton,
                llm,
                skel_prompt,
                skel_path,
                model,
                difficulty=seed.get("difficulty"),
                task_blueprints=blueprints,
                max_retries=skeleton_max_retries,
            )
        if skel_report.passed:
            print("[two-stage] Stage A passed after same-seed blueprint repair")
        else:
            print(
                f"[two-stage] Stage A finished with {len(skel_report.issues)} "
                f"residual issue(s); rejecting skeleton"
            )
            for iss in skel_report.issues[:8]:
                print(f"  · {iss}")
            raise ValueError(
                "two-stage skeleton failed structural validation: "
                + "; ".join(str(iss) for iss in skel_report.issues[:5])
            )

    # Stage B — element fill on the (repaired) skeleton. Run a small
    # pre-render repair loop for action semantics and visible density so the
    # LLM, not a code-side filler, decides which real controls/evidence
    # belong on each page.
    elem_raw_path = out_path.with_name(out_path.stem + ".elements.raw.txt")
    feedback: str | None = None
    merged: dict[str, Any] | None = None
    max_stage_b_attempts = 3
    _prev_fb_sig: frozenset[str] | None = None
    _stuck_rounds = 0
    _prev_density: float | None = None
    _density_stall = 0
    # Incremental Stage B: keep the last full element-fill and, on a retry, only
    # re-generate the pages the feedback flagged (merging them back in) instead
    # of regenerating every page's elements — a few flagged pages re-fill in
    # seconds vs ~1.5 min for the whole app.
    accumulated_elements: dict[str, Any] | None = None
    for attempt in range(max_stage_b_attempts):
        raw_path = (
            elem_raw_path
            if attempt == 0 else
            out_path.with_name(
                out_path.stem + f".elements.retry{attempt}.raw.txt"
            )
        )
        try:
            # On retries (attempt>0, feedback present) SAMPLE instead of the
            # greedy temp-0 decode, so the element-fill can escape a repeated
            # deterministic failure (same density/semantics miss every time).
            _eb_prev = llm.temperature
            if attempt > 0:
                llm.temperature = max(_eb_prev or 0.0, 0.7)
            # Incremental retry: re-fill only the pages the feedback flagged,
            # keeping the rest of the last full fill. Fall back to a full re-emit
            # on the first attempt or when the feedback names no specific page
            # (e.g. a YAML-parse repair) or no prior fill exists yet.
            only_pages: set[str] | None = None
            if (
                attempt > 0
                and feedback
                and accumulated_elements is not None
                and not feedback.startswith(
                    "The previous Stage B response was not parseable YAML"
                )
            ):
                flagged = _failing_page_ids_from_feedback(feedback, skeleton)
                if flagged:
                    only_pages = flagged
            try:
                elements = _call_elements_once(
                    llm,
                    elements_template,
                    skeleton,
                    diff.avg_elements_per_page,
                    raw_path,
                    feedback=feedback,
                    only_pages=only_pages,
                )
            finally:
                llm.temperature = _eb_prev
        except ValueError as e:
            if attempt >= max_stage_b_attempts - 1:
                raise
            print(
                f"[two-stage][warn] Stage B YAML issue "
                f"(attempt {attempt + 1}/{max_stage_b_attempts}): {str(e).splitlines()[0]}"
            )
            raw_excerpt = ""
            try:
                raw_excerpt = raw_path.read_text(encoding="utf-8")[:2000]
            except OSError:
                raw_excerpt = ""
            feedback = (
                "The previous Stage B response was not parseable YAML. "
                "Repair the same skeleton by returning one complete YAML "
                "mapping only, with valid indentation and quoted multiline "
                "text where needed. Do not change page ids, edge targets, "
                "or task semantics.\n"
                f"Parser error: {str(e).splitlines()[0]}\n"
            )
            if raw_excerpt:
                feedback += (
                    "Invalid response excerpt for context:\n"
                    "```yaml\n"
                    + raw_excerpt
                    + "\n```\n"
                )
            continue
        # Splice an incremental partial re-fill back into the accumulated full
        # element set; on a full call, the result becomes the new baseline.
        if only_pages and accumulated_elements is not None:
            acc_pages = accumulated_elements.get("pages")
            if not isinstance(acc_pages, dict):
                acc_pages = {}
                accumulated_elements["pages"] = acc_pages
            for _pid, _pdata in (elements.get("pages") or {}).items():
                acc_pages[_pid] = _pdata
            elements = accumulated_elements
            print(
                f"[two-stage] Stage B incremental re-fill merged "
                f"{len(only_pages)} page(s): {sorted(only_pages)[:8]}"
            )
        else:
            accumulated_elements = elements
        merged = merge_skeleton_and_elements(skeleton, elements, diff)
        # Structural feedback (semantics/loader) is FATAL — those break the graph.
        # Density feedback is RECOVERABLE — the pipeline's deterministic
        # post-render density pass (`_repair_static_visible_density` /
        # `_trim_static_visible_density`) hits the target bin in BOTH directions
        # at render time, so a pre-render density shortfall must not fail the run
        # (that regressed generation when the old fake-filler pad was removed).
        fatal_parts = [
            part for part in (
                _stage_b_action_semantics_feedback(merged),
                _stage_b_loader_feedback(merged, diff),
            )
            if part
        ]
        # Density is recoverable by the deterministic post-render pass, but that
        # pass only adds GENERIC "<page> context" rows — lower quality than the
        # LLM's own contextual evidence rows. So do NOT blindly cap density
        # retries (that would dump quality onto the generic fallback). Instead
        # keep letting the LLM add density WHILE it is making progress (the
        # declared average is rising toward the target), and stop chasing it
        # only when it STALLS — same average two attempts running — which is
        # pure wasted retry. This preserves quality where the model improves and
        # cuts only the dead retries. Fatal issues always use the full budget.
        density_part = _stage_b_visible_density_feedback(merged, diff)
        include_density = bool(density_part)
        if density_part:
            m = re.search(r"declared average ([\d.]+)", density_part)
            density_now = float(m.group(1)) if m else None
            if density_now is not None:
                if _prev_density is not None and density_now <= _prev_density + 0.01:
                    _density_stall += 1
                else:
                    _density_stall = 0
                _prev_density = density_now
                if _density_stall >= 2:
                    include_density = False  # stalled → leave to post-render pass
        feedback_parts = list(fatal_parts)
        if include_density and density_part:
            feedback_parts.append(density_part)
        feedback = "\n\n".join(feedback_parts) if feedback_parts else None
        if not feedback:
            if attempt:
                print(f"[two-stage] Stage B repair passed (attempt {attempt + 1})")
            break
        # A4: stop early when Stage B is not improving — if the LLM returns the
        # SAME set of issues across consecutive attempts, more re-prompts won't
        # help. Bail out instead of burning the full retry budget; the outer
        # category loop can retry from a fresh skeleton faster than spinning
        # here. Only triggers on genuine no-progress (identical issue set).
        fb_sig = frozenset(p.splitlines()[0] for p in feedback_parts if p)
        if fb_sig == _prev_fb_sig:
            _stuck_rounds += 1
        else:
            _stuck_rounds = 0
            _prev_fb_sig = fb_sig
        detail_lines = [
            line for line in feedback.splitlines()[1:5]
            if line.strip()
        ]
        print(
            f"[two-stage][warn] Stage B issue "
            f"(attempt {attempt + 1}/{max_stage_b_attempts}): {feedback.splitlines()[0]}"
        )
        for line in detail_lines:
            print(f"  {line}")
        if _stuck_rounds >= 2:
            print(
                f"[two-stage][warn] Stage B no progress for "
                f"{_stuck_rounds + 1} consecutive attempts (identical issues); "
                f"stopping early at {attempt + 1}/{max_stage_b_attempts} "
                f"to avoid wasted retries"
            )
            break
    if merged is None:
        raise ValueError("Stage B failed to produce merged config")
    # Only STRUCTURAL issues are fatal. A residual visible-density shortfall is
    # handed to the deterministic post-render density pass (which enforces the
    # exact bin without inventing fake-content rows), so it must not abort here.
    fatal = [
        part for part in (
            _stage_b_action_semantics_feedback(merged),
            _stage_b_loader_feedback(merged, diff),
        )
        if part
    ]
    if fatal:
        # Guaranteed generation: do NOT discard the whole env when Stage B
        # cannot fully satisfy the semantic validators after the retry budget.
        # `merge_skeleton_and_elements` already hydrated every skeleton edge with
        # a deterministic control, so the graph is renderable and the task is
        # reachable; the residual mismatches are quality issues left to the
        # post-render deterministic passes. Proceeding (vs raising → new seed →
        # repeat) is what lets hard long-path envs generate reliably.
        print(
            "[two-stage][warn] Stage B residual semantics after "
            f"{max_stage_b_attempts} attempts; proceeding with the hydrated "
            "element fill instead of discarding the env: "
            + "; ".join(f.splitlines()[0] for f in fatal)
        )
    if feedback:
        print(
            "[two-stage][warn] residual visible-density shortfall after "
            f"{max_stage_b_attempts} attempt(s) — left to the deterministic "
            "post-render density pass (no fake filler in the planner)"
        )
    # D3.3 (DISABLED pending path-representation fix): collapsing a same-screen
    # sibling makes a task path hop from a page to ITSELF ([..,src,src,..]),
    # which the task-circular validator (len(set(path)) != len(path)) rejects,
    # and which downstream preflight/audit are not yet taught to accept as a
    # state-change self-hop. The transformation + pipeline/env/config_loader
    # plumbing are all built and unit-verified; re-enable this call only after
    # the path/action-count model represents a self-state action (1 action, 0
    # page hops) without tripping the no-revisit check. Keeping it OFF so the
    # collapse cannot hurt generation reliability.
    # for a in _collapse_same_screen_states(merged):
    #     print(f"[two-stage][post] {a}")
    # Structural input fixes the single-stage path also runs, but which the
    # two-stage merge skipped: ensure every input carries a concrete `match`
    # for its overlay, and GUARANTEE the search two-branch — when a search
    # input has a matching-results target but no fallback, mint a real
    # "no results / closest matches" page and route the wrong-query branch to
    # it (so typing a different value lands on a real empty-state screen
    # instead of dead-ending on the single results page). Run the missing-
    # target materializer afterwards so any freshly referenced page is closed.
    _form_fixes = _ensure_form_submit_siblings_raw(merged)
    if _form_fixes:
        print(f"[two-stage][post] input/search-branch fixes: {_form_fixes}")
    _materialize_missing_targets_raw(merged)
    # Inject the app's DECLARED persistent bottom-nav slots as real tap
    # elements on every non-modal page — AFTER content validation passed, so
    # persistent chrome does not count against the content-density budget.
    # Without this the renderer paints the declared tab bar but the tabs carry
    # no matching `Elements:` entry, so _build_transitions drops them, leaving
    # a rendered-but-dead tab bar on every screen (D2). The tabs target
    # top-level hubs (always reachable), so no orphan/density side effects.
    for a in _inject_persistent_chrome(merged):
        print(f"[two-stage][post] {a}")
    out_path.write_text(
        yaml.safe_dump(merged, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    cfg = load_config(out_path)
    print(
        f"[two-stage] wrote {out_path} "
        f"(pages={len(cfg.pages)}, tasks={len(cfg.tasks)}, "
        f"max_task_path={diff.max_task_path}, "
        f"avg_elements_per_page={diff.avg_elements_per_page})"
    )
    return out_path
