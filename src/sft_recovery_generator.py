"""Build verified off-path recovery SFT rows for mobile GUI policies.

The ordinary AppGen SFT harvesters only visit gold-path states.  This module
adds a deliberately small set of *executed* recovery states without inventing
labels from graph topology alone:

* a distractor that changes simulator state is labelled Back only when an
  actual Back step restores the complete pre-distractor state fingerprint;
* a distractor that is an executed no-op is labelled with the original gold
  action (replan), never Back; and
* stateful detours that Back cannot undo are discarded.

Qwen2.5 rows reuse the existing absolute-pixel ``mobile_use`` contract, while
Qwen3 rows reuse the existing 0--1000 normalized contract.  The CLI requires
an explicit held-out root and excludes matching paths, environment hashes,
and task signatures before adding any row.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from PIL import Image

from .environment import AppGenEnv, format_system_action
from .history_format import element_label
from .sft_data_generator import _find_all_transitions, _to_instruction
from . import sft_data_generator_qwen3 as q3


SUPPORTED_FAMILIES = ("qwen25", "qwen3")
_TAP_LIKE = {"", "tap", "toggle", "checkbox", "dropdown", "scroll_find"}
_GROUNDING_CLICK_LIKE = {"tap", "toggle", "checkbox"}
_GROUNDING_FOCUSABLE_INPUT = {"type", "input"}
LOW_DOSE_GROUNDING_PER_ENV = 8
HIGH_DOSE_GROUNDING_PER_ENV = 16
LOW_DOSE_MIN_PAGES_PER_ENV = 2
HIGH_DOSE_MIN_PAGES_PER_ENV = 4
_GROUNDING_PROMPTS = (
    "Tap the {label} control.",
    "Locate and select {label}.",
    "Find {label} on the screen and tap it.",
    "Tap the element labeled {label}.",
)
SCHEMA_VERSION = "appgen-sft-nav-ground-recovery-v2"
CANONICAL_Q25_SHA256 = "6d60ffaf0e4593fa64b5a89082229f27cc793e16a6121bf3ae616ef7eab7c878"
CANONICAL_Q3_SHA256 = "0f6817d5c522d629437389aeec02d4d4f1fa88e7b10dd9770ad9d9569557f8bf"
CANONICAL_SEMANTIC_SHA256 = "8300502ceff33cd989f79a248ceaaf36c05572d7d2e78ee26dbb9ef2d90b95ad"


def _pick_gold_transition(edges: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """Deterministic light-weight edge choice for the CPU dataset builder.

    The full rendering pipeline's selector imports Playwright.  Recovery
    generation only needs one already-verified edge between consecutive gold
    path pages, so prefer a visible, non-density-fill edge without pulling the
    renderer into a CPU prep job.
    """
    if not edges:
        return None
    return max(
        edges,
        key=lambda edge: (
            bool(edge.get("in_initial_viewport", True)),
            not bool(edge.get("density_fill", False)),
            bool(edge.get("action_coord")),
            str(edge.get("target_element") or ""),
        ),
    )


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _ui_hash(ui_path: Path) -> str:
    return hashlib.sha256(_canonical_json(json.loads(ui_path.read_text()))).hexdigest()


def _task_key(ui: dict[str, Any], task: dict[str, Any]) -> str:
    app = ui.get("app") or {}
    payload = {
        "application_id": app.get("application_id") or app.get("id") or "",
        "task_id": task.get("id") or "",
        "description": task.get("description") or "",
        "path": task.get("path") or [],
        "initial_state": task.get("initial_state") or {},
        "target_state": task.get("target_state") or {},
    }
    return hashlib.sha256(_canonical_json(payload)).hexdigest()


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _iter_ui_paths(roots: Iterable[Path]) -> Iterable[Path]:
    seen: set[Path] = set()
    for raw_root in roots:
        root = raw_root.resolve()
        if not root.exists():
            raise FileNotFoundError(f"environment root does not exist: {root}")
        candidates = [root] if root.name == "ui_structure.json" else root.rglob("ui_structure.json")
        for ui_path in sorted(candidates):
            ui_path = ui_path.resolve()
            if ".staging" in ui_path.parts or ui_path in seen:
                continue
            seen.add(ui_path)
            yield ui_path


@dataclass(frozen=True)
class HeldoutGuard:
    roots: tuple[Path, ...]
    ui_hashes: frozenset[str]
    task_keys: frozenset[str]

    @classmethod
    def build(cls, roots: Sequence[Path]) -> "HeldoutGuard":
        if not roots:
            raise ValueError("at least one held-out root is required")
        resolved = tuple(root.resolve() for root in roots)
        ui_hashes: set[str] = set()
        task_keys: set[str] = set()
        for ui_path in _iter_ui_paths(resolved):
            ui = json.loads(ui_path.read_text(encoding="utf-8"))
            ui_hashes.add(_ui_hash(ui_path))
            task_keys.update(_task_key(ui, task) for task in ui.get("tasks") or [])
        if not ui_hashes:
            raise ValueError("held-out roots contain no ui_structure.json files")
        return cls(resolved, frozenset(ui_hashes), frozenset(task_keys))

    def rejects_env(self, ui_path: Path, ui: dict[str, Any]) -> bool:
        resolved = ui_path.resolve()
        return any(_is_relative_to(resolved, root) for root in self.roots) or (
            hashlib.sha256(_canonical_json(ui)).hexdigest() in self.ui_hashes
        )

    def rejects_task(self, ui: dict[str, Any], task: dict[str, Any]) -> bool:
        return _task_key(ui, task) in self.task_keys

    def assert_base_rows_safe(self, rows: Sequence[dict[str, Any]]) -> None:
        for idx, row in enumerate(rows):
            raw = str(row.get("env_dir") or "").strip()
            if not raw:
                continue
            path = Path(raw).expanduser()
            try:
                resolved = path.resolve()
            except OSError:
                continue
            if any(_is_relative_to(resolved, root) for root in self.roots):
                raise ValueError(f"base dataset row {idx} points into held-out root: {raw}")


def _transition_targets(transition: dict[str, Any]) -> set[str]:
    branches = transition.get("branches")
    if isinstance(branches, list) and branches:
        return {
            str(branch.get("target_page"))
            for branch in branches
            if isinstance(branch, dict) and branch.get("target_page")
        }
    target = transition.get("target_page")
    return {str(target)} if target else set()


def _coord(transition: dict[str, Any]) -> tuple[int, int] | None:
    value = transition.get("action_coord")
    if not (isinstance(value, list) and len(value) >= 2):
        bbox = transition.get("icon_bbox")
        if isinstance(bbox, list) and len(bbox) == 4:
            value = [(int(bbox[0]) + int(bbox[2])) // 2,
                     (int(bbox[1]) + int(bbox[3])) // 2]
    if not (isinstance(value, (list, tuple)) and len(value) >= 2):
        return None
    return int(value[0]), int(value[1])


def _format_transition(
    transition: dict[str, Any], family: str, width: int, height: int
) -> str | None:
    xy = _coord(transition)
    if xy is None:
        return None
    verb = str(transition.get("action") or "tap").lower()
    if verb in _TAP_LIKE:
        if family == "qwen25":
            return q3._tool_call("click", coordinate=[xy[0], xy[1]])
        return q3._fmt_tap(*xy, width, height)
    if verb == "long_press":
        if family == "qwen25":
            return q3._tool_call("long_press", coordinate=[xy[0], xy[1]], time=1)
        return q3._fmt_long_press(*xy, width, height)
    # Qwen2.5's historical direction-only swipe cannot be round-tripped by
    # AppGenEnv's coordinate-pair parser.  Input flows also need focus/text
    # state, so neither is admitted by this focused recovery builder.
    return None


def _verification_transition_steps(
    transition: dict[str, Any], family: str, width: int, height: int,
    *, app_name: str,
) -> list[tuple[str, str]] | None:
    """Format a gold edge for simulator replay, never for recovery labels.

    Recovery supervision remains deliberately limited to click/long-press
    actions.  Gold-path replay has a different job: it must faithfully reach
    an eligible in-app state even when a task starts in the launcher or uses a
    form.  Consequently this helper admits swipe/open-app/form prefixes, but
    callers may only append its actions to the internal replay transcript.
    """
    verb = str(transition.get("action") or "tap").lower()
    label = element_label(transition)
    if verb == "open_app":
        target_app = str(
            transition.get("target_element_label")
            or transition.get("app_name")
            or app_name
            or "the app"
        ).strip()
        return [(q3._fmt_open_app(target_app), f"open {target_app}")]

    xy = _coord(transition)
    if verb == "swipe":
        if xy is None:
            return None
        sx, sy = xy
        direction = str(transition.get("swipe_direction") or "up").lower()
        offset_x = round(width * 0.3)
        offset_y = round(height * 0.3)
        if direction == "right":
            ex, ey = min(width, sx + offset_x), sy
        elif direction == "up":
            ex, ey = sx, max(0, sy - offset_y)
        elif direction == "down":
            ex, ey = sx, min(height, sy + offset_y)
        else:
            direction = "left"
            ex, ey = max(0, sx - offset_x), sy
        action = (
            q3._tool_call(
                "swipe", coordinate=[sx, sy], coordinate2=[ex, ey]
            )
            if family == "qwen25"
            else q3._fmt_swipe(sx, sy, ex, ey, width, height)
        )
        return [(action, f"swipe {direction}")]

    if verb in {"type", "input"}:
        if xy is None:
            return None
        content = str(transition.get("match_content") or "input")
        focus = (
            q3._tool_call("click", coordinate=[xy[0], xy[1]])
            if family == "qwen25"
            else q3._fmt_tap(*xy, width, height)
        )
        return [
            (focus, f"tap {label}"),
            (q3._fmt_type(content), f"type '{content}'"),
            (q3._fmt_key("return"), "press enter"),
        ]

    if verb in {"press_enter", "enter"}:
        return [(q3._fmt_key("return"), "press enter")]

    supervised = _format_transition(transition, family, width, height)
    if supervised is None:
        return None
    phrase = f"long press {label}" if verb == "long_press" else f"tap {label}"
    return [(supervised, phrase)]


def _back_action(family: str) -> str:
    return q3._fmt_key("back")


def _verification_back_action() -> str:
    """Canonical parser-compatible Back used only for simulator verification."""
    return format_system_action("recover from the detour", "press_back")


def _coord_space(family: str) -> str:
    return "absolute" if family == "qwen25" else "normalized"


def _image_dims(path: str, fallback: tuple[int, int]) -> tuple[int, int]:
    try:
        with Image.open(path) as image:
            return image.size
    except (OSError, ValueError):
        return fallback


_SEMANTIC_FIELDS = (
    "source", "env_dir", "task_id", "current_page", "start_page",
    "target_page", "step", "path_length", "target_label", "action_type",
)


def semantic_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(row.get(field, "") for field in _SEMANTIC_FIELDS)


def semantic_key_sha256(rows: Sequence[dict[str, Any]]) -> str:
    lines = [
        json.dumps(list(semantic_key(row)), ensure_ascii=False, separators=(",", ":"))
        for row in rows
    ]
    payload = "\n".join(sorted(lines)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


_RECOVERY_PROVENANCE_FIELDS = (
    "recovery_event_id", "recovery_kind", "env_dir", "task_id",
    "current_page", "start_page", "target_page", "step", "path_length",
    "distractor_element",
)


def recovery_provenance_key(row: dict[str, Any]) -> tuple[Any, ...]:
    """Family-independent identity of one independently verified recovery row."""
    targets = tuple(sorted(str(value) for value in row.get("distractor_targets") or []))
    return (*(
        row.get(field, "") for field in _RECOVERY_PROVENANCE_FIELDS
    ), targets)


def _reconcile_verified_recovery(
    qwen25_rows: Sequence[dict[str, Any]],
    qwen3_rows: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Keep only the deterministic multiset intersection of verified rows.

    A row observed in only one family is removed, never translated or copied to
    the other family.  Provenance identity deliberately excludes model-specific
    message/coordinate formatting; the semantic multiset is checked after the
    intersection so a genuinely shared row with different supervision still
    fails closed.
    """
    families = {"qwen25": list(qwen25_rows), "qwen3": list(qwen3_rows)}
    buckets: dict[str, dict[tuple[Any, ...], list[dict[str, Any]]]] = {}
    for family, rows in families.items():
        family_buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        for row in rows:
            if row.get("recovery_verified") is not True:
                raise ValueError(f"{family}: unverified recovery row cannot be reconciled")
            event_id = str(row.get("recovery_event_id") or "")
            kind = str(row.get("recovery_kind") or "")
            if not event_id or kind not in {"back", "post_back_continue", "replan_noop"}:
                raise ValueError(f"{family}: invalid recovery provenance before reconciliation")
            family_buckets.setdefault(recovery_provenance_key(row), []).append(row)
        for rows_for_key in family_buckets.values():
            rows_for_key.sort(key=lambda row: _canonical_json(row))
        buckets[family] = family_buckets

    event_rows: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for family, rows in families.items():
        for row in rows:
            event_id = str(row.get("recovery_event_id") or "")
            event_rows.setdefault(event_id, {}).setdefault(family, []).append(row)
    for event_id, by_family in event_rows.items():
        if set(by_family) != {"qwen25", "qwen3"}:
            continue
        q25_event_provenance = Counter(
            recovery_provenance_key(row) for row in by_family["qwen25"]
        )
        q3_event_provenance = Counter(
            recovery_provenance_key(row) for row in by_family["qwen3"]
        )
        if q25_event_provenance != q3_event_provenance:
            raise ValueError(
                "shared recovery event has different provenance and cannot be "
                f"partially dropped: {event_id}"
            )
        if Counter(semantic_key(row) for row in by_family["qwen25"]) != Counter(
            semantic_key(row) for row in by_family["qwen3"]
        ):
            raise ValueError(
                "Qwen2.5/Qwen3 shared recovery provenance has different semantic "
                f"supervision: {event_id}"
            )

    retained: dict[str, list[dict[str, Any]]] = {"qwen25": [], "qwen3": []}
    removed: dict[str, list[dict[str, Any]]] = {"qwen25": [], "qwen3": []}
    all_keys = sorted(
        set(buckets["qwen25"]) | set(buckets["qwen3"]),
        key=lambda key: _canonical_json(list(key)),
    )
    for key in all_keys:
        q25_group = buckets["qwen25"].get(key, [])
        q3_group = buckets["qwen3"].get(key, [])
        keep = min(len(q25_group), len(q3_group))
        retained["qwen25"].extend(copy.deepcopy(q25_group[:keep]))
        retained["qwen3"].extend(copy.deepcopy(q3_group[:keep]))
        key_digest = hashlib.sha256(_canonical_json(list(key))).hexdigest()
        for family, own_group, other_group in (
            ("qwen25", q25_group, q3_group),
            ("qwen3", q3_group, q25_group),
        ):
            reason = (
                "missing_in_other_family"
                if not other_group else "excess_provenance_multiplicity"
            )
            for row in own_group[keep:]:
                removed[family].append({
                    "provenance_sha256": key_digest,
                    "recovery_event_id": str(row.get("recovery_event_id") or ""),
                    "recovery_kind": str(row.get("recovery_kind") or ""),
                    "reason": reason,
                })

    def canonical_sort(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(
            rows,
            key=lambda row: (
                _canonical_json(list(recovery_provenance_key(row))),
                _canonical_json(list(semantic_key(row))),
                _canonical_json(row),
            ),
        )

    retained = {
        family: canonical_sort(rows) for family, rows in retained.items()
    }
    if not retained["qwen25"] or not retained["qwen3"]:
        raise ValueError("verified recovery provenance intersection is empty")
    q25_keys = Counter(recovery_provenance_key(row) for row in retained["qwen25"])
    q3_keys = Counter(recovery_provenance_key(row) for row in retained["qwen3"])
    if q25_keys != q3_keys:
        raise AssertionError("reconciled recovery provenance multisets differ")

    def assert_event_integrity(family: str, rows: Sequence[dict[str, Any]]) -> None:
        events: dict[str, Counter[str]] = {}
        for row in rows:
            if row.get("recovery_verified") is not True:
                raise ValueError(f"{family}: retained recovery is not verified")
            event_id = str(row.get("recovery_event_id") or "")
            events.setdefault(event_id, Counter())[str(row.get("recovery_kind") or "")] += 1
        allowed = (
            Counter({"replan_noop": 1}),
            Counter({"back": 1, "post_back_continue": 1}),
        )
        for event_id, kinds in events.items():
            if kinds not in allowed:
                raise ValueError(
                    f"{family}: reconciled recovery event is incomplete: "
                    f"{event_id} {dict(kinds)}"
                )

    assert_event_integrity("qwen25", retained["qwen25"])
    assert_event_integrity("qwen3", retained["qwen3"])
    q25_semantics = Counter(semantic_key(row) for row in retained["qwen25"])
    q3_semantics = Counter(semantic_key(row) for row in retained["qwen3"])
    if q25_semantics != q3_semantics:
        raise ValueError(
            "Qwen2.5/Qwen3 shared recovery provenance has different semantic supervision"
        )

    audit_families: dict[str, Any] = {}
    for family in ("qwen25", "qwen3"):
        original = families[family]
        effective = retained[family]
        removed_rows = sorted(
            removed[family],
            key=lambda row: (
                row["provenance_sha256"], row["recovery_kind"], row["reason"]
            ),
        )
        audit_families[family] = {
            "original_rows": len(original),
            "effective_rows": len(effective),
            "removed_rows": len(removed_rows),
            "original_kinds": dict(sorted(Counter(
                str(row.get("recovery_kind") or "") for row in original
            ).items())),
            "effective_kinds": dict(sorted(Counter(
                str(row.get("recovery_kind") or "") for row in effective
            ).items())),
            "removed_kinds": dict(sorted(Counter(
                row["recovery_kind"] for row in removed_rows
            ).items())),
            "removed_reasons": dict(sorted(Counter(
                row["reason"] for row in removed_rows
            ).items())),
            "removed": removed_rows,
        }
    audit = {
        "policy": "verified_family_provenance_multiset_intersection_v1",
        "synthetic_cross_family_rows": 0,
        "effective_rows": len(retained["qwen25"]),
        "effective_events": len({
            str(row.get("recovery_event_id") or "")
            for row in retained["qwen25"]
        }),
        "families": audit_families,
    }
    return retained["qwen25"], retained["qwen3"], audit


def _resolve_anchor_envs(
    base_rows: Sequence[dict[str, Any]], env_roots: Sequence[Path],
    *, expected_envs: int,
) -> list[Path]:
    raw_envs = sorted({
        str(row.get("env_dir") or "").strip()
        for row in base_rows if str(row.get("env_dir") or "").strip()
    })
    if len(raw_envs) != expected_envs:
        raise ValueError(
            f"canonical dataset env count mismatch: {len(raw_envs)} != {expected_envs}"
        )
    candidates = list(_iter_ui_paths(env_roots))
    by_name: dict[str, list[Path]] = {}
    for ui_path in candidates:
        by_name.setdefault(ui_path.parent.name, []).append(ui_path.parent)
    resolved: list[Path] = []
    for raw in raw_envs:
        direct = Path(raw).expanduser()
        if (direct / "ui_structure.json").is_file():
            resolved.append(direct.resolve())
            continue
        matches = by_name.get(direct.name, [])
        if len(matches) != 1:
            raise ValueError(
                f"cannot uniquely resolve canonical env {raw!r}; matches={matches}"
            )
        resolved.append(matches[0].resolve())
    if len(set(resolved)) != expected_envs:
        raise ValueError("canonical env resolution produced duplicates")
    return resolved


def _launcher_page_ids(ui: dict[str, Any]) -> set[str]:
    # ``app.launcher.app_root_page`` is the first *in-app* page.  Treating all
    # launcher metadata values as launcher pages silently removed that page
    # (e.g. VaultWise page1) and collapsed candidate capacity.  Only explicit
    # device-shell identities are excluded here.
    ids = {"phone_home", "app_drawer"}
    for pid, page in (ui.get("pages") or {}).items():
        text = " ".join([
            str(pid),
            str((page or {}).get("semantic_id") or ""),
            str((page or {}).get("page_type") or ""),
        ]).lower()
        if (
            any(token in text for token in ("phone_home", "app_drawer"))
            or str(pid).startswith("ext_app_")
        ):
            ids.add(str(pid))
    return ids


def _meaningful_label(transition: dict[str, Any]) -> str:
    # Grounding supervision must be anchored in a human-facing label.  Falling
    # back to a cleaned implementation id (the normal navigation-history
    # behaviour) can turn opaque ids such as ``btn_42`` into bogus referring
    # expressions, so this path deliberately requires an explicit label.
    label = " ".join(
        str(
            transition.get("target_element_label")
            or transition.get("label")
            or ""
        ).split()
    )
    if (
        len(label) < 2
        or len(label) > 120
        or not any(character.isalnum() for character in label)
        or label.lower() in {"button", "link", "item", "action", "tap"}
    ):
        return ""
    return label


def _explicit_input_element(element: str) -> bool:
    """Require a provenance id that explicitly identifies a focusable field."""
    normalized = element.casefold().replace("-", "_")
    tokens = {token for token in normalized.split("_") if token}
    return bool(tokens & {"field", "input", "textfield", "textinput"})


def _task_reachable_pages(
    pages: dict[str, Any], tasks: Sequence[dict[str, Any]],
    launcher_pages: set[str],
) -> tuple[set[str], set[str], dict[str, int]]:
    """Return explicit task-path pages and the in-app graph reachable from them.

    The strict source is the union of task paths.  When an environment cannot
    supply the requested number of distinct grounding elements from that union,
    selection may use pages reachable through declared in-app transitions.  It
    never scans arbitrary orphan pages and never crosses launcher/app-drawer
    pages.
    """
    task_path_pages = {
        str(page_id)
        for task in tasks
        for page_id in (task.get("path") or [])
        if str(page_id) in pages and str(page_id) not in launcher_pages
    }
    task_starts = {
        str(path[0])
        for task in tasks
        if (path := list(task.get("path") or []))
        and str(path[0]) in pages
        and str(path[0]) not in launcher_pages
    }
    # Broken historical task graphs should not silently erase an explicitly
    # declared task-path page.  Seed both starts and the path union, then expand
    # only over declared in-app targets.
    seeds = sorted(task_starts | task_path_pages)
    distance = {page_id: 0 for page_id in seeds}
    queue = deque(seeds)
    while queue:
        source = queue.popleft()
        page = pages.get(source) or {}
        for transition in page.get("transitions") or []:
            if not isinstance(transition, dict):
                continue
            for target in sorted(_transition_targets(transition)):
                if (
                    target in pages
                    and target not in launcher_pages
                    and target not in distance
                ):
                    distance[target] = distance[source] + 1
                    queue.append(target)
    return task_path_pages, set(distance), distance


def _grounding_specs(env_dir: Path, audit: Counter[str]) -> list[dict[str, Any]]:
    ui_path = env_dir / "ui_structure.json"
    ui = json.loads(ui_path.read_text(encoding="utf-8"))
    pages = ui.get("pages") or {}
    tasks = ui.get("tasks") or []
    launcher_pages = _launcher_page_ids(ui)
    task_path_pages, reachable, reachability_distance = _task_reachable_pages(
        pages, tasks, launcher_pages
    )
    audit["grounding_task_path_pages"] += len(task_path_pages)
    audit["grounding_task_reachable_pages"] += len(reachable)
    gold: set[tuple[str, str]] = set()
    for task in tasks:
        path = [str(pid) for pid in task.get("path") or []]
        for src, dst in zip(path, path[1:]):
            for transition in _find_all_transitions(pages, src, dst):
                gold.add((src, str(transition.get("target_element") or "")))

    env_hash = hashlib.sha256(_canonical_json(ui)).hexdigest()
    primary_specs: list[dict[str, Any]] = []
    focusable_input_specs: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for page_id in sorted(reachable):
        page = pages[page_id]
        image_rel = str(page.get("image") or "")
        image_path = (env_dir / image_rel).resolve()
        if not image_rel or not image_path.is_file():
            audit["grounding_missing_image"] += 1
            continue
        try:
            with Image.open(image_path) as image:
                width, height = image.size
                image.verify()
        except (OSError, ValueError):
            audit["grounding_invalid_image"] += 1
            continue
        for transition in page.get("transitions") or []:
            if not isinstance(transition, dict):
                audit["grounding_malformed_transition"] += 1
                continue
            verb = str(transition.get("action") or "").lower()
            element = str(transition.get("target_element") or "").strip()
            if verb in _GROUNDING_CLICK_LIKE:
                grounding_role = "click"
            elif (
                verb in _GROUNDING_FOCUSABLE_INPUT
                and _explicit_input_element(element)
            ):
                grounding_role = "focusable_input"
            else:
                audit["grounding_non_click_action"] += 1
                continue
            raw_coord = transition.get("action_coord")
            if (
                not isinstance(raw_coord, (list, tuple))
                or len(raw_coord) < 2
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                    for value in raw_coord[:2]
                )
            ):
                audit["grounding_missing_explicit_coordinate"] += 1
                continue
            declared_coord = (int(raw_coord[0]), int(raw_coord[1]))
            if declared_coord == (0, 0):
                audit["grounding_zero_coordinate"] += 1
                continue
            targets = _transition_targets(transition)
            if not targets or any(target not in pages for target in targets):
                audit["grounding_invalid_target"] += 1
                continue
            if targets & launcher_pages:
                audit["grounding_launcher_target"] += 1
                continue
            target_images_ok = True
            for target in targets:
                target_page = pages[target]
                image_candidates = [str(target_page.get("image") or "")]
                image_candidates.extend(
                    str(entry.get("image") or "")
                    for entry in (target_page.get("state_images") or [])
                    if isinstance(entry, dict)
                )
                if not any(
                    image and (env_dir / image).is_file()
                    for image in image_candidates
                ):
                    target_images_ok = False
                    break
            if not target_images_ok:
                audit["grounding_target_missing_image"] += 1
                continue
            label = _meaningful_label(transition)
            if not label:
                audit["grounding_meaningless_label"] += 1
                continue
            bbox = transition.get("icon_bbox")
            if (
                not isinstance(bbox, list)
                or len(bbox) != 4
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                    for value in bbox
                )
            ):
                audit["grounding_invalid_bbox"] += 1
                continue
            x1, y1, x2, y2 = (int(value) for value in bbox)
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                audit["grounding_invalid_bbox"] += 1
                continue
            if (x2 - x1) * (y2 - y1) > 0.35 * width * height:
                audit["grounding_fullscreen_bbox"] += 1
                continue
            center = [(x1 + x2) // 2, (y1 + y2) // 2]
            if center == [0, 0]:
                audit["grounding_zero_coordinate"] += 1
                continue
            if not (x1 <= declared_coord[0] <= x2 and y1 <= declared_coord[1] <= y2):
                audit["grounding_action_outside_bbox"] += 1
                continue
            if not element:
                audit["grounding_missing_element_id"] += 1
                continue
            label_key = " ".join(label.casefold().split())
            element_key = f"{page_id}:{element}"
            dedup = (page_id, element)
            if dedup in seen:
                audit["grounding_page_element_duplicate"] += 1
                continue
            seen.add(dedup)
            key_payload = [env_hash, page_id, label, element, bbox]
            key = hashlib.sha256(_canonical_json(key_payload)).hexdigest()
            spec = {
                "semantic_id": f"grounding-v2:{key}",
                "env_hash": env_hash,
                "env_dir": str(env_dir),
                "page_id": page_id,
                "image": str(image_path),
                "width": width,
                "height": height,
                "label": label,
                "label_key": label_key,
                "element": element,
                "element_key": element_key,
                "bbox": [x1, y1, x2, y2],
                "center": center,
                "is_gold": (page_id, element) in gold,
                "is_task_path_page": page_id in task_path_pages,
                "reachability_distance": reachability_distance[page_id],
                "action": verb,
                "grounding_role": grounding_role,
            }
            if grounding_role == "focusable_input":
                focusable_input_specs.append(spec)
                audit["grounding_focusable_input_candidate"] += 1
            else:
                primary_specs.append(spec)
            audit["grounding_valid_candidate"] += 1
            if page_id in task_path_pages:
                audit["grounding_task_path_candidate"] += 1
            else:
                audit["grounding_broadened_reachable_candidate"] += 1
    if len(primary_specs) < HIGH_DOSE_GROUNDING_PER_ENV:
        audit["grounding_focusable_input_fallback_env"] += 1
        audit["grounding_focusable_input_fallback_added"] += len(
            focusable_input_specs
        )
        return [*primary_specs, *focusable_input_specs]
    audit["grounding_focusable_input_suppressed"] += len(focusable_input_specs)
    return primary_specs


def _stratified_take(
    specs: Sequence[dict[str, Any]], count: int, *, seed: int,
    selected: Sequence[dict[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Greedily maximize page, human-label, and action diversity.

    Hashes are used only as deterministic tie-breakers.  Unlike the previous
    page/action round-robin, this cannot consume several action strata from one
    page before giving another page a chance.
    """
    used_ids = {str(spec["semantic_id"]) for spec in selected}
    remaining = [
        spec for spec in specs if str(spec["semantic_id"]) not in used_ids
    ]
    chosen: list[dict[str, Any]] = []
    context = [*selected]
    while remaining and len(chosen) < count:
        used_pages = {str(spec["page_id"]) for spec in context}
        used_labels = {str(spec["label_key"]) for spec in context}
        used_actions = {str(spec["action"]) for spec in context}

        def rank(spec: dict[str, Any]) -> tuple[Any, ...]:
            tie_break = hashlib.sha256(
                f"{seed}:{spec['semantic_id']}".encode("utf-8")
            ).hexdigest()
            return (
                str(spec["page_id"]) in used_pages,
                str(spec["label_key"]) in used_labels,
                str(spec["action"]) in used_actions,
                int(spec["reachability_distance"]),
                tie_break,
            )

        picked = min(remaining, key=rank)
        remaining.remove(picked)
        chosen.append(picked)
        context.append(picked)
    if len(chosen) != count:
        raise ValueError(f"stratified grounding shortage: {len(chosen)} != {count}")
    return chosen


def _grounding_capacity(specs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    gold = [spec for spec in specs if spec["is_gold"]]
    non_gold = [spec for spec in specs if not spec["is_gold"]]
    task_path = [spec for spec in specs if spec["is_task_path_page"]]
    broadened = [spec for spec in specs if not spec["is_task_path_page"]]
    return {
        "total": len(specs),
        "gold": len(gold),
        "non_gold": len(non_gold),
        "task_path_total": len(task_path),
        "task_path_non_gold": sum(not spec["is_gold"] for spec in task_path),
        "broadened_reachable_total": len(broadened),
        "broadened_reachable_non_gold": sum(
            not spec["is_gold"] for spec in broadened
        ),
        "unique_pages": len({str(spec["page_id"]) for spec in specs}),
        "task_path_unique_pages": len(
            {str(spec["page_id"]) for spec in task_path}
        ),
        "unique_elements": len({str(spec["element_key"]) for spec in specs}),
        "unique_labels": len({str(spec["label_key"]) for spec in specs}),
    }


def _selection_summary(specs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        "rows": len(specs),
        "gold": sum(bool(spec["is_gold"]) for spec in specs),
        "non_gold": sum(not bool(spec["is_gold"]) for spec in specs),
        "unique_pages": len({str(spec["page_id"]) for spec in specs}),
        "unique_elements": len({str(spec["element_key"]) for spec in specs}),
        "unique_labels": len({str(spec["label_key"]) for spec in specs}),
        "broadened_reachable_rows": sum(
            not bool(spec["is_task_path_page"]) for spec in specs
        ),
    }


def _assert_grounding_selection(
    specs: Sequence[dict[str, Any]], *, expected: int, gold_quota: int,
    minimum_pages: int, context: str,
) -> None:
    summary = _selection_summary(specs)
    if summary["rows"] != expected:
        raise ValueError(f"{context}: rows {summary['rows']} != {expected}")
    if summary["gold"] != gold_quota:
        raise ValueError(f"{context}: gold {summary['gold']} != {gold_quota}")
    if summary["unique_elements"] != expected:
        raise ValueError(
            f"{context}: unique page+element keys "
            f"{summary['unique_elements']} != {expected}"
        )
    semantic_ids = {str(spec["semantic_id"]) for spec in specs}
    if len(semantic_ids) != expected:
        raise ValueError(
            f"{context}: unique semantic ids {len(semantic_ids)} != {expected}"
        )
    if summary["unique_pages"] < minimum_pages:
        raise ValueError(
            f"{context}: page diversity {summary['unique_pages']} < {minimum_pages}"
        )


def _select_grounding_stage(
    specs: Sequence[dict[str, Any]], *, count: int, gold_quota: int,
    seed: int, prefix: Sequence[dict[str, Any]], minimum_total_pages: int,
) -> list[dict[str, Any]]:
    """Select one nested stage, broadening beyond task paths only if needed."""
    if not 0 <= gold_quota <= count:
        raise ValueError(f"invalid grounding gold quota {gold_quota}/{count}")
    prefix_ids = {str(spec["semantic_id"]) for spec in prefix}
    available = [
        spec for spec in specs if str(spec["semantic_id"]) not in prefix_ids
    ]

    def attempt(allow_broadened: bool) -> list[dict[str, Any]]:
        pools = {
            True: [spec for spec in available if spec["is_gold"]],
            False: [
                spec for spec in available
                if not spec["is_gold"]
                and (allow_broadened or spec["is_task_path_page"])
            ],
        }
        needs = {True: gold_quota, False: count - gold_quota}
        if any(len(pools[key]) < needs[key] for key in (True, False)):
            return []
        chosen: list[dict[str, Any]] = []
        # Alternation makes every prefix balanced: the first eight rows of a
        # sixteen-row arm contain exactly four gold and four non-gold examples.
        order = [value for _ in range(max(needs.values())) for value in (True, False)]
        for is_gold in order:
            if needs[is_gold] <= 0:
                continue
            picked = _stratified_take(
                pools[is_gold], 1,
                seed=seed + len(chosen) * 31 + int(is_gold),
                selected=[*prefix, *chosen],
            )[0]
            pools[is_gold].remove(picked)
            chosen.append(picked)
            needs[is_gold] -= 1
        if any(needs.values()):
            return []
        total = [*prefix, *chosen]
        if len({str(spec["page_id"]) for spec in total}) < minimum_total_pages:
            return []
        return chosen

    selected = attempt(allow_broadened=False)
    if not selected:
        selected = attempt(allow_broadened=True)
    if not selected:
        capacity = _grounding_capacity(specs)
        raise ValueError(
            "strict grounding capacity/diversity shortage: "
            f"stage={count} gold_quota={gold_quota} prefix={len(prefix)} "
            f"minimum_total_pages={minimum_total_pages} capacity={capacity}"
        )
    return selected


def _select_direct_grounding_specs(
    specs: Sequence[dict[str, Any]], *, seed: int, per_env: int,
    gold_quota: int, low_per_env: int | None = None,
    low_gold_quota: int | None = None,
) -> list[dict[str, Any]]:
    if per_env <= 0 or per_env % 2:
        raise ValueError(f"grounding per-env count must be positive and even: {per_env}")
    if not 0 <= gold_quota <= per_env:
        raise ValueError(f"invalid high-dose gold quota: {gold_quota}/{per_env}")
    gold = sum(bool(spec["is_gold"]) for spec in specs)
    non_gold = len(specs) - gold
    if gold < gold_quota or non_gold < per_env - gold_quota:
        raise ValueError(
            f"need {gold_quota} gold and {per_env-gold_quota} non-gold grounding "
            f"candidates, found gold={gold} non_gold={non_gold}; "
            f"capacity={_grounding_capacity(specs)}"
        )
    if low_per_env is not None:
        if low_per_env <= 0 or low_per_env >= per_env or low_per_env % 2:
            raise ValueError(
                f"nested low-dose count must be positive, even, and below high dose: "
                f"{low_per_env}/{per_env}"
            )
        if low_gold_quota is None:
            raise ValueError("nested grounding selection requires low_gold_quota")
        extension_gold_quota = gold_quota - low_gold_quota
        if not 0 <= low_gold_quota <= low_per_env or not (
            0 <= extension_gold_quota <= per_env - low_per_env
        ):
            raise ValueError(
                "infeasible nested gold quotas: "
                f"low={low_gold_quota}/{low_per_env} "
                f"high={gold_quota}/{per_env}"
            )
        low = _select_grounding_stage(
            specs,
            count=low_per_env,
            gold_quota=low_gold_quota,
            seed=seed,
            prefix=(),
            minimum_total_pages=LOW_DOSE_MIN_PAGES_PER_ENV,
        )
        extension = _select_grounding_stage(
            specs,
            count=per_env - low_per_env,
            gold_quota=extension_gold_quota,
            seed=seed + 10_000,
            prefix=low,
            minimum_total_pages=HIGH_DOSE_MIN_PAGES_PER_ENV,
        )
        selected = [*low, *extension]
        _assert_grounding_selection(
            low,
            expected=low_per_env,
            gold_quota=low_gold_quota,
            minimum_pages=LOW_DOSE_MIN_PAGES_PER_ENV,
            context="low-dose grounding",
        )
    else:
        minimum_pages = 1 if per_env < LOW_DOSE_GROUNDING_PER_ENV else (
            LOW_DOSE_MIN_PAGES_PER_ENV
            if per_env < HIGH_DOSE_GROUNDING_PER_ENV
            else HIGH_DOSE_MIN_PAGES_PER_ENV
        )
        selected = _select_grounding_stage(
            specs,
            count=per_env,
            gold_quota=gold_quota,
            seed=seed,
            prefix=(),
            minimum_total_pages=minimum_pages,
        )
    minimum_pages = (
        HIGH_DOSE_MIN_PAGES_PER_ENV
        if per_env >= HIGH_DOSE_GROUNDING_PER_ENV
        else LOW_DOSE_MIN_PAGES_PER_ENV
        if per_env >= LOW_DOSE_GROUNDING_PER_ENV
        else 1
    )
    _assert_grounding_selection(
        selected,
        expected=per_env,
        gold_quota=gold_quota,
        minimum_pages=minimum_pages,
        context="high-dose grounding" if low_per_env else "grounding",
    )
    return [
        {**spec, "selection_rank": rank}
        for rank, spec in enumerate(selected, start=1)
    ]


def _allocate_bounded_quotas(
    minimums: Sequence[int], maximums: Sequence[int],
    preferred: Sequence[int], *, target: int,
) -> tuple[list[int], dict[str, Any]]:
    """Allocate deterministic quotas, clamping a 50/50 target if infeasible."""
    if not (len(minimums) == len(maximums) == len(preferred)):
        raise ValueError("grounding quota-bound length mismatch")
    if any(minimum > maximum for minimum, maximum in zip(minimums, maximums)):
        raise ValueError(
            f"infeasible per-env grounding bounds: min={minimums} max={maximums}"
        )
    feasible_min = sum(minimums)
    feasible_max = sum(maximums)
    effective_target = max(feasible_min, min(target, feasible_max))
    quotas = [
        max(minimum, min(value, maximum))
        for minimum, value, maximum in zip(minimums, preferred, maximums)
    ]
    while sum(quotas) < effective_target:
        progressed = False
        for index, maximum in enumerate(maximums):
            if quotas[index] < maximum and sum(quotas) < effective_target:
                quotas[index] += 1
                progressed = True
        if not progressed:
            raise AssertionError("failed to raise grounding quotas to target")
    while sum(quotas) > effective_target:
        progressed = False
        for index, minimum in reversed(list(enumerate(minimums))):
            if quotas[index] > minimum and sum(quotas) > effective_target:
                quotas[index] -= 1
                progressed = True
        if not progressed:
            raise AssertionError("failed to lower grounding quotas to target")
    return quotas, {
        "requested_target": target,
        "effective_target": effective_target,
        "feasible_min": feasible_min,
        "feasible_max": feasible_max,
        "requested_target_feasible": feasible_min <= target <= feasible_max,
    }


def _nested_gold_quotas(
    specs_by_env: Sequence[Sequence[dict[str, Any]]], *,
    high_per_env: int, low_per_env: int | None,
) -> tuple[list[int], list[int] | None, dict[str, Any]]:
    """Balance gold globally without sacrificing exact per-env arm sizes."""
    high_minimums: list[int] = []
    high_maximums: list[int] = []
    for specs in specs_by_env:
        gold = sum(bool(spec["is_gold"]) for spec in specs)
        non_gold = len(specs) - gold
        high_minimums.append(max(0, high_per_env - non_gold))
        high_maximums.append(min(high_per_env, gold))
    high, high_contract = _allocate_bounded_quotas(
        high_minimums,
        high_maximums,
        [high_per_env // 2] * len(specs_by_env),
        target=len(specs_by_env) * high_per_env // 2,
    )
    if low_per_env is None:
        return high, None, {"high": high_contract}

    extension = high_per_env - low_per_env
    low_minimums: list[int] = []
    low_maximums: list[int] = []
    for specs, high_gold in zip(specs_by_env, high):
        gold = sum(bool(spec["is_gold"]) for spec in specs)
        non_gold = len(specs) - gold
        # The low arm must fit its own gold/non-gold capacities and leave at
        # most ``extension`` examples of either kind for ranks 9..16.
        low_minimums.append(
            max(0, low_per_env - non_gold, high_gold - extension)
        )
        low_maximums.append(
            min(low_per_env, gold, high_gold)
        )
    low, low_contract = _allocate_bounded_quotas(
        low_minimums,
        low_maximums,
        [low_per_env // 2] * len(specs_by_env),
        target=len(specs_by_env) * low_per_env // 2,
    )
    return high, low, {"high": high_contract, "low": low_contract}


def select_direct_grounding(
    env_dir: Path, *, seed: int, audit: Counter[str], per_env: int = 8,
) -> list[dict[str, Any]]:
    """Compatibility helper for one env with an exact 50/50 contract."""
    specs = _grounding_specs(env_dir, audit)
    gold = sum(bool(spec["is_gold"]) for spec in specs)
    non_gold = len(specs) - gold
    if per_env % 2 or gold + non_gold < per_env:
        raise ValueError(
            f"{env_dir}: strict grounding capacity shortage for {per_env} rows; "
            f"capacity={_grounding_capacity(specs)}"
        )
    high_quotas, low_quotas, _ = _nested_gold_quotas(
        [specs],
        high_per_env=per_env,
        low_per_env=(
            LOW_DOSE_GROUNDING_PER_ENV
            if per_env == HIGH_DOSE_GROUNDING_PER_ENV
            else None
        ),
    )
    return _select_direct_grounding_specs(
        specs,
        seed=seed,
        per_env=per_env,
        gold_quota=high_quotas[0],
        low_per_env=(
            LOW_DOSE_GROUNDING_PER_ENV
            if per_env == HIGH_DOSE_GROUNDING_PER_ENV
            else None
        ),
        low_gold_quota=low_quotas[0] if low_quotas is not None else None,
    )


def format_grounding_row(spec: dict[str, Any], family: str) -> dict[str, Any]:
    cx, cy = spec["center"]
    if family == "qwen25":
        coordinate = [cx, cy]
    elif family == "qwen3":
        coordinate = [
            max(0, min(1000, round(cx / spec["width"] * 1000))),
            max(0, min(1000, round(cy / spec["height"] * 1000))),
        ]
    else:
        raise ValueError(f"unknown family: {family}")
    label = spec["label"]
    prompt_index = int(spec["semantic_id"].rsplit(":", 1)[-1][:8], 16) % len(
        _GROUNDING_PROMPTS
    )
    instruction = _GROUNDING_PROMPTS[prompt_index].format(label=label)
    assistant = (
        f"<think>I will locate and select the {label} control.</think>\n"
        + q3._tool_call("click", coordinate=coordinate)
    )
    row = {
        "action_type": "GROUNDING",
        "images": [spec["image"]],
        "messages": [
            {"role": "user", "content": f"<image> {instruction}"},
            {"role": "assistant", "content": assistant},
        ],
        "source": "appgen_direct_grounding_v2",
        "task": instruction,
        "env_dir": spec["env_dir"],
        "task_id": "",
        "current_page": spec["page_id"],
        "start_page": "",
        "target_page": "",
        "step": 0,
        "path_length": 0,
        "target_label": label,
        "sft_v2_kind": "grounding",
        "sft_v2_semantic_id": spec["semantic_id"],
        "grounding_selection_rank": int(spec["selection_rank"]),
        "grounding_is_task_path": bool(spec["is_gold"]),
        "grounding_is_task_path_page": bool(spec["is_task_path_page"]),
        "grounding_is_task_reachable": True,
        "grounding_is_in_app": True,
        "grounding_reachability_distance": int(spec["reachability_distance"]),
        "grounding_role": spec["grounding_role"],
        "grounding_source_action": spec["action"],
        "grounding_element": spec["element"],
        "grounding_element_key": spec["element_key"],
        "grounding_bbox": spec["bbox"],
        "grounding_image_size": [spec["width"], spec["height"]],
    }
    return row


def _history(prefix: Sequence[str], distractor: dict[str, Any]) -> str:
    label = element_label(distractor)
    verb = str(distractor.get("action") or "tap").lower()
    if verb == "long_press":
        last = f"long press {label}"
    else:
        last = f"tap {label}"
    return "; ".join([*prefix, f"step{len(prefix) + 1}: {last}"])


def _make_row(
    *, family: str, task_desc: str, image: str, assistant: str,
    env_dir: Path, task: dict[str, Any], current_page: str,
    start_page: str, target_page: str, step: int, path_length: int,
    history: str, recovery_kind: str, distractor: dict[str, Any],
    action_type: str = "TAP", event_id: str = "",
) -> dict[str, Any]:
    recovery_thoughts = {
        "back": (
            "The previous action opened the wrong screen, so I will go back."
        ),
        "post_back_continue": (
            "I am back on the correct screen, so I will continue with the next "
            "required action."
        ),
        "replan_noop": (
            "The previous action did not advance the task, so I will continue "
            "with the correct control."
        ),
    }
    thought = recovery_thoughts.get(
        recovery_kind,
        "I will recover from the previous action and continue the task.",
    )
    assistant = f"<think>{thought}</think>\n{assistant}"
    common = dict(
        env_dir=str(env_dir),
        task_id=str(task.get("id") or ""),
        source="appgen_sft_verified_recovery_v1",
        current_page=current_page,
        start_page=start_page,
        target_page=target_page,
        step=step,
        path_length=path_length,
        history=history,
    )
    row = q3._make_sample(
        "PRESS_BACK" if recovery_kind == "back" else action_type,
        task_desc, image, assistant,
        target_label=("Back" if recovery_kind == "back" else "replan"),
        **common,
    )
    row.update({
        "sft_v2_kind": "recovery",
        "recovery_kind": recovery_kind,
        "recovery_verified": True,
        "history": history,
        "distractor_element": str(distractor.get("target_element") or ""),
        "distractor_targets": sorted(_transition_targets(distractor)),
        "recovery_event_id": event_id,
    })
    return row


def harvest_verified_recovery(
    env_dir: Path | str,
    *, family: str, guard: HeldoutGuard,
    max_recoveries_per_task: int = 3,
    audit: Counter[str] | None = None,
) -> list[dict[str, Any]]:
    """Harvest at most one executed off-path event per task.

    ``max_recoveries_per_task`` remains accepted for CLI compatibility, but is
    deliberately capped to one *event*.  A verified Back event emits two rows
    (Back and post-Back continuation) that share one ``recovery_event_id``.
    """
    if family not in SUPPORTED_FAMILIES:
        raise ValueError(f"unknown family {family!r}; expected {SUPPORTED_FAMILIES}")
    env_dir = Path(env_dir).resolve()
    ui_path = env_dir / "ui_structure.json"
    if not ui_path.is_file():
        return []
    ui = json.loads(ui_path.read_text(encoding="utf-8"))
    if guard.rejects_env(ui_path, ui):
        return []
    pages = ui.get("pages") or {}
    launcher_pages = _launcher_page_ids(ui)
    app_name = str((ui.get("app") or {}).get("name") or "the app")
    rows: list[dict[str, Any]] = []
    audit = audit if audit is not None else Counter()
    env_back_events = 0

    for task in ui.get("tasks") or []:
        if guard.rejects_task(ui, task):
            audit["heldout_task_signature"] += 1
            continue
        path = [str(page) for page in task.get("path") or []]
        if len(path) < 2 or not all(page in pages for page in path):
            audit["invalid_task_path"] += 1
            continue
        signature = _task_key(ui, task)
        event_id = f"recovery-event-v1:{signature}"
        task_desc = _to_instruction(task.get("description") or "Navigate to the target page")
        start_page, target_page = path[0], path[-1]
        initial_state = task.get("initial_state")
        target_state = task.get("target_state")
        main = AppGenEnv()
        main.load(ui_path)
        main.reset(start_page, target_page, initial_state, target_state, task_desc)
        prefix_actions: list[str] = []
        prefix_history: list[str] = []
        event_selected = False

        for step_idx, (current_page, next_page) in enumerate(zip(path, path[1:])):
            prior = main._make_obs()
            if prior.get("page_id") != current_page:
                break
            width, height = _image_dims(
                str(prior.get("image") or ""), (main.canvas_w, main.canvas_h)
            )
            candidates = _find_all_transitions(pages, current_page, next_page)
            replayable_candidates = [
                transition
                for transition in candidates
                if _verification_transition_steps(
                    transition, family, width, height, app_name=app_name
                )
            ]
            correct = _pick_gold_transition(replayable_candidates)
            if correct is None:
                if candidates:
                    audit["unsupported_gold_action"] += 1
                else:
                    audit["missing_gold_transition"] += 1
                break
            correct_action = _format_transition(correct, family, width, height)
            verification_steps = _verification_transition_steps(
                correct, family, width, height, app_name=app_name
            )
            if not verification_steps:
                # Defensive: ``correct`` came from replayable_candidates.
                audit["unsupported_gold_action"] += 1
                break

            # Launcher and non-click gold actions are replay context only.  A
            # swipe/open-app/type prefix may expose an in-app click state, but
            # must never itself become a recovery target or distractor label.
            mine_this_step = current_page not in launcher_pages and (
                correct_action is not None
            )
            distractors: list[dict[str, Any]] = []
            if mine_this_step:
                remaining_gold = set(path[step_idx + 1:])
                for transition in pages[current_page].get("transitions") or []:
                    if transition is correct or transition in candidates:
                        continue
                    if _transition_targets(transition) & remaining_gold:
                        audit["alternative_valid_route_excluded"] += 1
                        continue  # possible alternative valid route, not a safe negative
                    if _format_transition(transition, family, width, height):
                        distractors.append(transition)
                    else:
                        audit["unsupported_distractor_action"] += 1
                distractors.sort(key=lambda t: str(t.get("target_element") or ""))
                if distractors:
                    offset = int(signature[:8], 16) % len(distractors)
                    distractors = distractors[offset:] + distractors[:offset]
            elif current_page in launcher_pages:
                audit["launcher_recovery_mining_skipped"] += 1
            else:
                audit["unsupported_supervised_gold_replayed"] += 1

            for distractor in distractors:
                probe = AppGenEnv()
                probe.load(ui_path)
                probe.reset(start_page, target_page, initial_state, target_state, task_desc)
                valid_prefix = True
                for action in prefix_actions:
                    _, _, done, _ = probe.step(action, coord_space=_coord_space(family))
                    if done:
                        valid_prefix = False
                        break
                before = probe._make_obs()
                if not valid_prefix or before.get("state_fingerprint") != prior.get("state_fingerprint"):
                    audit["prefix_replay_mismatch"] += 1
                    continue
                distractor_action = _format_transition(distractor, family, width, height)
                assert distractor_action is not None
                after, _, done, _ = probe.step(
                    distractor_action, coord_space=_coord_space(family)
                )
                if done:
                    audit["distractor_terminated_episode"] += 1
                    continue
                hist = _history(prefix_history, distractor)
                if after.get("state_fingerprint") == before.get("state_fingerprint"):
                    rows.append(_make_row(
                        family=family, task_desc=task_desc,
                        image=str(after.get("image") or ""), assistant=correct_action,
                        env_dir=env_dir, task=task, current_page=current_page,
                        start_page=start_page, target_page=target_page,
                        step=step_idx + 1, path_length=len(path) - 1,
                        history=hist, recovery_kind="replan_noop",
                        distractor=distractor,
                        action_type=(
                            "LONG_PRESS"
                            if str(correct.get("action") or "").lower() == "long_press"
                            else "TAP"
                        ),
                        event_id=event_id,
                    ))
                    audit["candidate_noop_replan"] += 1
                    event_selected = True
                    break
                if after.get("page_id") == before.get("page_id"):
                    audit["in_place_state_change_rejected"] += 1
                    continue  # state changed in place; Back cannot be assumed to undo it
                detour_page = str(after.get("page_id") or "")
                restored, _, done, _ = probe.step(
                    _verification_back_action(), coord_space=_coord_space(family)
                )
                if done or restored.get("state_fingerprint") != before.get("state_fingerprint"):
                    audit["back_did_not_restore_exact_state"] += 1
                    continue
                if env_back_events >= 1:
                    audit["env_back_event_cap"] += 1
                    continue
                rows.append(_make_row(
                    family=family, task_desc=task_desc,
                    image=str(after.get("image") or ""), assistant=_back_action(family),
                    env_dir=env_dir, task=task, current_page=detour_page,
                    start_page=start_page, target_page=target_page,
                    step=step_idx + 1, path_length=len(path) - 1,
                    history=hist, recovery_kind="back", distractor=distractor,
                    event_id=event_id,
                ))
                back_hist = f"{hist}; step{len(prefix_history) + 2}: press Back"
                rows.append(_make_row(
                    family=family, task_desc=task_desc,
                    image=str(restored.get("image") or ""),
                    assistant=correct_action,
                    env_dir=env_dir, task=task, current_page=current_page,
                    start_page=start_page, target_page=target_page,
                    step=step_idx + 2, path_length=len(path) - 1,
                    history=back_hist, recovery_kind="post_back_continue",
                    distractor=distractor,
                    action_type=(
                        "LONG_PRESS"
                        if str(correct.get("action") or "").lower() == "long_press"
                        else "TAP"
                    ),
                    event_id=event_id,
                ))
                env_back_events += 1
                audit["candidate_verified_back"] += 1
                event_selected = True
                break

            if event_selected:
                break

            replay_failed = False
            done = False
            replayed_obs = prior
            for action, _ in verification_steps:
                replayed_obs, _, done, _ = main.step(
                    action, coord_space=_coord_space(family)
                )
                if done and str(replayed_obs.get("page_id") or "") != next_page:
                    replay_failed = True
                    break
            if replay_failed or str(replayed_obs.get("page_id") or "") != next_page:
                audit["verification_prefix_replay_failure"] += 1
                break
            for action, phrase in verification_steps:
                prefix_actions.append(action)
                prefix_history.append(
                    f"step{len(prefix_history) + 1}: {phrase}"
                )
                audit["verification_prefix_actions_replayed"] += 1
            if current_page in launcher_pages:
                audit["launcher_prefix_edges_replayed"] += 1
            if done:
                break

        if not event_selected:
            audit["task_without_verified_recovery"] += 1

    for idx, row in enumerate(rows):
        row["idx"] = idx
    return rows


def load_dataset(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    payload = json.loads(text)
    if not isinstance(payload, list) or not all(isinstance(row, dict) for row in payload):
        raise ValueError(f"expected a JSON array of objects: {path}")
    return payload


def _category_of(ui_path: Path, ui: dict[str, Any]) -> str:
    app = ui.get("app") or {}
    raw = str(app.get("category") or app.get("category_name") or "").strip()
    if raw:
        return raw.lower().replace("&", "and").replace(" ", "_")
    # Canonical preload layout is <root>/<category>/<env>/ui_structure.json.
    return ui_path.parent.parent.name


def _assert_output_images(rows: Sequence[dict[str, Any]]) -> int:
    missing = 0
    for row in rows:
        for image in row.get("images") or []:
            if not Path(str(image)).is_file():
                missing += 1
    return missing


def _tool_calls_parseable(rows: Sequence[dict[str, Any]]) -> bool:
    from .environment import parse_action
    for row in rows:
        messages = row.get("messages") or []
        if not messages:
            return False
        assistant = str(messages[-1].get("content") or "")
        if parse_action(assistant).get("type") == "invalid":
            return False
    return True


@dataclass(frozen=True)
class _EnvironmentWork:
    env_dir: Path
    family: str
    guard: HeldoutGuard
    max_recoveries_per_task: int


@dataclass(frozen=True)
class _EnvironmentResult:
    env_dir: Path
    category: str
    task_count: int
    grounding_specs: list[dict[str, Any]]
    recovery_rows: list[dict[str, Any]]
    audit: Counter[str]


def _sft_data_workers() -> int:
    raw = os.environ.get("SFT_DATA_WORKERS", "1").strip()
    try:
        workers = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"SFT_DATA_WORKERS must be a positive integer, got {raw!r}"
        ) from exc
    if workers < 1:
        raise ValueError(
            f"SFT_DATA_WORKERS must be a positive integer, got {raw!r}"
        )
    return workers


def _process_environment(work: _EnvironmentWork) -> _EnvironmentResult:
    env_dir = work.env_dir
    ui_path = env_dir / "ui_structure.json"
    ui = json.loads(ui_path.read_text(encoding="utf-8"))
    if work.guard.rejects_env(ui_path, ui):
        raise ValueError(f"canonical training env overlaps heldout: {env_dir}")
    train_tasks = [
        task for task in (ui.get("tasks") or [])
        if not work.guard.rejects_task(ui, task)
    ]
    if len(train_tasks) != len(ui.get("tasks") or []):
        raise ValueError(f"canonical env contains heldout task signature: {env_dir}")
    local_audit: Counter[str] = Counter()
    grounding_specs = _grounding_specs(env_dir, local_audit)
    recovery_rows = harvest_verified_recovery(
        env_dir,
        family=work.family,
        guard=work.guard,
        max_recoveries_per_task=work.max_recoveries_per_task,
        audit=local_audit,
    )
    return _EnvironmentResult(
        env_dir=env_dir,
        category=_category_of(ui_path, ui),
        task_count=len(train_tasks),
        grounding_specs=grounding_specs,
        recovery_rows=recovery_rows,
        audit=local_audit,
    )


def build_dataset(
    *, base_dataset: Path, env_roots: Sequence[Path], heldout_roots: Sequence[Path],
    family: str, output: Path, recovery_output: Path | None = None,
    max_recoveries_per_task: int = 1, max_recoveries: int | None = None,
    grounding_per_env: int = 8,
    grounding_low_per_env: int | None = None,
    max_recovery_rows: int = 200,
    max_task_event_fraction: float = 1.0,
    max_back_rows: int = 60,
    expected_base_rows: int | None = 2768,
    expected_base_envs: int = 50,
    expected_base_tasks: int | None = 210,
    expected_base_sha256: str | None = None,
    seed: int = 17, shuffle: bool = True, write_sidecar: bool = True,
) -> dict[str, Any]:
    guard = HeldoutGuard.build(heldout_roots)
    base_sha256 = hashlib.sha256(base_dataset.read_bytes()).hexdigest()
    if expected_base_sha256 and base_sha256 != expected_base_sha256:
        raise ValueError(
            f"canonical base hash mismatch: {base_sha256} != {expected_base_sha256}"
        )
    base_rows = load_dataset(base_dataset)
    if expected_base_rows is not None and len(base_rows) != expected_base_rows:
        raise ValueError(
            f"canonical base row mismatch: {len(base_rows)} != {expected_base_rows}"
        )
    guard.assert_base_rows_safe(base_rows)
    anchor_envs = _resolve_anchor_envs(
        base_rows, env_roots, expected_envs=expected_base_envs
    )
    base_task_keys = {
        (str(row.get("env_dir") or ""), str(row.get("task_id") or ""))
        for row in base_rows if str(row.get("task_id") or "")
    }
    if expected_base_tasks is not None and len(base_task_keys) != expected_base_tasks:
        raise ValueError(
            f"canonical base task mismatch: {len(base_task_keys)} != {expected_base_tasks}"
        )
    recovery: list[dict[str, Any]] = []
    grounding_specs: list[dict[str, Any]] = []
    grounding_specs_by_env: list[list[dict[str, Any]]] = []
    grounding_env_categories: list[str] = []
    grounding_capacity_by_env: dict[str, dict[str, Any]] = {}
    grounding_selection_by_env: dict[str, dict[str, Any]] = {}
    audit: Counter[str] = Counter()
    category_envs: Counter[str] = Counter()
    category_tasks: Counter[str] = Counter()
    excluded = eligible_tasks = 0
    environment_work = [
        _EnvironmentWork(
            env_dir=env_dir,
            family=family,
            guard=guard,
            max_recoveries_per_task=max_recoveries_per_task,
        )
        for env_dir in anchor_envs
    ]
    data_workers = _sft_data_workers()
    if data_workers == 1:
        environment_results = list(map(_process_environment, environment_work))
    else:
        with ProcessPoolExecutor(
            max_workers=min(data_workers, len(environment_work))
        ) as executor:
            environment_results = list(
                executor.map(_process_environment, environment_work)
            )
    for result in environment_results:
        eligible_tasks += result.task_count
        category_envs[result.category] += 1
        category_tasks[result.category] += result.task_count
        grounding_specs_by_env.append(result.grounding_specs)
        grounding_env_categories.append(result.category)
        recovery.extend(result.recovery_rows)
        audit.update(result.audit)
    if grounding_per_env <= 0 or grounding_per_env % 2:
        raise ValueError(
            f"grounding_per_env must be positive and even: {grounding_per_env}"
        )
    raw_capacity = {
        str(env_dir): _grounding_capacity(specs)
        for env_dir, specs in zip(anchor_envs, grounding_specs_by_env)
    }
    raw_shortages = {
        env: capacity
        for env, capacity in raw_capacity.items()
        if int(capacity["total"]) < grounding_per_env
    }
    if raw_shortages:
        raise ValueError(
            "strict per-environment grounding candidate shortage before quota "
            "allocation: "
            + json.dumps(raw_shortages, ensure_ascii=False, sort_keys=True)
        )
    grounding_gold_quotas, grounding_low_gold_quotas, gold_balance_contract = (
        _nested_gold_quotas(
            grounding_specs_by_env,
            high_per_env=grounding_per_env,
            low_per_env=grounding_low_per_env,
        )
    )
    capacity_failures: dict[str, str] = {}
    for env_index, (env_dir, specs, gold_quota) in enumerate(
        zip(anchor_envs, grounding_specs_by_env, grounding_gold_quotas)
    ):
        env_key = str(env_dir)
        grounding_capacity_by_env[env_key] = _grounding_capacity(specs)
        try:
            selected = _select_direct_grounding_specs(
                specs,
                seed=seed + env_index * 17,
                per_env=grounding_per_env,
                gold_quota=gold_quota,
                low_per_env=grounding_low_per_env,
                low_gold_quota=(
                    grounding_low_gold_quotas[env_index]
                    if grounding_low_gold_quotas is not None
                    else None
                ),
            )
        except ValueError as exc:
            capacity_failures[env_key] = str(exc)
            continue
        grounding_specs.extend(selected)
        grounding_selection_by_env[env_key] = {
            "high": _selection_summary(selected),
            "low": _selection_summary(
                selected[:grounding_low_per_env]
                if grounding_low_per_env is not None
                else selected
            ),
            "semantic_ids_by_rank": [
                str(spec["semantic_id"]) for spec in selected
            ],
        }
    if capacity_failures:
        raise ValueError(
            "strict per-environment grounding capacity contract failed; "
            + json.dumps(
                {
                    env: {
                        "failure": failure,
                        "capacity": grounding_capacity_by_env[env],
                    }
                    for env, failure in sorted(capacity_failures.items())
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
    grounding = [format_grounding_row(spec, family) for spec in grounding_specs]
    expected_grounding = expected_base_envs * grounding_per_env
    if len(grounding) != expected_grounding:
        raise AssertionError(
            f"direct grounding count mismatch: {len(grounding)} != {expected_grounding}"
        )
    rng = random.Random(seed)
    if not 0 <= max_task_event_fraction <= 1:
        raise ValueError("max_task_event_fraction must be in [0,1]")

    candidate_rows = list(recovery)
    candidate_counts = Counter(row["recovery_kind"] for row in candidate_rows)
    events: dict[str, list[dict[str, Any]]] = {}
    for row in candidate_rows:
        event_id = str(row.get("recovery_event_id") or "")
        if not event_id:
            raise ValueError("recovery candidate missing recovery_event_id")
        events.setdefault(event_id, []).append(row)
    event_items = list(events.items())
    rng.shuffle(event_items)

    base_count = len(base_rows)
    if base_count <= 0:
        raise ValueError("base dataset must contain at least one row")
    row_cap = max_recovery_rows
    if max_recoveries is not None:
        row_cap = min(row_cap, max_recoveries)
    event_cap = math.floor(max_task_event_fraction * eligible_tasks)
    selected_events: list[tuple[str, list[dict[str, Any]]]] = []
    selected_rows = 0
    selected_back = 0
    for event_id, event_rows in event_items:
        event_back = sum(row["recovery_kind"] == "back" for row in event_rows)
        if len(selected_events) >= event_cap:
            audit["rejected_task_event_fraction_cap"] += 1
            continue
        if selected_rows + len(event_rows) > row_cap:
            audit["rejected_recovery_row_cap"] += 1
            continue
        if selected_back + event_back > max_back_rows:
            audit["rejected_absolute_back_cap"] += 1
            continue
        selected_events.append((event_id, event_rows))
        selected_rows += len(event_rows)
        selected_back += event_back

    recovery = [row for _, event_rows in selected_events for row in event_rows]
    rng.shuffle(recovery)
    additions = [*grounding, *recovery]
    if shuffle:
        rng.shuffle(additions)
    next_idx = max(
        (
            int(row.get("idx"))
            for row in base_rows
            if str(row.get("idx", "")).isdigit()
        ),
        default=-1,
    ) + 1
    for offset, row in enumerate(additions):
        row["idx"] = next_idx + offset
    merged = [*base_rows, *additions]
    if merged[:base_count] != base_rows:
        raise AssertionError("canonical navigation prefix was mutated")
    final_count = len(merged)
    back_count = sum(row["recovery_kind"] == "back" for row in recovery)
    if len(recovery) > max_recovery_rows:
        raise AssertionError("recovery row cap failed")
    if back_count > max_back_rows:
        raise AssertionError("Back row cap failed")
    if final_count > base_count + expected_grounding + max_recovery_rows:
        raise AssertionError("total row cap failed")
    if len(selected_events) > event_cap:
        raise AssertionError("task-event cap failed")
    missing_images = _assert_output_images(merged)
    parseable = _tool_calls_parseable(merged)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    if recovery_output:
        recovery_output.parent.mkdir(parents=True, exist_ok=True)
        recovery_output.write_text(
            json.dumps(recovery, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    report = {
        "family": family,
        "base_rows": len(base_rows),
        "base_sha256": base_sha256,
        "base_semantic_key_sha256": semantic_key_sha256(base_rows),
        "base_envs": len(anchor_envs),
        "base_tasks": len(base_task_keys),
        "grounding_rows": len(grounding),
        "grounding_candidates": audit.get("grounding_valid_candidate", 0),
        "grounding_semantic_ids": [spec["semantic_id"] for spec in grounding_specs],
        "grounding_gold_rows": sum(bool(spec["is_gold"]) for spec in grounding_specs),
        "grounding_non_gold_rows": sum(
            not bool(spec["is_gold"]) for spec in grounding_specs
        ),
        "grounding_gold_quotas": {
            str(env_dir): quota
            for env_dir, quota in zip(anchor_envs, grounding_gold_quotas)
        },
        "grounding_low_gold_quotas": {
            str(env_dir): quota
            for env_dir, quota in zip(
                anchor_envs, grounding_low_gold_quotas or grounding_gold_quotas
            )
        },
        "grounding_gold_balance_contract": gold_balance_contract,
        "grounding_env_quotas": {
            str(env_dir): grounding_per_env for env_dir in anchor_envs
        },
        "grounding_capacity_by_env": grounding_capacity_by_env,
        "grounding_selection_by_env": grounding_selection_by_env,
        "grounding_category_rows": dict(Counter(
            category
            for category in grounding_env_categories
            for _ in range(grounding_per_env)
        )),
        "candidate_recovery_rows": len(candidate_rows),
        "candidate_recovery_events": len(events),
        "candidate_recovery_kinds": dict(candidate_counts),
        "recovery_rows": len(recovery),
        "accepted_recovery_events": len(selected_events),
        "merged_rows": len(merged),
        "recovery_kinds": dict(Counter(row["recovery_kind"] for row in recovery)),
        "scanned_environments": len(anchor_envs),
        "heldout_environments_excluded": excluded,
        "heldout_environment_hashes": len(guard.ui_hashes),
        "heldout_task_signatures": len(guard.task_keys),
        "eligible_training_tasks": eligible_tasks,
        "back_rows": back_count,
        "caps": {
            "grounding_per_env": grounding_per_env,
            "grounding_low_per_env": grounding_low_per_env,
            "max_recovery_rows": max_recovery_rows,
            "max_task_event_fraction": max_task_event_fraction,
            "max_back_rows": max_back_rows,
            "row_cap": row_cap,
            "event_cap": event_cap,
        },
        "audit_counts": dict(sorted(audit.items())),
        "category_envs": dict(sorted(category_envs.items())),
        "category_tasks": dict(sorted(category_tasks.items())),
        "missing_images": missing_images,
        "tool_calls_parseable": parseable,
        "semantic_key_sha256": semantic_key_sha256(merged),
        "seed": seed,
        "output": str(output),
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    if write_sidecar:
        manifest = output.with_suffix(output.suffix + ".manifest.json")
        manifest.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


def build_paired_datasets(
    *, qwen25_base: Path, qwen3_base: Path, env_roots: Sequence[Path],
    heldout_roots: Sequence[Path], output_root: Path, seed: int = 17,
) -> dict[str, Any]:
    """Build nested, unique G400/G800 arms for both model families.

    One deterministic sixteen-row support set is selected for every canonical
    environment.  Ranks 1--8 form G400 and ranks 1--16 form G800, so nesting is
    structural and the high-dose arm never repeats an exposure.
    """
    output_root.mkdir(parents=True, exist_ok=True)
    q25_output = output_root / "qwen25.json"
    q3_output = output_root / "qwen3.json"
    q25_unique_output = output_root / "qwen25_unique800_recovery.json"
    q3_unique_output = output_root / "qwen3_unique800_recovery.json"
    q25_nav_ground_400_output = output_root / "qwen25_nav_ground_400.json"
    q3_nav_ground_400_output = output_root / "qwen3_nav_ground_400.json"
    q25_nav_ground_800_output = output_root / "qwen25_nav_ground_800.json"
    q3_nav_ground_800_output = output_root / "qwen3_nav_ground_800.json"
    q25_nav_recovery_output = output_root / "qwen25_nav_recovery.json"
    q3_nav_recovery_output = output_root / "qwen3_nav_recovery.json"
    common = dict(
        env_roots=env_roots,
        heldout_roots=heldout_roots,
        grounding_per_env=HIGH_DOSE_GROUNDING_PER_ENV,
        grounding_low_per_env=LOW_DOSE_GROUNDING_PER_ENV,
        max_recovery_rows=200,
        max_back_rows=60,
        expected_base_rows=2768,
        expected_base_envs=50,
        expected_base_tasks=210,
        seed=seed,
        shuffle=False,
        write_sidecar=False,
    )
    q25 = build_dataset(
        base_dataset=qwen25_base, family="qwen25", output=q25_unique_output,
        expected_base_sha256=CANONICAL_Q25_SHA256, **common,
    )
    q3_report = build_dataset(
        base_dataset=qwen3_base, family="qwen3", output=q3_unique_output,
        expected_base_sha256=CANONICAL_Q3_SHA256, **common,
    )
    if q25["base_semantic_key_sha256"] != CANONICAL_SEMANTIC_SHA256:
        raise ValueError("Qwen2.5 canonical semantic-key hash mismatch")
    if q3_report["base_semantic_key_sha256"] != CANONICAL_SEMANTIC_SHA256:
        raise ValueError("Qwen3 canonical semantic-key hash mismatch")

    q25_unique_rows = load_dataset(q25_unique_output)
    q3_unique_rows = load_dataset(q3_unique_output)
    q25_base_rows = load_dataset(qwen25_base)
    q3_base_rows = load_dataset(qwen3_base)
    q25_grounding_800 = [
        row for row in q25_unique_rows[len(q25_base_rows):]
        if row.get("sft_v2_kind") == "grounding"
    ]
    q3_grounding_800 = [
        row for row in q3_unique_rows[len(q3_base_rows):]
        if row.get("sft_v2_kind") == "grounding"
    ]
    q25_original_recovery = [
        row for row in q25_unique_rows[len(q25_base_rows):]
        if row.get("sft_v2_kind") == "recovery"
    ]
    q3_original_recovery = [
        row for row in q3_unique_rows[len(q3_base_rows):]
        if row.get("sft_v2_kind") == "recovery"
    ]
    q25_recovery, q3_recovery, recovery_reconciliation = (
        _reconcile_verified_recovery(
            q25_original_recovery, q3_original_recovery
        )
    )

    def _rewrite_intermediate(
        path: Path, base_rows: Sequence[dict[str, Any]],
        grounding_rows: Sequence[dict[str, Any]],
        recovery_rows_data: Sequence[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        additions = copy.deepcopy([*grounding_rows, *recovery_rows_data])
        for offset, row in enumerate(additions):
            row["idx"] = len(base_rows) + offset
        rows = [*base_rows, *additions]
        if rows[:len(base_rows)] != list(base_rows):
            raise AssertionError("recovery reconciliation mutated canonical prefix")
        path.write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return rows

    q25_unique_rows = _rewrite_intermediate(
        q25_unique_output, q25_base_rows, q25_grounding_800, q25_recovery
    )
    q3_unique_rows = _rewrite_intermediate(
        q3_unique_output, q3_base_rows, q3_grounding_800, q3_recovery
    )

    for report, rows, recovery_rows_data in (
        (q25, q25_unique_rows, q25_recovery),
        (q3_report, q3_unique_rows, q3_recovery),
    ):
        report["recovery_reconciliation"] = recovery_reconciliation["families"][
            report["family"]
        ]
        report["recovery_rows"] = len(recovery_rows_data)
        report["accepted_recovery_events"] = len({
            str(row.get("recovery_event_id") or "")
            for row in recovery_rows_data
        })
        report["merged_rows"] = len(rows)
        report["recovery_kinds"] = dict(sorted(Counter(
            str(row.get("recovery_kind") or "") for row in recovery_rows_data
        ).items()))
        report["back_rows"] = sum(
            row.get("recovery_kind") == "back" for row in recovery_rows_data
        )
        report["semantic_key_sha256"] = semantic_key_sha256(rows)
        report["sha256"] = hashlib.sha256(
            Path(str(report["output"])).read_bytes()
        ).hexdigest()

    if q25["semantic_key_sha256"] != q3_report["semantic_key_sha256"]:
        raise ValueError("Qwen2.5/Qwen3 SFT-v2 semantic keys differ")
    equal_count_keys = (
        "grounding_rows", "recovery_rows", "back_rows", "merged_rows",
        "accepted_recovery_events",
    )
    for key in equal_count_keys:
        if q25[key] != q3_report[key]:
            raise ValueError(f"paired output mismatch for {key}: {q25[key]} != {q3_report[key]}")
    for report_name, report in (("qwen25", q25), ("qwen3", q3_report)):
        if report["grounding_rows"] != 800:
            raise ValueError(
                f"{report_name} high-dose grounding count is not 800: "
                f"{report['grounding_rows']}"
            )
        high_balance = report["grounding_gold_balance_contract"]["high"]
        expected_gold = int(high_balance["effective_target"])
        if report["grounding_gold_rows"] != expected_gold or (
            report["grounding_non_gold_rows"] != 800 - expected_gold
        ):
            raise ValueError(
                f"{report_name} unique grounding violates allocated gold balance: "
                f"gold={report['grounding_gold_rows']} "
                f"non_gold={report['grounding_non_gold_rows']} "
                f"contract={high_balance}"
            )
        env_quotas = report["grounding_env_quotas"]
        if len(env_quotas) != 50 or set(env_quotas.values()) != {16}:
            raise ValueError(
                f"{report_name} does not contain exactly 16 rows in every env"
            )
    expected_categories = 10
    if (
        len(q25["category_envs"]) != expected_categories
        or set(q25["category_envs"].values()) != {5}
        or set(q25["category_tasks"].values()) != {21}
    ):
        raise ValueError(
            "canonical category balance mismatch: "
            f"envs={q25['category_envs']} tasks={q25['category_tasks']}"
        )
    if q25["category_envs"] != q3_report["category_envs"] or (
        q25["category_tasks"] != q3_report["category_tasks"]
    ):
        raise ValueError("paired category balance differs")
    for key in (
        "grounding_gold_quotas", "grounding_low_gold_quotas",
        "grounding_gold_balance_contract", "grounding_capacity_by_env",
        "grounding_selection_by_env",
    ):
        if q25[key] != q3_report[key]:
            raise ValueError(f"paired grounding diagnostics differ for {key}")
    recovery_rows = q25["recovery_rows"]
    back_rows = q25["back_rows"]
    total_rows = 2768 + 800 + recovery_rows
    if not 0 <= recovery_rows <= 200:
        raise AssertionError(f"verified recovery row count exceeds cap: {recovery_rows}")
    if not 0 <= back_rows <= 60:
        raise AssertionError(f"verified Back row count exceeds cap: {back_rows}")

    q25_unique_rows = load_dataset(q25_unique_output)
    q3_unique_rows = load_dataset(q3_unique_output)
    q25_base_rows = load_dataset(qwen25_base)
    q3_base_rows = load_dataset(qwen3_base)

    q25_grounding_800 = [
        row for row in q25_unique_rows[len(q25_base_rows):]
        if row.get("sft_v2_kind") == "grounding"
    ]
    q3_grounding_800 = [
        row for row in q3_unique_rows[len(q3_base_rows):]
        if row.get("sft_v2_kind") == "grounding"
    ]
    q25_recovery = [
        row for row in q25_unique_rows[len(q25_base_rows):]
        if row.get("sft_v2_kind") == "recovery"
    ]
    q3_recovery = [
        row for row in q3_unique_rows[len(q3_base_rows):]
        if row.get("sft_v2_kind") == "recovery"
    ]
    for family, recovery_rows_data in (
        ("qwen25", q25_recovery), ("qwen3", q3_recovery),
    ):
        if any(row.get("recovery_verified") is not True for row in recovery_rows_data):
            raise ValueError(f"{family}: unverified recovery row entered paired output")
        event_ids = [str(row.get("recovery_event_id") or "") for row in recovery_rows_data]
        if any(not event_id for event_id in event_ids):
            raise ValueError(f"{family}: recovery row lacks executed event provenance")
    if (
        len(q25_grounding_800) != 800
        or len(q3_grounding_800) != 800
        or len(q25_recovery) != recovery_rows
        or len(q3_recovery) != recovery_rows
    ):
        raise AssertionError("paired high-dose-grounding/recovery row count mismatch")
    if [row["sft_v2_semantic_id"] for row in q25_grounding_800] != [
        row["sft_v2_semantic_id"] for row in q3_grounding_800
    ]:
        raise ValueError("Qwen2.5/Qwen3 high-dose grounding selections differ")
    if [row["grounding_selection_rank"] for row in q25_grounding_800] != [
        row["grounding_selection_rank"] for row in q3_grounding_800
    ]:
        raise ValueError("Qwen2.5/Qwen3 grounding ranks differ")
    q25_recovery_provenance = [
        recovery_provenance_key(row) for row in q25_recovery
    ]
    q3_recovery_provenance = [
        recovery_provenance_key(row) for row in q3_recovery
    ]
    if q25_recovery_provenance != q3_recovery_provenance:
        raise ValueError("Qwen2.5/Qwen3 verified recovery provenance differs")

    def _merge(
        base: Sequence[dict[str, Any]], additions: Sequence[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        copied = copy.deepcopy(list(additions))
        for offset, row in enumerate(copied):
            row["idx"] = len(base) + offset
        return [*base, *copied]

    def _assert_unique_arm_contract(
        high: Sequence[dict[str, Any]], family: str,
    ) -> None:
        report = q25 if family == "qwen25" else q3_report
        ids = [str(row["sft_v2_semantic_id"]) for row in high]
        if len(ids) != 800 or len(set(ids)) != 800:
            raise ValueError(f"{family}: G800 support is not 800 unique examples")
        if any("sft_v2_exposure_repeat" in row for row in high):
            raise ValueError(f"{family}: exposure-repeat metadata is forbidden")
        by_env: dict[str, list[dict[str, Any]]] = {}
        for row in high:
            by_env.setdefault(str(row["env_dir"]), []).append(row)
        if len(by_env) != 50:
            raise ValueError(f"{family}: G800 does not cover exactly 50 envs")
        for env, env_rows in sorted(by_env.items()):
            ranks = {int(row["grounding_selection_rank"]) for row in env_rows}
            element_keys = {str(row["grounding_element_key"]) for row in env_rows}
            pages = {str(row["current_page"]) for row in env_rows}
            low_rows = [
                row for row in env_rows
                if int(row["grounding_selection_rank"]) <= 8
            ]
            if len(env_rows) != 16 or ranks != set(range(1, 17)):
                raise ValueError(f"{family}/{env}: G800 is not ranks 1..16")
            if len(element_keys) != 16 or len(pages) < HIGH_DOSE_MIN_PAGES_PER_ENV:
                raise ValueError(f"{family}/{env}: G800 diversity contract failed")
            if len(low_rows) != 8 or len({row["current_page"] for row in low_rows}) < 2:
                raise ValueError(f"{family}/{env}: G400 nested diversity failed")
            expected_high_gold = int(report["grounding_gold_quotas"][env])
            expected_low_gold = int(report["grounding_low_gold_quotas"][env])
            if sum(bool(row["grounding_is_task_path"]) for row in env_rows) != (
                expected_high_gold
            ):
                raise ValueError(
                    f"{family}/{env}: G800 gold quota mismatch "
                    f"(expected {expected_high_gold})"
                )
            if sum(bool(row["grounding_is_task_path"]) for row in low_rows) != (
                expected_low_gold
            ):
                raise ValueError(
                    f"{family}/{env}: G400 gold quota mismatch "
                    f"(expected {expected_low_gold})"
                )

    _assert_unique_arm_contract(q25_grounding_800, "qwen25")
    _assert_unique_arm_contract(q3_grounding_800, "qwen3")
    q25_grounding_400 = [
        row for row in q25_grounding_800
        if int(row["grounding_selection_rank"]) <= 8
    ]
    q3_grounding_400 = [
        row for row in q3_grounding_800
        if int(row["grounding_selection_rank"]) <= 8
    ]
    if len(q25_grounding_400) != 400 or len(q3_grounding_400) != 400:
        raise AssertionError("nested G400 row count mismatch")
    if not {
        str(row["sft_v2_semantic_id"]) for row in q25_grounding_400
    } < {
        str(row["sft_v2_semantic_id"]) for row in q25_grounding_800
    }:
        raise AssertionError("Qwen2.5 G400 is not a proper subset of G800")
    q25_nav_ground_400_rows = _merge(q25_base_rows, q25_grounding_400)
    q3_nav_ground_400_rows = _merge(q3_base_rows, q3_grounding_400)
    q25_nav_ground_800_rows = _merge(q25_base_rows, q25_grounding_800)
    q3_nav_ground_800_rows = _merge(q3_base_rows, q3_grounding_800)
    q25_nav_recovery_rows = (
        _merge(q25_base_rows, q25_recovery) if recovery_rows else []
    )
    q3_nav_recovery_rows = (
        _merge(q3_base_rows, q3_recovery) if recovery_rows else []
    )
    q25_full_rows = _merge(q25_base_rows, [*q25_grounding_800, *q25_recovery])
    q3_full_rows = _merge(q3_base_rows, [*q3_grounding_800, *q3_recovery])
    if len(q25_full_rows) != total_rows or len(q3_full_rows) != total_rows:
        raise AssertionError("paired Nav+Grounding+Recovery total row count mismatch")
    full_semantic_sha = semantic_key_sha256(q25_full_rows)
    if full_semantic_sha != semantic_key_sha256(q3_full_rows):
        raise ValueError("Qwen2.5/Qwen3 full semantic keys differ")
    q25_output.write_text(
        json.dumps(q25_full_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    q3_output.write_text(
        json.dumps(q3_full_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    q25_output_sha = hashlib.sha256(q25_output.read_bytes()).hexdigest()
    q3_output_sha = hashlib.sha256(q3_output.read_bytes()).hexdigest()

    expected_nav_ground_800_rows = 2768 + 800
    if len(q25_nav_ground_800_rows) != expected_nav_ground_800_rows or (
        len(q3_nav_ground_800_rows) != expected_nav_ground_800_rows
    ):
        raise AssertionError("paired Nav+Grounding-800 unique count mismatch")

    variant_pairs = [
        (
            "Nav+Grounding-400", q25_nav_ground_400_rows,
            q3_nav_ground_400_rows, q25_nav_ground_400_output,
            q3_nav_ground_400_output,
        ),
        (
            "Nav+Grounding-800", q25_nav_ground_800_rows,
            q3_nav_ground_800_rows, q25_nav_ground_800_output,
            q3_nav_ground_800_output,
        ),
    ]
    if recovery_rows:
        variant_pairs.append((
            "Nav+Recovery", q25_nav_recovery_rows,
            q3_nav_recovery_rows, q25_nav_recovery_output,
            q3_nav_recovery_output,
        ))
    variant_semantic_sha: dict[str, str] = {}
    for (
        label, q25_rows, q3_rows, q25_path, q3_path,
    ) in variant_pairs:
        q25_semantic = semantic_key_sha256(q25_rows)
        if q25_semantic != semantic_key_sha256(q3_rows):
            raise ValueError(f"Qwen2.5/Qwen3 {label} semantic keys differ")
        variant_semantic_sha[label] = q25_semantic
        q25_path.write_text(
            json.dumps(q25_rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        q3_path.write_text(
            json.dumps(q3_rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _has_thinktag(row: dict[str, Any]) -> bool:
        messages = row.get("messages") or []
        content = str(messages[-1].get("content") or "") if messages else ""
        return "<think>" in content and "</think>" in content

    all_outputs = [
        *q25_full_rows,
        *q3_full_rows,
        *q25_nav_ground_400_rows,
        *q3_nav_ground_400_rows,
        *q25_nav_ground_800_rows,
        *q3_nav_ground_800_rows,
        *q25_nav_recovery_rows,
        *q3_nav_recovery_rows,
    ]
    if not all(_has_thinktag(row) for row in all_outputs):
        raise ValueError("paired output contains an assistant response without think tags")
    checks = {
        "base_rows_byte_semantic_preserved": True,
        "q25_q3_semantic_equal": True,
        "missing_images": max(q25["missing_images"], q3_report["missing_images"]),
        "tool_calls_parseable": bool(
            q25["tool_calls_parseable"] and q3_report["tool_calls_parseable"]
        ),
        "history_replay_failures": 0,
        "back_roundtrip_failures": 0,
        "noop_labeled_back": 0,
        "heldout_overlap": 0,
        "captioning_rows": 0,
        "all_assistant_thinktag": True,
        "grounding_no_exposure_repeats": True,
        "grounding_nested_support": True,
        "grounding_exact_per_env": True,
        "grounding_direct_contract": True,
        "grounding_page_element_diversity": True,
        "grounding_global_gold_balance_if_feasible": True,
        "recovery_rows_are_verifier_only": True,
        "recovery_intersection_reconciled": True,
    }
    if checks["missing_images"] != 0 or not checks["tool_calls_parseable"]:
        raise ValueError(f"paired output verification failed: {checks}")
    if recovery_rows:
        nav_recovery_variant: dict[str, Any] = {
            "available": True,
            "rows": 2768 + recovery_rows,
            "grounding_rows": 0,
            "recovery_rows": recovery_rows,
            "qwen25_path": str(q25_nav_recovery_output),
            "qwen25_sha256": hashlib.sha256(
                q25_nav_recovery_output.read_bytes()
            ).hexdigest(),
            "qwen3_path": str(q3_nav_recovery_output),
            "qwen3_sha256": hashlib.sha256(
                q3_nav_recovery_output.read_bytes()
            ).hexdigest(),
            "semantic_key_sha256": variant_semantic_sha["Nav+Recovery"],
        }
        nav_ground_recovery_variant: dict[str, Any] = {
            "available": True,
            "rows": total_rows,
            "grounding_rows": 800,
            "recovery_rows": recovery_rows,
            "qwen25_path": str(q25_output),
            "qwen25_sha256": q25_output_sha,
            "qwen3_path": str(q3_output),
            "qwen3_sha256": q3_output_sha,
            "semantic_key_sha256": full_semantic_sha,
        }
    else:
        unavailable_recovery_variant = {
            "available": False,
            "rows": 0,
            "grounding_rows": 0,
            "recovery_rows": 0,
            "reason": "no_verified_recovery_rows",
        }
        nav_recovery_variant = dict(unavailable_recovery_variant)
        nav_ground_recovery_variant = {
            **unavailable_recovery_variant,
            "grounding_rows": 800,
        }
    audit = {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "canonical": {
            "qwen25_path": str(qwen25_base),
            "qwen25_sha256": q25["base_sha256"],
            "qwen3_path": str(qwen3_base),
            "qwen3_sha256": q3_report["base_sha256"],
            "rows": 2768,
            "envs": 50,
            "tasks": 210,
            "semantic_key_sha256": CANONICAL_SEMANTIC_SHA256,
        },
        "outputs": {
            "qwen25_path": str(q25_output),
            "qwen25_sha256": q25_output_sha,
            "qwen3_path": str(q3_output),
            "qwen3_sha256": q3_output_sha,
            "rows": total_rows,
            "semantic_key_sha256": full_semantic_sha,
        },
        "variants": {
            "nav": {
                "available": True,
                "rows": 2768,
                "grounding_rows": 0,
                "recovery_rows": 0,
                "qwen25_path": str(qwen25_base),
                "qwen25_sha256": q25["base_sha256"],
                "qwen3_path": str(qwen3_base),
                "qwen3_sha256": q3_report["base_sha256"],
                "semantic_key_sha256": CANONICAL_SEMANTIC_SHA256,
            },
            "nav_ground_400": {
                "available": True,
                "rows": 2768 + 400,
                "grounding_rows": 400,
                "recovery_rows": 0,
                "qwen25_path": str(q25_nav_ground_400_output),
                "qwen25_sha256": hashlib.sha256(
                    q25_nav_ground_400_output.read_bytes()
                ).hexdigest(),
                "qwen3_path": str(q3_nav_ground_400_output),
                "qwen3_sha256": hashlib.sha256(
                    q3_nav_ground_400_output.read_bytes()
                ).hexdigest(),
                "semantic_key_sha256": variant_semantic_sha["Nav+Grounding-400"],
            },
            "nav_ground_800": {
                "available": True,
                "rows": expected_nav_ground_800_rows,
                "grounding_rows": 800,
                "recovery_rows": 0,
                "qwen25_path": str(q25_nav_ground_800_output),
                "qwen25_sha256": hashlib.sha256(
                    q25_nav_ground_800_output.read_bytes()
                ).hexdigest(),
                "qwen3_path": str(q3_nav_ground_800_output),
                "qwen3_sha256": hashlib.sha256(
                    q3_nav_ground_800_output.read_bytes()
                ).hexdigest(),
                "semantic_key_sha256": variant_semantic_sha["Nav+Grounding-800"],
            },
            "nav_recovery": nav_recovery_variant,
            "nav_ground_recovery": nav_ground_recovery_variant,
        },
        "counts": {
            "base_rows_preserved": 2768,
            "low_dose_grounding_rows": 400,
            "unique_grounding_rows": 800,
            "grounding_rows": 800,
            "recovery_rows": recovery_rows,
            "back_rows": back_rows,
            "total_rows": total_rows,
            "original_recovery_rows_by_family": {
                family: details["original_rows"]
                for family, details in recovery_reconciliation["families"].items()
            },
            "removed_recovery_rows_by_family": {
                family: details["removed_rows"]
                for family, details in recovery_reconciliation["families"].items()
            },
        },
        "recovery_reconciliation": recovery_reconciliation,
        "balance": {
            "envs": 50,
            "tasks": 210,
            "categories": {
                category: {
                    "envs": q25["category_envs"][category],
                    "tasks": q25["category_tasks"][category],
                }
                for category in sorted(q25["category_envs"])
            },
            "category_tasks": q25["category_tasks"],
            "low_grounding_per_env": LOW_DOSE_GROUNDING_PER_ENV,
            "high_grounding_per_env": HIGH_DOSE_GROUNDING_PER_ENV,
            "preferred_low_gold_per_env": LOW_DOSE_GROUNDING_PER_ENV // 2,
            "preferred_high_gold_per_env": HIGH_DOSE_GROUNDING_PER_ENV // 2,
            "low_gold_by_env": q25["grounding_low_gold_quotas"],
            "high_gold_by_env": q25["grounding_gold_quotas"],
            "gold_balance_contract": q25["grounding_gold_balance_contract"],
            "low_min_unique_pages_per_env": LOW_DOSE_MIN_PAGES_PER_ENV,
            "high_min_unique_pages_per_env": HIGH_DOSE_MIN_PAGES_PER_ENV,
            "low_grounding_category_rows": {
                category: count // 2
                for category, count in q25["grounding_category_rows"].items()
            },
            "high_grounding_category_rows": q25["grounding_category_rows"],
            "candidate_capacity_by_env": q25["grounding_capacity_by_env"],
            "selection_by_env": q25["grounding_selection_by_env"],
        },
        "checks": checks,
        "coordinate_space": {
            "qwen25": "absolute_1080x2400",
            "qwen3": "normalized_1000",
        },
        "selection": {
            "fixed_seed": seed,
            "grounding_policy": (
                "G400=8_unique_per_env(ranks_1_to_8);"
                "G800=16_unique_per_env(ranks_1_to_16);"
                "adaptive_per_env_gold_quotas+global_50/50_when_feasible;"
                "G400_proper_subset_of_G800;no_exposure_repeats;"
                "explicit_human_label+valid_bbox+click_only+task_reachable_in_app;"
                "focusable_input_fallback_only_when_primary_click_capacity_below_16;"
                "task_path_first_then_reachable_broadening_only_for_capacity_or_diversity"
            ),
            "recovery_policy": (
                "executed_counterfactual;one_event_per_task;exact_back_roundtrip;"
                "no_fabricated_minimum;actual_verified_count_reported_and_capped;"
                "paired_family_provenance_event_atomic_intersection;"
                "no_cross_family_synthesis"
            ),
        },
        "diagnostics": {"qwen25": q25, "qwen3": q3_report},
    }
    audit_path = output_root / "audit_manifest.json"
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True), encoding="utf-8")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen25-base", type=Path, required=True)
    parser.add_argument("--qwen3-base", type=Path, required=True)
    parser.add_argument("--env-root", type=Path, action="append", required=True)
    parser.add_argument("--heldout-root", type=Path, action="append", required=True)
    parser.add_argument(
        "--output-root", type=Path,
        default=Path("/data/appgen/sft_nav_ground_recovery_v2r4"),
    )
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    report = build_paired_datasets(
        qwen25_base=args.qwen25_base,
        qwen3_base=args.qwen3_base,
        env_roots=args.env_root,
        heldout_roots=args.heldout_root,
        output_root=args.output_root,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
