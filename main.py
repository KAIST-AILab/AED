"""CLI entrypoint.

Single config flow: read an app catalog, pick one or all apps, let the planner
expand each entry into a full app_config, then run the render pipeline.

    python main.py --app simpleshop
    python main.py --app-all --avg-elements-per-page 5

The catalog (default: `config/app_catalog.yaml`) holds app archetypes under a
shared `defaults` block (device, style_guide, difficulty). CLI flags
`--avg-elements-per-page / --task-count / --max-task-path` override the
catalog's difficulty on the fly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import secrets
import shutil
from pathlib import Path

import yaml

from src.catalog import build_seed, get_app, list_categories, load_catalog, category_slug
from src.difficulty import repair_difficulty_dict
from src.launcher import (
    apply_launcher_to_config_path,
    load_launcher_registry,
    normalize_difficulty_for_launcher,
    planner_difficulty_for_launcher,
    register_launcher_app,
)
from src.image_audit import audit_env_images_path
from src.pipeline import PipelineOptions, record_task_videos_for_output, run
from src.planner import plan_app_config_from_dict, plan_app_config_two_stage_from_dict
from src.simulator_audit import audit_ui_structure_path
from src.config_loader import load_config


def _slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", (name or "").lower()).strip("_")
    return s or "app"


def _unique_dir(parent: Path, base: str) -> Path:
    """Return parent/base, or parent/base_2, parent/base_3, ... if it exists."""
    candidate = parent / base
    i = 2
    while candidate.exists():
        candidate = parent / f"{base}_{i}"
        i += 1
    return candidate


def _pages_map(raw: dict) -> dict[str, dict]:
    pages = raw.get("pages") or {}
    if isinstance(pages, dict):
        return {str(k): v for k, v in pages.items() if isinstance(v, dict)}
    if isinstance(pages, list):
        out: dict[str, dict] = {}
        for page in pages:
            if isinstance(page, dict):
                pid = str(
                    page.get("id")
                    or page.get("page_id")
                    or page.get("semantic_id")
                    or ""
                )
                if pid:
                    out[pid] = page
        return out
    return {}


def _page_lookup(raw: dict, pid: str) -> dict | None:
    return _pages_map(raw).get(str(pid))


# Strict-audit issues that are REALISM/QUALITY only — the agent can still reach
# and complete the task, the env is just less polished. These must NOT discard
# the whole env (which makes hard long-path envs fail to generate at all); they
# are logged and the env is kept. Everything NOT listed here stays FATAL:
# reachability (no pages / missing root / unreachable / missing target pages /
# empty bbox) and difficulty exactness (action cost mismatch, task_count, path
# length) — those genuinely break task validity and must abort.
_NONFATAL_AUDIT_SUBSTRINGS = (
    "invalid mobile app text",
    "contradictory page state",
    "ambiguous mobile action graph",
    "invalid mobile transition semantics",
    "invalid mobile scroll semantics",
    "invalid mobile interaction grammar",
    "invalid mobile date-picker semantics",
    "transition changes screen context",
    "scroll_find transition navigates directly",
    "dropdowns with generic/missing semantic options",
    "visible actionable layout elements without simulator transition",
    "visible elements/page",       # density (realism knob, not difficulty axis)
    "bbox average",                # density
    "outside integer target bin",  # density
    "all tasks are tap-only",      # action diversity (realism)
)


def _is_nonfatal_audit_issue(issue: str) -> bool:
    s = str(issue).lower()
    return any(sub in s for sub in _NONFATAL_AUDIT_SUBSTRINGS)


def _find_source_element(page: dict, dst: str, action: str | None = None) -> dict | None:
    for el in page.get("elements") or []:
        if not isinstance(el, dict):
            continue
        targets = [
            el.get("target"),
            el.get("target_page"),
            el.get("fallback_target"),
            el.get("fallback_page"),
            el.get("toggle_off_target"),
        ]
        if str(dst) not in {str(t) for t in targets if t}:
            continue
        if action and str(el.get("type") or "tap").lower() != action:
            continue
        return el
    return None


_STATE_TOKENS = {
    "active",
    "accepted",
    "checked",
    "disabled",
    "enabled",
    "included",
    "inactive",
    "off",
    "on",
    "selected",
    "unchecked",
}


def _element_visible_text(el: dict) -> str:
    parts: list[str] = []
    for key in (
        "label",
        "text",
        "title",
        "subtitle",
        "description",
        "value",
        "match",
        "placeholder",
        "accessibility_label",
        "aria_label",
    ):
        val = el.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(val)
    return " ".join(parts)


def _is_state_bearing_display(el: dict) -> bool:
    if str(el.get("type") or "").lower() != "display":
        return False
    toks = set(re.findall(r"[a-z0-9_]+", _element_visible_text(el).lower()))
    return bool(toks & _STATE_TOKENS)


def _repair_same_screen_action(raw: dict, action: str, src: str, dst: str) -> bool:
    src_page = _page_lookup(raw, src)
    dst_page = _page_lookup(raw, dst)
    if not src_page or not dst_page:
        return False
    el = _find_source_element(src_page, dst, action) or _find_source_element(src_page, dst)
    acted_id = str((el or {}).get("id") or "")
    label = str((el or {}).get("label") or (el or {}).get("id") or action).strip()
    match = str((el or {}).get("match") or (el or {}).get("value") or "").strip()
    src_name = str(src_page.get("name") or src_page.get("page_name") or src).strip()
    dst_page["name"] = src_name
    dst_page["page_name"] = src_name
    dst_elements = dst_page.setdefault("elements", [])
    if not isinstance(dst_elements, list):
        dst_elements = []
        dst_page["elements"] = dst_elements
    if action in {"dropdown", "toggle", "checkbox"}:
        # State-bearing display rows are not neutral context on same-screen
        # deltas. Keeping old "Disabled/Unchecked/Off" evidence beside the
        # updated control creates contradictory task state.
        dst_elements[:] = [
            item
            for item in dst_elements
            if not (isinstance(item, dict) and _is_state_bearing_display(item))
        ]
    existing_ids = {
        str(item.get("id") or "")
        for item in dst_elements
        if isinstance(item, dict)
    }
    context_elements: list[dict] = []
    for src_el in src_page.get("elements") or []:
        if not isinstance(src_el, dict):
            continue
        src_id = str(src_el.get("id") or "")
        src_type = str(src_el.get("type") or "").lower()
        if not src_id or src_id == acted_id or src_id in existing_ids:
            continue
        if src_type in {"press_back", "press_home", "press_enter"}:
            continue
        if src_id.startswith("density_evidence_") or src_id.startswith("advance_to_"):
            continue
        low_id = src_id.lower()
        if action == "dropdown" and any(
            token in low_id
            for token in ("opt_", "option_", "menu_opt", "menu_item", "dropdown_option")
        ):
            continue
        if src_type != "display":
            continue
        if action in {"dropdown", "toggle", "checkbox"} and _is_state_bearing_display(src_el):
            continue
        context_elements.append(dict(src_el))
        existing_ids.add(src_id)
    if context_elements:
        insert_at = 1 if dst_elements and str((dst_elements[0] or {}).get("type") or "").lower() in {
            "press_back", "press_home", "press_enter",
        } else 0
        dst_elements[insert_at:insert_at] = context_elements
    state_bits = [f"{label} applied"]
    if match:
        state_bits.append(f"value {match!r} visible")
    if action == "toggle":
        state_bits.append("toggle state visible")
    elif action == "checkbox":
        state_bits.append("checkbox state visible")
    elif action == "dropdown":
        state_bits.append("selected option retained")
    src_role = str(src_page.get("role") or src_page.get("description") or "").strip()
    pre_bits = []
    if action == "checkbox":
        pre_bits.append("render this checkbox unchecked before the current action")
    elif action == "toggle":
        pre_bits.append("render this switch before the current flip")
    elif action == "dropdown":
        pre_bits.append("render this dropdown collapsed before the current selection")
    if match:
        pre_bits.append(f"do not show {match!r} as already newly applied on the source page")
    source_contract = (
        f"Source state before {action} - {label} is the current Required "
        "control to operate; "
        + "; ".join(pre_bits)
        + ". The target page carries the post-action state."
    )
    if source_contract not in src_role:
        src_page["role"] = f"{source_contract} {src_role}".strip()
    role = str(dst_page.get("role") or dst_page.get("description") or "").strip()
    contract = (
        f"Same-screen state after {action} - "
        + "; ".join(state_bits)
        + ". Preserve the same screen, entity, page title, surrounding controls, "
          "and workflow context."
          " Do not show stale opposite state labels from before the action; "
          "replace old state evidence with the updated value only."
    )
    context_ids = [str(item.get("id")) for item in context_elements if item.get("id")]
    if context_ids:
        contract += (
            " Required preserved context element ids: "
            + ", ".join(context_ids[:8])
            + "."
        )
    dst_page["role"] = f"{contract} {role}".strip()
    return True


def _repair_contradictory_page_state(raw: dict, pid: str) -> int:
    page = _page_lookup(raw, pid)
    if not page:
        return 0
    elements = page.get("elements") or []
    if not isinstance(elements, list):
        return 0
    before = len(elements)
    page["elements"] = [
        item
        for item in elements
        if not (isinstance(item, dict) and _is_state_bearing_display(item))
    ]
    removed = before - len(page["elements"])
    role = str(page.get("role") or page.get("description") or "").strip()
    contract = (
        "Render exactly one current value for each toggle, checkbox, dropdown, "
        "or status-bearing control on this page. Do not include stale opposite "
        "state evidence such as both On and Off, Enabled and Disabled, or "
        "Checked and Unchecked for the same entity."
    )
    page["role"] = f"{contract} {role}".strip()
    return removed or 1


def _repair_dropdown_semantics(raw: dict, refs: list[str]) -> int:
    fixed = 0
    pages = _pages_map(raw)
    for ref in refs:
        if ":" not in ref:
            continue
        pid, eid = ref.split(":", 1)
        page = pages.get(pid)
        if not page:
            continue
        for el in page.get("elements") or []:
            if not isinstance(el, dict) or str(el.get("id")) != eid:
                continue
            if str(el.get("type") or "").lower() != "dropdown":
                continue
            label = str(el.get("label") or eid).strip()
            current = str(el.get("match") or "").strip()
            if not current or current.lower() in {
                "option a", "option b", "option c", "option d",
                "result a", "result b", "item 1", "item 2",
            }:
                el["match"] = label
            options = el.get("options") or el.get("dropdown_options")
            if not isinstance(options, list) or not options:
                el["options"] = [el["match"], f"Other {label}", f"Default {label}"]
            fixed += 1
    return fixed


def _repair_terminal_pages(raw: dict, task_ids: list[str]) -> int:
    fixed = 0
    pages = _pages_map(raw)
    tasks = raw.get("tasks") or []
    wanted = set(task_ids)
    for task in tasks:
        if not isinstance(task, dict):
            continue
        tid = str(task.get("id") or "")
        if wanted and tid not in wanted:
            continue
        path = task.get("path") or task.get("path_semantic") or []
        if not isinstance(path, list) or not path:
            continue
        terminal = str(path[-1])
        page = pages.get(terminal)
        if not page:
            continue
        proof = ""
        ledger = task.get("state_ledger")
        if isinstance(ledger, dict):
            proof = str(ledger.get("terminal_proof") or "").strip()
        desc = str(task.get("description") or tid).strip()
        name = str(page.get("name") or page.get("page_name") or terminal).strip()
        if not re.search(
            r"\b(confirm|confirmation|success|saved|complete|completed|review|summary|result|updated|created|added|detail)\b",
            name,
            re.I,
        ):
            name = f"{name} Confirmation"
        page["name"] = name
        page["page_name"] = name
        role = str(page.get("role") or page.get("description") or "").strip()
        contract = (
            f"Terminal confirmation state for task {tid}: {desc}. "
            f"Show clear saved, completed, reviewed, or result evidence. "
            f"{proof}"
        ).strip()
        if not re.search(
            r"\b(confirm|confirmation|success|saved|complete|completed|review|summary|result|updated|created|added)\b",
            role,
            re.I,
        ):
            page["role"] = f"{contract} {role}".strip()
        fixed += 1
    return fixed


def _repair_missing_transition_targets(raw: dict, refs: list[str]) -> int:
    pages = raw.setdefault("pages", {})
    if not isinstance(pages, dict):
        return 0
    fixed = 0
    for ref in refs:
        if "->" not in ref:
            continue
        _src, dst = ref.split("->", 1)
        dst = dst.strip()
        if dst and dst not in pages:
            pages[dst] = {
                "name": f"{dst.replace('_', ' ').title()} Result",
                "role": "Generated local result page preserving the current workflow context.",
                "elements": [],
            }
            fixed += 1
    return fixed


def _edge_action(raw: dict, src: str, dst: str) -> str:
    for edge in raw.get("edges") or []:
        if not isinstance(edge, dict):
            continue
        if edge.get("from") == src and edge.get("to") == dst:
            return str(edge.get("action") or "tap").strip().lower() or "tap"
    return "tap"


def _visible_repair_label(dst: str, action: str) -> str:
    words = re.sub(r"[^a-z0-9]+", " ", dst.lower()).strip().split()
    words = [w for w in words if w not in {"view", "screen", "state", "page"}]
    base = " ".join(words[-4:]).title() or "Continue"
    if action in {"input", "type", "text_input"}:
        return f"Enter {base}"
    if action == "dropdown":
        return f"Choose {base}"
    if action == "scroll_find":
        return f"Find {base}"
    if action == "toggle":
        return f"Toggle {base}"
    if action == "checkbox":
        return f"Confirm {base}"
    return base


def _upsert_edge_control(raw: dict, src: str, dst: str) -> bool:
    page = _page_lookup(raw, src)
    if not page:
        return False
    elements = page.setdefault("elements", [])
    if not isinstance(elements, list):
        elements = []
        page["elements"] = elements
    action = _edge_action(raw, src, dst)
    for el in elements:
        if (
            isinstance(el, dict)
            and el.get("target") == dst
            and str(el.get("type") or "tap").lower() == action
        ):
            el["label"] = str(el.get("label") or _visible_repair_label(dst, action))
            return True
    eid_base = re.sub(r"[^a-z0-9_]+", "_", f"repair_{action}_{dst}".lower()).strip("_")
    used = {str(el.get("id") or "") for el in elements if isinstance(el, dict)}
    eid = eid_base[:64] or f"repair_{len(elements) + 1}"
    i = 2
    while eid in used:
        eid = f"{eid_base[:56]}_{i}"
        i += 1
    new_el: dict[str, object] = {
        "id": eid,
        "label": _visible_repair_label(dst, action),
        "type": "input" if action in {"type", "text_input"} else action,
        "target": dst,
        "audit_repair": True,
    }
    if action in {"input", "type", "text_input"}:
        new_el["match"] = _visible_repair_label(dst, action).replace("Enter ", "") or "Updated value"
    elif action == "dropdown":
        match = _visible_repair_label(dst, action).replace("Choose ", "") or "Selected"
        new_el["match"] = match
        new_el["options"] = [match, f"Other {match}", f"Default {match}"]
    elif action == "scroll_find":
        new_el["match"] = _visible_repair_label(dst, action).replace("Find ", "") or "Target item"
    elements.append(new_el)
    return True


def _task_predecessors(raw: dict) -> dict[str, set[str]]:
    preds: dict[str, set[str]] = {}
    for task in raw.get("tasks") or []:
        if not isinstance(task, dict):
            continue
        path = task.get("path") or task.get("path_semantic") or []
        if not isinstance(path, list):
            continue
        for src, dst in zip(path, path[1:]):
            if isinstance(src, str) and isinstance(dst, str):
                preds.setdefault(dst, set()).add(src)
    return preds


def _repair_unreachable_pages(raw: dict, page_ids: list[str]) -> int:
    preds = _task_predecessors(raw)
    fixed = 0
    for dst in page_ids:
        if not _page_lookup(raw, dst):
            continue
        for src in sorted(preds.get(dst) or []):
            if _upsert_edge_control(raw, src, dst):
                fixed += 1
    return fixed


def _repair_no_action_pages(raw: dict, page_ids: list[str]) -> int:
    pages = _pages_map(raw)
    app = raw.get("app") if isinstance(raw.get("app"), dict) else {}
    root = str((app or {}).get("root_page") or "")
    fixed = 0
    for pid in page_ids:
        page = pages.get(pid)
        if not page:
            continue
        elements = page.setdefault("elements", [])
        if not isinstance(elements, list):
            elements = []
            page["elements"] = elements
        target = root if root and root != pid else None
        has_nav = any(
            isinstance(el, dict)
            and str(el.get("type") or "").lower() in {"press_back", "tap"}
            and (el.get("target") or target)
            for el in elements
        )
        if has_nav:
            continue
        elements.insert(0, {
            "id": "back",
            "label": "Back",
            "type": "press_back",
            "target": target,
            "audit_repair": True,
        })
        fixed += 1
    return fixed


def _rendered_page_id_map(ui_path: Path) -> dict[str, str]:
    try:
        ui = json.loads(ui_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    pages = ui.get("pages") if isinstance(ui, dict) else {}
    if not isinstance(pages, dict):
        return {}
    out: dict[str, str] = {}
    for rendered_id, page in pages.items():
        if not isinstance(page, dict):
            continue
        semantic = str(
            page.get("semantic_id")
            or page.get("id")
            or page.get("page_semantic")
            or ""
        ).strip()
        if semantic:
            out[str(rendered_id)] = semantic
    return out


def _repair_config_for_simulator_audit(
    config_path: Path,
    report: dict,
    *,
    ui_path: Path | None = None,
    affected_pages: set[str] | None = None,
) -> list[str]:
    """Patch only the audited local defects in the planner YAML.

    This avoids throwing away a full two-stage generation when strict audit
    identifies a bounded page/edge/task defect after rendering.
    """
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        return []
    rendered_to_semantic = _rendered_page_id_map(ui_path) if ui_path else {}
    def _cfg_pid(pid: str) -> str:
        return rendered_to_semantic.get(pid, pid)

    repairs: list[str] = []
    for issue in report.get("issues") or []:
        text = str(issue)
        for action, src, dst in re.findall(
            r"\b(dropdown|toggle|checkbox) transition changes screen context "
            r"instead of in-place state: ([A-Za-z0-9_./:-]+)->([A-Za-z0-9_./:-]+)",
            text,
        ):
            cfg_src = _cfg_pid(src)
            cfg_dst = _cfg_pid(dst)
            if _repair_same_screen_action(raw, action, cfg_src, cfg_dst):
                repairs.append(f"same-screen {action} {cfg_src}->{cfg_dst}")
                if affected_pages is not None:
                    affected_pages.update({cfg_src, cfg_dst})
        if text.startswith("task reality weak:"):
            task_ids = re.findall(r"'([^']+)'", text)
            if affected_pages is not None:
                for task in raw.get("tasks") or []:
                    if not isinstance(task, dict):
                        continue
                    if str(task.get("id") or "") not in set(task_ids):
                        continue
                    path = task.get("path") or task.get("path_semantic") or []
                    if isinstance(path, list) and path:
                        affected_pages.add(str(path[-1]))
            n = _repair_terminal_pages(raw, task_ids)
            if n:
                repairs.append(f"terminal proof pages={n}")
        if text.startswith("dropdowns with generic/missing semantic options:"):
            refs = re.findall(r"([A-Za-z0-9_./:-]+:[A-Za-z0-9_./:-]+)", text)
            if affected_pages is not None:
                affected_pages.update(_cfg_pid(ref.split(":", 1)[0]) for ref in refs)
            n = _repair_dropdown_semantics(raw, refs)
            if n:
                repairs.append(f"dropdown semantics={n}")
        if text.startswith("contradictory page state:"):
            page_ids = [
                _cfg_pid(pid)
                for pid in re.findall(r"\b(page_[0-9]+|[A-Za-z][A-Za-z0-9_./:-]*)\s*:", text)
            ]
            fixed = 0
            for pid in page_ids:
                if _repair_contradictory_page_state(raw, pid):
                    fixed += 1
                    if affected_pages is not None:
                        affected_pages.add(pid)
            if fixed:
                repairs.append(f"state contradictions={fixed}")
        if text.startswith("transitions target missing pages:"):
            refs = re.findall(r"([A-Za-z0-9_./:-]+->[A-Za-z0-9_./:-]+)", text)
            if affected_pages is not None:
                for ref in refs:
                    src, _dst = ref.split("->", 1)
                    affected_pages.add(_cfg_pid(src))
            n = _repair_missing_transition_targets(raw, refs)
            if n:
                repairs.append(f"missing targets={n}")
        if text.startswith("unreachable pages from root:") or text.startswith("task path pages unreachable from root:"):
            page_ids = [_cfg_pid(pid) for pid in re.findall(r"'([^']+)'", text)]
            if affected_pages is not None:
                preds = _task_predecessors(raw)
                for pid in page_ids:
                    affected_pages.update(preds.get(pid) or [])
            n = _repair_unreachable_pages(raw, page_ids)
            if n:
                repairs.append(f"unreachable task edges={n}")
        if text.startswith("target-app page(s) with no actionable elements:"):
            page_ids = [_cfg_pid(pid) for pid in re.findall(r"'([^']+)'", text)]
            if affected_pages is not None:
                affected_pages.update(page_ids)
            n = _repair_no_action_pages(raw, page_ids)
            if n:
                repairs.append(f"dead pages nav={n}")
        if text.startswith("ambiguous mobile action graph:"):
            # Two+ controls on the same source page perform the SAME hop
            # (e.g. a back arrow AND a bottom-nav tab both → home). A skeleton
            # edge is one user action: keep the first listed control, drop the
            # duplicates on that page, then re-render only that page.
            m = re.search(
                r"ambiguous mobile action graph:\s*([A-Za-z0-9_./:-]+)->", text,
            )
            ctrl_ids = re.findall(r"\('([^']+)',\s*'[^']*'\)", text)
            if m and len(ctrl_ids) > 1:
                src_pid = _cfg_pid(m.group(1))
                page = _page_lookup(raw, src_pid)
                els = page.get("elements") if isinstance(page, dict) else None
                if isinstance(els, list):
                    drop = set(ctrl_ids[1:])  # keep first, drop duplicate hops
                    before = len(els)
                    page["elements"] = [
                        el for el in els
                        if not (isinstance(el, dict)
                                and str(el.get("id") or "") in drop)
                    ]
                    n = before - len(page["elements"])
                    if n:
                        repairs.append(f"dedupe hop controls {src_pid}=-{n}")
                        if affected_pages is not None:
                            affected_pages.add(src_pid)
    if repairs:
        config_path.write_text(
            yaml.safe_dump(raw, sort_keys=False, allow_unicode=False),
            encoding="utf-8",
        )
    return repairs


def _invalidate_repaired_html(
    output_dir: Path,
    ui_path: Path,
    affected_pages: set[str],
) -> list[str]:
    """Remove cached HTML only for pages touched by audit repair.

    ``PipelineOptions.reuse_existing_html`` then lets the rerun reuse every
    untouched page HTML while regenerating the local repaired pages plus all
    derived screenshots/ui_structure/task overlays.
    """
    if not affected_pages:
        return []
    rendered_to_semantic = _rendered_page_id_map(ui_path)
    semantic_to_rendered = {sem: rid for rid, sem in rendered_to_semantic.items()}
    removed: list[str] = []
    html_dir = output_dir / "html"
    for sem in sorted(affected_pages):
        rendered = semantic_to_rendered.get(sem)
        if not rendered:
            continue
        html_path = html_dir / f"{rendered}.html"
        if html_path.exists():
            html_path.unlink()
            removed.append(f"{sem}({rendered})")
    return removed


def _image_audit_affected_pages(
    image_report: dict,
    ui_path: Path,
) -> set[str]:
    rendered_to_semantic = _rendered_page_id_map(ui_path)
    affected: set[str] = set()
    for page in image_report.get("bad_pages") or []:
        if not isinstance(page, dict):
            continue
        rendered_id = str(page.get("page_id") or "").strip()
        if not rendered_id:
            continue
        affected.add(rendered_to_semantic.get(rendered_id, rendered_id))
    return affected


def _category_seed(base_seed: int, slug: str) -> int:
    raw = f"{base_seed}:{slug}".encode("utf-8")
    digest = hashlib.sha256(raw).digest()
    return (int.from_bytes(digest[:4], "big") % 2147483647) or 1


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--catalog", type=Path,
                   default=Path("config/app_catalog.yaml"),
                   help="app catalog yaml (default: config/app_catalog.yaml)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--category", "--app", dest="category", type=str,
                   help="catalog category to render (e.g. books_and_reference, shopping)")
    g.add_argument("--all", "--app-all", dest="all", action="store_true",
                   help="iterate every category in the catalog")
    # Curriculum overrides — any of these override the catalog default
    # difficulty on the fly, so you don't need to edit the catalog file.
    p.add_argument("--avg-elements-per-page", type=int, default=None,
                   help="target average elements per page (page density)")
    p.add_argument("--task-count",    type=int, default=None,
                   help="override number of tasks to plan")
    p.add_argument("--max-task-path", type=int, default=None,
                   help="max page ids in a task path")
    p.add_argument("--parametric-variants", type=int, default=0,
                   help="number of parametric task variants per task (0=disabled)")
    p.add_argument("--prompt", type=Path, default=Path("prompts/page_prompt.txt"),
                   help="per-page HTML prompt template")
    p.add_argument("--planner-prompt", type=Path,
                   default=Path("prompts/planner_prompt.txt"),
                   help="planner prompt template")
    p.add_argument("--two-stage", action="store_true",
                   help="use skeleton-first planner: Stage A pages/edges/tasks, "
                        "Stage B elements, then merge")
    p.add_argument("--skeleton-prompt", type=Path,
                   default=Path("prompts/planner_prompt_skeleton.txt"),
                   help="Stage A skeleton prompt template (--two-stage)")
    p.add_argument("--elements-prompt", type=Path,
                   default=Path("prompts/planner_prompt_elements.txt"),
                   help="Stage B element-fill prompt template (--two-stage)")
    p.add_argument("--out",    type=Path, default=Path("output"))
    p.add_argument("--model",  type=str,  default="gemini-3-flash-preview")
    p.add_argument("--planner-model", type=str, default=None,
                   help="LLM for planner graph generation (default: same as --model)")
    p.add_argument("--workers", type=int, default=10,
                   help="parallel LLM calls for per-page HTML")
    p.add_argument("--seed", type=int, default=None,
                   help="optional run seed; same category+difficulty+seed "
                        "reproduces the same variant skeleton")
    p.add_argument("--temperature", type=float, default=1.0,
                   help="LLM sampling temperature for planner/pipeline calls "
                        "(default 1.0)")
    p.add_argument("--verifier-prompt", type=Path,
                   default=Path("prompts/verifier_prompt.txt"),
                   help="semantic label↔target verifier rubric")
    p.add_argument("--no-verify", action="store_true",
                   help="skip the semantic LLM verifier after planning")
    p.add_argument("--verifier-model", type=str, default=None,
                   help="LLM for the semantic verifier (default: same as --model)")
    p.add_argument("--verifier-retries", type=int, default=2,
                   help="re-prompt the planner up to N times when the verifier fails")
    p.add_argument("--max-category-retries", type=int, default=6,
                   help="generation attempts per category before failing")
    p.add_argument("--task-mode",
                   choices=["reuse", "invent", "mix"], default=None,
                   help="how to mix catalog tasks with invented tasks "
                        "(default: random per run)")
    p.add_argument("--apps-per-category", type=int, default=1,
                   help="number of apps to generate per category (skip if already met)")
    p.add_argument("--launcher", choices=["none", "direct", "drawer", "open_app", "auto"],
                   default="none",
                   help="prepend phone launcher pages to every task path. "
                        "'drawer' creates phone_home -> app_drawer -> app; "
                        "'open_app' uses a high-level open_app action; "
                        "'direct' is a legacy alias for open_app; "
                        "'auto' picks drawer or open_app per generated app.")
    p.add_argument("--strict-difficulty", action="store_true",
                   help="fail the app before rendering if final task_count or "
                        "max_task_path/horizon band is not respected")
    p.add_argument("--launcher-registry", type=Path, default=None,
                   help="shared installed-app registry for launcher/app drawer")
    p.add_argument("--record-task-video", action="store_true",
                   help="record Playwright webm videos for each generated task path")
    return p.parse_args()


def _difficulty_override(args: argparse.Namespace) -> dict:
    out: dict = {}
    if args.avg_elements_per_page is not None: out["avg_elements_per_page"] = args.avg_elements_per_page
    if args.task_count            is not None: out["task_count"]            = args.task_count
    if args.max_task_path         is not None: out["max_task_path"]         = args.max_task_path
    return out


def _hard_semantic_mismatches(verdict: dict) -> list[dict]:
    """Use the structured severity field from the verifier LLM."""
    hard: list[dict] = []
    for row in verdict.get("mismatches") or []:
        severity = str(row.get("severity", "critical")).lower()
        if severity == "critical":
            hard.append(row)
    return hard


def _config_action_cost(action: str) -> int:
    action = str(action or "tap").strip().lower()
    if action in {"input", "type", "text_input"}:
        return 3
    if action in {"dropdown", "scroll_find"}:
        return 2
    return 1


def _norm_title(value) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()


def _same_screen_state_ok(src_page: dict, dst_page: dict) -> bool:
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
    if src_id and dst_id and (dst_id == src_id or dst_id.startswith(src_id + " ")):
        return True
    src_name = _norm_title(src_page.get("name"))
    dst_name = _norm_title(dst_page.get("name"))
    dst_role = str(dst_page.get("role") or "").lower()
    return (
        bool(src_name and src_name == dst_name)
        or "same-screen" in dst_role
        or "same screen" in dst_role
        or "preserve the previous page title" in dst_role
    )


def _edge_for_hop(page: dict, dst: str) -> dict | None:
    for el in page.get("elements") or []:
        if not isinstance(el, dict):
            continue
        if el.get("target") == dst:
            return el
        if el.get("fallback_target") == dst:
            return el
        if el.get("toggle_off_target") == dst:
            return el
    return None


def _raw_edge_actions(raw: dict) -> dict[tuple[str, str], str]:
    out: dict[tuple[str, str], str] = {}
    for edge in raw.get("edges") or []:
        if not isinstance(edge, dict):
            continue
        src = edge.get("from")
        dst = edge.get("to")
        action = str(edge.get("action") or "").strip().lower()
        if isinstance(src, str) and isinstance(dst, str) and action:
            out[(src, dst)] = action
    return out


def _task_start_policy(raw: dict) -> str:
    policy = str(
        ((raw.get("app") or {}).get("task_start_policy"))
        or raw.get("task_start_policy")
        or "reachable"
    ).strip().lower()
    return policy if policy in {"root", "reachable"} else "reachable"


def _reachable_config_pages(pages: dict, root: str) -> set[str]:
    if not root or root not in pages:
        return set()
    reachable: set[str] = {root}
    frontier = [root]
    while frontier:
        cur = frontier.pop()
        for el in pages.get(cur, {}).get("elements") or []:
            if not isinstance(el, dict):
                continue
            for key in ("target", "fallback_target", "toggle_off_target"):
                dst = el.get(key)
                if isinstance(dst, str) and dst in pages and dst not in reachable:
                    reachable.add(dst)
                    frontier.append(dst)
    return reachable


def preflight_config_path(
    config_path: Path,
    *,
    expected_difficulty: dict,
) -> dict:
    """Cheap config-level gate before rendering HTML/images.

    Final audits still run on ui_structure screenshots. This preflight catches
    deterministic failures that are already visible in app_config.yaml so an
    app can retry before expensive rendering/page LLM work.
    """
    cfg = load_config(config_path)
    pages = cfg.pages
    tasks = cfg.tasks
    app = cfg.raw.get("app") or {}
    root = app.get("root_page") or cfg.root_page
    start_policy = _task_start_policy(cfg.raw)
    reachable_pages = _reachable_config_pages(pages, root)
    diff = repair_difficulty_dict(expected_difficulty)
    raw_edge_actions = _raw_edge_actions(cfg.raw)
    target_tasks = int(diff["task_count"])
    target_cost = int(diff["max_task_path"])
    issues: list[str] = []

    if len(tasks) != target_tasks:
        issues.append(f"task_count {len(tasks)} != target {target_tasks}")
    if root not in pages:
        issues.append(f"root_page {root!r} missing from pages")

    _launcher_pages = {"phone_home", "app_drawer"}
    for task in tasks:
        tid = task.get("id") or "?"
        full_path = list(task.get("path") or [])
        # Contract (same as launcher.py:_validate_strict_difficulty):
        # launcher hops count for CONNECTIVITY and START checks (the episode
        # really does begin on phone_home), but are EXCLUDED from the strict
        # action-cost target, which budgets the in-app workflow only.
        path = list(full_path)
        while path and path[0] in _launcher_pages:
            path.pop(0)
        if len(full_path) < 2 or len(path) < 2:
            issues.append(f"{tid}: path too short")
            continue
        if start_policy == "root" and full_path[0] != root:
            issues.append(f"{tid}: starts at {full_path[0]!r}, not root {root!r}")
        elif start_policy == "reachable" and full_path[0] not in reachable_pages:
            issues.append(
                f"{tid}: starts at unreachable page {full_path[0]!r} "
                f"from root {root!r}"
            )
        missing = [pid for pid in full_path if pid not in pages]
        if missing:
            issues.append(f"{tid}: missing page(s) {missing[:4]}")
            continue
        action_types: list[str] = []
        cost = 0
        seen_hops: set[tuple[str, str]] = set()
        for src, dst in zip(path, path[1:]):
            hop = (src, dst)
            if hop in seen_hops:
                issues.append(f"{tid}: repeated hop {src}->{dst}")
                break
            seen_hops.add(hop)
            edge_action = raw_edge_actions.get((src, dst))
            edge = _edge_for_hop(pages[src], dst)
            if edge is None and edge_action is None:
                issues.append(f"{tid}: disconnected hop {src}->{dst}")
                break
            action = edge_action or str(edge.get("type") or "tap").lower()
            action_types.append(action)
            cost += _config_action_cost(action)
            if action in {"dropdown", "toggle", "checkbox"}:
                if not _same_screen_state_ok(pages[src], pages[dst]):
                    issues.append(
                        f"{tid}: {action} hop changes screen context "
                        f"{src}->{dst}"
                    )
                    break
        else:
            if cost != target_cost:
                issues.append(f"{tid}: action cost {cost} != target {target_cost}")

    return {
        "ok": not issues,
        "issues": issues,
        "n_pages": len(pages),
        "n_tasks": len(tasks),
        "difficulty": diff,
        "root_page": root,
        "task_start_policy": start_policy,
    }


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    snap = args.out / "_prompts"
    snap.mkdir(parents=True, exist_ok=True)
    snap_targets = [args.prompt, args.verifier_prompt]
    if args.two_stage:
        snap_targets.extend([args.skeleton_prompt, args.elements_prompt])
    else:
        snap_targets.append(args.planner_prompt)
    for src in snap_targets:
        if src and Path(src).is_file():
            shutil.copy2(src, snap / Path(src).name)

    catalog = load_catalog(args.catalog)
    if args.all:
        slugs = list_categories(catalog)
    else:
        slugs = [category_slug(get_app(catalog, args.category))]
    override = _difficulty_override(args)
    requested_difficulty = repair_difficulty_dict(
        override or (catalog.get("defaults", {}) or {}).get("difficulty")
    )
    budget_launcher_mode = "drawer" if args.launcher == "auto" else args.launcher
    final_difficulty = normalize_difficulty_for_launcher(
        requested_difficulty,
        budget_launcher_mode,
    )
    if final_difficulty != requested_difficulty:
        print(
            f"[main] adjusted difficulty for launcher={args.launcher}: "
            f"{requested_difficulty} -> {final_difficulty}"
        )
    run_seed = args.seed if args.seed is not None else secrets.randbelow(2**31 - 1)

    category_names = [get_app(catalog, s).get("category_name", s) for s in slugs]
    print(f"[main] catalog run ({len(slugs)}): {category_names}")
    print(f"[main] run seed: {run_seed}")

    succeeded: list[str] = []
    failed: list[tuple[str, str]] = []
    for slug in slugs:
        entry = get_app(catalog, slug)
        label = entry.get("category_name", slug)
        category_root = args.out / slug
        category_root.mkdir(parents=True, exist_ok=True)

        print(f"\n[main] ── {label} ──")

        # Skip categories that already have enough completed apps.
        existing = [
            d for d in category_root.iterdir()
            if d.is_dir()
            and not d.name.startswith("_staging")
            and not d.name.startswith(".")
            and (d / "ui_structure.json").is_file()
        ]
        if len(existing) >= args.apps_per_category:
            print(f"[main] skipping {label} — already has "
                  f"{len(existing)}/{args.apps_per_category}: "
                  f"{[d.name for d in existing]}")
            succeeded.append(f"{label} → {existing[0].name} (cached)")
            continue

        max_category_retries = max(1, int(args.max_category_retries))
        gen_ok = False
        previous_graph_hint: str | None = None
        for retry_idx in range(max_category_retries):
            staging = _unique_dir(category_root, ".staging")
            staging.mkdir(parents=True, exist_ok=True)
            try:
                variant_seed = _category_seed(run_seed + retry_idx, slug)
                if args.launcher == "auto":
                    # Auto = per-app random launch method without a visible
                    # target app icon on the root page. Seeded for
                    # reproducibility.
                    resolved_launcher = random.Random(variant_seed).choice(
                        ["drawer", "open_app"])
                else:
                    resolved_launcher = args.launcher
                # Plan the in-app body with launcher hops reserved. The
                # skeleton prompt now uses root-start tasks so drawer/home
                # pages become part of the actual episode, not merely
                # reachable chrome outside the task path.
                # Two-stage matches train_swift: the planner gets the FULL
                # difficulty (launcher pages are outside the in-app path the
                # strict validator counts), otherwise planning 17 yields 15
                # in-app and strict validation always fails by launcher cost.
                planner_override = (
                    final_difficulty
                    if args.two_stage
                    else planner_difficulty_for_launcher(
                        final_difficulty,
                        resolved_launcher,
                    )
                )
                seed = build_seed(
                    catalog, slug,
                    difficulty_override=planner_override,
                    task_mode=args.task_mode,
                    variant_seed=variant_seed,
                )
                planner_model = args.planner_model or args.model
                if args.two_stage:
                    config_path = plan_app_config_two_stage_from_dict(
                        seed=seed,
                        skeleton_template=args.skeleton_prompt,
                        elements_template=args.elements_prompt,
                        out_path=staging / "app_config.generated.yaml",
                        model=planner_model,
                        llm_seed=variant_seed,
                        temperature=args.temperature,
                    )
                else:
                    config_path = plan_app_config_from_dict(
                        seed=seed,
                        template_path=args.planner_prompt,
                        out_path=staging / "app_config.generated.yaml",
                        model=planner_model,
                        verifier_template=args.verifier_prompt,
                        verifier_model=args.verifier_model,
                        verifier_retries=args.verifier_retries,
                        verify=not args.no_verify,
                        llm_seed=variant_seed,
                        temperature=args.temperature,
                        parametric_variants=args.parametric_variants,
                        previous_graph_hint=previous_graph_hint,
                    )
                if args.strict_difficulty and not args.no_verify and not args.two_stage:
                    verdict_file = config_path.with_suffix(
                        config_path.suffix + ".verifier.json"
                    )
                    if verdict_file.exists():
                        verdict = json.loads(verdict_file.read_text(encoding="utf-8"))
                        hard_mismatches = _hard_semantic_mismatches(verdict)
                        if hard_mismatches:
                            for m in hard_mismatches[:5]:
                                print(f"  · {str(m.get('issue', ''))[:100]}")
                            raise ValueError(
                                f"semantic verifier hard-fail: "
                                f"{len(hard_mismatches)} issue(s) — "
                                + "; ".join(
                                    str(m.get("issue", ""))[:80]
                                    for m in hard_mismatches[:3]
                                )
                            )
                if resolved_launcher != "none":
                    with open(config_path, "r", encoding="utf-8") as f:
                        planned_cfg = yaml.safe_load(f) or {}
                    planned_app = planned_cfg.get("app") or {}
                    registry_path = args.launcher_registry or (args.out / "_launcher_registry.yaml")
                    # Priors only — the CURRENT app is added to its own launcher
                    # by select_installed_apps regardless, and is persisted to the
                    # registry (with its FINAL output_dir) only on success, by the
                    # post-move upsert below. This avoids registering a transient
                    # staging path or a failed env.
                    registry_apps = load_launcher_registry(registry_path)
                    planned_root = str(planned_app.get("root_page") or "")
                    meta = apply_launcher_to_config_path(
                        config_path,
                        mode=resolved_launcher,
                        final_difficulty=final_difficulty,
                        installed_apps=registry_apps,
                    )
                    print(f"[main] launcher wrapper: {meta}")
                elif args.strict_difficulty:
                    apply_launcher_to_config_path(
                        config_path,
                        mode="none",
                        final_difficulty=final_difficulty,
                    )
                with open(config_path, "r", encoding="utf-8") as f:
                    gen_name = (yaml.safe_load(f) or {}).get("app", {}).get("name", "")

                if args.strict_difficulty:
                    preflight = preflight_config_path(
                        config_path,
                        expected_difficulty=final_difficulty,
                    )
                    (staging / "config_preflight.json").write_text(
                        json.dumps(preflight, indent=2, ensure_ascii=False),
                        encoding="utf-8",
                    )
                    if not preflight["ok"]:
                        raise ValueError(
                            "strict config preflight failed before rendering: "
                            + "; ".join(preflight["issues"][:12])
                        )

                pipeline_options = PipelineOptions(
                    config_path=config_path,
                    prompt_template=args.prompt,
                    output_dir=staging,
                    model=args.model,
                    max_workers=args.workers,
                    render_workers=args.workers,
                    seed=variant_seed,
                    temperature=args.temperature,
                    category=slug,
                    record_task_video=False,
                )
                run(pipeline_options)
                if args.strict_difficulty:
                    report = {}
                    max_audit_repairs = 3
                    for audit_repair_idx in range(max_audit_repairs + 1):
                        report = audit_ui_structure_path(
                            staging / "ui_structure.json",
                            expected_difficulty=final_difficulty,
                            launcher=resolved_launcher,
                        )
                        (staging / "simulator_audit.json").write_text(
                            json.dumps(report, indent=2, ensure_ascii=False),
                            encoding="utf-8",
                        )
                        if report["ok"]:
                            break
                        if audit_repair_idx >= max_audit_repairs:
                            break
                        affected_pages: set[str] = set()
                        repairs = _repair_config_for_simulator_audit(
                            Path(config_path),
                            report,
                            ui_path=staging / "ui_structure.json",
                            affected_pages=affected_pages,
                        )
                        if not repairs:
                            break
                        invalidated = _invalidate_repaired_html(
                            staging,
                            staging / "ui_structure.json",
                            affected_pages,
                        )
                        print(
                            "[main][repair] simulator audit local repair "
                            f"{audit_repair_idx + 1}/{max_audit_repairs}: "
                            + "; ".join(repairs[:8])
                            + (
                                f"; rerender_pages={invalidated[:8]}"
                                if invalidated else "; rerender_pages=[]"
                            )
                        )
                        pipeline_options.reuse_existing_html = True
                        run(pipeline_options)
                    if not report["ok"]:
                        fatal = [
                            iss for iss in report["issues"]
                            if not _is_nonfatal_audit_issue(iss)
                        ]
                        nonfatal = [
                            iss for iss in report["issues"]
                            if _is_nonfatal_audit_issue(iss)
                        ]
                        if nonfatal:
                            print(
                                "[main][warn] strict audit NON-FATAL issues "
                                "(env kept — realism/quality only): "
                                + "; ".join(str(i) for i in nonfatal[:8])
                            )
                        if fatal:
                            raise ValueError(
                                "strict simulator audit failed (fatal): "
                                + "; ".join(str(i) for i in fatal)
                            )
                    image_report = audit_env_images_path(staging / "ui_structure.json")
                    max_image_repairs = 2
                    for image_repair_idx in range(max_image_repairs + 1):
                        (staging / "image_audit.json").write_text(
                            json.dumps(image_report, indent=2, ensure_ascii=False),
                            encoding="utf-8",
                        )
                        if image_report["ok"]:
                            break
                        if image_repair_idx >= max_image_repairs:
                            break
                        affected_pages = _image_audit_affected_pages(
                            image_report,
                            staging / "ui_structure.json",
                        )
                        invalidated = _invalidate_repaired_html(
                            staging,
                            staging / "ui_structure.json",
                            affected_pages,
                        )
                        if not invalidated:
                            break
                        print(
                            "[main][repair] image audit local rerender "
                            f"{image_repair_idx + 1}/{max_image_repairs}: "
                            f"rerender_pages={invalidated[:8]}"
                        )
                        pipeline_options.reuse_existing_html = True
                        run(pipeline_options)
                        image_report = audit_env_images_path(
                            staging / "ui_structure.json"
                        )
                    if not image_report["ok"]:
                        details = []
                        for p in image_report.get("bad_pages", [])[:5]:
                            details.append(f"{p['page_id']}: {p['issues']}")
                        for iss in image_report.get("issues", [])[:5]:
                            details.append(iss)
                        raise ValueError(
                            "strict image audit failed: "
                            + "; ".join(details)
                        )
                    if args.record_task_video:
                        record_task_videos_for_output(staging)
                final_dir = _unique_dir(category_root, _slug(gen_name))
                shutil.move(str(staging), str(final_dir))
                if resolved_launcher != "none":
                    registry_path = args.launcher_registry or (args.out / "_launcher_registry.yaml")
                    register_launcher_app(
                        registry_path,
                        app_id=str(planned_app.get("app_id") or _slug(str(planned_app.get("name") or "")) or slug),
                        name=str(planned_app.get("name") or label),
                        category=str(planned_app.get("category_name") or label),
                        root_page=planned_root,
                        output_dir=str(final_dir.resolve()),
                    )
                succeeded.append(f"{label} → {gen_name or final_dir.name}")
                gen_ok = True
                break
            except Exception as e:
                import traceback
                print(f"[main][ERR] {label} attempt {retry_idx+1}/{max_category_retries} "
                      f"failed: {type(e).__name__}: {e}")
                traceback.print_exc()
                hint_path = staging / "app_config.generated.yaml"
                if hint_path.exists():
                    try:
                        previous_graph_hint = hint_path.read_text(encoding="utf-8")
                        verifier_hint = staging / "app_config.generated.yaml.verifier.json"
                        if verifier_hint.exists():
                            vdata = json.loads(verifier_hint.read_text(encoding="utf-8"))
                            v_issues = [
                                str(m.get("issue", ""))
                                for m in (vdata.get("mismatches") or [])
                                if not str(m.get("issue", "")).startswith("[page]")
                            ]
                            if v_issues:
                                previous_graph_hint += (
                                    "\n\n# VERIFIER ISSUES (fix these in the next attempt):\n"
                                    + "\n".join(f"- {iss}" for iss in v_issues)
                                )
                        if len(previous_graph_hint) > 20000:
                            previous_graph_hint = previous_graph_hint[-20000:]
                        print(f"[main] captured failed graph + verifier feedback as hint "
                              f"({len(previous_graph_hint)} chars)")
                    except OSError:
                        pass
                if staging.exists():
                    shutil.rmtree(staging, ignore_errors=True)
                if retry_idx < max_category_retries - 1:
                    print(f"[main] retrying {label} with new seed...")
                    continue
        if not gen_ok:
            failed.append((label, f"failed after {max_category_retries} attempts"))

    print(f"\n[main] done — {len(succeeded)} succeeded, {len(failed)} failed")
    if failed:
        print("[main] failures:")
        for label, err in failed:
            print(f"  - {label}: {err}")

    from src.llm_client import get_token_tracker
    print(f"\n{get_token_tracker().summary()}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
