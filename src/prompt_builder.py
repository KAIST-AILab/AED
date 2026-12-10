"""Fill the page prompt template with values from the config."""
from __future__ import annotations

from pathlib import Path
from string import Template
from typing import Any

from .config_loader import AppConfig


def _format_elements(elements: list[dict[str, Any]]) -> str:
    lines = []
    for el in elements:
        # press_enter is an implicit keyboard action, not a visible UI element
        if (el.get("type") or "").lower() == "press_enter":
            continue
        el_type = str(el.get("type") or "")
        target = el.get("target")
        if el_type.lower() == "display":
            target_repr = "(display-only)"
        elif target:
            target_repr = str(target)
        else:
            target_repr = "(none)"
        label = el.get('label') or el.get('id') or '(unlabeled)'
        # Surface the declared control behavior so the render stage knows WHICH
        # widget a generic tap/swipe element is (stepper / radio / segmented /
        # accordion / slider / pull-to-refresh per §14b). Omitted for plain
        # navigate / enter_text where the type already says everything.
        behavior = str(el.get("behavior") or "").strip().lower()
        beh_repr = (
            f", behavior={behavior}"
            if behavior and behavior not in ("navigate", "enter_text")
            else ""
        )
        lines.append(
            f"- id={el.get('id', '?')}, type={el_type}{beh_repr}, "
            f"label=\"{label}\", target_page={target_repr}"
        )
    return "\n".join(lines) if lines else "- (none)"


_LAYOUT_DRIVEN_CHROME_CONTRACT = (
    "No structured nav block is declared for this app. The chrome — "
    "page-top treatment, primary-action placement, any persistent "
    "navigation idiom — is whatever the app's `layout_guide` "
    "describes, applied IDENTICALLY to every page so independently-"
    "rendered screens read as one product. Every interactive node you "
    "render MUST come from the `Elements:` list with the required "
    "`data-action-id` / `data-action-type` / `data-target-page` "
    "attributes; no chrome button without an entry in `Elements:`."
)


_HEX_RE = __import__("re").compile(r"^#[0-9A-Fa-f]{3}([0-9A-Fa-f]{3})?$")


def _coerce_hex(value: Any, fallback: str) -> str:
    s = str(value or "").strip()
    return s if _HEX_RE.match(s) else fallback


def _coerce_radius(value: Any, fallback: int = 28) -> int:
    try:
        n = int(value)
        if 0 <= n <= 200:
            return n
    except (TypeError, ValueError):
        pass
    return fallback


def _format_design_system(ds: dict[str, Any]) -> str:
    """Render the design tokens as a CSS prelude that every per-page
    render must inherit. Pages may add their own CSS but MUST use the
    declared tokens for accent/surface/text/radius so visuals stay
    consistent across independently-generated pages."""
    accent = _coerce_hex(ds.get("accent"), "#1D4ED8")
    on_accent = _coerce_hex(ds.get("on_accent"), "#FFFFFF")
    surface = _coerce_hex(ds.get("surface"), "#FFFFFF")
    surface_alt = _coerce_hex(ds.get("surface_alt"), "#F3F4F6")
    text = _coerce_hex(ds.get("text"), "#111827")
    text_muted = _coerce_hex(ds.get("text_muted"), "#6B7280")
    border = _coerce_hex(ds.get("border"), "#E5E7EB")
    radius = _coerce_radius(ds.get("radius"))

    return (
        "## Design system (REQUIRED — every page MUST inherit these tokens)\n"
        "Place the `:root` token block at the top of your <style> block "
        "VERBATIM. All page styles reference these custom properties — do "
        "NOT redefine colors with literal hex inside other rules; always "
        "use `var(--accent)`, `var(--surface)`, etc.\n\n"
        "```css\n"
        ":root {\n"
        f"  --accent: {accent};\n"
        f"  --on-accent: {on_accent};\n"
        f"  --surface: {surface};\n"
        f"  --surface-alt: {surface_alt};\n"
        f"  --text: {text};\n"
        f"  --text-muted: {text_muted};\n"
        f"  --border: {border};\n"
        f"  --radius: {radius}px;\n"
        "}\n"
        "body { background: var(--surface-alt); color: var(--text); }\n"
        ".muted { color: var(--text-muted); }\n"
        "```\n\n"
        "Container styling is OPEN. Define whatever class names and "
        "shapes the app's `layout_guide` calls for: bordered cards, "
        "hero panels, full-bleed media tiles, dense list rows, "
        "dashboard widget tiles, magazine-style asymmetric blocks, "
        "section tables, large typographic headers, etc. Pick the shape "
        "that matches the idiom — do NOT default every screen to a "
        "bordered-card-stack out of habit.\n"
        "Once chosen, the app shell and component family are locked for "
        "every page in this app: same body background, app bar geometry, "
        "nav placement, button/input treatment, card/list radius, border "
        "weight, shadow style, and type scale. Do not introduce page-local "
        "palettes, gradients, literal hex colors, alternate nav bars, or "
        "new component idioms on deeper pages.\n"
    )


def _clean_nav_label(label: str, target: str) -> str:
    """Return a clean human nav-tab caption.

    Bottom-nav tabs must show a human name (Title Case), never a raw page
    id like ``transfer_start`` or ``settings_hub``. A label is treated as a
    leaked page id when it is empty, equals its target page id, or looks
    snake_case-y (no spaces, contains ``_``, all lowercase). In that case we
    derive a caption from the id: drop trailing structural suffixes
    (_start/_hub/_home/_page/_screen/_tab/_root/_main), split on ``_``, and
    Title Case the words. Structural fix, no category words.
    """
    raw = (label or "").strip()
    tgt = (target or "").strip()
    looks_like_id = (
        not raw
        or raw == tgt
        or (
            " " not in raw
            and "_" in raw
            and raw == raw.lower()
        )
    )
    source = raw if (raw and not looks_like_id) else (raw or tgt)
    if not looks_like_id:
        return source
    base = source
    for suffix in (
        "_start", "_hub", "_home", "_page", "_screen",
        "_tab", "_root", "_main", "_view", "_index",
    ):
        if base.lower().endswith(suffix) and len(base) > len(suffix):
            base = base[: -len(suffix)]
            break
    words = [w for w in base.replace("-", "_").split("_") if w]
    if not words:
        return raw or tgt
    return " ".join(w[:1].upper() + w[1:] for w in words)


def _format_shared_ui(
    shared_ui: dict[str, Any],
    page_id: str,
) -> str:
    """Serialize app.shared_ui into a flat block injected into every
    page prompt so independently-generated pages render the same
    header + bottom nav verbatim."""
    if not shared_ui:
        return _LAYOUT_DRIVEN_CHROME_CONTRACT
    lines: list[str] = []
    brand_emoji = (shared_ui.get("brand_emoji") or "").strip()
    brand_title = (shared_ui.get("brand_title") or "").strip()
    if brand_emoji or brand_title:
        lines.append(
            f"Brand header: emoji=\"{brand_emoji}\"  "
            f"title=\"{brand_title}\""
        )
    nav = shared_ui.get("bottom_nav") or []
    if nav:
        lines.append(
            f"Bottom nav spec ({len(nav)} tabs). Render the fixed bottom tab "
            "bar with EXACTLY these tabs in this order. For each tab render an "
            "inline SVG glyph (the app's icon style, §12e — currentColor "
            "stroke, ~40-48px) depicting the concept the `icon` hint names, "
            "with its `label` directly under it. The icon is MANDATORY on "
            "every tab — never a text-only tab, never an emoji, never an empty "
            "box. The `icon` field below is the CONCEPT to draw as SVG, not "
            "literal text to print:"
        )
        for i, tab in enumerate(nav, 1):
            tgt = tab.get("target") or ""
            label = _clean_nav_label(tab.get("label") or "", str(tgt))
            icon = (tab.get("icon") or "").strip()
            # The icon hint is a CONCEPT to draw as SVG; if it is empty or a
            # leaked page id, fall back to the clean label so the renderer
            # never draws a code `</>` placeholder for a nav glyph.
            if not icon or ("_" in icon and icon == icon.lower() and " " not in icon):
                icon = label
            state = (
                "selected visual-only tab"
                if tgt == page_id else
                "interactive tab"
            )
            lines.append(
                f"  {i}. icon=\"{icon}\"  label=\"{label}\"  "
                f"target={tgt}  ({state})"
            )
    return "\n".join(lines) if lines else "(no shared chrome defined)"


def _build_shared_ui_rules_block(
    shared_ui: dict[str, Any],
    page_id: str,
) -> str:
    nav = shared_ui.get("bottom_nav") or []
    if not nav:
        return (
            "- Chrome shape and placement come from the app's `layout_guide` and MUST be applied IDENTICALLY across every page of this app — same page-top treatment, same primary-action placement, same secondary-nav idiom. A different page cannot switch idioms mid-app.\n"
            "- Every interactive chrome affordance you render must correspond to an entry in `Elements:` with matching `id`, and carry `data-action-id` / `data-action-type` / `data-target-page`. Do NOT add chrome buttons that have no element entry.\n"
            "- **NO BOTTOM NAVIGATION BAR.** This app does NOT declare `bottom_nav` in shared_ui. Do NOT render any bottom tab bar, bottom navigation strip, or row of icon+label tabs at the bottom of the viewport. Any such element will be flagged as phantom chrome and rejected. If the layout_guide describes a different nav idiom (drawer, top tabs, etc.), follow that — but NEVER a bottom tab bar unless `bottom_nav` is explicitly declared above.\n"
            "- If `Shared UI chrome` lists no brand emoji/title, do NOT invent one."
        )

    selected = next(
        (
            (tab.get("label") or "").strip()
            for tab in nav
            if (tab.get("target") or "") == page_id
        ),
        "",
    )
    lines = [
        "- Apply the page-top treatment EXACTLY as the app's `layout_guide` prescribes — whatever you pick MUST match every other page of this app. If `Shared UI chrome` lists no brand emoji/title, do NOT invent one.",
        "- This app declares a persistent bottom tab bar in `Shared UI chrome`. Render it as the layout_guide directs (default: pinned to the bottom of the viewport). Keep tab order, labels, and icons EXACTLY as listed.",
        "- Tabs whose targets differ from the current page MUST be real interactive elements and must use the exact matching YAML ids from `Elements:` with the required `data-*` attributes.",
    ]
    if selected:
        lines.append(
            f"- The '{selected}' tab is the CURRENT page. Render it as a selected visual state with NO `data-action-id`, NO `data-action-type`, and NO `data-target-page`. Do NOT invent a self-loop action for the current tab."
        )
    else:
        lines.append(
            "- This page is deeper than the top-level tabs. Render every tab in the unselected state; all tab interactions still come only from the matching `Elements:` entries."
        )
    lines.append(
        "- Do NOT invent extra interactive tabs beyond the `Elements:` list. The current-page selected tab is the only allowed non-interactive exception."
    )
    return "\n".join(lines)


def _build_relevant_pages_list(
    cfg: AppConfig,
    page_id: str,
) -> str:
    """Compact local page context for the per-page renderer.

    Listing every page in a large app bloats prompt tokens and makes the
    renderer fixate on distant branches unrelated to the current screen.
    We keep only the local neighborhood + task-connected pages.
    """
    ordered: list[str] = []
    seen: set[str] = {page_id}

    def _add(pid: str) -> None:
        if pid and pid in cfg.pages and pid not in seen:
            seen.add(pid)
            ordered.append(pid)

    _add(cfg.root_page)

    shared_ui = cfg.raw.get("app", {}).get("shared_ui") or {}
    for tab in shared_ui.get("bottom_nav") or []:
        if isinstance(tab, dict):
            _add(str(tab.get("target") or ""))

    for pid, pdata in cfg.pages.items():
        if pid == page_id:
            continue
        for el in pdata.get("elements", []):
            if el.get("target") == page_id:
                _add(pid)
                break

    for el in cfg.pages.get(page_id, {}).get("elements", []):
        _add(str(el.get("target") or ""))

    for task in cfg.tasks:
        path = task.get("path") or []
        if page_id not in path:
            continue
        for pid in path:
            _add(str(pid or ""))

    if not ordered:
        return "(no nearby pages beyond this screen)"
    return ", ".join(ordered[:24])


_INPUT_ELEMENT_TYPES = {"input", "type", "text_input"}


def _build_current_action_state_block(page: dict[str, Any]) -> str:
    """State contract for controls that are actionable on this source page.

    Page roles often carry the task's final ledger so terminal evidence is
    available downstream. For source pages, that future ledger must not leak
    into the control the user is about to operate. This block tells the page
    renderer what is true *before* the current action.
    """
    controls: list[tuple[str, str, str]] = []
    for el in page.get("elements") or []:
        if not isinstance(el, dict):
            continue
        et = str(el.get("type") or "").strip().lower()
        if et not in {"toggle", "checkbox", "dropdown"} | _INPUT_ELEMENT_TYPES:
            continue
        label = str(el.get("label") or el.get("id") or "").strip()
        controls.append((str(el.get("id") or ""), et, label))
    if not controls:
        return ""

    lines = [
        "## Current source-action state (HARD)",
        "The Required interactive controls listed below are actions the user has NOT performed yet on this page. Render this page as the pre-action source state for those controls, even if the task ledger or terminal proof mentions the final value.",
        "",
    ]
    for eid, et, label in controls:
        name = label or eid
        if et == "toggle":
            lines.append(
                f"- `{eid}` / \"{name}\" is the toggle to perform now: render its switch OFF/inactive on this source page. Do not show \"{name}\" as enabled/on/active until the next page."
            )
        elif et == "checkbox":
            lines.append(
                f"- `{eid}` / \"{name}\" is the checkbox to perform now: render it UNCHECKED on this source page. Do not show \"{name}\" as checked/accepted/confirmed until the next page."
            )
        elif et == "dropdown":
            lines.append(
                f"- `{eid}` / \"{name}\" is the dropdown to choose now: render it collapsed with the prior/current value or placeholder. Do not show the selected option as already applied unless this page is explicitly the target of a previous dropdown."
            )
        else:
            lines.append(
                f"- `{eid}` / \"{name}\" is the field to type into now: render it empty or with placeholder text, not prefilled with the typed task value."
            )
    return "\n".join(lines)


def _build_content_context(
    cfg: AppConfig,
    page_id: str,
) -> str:
    """Find elements on OTHER pages that target this page and extract
    their labels.  The FIRST task that visits this page determines which
    incoming element becomes the primary content — we pick the element
    whose label best matches the task description, mirroring the
    task-aware ``_pick_best_edge`` logic in the pipeline. This ensures
    the rendered page content matches what the task overlay highlights.

    For input elements (type: input/type/text_input) that target this
    page, the ``match`` value is also surfaced so the target page can
    display the entered value prominently (e.g. in a header, summary
    field, or confirmation line).

    The ROOT page is exempt: it is the app's entry point, not a
    destination whose content is decided by the incoming tap.
    """
    if page_id == cfg.root_page:
        return ""
    # Labels that are navigation actions, not content descriptions.
    _NAV_ACTION_LABELS = {
        "pause", "play", "resume", "stop", "back", "cancel", "close",
        "return", "done", "next", "previous", "skip", "minimize",
        "next episode", "previous episode",
    }
    _STOP_WORDS = {"the", "a", "an", "to", "and", "or", "in", "on",
                   "of", "for", "from", "with", "by", "at", "is",
                   "it", "its", "this", "that"}

    primary_element: dict | None = None
    primary_src: str | None = None
    for task in cfg.tasks:
        path = task.get("path") or []
        task_desc = (task.get("description") or "").lower()
        task_words = set(task_desc.replace(",", " ").replace(".", " ").split())
        task_words -= _STOP_WORDS

        for i in range(len(path) - 1):
            if path[i + 1] == page_id:
                src = path[i]
                candidates = []
                for el in cfg.pages.get(src, {}).get("elements", []):
                    if el.get("target") == page_id:
                        el_type = (el.get("type") or "").lower()
                        if el_type in ("press_back", "press_home",
                                       "press_enter"):
                            continue
                        label = (el.get("label") or "").strip()
                        if label.startswith("Nav") or label.startswith("nav_"):
                            continue
                        if label:
                            candidates.append(el)
                if candidates:
                    # Filter out nav-action labels (Pause, Play, etc.)
                    content_candidates = [
                        c for c in candidates
                        if (c.get("label") or "").strip().lower()
                        not in _NAV_ACTION_LABELS
                    ]
                    pool = content_candidates or candidates

                    # Task-description matching: pick the element whose
                    # label best matches the task description words.
                    # This mirrors _pick_best_edge's task_score logic.
                    best = None
                    best_score = -1
                    for c in pool:
                        label = (c.get("label") or "").lower()
                        label_words = set(
                            label.replace(",", " ").replace(".", " ").split()
                        )
                        score = len(task_words & label_words)
                        if score > best_score:
                            best_score = score
                            best = c
                    if best is None:
                        best = pool[0]
                    primary_element = best
                    primary_src = src
                    break
        if primary_element:
            break

    task_incoming: list[str] = []
    other_incoming: list[str] = []
    same_screen_incoming: list[tuple[str, str, str, str, str, list[str]]] = []
    # Collect input match values: (source_page, input_label, match_value)
    incoming_input_matches: list[tuple[str, str, str]] = []
    for pid, pdata in cfg.pages.items():
        if pid == page_id:
            continue
        for el in pdata.get("elements", []):
            if el.get("target") == page_id:
                label = (el.get("label") or "").strip()
                el_type = (el.get("type") or "").lower()
                if el_type in ("press_back", "press_home", "press_enter"):
                    continue
                if label.startswith("Nav") or label.startswith("nav_"):
                    continue
                if not label:
                    continue
                if el_type in {"dropdown", "toggle", "checkbox"}:
                    source_name = str(
                        cfg.pages.get(pid, {}).get("name") or pid
                    ).strip()
                    match_val = str(el.get("match") or "").strip()
                    source_snapshot: list[str] = []
                    for src_el in cfg.pages.get(pid, {}).get("elements") or []:
                        if not isinstance(src_el, dict):
                            continue
                        src_id = str(src_el.get("id") or "").lower()
                        if el_type == "dropdown" and any(
                            token in src_id
                            for token in (
                                "opt_", "option_", "menu_opt", "menu_item",
                                "dropdown_option",
                            )
                        ):
                            continue
                        src_type = str(src_el.get("type") or "tap").strip()
                        src_label = str(
                            src_el.get("label") or src_el.get("id") or ""
                        ).strip()
                        if src_label:
                            source_snapshot.append(f"{src_type}: {src_label}")
                        if len(source_snapshot) >= 10:
                            break
                    same_screen_incoming.append(
                        (pid, source_name, label, el_type, match_val, source_snapshot)
                    )
                    continue
                # Track input elements with match values
                if el_type in _INPUT_ELEMENT_TYPES:
                    match_val = (el.get("match") or "").strip()
                    if match_val:
                        incoming_input_matches.append(
                            (pid, label, match_val)
                        )
                entry = f"  - \"{label}\" (from page '{pid}')"
                if (primary_element and
                    el.get("id") == primary_element.get("id") and
                    pid == primary_src):
                    task_incoming.insert(0, entry)
                elif label.lower() in _NAV_ACTION_LABELS:
                    other_incoming.append(entry)
                else:
                    other_incoming.insert(0, entry)

    incoming = task_incoming + other_incoming
    if not incoming and not incoming_input_matches and not same_screen_incoming:
        return ""

    # Build the input-match context block (injected regardless of
    # whether there are also regular tap-based incoming elements).
    input_match_block = ""
    if incoming_input_matches:
        match_lines: list[str] = [
            "",
            "## Entered input values (MUST display on this page)",
            "This page is reached after the user typed a value into "
            "an input field on a parent page. The entered value MUST "
            "appear prominently on this page — in a header, summary "
            "line, subtitle, confirmation field, filled form input, "
            "or other clearly visible location. Do NOT omit the "
            "typed value; the user expects to see what they entered.",
            "",
        ]
        for src_page, inp_label, match_val in incoming_input_matches:
            match_lines.append(
                f"  - User typed \"{match_val}\" in the "
                f"\"{inp_label}\" field on page '{src_page}'. "
                f"Show \"{match_val}\" on this page."
            )
        input_match_block = "\n".join(match_lines)

    same_screen_block = ""
    if same_screen_incoming:
        state_lines: list[str] = [
            "",
            "## Same-screen state transition (MUST preserve source screen)",
            "This page is reached by a local dropdown/toggle/checkbox change. "
            "Render it as the same visible screen after that control changed, "
            "not as a newly navigated destination page.",
            "",
        ]
        for (
            src_page,
            source_name,
            label,
            el_type,
            match_val,
            source_snapshot,
        ) in same_screen_incoming[:4]:
            value_part = f' with value "{match_val}"' if match_val else ""
            state_lines.append(
                f"  - From page '{src_page}' titled \"{source_name}\": "
                f"{el_type} \"{label}\"{value_part}."
            )
            # Explicit POST-action state. Without this the renderer infers the
            # direction from the (often state-laden) page title and draws the
            # PRE-action state — e.g. an "enabled" page titled "X: Disabled"
            # rendered with the switch still off (D7). State is data here, not
            # a guess: it follows directly from the control type just acted on.
            et = (el_type or "").lower()
            if et == "toggle":
                state_lines.append(
                    f"    POST-ACTION STATE: the \"{label}\" switch was just "
                    "flipped, so it is now in the OPPOSITE position from the "
                    "source screen. If the source showed it OFF, render it ON "
                    "(track filled with the accent color, thumb pinned right) "
                    "with an enabled-state caption; if the source showed it ON, "
                    "render it OFF. Never render the source (pre-tap) position."
                )
            elif et == "checkbox":
                state_lines.append(
                    f"    POST-ACTION STATE: the \"{label}\" checkbox is now "
                    "CHECKED (filled box with a checkmark). Do not render it "
                    "unchecked."
                )
            elif et == "dropdown" and match_val:
                state_lines.append(
                    f"    POST-ACTION STATE: \"{match_val}\" is now the SELECTED "
                    f"value shown in the collapsed \"{label}\" field/chip. Do not "
                    "render the placeholder or a different option as selected."
                )
            if source_snapshot:
                state_lines.append(
                    "    Source screen visible elements to preserve: "
                    + "; ".join(source_snapshot[:8])
                )
        state_lines.extend([
            "",
            "Keep the same app-bar title, entity, navigation chrome, "
            "section headers, surrounding rows, and prior values from the "
            "source screen. Only the selected option, switch/checkbox state, "
            "helper text, enabled CTA, or directly related status row may change.",
            "Render the screen TITLE state-neutral (name the screen/setting, "
            "e.g. \"Round-up\" or \"Automation\") — never bake the on/off/"
            "selected state into the title. If this page's given name contains "
            "a state word that conflicts with the POST-ACTION STATE above, the "
            "POST-ACTION STATE wins for every widget, caption, and status row.",
            "Do NOT use the incoming control label or selected option as the "
            "page title or primary page topic.",
        ])
        same_screen_block = "\n".join(state_lines)

    if not incoming:
        # Only local state/input matches, no regular tap-based incoming elements.
        return "\n".join(
            block.strip("\n")
            for block in (same_screen_block, input_match_block)
            if block.strip("\n")
        )

    primary_label = (
        incoming[0].split('"')[1] if '"' in incoming[0] else "the first item"
    )

    role = (cfg.pages.get(page_id, {}).get("role") or "").lower()
    _LIST_KEYWORDS = {"search", "results", "listing", "list", "browse",
                      "category", "feed"}
    is_list_page = any(
        kw in role or kw in page_id.lower() for kw in _LIST_KEYWORDS
    )

    lines: list[str] = [
        "## Content context (CRITICAL for consistency)",
        "Users arrive at this page by tapping one of the following "
        "elements on a parent page. Your page content MUST match "
        "the FIRST item in this list — use its name, description, "
        "and details as the primary content on this page. This "
        "ensures the user sees what they actually tapped on.",
        "",
        "Incoming element labels (ordered by priority):",
    ]
    for item in incoming[:8]:
        lines.append(item)
    if len(incoming) > 8:
        lines.append(f"  ... and {len(incoming) - 8} more")
    lines.append("")
    lines.append(
        f'USE "{primary_label}" as the PRIMARY content '
        f"for this page. The page title, heading, and details should "
        f"all reflect this specific item."
    )
    if is_list_page:
        lines.append("")
        lines.append(
            f"IMPORTANT: This is a list/results page. ALL items "
            f"shown must be directly relevant to "
            f"\"{primary_label}\". Do NOT mix in unrelated products "
            f"or content. Every card, row, or list entry must "
            f"match the theme/category/query."
        )

    # Append input-match context if any input elements target this page
    if same_screen_block:
        lines.append(same_screen_block)

    if input_match_block:
        lines.append(input_match_block)

    return "\n".join(lines)


def _classify_page_structure(
    page_id: str,
    page: dict[str, Any],
    cfg: AppConfig,
    depth: int,
) -> str:
    """Classify a page's structural role in the graph for prompt context."""
    elements = page.get("elements", [])
    role = (page.get("role") or "").lower()

    # Count forward (deeper) vs backward edges
    forward_targets = set()
    back_targets = set()
    for el in elements:
        el_type = (el.get("type") or "").lower()
        if el_type in ("press_back", "press_home"):
            back_targets.add(el.get("target", ""))
        else:
            tgt = el.get("target", "")
            if tgt and tgt != page_id:
                forward_targets.add(tgt)

    # Root page
    if page_id == cfg.root_page:
        return "hub (root)"

    # Leaf pages: no forward edges (only back/home)
    if not forward_targets:
        return "leaf (terminal action page)"

    # Check for form/creation pages
    form_kw = ("form", "create", "new", "compose", "checkout", "transfer",
               "edit", "add_")
    if any(kw in role or kw in page_id.lower() for kw in form_kw):
        return "form (data entry)"

    # Detail pages: few forward edges, has a back button
    if len(forward_targets) <= 3 and back_targets:
        if any(kw in role or kw in page_id.lower()
               for kw in ("detail", "player", "reader", "viewer")):
            return "detail (content view)"

    # List/browse pages: many forward edges to a shared target
    if len(forward_targets) >= 3:
        if any(kw in role or kw in page_id.lower()
               for kw in ("list", "browse", "explore", "category",
                          "search_results", "genre", "feed")):
            return "list (browsable collection)"

    # Hub pages at shallow depth with many forward edges
    if depth <= 1 and len(forward_targets) >= 3:
        return "hub (navigation)"

    # Settings/preferences
    if any(kw in role or kw in page_id.lower()
           for kw in ("settings", "preferences", "account", "profile")):
        return "settings (configuration)"

    # Default: intermediate navigation
    return "intermediate (navigation step)"


def _build_graph_context(
    page_id: str,
    cfg: AppConfig,
    depth: int,
) -> str:
    """Build a short description of this page's neighbors in the graph."""
    page = cfg.pages[page_id]
    elements = page.get("elements", [])

    # Find parent pages (pages that have elements targeting this page)
    parents: list[str] = []
    for pid, pdata in cfg.pages.items():
        if pid == page_id:
            continue
        for el in pdata.get("elements", []):
            if el.get("target") == page_id:
                el_type = (el.get("type") or "").lower()
                if el_type not in ("press_back", "press_home"):
                    parents.append(pid)
                    break

    # Find child pages (pages this page's elements target)
    children: list[str] = []
    for el in elements:
        tgt = el.get("target", "")
        el_type = (el.get("type") or "").lower()
        if tgt and tgt != page_id and el_type not in ("press_back", "press_home"):
            if tgt not in children:
                children.append(tgt)

    swipe_sources: list[tuple[str, str]] = []
    for pid, pdata in cfg.pages.items():
        if pid == page_id:
            continue
        for el in pdata.get("elements", []):
            if el.get("target") == page_id and (el.get("type") or "").lower() == "swipe":
                src_name = pdata.get("name", pid)
                src_role = pdata.get("role", "")
                swipe_sources.append((pid, src_name))
                break

    lines: list[str] = []
    if swipe_sources:
        src_id, src_name = swipe_sources[0]
        src_page = cfg.pages.get(src_id, {})
        src_elements = src_page.get("elements", [])
        non_swipe_els = [
            el.get("label", el.get("id", ""))
            for el in src_elements
            if (el.get("type") or "").lower() != "swipe"
        ]
        lines.append(
            f"SWIPE CONTINUATION: This page is reached by swiping from "
            f"'{src_name}' ({src_id}). You MUST keep the EXACT same page "
            f"layout, top bar, bottom nav, and chrome as '{src_name}'. "
            f"Only the swipeable content area (carousel/feed section) "
            f"should change — show DIFFERENT items/content in that section. "
            f"The source page has these non-swipe elements: "
            f"{', '.join(non_swipe_els[:6])}. Keep those elements in the "
            f"same positions with the same styling."
        )
    if parents:
        lines.append(f"Parent pages: {', '.join(parents[:5])}")
    if children:
        lines.append(f"Child pages: {', '.join(children[:5])}")

    task_names = []
    for task in cfg.tasks:
        path = task.get("path") or []
        if page_id in path:
            task_names.append(task.get("id", "?"))
    if task_names:
        lines.append(f"Used in tasks: {', '.join(task_names)}")

    return "\n".join(lines) if lines else "(standalone page)"


def build_page_prompt(
    template_path: str | Path,
    cfg: AppConfig,
    page_id: str,
) -> str:
    # string.Template ($var) instead of str.format so literal `{` / `}` from
    # CSS-y style guides or descriptions can never blow up the substitution.
    raw = Path(template_path).read_text(encoding="utf-8")
    page = cfg.pages[page_id]
    w, h = cfg.device

    shared_ui = cfg.raw.get("app", {}).get("shared_ui") or {}
    context_blocks = [
        _build_current_action_state_block(page),
        _build_content_context(cfg, page_id),
    ]
    content_context = "\n\n".join(
        block for block in context_blocks if block.strip()
    )
    design_system_block = _format_design_system(cfg.design_system)

    # layout_guide is now the canonical source of chrome shape — top
    # tabs, drawer, side rail, sticky CTA, FAB, no chrome, etc. Pass
    # both guides through verbatim so the per-page renderer sees the
    # idiom the planner committed to.
    style_guide = cfg.style_guide.strip()
    layout_guide = cfg.layout_guide.strip()


    # Compute graph-position context
    from collections import deque
    depths: dict[str, int] = {cfg.root_page: 0}
    queue: deque[str] = deque([cfg.root_page])
    while queue:
        pid = queue.popleft()
        d = depths[pid]
        for el in cfg.pages.get(pid, {}).get("elements", []):
            tgt = el.get("target")
            if tgt and tgt in cfg.pages and tgt not in depths:
                depths[tgt] = d + 1
                queue.append(tgt)
    page_depth = depths.get(page_id, -1)
    structure_type = _classify_page_structure(page_id, page, cfg, page_depth)
    graph_context = _build_graph_context(page_id, cfg, page_depth)

    return Template(raw).safe_substitute(
        app_name=cfg.name,
        app_description=cfg.description,
        style_guide=style_guide,
        layout_guide=layout_guide or "(no layout_guide provided — pick a sensible default and apply it consistently)",
        device_width=w,
        device_height=h,
        page_id=page_id,
        page_role=page.get("role", ""),
        page_depth=page_depth,
        page_structure_type=structure_type,
        page_graph_context=graph_context,
        elements_block=_format_elements(page.get("elements", [])),
        pages_list=_build_relevant_pages_list(cfg, page_id),
        shared_ui_block=_format_shared_ui(shared_ui, page_id),
        shared_ui_rules_block=_build_shared_ui_rules_block(shared_ui, page_id),
        content_context_block=content_context,
        design_system_block=design_system_block,
    )
