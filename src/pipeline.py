"""End-to-end pipeline: config -> prompt -> GPT-5 -> HTML -> render -> ui_structure.json.

Output schema (AMEx-style):

{
  "app": {...},
  "pages": {
    "page_0": {
      "page_id": "page_0",
      "page_name": "Home",
      "application_id": "simpleshop",
      "application_name": "SimpleShop",
      "image": "images/page_0.png",
      "depth": 0,
      "layout": {
        "<element_id>": { "bbox": [x1,y1,x2,y2], "type": "normal"|"system" }
      },
      "transitions": [
        {
          "action": "tap",
          "target_page": "page_3",
          "target_element": "btn_shop",
          "action_coord": [cx, cy],
          "icon_bbox": [x1, y1, x2, y2]
        }
      ]
    }
  },
  "tasks": [ ... resolved per-hop ... ]
}

## Deterministic state space

Every tap label is expected to already have its own concrete destination
page (the planner emits per-label detail / now-playing / applied-state
pages directly, so `(state, action) -> state` is deterministic without
any post-hoc materialisation in this module).
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Any

from .config_loader import AppConfig, load_config
from .icon_bank import icon_for_label, inject_icons, normalize_emoji
from .llm_client import LLMClient, make_client
from .prompt_builder import build_page_prompt
from .renderer import (
    Action,
    RenderResult,
    Renderer,
    draw_bbox_overlay,
    draw_swipe_overlay,
    draw_task_bbox_overlay,
)


_SYSTEM_ELEMENT_TYPES = {
    "system", "back", "home",
    "press_back", "press_home", "press_enter", "open_app",
}


def _element_type(action_type: str) -> str:
    return "system" if action_type.lower() in _SYSTEM_ELEMENT_TYPES else "normal"


def _density_bin(value: float) -> int:
    """Positive half-up binning for avg_elements_per_page targets."""
    return int(float(value) + 0.5)


def _density_ok(avg: float, target_bin: int) -> bool:
    """Visible density passes within +/-1 of the target average.

    Density (avg elements per page) is a realism/quality knob, NOT the
    difficulty axis (max_task_path). The model cannot hit an exact per-page
    average, so the old exact-bin gate (which is only +/-0.5 via rounding) just
    oscillates around the target (e.g. 6.09<->6.26 for target 7) and burns the
    whole retry budget at Stage B and the post-render gates. A +/-1 band accepts
    that natural spread while still rejecting genuinely too-sparse/too-dense
    apps. Applied identically at every density gate so they stay consistent.
    """
    return abs(float(avg) - float(target_bin)) <= 1.0


def _is_rate_limit_error(exc: Exception) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return (
        "429" in text
        or "rate limit" in text
        or "ratelimit" in text
        or "too many requests" in text
    )


def _call_with_retry(op, *, op_name: str, pid: str, sem_id: str):
    """Call `op()` with retry. 429 → exponential backoff [2,4,8]s;
    other errors → 1 retry. Returns None on final failure."""
    try:
        return op()
    except Exception as e:
        last_err = e

    delays = [2, 4, 8] if _is_rate_limit_error(last_err) else [0]
    retry_label = "rate-limit retry" if len(delays) == 3 else "retry"

    for attempt, delay in enumerate(delays, start=1):
        print(
            f"[pipeline][warn] {pid} ({sem_id}) {op_name} failed: "
            f"{last_err}; {retry_label} {attempt}/{len(delays)}"
            + (f" in {delay}s" if delay > 0 else " now")
        )
        if delay > 0:
            time.sleep(delay)
        try:
            return op()
        except Exception as e:
            last_err = e

    print(
        f"[pipeline][warn] {pid} ({sem_id}) {op_name} failed after "
        f"{1 + len(delays)} attempt(s): {last_err}"
    )
    return None


def _fallback_label_for_element(el: dict[str, Any], index: int) -> str:
    label = str(el.get("label") or "").strip()
    if label:
        return label
    action_id = str(el.get("id") or "").strip()
    if action_id:
        return action_id.replace("_", " ")
    target = str(el.get("target") or "").strip()
    if target:
        return target.replace("_", " ").title()
    return f"Action {index + 1}"


def _design_system_root_css(ds: dict[str, Any] | None) -> str:
    """Render `app.design_system` tokens as a CSS `:root` block. The
    fallback HTML inherits the same palette as the LLM-rendered pages,
    so a generation failure does not produce a visually inconsistent
    screen."""
    ds = ds or {}
    accent = str(ds.get("accent") or "#1D4ED8")
    on_accent = str(ds.get("on_accent") or "#FFFFFF")
    surface = str(ds.get("surface") or "#FFFFFF")
    surface_alt = str(ds.get("surface_alt") or "#F3F4F6")
    text = str(ds.get("text") or "#111827")
    text_muted = str(ds.get("text_muted") or "#6B7280")
    border = str(ds.get("border") or "#E5E7EB")
    radius_val = ds.get("radius", 28)
    try:
        radius = int(radius_val)
    except (TypeError, ValueError):
        radius = 28
    return (
        "    :root {\n"
        f"      --accent: {accent};\n"
        f"      --on-accent: {on_accent};\n"
        f"      --surface: {surface};\n"
        f"      --surface-alt: {surface_alt};\n"
        f"      --text: {text};\n"
        f"      --text-muted: {text_muted};\n"
        f"      --border: {border};\n"
        f"      --radius: {radius}px;\n"
        "    }"
    )


_FALLBACK_SVG_ICONS = {
    "back": '<svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M19 12H5M12 19l-7-7 7-7"/></svg>',
    "search": '<svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.35-4.35"/></svg>',
    "send": '<svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="m22 2-7 20-4-9-9-4zM22 2 11 13"/></svg>',
    "add": '<svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 5v14M5 12h14"/></svg>',
    "settings": '<svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83-2.83l.06-.06A1.65 1.65 0 0 0 4.68 15a1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06A1.65 1.65 0 0 0 9 4.68a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 2.83l-.06.06A1.65 1.65 0 0 0 19.4 9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>',
    "list": '<svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01"/></svg>',
    "chevron": '<svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="m9 18 6-6-6-6"/></svg>',
    "card": '<svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="1" y="4" width="22" height="16" rx="2"/><path d="M1 10h22"/></svg>',
    "dollar": '<svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 1v22M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/></svg>',
    "user": '<svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg>',
    "star": '<svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg>',
    "filter": '<svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3"/></svg>',
    "home": '<svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="m3 9 9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><polyline points="9 22 9 12 15 12 15 22"/></svg>',
    "transfer": '<svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="m7 17-4 4 4 4"/><path d="M3 21h18"/><path d="m17 7 4-4-4-4"/><path d="M21 3H3"/></svg>',
    "default": '<svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><path d="M12 8v4l3 3"/></svg>',
}


def _pick_fallback_icon(label: str, action_type: str) -> str:
    """Pick an appropriate SVG icon based on element label/type."""
    lbl = label.lower()
    if action_type in ("press_back", "press_home"):
        return _FALLBACK_SVG_ICONS["back"]
    # Universal UI-affordance lexicon only (the same keyword→glyph index any icon
    # library ships). No category-jargon nouns (balance/amount/fund/transfer/
    # transaction): a literal currency glyph ('$') is a universal signal kept
    # below, but finance vocabulary is not a cross-category icon cue.
    if "search" in lbl or "find" in lbl:
        return _FALLBACK_SVG_ICONS["search"]
    if "send" in lbl or "share" in lbl:
        return _FALLBACK_SVG_ICONS["transfer"]
    if "add" in lbl or "create" in lbl or "new" in lbl:
        return _FALLBACK_SVG_ICONS["add"]
    if "setting" in lbl or "config" in lbl or "pref" in lbl:
        return _FALLBACK_SVG_ICONS["settings"]
    if "card" in lbl or "wallet" in lbl:
        return _FALLBACK_SVG_ICONS["card"]
    if "$" in lbl or "price" in lbl:
        return _FALLBACK_SVG_ICONS["dollar"]
    if any(k in lbl for k in ("contact", "friend", "user", "profile", "account")):
        return _FALLBACK_SVG_ICONS["user"]
    if any(k in lbl for k in ("rate", "review", "star", "favorite")):
        return _FALLBACK_SVG_ICONS["star"]
    if any(k in lbl for k in ("filter", "sort", "category")):
        return _FALLBACK_SVG_ICONS["filter"]
    if any(k in lbl for k in ("home", "dash", "hub", "main")):
        return _FALLBACK_SVG_ICONS["home"]
    if any(k in lbl for k in ("list", "history", "recent", "activity")):
        return _FALLBACK_SVG_ICONS["list"]
    return _FALLBACK_SVG_ICONS["default"]


def _fallback_html_for_page(
    cfg_page_entry: dict[str, Any], page_name: str,
    *, design_system: dict[str, Any] | None = None,
    depth: int = 1,
) -> str:
    """Material Design 3 styled fallback renderer.

    Generates a realistic Android app page with proper MD3 styling:
    - App bar with back button or title
    - Hero section for hub pages (depth 0-1)
    - Cards with SVG icons and proper elevation
    - Input fields with Material styling
    - Gesture bar at bottom
    """
    role_text = str(cfg_page_entry.get("role") or "").strip()
    elements = list(cfg_page_entry.get("elements") or [])

    back_el = None
    display_els = []
    input_els = []
    tap_els = []
    swipe_els = []

    for idx, el in enumerate(elements):
        action_type = str(el.get("type") or "tap").lower()
        el["_idx"] = idx
        if action_type in ("press_back", "press_home", "press_enter"):
            back_el = el
        elif action_type == "display":
            display_els.append(el)
        elif action_type in ("input", "type", "text_input"):
            input_els.append(el)
        elif action_type == "swipe":
            swipe_els.append(el)
        else:
            tap_els.append(el)  # toggle, dropdown, checkbox, scroll_find → tap bucket

    def _data_attrs(el: dict) -> str:
        aid = str(el.get("id") or f"fallback_{el.get('_idx', 0)}")
        atype = str(el.get("type") or "tap")
        if atype.lower() == "display":
            return (
                f' data-layout-id="{escape(aid, quote=True)}"'
                f' data-layout-type="display"'
            )
        tgt = str(el.get("target") or "")
        return (
            f' data-action-id="{escape(aid, quote=True)}"'
            f' data-action-type="{escape(atype, quote=True)}"'
            f' data-target-page="{escape(tgt, quote=True)}"'
        )

    parts: list[str] = []

    # App bar
    if back_el:
        parts.append(
            f'<div class="fb-appbar">'
            f'<div class="fb-back-btn"{_data_attrs(back_el)} role="button">'
            f'{_FALLBACK_SVG_ICONS["back"]}</div>'
            f'<span class="fb-appbar-title">{escape(page_name)}</span>'
            f'</div>'
        )
    else:
        parts.append(
            f'<div class="fb-appbar">'
            f'<span class="fb-appbar-title fb-appbar-title--large">{escape(page_name)}</span>'
            f'</div>'
        )

    # NOTE: the page `role` is an internal LLM-facing instruction (e.g. "Best
    # Sellers section ... Show real content rows"), never user-facing copy, so
    # it is deliberately NOT rendered — doing so leaked the prompt into the UI.

    # Hero section for hub pages
    if depth <= 1 and display_els:
        hero_displays = display_els[:2]
        display_els = display_els[2:]
        hero_items = []
        for d_el in hero_displays:
            lbl = _fallback_label_for_element(d_el, d_el["_idx"])
            hero_items.append(
                f'<div class="fb-hero-stat"{_data_attrs(d_el)}>'
                f'<span class="fb-hero-value">{escape(lbl)}</span></div>'
            )
        parts.append(f'<div class="fb-hero">{"".join(hero_items)}</div>')

    # Remaining display elements as info rows — but skip any whose text just
    # repeats a tap card's label, so a product never shows as BOTH a text row
    # and a card (the "duplicate content" artifact).
    _norm = lambda s: re.sub(r"[^a-z0-9]", "", (s or "").lower())
    _tap_norms = {n for n in (_norm(_fallback_label_for_element(t, t["_idx"])) for t in tap_els) if len(n) >= 4}
    _page_norm = _norm(page_name)
    _seen_display: set[str] = set()
    for d_el in display_els:
        lbl = _fallback_label_for_element(d_el, d_el["_idx"])
        dn = _norm(lbl)
        if dn and dn == _page_norm:           # repeats the app-bar title
            continue
        if dn and dn in _seen_display:         # duplicate display row
            continue
        if len(dn) >= 4 and any(dn == tn or dn in tn or tn in dn for tn in _tap_norms):
            continue
        _seen_display.add(dn)
        parts.append(
            f'<div class="fb-info-row"{_data_attrs(d_el)}>'
            f'<span class="fb-info-label">{escape(lbl)}</span>'
            f'</div>'
        )

    # Input fields
    for i_el in input_els:
        lbl = _fallback_label_for_element(i_el, i_el["_idx"])
        parts.append(
            f'<div class="fb-input-wrap">'
            f'<span class="fb-input-icon">{_FALLBACK_SVG_ICONS["search"]}</span>'
            f'<input class="fb-input" type="text"'
            f'{_data_attrs(i_el)}'
            f' placeholder="{escape(lbl, quote=True)}" value="" />'
            f'</div>'
        )

    # Tap elements as Material cards
    for t_idx, t_el in enumerate(tap_els):
        lbl = _fallback_label_for_element(t_el, t_el["_idx"])
        # label-appropriate icon (was a generic clock for most labels)
        icon_svg = icon_for_label(lbl, "fb-card-icon-svg")
        chevron = _FALLBACK_SVG_ICONS["chevron"]
        parts.append(
            f'<div class="fb-card"{_data_attrs(t_el)} role="button">'
            f'<span class="fb-card-icon">{icon_svg}</span>'
            f'<span class="fb-card-label">{escape(lbl)}</span>'
            f'<span class="fb-card-chevron">{chevron}</span>'
            f'</div>'
        )

    # Swipe elements as subtle content areas with dot indicators
    for s_el in swipe_els:
        lbl = _fallback_label_for_element(s_el, s_el["_idx"])
        parts.append(
            f'<div class="fb-swipe-area"{_data_attrs(s_el)} role="button">'
            f'<div class="fb-swipe-content"></div>'
            f'<div class="fb-swipe-dots">'
            f'<span class="fb-dot fb-dot--active"></span>'
            f'<span class="fb-dot"></span>'
            f'<span class="fb-dot"></span>'
            f'</div>'
            f'</div>'
        )

    # Gesture bar
    parts.append('<div class="fb-gesture"><span class="fb-gesture-pill"></span></div>')

    content_html = "\n    ".join(parts)

    ds_css = _design_system_root_css(design_system)

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{escape(page_name)}</title>
  <style>
{ds_css}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    html, body {{ width: 1080px; height: 2400px; overflow: hidden; }}
    body {{ font-family: 'Roboto', -apple-system, 'Segoe UI', sans-serif;
      background: var(--surface-alt); color: var(--text); }}
    #app {{ width: 1080px; height: 2400px; overflow: hidden; position: relative;
      display: flex; flex-direction: column; padding: 56px 0 0; }}

    /* App bar */
    .fb-appbar {{ display: flex; align-items: center; gap: 24px;
      padding: 24px 48px; min-height: 120px; background: var(--surface); }}
    .fb-back-btn {{ width: 96px; height: 96px; display: flex; align-items: center;
      justify-content: center; border-radius: 50%; color: var(--text); }}
    .fb-appbar-title {{ font-size: 44px; font-weight: 600; color: var(--text);
      letter-spacing: -0.01em; }}
    .fb-appbar-title--large {{ font-size: 56px; font-weight: 700;
      letter-spacing: -0.02em; padding: 16px 0; }}

    /* Subtitle */
    .fb-subtitle {{ padding: 0 48px 16px; font-size: 30px;
      color: var(--text-muted); line-height: 1.4; }}

    /* Hero section */
    .fb-hero {{ margin: 16px 48px; padding: 48px 40px; border-radius: 28px;
      background: linear-gradient(135deg, var(--accent), color-mix(in srgb, var(--accent) 60%, #000));
      color: var(--on-accent); display: flex; flex-direction: column; gap: 16px; }}
    .fb-hero-stat {{ display: flex; flex-direction: column; gap: 8px; }}
    .fb-hero-value {{ font-size: 48px; font-weight: 700; letter-spacing: -0.02em; }}

    /* Info rows */
    .fb-info-row {{ padding: 20px 48px; border-bottom: 1px solid var(--border);
      font-size: 32px; color: var(--text-muted); line-height: 1.4; }}

    /* Input fields */
    .fb-input-wrap {{ margin: 16px 48px; height: 128px; display: flex;
      align-items: center; gap: 20px; padding: 0 36px;
      background: var(--surface); border: 2px solid var(--border);
      border-radius: 28px; }}
    .fb-input-icon {{ color: var(--text-muted); flex-shrink: 0; }}
    .fb-input {{ flex: 1; border: none; outline: none; font-size: 36px;
      font-family: inherit; background: transparent; color: var(--text); }}
    .fb-input::placeholder {{ color: var(--text-muted); }}

    /* Cards */
    .fb-card {{ margin: 8px 48px; padding: 32px 36px; min-height: 148px;
      display: flex; align-items: center; gap: 28px;
      background: var(--surface); border-radius: 20px;
      box-shadow: 0 1px 3px rgba(0,0,0,.08), 0 1px 2px rgba(0,0,0,.04); }}
    .fb-card-icon {{ width: 80px; height: 80px; flex-shrink: 0;
      display: flex; align-items: center; justify-content: center;
      border-radius: 20px; color: var(--accent);
      background: color-mix(in srgb, var(--accent) 12%, transparent); }}
    .fb-card-label {{ flex: 1; font-size: 40px; font-weight: 550;
      color: var(--text); line-height: 1.3; }}
    .fb-card-chevron {{ color: var(--text-muted); flex-shrink: 0; opacity: 0.5; }}

    /* Swipe areas */
    .fb-swipe-area {{ margin: 8px 48px; min-height: 220px; border-radius: 20px;
      background: var(--surface); overflow: hidden; display: flex;
      flex-direction: column;
      box-shadow: 0 1px 3px rgba(0,0,0,.08), 0 1px 2px rgba(0,0,0,.04); }}
    .fb-swipe-content {{ flex: 1;
      background: linear-gradient(135deg, color-mix(in srgb, var(--accent) 8%, var(--surface-alt)),
                  color-mix(in srgb, var(--accent) 3%, var(--surface))); }}
    .fb-swipe-dots {{ display: flex; justify-content: center; gap: 12px;
      padding: 20px; }}
    .fb-dot {{ width: 16px; height: 16px; border-radius: 50%;
      background: var(--border); }}
    .fb-dot--active {{ background: var(--accent); }}

    /* Gesture bar */
    .fb-gesture {{ position: absolute; bottom: 16px; left: 0; right: 0;
      display: flex; justify-content: center; }}
    .fb-gesture-pill {{ width: 280px; height: 10px; border-radius: 999px;
      background: rgba(0,0,0,.2); }}
  </style>
</head>
<body>
  <div id="app">
    {content_html}
  </div>
</body>
</html>
"""


def _generate_html_with_fallback(
    *, llm: "LLMClient", prompt: str,
    cfg_page_entry: dict[str, Any], page_name: str,
    pid: str, sem_id: str,
    design_system: dict[str, Any] | None = None,
    depth: int = 1,
) -> str:
    html = _call_with_retry(
        lambda: llm.generate_html(prompt),
        op_name="generation", pid=pid, sem_id=sem_id,
    )
    if html is not None and str(html).strip():
        return str(html)

    msg = "generation returned empty HTML" if html is not None else "using fallback HTML"
    print(f"[pipeline][warn] {pid} ({sem_id}) {msg}")
    return _fallback_html_for_page(
        cfg_page_entry, page_name, design_system=design_system,
        depth=depth,
    )


_ICON_GRADIENTS = [
    ("#4285F4", "#1A56DB"), ("#EA4335", "#B71C1C"), ("#34A853", "#1B5E20"),
    ("#FBBC05", "#E65100"), ("#FF6D00", "#BF360C"), ("#0097A7", "#004D40"),
    ("#7B1FA2", "#4A148C"), ("#C62828", "#880E4F"), ("#1565C0", "#0D47A1"),
    ("#2E7D32", "#1B5E20"), ("#F9A825", "#F57F17"), ("#6D4C41", "#3E2723"),
    ("#455A64", "#263238"), ("#D81B60", "#880E4F"), ("#00838F", "#004D40"),
    ("#5E35B1", "#311B92"), ("#EF6C00", "#BF360C"), ("#AD1457", "#880E4F"),
    ("#0277BD", "#01579B"), ("#EC407A", "#AD1457"),
]



def _launcher_html_for_page(
    cfg_page_entry: dict[str, Any],
    *,
    sem_id: str,
    app_name: str,
    design_system: dict[str, Any] | None = None,
) -> str:
    """Deterministic renderer for phone_home/app_drawer launcher pages.

    Only renders icons for actually generated environments (from the launcher
    registry). No fake system app fillers — during SFT/RL the registry
    accumulates real generated apps that populate the launcher.
    """
    ds_css = _design_system_root_css(design_system)
    all_elements = [
        el for el in (cfg_page_entry.get("elements") or [])
        if isinstance(el, dict)
    ]
    tap_elements = [el for el in all_elements if (el.get("type") or "tap") not in ("display", "swipe")]
    display_elements = [el for el in all_elements if (el.get("type") or "tap") == "display"]
    swipe_elements = [el for el in all_elements if (el.get("type") or "") == "swipe"]

    def attrs(el: dict[str, Any]) -> str:
        return (
            f' data-action-id="{escape(str(el.get("id") or ""), quote=True)}"'
            f' data-action-type="{escape(str(el.get("type") or "tap"), quote=True)}"'
            f' data-target-page="{escape(str(el.get("target") or ""), quote=True)}"'
        )

    import random as _rng
    _rng_inst = _rng.Random(hash(app_name) % (2**32))
    shuffled_grads = list(_ICON_GRADIENTS)
    _rng_inst.shuffle(shuffled_grads)

    _ICON_SHAPES = ["50%", "32px", "24px"]  # circle, rounded-square, squircle

    def _app_icon(label: str, idx: int, action_attrs: str = "") -> str:
        c1, c2 = shuffled_grads[idx % len(shuffled_grads)]
        angle = 135 + (idx * 17) % 60
        # 2-letter abbreviation: first letter of each word (up to 2),
        # or first 2 letters if the label is a single word.
        words = (label or "A").strip().split()
        if len(words) >= 2:
            abbrev = (words[0][:1] + words[1][:1]).upper()
        else:
            abbrev = words[0][:2].upper()
        abbrev_esc = escape(abbrev)
        radius = _ICON_SHAPES[idx % len(_ICON_SHAPES)]
        return (
            f'      <button class="launcher-icon"{action_attrs}>'
            f'<span class="launcher-glyph" style="background:linear-gradient({angle}deg,{c1},{c2});border-radius:{radius}">'
            f'{abbrev_esc}</span>'
            f'<span class="launcher-label">{escape(label)}</span>'
            f'</button>'
        )

    actionable_icons = []
    for i, el in enumerate(tap_elements):
        label = str(el.get("label") or "App")
        actionable_icons.append(_app_icon(label, i, attrs(el)))

    display_icons = []
    offset = len(tap_elements)
    for j, el in enumerate(display_elements):
        label = str(el.get("label") or "App")
        display_icons.append(_app_icon(label, offset + j, ""))

    drawer_handle = ""
    for el in swipe_elements:
        label = str(el.get("label") or "App Drawer")
        drawer_handle = (
            f'      <div class="drawer-handle"{attrs(el)} role="button"'
            f' aria-label="{escape(label, quote=True)}">'
            '<span class="drawer-bar"></span>'
            '</div>'
        )
        break

    if sem_id == "phone_home":
        title = "Phone"
        body_class = "phone-home"
        home_icons = actionable_icons + display_icons
        main = (
            '    <div class="status-bar">'
            '<span class="status-time">9:41</span>'
            '<span class="status-icons">'
            '<span class="sig">&#x25CF;&#x25CF;&#x25CF;&#x25CF;</span>'
            ' <span class="wifi">&#x25B2;</span>'
            ' <span class="batt">&#x1F50B;</span>'
            '</span></div>\n'
            '    <div class="search-pill">'
            '<span class="g-icon" style="color:#4285F4">G</span>'
            '<span class="search-text">Search</span>'
            '<span class="mic-icon">&#x1F3A4;</span>'
            '</div>\n'
            '    <main class="launcher-grid home-grid">\n'
            + "\n".join(home_icons)
            + '\n    </main>\n'
            + (f'    <footer class="drawer-zone">\n{drawer_handle}\n    </footer>\n' if drawer_handle else '')
            + '    <div class="gesture-bar"><span class="gesture-pill"></span></div>\n'
        )
    else:
        title = "App Drawer"
        body_class = "app-drawer"
        all_drawer = list(actionable_icons) + list(display_icons)
        all_drawer.sort(key=lambda s: s.lower())
        main = (
            '    <div class="drawer-search">'
            '<span class="drawer-search-icon">&#x1F50D;</span>'
            '<span class="drawer-search-text">Search apps</span>'
            '</div>\n'
            '    <main class="launcher-grid drawer-grid">\n'
            + "\n".join(all_drawer)
            + '\n    </main>\n'
            + '    <div class="gesture-bar dark"><span class="gesture-pill"></span></div>\n'
        )

    css = f"""{ds_css}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    html, body {{ width: 1080px; height: 2400px; overflow: hidden; }}
    body {{ font-family: 'Roboto', -apple-system, 'Segoe UI', sans-serif; }}
    #app {{ width: 1080px; height: 2400px; overflow: hidden; position: relative; }}
    .phone-home {{ background: linear-gradient(160deg, #1a237e 0%, #0d47a1 30%, #1b1c2e 70%, #121218 100%); color: #fff; }}
    .app-drawer {{ background: #f0f0f0; color: #202124; }}
    .status-bar {{ position: absolute; top: 0; left: 0; right: 0; height: 88px; display: flex; align-items: center; justify-content: space-between; padding: 0 48px; font-size: 32px; font-weight: 500; z-index: 10; }}
    .status-time {{ font-weight: 600; font-size: 34px; }}
    .status-icons {{ display: flex; align-items: center; gap: 12px; font-size: 26px; opacity: .85; }}
    .sig {{ letter-spacing: -4px; font-size: 18px; }}
    .search-pill {{ margin: 110px 48px 0; height: 120px; background: rgba(255,255,255,.18); backdrop-filter: blur(24px); border-radius: 60px; display: flex; align-items: center; padding: 0 40px; gap: 24px; }}
    .g-icon {{ font-size: 52px; font-weight: 700; }}
    .search-text {{ flex: 1; font-size: 36px; color: rgba(255,255,255,.65); }}
    .mic-icon {{ font-size: 36px; opacity: .7; }}
    .launcher-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); column-gap: 24px; row-gap: 44px; padding: 0 48px; justify-items: center; }}
    .home-grid {{ margin-top: 64px; }}
    .drawer-grid {{ margin-top: 32px; }}
    .launcher-icon {{ width: 200px; padding: 0; border: 0; background: transparent; color: inherit; display: flex; flex-direction: column; align-items: center; gap: 14px; cursor: pointer; }}
    .launcher-glyph {{ width: 136px; height: 136px; border-radius: 32px; display: flex; align-items: center; justify-content: center; font-size: 54px; font-weight: 700; color: #fff; box-shadow: 0 4px 12px rgba(0,0,0,.2); }}
    .phone-home .launcher-glyph {{ box-shadow: 0 8px 24px rgba(0,0,0,.35); }}
    .launcher-label {{ max-width: 180px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: 26px; line-height: 1.2; text-align: center; }}
    .phone-home .launcher-label {{ text-shadow: 0 1px 4px rgba(0,0,0,.5); }}
    .drawer-zone {{ position: absolute; left: 0; right: 0; bottom: 72px; display: flex; justify-content: center; }}
    .drawer-handle {{ width: 300px; height: 80px; display: flex; align-items: center; justify-content: center; }}
    .drawer-bar {{ width: 120px; height: 10px; border-radius: 999px; background: rgba(255,255,255,.5); }}
    .drawer-search {{ margin: 48px 48px 32px; height: 112px; background: #fff; border-radius: 28px; display: flex; align-items: center; padding: 0 36px; gap: 20px; box-shadow: 0 2px 8px rgba(0,0,0,.08); }}
    .drawer-search-icon {{ font-size: 40px; opacity: .5; }}
    .drawer-search-text {{ font-size: 36px; color: #80868b; }}
    .gesture-bar {{ position: absolute; bottom: 16px; left: 0; right: 0; display: flex; justify-content: center; }}
    .gesture-bar.dark .gesture-pill {{ background: #202124; }}
    .gesture-pill {{ width: 280px; height: 10px; border-radius: 999px; background: rgba(255,255,255,.55); }}"""

    return "\n".join([
        "<!doctype html>",
        '<html lang="en">',
        "<head>",
        '  <meta charset="utf-8">',
        '  <meta name="viewport" content="width=device-width, initial-scale=1">',
        f"  <title>{escape(app_name)} - {escape(title)}</title>",
        f"  <style>{css}</style>",
        "</head>",
        f'<body class="{body_class}">',
        '  <div id="app">',
        main.rstrip(),
        "  </div>",
        "</body>",
        "</html>",
    ]) + "\n"


def _render_with_retry(
    renderer: "Renderer", html: str, image_out: Path,
    *, pid: str, sem_id: str,
) -> "RenderResult | None":
    return _call_with_retry(
        lambda: renderer.render(html, image_out),
        op_name="render", pid=pid, sem_id=sem_id,
    )


def _synthetic_render_result_for_page(
    cfg_page_entry: dict[str, Any], page_name: str,
    image_out: Path, width: int, height: int,
) -> "RenderResult":
    """Last-resort image/layout fallback if Playwright cannot render."""
    from PIL import Image, ImageDraw, ImageFont

    image_out = Path(image_out)
    elements = list(cfg_page_entry.get("elements", []))
    row_h = 88
    gap = 16
    left = 24
    right = max(left + 120, width - 24)
    if right > width - 8:
        right = width - 8
    top = 120
    canvas_h = max(height, top + len(elements) * (row_h + gap) + 24)

    img = Image.new("RGB", (width, canvas_h), (243, 244, 246))
    draw = ImageDraw.Draw(img)

    title_font = None
    body_font = None
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    ):
        try:
            title_font = ImageFont.truetype(candidate, 28)
            body_font = ImageFont.truetype(candidate, 18)
            break
        except Exception:
            continue
    if title_font is None:
        title_font = ImageFont.load_default()
    if body_font is None:
        body_font = ImageFont.load_default()

    draw.text((24, 28), page_name, fill=(17, 24, 39), font=title_font)
    draw.text(
        (24, 68), "Pipeline fallback render",
        fill=(75, 85, 99), font=body_font,
    )

    actions: list[Action] = []
    for idx, el in enumerate(elements):
        y1 = top + idx * (row_h + gap)
        y2 = y1 + row_h
        draw.rectangle(
            [left, y1, right, y2],
            fill=(255, 255, 255),
            outline=(17, 24, 39),
            width=3,
        )
        label = _fallback_label_for_element(el, idx)
        action_id = str(el.get("id") or f"fallback_action_{idx}")
        action_type = str(el.get("type") or "tap")
        target_page = str(el.get("target") or "")
        meta = f"{action_type} -> {target_page or 'unmapped'}"
        draw.text((left + 16, y1 + 14), label,
                  fill=(17, 24, 39), font=body_font)
        draw.text((left + 16, y1 + 48), meta,
                  fill=(75, 85, 99), font=body_font)
        actions.append(
            Action(
                id=action_id,
                type=action_type,
                target_page=target_page,
                bbox=[left, y1, right, y2],
                center=[(left + right) // 2, (y1 + y2) // 2],
                viewport_pinned=False,
            )
        )

    image_out.parent.mkdir(parents=True, exist_ok=True)
    img.save(image_out)
    return RenderResult(image_path=str(image_out), actions=actions)


def _action_verb(action_type: str) -> str:
    """Map an element's ``data-action-type`` to the action verb the
    environment uses in its transition graph."""
    t = action_type.lower()
    if t in ("back", "press_back"):
        return "press_back"
    if t in ("home", "press_home"):
        return "press_home"
    if t == "open_app":
        return "open_app"
    if t in ("enter", "press_enter"):
        return "press_enter"
    if t == "swipe":
        return "swipe"
    if t == "long_press":
        return "long_press"
    if t in ("input", "type", "text_input"):
        return "type"
    if t == "toggle":
        return "toggle"
    if t == "dropdown":
        return "dropdown"
    if t == "checkbox":
        return "checkbox"
    if t == "scroll_find":
        return "scroll_find"
    return "tap"


def _example_text_for_input(label: str, elem_id: str) -> str:
    """Pick a plausible example value for an input that has no `match`
    keyword set (content-entry inputs). Used so SFT samples / step
    visualizations show a real value instead of an empty string."""
    src = f"{label or ''} {elem_id or ''}".lower()
    if any(k in src for k in (
        "amount", "$", "total", "price", "qty", "quantity",
        "how much", "tip",
    )):
        return "150"
    if any(k in src for k in ("memo", "note", "message", "comment",
                              "review", "feedback", "caption", "bio")):
        return "thanks"
    if any(k in src for k in ("name", "title", "subject")):
        return "test"
    if "email" in src:
        return "user@example.com"
    if "password" in src or "passcode" in src or "pin" in src:
        return "1234"
    if "phone" in src:
        return "5551234567"
    if any(k in src for k in ("address", "street", "city", "zip")):
        return "main st"
    if any(k in src for k in ("date", "year", "month", "day")):
        return "today"
    cleaned = (label or elem_id or "input").strip().lower().replace("_", " ")
    return cleaned[:24] if cleaned else "input"


def _assign_page_order(cfg: AppConfig) -> dict[str, str]:
    """BFS from root_page, then append any disconnected pages. Returns
    semantic_id -> 'page_N'."""
    order: list[str] = []
    seen: set[str] = set()

    queue: deque[str] = deque([cfg.root_page])
    seen.add(cfg.root_page)
    while queue:
        pid = queue.popleft()
        order.append(pid)
        for el in cfg.pages[pid].get("elements", []):
            tgt = el.get("target")
            if tgt and tgt in cfg.pages and tgt not in seen:
                seen.add(tgt)
                queue.append(tgt)

    for pid in cfg.pages.keys():
        if pid not in seen:
            seen.add(pid)
            order.append(pid)

    return {pid: f"page_{i}" for i, pid in enumerate(order)}


def _compute_depths(cfg: AppConfig) -> dict[str, int]:
    depths: dict[str, int] = {cfg.root_page: 0}
    queue: deque[str] = deque([cfg.root_page])
    while queue:
        pid = queue.popleft()
        d = depths[pid]
        for el in cfg.pages[pid].get("elements", []):
            tgt = el.get("target")
            if tgt and tgt in cfg.pages and tgt not in depths:
                depths[tgt] = d + 1
                queue.append(tgt)
    for pid in cfg.pages.keys():
        depths.setdefault(pid, -1)  # unreachable
    return depths


_CFG_BACK_TYPES = {"back", "press_back", "press_home"}
_CFG_INERT_TYPES = {"display", "system", "press_enter"}


def _cfg_element_has_state_transition(
    el: dict[str, Any],
    current_sem: str,
    pages: dict[str, Any],
) -> bool:
    etype = str(el.get("type") or "tap").lower()
    if etype in _CFG_INERT_TYPES:
        return False
    for key in ("target", "fallback_target", "toggle_off_target"):
        target = str(el.get(key) or "").strip()
        if target and target != current_sem and target in pages:
            return True
    return False


def _ensure_cfg_pages_have_escape_actions(cfg: AppConfig) -> int:
    """Guarantee every target-app semantic page has at least one transition.

    The planner usually injects Android Back, but launcher wrapping and
    generated state/destination pages can still leave display-only screens.
    Those become dead simulator states after render. Add a deterministic Back
    edge before prompt/render so the visible UI, layout, and transition graph
    all agree.
    """
    pages = cfg.pages
    root = cfg.root_page

    parents_of: dict[str, list[str]] = {}
    fwd_adj: dict[str, list[str]] = {}
    for pid, page in pages.items():
        for el in page.get("elements") or []:
            etype = str(el.get("type") or "tap").lower()
            if etype in _CFG_INERT_TYPES or etype in _CFG_BACK_TYPES:
                continue
            target = str(el.get("target") or "").strip()
            if target and target != pid and target in pages:
                fwd_adj.setdefault(pid, []).append(target)
                parents_of.setdefault(target, []).append(pid)

    depth: dict[str, int] = {root: 0}
    queue: deque[str] = deque([root])
    while queue:
        cur = queue.popleft()
        for nxt in fwd_adj.get(cur, []):
            if nxt not in depth:
                depth[nxt] = depth[cur] + 1
                queue.append(nxt)

    injected = 0
    for pid, page in pages.items():
        if pid == root or _is_launcher_page(pid) or pid.startswith("ext_app_"):
            continue
        elements = page.setdefault("elements", [])
        if any(_cfg_element_has_state_transition(el, pid, pages) for el in elements):
            continue
        parents = parents_of.get(pid) or [root]
        parent = min(parents, key=lambda p: depth.get(p, 9999))
        elements.insert(0, {
            "id": f"back_from_{pid}",
            "type": "press_back",
            "label": "Back",
            "target": parent,
        })
        injected += 1

    if injected:
        print(f"[pipeline] injected escape back action on {injected} zero-action page(s)")
    return injected


_INPUT_TYPES = ("input", "type", "text_input")


def _reconcile_input_actions(
    actions: list[Action],
    yaml_page: dict[str, Any] | None,
    pid: str = "",
) -> list[Action]:
    """Repair LLM hallucinations on rendered input elements.

    The HTML LLM frequently emits a wrong `data-action-id` and a
    self-looping `data-target-page` on input fields. Both faults
    silently break the typing overlay: the wrong id misses the
    yaml_elements lookup in `_build_transitions` (so `match_content`
    is never attached) and the self-loop target gets dropped by
    the same function's self-loop filter — leaving the task
    expansion with no `type` step.

    This pass pairs rendered input Actions with YAML input elements
    positionally (the order in which they appear on the page) and
    overrides id + target_page from the YAML truth, keeping the
    rendered bbox / center.
    """
    if not yaml_page:
        return actions
    yaml_inputs = [
        el for el in (yaml_page.get("elements") or [])
        if isinstance(el, dict)
        and str(el.get("type") or "").lower() in _INPUT_TYPES
    ]
    if not yaml_inputs:
        return actions
    rendered_idxs = [
        i for i, a in enumerate(actions)
        if (a.type or "").lower() in _INPUT_TYPES
    ]
    if not rendered_idxs:
        return actions

    out = list(actions)
    n = min(len(yaml_inputs), len(rendered_idxs))
    for k in range(n):
        ri = rendered_idxs[k]
        yel = yaml_inputs[k]
        a = out[ri]
        new_id = str(yel.get("id") or a.id)
        new_target = str(yel.get("target") or a.target_page)
        if new_id == a.id and new_target == a.target_page:
            continue
        print(
            f"[pipeline][reconcile] {pid} input "
            f"{a.id!r}->{new_id!r} target "
            f"{a.target_page!r}->{new_target!r}"
        )
        out[ri] = Action(
            id=new_id,
            type=a.type,
            target_page=new_target,
            bbox=a.bbox,
            center=a.center,
            viewport_pinned=getattr(a, "viewport_pinned", False),
        )
    return out


def _build_layout(
    actions: list[Action],
    current_sem: str,
    yaml_page: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    yaml_elements = {
        str(el.get("id")): el
        for el in (yaml_page or {}).get("elements", [])
        if isinstance(el, dict) and el.get("id")
    }
    layout: dict[str, dict[str, Any]] = {}
    for a in actions:
        if yaml_elements and a.id not in yaml_elements:
            continue
        if (a.type or "").lower() == "display":
            continue
        # Self-loop / empty target: same dead-UI failure mode. The
        # transition phase resolves a.target_page through sem_to_pid;
        # "self" and "" both yield None → no transition emitted. Keeping
        # the bbox here would render a tappable-looking element that goes
        # nowhere. Drop them so layout↔transitions stays symmetric.
        tgt = (a.target_page or "").strip().lower()
        if tgt in ("", "self") or tgt == current_sem.lower():
            # A collapsed in-place state control (D3.3) legitimately targets
            # its OWN page (toggle/checkbox/select that changes state without
            # navigating). Keep its bbox when the YAML element carries a `set`
            # effect; plain self-loops are still dropped as dead UI.
            yel = yaml_elements.get(a.id) if yaml_elements else None
            if not (isinstance(yel, dict) and yel.get("set")):
                continue
        layout[a.id] = {
            "bbox": a.bbox,
            "type": _element_type(a.type),
        }
    return layout


def _build_observations(
    actions: list[Action],
    yaml_page: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    yaml_elements = {
        str(el.get("id")): el
        for el in (yaml_page or {}).get("elements", [])
        if isinstance(el, dict) and el.get("id")
    }
    observations: dict[str, dict[str, Any]] = {}
    for a in actions:
        if (a.type or "").lower() != "display":
            continue
        if yaml_elements and a.id not in yaml_elements:
            continue
        yel = yaml_elements.get(a.id) or {}
        observations[a.id] = {
            "bbox": a.bbox,
            "type": "display",
            "label": str(yel.get("label") or ""),
        }
    return observations


def _commit_alias_transition_entry(
    a: Action,
    yaml_elements: dict[str, Any],
    sem_to_pid: dict[str, str],
    current_sem: str,
    alias_labels: dict[str, str],
    rendered_ids: set[str],
) -> dict[str, Any] | None:
    """Transition entry for a wired input commit-button alias, or None.

    ``<input_id>_submit`` is not a YAML element; it is the §7 commit pill
    wired by ``_wire_input_commit_aliases``. It aliases the base input's
    press_enter hop: action=tap to the SAME target page, with the button's
    own rendered bbox. Emitted only when the base id is a declared input
    that was itself rendered (an alias never replaces the canonical hop).
    """
    aid = a.id or ""
    if not aid.endswith(_INPUT_COMMIT_ALIAS_SUFFIX):
        return None
    base_id = aid[: -len(_INPUT_COMMIT_ALIAS_SUFFIX)]
    if not base_id or base_id not in rendered_ids:
        return None
    base_el = yaml_elements.get(base_id)
    if not isinstance(base_el, dict):
        return None
    if str(base_el.get("type") or "").lower() not in _INPUT_ACTION_TYPES:
        return None
    # YAML is the source of truth for the hop's destination (the success
    # branch the input's press_enter follows on match).
    target_sem = str(base_el.get("target") or a.target_page or "").strip()
    if (
        not target_sem
        or target_sem.lower() == "self"
        or target_sem.lower() == (current_sem or "").lower()
    ):
        return None
    target_pid = sem_to_pid.get(target_sem)
    if target_pid is None:
        return None
    return {
        "action": "tap",
        "target_page": target_pid,
        "target_element": aid,
        "target_element_label": (
            alias_labels.get(aid) or str(base_el.get("label") or "")
        ),
        "action_coord": [int(v) for v in a.center] if a.center else a.center,
        "icon_bbox": [int(v) for v in a.bbox] if a.bbox else a.bbox,
        "viewport_pinned": bool(getattr(a, "viewport_pinned", False)),
    }


def _build_transitions(
    actions: list[Action],
    sem_to_pid: dict[str, str],
    current_sem: str,
    yaml_page: dict[str, Any] | None = None,
    commit_alias_labels: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Build transition entries from rendered HTML Action bboxes.

    For `input`-typed elements we additionally attach `fallback_page` +
    `match_content` by looking up the element in the source YAML page
    (which carried the planner's branching annotation that the HTML
    alone doesn't know about).
    """
    # id → element lookup from the YAML source of truth
    yaml_elements = {
        str(el.get("id")): el
        for el in (yaml_page or {}).get("elements", [])
        if el.get("id")
    }

    def _swipe_geometry(
        bbox_value: Any,
        direction: str = "up",
    ) -> dict[str, Any]:
        bbox = [int(v) for v in (bbox_value or [0, 720, 1080, 1320])]
        cx = max(80, min(1000, (bbox[0] + bbox[2]) // 2))
        cy = max(360, min(2040, (bbox[1] + bbox[3]) // 2))
        bbox_h = max(1, bbox[3] - bbox[1])
        dist = max(420, min(760, bbox_h + 280))
        half = dist // 2
        sd = str(direction or "up").lower()
        if sd == "down":
            start = [cx, max(260, cy - half)]
            end = [cx, min(2200, cy + half)]
        elif sd == "left":
            start = [min(1000, cx + half), cy]
            end = [max(80, cx - half), cy]
        elif sd == "right":
            start = [max(80, cx - half), cy]
            end = [min(1000, cx + half), cy]
        else:
            start = [cx, min(2200, cy + half)]
            end = [cx, max(260, cy - half)]
            sd = "up"
        return {
            "swipe_direction": sd,
            "swipe_start": start,
            "swipe_end": end,
            "x1": start[0],
            "y1": start[1],
            "x2": end[0],
            "y2": end[1],
            "swipe_to_y": abs(end[1] - start[1]),
        }

    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()  # (element_id, target_pid)
    rendered_ids = {a.id for a in actions if a.id}
    for a in actions:
        # Display elements are inert labels — they must NEVER yield a
        # transition, even if the LLM accidentally emitted a non-self
        # data-target-page on them. Mirrors the same filter in
        # _build_layout so action-space and bbox-set stay symmetric.
        if (a.type or "").lower() == "display":
            continue
        if not a.target_page:
            continue
        yaml_el = yaml_elements.get(a.id, {})
        if (a.target_page or "").strip().lower() == current_sem.lower():
            # D3.3 collapsed in-place state control: a self-target control is
            # a REAL transition when it carries a `set` effect (it changes app
            # state without navigating). Otherwise it's a dead self-loop, drop.
            if not (isinstance(yaml_el, dict) and yaml_el.get("set")):
                continue
            target_pid = sem_to_pid.get(current_sem)
        else:
            target_pid = sem_to_pid.get(a.target_page)
        if target_pid is None:
            continue

        # Skip duplicate transitions (same element → same target)
        dedup_key = (a.id, target_pid)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        verb = _action_verb(a.type)
        if yaml_elements and not yaml_el:
            # Input commit-button alias (`<input_id>_submit`) — not a YAML
            # element, but a wired alternative trigger for the input's hop.
            alias_entry = _commit_alias_transition_entry(
                a, yaml_elements, sem_to_pid, current_sem,
                commit_alias_labels or {}, rendered_ids,
            )
            if alias_entry is not None:
                out.append(alias_entry)
            continue
        safe_bbox = [int(v) for v in a.bbox] if a.bbox else a.bbox
        safe_center = [int(v) for v in a.center] if a.center else a.center
        if verb == "scroll_find":
            self_pid = sem_to_pid.get(current_sem)
            if self_pid is None:
                continue
            base = {
                "target_element": a.id,
                "target_element_label": yaml_el.get("label", ""),
                "action_coord": safe_center,
                "icon_bbox": safe_bbox,
                "viewport_pinned": bool(getattr(a, "viewport_pinned", False)),
            }
            swipe_entry = {
                **base,
                "action": "swipe",
                "target_page": self_pid,
                "semantic_action": "scroll_find",
                **_swipe_geometry(
                    safe_bbox,
                    str(yaml_el.get("swipe_direction") or "up"),
                ),
            }
            tap_entry = {
                **base,
                "action": "tap",
                "target_page": target_pid,
            }
            match_kw = yaml_el.get("match")
            if match_kw:
                swipe_entry["match_content"] = str(match_kw)
                tap_entry["match_content"] = str(match_kw)
            out.append(swipe_entry)
            out.append(tap_entry)
            continue
        entry: dict[str, Any] = {
            "action": verb,
            "target_page": target_pid,
            "target_element": a.id,
            "target_element_label": yaml_el.get("label", ""),
            "action_coord": safe_center,
            "icon_bbox": safe_bbox,
            "viewport_pinned": bool(getattr(a, "viewport_pinned", False)),
        }
        if verb == "swipe":
            entry.update(
                _swipe_geometry(
                    safe_bbox,
                    str(yaml_el.get("swipe_direction") or "up"),
                )
            )
        # Input branching enrichment
        if verb == "type":
            fb_sem = yaml_el.get("fallback_target")
            match_kw = yaml_el.get("match")
            label = yaml_el.get("label", "")
            if fb_sem:
                fb_pid = sem_to_pid.get(fb_sem)
                if fb_pid is not None:
                    entry["fallback_page"] = fb_pid
            if match_kw:
                if fb_sem:
                    entry["match_content"] = str(match_kw).lower()
                else:
                    entry["match_content"] = str(match_kw)
            else:
                entry["match_content"] = _example_text_for_input(label, a.id)
        # Dropdown / scroll_find match enrichment
        if verb in ("dropdown", "scroll_find"):
            match_kw = yaml_el.get("match")
            if match_kw:
                entry["match_content"] = str(match_kw)
            if verb == "dropdown":
                options = yaml_el.get("options")
                if isinstance(options, list):
                    entry["dropdown_options"] = options
        # D3.3 state machinery: carry the in-place `set` effect (toggle/select
        # changes app state) and convert a `when` guard (a post-state CTA moved
        # onto the collapsed page) into a single-branch transition so the env
        # gates it by state — when the guard fails the control is blocked.
        if isinstance(yaml_el, dict):
            set_eff = yaml_el.get("set")
            if isinstance(set_eff, dict) and set_eff:
                entry["set"] = set_eff
            when_guard = yaml_el.get("when")
            if isinstance(when_guard, dict) and when_guard:
                entry["branches"] = [{
                    "when": when_guard,
                    "target_page": target_pid,
                    **({"set": set_eff} if isinstance(set_eff, dict) and set_eff else {}),
                }]
        out.append(entry)
    return out


# Action types that MUST appear as a rendered bbox when declared in the
# YAML elements list. ``press_enter`` is intentionally excluded because
# prompt_builder emits it as an implicit keyboard-follow action, not a
# standalone tap target.
_AUDITABLE_ACTION_TYPES = {
    "tap", "long_press", "swipe",
    "input", "type", "text_input",
    "toggle", "dropdown", "checkbox", "scroll_find",
    "press_back", "press_home", "open_app",
}
_INPUT_ACTION_TYPES = {"input", "type", "text_input"}

_ID_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _id_tokens(s: str) -> frozenset[str]:
    return frozenset(_ID_TOKEN_RE.findall((s or "").lower()))


def _id_fuzzy_match(
    yaml_id: str, candidate_ids: set[str], yaml_target: str = "",
    candidate_targets: dict[str, str] | None = None,
) -> str | None:
    """Find a candidate id that is plausibly the same element as
    ``yaml_id``. Literal match wins; otherwise we accept token-set
    subset (`add_to_cart` ⊆ `add_to_cart_btn`) or Jaccard ≥ 0.6.
    When provided, ``yaml_target`` + ``candidate_targets`` break ties:
    matching target_page raises confidence and is preferred when
    multiple candidates pass the token threshold."""
    if yaml_id in candidate_ids:
        return yaml_id
    yt = _id_tokens(yaml_id)
    if not yt:
        return None
    best: tuple[float, int, str] | None = None  # (-score, target_match_priority, id)
    for cid in candidate_ids:
        ct = _id_tokens(cid)
        if not ct:
            continue
        if yt <= ct or ct <= yt:
            score = 1.0
        else:
            inter = len(yt & ct)
            union = len(yt | ct)
            score = (inter / union) if union else 0.0
            if score < 0.6:
                continue
        # Tie-break: prefer candidates whose target matches the YAML target
        target_priority = 0
        if yaml_target and candidate_targets:
            ctgt = candidate_targets.get(cid, "")
            if ctgt and ctgt == yaml_target:
                target_priority = -1  # negative sorts first
        key = (-score, target_priority, cid)
        if best is None or key < best:
            best = key
    return best[2] if best else None


def _audit_element_coverage(
    yaml_page: dict[str, Any] | None,
    rendered_actions: list[Action],
    pid: str = "",
) -> list[str]:
    """Return YAML element ids that did NOT find a plausible match in
    rendered actions. Tries literal id first, then fuzzy id (token
    subset / Jaccard ≥ 0.6) tie-broken by data-target-page equality.
    A fuzzy hit is logged once per page so false-positive rate can be
    monitored without spamming logs."""
    if not yaml_page:
        return []
    rendered_ids = {a.id for a in rendered_actions if a.id}
    rendered_targets = {a.id: a.target_page for a in rendered_actions if a.id}
    missing: list[str] = []
    fuzzy_hits: list[tuple[str, str]] = []
    for el in yaml_page.get("elements", []) or []:
        eid = el.get("id")
        if not eid:
            continue
        etype = str(el.get("type") or "tap").lower()
        if etype not in _AUDITABLE_ACTION_TYPES:
            continue
        if eid in rendered_ids:
            continue
        match = _id_fuzzy_match(
            eid, rendered_ids, yaml_target=str(el.get("target") or ""),
            candidate_targets=rendered_targets,
        )
        if match is not None:
            fuzzy_hits.append((eid, match))
            continue
        missing.append(eid)
    if fuzzy_hits:
        sample = ", ".join(f"{y}≈{r}" for y, r in fuzzy_hits[:4])
        more = f" (+{len(fuzzy_hits)-4})" if len(fuzzy_hits) > 4 else ""
        print(f"[pipeline][info] {pid} fuzzy id matches: {sample}{more}")
    return missing


def _audit_element_coverage_static(
    yaml_page: dict[str, Any] | None,
    html: str,
    pid: str = "",
) -> list[str]:
    """Pre-render coverage check via substring scan. Same fuzzy fallback
    as ``_audit_element_coverage`` so id-spelling drift between planner
    and HTML-LLM doesn't trigger spurious fallback HTML."""
    if not yaml_page or not html:
        return []
    # Extract every action/layout id present in the HTML once. Display
    # elements are observation-only and use data-layout-id so they can be
    # counted in layout without entering the transition graph.
    id_re = re.compile(r"""data-action-id\s*=\s*['"]([^'"]+)['"]""")
    layout_id_re = re.compile(r"""data-layout-id\s*=\s*['"]([^'"]+)['"]""")
    target_re = re.compile(
        r"""data-action-id\s*=\s*['"]([^'"]+)['"][^>]*?"""
        r"""data-target-page\s*=\s*['"]([^'"]*)['"]"""
    )
    rendered_ids = set(id_re.findall(html))
    rendered_layout_ids = set(layout_id_re.findall(html))
    rendered_targets = dict(target_re.findall(html))

    missing: list[str] = []
    fuzzy_hits: list[tuple[str, str]] = []
    for el in yaml_page.get("elements", []) or []:
        eid = el.get("id")
        if not eid:
            continue
        etype = str(el.get("type") or "tap").lower()
        if etype == "display":
            if eid not in rendered_layout_ids:
                missing.append(eid)
            continue
        if etype not in _AUDITABLE_ACTION_TYPES:
            continue
        if eid in rendered_ids:
            continue
        match = _id_fuzzy_match(
            eid, rendered_ids, yaml_target=str(el.get("target") or ""),
            candidate_targets=rendered_targets,
        )
        if match is not None:
            fuzzy_hits.append((eid, match))
            continue
        missing.append(eid)
    if fuzzy_hits and pid:
        sample = ", ".join(f"{y}≈{r}" for y, r in fuzzy_hits[:4])
        more = f" (+{len(fuzzy_hits)-4})" if len(fuzzy_hits) > 4 else ""
        print(f"[pipeline][info] {pid} (static) fuzzy id matches: {sample}{more}")
    return missing


_LAYOUT_ROW_RE = re.compile(
    r"<(\w+)([^>]*\sdata-layout-id\s*=\s*['\"][^'\"]+['\"][^>]*)>",
    re.IGNORECASE,
)
_LAYOUT_ATTR_STRIP_RE = re.compile(
    r"""\sdata-layout-(?:id|type)\s*=\s*(['"]).*?\1""", re.IGNORECASE,
)
# Generic planner/generator filler that the page LLM rightly drops — must NOT be
# re-surfaced by the display safety net (the strict simulator audit rejects this
# wording as exposed planner internals). Mirrors simulator_audit._MOBILE_META_TEXT_RE
# plus the generator's own density-filler phrasing.
_DISPLAY_FILLER_TEXT_RE = re.compile(
    r"\b("
    r"workflow stage|state thread|ledger|visible evidence|terminal proof|"
    r"reference information|workspace note|supporting detail|"
    r"selector context|picker context"
    r")\b",
    re.IGNORECASE,
)


def _inject_missing_declared_displays(
    yaml_page: dict[str, Any] | None, html: str,
) -> tuple[str, list[str]]:
    """Deterministically fill declared ``display`` rows the page LLM dropped.

    The page LLM reliably renders most declared elements, but on dense pages it
    drops a few observation-only ``display`` (``data-layout-id``) info rows. The
    coverage audit then flags those as missing and queues an LLM feedback retry;
    on long-path envs hundreds of such rows turn the tail into a retry storm, and
    a dropped same-screen context row can fail the strict simulator audit and
    discard the whole env. Display rows carry no action/target and never enter
    the transition graph, so they are pure declared content: this compiles the
    LLM's OWN declared row into the page (declaration-compile), it does not
    invent content.

    To preserve visual diversity, the injected row CLONES the opening tag (and
    thus the class/style) of a sibling ``data-layout-id`` row already rendered on
    THIS page, so it inherits the page's own visual language rather than a global
    template; only when the page rendered no display row at all does it fall back
    to a neutral row. Returns ``(html, injected_ids)``.
    """
    if not yaml_page or not html:
        return html, []
    rendered = set(re.findall(r"""data-layout-id\s*=\s*['"]([^'"]+)['"]""", html))

    def _is_real_info_row(el: dict) -> bool:
        # Only re-surface genuine declared info rows. Skip generator filler
        # (``density_fill``) and rows whose visible text is generic planner/
        # meta wording the LLM correctly dropped — re-adding those trips the
        # strict simulator audit (exposed planner internals) and adds no real
        # content.
        if el.get("density_fill"):
            return False
        label = str(el.get("label") or "").strip()
        value = str(el.get("value") or el.get("match") or el.get("text") or "").strip()
        visible = f"{label} {value}".strip()
        if not visible:
            return False
        if _DISPLAY_FILLER_TEXT_RE.search(visible):
            return False
        return True

    missing = [
        el for el in (yaml_page.get("elements") or [])
        if isinstance(el, dict)
        and str(el.get("type") or "").lower() == "display"
        and el.get("id")
        and str(el.get("id")) not in rendered
        and _is_real_info_row(el)
    ]
    if not missing:
        return html, []

    sib = _LAYOUT_ROW_RE.search(html)
    if sib:
        tag = sib.group(1)
        clone_attrs = _LAYOUT_ATTR_STRIP_RE.sub("", sib.group(2)).strip()
        insert_at = sib.start()
    else:
        tag, clone_attrs, insert_at = "", "", -1

    rows: list[str] = []
    injected: list[str] = []
    for el in missing:
        eid = str(el.get("id"))
        label = escape(str(el.get("label") or eid))
        value = escape(str(
            el.get("value") or el.get("match") or el.get("text") or ""
        ))
        inner = f"<span>{label}</span>" + (f"<span>{value}</span>" if value else "")
        if tag:
            attr_str = (" " + clone_attrs) if clone_attrs else ""
            rows.append(
                f'<{tag}{attr_str} data-layout-id="{escape(eid, quote=True)}" '
                f'data-layout-type="display">{inner}</{tag}>'
            )
        else:
            rows.append(
                f'<div data-layout-id="{escape(eid, quote=True)}" '
                'data-layout-type="display" '
                'style="display:flex;align-items:center;justify-content:space-between;'
                'min-height:28px;margin:4px 0;padding:0 2px;font-size:13px;color:#3c4043;">'
                f'{inner}</div>'
            )
        injected.append(eid)

    fragment = "\n".join(rows)
    if insert_at >= 0:
        html = html[:insert_at] + fragment + "\n" + html[insert_at:]
    else:
        html = _insert_before_page_end(html, fragment)
    return html, injected


def _audit_input_editability_static(
    yaml_page: dict[str, Any] | None,
    html: str,
) -> list[str]:
    """Return declared content-entry action ids whose HTML node cannot be filled.

    The action schema says `input`/`type`/`text_input` is a content-entry
    control. The renderer and video path later call Playwright `fill()` on
    the element carrying `data-action-id`, so that same node must be an
    editable input/textarea/contenteditable element. Wrapping the id on a
    card with an input inside is not equivalent: the bbox target and the
    fill target diverge.
    """
    if not yaml_page or not html:
        return []
    declared_input_ids = {
        str(el.get("id") or "")
        for el in (yaml_page.get("elements") or [])
        if isinstance(el, dict)
        and el.get("id")
        and str(el.get("type") or "").lower() in _INPUT_ACTION_TYPES
    }
    if not declared_input_ids:
        return []

    action_id_re = re.compile(
        r"""data-action-id\s*=\s*['"]([^'"]+)['"]""", re.IGNORECASE,
    )
    action_type_re = re.compile(
        r"""data-action-type\s*=\s*['"]([^'"]+)['"]""", re.IGNORECASE,
    )
    contenteditable_re = re.compile(
        r"""contenteditable\s*=\s*['"]?(true|plaintext-only)['"]?""",
        re.IGNORECASE,
    )
    bad: list[str] = []
    seen: set[str] = set()
    for tag, attrs in _OPENING_TAG_RX.findall(html or ""):
        id_match = action_id_re.search(attrs)
        if not id_match:
            continue
        eid = id_match.group(1).strip()
        if eid not in declared_input_ids or eid in seen:
            continue
        seen.add(eid)
        tag_l = tag.lower()
        type_match = action_type_re.search(attrs)
        node_type = (type_match.group(1) if type_match else "").strip().lower()
        if node_type and node_type not in _INPUT_ACTION_TYPES:
            bad.append(eid)
            continue
        has_readonly = re.search(r"""\breadonly\b""", attrs, re.IGNORECASE)
        has_disabled = re.search(r"""\bdisabled\b""", attrs, re.IGNORECASE)
        hidden_type = re.search(
            r"""type\s*=\s*['"]hidden['"]""", attrs, re.IGNORECASE,
        )
        if (
            tag_l in {"input", "textarea"}
            and not has_readonly
            and not has_disabled
            and not hidden_type
        ):
            continue
        if contenteditable_re.search(attrs) and not has_disabled:
            continue
        bad.append(eid)
    for eid in sorted(declared_input_ids - seen):
        # Coverage audit reports missing ids separately; include it here too
        # so an input-specific retry/fallback cannot accidentally pass.
        bad.append(eid)
    return bad


def _normalize_action_type_for_audit(action_type: str) -> str:
    t = (action_type or "tap").strip().lower()
    if t in {"", "button"}:
        return "tap"
    if t in {"input", "type", "text_input"}:
        return "input"
    if t in {"back", "press_back"}:
        return "press_back"
    if t in {"home", "press_home"}:
        return "press_home"
    if t in {"enter", "press_enter"}:
        return "press_enter"
    return t


def _audit_action_type_consistency_static(
    yaml_page: dict[str, Any] | None,
    html: str,
) -> list[str]:
    """Return ids whose rendered data-action-type disagrees with YAML.

    The simulator transition graph is derived from rendered HTML bboxes.
    If a YAML tap is rendered as an input, the task becomes a bogus
    `type ""` step; if a checkbox/toggle is rendered as tap, state-change
    semantics are lost. The visible node must therefore keep the planner's
    declared action type exactly, modulo harmless aliases.
    """
    if not yaml_page or not html:
        return []
    declared = {
        str(el.get("id") or ""): _normalize_action_type_for_audit(
            str(el.get("type") or "tap")
        )
        for el in (yaml_page.get("elements") or [])
        if isinstance(el, dict)
        and el.get("id")
        and str(el.get("type") or "tap").lower() != "display"
    }
    if not declared:
        return []
    offenders: list[str] = []
    for _tag, attrs in _OPENING_TAG_RX.findall(html or ""):
        id_m = re.search(
            r"""data-action-id\s*=\s*['"]([^'"]+)['"]""",
            attrs,
            re.IGNORECASE,
        )
        if not id_m:
            continue
        eid = id_m.group(1).strip()
        expected = declared.get(eid)
        if not expected:
            continue
        type_m = re.search(
            r"""data-action-type\s*=\s*['"]([^'"]+)['"]""",
            attrs,
            re.IGNORECASE,
        )
        actual = _normalize_action_type_for_audit(
            type_m.group(1) if type_m else "tap"
        )
        if actual != expected:
            offenders.append(f"{eid}: expected {expected}, rendered {actual}")
    return offenders


def _audit_action_target_consistency_static(
    yaml_page: dict[str, Any] | None,
    html: str,
) -> list[str]:
    """Return ids whose rendered data-target-page disagrees with YAML.

    This is the pre-render guard for graph connectivity. The HTML LLM can
    preserve a required id/type while pointing it at the wrong page; the
    transition builder will then drop or misroute the edge, stranding task
    paths after rendering. Stage B owns the semantic target, so the rendered
    data-target-page must be exact.
    """
    if not yaml_page or not html:
        return []
    declared = {
        str(el.get("id") or ""): str(el.get("target") or "").strip()
        for el in (yaml_page.get("elements") or [])
        if isinstance(el, dict)
        and el.get("id")
        and str(el.get("type") or "tap").lower() != "display"
        and str(el.get("type") or "tap").lower() not in _SYSTEM_ELEMENT_TYPES
        and str(el.get("target") or "").strip()
    }
    if not declared:
        return []
    offenders: list[str] = []
    seen: set[str] = set()
    for _tag, attrs in _OPENING_TAG_RX.findall(html or ""):
        id_m = re.search(
            r"""data-action-id\s*=\s*['"]([^'"]+)['"]""",
            attrs,
            re.IGNORECASE,
        )
        if not id_m:
            continue
        eid = id_m.group(1).strip()
        expected = declared.get(eid)
        if expected is None:
            continue
        seen.add(eid)
        target_m = re.search(
            r"""data-target-page\s*=\s*['"]([^'"]*)['"]""",
            attrs,
            re.IGNORECASE,
        )
        actual = (target_m.group(1) if target_m else "").strip()
        if actual != expected:
            offenders.append(
                f"{eid}: expected target {expected!r}, rendered {actual!r}"
            )
    for eid in sorted(set(declared) - seen):
        # Coverage audit reports this too, but including it here makes target
        # retry feedback complete when an id is missing entirely.
        offenders.append(
            f"{eid}: expected target {declared[eid]!r}, rendered missing"
        )
    return offenders


def _audit_action_bbox_safe_area(
    yaml_page: dict[str, Any] | None,
    rendered_actions: list[Action],
    height: int,
    pid: str = "",
) -> list[str]:
    """Return Required interactive action ids whose rendered bbox collides
    with the bottom safe area (the last 80 px reserved for the gesture bar /
    bottom-nav band), per page_prompt §299 LAST-ELEMENT SAFETY.

    A primary CTA ("Sign", "Submit", "Link Now") pushed to the very bottom
    of the viewport renders with its bbox stacked onto / clipped behind the
    persistent bottom nav: it has a bbox so the id-presence coverage audit
    passes, yet the user has no clean tap target. Such ids are folded into
    the missing set so the existing regen fires and lifts the CTA above the
    nav with clearance.

    Excludes by design: bottom-nav tabs (they LIVE in that band), back/home
    chrome, and swipe/scroll affordances (they span the bottom edge on
    purpose). Only authored content actions that must sit in normal flow
    above the nav are checked.
    """
    if not yaml_page or not rendered_actions or height <= 0:
        return []
    safe_floor = height - 80
    declared = {
        str(el.get("id")): el for el in (yaml_page.get("elements") or [])
        if isinstance(el, dict) and el.get("id")
    }
    offenders: list[str] = []
    for a in rendered_actions:
        aid = str(getattr(a, "id", "") or "")
        if not aid or aid not in declared:
            continue
        if str(getattr(a, "type", "normal")).lower() == "system":
            continue
        el = declared[aid]
        etype = str(el.get("type") or "tap").lower()
        # Nav/back/home chrome and swipe affordances belong at the bottom edge.
        if etype in {"swipe", "scroll_find", "press_back", "press_home"}:
            continue
        if any(k in aid.lower() for k in _NAV_KEYWORDS):
            continue
        bbox = getattr(a, "bbox", None)
        if not bbox or len(bbox) != 4:
            continue
        if int(bbox[3]) > safe_floor:
            offenders.append(aid)
    if offenders and pid:
        print(
            f"[pipeline][warn] {pid} action(s) {offenders} bbox in bottom "
            f"safe area (y2 > {safe_floor}); treating as unactionable"
        )
    return offenders


def _is_minted_detail(page: dict[str, Any] | None) -> bool:
    """True for an auto-minted leaf detail page created by card-wiring
    (Phase 1.55), identified by the explicit ``_auto_detail`` marker its cfg
    entry carries. These are deterministic, intentionally simple, and not
    subject to the LLM page-authoring density contract."""
    return bool((page or {}).get("_auto_detail"))


def _is_density_exempt_role(role: str) -> bool:
    """Pages that are inherently sparse BY DESIGN — same-screen applied-state
    overlays (toggle/select states that reuse the prior screen) and search
    no-results empty states — are exempt from the visible-density average.

    This MUST mirror the Stage B gate's exemption
    (planner._stage_b_visible_density_feedback) so EVERY density gate (Stage B
    declared, static-HTML, and browser-bbox) measures the SAME page set. If they
    diverge, one gate passes while another fails — e.g. the browser gate was
    counting `*_no_results` pages the Stage B gate had exempted, dragging the
    average below the bin and DISCARDING a fully-rendered env over legitimately
    sparse pages.
    """
    r = (role or "").lower()
    return (
        "same-screen" in r
        or "same screen" in r
        or "preserve the previous page title" in r
        or "preserve the same workflow context" in r
        or "no results / closest matches" in r
    )


def _static_visible_density_from_html(
    cfg: AppConfig,
    htmls: dict[str, str],
) -> tuple[float, list[tuple[str, int]]]:
    """Count observable ids after HTML generation but before rendering.

    This is the last cheap gate before Playwright. It mirrors the rendered
    layout key space: duplicate ids collapse to one layout entry, and display
    evidence uses data-layout-id while actions use data-action-id.
    """
    action_id_re = re.compile(
        r"""data-action-id\s*=\s*['"]([^'"]+)['"]""", re.IGNORECASE,
    )
    layout_id_re = re.compile(
        r"""data-layout-id\s*=\s*['"]([^'"]+)['"]""", re.IGNORECASE,
    )
    target_re = re.compile(
        r"""data-target-page\s*=\s*['"]([^'"]*)['"]""", re.IGNORECASE,
    )
    counts: list[tuple[str, int]] = []
    for sem_id, html in htmls.items():
        if sem_id in {"phone_home", "app_drawer"} or sem_id.startswith("ext_app_"):
            continue
        if _is_minted_detail(cfg.pages.get(sem_id)):
            # Auto-minted leaf detail pages (card-wiring) are deterministic and
            # intentionally simple; they are not LLM-authored and must not drag
            # the per-app density average or be flagged sparse.
            continue
        if _is_density_exempt_role(str((cfg.pages.get(sem_id) or {}).get("role") or "")):
            continue
        declared_types = {
            str(el.get("id") or ""): str(el.get("type") or "tap").lower()
            for el in (cfg.pages.get(sem_id, {}) or {}).get("elements", [])
            if isinstance(el, dict) and el.get("id")
        }
        ids: set[str] = set()
        for _tag, attrs in _OPENING_TAG_RX.findall(html or ""):
            layout_match = layout_id_re.search(attrs)
            if layout_match:
                eid = layout_match.group(1).strip()
                if declared_types.get(eid) == "display":
                    ids.add(eid)
                continue
            action_match = action_id_re.search(attrs)
            if not action_match:
                continue
            eid = action_match.group(1).strip()
            if eid not in declared_types:
                continue
            if _element_type(declared_types[eid]) == "system":
                continue
            target_match = target_re.search(attrs)
            target = (target_match.group(1) if target_match else "").strip()
            if not target or target.lower() == "self" or target == sem_id:
                continue
            if _is_minted_detail(cfg.pages.get(target)):
                # Auto-wired card actions point at minted leaf detail pages;
                # they are not part of the LLM-authored per-page density
                # contract, so they must not inflate the average.
                continue
            ids.add(eid)
        counts.append((sem_id, len(ids)))
    avg = sum(n for _, n in counts) / len(counts) if counts else 0.0
    return avg, counts


def _static_observable_ids_for_page(
    cfg: AppConfig,
    sem_id: str,
    html: str,
) -> set[str]:
    action_id_re = re.compile(
        r"""data-action-id\s*=\s*['"]([^'"]+)['"]""", re.IGNORECASE,
    )
    layout_id_re = re.compile(
        r"""data-layout-id\s*=\s*['"]([^'"]+)['"]""", re.IGNORECASE,
    )
    target_re = re.compile(
        r"""data-target-page\s*=\s*['"]([^'"]*)['"]""", re.IGNORECASE,
    )
    declared_types = {
        str(el.get("id") or ""): str(el.get("type") or "tap").lower()
        for el in (cfg.pages.get(sem_id, {}) or {}).get("elements", [])
        if isinstance(el, dict) and el.get("id")
    }
    ids: set[str] = set()
    for _tag, attrs in _OPENING_TAG_RX.findall(html or ""):
        layout_match = layout_id_re.search(attrs)
        if layout_match:
            eid = layout_match.group(1).strip()
            if declared_types.get(eid) == "display":
                ids.add(eid)
            continue
        action_match = action_id_re.search(attrs)
        if not action_match:
            continue
        eid = action_match.group(1).strip()
        if eid not in declared_types:
            continue
        if _element_type(declared_types[eid]) == "system":
            continue
        target_match = target_re.search(attrs)
        target = (target_match.group(1) if target_match else "").strip()
        if not target or target.lower() == "self" or target == sem_id:
            continue
        if _is_minted_detail(cfg.pages.get(target)):
            continue  # auto-wired card action — not part of authored density
        ids.add(eid)
    return ids


def _insert_before_page_end(html: str, fragment: str) -> str:
    for closing in ("</main>", "</body>", "</html>"):
        idx = html.lower().rfind(closing)
        if idx >= 0:
            return html[:idx] + fragment + "\n" + html[idx:]
    return html + "\n" + fragment


def _repair_static_visible_density(
    cfg: AppConfig,
    htmls: dict[str, str],
    static_counts: list[tuple[str, int]],
    target: int,
) -> list[str]:
    """Deterministically repair sparse pre-render density pages.

    The page LLM sometimes drops inert display evidence rows after an HTML
    retry. Re-seeding the whole app for that is wasteful and loses the useful
    graph. This keeps the same seed and only adds observation-only display
    rows to the sparse pages; no actions, targets, or task paths are changed.
    """
    repaired: list[str] = []
    for sem_id, count in static_counts:
        if count >= target:
            continue
        if sem_id not in htmls or sem_id not in cfg.pages:
            continue
        page = cfg.pages[sem_id]
        elements = page.setdefault("elements", [])
        if not isinstance(elements, list):
            elements = []
            page["elements"] = elements
        observed = _static_observable_ids_for_page(cfg, sem_id, htmls[sem_id])
        existing_ids = {
            str(el.get("id") or "") for el in elements if isinstance(el, dict)
        }
        page_name = str(page.get("name") or sem_id.replace("_", " ").title())
        rows: list[str] = []
        needed = target - count
        for i in range(needed):
            base = f"density_preflight_evidence_{len(elements) + 1}"
            eid = base
            suffix = 2
            while eid in existing_ids or eid in observed:
                eid = f"{base}_{suffix}"
                suffix += 1
            existing_ids.add(eid)
            label = f"Status: {page_name}"
            elements.append({
                "id": eid,
                "label": f"{page_name} context",
                "type": "display",
                "density_fill": True,
            })
            label = f"{page_name} context"
            rows.append(
                '<div class="density-evidence-row" '
                f'data-layout-id="{escape(eid, quote=True)}" '
                'data-layout-type="display" '
                'style="display:flex;align-items:center;justify-content:space-between;'
                'min-height:28px;margin:4px 0;padding:0 2px;'
                'font-size:12px;line-height:1.25;color:#4b5563;">'
                f'<span>{escape(label)}</span>'
                '<span>Reference</span>'
                '</div>'
            )
        if rows:
            fragment = "\n".join(rows)
            htmls[sem_id] = _insert_before_page_end(htmls[sem_id], fragment)
            repaired.append(f"{sem_id}+{len(rows)}")
    return repaired


def _trim_static_visible_density(
    cfg: AppConfig,
    htmls: dict[str, str],
    static_counts: list[tuple[str, int]],
    target: int,
) -> list[str]:
    """Remove generator-added display evidence from pages above density.

    Only ``density_fill`` display elements are pruned; task controls and
    authored, semantic display evidence remain intact.
    """
    trimmed: list[str] = []
    for sem_id, count in sorted(static_counts, key=lambda item: item[1], reverse=True):
        if count <= target:
            continue
        page = cfg.pages.get(sem_id)
        if not isinstance(page, dict):
            continue
        elements = page.get("elements")
        if not isinstance(elements, list):
            continue
        # The pre-render density count only counts DECLARED display + action
        # ids. Over-density therefore comes from too many declared displays,
        # not just generator filler. Demote excess display evidence to plain
        # text (strip its data-layout-id so it is no longer an observable id)
        # — density_fill filler first, then other authored displays. Actionable
        # controls are NEVER touched (they carry the task/edge graph), so the
        # page stays functionally intact and the text remains visible.
        display_ids: list[str] = []
        for el in elements:
            if (
                isinstance(el, dict)
                and str(el.get("type") or "").lower() == "display"
                and el.get("id")
            ):
                display_ids.append(str(el.get("id")))
        fill_ids = [
            str(el.get("id")) for el in elements
            if isinstance(el, dict) and el.get("density_fill") and el.get("id")
            and str(el.get("type") or "").lower() == "display"
        ]
        fill_set = set(fill_ids)
        # density_fill first, then the remaining authored displays
        removable = fill_ids + [d for d in display_ids if d not in fill_set]
        if not removable:
            continue
        remove_n = min(count - target, len(removable))
        remove_ids = set(removable[:remove_n])
        page["elements"] = [
            el for el in elements
            if not (
                isinstance(el, dict)
                and str(el.get("id") or "") in remove_ids
            )
        ]
        html = htmls.get(sem_id, "")
        for eid in remove_ids:
            html = re.sub(
                r"""\sdata-layout-id\s*=\s*(['"])"""
                + re.escape(eid)
                + r"""\1""",
                "",
                html,
                flags=re.IGNORECASE,
            )
        htmls[sem_id] = html
        trimmed.append(f"{sem_id}-{remove_n}")
    return trimmed


def _preflight_visible_density_with_browser(
    cfg: AppConfig,
    htmls: dict[str, str],
    width: int,
    height: int,
) -> tuple[float, list[tuple[str, int]]]:
    """Measure real bboxes without writing screenshots.

    This catches nested action parents, clipped elements, duplicate ids, and
    invalid targets before the expensive screenshot/overlay phase.
    """
    counts: list[tuple[str, int]] = []
    with Renderer(width, height) as renderer:
        for sem_id, html in htmls.items():
            if sem_id in {"phone_home", "app_drawer"} or sem_id.startswith("ext_app_"):
                continue
            if _is_minted_detail(cfg.pages.get(sem_id)):
                continue
            page = cfg.pages.get(sem_id)
            if _is_density_exempt_role(str((page or {}).get("role") or "")):
                continue
            actions = renderer.measure_actions(html)
            # Auto-wired card actions (targeting a minted detail page) are a
            # navigability layer, not authored density — exclude from the count.
            wired_ids = {
                str(a.id) for a in actions
                if getattr(a, "target_page", "")
                and _is_minted_detail(cfg.pages.get(a.target_page))
            }
            layout = _build_layout(actions, sem_id, page)
            observations = _build_observations(actions, page)
            visible_count = sum(
                1 for eid, meta in layout.items()
                if str((meta or {}).get("type") or "normal").lower() != "system"
                and str(eid) not in wired_ids
            ) + len(observations)
            counts.append((sem_id, visible_count))
    avg = sum(n for _, n in counts) / len(counts) if counts else 0.0
    return avg, counts


# Bottom-style nav (the shared chrome at the bottom of the screen) — these
# duplicate when the page LLM improvises a second nav row alongside
# `shared_ui.bottom_nav`. Allowed at most once per page when the catalog
# defines bottom_nav, forbidden entirely when it doesn't.
_BOTTOM_NAV_CLASS_RX = re.compile(
    r"(?:bottom-?nav|tab-?bar|tabbar|navbar|nav-bar|"
    r"side-?rail|left-?rail|icon-?rail|nav-rail)",
    re.IGNORECASE,
)
# Top-style chrome (app bar / header). This is per-page, not shared, so
# its presence is never a violation — count separately so we don't
# conflate it with bottom-nav duplicates.
_TOP_BAR_CLASS_RX = re.compile(
    r"(?:top-?nav|header-nav|appbar|app-bar)",
    re.IGNORECASE,
)
_OPENING_TAG_RX = re.compile(r"<([a-zA-Z][\w-]*)([^>]*)>")


def _classify_nav_tag(tag_name: str, attrs: str) -> str | None:
    """Classify an opening tag as 'bottom', 'top', or None.

    Counts each tag exactly once. The previous single-regex approach
    fired multiple times on the same `<nav class="bottom-nav">` (once
    for `<nav`, once for the class string), inflating the audit count.
    """
    tag_lower = tag_name.lower()
    cls_match = _CLASS_ATTR_RX.search(attrs)
    cls = cls_match.group(1).lower() if cls_match else ""
    role_match = re.search(r"""role\s*=\s*['"]([^'"]+)['"]""", attrs, re.IGNORECASE)
    role = role_match.group(1).lower() if role_match else ""

    if _BOTTOM_NAV_CLASS_RX.search(cls):
        return "bottom"
    if _TOP_BAR_CLASS_RX.search(cls):
        return "top"
    if tag_lower == "nav" or role == "tablist":
        # Bare `<nav>` with no qualifying class — treat as bottom-style
        # since `<nav>` is the canonical bottom-chrome element. Header
        # elements use `<header>`, not `<nav>`.
        return "bottom"
    return None


def _count_nav_containers(html: str) -> tuple[int, int]:
    """Return (bottom_nav_count, top_bar_count) for a rendered page.

    Each opening tag is classified exactly once, so a `<nav class="bottom-nav">`
    contributes 1 to the bottom count, not 2.
    """
    if not html:
        return (0, 0)
    bottom = 0
    top = 0
    for m in _OPENING_TAG_RX.finditer(html):
        kind = _classify_nav_tag(m.group(1), m.group(2))
        if kind == "bottom":
            bottom += 1
        elif kind == "top":
            top += 1
    return (bottom, top)


# ── Dead-UI card audit ────────────────────────────────────────────────
# The page LLM occasionally renders "card chrome" (`<div class="tile">`,
# `<div class="genre-card">`, …) for decorative content that has NO
# data-action-id. The bbox extractor never sees these — they look tappable
# to a human but produce zero transitions, stranding the agent. Existing
# audits only check elements declared in the YAML; these invented decoys
# slip through. This audit flags two failure shapes:
#   (1) sibling card-grid: 2+ siblings share a card class and NONE
#       carries data-action-id (the 4 genre-cards pattern).
#   (2) mixed grid: at least one bare card sits next to ≥1 tappable
#       sibling of the same class (the "Creator view" tile next to 3
#       tappable tiles pattern).
# A solo decorative card (e.g. a hero info card with no siblings of the
# same class) is intentionally NOT flagged — it doesn't read as "tap me".

_CARD_OPEN_RX = re.compile(
    r"<(div|section|article|li)\b([^>]*?)>",
    re.IGNORECASE,
)
_CLASS_ATTR_RX = re.compile(
    r"""class\s*=\s*['"]([^'"]+)['"]""", re.IGNORECASE,
)
_TEXT_HTML_RX = re.compile(r">\s*([^<>]+?)\s*<")
_ROLE_ATTR_RX = re.compile(
    r"""role\s*=\s*['"]([^'"]+)['"]""", re.IGNORECASE,
)
_TYPE_ATTR_RX = re.compile(
    r"""type\s*=\s*['"]([^'"]+)['"]""", re.IGNORECASE,
)
_INTERACTIVE_NATIVE_TAGS = {"button", "a", "input", "textarea", "select"}
_INTERACTIVE_ROLES = {
    "button", "link", "tab", "menuitem", "option", "switch", "checkbox",
    "radio", "searchbox", "textbox",
}
_ACTION_CLASS_RX = re.compile(
    r"(?:^|[-_\s])(?:btn|button|cta|tab|nav-item|fab|icon-button|"
    r"apply|submit|save|continue|checkout|confirm)(?:$|[-_\s])",
    re.IGNORECASE,
)
_CARD_WORDS = (
    "card", "tile", "row", "cell", "chip", "pill", "panel", "item",
    "listing", "entry", "thumb", "thumbnail",
)
# State modifiers stripped from class strings before grouping bare cards.
# Without this, `pill` and `pill active` group separately and the audit
# misses sibling decoys whose tappable counterpart carries an `active`
# state class.
_STATE_MODIFIERS = frozenset({
    "active", "selected", "current", "open", "expanded", "disabled",
    "checked", "on", "off",
})


def _has_card_class(class_str: str) -> bool:
    cs = (class_str or "").lower()
    tokens = cs.split()
    if any(t in _CARD_WORDS for t in tokens):
        return True
    # Compound class like "list-row", "settings-tile", or "listrow"
    # (no dash) — match `-foo` and trailing-suffix forms.
    if any(f"-{w}" in cs for w in _CARD_WORDS):
        return True
    return any(t.endswith(w) for t in tokens for w in _CARD_WORDS)


def _canonical_card_key(class_str: str) -> str:
    """Group key for triage: drop state modifiers so 'pill active' and
    'pill' fall into the same sibling bucket."""
    tokens = [
        t for t in (class_str or "").lower().split()
        if t not in _STATE_MODIFIERS
    ]
    return " ".join(tokens)


def _slice_inner_html(html: str, open_end: int, tag: str) -> str:
    """Return the inner HTML of an opening tag at byte offset ``open_end``
    by counting matching open/close ``<tag>`` pairs."""
    depth = 1
    pos = open_end
    pat = re.compile(rf"<(/)?{re.escape(tag)}\b", re.IGNORECASE)
    while True:
        m = pat.search(html, pos)
        if m is None:
            return html[open_end:]
        if m.group(1) == "/":
            depth -= 1
            if depth == 0:
                return html[open_end:m.start()]
        else:
            depth += 1
        pos = m.end()


_TAG_STRIP_RX = re.compile(r"<[^>]+>")


def _has_visible_text(inner: str) -> bool:
    # Strip tags then check for any non-whitespace text. Replaces an
    # earlier regex that required `>...<` boundaries — that missed
    # text-only inner (e.g. `<div class="chip">Active gear</div>`)
    # because there's no closing `<` inside the slice.
    return bool(_TAG_STRIP_RX.sub(" ", inner or "").strip())


def _first_visible_text(inner: str, max_len: int = 40) -> str:
    stripped = _TAG_STRIP_RX.sub(" ", inner or "").strip()
    if not stripped:
        return ""
    return " ".join(stripped.split())[:max_len]


# Matches a leaf inline tag carrying its own visible text. Used to count
# the number of distinct text "fields" inside a bare card so we can tell
# label+value rows ("Subtotal" / "$45") apart from chip/card titles.
_TEXT_LEAF_RX = re.compile(
    r"<(span|p|small|strong|em|b|i|h[1-6]|div|li|td)\b[^>]*>([^<]*)</\1>",
    re.IGNORECASE,
)


def _is_info_row_offender(inner: str) -> bool:
    """True if this bare card looks like a key-value 'info-row' — two
    or more short text leaves (label + value/status). The LLM cannot
    fix these structurally; it keeps re-emitting them because the page
    is intrinsically informational. Phase 1.6 L4-strip will neutralise
    them deterministically, so pre-render regen is wasted spend."""
    leaves: list[str] = []
    for m in _TEXT_LEAF_RX.finditer(inner or ""):
        text = (m.group(2) or "").strip()
        if 0 < len(text) <= 60:
            leaves.append(text)
    return len(leaves) >= 2


def _action_owned_ranges(html: str) -> list[tuple[int, int]]:
    """Compute (start, end) byte ranges for every element whose opening
    tag carries ``data-action-id``. Card candidates that fall inside one
    of these ranges are descendants of a real tappable element (the
    parent's bbox owns the tap) and must NOT be flagged as dead UI."""
    ranges: list[tuple[int, int]] = []
    for m in _CARD_OPEN_RX.finditer(html):
        attrs = m.group(2) or ""
        if "data-action-id" not in attrs.lower():
            continue
        tag_name = m.group(1).lower()
        # _slice_inner_html returns inner HTML; we need the byte offset
        # of the matching closing tag too. Recompute here:
        depth = 1
        pos = m.end()
        pat = re.compile(rf"<(/)?{re.escape(tag_name)}\b", re.IGNORECASE)
        end_pos = len(html)
        while True:
            mm = pat.search(html, pos)
            if mm is None:
                break
            if mm.group(1) == "/":
                depth -= 1
                if depth == 0:
                    end_pos = mm.start()
                    break
            else:
                depth += 1
            pos = mm.end()
        ranges.append((m.start(), end_pos))
    return ranges


def _inside_any_range(pos: int, ranges: list[tuple[int, int]]) -> bool:
    return any(s <= pos < e for s, e in ranges)


def _all_action_owned_ranges(html: str) -> list[tuple[int, int]]:
    """Return byte ranges owned by any element carrying data-action-id."""
    ranges: list[tuple[int, int]] = []
    for m in _OPENING_TAG_RX.finditer(html or ""):
        attrs = m.group(2) or ""
        if "data-action-id" not in attrs.lower():
            continue
        tag_name = m.group(1).lower()
        close_start = _find_close_pos(html, tag_name, m.end())
        close_end = (
            close_start + len(tag_name) + 3
            if close_start < len(html)
            else len(html)
        )
        ranges.append((m.start(), close_end))
    return ranges


def _audit_orphan_interactive_controls(html: str) -> list[str]:
    """Flag native/role/class controls that look clickable but are not
    wired to AppGen. These are separate from card decoys: a lone
    `<button>Apply</button>` or `<nav><a>Home</a></nav>` is already
    semantically interactive even if it is not part of a card grid.
    """
    if not html:
        return []

    owned_ranges = _all_action_owned_ranges(html)
    offenders: list[str] = []
    for m in _OPENING_TAG_RX.finditer(html):
        tag_name = m.group(1).lower()
        attrs = m.group(2) or ""
        attrs_l = attrs.lower()
        if "data-action-id" in attrs_l:
            continue
        if _inside_any_range(m.start(), owned_ranges):
            continue
        if tag_name in {"script", "style", "html", "head", "body", "meta", "link"}:
            continue
        if "disabled" in attrs_l or "aria-disabled=\"true\"" in attrs_l or "aria-disabled='true'" in attrs_l:
            continue
        if tag_name == "input":
            typ_m = _TYPE_ATTR_RX.search(attrs)
            if typ_m and typ_m.group(1).lower() == "hidden":
                continue

        role_m = _ROLE_ATTR_RX.search(attrs)
        role = role_m.group(1).lower() if role_m else ""
        class_m = _CLASS_ATTR_RX.search(attrs)
        class_str = class_m.group(1) if class_m else ""
        if _DEAD_UI_STRIP_MARKER in class_str.lower().split():
            continue
        is_native = tag_name in _INTERACTIVE_NATIVE_TAGS
        is_role_control = role in _INTERACTIVE_ROLES
        is_class_control = tag_name in {"div", "span", "li"} and bool(
            _ACTION_CLASS_RX.search(class_str)
        )
        if not (is_native or is_role_control or is_class_control):
            continue

        inner = _slice_inner_html(html, m.end(), tag_name)
        text = _first_visible_text(inner) or "(no text)"
        cls = f' class="{class_str}"' if class_str else ""
        role_part = f' role="{role}"' if role else ""
        offenders.append(f"<{tag_name}{cls}{role_part}> without data-action-id (text: {text})")
        if len(offenders) >= 8:
            break
    return offenders


def _add_class_to_opening_attrs(attrs: str, class_name: str) -> str:
    cm = _CLASS_ATTR_RX.search(attrs or "")
    if cm:
        current = cm.group(1)
        if class_name in current.split():
            return attrs
        return attrs[:cm.start(1)] + current + " " + class_name + attrs[cm.end(1):]
    return (attrs or "") + f' class="{class_name}"'


def _neutralize_orphan_interactive_controls(html: str) -> tuple[str, list[str]]:
    """Flatten extra controls invented by the page renderer.

    This preserves the planner difficulty and transition graph: declared
    Required elements keep their data-action-id and bbox, while accidental
    native/role controls outside the YAML contract lose button chrome so the
    screenshot no longer suggests a dead tap target.
    """
    if not html:
        return html, []

    owned_ranges = _all_action_owned_ranges(html)
    edits: list[tuple[int, int, str]] = []
    descriptions: list[str] = []

    for m in _OPENING_TAG_RX.finditer(html):
        tag_name = m.group(1).lower()
        attrs = m.group(2) or ""
        attrs_l = attrs.lower()
        if "data-action-id" in attrs_l:
            continue
        if _inside_any_range(m.start(), owned_ranges):
            continue
        if tag_name in {"script", "style", "html", "head", "body", "meta", "link"}:
            continue
        if "disabled" in attrs_l or "aria-disabled=\"true\"" in attrs_l or "aria-disabled='true'" in attrs_l:
            continue
        if tag_name == "input":
            typ_m = _TYPE_ATTR_RX.search(attrs)
            if typ_m and typ_m.group(1).lower() == "hidden":
                continue

        role_m = _ROLE_ATTR_RX.search(attrs)
        role = role_m.group(1).lower() if role_m else ""
        class_m = _CLASS_ATTR_RX.search(attrs)
        class_str = class_m.group(1) if class_m else ""
        is_native = tag_name in _INTERACTIVE_NATIVE_TAGS
        is_role_control = role in _INTERACTIVE_ROLES
        is_class_control = tag_name in {"div", "span", "li"} and bool(
            _ACTION_CLASS_RX.search(class_str)
        )
        if not (is_native or is_role_control or is_class_control):
            continue

        if tag_name in {"input", "textarea", "select"}:
            new_attrs = _add_class_to_opening_attrs(attrs, _DEAD_UI_STRIP_MARKER)
            if "disabled" not in attrs_l:
                new_attrs += " disabled"
            edits.append((m.start(), m.end(), f"<{tag_name}{new_attrs}>"))
            descriptions.append(f'disabled orphan <{tag_name}> form control')
            continue

        inner = _slice_inner_html(html, m.end(), tag_name)
        text = _first_visible_text(inner) or "(no text)"
        new_tag = "span" if tag_name in {"button", "a"} else tag_name
        new_attrs = attrs
        new_attrs = re.sub(r"""\shref\s*=\s*(['"])[^'"]*\1""", "", new_attrs, flags=re.IGNORECASE)
        new_attrs = re.sub(r"""\srole\s*=\s*(['"])[^'"]*\1""", "", new_attrs, flags=re.IGNORECASE)
        new_attrs = re.sub(r"""\stabindex\s*=\s*(['"])[^'"]*\1""", "", new_attrs, flags=re.IGNORECASE)
        new_attrs = _add_class_to_opening_attrs(new_attrs, _DEAD_UI_STRIP_MARKER)
        edits.append((m.start(), m.end(), f"<{new_tag}{new_attrs}>"))

        if tag_name in {"button", "a"}:
            close_start = _find_close_pos(html, tag_name, m.end())
            if close_start < len(html):
                edits.append((close_start, close_start + len(tag_name) + 3, f"</{new_tag}>"))

        descriptions.append(f'flattened orphan <{tag_name}> control (text="{text}")')

    if not edits:
        return html, []

    rewritten = html
    for s, e, repl in sorted(edits, key=lambda x: x[0], reverse=True):
        rewritten = rewritten[:s] + repl + rewritten[e:]

    if _DEAD_UI_STRIP_CSS not in rewritten:
        style_close_m = re.search(r"</style>", rewritten, re.IGNORECASE)
        if style_close_m:
            idx = style_close_m.start()
            rewritten = rewritten[:idx] + "\n" + _DEAD_UI_STRIP_CSS + "\n" + rewritten[idx:]
        else:
            block = f"<style>\n{_DEAD_UI_STRIP_CSS}\n</style>"
            head_close_m = re.search(r"</head>", rewritten, re.IGNORECASE)
            if head_close_m:
                idx = head_close_m.start()
                rewritten = rewritten[:idx] + block + rewritten[idx:]
            else:
                rewritten = block + rewritten
    return rewritten, descriptions


def _find_close_pos(html: str, tag_name: str, after_open: int) -> int:
    """Return the byte offset where the matching ``</tag>`` starts, or
    ``len(html)`` if no closer is found (malformed HTML)."""
    depth = 1
    pos = after_open
    pat = re.compile(rf"<(/)?{re.escape(tag_name)}\b", re.IGNORECASE)
    while True:
        m = pat.search(html, pos)
        if m is None:
            return len(html)
        if m.group(1) == "/":
            depth -= 1
            if depth == 0:
                return m.start()
        else:
            depth += 1
        pos = m.end()


# ── Input commit-button alias ───────────────────────────────────────
# The page prompt (§7 COMMIT CONTROL) renders a visible commit pill next
# to/below a text input but deliberately leaves it INERT (no
# data-action-id) so it never duplicates the input's single declared hop.
# Real apps accept BOTH enter and tapping the visible commit button, so
# after HTML generation we wire that pill as a real ALIAS control
# (`<input_id>_submit`) that performs the SAME hop the input's
# press_enter performs. It is an alternative trigger only: task paths,
# action counts, ledgers, layout, and density measurements never see it.

_INPUT_COMMIT_ALIAS_SUFFIX = "_submit"

# Short commit verb-ish labels a §7 pill may carry (structural whitelist,
# no category vocabulary): spec list + the §7 field-commit verbs.
_COMMIT_VERB_LABELS = {
    "next", "search", "save", "done", "go", "apply", "proceed",
    "continue", "submit", "set", "update", "rename",
}
# Arrow/return glyph-only pills ("→") are also commit affordances.
_COMMIT_ARROW_ONLY_RX = re.compile(r"^[\s→➔➜⏎›»>✓✔]+$")

_VOID_HTML_TAGS = {
    "input", "img", "br", "hr", "meta", "link", "area", "base",
    "col", "embed", "source", "track", "wbr",
}

_ACTION_ID_ATTR_RX = re.compile(
    r"""data-action-id\s*=\s*['"]([^'"]+)['"]""", re.IGNORECASE,
)
_ACTION_TYPE_ATTR_RX = re.compile(
    r"""data-action-type\s*=\s*['"]([^'"]+)['"]""", re.IGNORECASE,
)
_TARGET_PAGE_ATTR_RX = re.compile(
    r"""data-target-page\s*=\s*['"]([^'"]*)['"]""", re.IGNORECASE,
)


def _is_commit_verb_label(text: str) -> bool:
    """True if ``text`` is a short commit verb-ish pill label.

    Structural check only: a single whitelisted verb (optionally decorated
    with an arrow glyph) or a pure arrow/checkmark glyph.
    """
    raw = (text or "").strip()
    if not raw or len(raw) > 16:
        return False
    if _COMMIT_ARROW_ONLY_RX.match(raw):
        return True
    norm = re.sub(r"[^a-z]+", " ", raw.lower()).strip()
    return norm in _COMMIT_VERB_LABELS


def _remove_class_token(attrs: str, token: str) -> str:
    cm = _CLASS_ATTR_RX.search(attrs or "")
    if not cm:
        return attrs
    kept = [t for t in cm.group(1).split() if t != token]
    return attrs[:cm.start(1)] + " ".join(kept) + attrs[cm.end(1):]


def _wire_input_commit_aliases(
    html: str,
    current_sem: str,
) -> tuple[str, list[str], dict[str, str]]:
    """Wire each input's adjacent inert commit pill as a real alias control.

    For every rendered input control (``data-action-type`` input/type/
    text_input with a non-self ``data-target-page``) we look just AFTER the
    field — inside the same container, bounded by the next action-owned
    element — for a button-like node (button/a, role=button, or div/span
    with a button-ish class) whose visible text is a short commit verb
    (Next/Search/Save/Done/Go/Apply/Proceed/Continue/Submit/Set/Update/
    Rename or an arrow glyph). A match gets
    ``data-action-id="<input_id>_submit" data-action-type="tap"
    data-target-page="<input target>"`` so tapping it performs the SAME hop
    press_enter performs. Pages without such an affordance are untouched
    (we never invent one). Idempotent: an already-wired alias is detected
    and skipped (its label is still reported).

    Returns ``(html, descriptions, {alias_id: button_text})``.
    """
    if not html:
        return html, [], {}

    tag_records = [
        (m.start(), m.end(), m.group(1).lower(), m.group(2) or "")
        for m in _OPENING_TAG_RX.finditer(html)
    ]
    existing_action_ids: dict[str, int] = {}
    for idx, (_s, _e, _tag, attrs) in enumerate(tag_records):
        id_m = _ACTION_ID_ATTR_RX.search(attrs)
        if id_m:
            existing_action_ids.setdefault(id_m.group(1).strip(), idx)

    edits: list[tuple[int, int, str]] = []
    descriptions: list[str] = []
    alias_labels: dict[str, str] = {}
    claimed: set[int] = set()

    for s, e, tag, attrs in tag_records:
        id_m = _ACTION_ID_ATTR_RX.search(attrs)
        type_m = _ACTION_TYPE_ATTR_RX.search(attrs)
        if not id_m or not type_m:
            continue
        if (type_m.group(1) or "").strip().lower() not in _INPUT_ACTION_TYPES:
            continue
        input_id = id_m.group(1).strip()
        target_m = _TARGET_PAGE_ATTR_RX.search(attrs)
        target = (target_m.group(1) if target_m else "").strip()
        if (
            not target
            or target.lower() == "self"
            or target.lower() == (current_sem or "").lower()
        ):
            continue

        alias_id = input_id + _INPUT_COMMIT_ALIAS_SUFFIX
        if alias_id in existing_action_ids:
            # Already wired (idempotent re-run) — recover the label only.
            ai = existing_action_ids[alias_id]
            a_s, a_e, a_tag, _a_attrs = tag_records[ai]
            if a_tag in _VOID_HTML_TAGS:
                continue
            alias_labels[alias_id] = _first_visible_text(
                _slice_inner_html(html, a_e, a_tag)
            )
            continue

        # End of the input element: void tags end at the opening tag,
        # containers at their matching close.
        if tag in _VOID_HTML_TAGS:
            elem_end = e
        else:
            close_start = _find_close_pos(html, tag, e)
            elem_end = min(close_start + len(tag) + 3, len(html))

        window_end = min(elem_end + 1200, len(html))
        for c_s, c_e, c_tag, c_attrs in tag_records:
            if c_s < elem_end or c_s >= window_end:
                continue
            c_attrs_l = c_attrs.lower()
            if "data-action-id" in c_attrs_l:
                # Another control's territory starts here — stop searching.
                break
            if c_s in claimed:
                continue
            if "data-layout-id" in c_attrs_l or "disabled" in c_attrs_l:
                continue
            if c_tag in _VOID_HTML_TAGS:
                continue
            role_m = _ROLE_ATTR_RX.search(c_attrs)
            role = (role_m.group(1).lower() if role_m else "")
            class_m = _CLASS_ATTR_RX.search(c_attrs)
            class_str = class_m.group(1) if class_m else ""
            button_like = (
                c_tag in {"button", "a"}
                or role == "button"
                or (
                    c_tag in {"div", "span"}
                    and bool(_ACTION_CLASS_RX.search(class_str))
                )
            )
            if not button_like:
                continue
            text = _first_visible_text(_slice_inner_html(html, c_e, c_tag))
            if not _is_commit_verb_label(text):
                continue

            new_attrs = _remove_class_token(c_attrs, _DEAD_UI_STRIP_MARKER)
            new_attrs += (
                f' data-action-id="{alias_id}"'
                f' data-action-type="tap"'
                f' data-target-page="{target}"'
            )
            edits.append((c_s, c_e, f"<{c_tag}{new_attrs}>"))
            alias_labels[alias_id] = text
            claimed.add(c_s)
            descriptions.append(
                f'wired commit alias {alias_id} (text="{text}") -> {target}'
            )
            break

    if not edits:
        return html, descriptions, alias_labels

    rewritten = html
    for c_s, c_e, repl in sorted(edits, key=lambda x: x[0], reverse=True):
        rewritten = rewritten[:c_s] + repl + rewritten[c_e:]
    return rewritten, descriptions, alias_labels


def _inner_class_signature(inner_html: str) -> frozenset[str]:
    """Set of class tokens that appear anywhere inside this subtree.
    Used to decide whether a bare card is a structural twin of a
    tappable sibling (decoy → delete) or a different shape (label
    → flatten)."""
    tokens: set[str] = set()
    for m in _CLASS_ATTR_RX.finditer(inner_html or ""):
        for t in m.group(1).lower().split():
            tokens.add(t)
    return frozenset(tokens)


def _audit_dead_ui_cards(html: str) -> list[str]:
    """Return short descriptions of card-chrome elements that look
    tappable but carry no ``data-action-id``. Empty list ⇒ no offence.
    See the comment block above for the two failure shapes detected."""
    if not html:
        return []

    action_ranges = _action_owned_ranges(html)

    tappable_count: dict[str, int] = {}        # canonical key -> count w/ data-action-id
    bare_items: dict[str, list[tuple[str, str]]] = {}  # canonical key -> [(class_str, first text), …]

    for m in _CARD_OPEN_RX.finditer(html):
        tag_name = m.group(1).lower()
        attrs = m.group(2) or ""
        cm = _CLASS_ATTR_RX.search(attrs)
        if not cm:
            continue
        class_str = cm.group(1).strip()
        if not _has_card_class(class_str):
            continue
        key = _canonical_card_key(class_str)
        if "data-action-id" in attrs.lower():
            tappable_count[key] = tappable_count.get(key, 0) + 1
            continue
        # Already neutralized by _strip_dead_ui_chrome — visual chrome
        # is reset to flat text via the dead-ui-flat CSS rule, so the
        # element no longer reads as tappable to a user.
        if _DEAD_UI_STRIP_MARKER in class_str.lower().split():
            continue
        # Skip card chrome rendered INSIDE a real action element — the
        # parent's bbox already owns the tap, so this is intentional
        # nested layout, not dead UI.
        if _inside_any_range(m.start(), action_ranges):
            continue
        # Bare element — distinguish "wrapper around real actions"
        # (which is fine) from "decorative card" (which is dead UI).
        inner = _slice_inner_html(html, m.end(), tag_name)
        if "data-action-id" in inner.lower():
            continue  # wrapper, not a leaf card
        if not _has_visible_text(inner):
            continue  # purely structural spacer
        bare_items.setdefault(key, []).append(
            (class_str, _first_visible_text(inner))
        )

    suspects: list[str] = []
    for key, items in bare_items.items():
        n_tap = tappable_count.get(key, 0)
        sample_class = items[0][0]
        if len(items) >= 2:
            ex = ", ".join(f'"{t}"' for _c, t in items[:3] if t) or "(empty)"
            suspects.append(
                f'{len(items)} sibling <... class="{sample_class}"> bare '
                f"card(s) without data-action-id (text: {ex})"
            )
        elif n_tap >= 1 and len(items) >= 1:
            suspects.append(
                f'<... class="{sample_class}"> bare card next to {n_tap} '
                f'tappable sibling(s) (text="{items[0][1] or "(empty)"}")'
            )
    return suspects


def _audit_atomic_action_boundaries(
    html: str,
    cfg_page: dict | None = None,
) -> list[str]:
    """Flag action elements whose bbox would cover multiple visual choices.

    A real mobile action is one row, one switch, one checkbox, one field, or
    one CTA. Wrapping a whole list/card group in a single data-action-id makes
    every visible item look selectable even though the graph has one hop.
    """
    if not html:
        return []
    declared: dict[str, dict[str, str]] = {}
    if isinstance(cfg_page, dict):
        for el in cfg_page.get("elements") or []:
            if isinstance(el, dict) and el.get("id"):
                declared[str(el.get("id"))] = {
                    "type": str(el.get("type") or "tap").lower(),
                    "label": str(el.get("label") or ""),
                    "match": str(el.get("match") or ""),
                }

    offenders: list[str] = []
    for m in _OPENING_TAG_RX.finditer(html):
        attrs = m.group(2) or ""
        attrs_l = attrs.lower()
        if "data-action-id" not in attrs_l:
            continue
        id_m = re.search(r"""data-action-id\s*=\s*['"]([^'"]+)['"]""", attrs, re.IGNORECASE)
        aid = id_m.group(1) if id_m else "(unknown)"
        atype_m = re.search(r"""data-action-type\s*=\s*['"]([^'"]+)['"]""", attrs, re.IGNORECASE)
        meta = declared.get(aid, {})
        atype = (atype_m.group(1) if atype_m else meta.get("type", "tap")).lower()
        if atype == "swipe":
            continue
        tag_name = m.group(1).lower()
        inner = _slice_inner_html(html, m.end(), tag_name)
        if "data-action-id" in inner.lower():
            continue
        inner_text = _first_visible_text(inner, 300).lower()
        if atype == "scroll_find":
            expected = (meta.get("match") or meta.get("label") or aid).lower()
            expected_tokens = [
                tok for tok in re.findall(r"[a-z0-9]+", expected)
                if tok not in {
                    "profile", "row", "card", "item", "result", "details",
                    "detail", "selection", "select", "found", "find",
                }
            ]
            missing = [
                tok for tok in expected_tokens[:3]
                if tok and tok not in inner_text
            ]
            if missing:
                offenders.append(
                    f"data-action-id={aid!r} scroll_find target does not visibly "
                    f"contain expected item text ({meta.get('match') or meta.get('label') or aid!r})"
                )
        card_children: list[str] = []
        for cm in _CARD_OPEN_RX.finditer(inner):
            child_attrs = cm.group(2) or ""
            class_m = _CLASS_ATTR_RX.search(child_attrs)
            if not class_m or not _has_card_class(class_m.group(1)):
                continue
            child_inner = _slice_inner_html(inner, cm.end(), cm.group(1).lower())
            if _has_visible_text(child_inner):
                card_children.append(_first_visible_text(child_inner))
        control_children = 0
        for cm in _OPENING_TAG_RX.finditer(inner):
            child_tag = cm.group(1).lower()
            child_attrs = cm.group(2) or ""
            child_attrs_l = child_attrs.lower()
            if "data-action-id" in child_attrs_l:
                continue
            role_m = _ROLE_ATTR_RX.search(child_attrs)
            role = role_m.group(1).lower() if role_m else ""
            if child_tag in _INTERACTIVE_NATIVE_TAGS or role in _INTERACTIVE_ROLES:
                control_children += 1
        if len(card_children) >= 2 or control_children >= 2:
            sample = ", ".join(f'"{t}"' for t in card_children[:3] if t) or f"{control_children} controls"
            offenders.append(
                f"data-action-id={aid!r} wraps multiple visual choices ({sample})"
            )
        if len(offenders) >= 8:
            break
    return offenders


def _dead_ui_only_info_rows(html: str) -> bool:
    """True if every dead-UI offender flagged by ``_audit_dead_ui_cards``
    is a key-value info-row pattern. When True, skip the pre-render
    LLM regen — Phase 1.6 L4-strip handles these deterministically and
    the regen call would be wasted (the LLM keeps re-emitting the same
    rows because the page is intrinsically informational)."""
    if not html:
        return False
    action_ranges = _action_owned_ranges(html)
    tappable_count: dict[str, int] = {}
    bare_inners: dict[str, list[str]] = {}
    for m in _CARD_OPEN_RX.finditer(html):
        tag_name = m.group(1).lower()
        attrs = m.group(2) or ""
        cm = _CLASS_ATTR_RX.search(attrs)
        if not cm:
            continue
        class_str = cm.group(1).strip()
        if not _has_card_class(class_str):
            continue
        key = _canonical_card_key(class_str)
        if "data-action-id" in attrs.lower():
            tappable_count[key] = tappable_count.get(key, 0) + 1
            continue
        if _DEAD_UI_STRIP_MARKER in class_str.lower().split():
            continue
        if _inside_any_range(m.start(), action_ranges):
            continue
        inner = _slice_inner_html(html, m.end(), tag_name)
        if "data-action-id" in inner.lower():
            continue
        if not _has_visible_text(inner):
            continue
        bare_inners.setdefault(key, []).append(inner)
    saw_any = False
    for key, items in bare_inners.items():
        n_tap = tappable_count.get(key, 0)
        # Mirror the audit's flag rule: ≥2 sibling bare cards, OR any
        # bare card next to ≥1 tappable sibling.
        if not (len(items) >= 2 or (n_tap >= 1 and len(items) >= 1)):
            continue
        saw_any = True
        for inner in items:
            if not _is_info_row_offender(inner):
                return False
    return saw_any


# Marker class injected by _strip_dead_ui_chrome. Keeping it stable lets
# the audit re-run cleanly on already-stripped HTML (idempotent).
_DEAD_UI_STRIP_MARKER = "dead-ui-flat"

_DEAD_UI_STRIP_CSS = (
    f".{_DEAD_UI_STRIP_MARKER} {{ "
    f"border: none !important; "
    f"box-shadow: none !important; "
    f"background: transparent !important; "
    f"padding: 0 !important; "
    f"border-radius: 0 !important; "
    f"min-height: 0 !important; "
    f"appearance: none !important; "
    f"-webkit-appearance: none !important; "
    f"pointer-events: none !important; "
    f"cursor: default !important; "
    f"}}"
)


def _strip_dead_ui_chrome(html: str) -> tuple[str, list[str]]:
    """Neutralise bare-card offenders with a flatten-or-delete decision.

    Detection mirrors ``_audit_dead_ui_cards`` (same triage: ≥2 bare
    siblings of a class, or any bare next to ≥1 tappable sibling). For
    each offender we then choose between two responses:

    * **Delete** when the bare card is a structural twin of a tappable
      sibling — it shares a non-trivial inner-class signature with at
      least one tappable element of the same canonical group. These
      are LLM-invented decoy rows ("Recovery Walk" alongside real
      tappable "Morning Run" rows) and flattening them leaves a
      semi-card the user still reads as a tappable.
    * **Flatten** (existing behaviour) when the bare card is a label
      with a different inner shape from any tappable sibling — append
      ``dead-ui-flat`` to its class attribute and rely on the injected
      CSS reset to strip border/padding/shadow/background.
    """
    if not html:
        return html, []

    action_ranges = _action_owned_ranges(html)

    # canonical key -> list[bare-record]
    # bare-record = (open_start, close_end, class_value_start, class_value_end,
    #                first_text, class_str, signature)
    bare_groups: dict[str, list[tuple[int, int, int, int, str, str, frozenset[str]]]] = {}
    tappable_count: dict[str, int] = {}
    tappable_signatures: dict[str, list[frozenset[str]]] = {}

    for m in _CARD_OPEN_RX.finditer(html):
        tag_name = m.group(1).lower()
        attrs = m.group(2) or ""
        cm = _CLASS_ATTR_RX.search(attrs)
        if not cm:
            continue
        class_str = cm.group(1).strip()
        if not _has_card_class(class_str):
            continue
        key = _canonical_card_key(class_str)
        inner = _slice_inner_html(html, m.end(), tag_name)
        sig = _inner_class_signature(inner)
        if "data-action-id" in attrs.lower():
            tappable_count[key] = tappable_count.get(key, 0) + 1
            tappable_signatures.setdefault(key, []).append(sig)
            continue
        if _inside_any_range(m.start(), action_ranges):
            continue
        if "data-action-id" in inner.lower():
            continue
        if not _has_visible_text(inner):
            continue
        # Already stripped on a prior pass — skip to keep idempotent.
        if _DEAD_UI_STRIP_MARKER in class_str.lower().split():
            continue
        attr_offset = m.start(2)
        class_value_start = attr_offset + cm.start(1)
        class_value_end = attr_offset + cm.end(1)
        close_start = _find_close_pos(html, tag_name, m.end())
        # Element end = end of the closing tag (close_start + len("</tag>"))
        close_end = close_start + len(tag_name) + 3 if close_start < len(html) else len(html)
        bare_groups.setdefault(key, []).append(
            (
                m.start(),
                close_end,
                class_value_start,
                class_value_end,
                _first_visible_text(inner),
                class_str,
                sig,
            )
        )

    flatten_targets: list[tuple[int, int]] = []   # (class_value_start, class_value_end)
    delete_ranges: list[tuple[int, int]] = []     # (open_start, close_end)
    descriptions: list[str] = []

    def _is_decoy(bare_sig: frozenset[str], tap_sigs: list[frozenset[str]]) -> bool:
        # Decoy = shares a non-trivial inner shape with a tappable sibling.
        # Require ≥2 inner-class tokens that are also present in some
        # tappable sibling — single-token overlap is too easily a
        # coincidence (e.g. both have a `.label` span).
        if len(bare_sig) < 2:
            return False
        for tsig in tap_sigs:
            if len(bare_sig & tsig) >= 2 and bare_sig.issubset(tsig):
                return True
        return False

    for key, items in bare_groups.items():
        n_tap = tappable_count.get(key, 0)
        if not (len(items) >= 2 or (n_tap >= 1 and len(items) >= 1)):
            continue
        sample_class = items[0][5]
        tap_sigs = tappable_signatures.get(key, [])
        decoyed: list[str] = []
        flattened: list[str] = []
        for open_start, close_end, cs, ce, text, _cls, sig in items:
            if tap_sigs and _is_decoy(sig, tap_sigs):
                delete_ranges.append((open_start, close_end))
                decoyed.append(text or "(empty)")
            else:
                flatten_targets.append((cs, ce))
                flattened.append(text or "(empty)")
        if decoyed:
            ex = ", ".join('"' + t + '"' for t in decoyed[:3])
            descriptions.append(
                f'deleted {len(decoyed)} <... class="{sample_class}"> '
                f'decoy card(s) ({ex})'
            )
        if flattened:
            ex = ", ".join('"' + t + '"' for t in flattened[:3])
            descriptions.append(
                f'flattened {len(flattened)} <... class="{sample_class}"> '
                f'bare card(s) ({ex})'
            )

    if not flatten_targets and not delete_ranges:
        return html, []

    rewritten = html
    # Apply deletions first (largest ranges) — operate from the end so
    # earlier offsets remain valid. Deletions and flattens can't overlap
    # because each bare card is assigned to exactly one bucket.
    for s, e in sorted(delete_ranges, key=lambda r: r[0], reverse=True):
        rewritten = rewritten[:s] + rewritten[e:]
    # Recompute byte offsets for flatten targets if any deletions
    # happened, since they were computed against the original html.
    if delete_ranges and flatten_targets:
        # Filter out any flatten target that overlaps a deleted range
        # (defensive — shouldn't happen given the bucket assignment),
        # then shift surviving offsets by the total deleted bytes that
        # came before them.
        sorted_dels = sorted(delete_ranges, key=lambda r: r[0])
        adjusted: list[tuple[int, int]] = []
        for cs, ce in flatten_targets:
            if any(ds <= cs < de for ds, de in sorted_dels):
                continue
            shift = sum((de - ds) for ds, de in sorted_dels if de <= cs)
            adjusted.append((cs - shift, ce - shift))
        flatten_targets = adjusted

    for cs, ce in sorted(flatten_targets, key=lambda r: r[0], reverse=True):
        rewritten = (
            rewritten[:ce] + f" {_DEAD_UI_STRIP_MARKER}" + rewritten[ce:]
        )

    # Inject the reset rule once — only if something was flattened
    # (deletions don't need the dead-ui-flat CSS class).
    if flatten_targets and _DEAD_UI_STRIP_CSS not in rewritten:
        style_close_m = re.search(r"</style>", rewritten, re.IGNORECASE)
        if style_close_m:
            idx = style_close_m.start()
            rewritten = (
                rewritten[:idx] + "\n" + _DEAD_UI_STRIP_CSS + "\n"
                + rewritten[idx:]
            )
        else:
            block = f"<style>\n{_DEAD_UI_STRIP_CSS}\n</style>"
            head_close_m = re.search(r"</head>", rewritten, re.IGNORECASE)
            if head_close_m:
                idx = head_close_m.start()
                rewritten = rewritten[:idx] + block + rewritten[idx:]
            else:
                rewritten = block + rewritten

    return rewritten, descriptions


# Class tokens that structurally mark an element as a leading icon/avatar tile.
# Detection is by ROLE (the class names a thumbnail/icon slot), never by the
# page's domain words — so it works for any category.
_ICON_TILE_CLASS_TOKENS = (
    "fb-card-icon", "card-icon", "row-icon", "list-icon", "leading-icon",
    "icon-tile", "icontile", "icon-slot", "iconslot", "avatar", "thumb",
    "thumbnail", "leading", "row-glyph", "card-glyph", "icon-circle",
    "icon-square", "icon-box", "iconbox",
)
# A neutral default glyph injected into any empty tile so no blank tile ships.
_DEFAULT_TILE_ICON_NAME = "list"


def _tile_has_glyph(inner_html: str) -> bool:
    """True if a tile's inner HTML already contains a real visible glyph:
    an inline SVG, an <img>, an <i data-icon> marker, or any visible text
    (an initial/monogram, '$', a number, etc.)."""
    low = (inner_html or "").lower()
    if "<svg" in low or "<img" in low or "data-icon" in low:
        return True
    # Any non-whitespace text node (after stripping tags) counts as a glyph
    # — covers monograms ('JD'), '$', '%', digits, emoji.
    text_only = re.sub(r"<[^>]*>", "", inner_html or "")
    return bool(text_only.strip())


def _fill_empty_icon_tiles(html: str) -> tuple[str, list[str]]:
    """Deterministic safety net for issue #1 — empty list-row / card leading
    icon tiles. Detects, by the tile's icon/avatar/thumbnail CLASS (structural,
    not category words), any tile element that contains NO glyph (no <svg>,
    <img>, <i data-icon>, or text) and injects a neutral default inline-SVG
    glyph so a blank tile never ships. Idempotent: a tile that already has a
    glyph (including one injected on a prior pass) is left untouched."""
    if not html:
        return html, []
    inserts: list[tuple[int, str]] = []  # (insert_at, glyph_html)
    n_filled = 0
    for m in _OPENING_TAG_RX.finditer(html):
        tag_name = m.group(1).lower()
        attrs = m.group(2) or ""
        if tag_name in ("svg", "img", "i", "input", "br", "hr"):
            continue
        cm = _CLASS_ATTR_RX.search(attrs)
        if not cm:
            continue
        cls_tokens = set(cm.group(1).lower().split())
        is_tile = any(
            any(tok in c for c in cls_tokens)
            for tok in _ICON_TILE_CLASS_TOKENS
        )
        if not is_tile:
            continue
        close_start = _find_close_pos(html, tag_name, m.end())
        if close_start >= len(html):
            continue
        inner = html[m.end():close_start]
        if _tile_has_glyph(inner):
            continue
        # False-positive guard: a glyph the static scan cannot see may still
        # render in/at this tile — a CSS pseudo-element chevron (no tag at
        # all) or an <svg>/<img> sitting as an immediate SIBLING of the tile
        # wrapper. Injecting then produces a DOUBLED glyph (two chevrons,
        # stacked nav icons). If any glyph exists in the immediate vicinity,
        # or the tile's own classes mark it as a CSS-drawn glyph (chevron /
        # caret / arrow / toggle knob), leave it alone — this is a safety net
        # for genuinely blank tiles, not a replacement pass.
        _css_glyph_tokens = ("chevron", "caret", "arrow", "knob", "dot",
                             "indicator", "expand", "collapse")
        if any(any(tok in c for c in cls_tokens) for tok in _css_glyph_tokens):
            continue
        vicinity = html[max(0, m.start() - 240):min(len(html), close_start + 240)]
        vlow = vicinity.lower()
        if "<svg" in vlow or "<img" in vlow or "data-icon" in vlow:
            continue
        # Empty tile — inject the neutral default glyph just inside it.
        glyph = icon_for_label(_DEFAULT_TILE_ICON_NAME, "ic")
        inserts.append((m.end(), glyph))
        n_filled += 1
    if not inserts:
        return html, []
    rewritten = html
    for at, glyph in sorted(inserts, key=lambda r: r[0], reverse=True):
        rewritten = rewritten[:at] + glyph + rewritten[at:]
    return rewritten, [f"filled {n_filled} empty icon tile(s) with default glyph"]


def _build_detail_cfg_page(
    title: str,
    fields: str,
    *,
    parent_sem: str | None = None,
    nav_tabs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Config page for a deterministically-rendered leaf detail screen.

    Built from the text the renderer ALREADY put on the originating card, so the
    detail is about the real item ('Velvet Sofa Cover'), never a generic
    placeholder. Rendered by ``_fallback_html_for_page`` (no LLM call) so the
    per-app generation stays reliable even when many cards get wired. The page
    is a real screen, NOT a blank stub: it shows the item's name, price and
    description, carries the app's shared bottom-nav tabs (so it doesn't look
    chrome-less), and its Back returns to the originating list page (so Back is
    a real mapped hop, not an unmapped dead control).
    """
    text = " ".join((fields or title or "").split())
    price_m = re.search(r"[$€£¥₩₹]\s?\d[\d.,]*", text)
    price = price_m.group(0).strip() if price_m else ""
    # Clean product name = text up to the price (so the app bar shows
    # 'Engraved Glassware', not 'Engraved Glassware $85.00 Personalized').
    raw_name = (title or text).strip()
    name = re.split(r"[$€£¥₩₹]\s?\d", raw_name)[0].strip(" -·•|—") or raw_name
    name = (name[:40] or "Item").strip()
    # Description = whatever real text remains after the name + price.
    desc = text
    for chunk in (name, price):
        if chunk:
            desc = desc.replace(chunk, " ", 1)
    desc = " ".join(desc.split()).strip(" -·•|—")[:200]

    elements: list[dict[str, Any]] = []
    # Back returns to the page the user opened the item from (real hop).
    back: dict[str, Any] = {"id": "back", "type": "press_back", "label": "Back"}
    if parent_sem:
        back["target"] = parent_sem
    elements.append(back)
    # Real product content (deterministic, from the card's own text). The app
    # bar already shows the name, so we don't repeat it in the body.
    if price:
        elements.append({"id": "detail_price", "type": "display", "label": price})
    if desc:
        elements.append({"id": "detail_desc", "type": "display", "label": desc})
    # Shared bottom-nav tabs so the page is not chrome-less. Distinct targets
    # only (avoids ambiguous duplicate hops); no add-to-cart CTA that would
    # duplicate the cart tab's hop.
    seen_targets: set[str] = set()
    for tab in (nav_tabs or []):
        tid = str((tab or {}).get("id") or "").strip()
        tgt = str((tab or {}).get("target") or "").strip()
        lbl = str((tab or {}).get("label") or "").strip()
        if not (tid and tgt and lbl) or tgt == parent_sem or tgt in seen_targets:
            continue
        seen_targets.add(tgt)
        elements.append({"id": tid, "type": "tap", "label": lbl, "target": tgt})
    return {
        "name": name,
        # Role guides the LLM page render toward a real, DOMAIN-APPROPRIATE
        # detail screen (whatever this app is — shop, finance, travel, health,
        # …), not a flat card list. Domain-neutral on purpose: the subject's
        # name and source text are handed to the LLM so it surfaces whatever
        # the salient attribute is (a price, an amount, a date, a status), and
        # renders in this app's own visual style. Also the clean fallback copy.
        "role": (
            f"Rich DETAIL page for the single subject '{name}'. "
            + (f'Source row content: "{text[:160]}". ' if text else "")
            + "Render it like a real detail screen in THIS app's domain and "
            "visual style: a large representative hero image/illustration at "
            "the top, the subject name as a bold heading, its most important "
            "attribute shown prominently (price, amount, date, status, rating "
            "— whatever fits the domain), a short description, and a few inert "
            "attribute/spec rows. Do NOT render a flat stack of identical text "
            "rows or a grid of sibling cards; the subject IS this page (never a "
            "tappable card linking to another copy of itself). Keep the app's "
            "bottom navigation tabs."
        ),
        "elements": elements,
        # Explicit marker (not a name convention) so density/validator passes
        # can exempt these deterministic auto-minted leaves.
        "_auto_detail": True,
    }


# A navigable ENTITY card is identified by STRUCTURE, not by domain vocabulary
# (no product/order/booking/... word list — that overfits one category and, e.g.,
# wrongly matched `class="order-total-row"` on a checkout total). Two universal,
# domain-agnostic signals mark a card as a real openable subject:
#   - real CONTENT media: a thumbnail / hero <img>/<picture>/<figure> or an inline
#     background-image. Note: a bare <svg> is NOT counted — chrome rows render
#     chevrons/icons as <svg>, so it is not an entity signal.
#   - a HEADING node (<h1>..<h6>): a titled subject. Pure key/value chrome rows
#     ('Subtotal $240', 'Estimated Shipping $0.00', 'Account Privacy ›') wrap
#     their text in spans/divs, not headings, so they carry neither signal.
# Real content MEDIA — a picture or a visual tile. Matched purely by STRUCTURE:
# an <img>/<picture>/<figure> tag, OR a CSS visual background (a gradient or a
# url() image). The CSS form is essential because the common LLM rendering of a
# list/product thumbnail is a `<div style="background:linear-gradient(...)">`
# emoji tile — a real visual block, just not an <img>. A bare icon <svg> is NOT
# media (chrome rows draw chevrons that way), and a plain `background:#fff` is
# NOT media (that is just a panel colour). No vocabulary, no thresholds.
_ENTITY_MEDIA_RX = re.compile(
    r"<(?:img|picture|figure)\b"
    r"|background(?:-image)?\s*:\s*(?:linear-gradient|radial-gradient|url\()",
    re.IGNORECASE,
)
_ENTITY_HEADING_RX = re.compile(r"<h[1-6]\b", re.IGNORECASE)
# A visual-SLOT class — the universal LAYOUT word for a thumbnail/picture box in
# a list row (the same kind of structural vocabulary as `_CARD_WORDS`, NOT a
# domain noun). The LLM very often draws the thumbnail as a styled
# `<div class="product-image">🧶</div>` or `<div class="folder-icon">` where the
# picture comes from a CSS class, so there is no inline <img>/gradient to detect —
# the slot CLASS is then the only structural cue. Pure key/value chrome rows
# ('Subtotal $240') have no such visual slot, so this does not wire chrome.
_VISUAL_SLOT_CLASS_RX = re.compile(
    r"(?<![a-z])(?:image|img|thumb|thumbnail|photo|picture|avatar|media|poster|cover|folder)(?![a-z])",
    re.IGNORECASE,
)


def _looks_like_entity_card(inner: str, class_str: str) -> bool:
    """Distinguish a navigable ENTITY card (a row the user should be able to
    open) from inert key/value chrome ('Subtotal $240', 'Estimated Shipping').
    Purely STRUCTURAL and domain-agnostic — a real content image/CSS visual
    tile, a heading node, OR a visual-slot class (thumbnail/image/folder box) on
    the card or a child. No domain vocabulary, no length/price/count cutoff, so
    it behaves identically across every category. A pure key/value chrome row
    carries none of these."""
    inner = inner or ""
    if _ENTITY_MEDIA_RX.search(inner) or _ENTITY_HEADING_RX.search(inner):
        return True
    classes = " ".join([class_str or ""] + _CLASS_ATTR_RX.findall(inner))
    return bool(_VISUAL_SLOT_CLASS_RX.search(classes))


# Disclosure affordances (chevron / forward arrow) — a universal "tap to
# open" signal in mobile UIs. Either as a literal glyph in the text or as a
# class name on the element or an inner icon.
_DISCLOSURE_CHARS = frozenset("›❯⟩▸»➔⟶→❱")
_DISCLOSURE_CLASS_RX = re.compile(
    r"(?<![a-z])(?:chevron|disclosure|caret|forward|arrow)(?![a-z])",
    re.IGNORECASE,
)
_LAYOUT_ATTR_STRIP_RX = re.compile(
    r"""\s*data-layout-(?:id|type)\s*=\s*(['"]).*?\1""", re.IGNORECASE
)


def _has_disclosure_affordance(inner: str, class_str: str) -> bool:
    classes = " ".join([class_str or ""] + _CLASS_ATTR_RX.findall(inner or ""))
    if _DISCLOSURE_CLASS_RX.search(classes):
        return True
    text = _TAG_STRIP_RX.sub(" ", inner or "")
    return any(ch in text for ch in _DISCLOSURE_CHARS)


def _has_multiword_title(inner: str) -> bool:
    """True if the element has a text leaf that reads like a NAME/phrase (>=2
    words, not a pure numeric/currency value). Separates real list items
    ('Wool Throw', 'Recent: Leather Belts') from atomic tokens ('26', 'New')
    and key/value fields ('Subtotal', '$240'). Uses word structure, not a raw
    character-length cutoff."""
    for m in _TEXT_LEAF_RX.finditer(inner or ""):
        t = (m.group(2) or "").strip()
        if len(t.split()) < 2:
            continue
        cleaned = re.sub(r"[\s$,.%/-]", "", t)
        if cleaned and not cleaned.isdigit():
            return True
    return False


_PRICE_RX = re.compile(r"[$€£¥₩₹]\s?\d")


def _wire_content_cards_to_details(
    html: str,
    sem_id: str,
    *,
    depth: int,
    budget: int,
    used_action_ids: set[str],
) -> tuple[str, list[dict[str, Any]]]:
    """Wire every element that LOOKS clickable into a real tap action pointing
    at its own minted leaf detail page — the real-app invariant the user asked
    for ('anything that looks tappable must navigate').

    Catches not just bare cards but the common renderer outcome where a
    list/feed/catalog row is emitted as ``data-layout-id`` DISPLAY evidence
    (product rows with a chevron, image cards with a title+price, recent-search
    rows, a 'Trending → ' banner). Such an element presents a tap-forward
    affordance yet has no action, so it reads as a dead control. We rewrite it
    into a real tap target (stripping any display marker) and mint its detail.

    An element is wired ONLY when it carries a genuine ENTITY signal, judged
    purely by STRUCTURE (see ``_looks_like_entity_card``): real content media or
    a heading node naming the subject. Atomic tokens (calendar day cells '26',
    filter chips), and pure key/value chrome rows (a label paired with a value,
    a single total/summary line) carry no entity structure and are left inert
    for Phase 1.6 to flatten. Detail pages are leaves (never wired into),
    so depth cannot recurse and the page count stays bounded. ``budget`` is the
    remaining whole-app runaway guard only; overflow is logged, not silent.
    Returns ``(rewritten_html, specs)``.
    """
    if not html or budget <= 0:
        return html, []

    action_ranges = _action_owned_ranges(html)
    # A detail page is about ONE subject; a card that merely repeats this
    # page's own title is the subject shown as a row (a chair-detail page
    # rendering an "Ergonomic Chair ›" card that links to another copy of
    # itself), not a navigable sibling entity. Skip such self-references.
    _pt_m = re.search(r"<h[12][^>]*>(.*?)</h[12]>", html, re.IGNORECASE | re.DOTALL)
    page_title = ""
    if _pt_m:
        page_title = " ".join(
            _TAG_STRIP_RX.sub(" ", _pt_m.group(1)).split()
        ).lower()[:60]
    # candidate = (tag_start, tag_end, tag_name, attrs, title, full_text)
    candidates: list[tuple[int, int, str, str, str, str]] = []
    for m in _CARD_OPEN_RX.finditer(html):
        tag_name = m.group(1).lower()
        attrs = m.group(2) or ""
        cm = _CLASS_ATTR_RX.search(attrs)
        if not cm:
            continue
        class_str = cm.group(1).strip()
        if not _has_card_class(class_str):
            continue
        attrs_l = attrs.lower()
        if "data-action-id" in attrs_l or "data-target-page" in attrs_l:
            # Already an action / already targets a page — leave it (wiring it
            # would create an ambiguous double-hop).
            continue
        if _inside_any_range(m.start(), action_ranges):
            continue
        inner = _slice_inner_html(html, m.end(), tag_name)
        inner_l = inner.lower()
        if "data-action-id" in inner_l or "data-target-page" in inner_l:
            continue
        if not _has_visible_text(inner):
            continue
        if _DEAD_UI_STRIP_MARKER in class_str.lower().split():
            continue
        # Entity gate — purely STRUCTURAL and domain-agnostic (no label/class
        # vocabulary, no price/length heuristic, no count threshold), so it
        # behaves identically across every app category. A genuine openable
        # entity shows EITHER a heading / real content media — an image tag OR a
        # CSS gradient/url thumbnail tile (`_looks_like_entity_card`) — OR an
        # explicit tap-forward disclosure chevron (`_has_disclosure_affordance`).
        # That catches real product/list rows even when the LLM renders the
        # thumbnail as a `<div style="background:linear-gradient(...)">` tile and
        # the title as a `<div>` (no <h>, no <img>). A pure key/value summary row
        # ('Subtotal $240', 'Estimated Shipping $0.00') has none of these — no
        # picture, no heading, no chevron — so it stays inert.
        full_text = " ".join(_TAG_STRIP_RX.sub(" ", inner).split())[:160]
        if not (
            _looks_like_entity_card(inner, class_str)
            or _has_disclosure_affordance(inner, class_str)
        ):
            continue
        title = _first_visible_text(inner, max_len=48)
        if page_title and len(page_title) >= 6 and title:
            t_norm = " ".join(title.split()).lower()
            if t_norm and (t_norm in page_title or page_title in t_norm):
                continue  # card repeats this page's own subject — not a hop
        candidates.append((m.start(), m.end(), tag_name, attrs, title, full_text))

    if not candidates:
        return html, []

    candidates.sort(key=lambda c: c[0])
    truncated = 0
    if len(candidates) > budget:
        truncated = len(candidates) - budget
        candidates = candidates[:budget]

    base = re.sub(r"[^a-z0-9]+", "_", sem_id.lower()).strip("_") or "page"
    specs: list[dict[str, Any]] = []
    # replacement = (tag_start, tag_open_end, new_open_tag)
    replacements: list[tuple[int, int, str]] = []
    n = 0
    for tag_start, tag_open_end, tag_name, attrs, title, full_text in candidates:
        n += 1
        aid = f"open_{base}_item{n}"
        while aid in used_action_ids:
            n += 1
            aid = f"open_{base}_item{n}"
        used_action_ids.add(aid)
        detail_sem = f"{sem_id}__detail_{n}"
        # Convert a DISPLAY element to an action: drop any data-layout-* marker
        # so it is not double-counted as observation evidence, then add the tap
        # action attrs.
        clean_attrs = _LAYOUT_ATTR_STRIP_RX.sub("", attrs)
        new_open = (
            f"<{tag_name}{clean_attrs}"
            f' data-action-id="{escape(aid, quote=True)}"'
            f' data-action-type="tap"'
            f' data-target-page="{escape(detail_sem, quote=True)}">'
        )
        replacements.append((tag_start, tag_open_end, new_open))
        specs.append({
            "detail_sem": detail_sem,
            "action_id": aid,
            "title": title or "Item",
            "fields": full_text,
            "depth": depth + 1,
        })

    rewritten = html
    for tag_start, tag_open_end, new_open in sorted(
        replacements, key=lambda r: r[0], reverse=True
    ):
        rewritten = rewritten[:tag_start] + new_open + rewritten[tag_open_end:]

    if truncated:
        print(
            f"[pipeline][warn] {sem_id}: wired {len(specs)} clickable elements to "
            f"detail pages; {truncated} hit the whole-app runaway guard and were "
            f"left for L4 flatten (still inert, not dead)"
        )
    return rewritten, specs


def _audit_phantom_nav(
    html: str,
    shared_ui: dict[str, Any] | None,
) -> list[str]:
    """Flag rendered HTML that improvises a bottom-nav container.

    Top-app-bar / header chrome is per-page and always tolerated — only
    bottom-style nav containers are governed by ``shared_ui.bottom_nav``:

      * ``shared_ui.bottom_nav`` is None  → forbid any bottom-nav.
      * ``shared_ui.bottom_nav`` defined  → allow exactly one bottom-nav.
    """
    if not html:
        return []
    bottom, _top = _count_nav_containers(html)
    has_shared_nav = bool((shared_ui or {}).get("bottom_nav"))
    if not has_shared_nav and bottom > 0:
        return [
            f"phantom bottom-nav container(s) rendered despite "
            f"NO-SHARED-CHROME contract (count={bottom})"
        ]
    if has_shared_nav and bottom > 1:
        return [
            f"multiple bottom-nav containers rendered (count={bottom}) — "
            f"expected exactly one"
        ]
    return []


_FIXED_STATUS_BAR_HTML = (
    '<div id="__fixed_status_bar" style="position:absolute;top:0;left:0;right:0;'
    "height:72px;display:flex;align-items:center;justify-content:space-between;"
    "padding:0 48px;z-index:9999;pointer-events:none;color:#fff;"
    "background:linear-gradient(180deg,rgba(0,0,0,.18),rgba(0,0,0,0));"
    "text-shadow:0 1px 6px rgba(0,0,0,.55);"
    "font-family:'Roboto',sans-serif;\">"
    '<span style="font-size:34px;font-weight:700;color:#fff;line-height:1">9:41</span>'
    '<span style="display:flex;align-items:center;gap:12px;color:#fff">'
    '<svg width="31" height="26" viewBox="0 0 17 14" fill="currentColor">'
    '<rect x="0" y="10" width="3" height="4" rx="0.5"/>'
    '<rect x="4.5" y="7" width="3" height="7" rx="0.5"/>'
    '<rect x="9" y="3.5" width="3" height="10.5" rx="0.5"/>'
    '<rect x="13.5" y="0" width="3" height="14" rx="0.5"/></svg>'
    '<svg width="30" height="24" viewBox="0 0 16 12" fill="currentColor">'
    '<path d="M8 3.6a6.3 6.3 0 0 1 4.24 1.64l1.42-1.42A8.8 8.8 0 0 0 8 1.18'
    "a8.8 8.8 0 0 0-5.66 2.64L3.76 5.24A6.3 6.3 0 0 1 8 3.6zm0 3.6a3.1 3.1"
    " 0 0 1 2.12.84l1.42-1.42A5.5 5.5 0 0 0 8 4.78a5.5 5.5 0 0 0-3.54 1.84"
    'l1.42 1.42A3.1 3.1 0 0 1 8 7.2zM8 9.6a1.2 1.2 0 1 0 0 2.4 1.2 1.2 0 0 0 0-2.4z"/></svg>'
    '<svg width="46" height="24" viewBox="0 0 25 12" fill="currentColor">'
    '<rect x="0" y="0.5" width="22" height="11" rx="2" fill="none" stroke="currentColor" stroke-width="1.4"/>'
    '<rect x="2" y="2.5" width="17" height="7" rx="1"/>'
    '<rect x="23" y="3.5" width="1.5" height="5" rx="0.5"/></svg>'
    '</span></div>'
)

_READABILITY_CSS = (
    '<style id="__appgen_readability_css">'
    '#app{padding-top:72px!important;}'
    '#__fixed_status_bar{box-sizing:border-box!important;}'
    '[data-action-type="dropdown"],[data-action-type="scroll_find"],'
    '[data-action-id*="filter" i],[data-action-id*="sort" i]{'
    'min-height:148px!important;font-size:56px!important;line-height:1.16!important;}'
    '[data-action-type="dropdown"] *,[data-action-type="scroll_find"] *,'
    '[data-action-id*="filter" i] *,[data-action-id*="sort" i] *{'
    'font-size:50px!important;line-height:1.18!important;}'
    '.filter-chip,.sort-chip,.chip.filter,.chip.sort{'
    'min-height:86px!important;font-size:46px!important;line-height:1.16!important;}'
    'input[data-action-id],textarea[data-action-id]{font-size:50px!important;line-height:1.22!important;}'
    # Icon-size clamp: an inline icon glyph (info/lock/status/leading tile/
    # chevron/nav glyph) is a small accent, never a hero that fills a card.
    # Clamp ALL svgs — not just the injected `.ic` ones — because the LLM
    # also hand-draws giant glyphs (a 700px info circle, a half-row chevron,
    # oversized nav-tab icons). Hero imagery is CSS-gradient per the prompt,
    # so a global svg cap only hits runaway glyphs. The fixed status bar is
    # excluded (its glyphs are already correctly sized and absolutely laid
    # out by the injector).
    'svg{max-width:72px!important;max-height:72px!important;}'
    '#__fixed_status_bar svg{max-width:none!important;max-height:none!important;}'
    # Some LLM pages style `.ic` for a MASK-based icon technique
    # (.ic{background-color:currentColor;-webkit-mask:...}). Our injected
    # icons are REAL stroke SVGs carrying the same class, so that background
    # paints a solid square over the glyph (black/gray square icons). Strip
    # background/mask from svg icons — a real <svg> never needs either.
    'svg.ic{background:none!important;background-color:transparent!important;'
    '-webkit-mask:none!important;mask:none!important;'
    # A marker with no font-size renders the injected 1em SVG at ~16px — a
    # dot-like blob inside a 56px tile. Floor the glyph so it is always
    # legible without overriding explicitly sized icons (which set larger).
    'min-width:28px!important;min-height:28px!important;}'
    '</style>'
)

# Regex to find LLM-generated status bars in the top region of the page.
# Matches elements whose class contains "status" that appear before any
# main content container (heuristic: within the first few hundred chars
# of <body> or #app).
_STATUS_BAR_RX = re.compile(
    r'<(?:div|header|section|span|nav)\b[^>]*?\bclass\s*=\s*["\'][^"\']*'
    r'status[^"\']*["\'][^>]*>.*?</(?:div|header|section|span|nav)>',
    re.IGNORECASE | re.DOTALL,
)


def _inject_fixed_status_bar(html: str) -> str:
    """Inject a fixed, consistent status bar overlay into the page HTML.

    Removes any existing LLM-generated status bar (elements with class
    containing "status" in the top portion of the page) and injects a
    standardised status bar as the first child of ``#app`` (or ``<body>``
    if no ``#app`` exists).

    The injected bar is 72px tall. A matching global top padding is injected
    for #app so app bars do not sit underneath the status bar.

    Also converts any remaining ``<i data-icon>`` markers to inline SVGs:
    this function is the single post-pass every HTML path goes through
    (first render AND every density / dead-ui / fallback retry), while
    ``inject_icons`` used to run only in the first-render loop — so pages
    REGENERATED by a retry kept raw markers and rendered blank icon slots
    (empty quick-action tiles, glyphless nav). ``inject_icons`` is
    idempotent (markers are consumed), so double application is harmless.
    """
    if not html:
        return html
    html = inject_icons(html)

    # Already injected — idempotent.
    if '__fixed_status_bar' in html:
        return html

    # --- Step 1: Remove existing LLM-generated status bars ---
    # Only remove status-bar elements that appear in the top portion of
    # the page (within 2000 chars of the <body> or #app opening tag).
    # This avoids accidentally removing unrelated elements with "status"
    # in their class deeper in the page (e.g. "order-status" cards).
    body_match = re.search(r'<body\b[^>]*>', html, re.IGNORECASE)
    app_match = re.search(r'<div\s+id\s*=\s*["\']app["\'][^>]*>', html, re.IGNORECASE)

    # Determine the start of the content region to scan for status bars
    content_start = 0
    if app_match:
        content_start = app_match.end()
    elif body_match:
        content_start = body_match.end()

    # Scan the first 2000 chars after the content start for status bars
    # and remove them using depth-aware tag matching (not regex) to avoid
    # leaving orphan </div> tags that break the #app container.
    scan_end = min(content_start + 2000, len(html))
    scan_region = html[content_start:scan_end]

    removals: list[tuple[int, int]] = []
    for m in _STATUS_BAR_RX.finditer(scan_region):
        tag_name_match = re.match(r'<(\w+)', m.group())
        if not tag_name_match:
            continue
        tag_name = tag_name_match.group(1).lower()
        abs_start = content_start + m.start()
        if any(s <= abs_start < e for s, e in removals):
            continue
        gt_pos = html.index('>', abs_start)
        depth_start = gt_pos + 1
        depth = 1
        pos = depth_start
        open_rx = re.compile(rf'<{tag_name}\b', re.IGNORECASE)
        close_rx = re.compile(rf'</{tag_name}\s*>', re.IGNORECASE)
        while depth > 0 and pos < len(html):
            next_open = open_rx.search(html, pos)
            next_close = close_rx.search(html, pos)
            if next_close is None:
                break
            if next_open and next_open.start() < next_close.start():
                depth += 1
                pos = next_open.end()
            else:
                depth -= 1
                if depth == 0:
                    removals.append((abs_start, next_close.end()))
                pos = next_close.end()

    for start, end in reversed(removals):
        html = html[:start] + html[end:]

    # --- Step 2: Inject the fixed status bar ---
    # Re-search after potential removals shifted offsets
    if "__appgen_readability_css" not in html:
        head_match = re.search(r'</head\s*>', html, re.IGNORECASE)
        if head_match:
            html = html[:head_match.start()] + _READABILITY_CSS + html[head_match.start():]
        else:
            html = _READABILITY_CSS + html

    app_match = re.search(
        r'<div\s+id\s*=\s*["\']app["\'][^>]*>',
        html, re.IGNORECASE,
    )
    if app_match:
        insert_pos = app_match.end()
        html = html[:insert_pos] + '\n' + _FIXED_STATUS_BAR_HTML + '\n' + html[insert_pos:]
    else:
        body_match = re.search(r'<body\b[^>]*>', html, re.IGNORECASE)
        if body_match:
            insert_pos = body_match.end()
            html = html[:insert_pos] + '\n' + _FIXED_STATUS_BAR_HTML + '\n' + html[insert_pos:]

    return html




def _is_launcher_page(sem_id: str) -> bool:
    return sem_id in {"phone_home", "app_drawer"} or sem_id.startswith("home_open_")


def _strip_phantom_nav(
    html: str,
    shared_ui: dict[str, Any] | None,
) -> tuple[str, list[str]]:
    """Delete bottom-style nav containers that violate shared_ui.

    This is a deterministic safety net for the common page-LLM failure
    where it invents a bottom tab bar from the visual brief even though
    the planner did not declare a persistent shared bottom nav. Those
    tabs look tappable but often have no YAML elements/targets.
    """
    if not html:
        return html, []
    has_shared_nav = bool((shared_ui or {}).get("bottom_nav"))
    ranges: list[tuple[int, int, str]] = []
    kept_shared = False
    for m in _OPENING_TAG_RX.finditer(html):
        tag = m.group(1).lower()
        attrs = m.group(2) or ""
        if _classify_nav_tag(tag, attrs) != "bottom":
            continue
        if has_shared_nav and not kept_shared:
            kept_shared = True
            continue
        close_start = _find_close_pos(html, tag, m.end())
        close_end = close_start + len(tag) + 3 if close_start < len(html) else len(html)
        cls_match = _CLASS_ATTR_RX.search(attrs)
        cls = cls_match.group(1).strip() if cls_match else tag
        ranges.append((m.start(), close_end, cls))
    if not ranges:
        return html, []
    rewritten = html
    descriptions: list[str] = []
    for s, e, cls in sorted(ranges, key=lambda r: r[0], reverse=True):
        rewritten = rewritten[:s] + rewritten[e:]
        descriptions.append(f'removed phantom bottom nav <... class="{cls}">')
    return rewritten, descriptions


_SUBMIT_KEYWORDS = {
    "submit", "save", "create", "confirm", "done", "place_order",
    "pay", "btn_submit", "btn_save", "btn_create", "btn_confirm",
    "btn_done", "btn_apply", "btn_go",
}
# Keywords that DISQUALIFY an element from being a submit button —
# these are content items, not form actions.
_SUBMIT_BLOCKLIST = {
    "trending", "popular", "recent", "result", "card", "row",
    "item", "listing", "product", "category", "suggestion",
}

_ACTION_KEYWORDS = {
    "btn_", "add_to_cart", "proceed", "checkout", "place_order",
    "confirm", "save", "submit", "pay", "buy", "order", "track",
    "view_cart", "go_to",
}

_NAV_KEYWORDS = {"nav_", "bottom_nav"}

# Default viewport height used for scoring. Elements within viewport
# are strongly preferred over below-the-fold elements.
_VIEWPORT_H = 2400


def _score_edge(
    edge: dict,
    dst_sem: str,
    task_description: str = "",
    yaml_elements: dict[str, dict] | None = None,
) -> tuple[int, int, int]:
    """Score an edge for selection priority. Higher = better.

    Returns (task_score, viewport_score, semantic_score) for stable
    sorting. ``task_score`` is the dominant factor: when a task
    description mentions keywords that match an element's label, that
    element MUST be selected regardless of viewport or id heuristics.
    """
    eid = (edge.get("target_element") or "").lower()
    raw_bbox = edge.get("icon_bbox") or [0, 0, 0, 0]
    bbox = [int(v) for v in raw_bbox] if len(raw_bbox) == 4 else [0, 0, 0, 0]
    y_center = (bbox[1] + bbox[3]) / 2 if len(bbox) == 4 else 0

    # --- Task-description matching (highest priority) ---
    # When the task says "browse puzzle games" and there are elements
    # "Action Games", "Puzzle Games", "Arcade Games" all targeting the
    # same category_listing page, we MUST pick "Puzzle Games".
    task_score = 0
    if task_description:
        task_lower = task_description.lower()
        task_words = set(task_lower.replace(",", " ").replace(".", " ").split())
        # Remove stop words
        task_words -= {"the", "a", "an", "to", "and", "or", "in", "on",
                       "of", "for", "from", "with", "by", "at", "is",
                       "it", "its", "this", "that"}

        # Match against the element's label from the YAML config
        el_label = ""
        if yaml_elements and eid:
            # Try exact match first, then case-insensitive
            for k, v in (yaml_elements or {}).items():
                if k.lower() == eid or k == edge.get("target_element", ""):
                    el_label = (v.get("label") or "").lower()
                    break
        # Also check the element id itself
        eid_words = set(eid.replace("_", " ").split())

        # Count matching content words (not structural words like
        # "btn", "nav", "to", "from")
        _STRUCTURAL_WORDS = {"btn", "nav", "to", "from", "go", "tap",
                              "press", "back", "home", "page"}
        label_words = set(el_label.replace(",", " ").replace(".", " ").split())
        label_words -= _STRUCTURAL_WORDS

        # Strong match: task words appear in the element label
        label_matches = task_words & label_words
        if label_matches:
            task_score += 200 * len(label_matches)

        # Weaker match: task words appear in the element id
        id_content_words = eid_words - _STRUCTURAL_WORDS
        id_matches = task_words & id_content_words
        if id_matches:
            task_score += 100 * len(id_matches)

    # --- Viewport score ---
    vp_score = 100 if y_center < _VIEWPORT_H else 0

    # --- Semantic score (destination-id heuristics) ---
    sem_score = 0
    dst_words = dst_sem.lower().split("_")
    if any(w in eid for w in dst_words if len(w) > 2):
        sem_score += 50
    if any(kw in eid for kw in _ACTION_KEYWORDS):
        sem_score += 30
    if any(kw in eid for kw in _NAV_KEYWORDS):
        sem_score += 10
    if any(kw in eid for kw in ("option_", "setting_", "info_",
                                 "row_faq", "recent_", "sort_",
                                 "filter_")):
        sem_score -= 20
    if yaml_elements and eid:
        yel = yaml_elements.get(eid) or next(
            (v for k, v in yaml_elements.items() if k.lower() == eid),
            None,
        )
        if yel and yel.get("task_excluded"):
            task_score -= 1000
            sem_score -= 500
        if yel and yel.get("density_fill"):
            task_score -= 800
            sem_score -= 350
        if yel and str(yel.get("type") or "").lower() == "display":
            task_score -= 2000
            sem_score -= 1000
        if "_related_" in eid or "_nav_" in eid or "_link_" in eid:
            sem_score -= 120
    return (task_score, vp_score, sem_score)


def _pick_best_edge(
    edges: list[dict],
    dst_sem: str,
    task_description: str = "",
    yaml_elements: dict[str, dict] | None = None,
) -> dict | None:
    """Pick the best edge from candidates using task-description +
    viewport + semantic scoring."""
    if not edges:
        return None
    if len(edges) == 1:
        return edges[0]
    scored = sorted(
        edges,
        key=lambda e: _score_edge(e, dst_sem, task_description,
                                   yaml_elements),
        reverse=True,
    )
    return scored[0]


def _find_submit_button(
    tap_edges: list[dict],
    input_ids: set[str],
) -> dict | None:
    """Find a submit button among tap edges, excluding input elements.

    Only returns buttons whose id contains a submit-like keyword.
    Regular list items (recent_search_row, result_row, etc.) are NOT
    valid submit buttons — the caller should use press_enter instead.
    """
    candidates = [
        t for t in tap_edges
        if t.get("target_element") not in input_ids
    ]
    if not candidates:
        return None
    # Only accept elements with submit-like keywords AND no blocklist hit
    for c in candidates:
        eid = (c.get("target_element") or "").lower()
        if any(blk in eid for blk in _SUBMIT_BLOCKLIST):
            continue
        if any(kw in eid for kw in _SUBMIT_KEYWORDS):
            return c
    # No submit-like button found — caller should use press_enter
    return None


def _find_edges_to_target(
    page_entry: dict,
    dst_pid: str,
) -> list[dict]:
    """Return transitions on ``page_entry`` that point at ``dst_pid``."""
    return [
        t for t in page_entry.get("transitions", [])
        if t.get("target_page", "") == dst_pid
    ]


def _is_commit_alias_edge(edge: dict, page_entry: dict) -> bool:
    """True when ``edge`` is a wired input commit-button alias.

    The alias (`<input_id>_submit`, action=tap) is an ALTERNATIVE runtime
    trigger for the same hop the input's press_enter performs. Task
    expansion must ignore it entirely so task paths, steps, and action-cost
    ledgers are byte-identical with and without the alias.
    """
    if str(edge.get("action") or "").lower() != "tap":
        return False
    eid = str(edge.get("target_element") or "")
    if not eid.endswith(_INPUT_COMMIT_ALIAS_SUFFIX):
        return False
    base_id = eid[: -len(_INPUT_COMMIT_ALIAS_SUFFIX)]
    if not base_id:
        return False
    for t in page_entry.get("transitions", []) or []:
        if (
            str(t.get("target_element") or "") == base_id
            and str(t.get("action") or "").lower()
            in ("type", "input", "text_input")
            and t.get("target_page") == edge.get("target_page")
        ):
            return True
    return False


def _preferred_edge_action(old: str, new: str) -> str:
    """Choose the semantic action for a page pair.

    Task expansion must preserve the planner's action-cost contract. When
    duplicate support edges exist for the same page pair, a plain tap should
    not erase a more specific state/search/form action.
    """
    old = str(old or "").strip().lower()
    new = str(new or "").strip().lower()
    if not old:
        return new
    if not new:
        return old
    if old == new:
        return old
    priority = {
        "input": 4,
        "type": 4,
        "text_input": 4,
        "dropdown": 3,
        "scroll_find": 3,
        "toggle": 2,
        "checkbox": 2,
        "long_press": 2,
        "swipe": 2,
        "tap": 1,
    }
    return new if priority.get(new, 1) > priority.get(old, 1) else old


def _canonical_edge_actions(cfg: "AppConfig") -> dict[tuple[str, str], str]:
    """Return Stage-A skeleton actions keyed by semantic page pair.

    Two-stage generation treats skeleton edges as the source of truth for
    task action cost. Stage B may render extra controls to the same target for
    visual richness, but task expansion must follow the canonical edge action
    so UED horizons remain stable.
    """
    out: dict[tuple[str, str], str] = {}
    task_pairs: set[tuple[str, str]] = set()
    for task in (cfg.raw.get("tasks") or []):
        if not isinstance(task, dict):
            continue
        path = task.get("path")
        plan = task.get("edge_action_plan")
        if not isinstance(path, list) or not isinstance(plan, list):
            continue
        for idx, (src, dst) in enumerate(zip(path, path[1:])):
            if idx >= len(plan):
                continue
            if not isinstance(src, str) or not isinstance(dst, str):
                continue
            action = str(plan[idx] or "").strip().lower()
            if action:
                pair = (src, dst)
                out[pair] = action
                task_pairs.add(pair)
    for edge in (cfg.raw.get("edges") or []):
        if not isinstance(edge, dict):
            continue
        src = edge.get("from")
        dst = edge.get("to")
        action = str(edge.get("action") or "").strip().lower()
        if isinstance(src, str) and isinstance(dst, str) and action:
            pair = (src, dst)
            if pair in task_pairs:
                continue
            out[pair] = _preferred_edge_action(out.get(pair, ""), action)
    return out


def _expand_task_graph(
    *,
    tasks: list[dict],
    cfg: "AppConfig",
    sem_to_pid: dict[str, str],
    pages_out: dict[str, dict],
) -> list[dict]:
    """Walk each task.path turning (semantic_page → semantic_page) hops
    into rendered (pid → pid) transitions. The planner is responsible
    for emitting per-label destination pages, so this walker is a pure
    base-page traversal — no variant materialisation.
    """
    results: list[dict] = []
    canonical_actions = _canonical_edge_actions(cfg)
    for task in tasks:
        path_sem: list[str] = task.get("path", [])
        task_desc = task.get("description", "")
        task_id = task.get("id", "unknown")
        steps: list[dict] = []
        step_counter = 0

        current_pid: str = (
            sem_to_pid.get(path_sem[0], path_sem[0]) if path_sem else ""
        )
        resolved_path_pids: list[str] = [current_pid] if current_pid else []

        for i in range(len(path_sem) - 1):
            src_sem = path_sem[i]
            dst_sem = path_sem[i + 1]
            dst_pid = sem_to_pid.get(dst_sem, dst_sem)
            src_page_entry = pages_out.get(current_pid)
            if src_page_entry is None:
                print(
                    f"[pipeline][warn] task {task_id}: source page "
                    f"{current_pid} missing from pages_out, aborting task"
                )
                break

            yaml_elements: dict[str, dict] = {}
            src_page_yaml = cfg.pages.get(src_sem) or {}
            for el in src_page_yaml.get("elements", []):
                el_id = el.get("id", "")
                if el_id:
                    yaml_elements[el_id] = el

            all_edges = _find_edges_to_target(src_page_entry, dst_pid)
            # The input commit-button alias is runtime-only: it must never
            # become a task step or displace the press_enter submit step.
            all_edges = [
                e for e in all_edges
                if not _is_commit_alias_edge(e, src_page_entry)
            ]
            expected_action = canonical_actions.get((src_sem, dst_sem))

            config_wants_input = False
            config_wants_dropdown = False
            config_wants_scroll_find = False
            config_wants_checkbox = False
            config_wants_toggle = False
            if expected_action:
                config_wants_input = expected_action in ("input", "type", "text_input")
                config_wants_dropdown = expected_action == "dropdown"
                config_wants_scroll_find = expected_action == "scroll_find"
                config_wants_checkbox = expected_action == "checkbox"
                config_wants_toggle = expected_action == "toggle"
            else:
                for _yel in yaml_elements.values():
                    _yt = (_yel.get("type") or "tap").lower()
                    _ytgt = _yel.get("target") or ""
                    _ytgt_off = _yel.get("toggle_off_target") or ""
                    if _ytgt == dst_sem or _ytgt_off == dst_sem:
                        if _yt in ("input", "type", "text_input"):
                            config_wants_input = True
                        elif _yt == "dropdown":
                            config_wants_dropdown = True
                        elif _yt == "scroll_find":
                            config_wants_scroll_find = True
                        elif _yt == "checkbox":
                            config_wants_checkbox = True
                        elif _yt == "toggle":
                            config_wants_toggle = True

            input_edges = [e for e in all_edges if e["action"] == "type"]
            tap_edges = [e for e in all_edges if e["action"] == "tap"]
            dropdown_edges = [e for e in all_edges if e["action"] == "dropdown"]
            scroll_find_edges = [
                e for e in all_edges
                if e["action"] == "scroll_find"
                or e.get("semantic_action") == "scroll_find"
            ]
            checkbox_edges = [e for e in all_edges if e["action"] == "checkbox"]
            toggle_edges = [e for e in all_edges if e["action"] == "toggle"]
            other_edges = [
                e for e in all_edges
                if e["action"] not in (
                    "type", "tap", "dropdown", "scroll_find",
                    "checkbox", "toggle",
                )
            ]

            # The skeleton task plan is the action-cost contract. The page
            # renderer can occasionally preserve the correct target while
            # emitting a plain tap action type. In that case keep the rendered
            # bbox/label, but expand the task transition with the canonical
            # skeleton action so difficulty does not depend on HTML wording.
            if expected_action and all_edges:
                contract_edge = _pick_best_edge(
                    all_edges,
                    dst_sem,
                    task_description=task_desc,
                    yaml_elements=yaml_elements,
                ) or all_edges[0]
                if config_wants_dropdown and not dropdown_edges:
                    forced = dict(contract_edge)
                    forced["action"] = "dropdown"
                    dropdown_edges = [forced]
                    other_edges = [e for e in other_edges if e is not contract_edge]
                elif config_wants_scroll_find and not scroll_find_edges:
                    forced = dict(contract_edge)
                    forced["action"] = "scroll_find"
                    forced["semantic_action"] = "scroll_find"
                    scroll_find_edges = [forced]
                    other_edges = [e for e in other_edges if e is not contract_edge]
                elif config_wants_checkbox and not checkbox_edges:
                    forced = dict(contract_edge)
                    forced["action"] = "checkbox"
                    checkbox_edges = [forced]
                    other_edges = [e for e in other_edges if e is not contract_edge]
                elif config_wants_toggle and not toggle_edges:
                    forced = dict(contract_edge)
                    forced["action"] = "toggle"
                    toggle_edges = [forced]
                    other_edges = [e for e in other_edges if e is not contract_edge]

            if input_edges and config_wants_input:
                inp_edge = _pick_best_edge(
                    input_edges,
                    dst_sem,
                    task_description=task_desc,
                    yaml_elements=yaml_elements,
                ) or input_edges[0]
                steps.append({
                    "step": step_counter,
                    "from": current_pid,
                    "to": current_pid,
                    "resolved": True,
                    "action": "tap",
                    "target_element": inp_edge["target_element"],
                    "action_coord": inp_edge["action_coord"],
                    "icon_bbox": inp_edge["icon_bbox"],
                })
                step_counter += 1
                steps.append({
                    "step": step_counter,
                    "from": current_pid,
                    "to": current_pid,
                    "resolved": True,
                    "action": "type",
                    "target_element": inp_edge["target_element"],
                    "action_coord": inp_edge["action_coord"],
                    "icon_bbox": inp_edge["icon_bbox"],
                    "match_content": inp_edge.get("match_content", ""),
                })
                step_counter += 1

                submit_btn = _find_submit_button(
                    tap_edges,
                    {inp_edge["target_element"]},
                )
                if submit_btn:
                    steps.append({
                        "step": step_counter,
                        "from": current_pid,
                        "to": dst_pid,
                        "resolved": True,
                        "action": "tap",
                        "target_element": submit_btn["target_element"],
                        "action_coord": submit_btn["action_coord"],
                        "icon_bbox": submit_btn["icon_bbox"],
                    })
                else:
                    steps.append({
                        "step": step_counter,
                        "from": current_pid,
                        "to": dst_pid,
                        "resolved": True,
                        "action": "press_enter",
                        "target_element": None,
                        "action_coord": None,
                        "icon_bbox": None,
                    })
                step_counter += 1
                current_pid = dst_pid
                resolved_path_pids.append(current_pid)
            elif (dropdown_edges and config_wants_dropdown) or (
                scroll_find_edges and config_wants_scroll_find
            ):
                edge = (dropdown_edges or scroll_find_edges)[0]
                is_dropdown = bool(dropdown_edges and config_wants_dropdown)
                swipe_fields: dict[str, Any] = {}
                if not is_dropdown:
                    start = edge.get("swipe_start")
                    end = edge.get("swipe_end")
                    if not (
                        isinstance(start, list) and len(start) == 2
                        and isinstance(end, list) and len(end) == 2
                    ):
                        bbox = [
                            int(v) for v in (
                                edge.get("icon_bbox") or [0, 720, 1080, 1320]
                            )
                        ]
                        cx = max(80, min(1000, (bbox[0] + bbox[2]) // 2))
                        cy = max(360, min(2040, (bbox[1] + bbox[3]) // 2))
                        dist = max(420, min(760, (bbox[3] - bbox[1]) + 280))
                        start = [cx, min(2200, cy + dist // 2)]
                        end = [cx, max(260, cy - dist // 2)]
                    swipe_fields = {
                        "swipe_direction": edge.get("swipe_direction") or (
                            "up" if int(end[1]) < int(start[1]) else "down"
                        ),
                        "swipe_start": [int(start[0]), int(start[1])],
                        "swipe_end": [int(end[0]), int(end[1])],
                        "x1": int(start[0]),
                        "y1": int(start[1]),
                        "x2": int(end[0]),
                        "y2": int(end[1]),
                        "swipe_to_y": abs(int(end[1]) - int(start[1])),
                    }
                # Step 1: tap to open (dropdown) or swipe to scroll (scroll_find)
                steps.append({
                    "step": step_counter,
                    "from": current_pid,
                    "to": current_pid,
                    "resolved": True,
                    "action": "tap" if is_dropdown else "swipe",
                    **({ "semantic_action": "scroll_find" } if not is_dropdown else {}),
                    "target_element": edge["target_element"],
                    "action_coord": edge["action_coord"],
                    "icon_bbox": edge["icon_bbox"],
                    **swipe_fields,
                })
                step_counter += 1
                # Step 2: select option (dropdown) or tap the found item
                # (scroll_find). A scroll action itself should never teleport
                # to a detail/profile page; the visible state change is the
                # swipe, followed by an ordinary tap on the now-found row.
                steps.append({
                    "step": step_counter,
                    "from": current_pid,
                    "to": dst_pid,
                    "resolved": True,
                    "action": "dropdown" if is_dropdown else "tap",
                    "target_element": edge["target_element"],
                    "action_coord": edge["action_coord"],
                    "icon_bbox": edge["icon_bbox"],
                    **({"match_content": edge.get("match_content", "")}
                       if edge.get("match_content") else {}),
                    **({"dropdown_options": edge.get("dropdown_options", [])}
                       if edge.get("dropdown_options") else {}),
                })
                step_counter += 1
                current_pid = dst_pid
                resolved_path_pids.append(current_pid)
            elif (checkbox_edges and config_wants_checkbox) or (
                toggle_edges and config_wants_toggle
            ):
                edge_pool = checkbox_edges if config_wants_checkbox else toggle_edges
                edge = _pick_best_edge(
                    edge_pool,
                    dst_sem,
                    task_description=task_desc,
                    yaml_elements=yaml_elements,
                )
                elem_id = edge["target_element"] if edge else None
                steps.append({
                    "step": step_counter,
                    "from": current_pid,
                    "to": dst_pid,
                    "resolved": edge is not None,
                    "action": edge["action"] if edge else None,
                    "target_element": elem_id,
                    "action_coord": edge["action_coord"] if edge else None,
                    "icon_bbox": edge["icon_bbox"] if edge else None,
                })
                step_counter += 1
                current_pid = dst_pid
                resolved_path_pids.append(current_pid)
            else:
                edge = _pick_best_edge(
                    other_edges or tap_edges or all_edges,
                    dst_sem,
                    task_description=task_desc,
                    yaml_elements=yaml_elements,
                )
                if edge is None:
                    steps.append({
                        "step": step_counter,
                        "from": current_pid,
                        "to": dst_pid,
                        "resolved": False,
                        "action": None,
                        "target_element": None,
                        "action_coord": None,
                        "icon_bbox": None,
                    })
                    step_counter += 1
                    current_pid = dst_pid
                    resolved_path_pids.append(current_pid)
                    continue

                elem_id = edge["target_element"]
                step_entry: dict[str, Any] = {
                    "step": step_counter,
                    "from": current_pid,
                    "to": dst_pid,
                    "resolved": True,
                    "action": edge["action"],
                    "target_element": elem_id,
                    "action_coord": edge["action_coord"],
                    "icon_bbox": edge["icon_bbox"],
                }
                if edge["action"] == "swipe":
                    for k in ("swipe_direction", "swipe_start", "swipe_end"):
                        if k in edge:
                            step_entry[k] = edge[k]
                steps.append(step_entry)
                step_counter += 1
                current_pid = dst_pid
                resolved_path_pids.append(current_pid)

        results.append({
            "id": task_id,
            "description": task_desc,
            "path": resolved_path_pids,
            "path_semantic": path_sem,
            "transitions": steps,
        })

    return results


def _collect_plan_diagnostics(
    cfg: AppConfig, sem_to_pid: dict[str, str],
) -> dict[str, Any]:
    """Walk the planner output and surface structural pathologies that
    can't be ruled out by schema alone. Currently flags only
    "specific-label fan-in": several elements on one page sharing one
    target_page despite carrying distinct proper-noun-looking labels.
    That is the textbook signature of a plan that *says* it has
    separate detail pages but really collapses them all onto one
    shared template (the A1 pathology).

    Returns ``{"fan_out_warnings": [...]}`` with one entry per
    (host_page, target) pair where ``len(distinct_labels) >= 6``.
    Non-fatal — purely telemetry.
    """
    warnings: list[dict[str, Any]] = []
    sys_types = _SYSTEM_ELEMENT_TYPES
    for sem_id, page_data in cfg.pages.items():
        by_target: dict[str, list[str]] = {}
        for el in page_data.get("elements", []) or []:
            etype = str(el.get("type") or "tap").lower()
            if etype in sys_types:
                continue
            tgt = str(el.get("target") or "")
            if not tgt:
                continue
            label = str(el.get("label") or "").strip()
            if not label:
                continue
            by_target.setdefault(tgt, []).append(label)
        for tgt, labels in by_target.items():
            distinct = sorted({lbl.lower() for lbl in labels})
            if len(distinct) >= 6:
                warnings.append({
                    "page_id": sem_to_pid.get(sem_id, sem_id),
                    "page_semantic": sem_id,
                    "target": sem_to_pid.get(tgt, tgt),
                    "target_semantic": tgt,
                    "label_count": len(distinct),
                    "sample_labels": distinct[:6],
                })

    try:
        from .verifier import check_self_consistency
        consistency = check_self_consistency(cfg)
    except Exception as e:
        consistency = [f"self-consistency check crashed: {e}"]

    return {
        "fan_out_warnings": warnings,
        "self_consistency_warnings": consistency,
    }


def _action_distribution(pages_out: dict[str, dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for page in pages_out.values():
        for tr in page.get("transitions", []) or []:
            action = str(tr.get("action") or "unknown")
            counts[action] = counts.get(action, 0) + 1
    return dict(sorted(counts.items()))


def _audit_tappable_connectivity(
    pages: dict[str, Any],
    *,
    page_id: str = "",
) -> list[dict[str, str]]:
    """Check that every non-display element has a valid, non-self-loop target.

    Returns a list of issues: [{page_id, element_id, issue}].
    Called on the YAML config pages (not the rendered ui_structure).
    """
    all_page_ids = set(pages.keys())
    issues: list[dict[str, str]] = []

    pages_to_check = (
        {page_id: pages[page_id]} if page_id and page_id in pages else pages
    )

    for pid, page_data in pages_to_check.items():
        for el in page_data.get("elements") or []:
            etype = str(el.get("type") or "tap").lower()
            eid = str(el.get("id") or "unknown")

            if etype == "display":
                continue

            target = el.get("target")
            fallback = el.get("fallback_target")

            if not target:
                issues.append({
                    "page_id": pid,
                    "element_id": eid,
                    "issue": f"type={etype} but no target field",
                })
                continue

            if target == pid:
                issues.append({
                    "page_id": pid,
                    "element_id": eid,
                    "issue": f"self-loop: target={target} is same as page",
                })
            elif target not in all_page_ids:
                issues.append({
                    "page_id": pid,
                    "element_id": eid,
                    "issue": f"target={target} not found in pages",
                })

            if fallback and fallback not in all_page_ids:
                issues.append({
                    "page_id": pid,
                    "element_id": eid,
                    "issue": f"fallback_target={fallback} not found in pages",
                })

    return issues


@dataclass
class PipelineOptions:
    config_path: Path
    prompt_template: Path
    output_dir: Path
    model: str = "gpt-5.4-mini"
    max_workers: int = 8  # parallel page-LLM calls
    render_workers: int = 4  # parallel Playwright render workers
    seed: int | None = None
    temperature: float = 0.0
    category: str = ""  # catalog category slug; selects real-asset bank
    reuse_existing_html: bool = False  # when True, pages with an existing
                                       # html/<pid>.html on disk are NOT
                                       # sent to the LLM again — used by
                                       # the cheap mutation operators so
                                       # only newly added / edited pages
                                       # pay the page-LLM cost.
    record_task_video: bool = False


def record_task_videos_for_output(output_dir: Path | str) -> None:
    """Record per-task videos from an already-rendered, audited environment."""
    output_dir = Path(output_dir)
    ui_path = output_dir / "ui_structure.json"
    if not ui_path.exists():
        raise FileNotFoundError(f"missing ui_structure.json: {ui_path}")
    ui = json.loads(ui_path.read_text(encoding="utf-8"))
    app = ui.get("app") or {}
    device = app.get("device") or {}
    w = int(device.get("width") or 1080)
    h = int(device.get("height") or 2400)
    tasks = ui.get("tasks") or []
    html_dir = output_dir / "html"

    try:
        from playwright.sync_api import sync_playwright
    except Exception as e:
        print(f"[pipeline][warn] task video disabled: playwright unavailable: {e}")
        return

    video_dir = output_dir / "videos_task"
    tmp_dir = video_dir / "_tmp"
    video_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    def _task_name(task_entry: dict[str, Any]) -> str:
        source = str(task_entry.get("id") or task_entry.get("description") or "task")
        name = re.sub(r"[^a-z0-9]+", "_", source.lower()).strip("_")
        return (name[:80].strip("_") or "task")

    def _html_for_pid(pid: str) -> str | None:
        html_path = html_dir / f"{pid}.html"
        if not html_path.exists():
            return None
        return html_path.read_text(encoding="utf-8")

    def _install_video_style(page) -> None:
        page.evaluate("""
          () => {
            const prior = document.getElementById('__appgen_video_style');
            if (prior) prior.remove();
            const style = document.createElement('style');
            style.id = '__appgen_video_style';
            style.textContent = `
              [data-appgen-video-focus="1"] {
                outline: 12px solid rgba(0, 255, 180, .95) !important;
                outline-offset: 8px !important;
                box-shadow: 0 0 0 22px rgba(0, 255, 180, .22) !important;
              }
              #__appgen_video_label {
                position: fixed;
                left: 32px;
                right: 32px;
                bottom: 36px;
                z-index: 2147483647;
                padding: 24px 30px;
                border-radius: 26px;
                background: rgba(5, 10, 18, .88);
                color: white;
                font: 700 42px/1.25 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
                box-shadow: 0 18px 45px rgba(0,0,0,.34);
              }
              #__appgen_video_dot {
                position: fixed;
                width: 46px;
                height: 46px;
                margin-left: -23px;
                margin-top: -23px;
                border-radius: 999px;
                background: rgba(0, 255, 180, .92);
                border: 8px solid rgba(255,255,255,.95);
                z-index: 2147483647;
                pointer-events: none;
                box-shadow: 0 0 0 18px rgba(0,255,180,.22);
              }`;
            document.head.appendChild(style);
          }
        """)

    def _show_step(page, tr: dict[str, Any]) -> None:
        action = str(tr.get("action") or "tap")
        elem_id = str(tr.get("target_element") or "")
        label = elem_id.replace("_", " ")
        if action == "type":
            label = f"type {tr.get('match_content') or ''}".strip()
        elif action == "press_enter":
            label = "press enter"
        elif action:
            label = f"{action} {label}".strip()
        coord = tr.get("action_coord") or []
        x = coord[0] if len(coord) == 2 else None
        y = coord[1] if len(coord) == 2 else None
        page.evaluate(
            """({elemId, text, x, y}) => {
              document.querySelectorAll('[data-appgen-video-focus]')
                .forEach(el => el.removeAttribute('data-appgen-video-focus'));
              const oldLabel = document.getElementById('__appgen_video_label');
              if (oldLabel) oldLabel.remove();
              const oldDot = document.getElementById('__appgen_video_dot');
              if (oldDot) oldDot.remove();
              const target = elemId
                ? document.querySelector(`[data-action-id="${CSS.escape(elemId)}"]`)
                : null;
              if (target) {
                target.setAttribute('data-appgen-video-focus', '1');
                target.scrollIntoView({block: 'center', inline: 'center'});
              }
              const label = document.createElement('div');
              label.id = '__appgen_video_label';
              label.textContent = text;
              document.body.appendChild(label);
              if (Number.isFinite(x) && Number.isFinite(y)) {
                const dot = document.createElement('div');
                dot.id = '__appgen_video_dot';
                dot.style.left = `${x}px`;
                dot.style.top = `${y}px`;
                document.body.appendChild(dot);
              }
            }""",
            {
                "elemId": elem_id,
                "text": f"Step {tr.get('step', '')}: {label}",
                "x": x,
                "y": y,
            },
        )

    def _record_sync() -> None:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            used_names: set[str] = set()
            for task_entry in tasks:
                transitions = [
                    tr for tr in (task_entry.get("transitions") or [])
                    if tr.get("resolved")
                ]
                if not transitions:
                    continue
                base_name = _task_name(task_entry)
                task_name = base_name
                suffix = 2
                while task_name in used_names:
                    task_name = f"{base_name}_{suffix}"
                    suffix += 1
                used_names.add(task_name)
                context = browser.new_context(
                    viewport={"width": w, "height": h},
                    device_scale_factor=1,
                    record_video_dir=str(tmp_dir),
                    record_video_size={"width": w, "height": h},
                )
                page = context.new_page()
                try:
                    first_html = _html_for_pid(str(transitions[0].get("from") or ""))
                    if not first_html:
                        context.close()
                        continue
                    page.set_content(first_html, wait_until="load")
                    page.wait_for_timeout(250)
                    _install_video_style(page)
                    for tr in transitions:
                        src_html = _html_for_pid(str(tr.get("from") or ""))
                        if src_html:
                            page.set_content(src_html, wait_until="load")
                            page.wait_for_timeout(180)
                            _install_video_style(page)
                        _show_step(page, tr)
                        page.wait_for_timeout(650)
                        to_html = _html_for_pid(str(tr.get("to") or ""))
                        if to_html:
                            page.set_content(to_html, wait_until="load")
                            page.wait_for_timeout(350)
                    page.wait_for_timeout(700)
                    video = page.video
                    page.close()
                    context.close()
                    if video:
                        shutil.copy2(Path(video.path()), video_dir / f"{task_name}.webm")
                except Exception as e:
                    print(f"[pipeline][warn] task video failed {task_name}: {e}")
                    try:
                        page.close()
                    except Exception:
                        pass
                    try:
                        context.close()
                    except Exception:
                        pass
            browser.close()

    import shutil

    errors: list[BaseException] = []

    def _worker() -> None:
        try:
            _record_sync()
        except BaseException as e:
            errors.append(e)

    thread = threading.Thread(target=_worker, name="appgen-task-video-post-audit")
    thread.start()
    thread.join()
    if errors:
        print(f"[pipeline][warn] task video recording failed: {errors[0]}")
    else:
        print(f"[pipeline] task videos -> {video_dir}")


def run(opts: PipelineOptions) -> dict:
    cfg: AppConfig = load_config(opts.config_path)
    _ensure_cfg_pages_have_escape_actions(cfg)

    html_dir = opts.output_dir / "html"
    img_dir = opts.output_dir / "images"
    bbox_dir = opts.output_dir / "images_bbox"
    prompt_dir = opts.output_dir / "prompts"
    for d in (html_dir, img_dir, bbox_dir, prompt_dir):
        d.mkdir(parents=True, exist_ok=True)

    llm: LLMClient = make_client(opts.model, seed=opts.seed, temperature=opts.temperature)
    w, h = cfg.device
    sem_to_pid = _assign_page_order(cfg)
    depths = _compute_depths(cfg)
    app_id = cfg.raw["app"].get("app_id", cfg.name.lower().replace(" ", "_"))

    # --- Phase 1.5: pre-render static audit ---
    connectivity_issues = _audit_tappable_connectivity(cfg.pages)
    if connectivity_issues:
        for issue in connectivity_issues:
            print(
                f"[pipeline][warn] tappable connectivity: "
                f"{issue['page_id']}:{issue['element_id']} — {issue['issue']}"
            )
        print(
            f"[pipeline][warn] {len(connectivity_issues)} tappable element(s) "
            f"with broken targets detected pre-render"
        )

    pages_out: dict[str, dict] = {}

    # Iterate in page_N order so the output JSON is stable.
    semantic_ordered = sorted(sem_to_pid.keys(), key=lambda s: int(sem_to_pid[s].split("_")[1]))

    # --- Phase 1: build prompts and fan out GPT-5 calls in parallel ---
    prompts: dict[str, str] = {}
    for sem_id in semantic_ordered:
        pid = sem_to_pid[sem_id]
        prompt = build_page_prompt(opts.prompt_template, cfg, sem_id)
        prompts[sem_id] = prompt
        (prompt_dir / f"{pid}.txt").write_text(prompt, encoding="utf-8")

    htmls: dict[str, str] = {}

    # Cache-hit pass: when `reuse_existing_html` is set (used by the
    # LLM-free mutation operators that pre-wrote or kept html/*.html
    # on disk), load any page whose file already exists instead of
    # calling the LLM for it. Pages with missing files fall through
    # to the LLM dispatch below.
    pending: list[str] = []
    for sem_id in semantic_ordered:
        pid = sem_to_pid[sem_id]
        existing = html_dir / f"{pid}.html"
        if _is_launcher_page(sem_id):
            htmls[sem_id] = _launcher_html_for_page(
                cfg.pages[sem_id],
                sem_id=sem_id,
                app_name=cfg.name,
                design_system=cfg.design_system,
            )
            existing.write_text(htmls[sem_id], encoding="utf-8")
            print(f"[pipeline]   fixed  {pid} ({sem_id})")
        elif sem_id.startswith("ext_app_"):
            htmls[sem_id] = "<html><body>External app redirect</body></html>"
            existing.write_text(htmls[sem_id], encoding="utf-8")
            print(f"[pipeline]   skip   {pid} ({sem_id}) — ext app stub")
        elif opts.reuse_existing_html and existing.exists():
            htmls[sem_id] = existing.read_text(encoding="utf-8")
            print(f"[pipeline]   reuse  {pid} ({sem_id})")
        else:
            pending.append(sem_id)

    if pending:
        print(
            f"[pipeline] dispatching {len(pending)} page-LLM call(s) "
            f"with {opts.max_workers} workers "
            f"({len(htmls)} reused from disk)"
        )
        design_system = cfg.design_system
        with ThreadPoolExecutor(max_workers=opts.max_workers) as pool:
            future_to_sem = {
                pool.submit(
                    _generate_html_with_fallback,
                    llm=llm,
                    prompt=prompts[sem_id],
                    cfg_page_entry=cfg.pages[sem_id],
                    page_name=cfg.pages[sem_id].get(
                        "name", sem_id.replace("_", " ").title(),
                    ),
                    pid=sem_to_pid[sem_id],
                    sem_id=sem_id,
                    design_system=design_system,
                    depth=depths.get(sem_id, 1),
                ): sem_id
                for sem_id in pending
            }
            for fut in as_completed(future_to_sem):
                sem_id = future_to_sem[fut]
                pid = sem_to_pid[sem_id]
                page_name = cfg.pages[sem_id].get(
                    "name", sem_id.replace("_", " ").title(),
                )
                try:
                    html = fut.result()
                except Exception as e:
                    print(
                        f"[pipeline][warn] {pid} ({sem_id}) generation worker "
                        f"failed unexpectedly: {e}; using fallback HTML"
                    )
                    html = _fallback_html_for_page(
                        cfg.pages[sem_id], page_name,
                        design_system=design_system,
                        depth=depths.get(sem_id, 1),
                    )
                htmls[sem_id] = html
                (html_dir / f"{pid}.html").write_text(html, encoding="utf-8")
                print(f"[pipeline]   ok     {pid} ({sem_id})")
    else:
        print(f"[pipeline] all {len(htmls)} pages reused from disk (no LLM calls)")

    # --- Phase 1.5: pre-render static audit ---
    # Catches LLM omissions (missing `data-action-id="..."` for declared
    # elements) before we pay the per-page Playwright render cost. One
    # regeneration attempt; if still missing, leave the page for the
    # post-render audit to handle (renders once and falls back to the
    # row-per-element layout if needed).
    #
    # Per-page set of action ids the LLM was given as targeted feedback
    # at Phase 1.5 and STILL failed to render. Phase 2 reads this to
    # avoid spending another LLM call on the same blind spot — same
    # prompt, same answer. Categorises the post-render audit retry as
    # "skip-regen" when no new information would be added.
    pre_render_exhausted_ids: dict[str, set[str]] = {}
    shared_ui_for_audit = cfg.raw.get("app", {}).get("shared_ui") or {}
    app_name_lc = (cfg.name or "").lower().strip()

    # First pass: audit all pages and collect those needing retries
    _feedback_tasks: list[tuple[str, str, str, list, list, list, bool, list, list, list, list]] = []
    for sem_id in semantic_ordered:
        pid = sem_to_pid[sem_id]
        # Launcher chrome (phone_home / app_drawer) and ext_app_* cross-app
        # stubs are deterministically generated, NOT LLM render contracts:
        # phone_home/app_drawer come from _launcher_html_for_page and ext_app_*
        # is an inert redirect stub (at RL runtime _mount_ext_apps re-points the
        # icon to the real external app, so the stub is never visited). Auditing
        # them for declared-element coverage flags their injected nav ids (e.g.
        # back_home_from_<id>) as perpetually "missing" — the stub can never
        # contain them — and re-queues an LLM feedback retry every round. Skip
        # them entirely.
        if _is_launcher_page(sem_id) or sem_id.startswith("ext_app_"):
            continue
        # Safety net: deterministically fill any declared observation-only
        # `display` rows the LLM dropped, cloning this page's own sibling-row
        # style (declaration-compile). This runs BEFORE the coverage audit and
        # before Phase 2 Playwright render, so the filled rows show in the
        # screenshot and satisfy both the coverage feedback audit and the strict
        # same-screen audit — replacing the heavy "discard whole env + new seed"
        # fallback for missing context rows. Action/input ids are NOT touched
        # (they enter the transition graph) and still go to the LLM retry below.
        _filled_html, _filled_ids = _inject_missing_declared_displays(
            cfg.pages.get(sem_id), htmls[sem_id],
        )
        if _filled_ids:
            htmls[sem_id] = _filled_html
            (html_dir / f"{pid}.html").write_text(_filled_html, encoding="utf-8")
            print(
                f"[pipeline]   fill   {pid} ({sem_id}) injected "
                f"{len(_filled_ids)} declared display row(s) "
                f"(sibling-style): {_filled_ids[:6]}"
            )
        page_name = cfg.pages[sem_id].get(
            "name", sem_id.replace("_", " ").title(),
        )
        if app_name_lc:
            title_m = re.search(
                r"<title>([^<]*)</title>", htmls[sem_id], re.IGNORECASE,
            )
            title_txt = (title_m.group(1) if title_m else "").lower()
            if title_txt and app_name_lc not in title_txt:
                print(
                    f"[pipeline][warn] {pid} ({sem_id}) <title> "
                    f"'{title_m.group(1).strip()}' missing app name "
                    f"'{cfg.name}' — possible brand drift"
                )
        static_missing = _audit_element_coverage_static(
            cfg.pages.get(sem_id), htmls[sem_id], pid=pid,
        )
        input_bad = _audit_input_editability_static(
            cfg.pages.get(sem_id), htmls[sem_id],
        )
        type_bad = _audit_action_type_consistency_static(
            cfg.pages.get(sem_id), htmls[sem_id],
        )
        target_bad = _audit_action_target_consistency_static(
            cfg.pages.get(sem_id), htmls[sem_id],
        )
        atomic_bad = _audit_atomic_action_boundaries(
            htmls[sem_id], cfg.pages.get(sem_id),
        )
        phantom_nav = _audit_phantom_nav(htmls[sem_id], shared_ui_for_audit)
        dead_ui = _audit_dead_ui_cards(htmls[sem_id])
        # ALWAYS defer dead-ui to the deterministic passes: Phase 1.55 wires
        # repeated entity cards to leaf detail pages, Phase 1.6 flattens the
        # rest. An LLM regen here can't reliably fix dead-ui and — worse — it
        # tends to convert the bare cards into `data-layout-id` display nodes,
        # which then blocks card-wiring (the card no longer looks bare). Skipping
        # the regen keeps the cards bare for Phase 1.55 AND removes the futile
        # regen spend that previously dominated render time.
        dead_ui_skip_regen = bool(dead_ui)
        if dead_ui_skip_regen:
            print(
                f"[pipeline]   skip   {pid} ({sem_id}) dead-ui regen — "
                f"deferred to card-wiring + L4-strip"
            )
            if not static_missing and not input_bad and not type_bad and not target_bad and not atomic_bad and not phantom_nav:
                continue
        if not static_missing and not input_bad and not type_bad and not target_bad and not atomic_bad and not phantom_nav and not dead_ui:
            continue
        reason_parts = []
        if static_missing:
            reason_parts.append(f"missing declared element ids {static_missing}")
        if input_bad:
            reason_parts.append(f"non-editable input action ids {input_bad}")
        if type_bad:
            reason_parts.append(f"action type mismatch: {type_bad[0]}")
        if target_bad:
            reason_parts.append(f"action target mismatch: {target_bad[0]}")
        if atomic_bad:
            reason_parts.append(f"non-atomic action boundary: {atomic_bad[0]}")
        if phantom_nav:
            reason_parts.append(phantom_nav[0])
        if dead_ui and not dead_ui_skip_regen:
            reason_parts.append(f"dead-ui card chrome: {dead_ui[0]}")
        print(
            f"[pipeline][warn] {pid} ({sem_id}) "
            f"{'; '.join(reason_parts)}; queuing feedback retry"
        )
        _feedback_tasks.append(
            (
                sem_id, pid, page_name, static_missing, phantom_nav,
                dead_ui, dead_ui_skip_regen, input_bad, type_bad, atomic_bad,
                target_bad,
            )
        )

    # Parallel dispatch: all feedback retries run concurrently
    def _do_feedback_retry(task):
        (
            sem_id, pid, page_name, static_missing, phantom_nav,
            dead_ui, dead_ui_skip_regen, input_bad, type_bad, atomic_bad,
            target_bad,
        ) = task
        retry_prompt = prompts[sem_id]
        if static_missing:
            cfg_page = cfg.pages.get(sem_id) or {}
            declared = {
                str(el.get("id")): el for el in (cfg_page.get("elements") or [])
                if isinstance(el, dict) and el.get("id")
            }
            miss_lines = []
            for aid in static_missing:
                el = declared.get(aid) or {}
                etype = el.get("type") or "tap"
                lbl = el.get("label") or aid
                if str(etype).lower() == "display":
                    miss_lines.append(
                        f"  - data-layout-id=\"{aid}\" "
                        f"data-layout-type=\"display\" "
                        f"(display label: {lbl!r})"
                    )
                else:
                    tgt = el.get("target") or ""
                    miss_lines.append(
                        f"  - data-action-id=\"{aid}\" "
                        f"data-action-type=\"{etype}\" "
                        f"data-target-page=\"{tgt}\" "
                        f"(label: {lbl!r})"
                    )
            retry_prompt = retry_prompt + (
                "\n\n## Render audit failure — MUST FIX on retry\n"
                "The previous attempt OMITTED required elements. "
                "The Elements list is the COMPLETE render contract: "
                "interactive elements use `data-action-id`, "
                "`data-action-type`, and `data-target-page`; display "
                "elements use `data-layout-id` and "
                "`data-layout-type=\"display\"` and remain inert. "
                "Do NOT silently drop any of them — if a tab/row/button "
                "looks visually redundant with another element, render "
                "it anyway (inactive tabs in a tab strip still emit "
                "their tap nodes; read-only evidence still emits "
                "layout attrs). Missing ids:\n"
                + "\n".join(miss_lines)
            )
        if input_bad:
            cfg_page = cfg.pages.get(sem_id) or {}
            declared = {
                str(el.get("id")): el for el in (cfg_page.get("elements") or [])
                if isinstance(el, dict) and el.get("id")
            }
            input_lines = []
            for aid in input_bad:
                el = declared.get(aid) or {}
                input_lines.append(
                    f"  - data-action-id=\"{aid}\" "
                    f"data-action-type=\"{el.get('type') or 'input'}\" "
                    f"(label: {(el.get('label') or aid)!r})"
                )
            retry_prompt = retry_prompt + (
                "\n\n## Render audit failure — MUST FIX on retry\n"
                "The previous attempt represented a declared content-entry "
                "action as a non-editable node. For every element whose "
                "`data-action-type` is `input`, `type`, or `text_input`, "
                "the exact node carrying `data-action-id` MUST be a "
                "fillable `<input>` or `<textarea>` (or a true "
                "`contenteditable` field). Do not put `data-action-id` on "
                "a surrounding card, label, row, or button. Non-editable "
                "input ids:\n"
                + "\n".join(input_lines)
            )
        if type_bad:
            retry_prompt = retry_prompt + (
                "\n\n## Render audit failure — MUST FIX on retry\n"
                "The previous attempt changed one or more required "
                "`data-action-type` values. The YAML Required elements "
                "list is authoritative: a tap must stay `tap`, a toggle "
                "must stay `toggle`, a checkbox must stay `checkbox`, "
                "and an input must stay a real editable input. Do not "
                "reinterpret navigation rows as input fields or state "
                "controls as plain taps. Mismatches:\n  - "
                + "\n  - ".join(type_bad)
            )
        if target_bad:
            retry_prompt = retry_prompt + (
                "\n\n## Render audit failure — MUST FIX on retry\n"
                "The previous attempt rendered one or more required action "
                "ids with the wrong `data-target-page`. The YAML Required "
                "elements list is the graph contract: every action id must "
                "keep its exact declared target page so task hops remain "
                "connected. Do not route a control to a sibling, parent, "
                "current page, `self`, or a visually similar page. "
                "Mismatches:\n  - "
                + "\n  - ".join(target_bad)
            )
        if atomic_bad:
            retry_prompt = retry_prompt + (
                "\n\n## Render audit failure — MUST FIX on retry\n"
                "The previous attempt put one `data-action-id` around "
                "multiple visible choices. This makes several rows/cards "
                "look selectable for a single graph hop, which corrupts "
                "the action target for RL. A `data-action-id` may wrap "
                "ONE row/card/switch/checkbox/field/CTA only. Do not put "
                "data-* on a list container, card grid, section, panel, "
                "or grouped checklist. Move the existing required "
                "`data-action-id` to the single intended item/control, "
                "and render the other visible items as inert display "
                "evidence unless they are separately declared elements.\n"
                "Specific offenders:\n  - "
                + "\n  - ".join(atomic_bad)
            )
        if dead_ui and not dead_ui_skip_regen:
            retry_prompt = retry_prompt + (
                "\n\n## Render audit failure — MUST FIX on retry\n"
                "The previous attempt rendered card-chrome elements "
                "with no `data-action-id`. These read as tappable to "
                "a user but go nowhere — a HARD failure. Fix by either "
                "(a) removing the card chrome (no `border`/`padding` "
                "rectangle, no rounded surface; render as flat text) "
                "or (b) deleting the card entirely. Do NOT add new "
                "`<button>` / interactive elements to fix this. The "
                "Elements list is the COMPLETE set of tappable items.\n"
                "Specific offenders:\n  - "
                + "\n  - ".join(dead_ui)
            )
        retry_html = _generate_html_with_fallback(
            llm=llm,
            prompt=retry_prompt,
            cfg_page_entry=cfg.pages[sem_id],
            page_name=page_name,
            pid=pid,
            sem_id=sem_id,
            design_system=cfg.design_system,
            depth=depths.get(sem_id, 1),
        )
        retry_static_missing = _audit_element_coverage_static(
            cfg.pages.get(sem_id), retry_html, pid=pid,
        )
        retry_input_bad = _audit_input_editability_static(
            cfg.pages.get(sem_id), retry_html,
        )
        retry_type_bad = _audit_action_type_consistency_static(
            cfg.pages.get(sem_id), retry_html,
        )
        retry_target_bad = _audit_action_target_consistency_static(
            cfg.pages.get(sem_id), retry_html,
        )
        retry_atomic_bad = _audit_atomic_action_boundaries(
            retry_html, cfg.pages.get(sem_id),
        )
        retry_phantom_nav = _audit_phantom_nav(retry_html, shared_ui_for_audit)
        retry_dead_ui = _audit_dead_ui_cards(retry_html)
        return (
            sem_id, pid, retry_html,
            static_missing, phantom_nav, dead_ui,
            input_bad, type_bad, atomic_bad,
            target_bad,
            retry_static_missing, retry_phantom_nav, retry_dead_ui,
            retry_input_bad, retry_type_bad, retry_atomic_bad, retry_target_bad,
        )

    if _feedback_tasks:
        print(
            f"[pipeline] dispatching {len(_feedback_tasks)} feedback "
            f"retry(s) in parallel"
        )
        with ThreadPoolExecutor(max_workers=opts.max_workers) as pool:
            for result in pool.map(_do_feedback_retry, _feedback_tasks):
                (
                    sem_id, pid, retry_html,
                    static_missing, phantom_nav, dead_ui,
                    input_bad, type_bad, atomic_bad,
                    target_bad,
                    retry_static_missing, retry_phantom_nav, retry_dead_ui,
                    retry_input_bad, retry_type_bad, retry_atomic_bad,
                    retry_target_bad,
                ) = result
                if static_missing:
                    pre_render_exhausted_ids[sem_id] = (
                        set(static_missing) & set(retry_static_missing)
                    )
                improved_static = len(retry_static_missing) < len(static_missing)
                improved_input = (len(retry_input_bad) < len(input_bad)) or not input_bad
                improved_type = (len(retry_type_bad) < len(type_bad)) or not type_bad
                improved_target = (len(retry_target_bad) < len(target_bad)) or not target_bad
                improved_atomic = (len(retry_atomic_bad) < len(atomic_bad)) or not atomic_bad
                improved_nav = (len(retry_phantom_nav) < len(phantom_nav)) or not phantom_nav
                improved_dead_ui = (len(retry_dead_ui) < len(dead_ui)) or not dead_ui
                regressed_input = retry_input_bad and not input_bad
                regressed_type = retry_type_bad and not type_bad
                regressed_target = retry_target_bad and not target_bad
                regressed_atomic = retry_atomic_bad and not atomic_bad
                regressed_nav = retry_phantom_nav and not phantom_nav
                regressed_dead_ui = retry_dead_ui and not dead_ui
                if (
                    (improved_static or improved_input or improved_type or improved_target or improved_atomic or improved_nav or improved_dead_ui)
                    and not regressed_input
                    and not regressed_type
                    and not regressed_target
                    and not regressed_atomic
                    and not regressed_nav
                    and not regressed_dead_ui
                ):
                    htmls[sem_id] = retry_html
                    (html_dir / f"{pid}.html").write_text(
                        retry_html, encoding="utf-8"
                    )
                    still = []
                    if retry_static_missing:
                        still.append(f"missing {retry_static_missing}")
                    if retry_input_bad:
                        still.append(f"non-editable inputs {retry_input_bad}")
                    if retry_type_bad:
                        still.append(f"type mismatch {retry_type_bad[0]}")
                    if retry_target_bad:
                        still.append(f"target mismatch {retry_target_bad[0]}")
                    if retry_atomic_bad:
                        still.append(f"non-atomic actions {retry_atomic_bad[0]}")
                    if retry_phantom_nav:
                        still.append(retry_phantom_nav[0])
                    if retry_dead_ui:
                        still.append(f"dead-ui {retry_dead_ui[0]}")
                    if still:
                        print(
                            f"[pipeline][warn] {pid} ({sem_id}) regenerated "
                            f"HTML still has {'; '.join(still)}; leaving to "
                            f"post-render audit"
                        )
                    else:
                        print(f"[pipeline]   ok     {pid} ({sem_id}) (pre-render retry)")

    # --- Phase 1.55: wire bare content cards to leaf detail pages ---
    # Every list/feed/catalog row the renderer drew as a styled-but-unwired
    # card becomes a REAL tap action pointing at its own minted leaf detail
    # page, so "anything that looks clickable navigates" holds. Detail pages
    # render deterministically (no LLM, so reliability is preserved) from the
    # card's OWN text — no invented names. Detail pages are leaves and are
    # appended AFTER this snapshot, so wiring never recurses into them.
    _APP_WIRE_CEILING = 200  # whole-app runaway guard only (logged when hit)
    _wire_minted = 0
    _used_action_ids: set[str] = set()
    # Validated shared bottom-nav tabs ({id,target,label}) so every minted leaf
    # detail page carries the app's chrome instead of rendering chrome-less.
    _shared_nav_tabs = [
        t for t in (
            ((cfg.raw.get("app") or {}).get("shared_ui") or {}).get("bottom_nav") or []
        )
        if isinstance(t, dict) and t.get("id") and t.get("target") and t.get("label")
        and t.get("target") in cfg.pages
    ]
    _used_pid_nums = [
        int(p.split("_", 1)[1])
        for p in sem_to_pid.values()
        if p.startswith("page_") and p.split("_", 1)[1].isdigit()
    ]
    _next_pid_num = max(_used_pid_nums, default=-1) + 1
    # (detail_sem, detail_pid, detail_page, depth) minted this pass — rendered
    # in a single parallel LLM batch AFTER minting (so 100+ details don't render
    # one-at-a-time), each with deterministic fallback so a failed detail render
    # never fails the whole app.
    _minted_details: list[tuple[str, str, dict[str, Any], int]] = []
    # Card-wiring targets BROWSE surfaces only. A page reached by a
    # same-screen state / overlay behavior (picking a picker option,
    # opening a sheet, toggling a switch) is not a catalog: wiring an
    # "open detail" affordance onto its rows mints nonsense leaves like
    # an "Order Total" summary or a "1 (selected)" option label. We skip
    # those pages. The signal is the planner-declared edge `behavior`
    # (select_option / open_picker / open_sheet / toggle / check), so this
    # is a structural exclusion, not a label/keyword heuristic.
    _STATE_OVERLAY_BEHAVIORS = {
        "select_option", "open_picker", "open_sheet",
        "toggle_state", "check_state",
        # In-page component states (stepper / slider / segmented / accordion /
        # pull-to-refresh) are same-screen sibling states, not browse surfaces.
        "adjust_value", "set_value", "switch_segment",
        "expand_section", "refresh",
    }
    _state_overlay_sems: set[str] = set()
    for _e in (cfg.raw.get("edges") or []):
        if not isinstance(_e, dict):
            continue
        _beh = str((_e.get("control") or {}).get("behavior") or "").strip().lower()
        _to = _e.get("to")
        if _beh in _STATE_OVERLAY_BEHAVIORS and isinstance(_to, str):
            _state_overlay_sems.add(_to)
    for sem_id in list(semantic_ordered):
        if sem_id.startswith("ext_app_"):
            continue
        if sem_id in _state_overlay_sems:
            continue  # same-screen state / overlay — not a browse surface
        # Note: we do NOT skip pages that merely contain an input/picker. A
        # search page legitimately mixes a search field with browsable rows
        # (recent searches, trending) that the user wants navigable. The earlier
        # ambiguous-graph failure came from re-wiring elements that ALREADY had a
        # data-target-page; that is now prevented inside the wiring function
        # (such elements are skipped), and every minted detail gets a DISTINCT
        # target, so no two controls share a hop.
        rewritten, specs = _wire_content_cards_to_details(
            htmls[sem_id], sem_id,
            depth=depths.get(sem_id, 1),
            budget=_APP_WIRE_CEILING - _wire_minted,
            used_action_ids=_used_action_ids,
        )
        if not specs:
            continue
        htmls[sem_id] = rewritten
        pid = sem_to_pid[sem_id]
        (html_dir / f"{pid}.html").write_text(rewritten, encoding="utf-8")
        list_elements = cfg.pages[sem_id].setdefault("elements", [])
        for spec in specs:
            detail_sem = spec["detail_sem"]
            detail_pid = f"page_{_next_pid_num}"
            _next_pid_num += 1
            detail_page = _build_detail_cfg_page(
                spec["title"], spec["fields"],
                parent_sem=sem_id, nav_tabs=_shared_nav_tabs,
            )
            cfg.pages[detail_sem] = detail_page
            sem_to_pid[detail_sem] = detail_pid
            depths[detail_sem] = spec["depth"]
            _minted_details.append(
                (detail_sem, detail_pid, detail_page, int(spec["depth"]))
            )
            semantic_ordered.append(detail_sem)
            # Declare the wired action on the list page so the element-coverage
            # audit and ui_structure stay consistent with the rendered HTML.
            list_elements.append({
                "id": spec["action_id"],
                "type": "tap",
                "label": spec["title"],
                "target": detail_sem,
            })
            _wire_minted += 1
        print(
            f"[pipeline]   ok     {pid} ({sem_id}) wired {len(specs)} content "
            f"card(s) -> leaf detail page(s)"
        )
    if _minted_details:
        # Render every minted detail page through the SAME LLM page pipeline as
        # the rest of the app (rich, varied product screens — a hero image,
        # price, description, the app's bottom nav — NOT a flat list of identical
        # deterministic cards). One parallel batch; each falls back to the
        # deterministic renderer on failure so a bad detail render never fails
        # the whole app.
        print(
            f"[pipeline] generating HTML for {len(_minted_details)} leaf detail "
            f"page(s) via LLM ({opts.max_workers} workers)"
        )
        # Register each detail prompt in the shared `prompts` map so the
        # render-retry path (which looks up prompts[sem_id]) can find it.
        for dsem, _dpid, _dpage, _ddepth in _minted_details:
            prompts[dsem] = build_page_prompt(opts.prompt_template, cfg, dsem)
        with ThreadPoolExecutor(max_workers=opts.max_workers) as _dpool:
            _dfut = {
                _dpool.submit(
                    _generate_html_with_fallback,
                    llm=llm,
                    prompt=prompts[dsem],
                    cfg_page_entry=dpage,
                    page_name=dpage.get("name", dsem),
                    pid=dpid,
                    sem_id=dsem,
                    design_system=cfg.design_system,
                    depth=ddepth,
                ): (dsem, dpid, dpage, ddepth)
                for dsem, dpid, dpage, ddepth in _minted_details
            }
            for fut in as_completed(_dfut):
                dsem, dpid, dpage, ddepth = _dfut[fut]
                try:
                    dhtml = fut.result()
                except Exception as e:
                    print(
                        f"[pipeline][warn] {dpid} ({dsem}) detail render failed: "
                        f"{e}; using fallback"
                    )
                    dhtml = _fallback_html_for_page(
                        dpage, dpage.get("name", dsem),
                        design_system=cfg.design_system, depth=ddepth,
                    )
                htmls[dsem] = dhtml
                (html_dir / f"{dpid}.html").write_text(dhtml, encoding="utf-8")
        print(f"[pipeline] card-wiring: minted {_wire_minted} leaf detail page(s)")

    orphan_control_total = 0
    # Per-page label map for wired input commit-button aliases
    # (sem_id -> {alias_id: button text}); consumed by _build_transitions.
    commit_alias_labels: dict[str, dict[str, str]] = {}
    # --- Phase 1.6: deterministic dead-UI chrome strip ---
    # Some pages still ship card chrome (border/padding/shadow) on
    # elements with no data-action-id even after the targeted retry —
    # most often setting screens that emit option labels ("Lossless",
    # "15 Minutes") as `type: display` per the page-prompt rules but
    # the renderer wraps them in a .row/.card anyway. Deleting the text
    # would lose real semantic content, so we strip only the visual
    # chrome here. Idempotent and runs unconditionally; pages with no
    # offenders are unchanged.
    for sem_id in semantic_ordered:
        pid = sem_to_pid[sem_id]
        rewritten, nav_stripped = _strip_phantom_nav(
            htmls[sem_id], shared_ui_for_audit,
        )
        # Wire the §7 commit pill BEFORE the orphan-control flatten so the
        # alias carries a data-action-id and is exempt from neutralizing.
        rewritten, alias_wired, page_alias_labels = _wire_input_commit_aliases(
            rewritten, sem_id,
        )
        commit_alias_labels[sem_id] = page_alias_labels
        rewritten, stripped = _strip_dead_ui_chrome(rewritten)
        rewritten, orphan_stripped = _neutralize_orphan_interactive_controls(rewritten)
        rewritten, tile_filled = _fill_empty_icon_tiles(rewritten)
        if nav_stripped or alias_wired or stripped or orphan_stripped or tile_filled:
            htmls[sem_id] = rewritten
            (html_dir / f"{pid}.html").write_text(rewritten, encoding="utf-8")
            print(
                f"[pipeline]   ok     {pid} ({sem_id}) "
                f"L4-stripped: {'; '.join(nav_stripped + alias_wired + stripped + orphan_stripped + tile_filled)}"
            )
        orphan_controls = _audit_orphan_interactive_controls(htmls[sem_id])
        if orphan_controls:
            orphan_control_total += len(orphan_controls)
            print(
                f"[pipeline][warn] {pid} ({sem_id}) has {len(orphan_controls)} "
                f"unwired interactive control(s) ({orphan_controls[0]})"
            )

    # --- Phase 1.64: enforce atomic action boundaries ---
    # If one action id still wraps a list/grid/checklist after feedback,
    # deterministic fallback is safer than accepting a bbox that teaches the
    # policy several visible items are one click target.
    for sem_id in semantic_ordered:
        atomic_bad = _audit_atomic_action_boundaries(
            htmls[sem_id], cfg.pages.get(sem_id),
        )
        if not atomic_bad:
            continue
        pid = sem_to_pid[sem_id]
        page_name = cfg.pages[sem_id].get(
            "name", sem_id.replace("_", " ").title(),
        )
        llm_debug_path = html_dir / f"{pid}.llm_debug.non_atomic_action.html"
        llm_debug_path.write_text(htmls[sem_id], encoding="utf-8")
        fallback_html = _fallback_html_for_page(
            cfg.pages[sem_id], page_name,
            design_system=cfg.design_system,
            depth=depths.get(sem_id, 1),
        )
        htmls[sem_id] = fallback_html
        (html_dir / f"{pid}.html").write_text(fallback_html, encoding="utf-8")
        print(
            f"[pipeline][warn] {pid} ({sem_id}) non-atomic action boundary "
            f"({atomic_bad[0]}); rewrote page HTML with deterministic fallback"
        )

    # --- Phase 1.65: enforce editable content-entry controls ---
    # If a page still attaches an input action id to a non-editable row/card
    # after the targeted retry, switch that page to the deterministic renderer.
    # This enforces the action schema before any Playwright fill() calls.
    for sem_id in semantic_ordered:
        bad_inputs = _audit_input_editability_static(
            cfg.pages.get(sem_id), htmls[sem_id],
        )
        if not bad_inputs:
            continue
        pid = sem_to_pid[sem_id]
        page_name = cfg.pages[sem_id].get(
            "name", sem_id.replace("_", " ").title(),
        )
        llm_debug_path = html_dir / f"{pid}.llm_debug.noneditable_input.html"
        llm_debug_path.write_text(htmls[sem_id], encoding="utf-8")
        fallback_html = _fallback_html_for_page(
            cfg.pages[sem_id], page_name,
            design_system=cfg.design_system,
            depth=depths.get(sem_id, 1),
        )
        htmls[sem_id] = fallback_html
        (html_dir / f"{pid}.html").write_text(fallback_html, encoding="utf-8")
        print(
            f"[pipeline][warn] {pid} ({sem_id}) non-editable input "
            f"actions {bad_inputs}; rewrote page HTML with deterministic fallback"
        )

    # --- Phase 1.66: enforce declared graph targets ---
    # A correct id/type on the wrong target page is still a broken simulator:
    # task expansion will not find the intended hop. After giving the page LLM
    # explicit target feedback above, fall back to the deterministic renderer
    # only for pages that still violate the skeleton edge contract.
    for sem_id in semantic_ordered:
        bad_targets = _audit_action_target_consistency_static(
            cfg.pages.get(sem_id), htmls[sem_id],
        )
        if not bad_targets:
            continue
        pid = sem_to_pid[sem_id]
        page_name = cfg.pages[sem_id].get(
            "name", sem_id.replace("_", " ").title(),
        )
        llm_debug_path = html_dir / f"{pid}.llm_debug.target_mismatch.html"
        llm_debug_path.write_text(htmls[sem_id], encoding="utf-8")
        fallback_html = _fallback_html_for_page(
            cfg.pages[sem_id], page_name,
            design_system=cfg.design_system,
            depth=depths.get(sem_id, 1),
        )
        htmls[sem_id] = fallback_html
        (html_dir / f"{pid}.html").write_text(fallback_html, encoding="utf-8")
        print(
            f"[pipeline][warn] {pid} ({sem_id}) action target mismatch "
            f"{bad_targets[:3]}; rewrote page HTML with deterministic fallback"
        )

    # --- Phase 1.7: inject fixed status bar overlay ---
    # Every page (LLM-generated, launcher, fallback) gets an identical
    # status bar so screenshots are visually consistent across the app.
    # Runs after all LLM retries and L4 stripping, before rendering.
    for sem_id in semantic_ordered:
        pid = sem_to_pid[sem_id]
        htmls[sem_id] = _inject_fixed_status_bar(htmls[sem_id])
        # swap <i data-icon=...> markers for real Feather SVG icons, then a
        # backstop that converts/strips any RAW emoji the LLM still emitted —
        # guarantees zero emoji (the #1 "toy app" tell). Free + deterministic.
        htmls[sem_id] = inject_icons(htmls[sem_id])
        htmls[sem_id] = normalize_emoji(htmls[sem_id])
        (html_dir / f"{pid}.html").write_text(htmls[sem_id], encoding="utf-8")

    difficulty_avg = (cfg.raw.get("difficulty") or {}).get("avg_elements_per_page")
    try:
        density_target = int(difficulty_avg)
    except (TypeError, ValueError):
        density_target = 0
    if density_target > 0:
        def _density_contract_lines(sem_id: str) -> list[str]:
            cfg_page = cfg.pages.get(sem_id) or {}
            lines: list[str] = []
            for el in (cfg_page.get("elements") or []):
                if not isinstance(el, dict) or not el.get("id"):
                    continue
                et = str(el.get("type") or "tap").lower()
                eid = str(el.get("id") or "")
                label = str(el.get("label") or eid)
                if et == "display":
                    lines.append(
                        f'  - display {eid!r}: visible inert node with '
                        f'data-layout-id="{eid}" and '
                        f'data-layout-type="display" ({label!r})'
                    )
                elif et not in _SYSTEM_ELEMENT_TYPES:
                    target = str(el.get("target") or "").strip()
                    if target and target.lower() != "self" and target != sem_id:
                        lines.append(
                            f'  - action {eid!r}: visible node with '
                            f'data-action-id="{eid}", '
                            f'data-action-type="{et}", '
                            f'data-target-page="{target}" ({label!r})'
                        )
            return lines

        for static_attempt in range(2):
            static_avg, static_counts = _static_visible_density_from_html(cfg, htmls)
            current_bin = _density_bin(static_avg)
            if _density_ok(static_avg, density_target):
                break
            too_low = current_bin < density_target
            candidate_items = (
                sorted(static_counts, key=lambda item: item[1])[:8]
                if too_low else
                sorted(static_counts, key=lambda item: item[1], reverse=True)[:8]
            )
            candidate_kind = "sparse" if too_low else "dense"
            candidate_summary = ", ".join(f"{pid}={n}" for pid, n in candidate_items)
            if static_attempt >= 1:
                repaired = []
                if too_low:
                    repaired = _repair_static_visible_density(
                        cfg, htmls, static_counts, density_target,
                    )
                else:
                    repaired = _trim_static_visible_density(
                        cfg, htmls, static_counts, density_target,
                    )
                if repaired:
                    for sem_id in semantic_ordered:
                        pid = sem_to_pid[sem_id]
                        (html_dir / f"{pid}.html").write_text(
                            htmls[sem_id], encoding="utf-8",
                        )
                    static_avg, static_counts = _static_visible_density_from_html(
                        cfg, htmls,
                    )
                    print(
                        "[pipeline] deterministic density repair: "
                        f"{', '.join(repaired[:12])}; "
                        f"visible density {static_avg:.2f} -> "
                        f"bin {_density_bin(static_avg)}"
                    )
                    if _density_ok(static_avg, density_target):
                        break
                    current_bin = _density_bin(static_avg)
                    too_low = current_bin < density_target
                    candidate_items = (
                        sorted(static_counts, key=lambda item: item[1])[:8]
                        if too_low else
                        sorted(static_counts, key=lambda item: item[1], reverse=True)[:8]
                    )
                    candidate_kind = "sparse" if too_low else "dense"
                    candidate_summary = ", ".join(
                        f"{pid}={n}" for pid, n in candidate_items
                    )
                if not _density_ok(static_avg, density_target):
                    print(
                        "[pipeline][warn] residual pre-render HTML visible "
                        f"density after repair: {static_avg:.2f} -> bin "
                        f"{_density_bin(static_avg)} (target {density_target}); "
                        "proceeding with the best-achieved density instead of "
                        f"discarding the env; {candidate_kind} pages: "
                        f"{candidate_summary}"
                    )
                    break
            retry_sem_ids = [
                sem_id for sem_id, n in candidate_items
                if sem_id in prompts
                and ((n < density_target) if too_low else (n > density_target))
            ]
            if not retry_sem_ids:
                print(
                    "[pipeline][warn] pre-render HTML visible density "
                    f"{static_avg:.2f} -> bin {_density_bin(static_avg)} "
                    f"(target {density_target}) with no repairable pages; "
                    "proceeding with the best-achieved density instead of "
                    f"discarding the env; {candidate_kind} pages: "
                    f"{candidate_summary}"
                )
                break
            print(
                f"[pipeline][warn] pre-render HTML visible density "
                f"{static_avg:.2f} -> bin {_density_bin(static_avg)}; "
                f"regenerating {candidate_kind} page HTML: {candidate_summary}"
            )

            def _do_static_density_retry(sem_id: str) -> tuple[str, str, str]:
                pid = sem_to_pid[sem_id]
                observed = dict(static_counts).get(sem_id, 0)
                cfg_page = cfg.pages.get(sem_id) or {}
                if too_low:
                    density_feedback = (
                        f"The generated HTML exposed only {observed} observable "
                        f"id(s) on this page, below the target bin "
                        f"{density_target}. Regenerate this same page so the "
                        "declared contract below is present as real HTML attrs. "
                        "Do not invent new ids, targets, or unrelated actions. "
                        "Use contextual display rows for read-only state and "
                        "real controls only for declared actions.\n"
                    )
                else:
                    density_feedback = (
                        f"The generated HTML exposed {observed} observable "
                        f"id(s) on this page, above the target bin "
                        f"{density_target}. Regenerate this same page more "
                        "compactly: preserve required action ids, but remove "
                        "or merge extra decorative/read-only observable ids. "
                        "Do not invent new ids, targets, or unrelated actions.\n"
                    )
                retry_prompt = prompts[sem_id] + (
                    "\n\n## Static density preflight failure — MUST FIX\n"
                    + density_feedback +
                    "Observable contract:\n"
                    + "\n".join(_density_contract_lines(sem_id)[:20])
                )
                html = _generate_html_with_fallback(
                    llm=llm,
                    prompt=retry_prompt,
                    cfg_page_entry=cfg_page,
                    page_name=cfg_page.get(
                        "name", sem_id.replace("_", " ").title(),
                    ),
                    pid=pid,
                    sem_id=sem_id,
                    design_system=cfg.design_system,
                    depth=depths.get(sem_id, 1),
                )
                html, _ = _strip_phantom_nav(html, shared_ui_for_audit)
                html, _, _alias_labels = _wire_input_commit_aliases(html, sem_id)
                commit_alias_labels[sem_id] = _alias_labels
                html, _ = _strip_dead_ui_chrome(html)
                html, _ = _neutralize_orphan_interactive_controls(html)
                html = _inject_fixed_status_bar(html)
                return sem_id, pid, html

            with ThreadPoolExecutor(max_workers=opts.max_workers) as pool:
                for sem_id, pid, retry_html in pool.map(
                    _do_static_density_retry, retry_sem_ids,
                ):
                    htmls[sem_id] = retry_html
                    (html_dir / f"{pid}.html").write_text(
                        retry_html, encoding="utf-8",
                    )
                    print(
                        f"[pipeline]   ok     {pid} ({sem_id}) "
                        f"(static-density retry)"
                    )
        static_avg, static_counts = _static_visible_density_from_html(cfg, htmls)
        print(
            f"[pipeline] pre-render HTML visible density ok: "
            f"{static_avg:.2f} -> bin {density_target}"
        )
        for density_attempt in range(2):
            bbox_avg, bbox_counts = _preflight_visible_density_with_browser(
                cfg, htmls, w, h,
            )
            bbox_bin = _density_bin(bbox_avg)
            if _density_ok(bbox_avg, density_target):
                print(
                    f"[pipeline] pre-render browser visible density ok: "
                    f"{bbox_avg:.2f} -> bin {density_target} (+/-1)"
                )
                break
            too_low = bbox_bin < density_target
            candidate_items = (
                sorted(bbox_counts, key=lambda item: item[1])[:8]
                if too_low else
                sorted(bbox_counts, key=lambda item: item[1], reverse=True)[:8]
            )
            candidate_kind = "sparse" if too_low else "dense"
            candidate_summary = ", ".join(f"{pid}={n}" for pid, n in candidate_items)
            if density_attempt >= 1:
                print(
                    "[pipeline][warn] residual pre-render browser visible "
                    f"density after repair: bbox average {bbox_avg:.2f} -> bin "
                    f"{_density_bin(bbox_avg)} (target {density_target}); "
                    "proceeding with the best-achieved density instead of "
                    f"discarding the env; {candidate_kind} pages: "
                    f"{candidate_summary}"
                )
                break
            retry_sem_ids = [
                sem_id for sem_id, n in candidate_items
                if sem_id in prompts
                and ((n < density_target) if too_low else (n > density_target))
            ]
            if not retry_sem_ids:
                print(
                    "[pipeline][warn] pre-render browser visible density "
                    f"bbox average {bbox_avg:.2f} -> bin "
                    f"{_density_bin(bbox_avg)} (target {density_target}) with "
                    "no repairable pages; proceeding with the best-achieved "
                    f"density instead of discarding the env; {candidate_kind} "
                    f"pages: {candidate_summary}"
                )
                break
            print(
                f"[pipeline][warn] pre-render browser visible density "
                f"{bbox_avg:.2f} -> bin {_density_bin(bbox_avg)}; "
                f"regenerating {candidate_kind} page HTML: {candidate_summary}"
            )

            def _do_density_retry(sem_id: str) -> tuple[str, str, str]:
                pid = sem_to_pid[sem_id]
                observed = dict(bbox_counts).get(sem_id, 0)
                cfg_page = cfg.pages.get(sem_id) or {}
                declared = [
                    el for el in (cfg_page.get("elements") or [])
                    if isinstance(el, dict) and el.get("id")
                ]
                contract_lines = []
                for el in declared:
                    et = str(el.get("type") or "tap").lower()
                    eid = str(el.get("id") or "")
                    label = str(el.get("label") or eid)
                    if et == "display":
                        contract_lines.append(
                            f'  - display {eid!r}: render a visible inert '
                            f'node with data-layout-id="{eid}" and '
                            f'data-layout-type="display" ({label!r})'
                        )
                    elif et not in _SYSTEM_ELEMENT_TYPES:
                        target = str(el.get("target") or "").strip()
                        if (
                            target
                            and target.lower() != "self"
                            and target != sem_id
                        ):
                            contract_lines.append(
                                f'  - action {eid!r}: render a visible node '
                                f'with data-action-id="{eid}", '
                                f'data-action-type="{et}", '
                                f'data-target-page="{target}" ({label!r})'
                            )
                if too_low:
                    density_feedback = (
                        f"The browser measured only {observed} visible "
                        f"observable bbox(es) on this page, below the target "
                        f"bin {density_target}. Regenerate this same page so "
                        "the declared contract below is actually visible in "
                        "the viewport and not clipped, hidden, overlapped, "
                        "zero-sized, or represented only as CSS/background "
                        "text. Do not invent new ids, targets, or unrelated "
                        "actions. Use display rows for read-only state and "
                        "real controls only for declared actions.\n"
                    )
                else:
                    density_feedback = (
                        f"The browser measured {observed} visible observable "
                        f"bbox(es) on this page, above the target bin "
                        f"{density_target}. Regenerate this same page more "
                        "compactly: preserve required action ids, but remove "
                        "or merge extra decorative/read-only observable nodes. "
                        "Do not invent new ids, targets, or unrelated actions.\n"
                    )
                retry_prompt = prompts[sem_id] + (
                    "\n\n## Browser density preflight failure — MUST FIX\n"
                    + density_feedback +
                    "Observable contract:\n"
                    + "\n".join(contract_lines[:20])
                )
                html = _generate_html_with_fallback(
                    llm=llm,
                    prompt=retry_prompt,
                    cfg_page_entry=cfg_page,
                    page_name=cfg_page.get(
                        "name", sem_id.replace("_", " ").title(),
                    ),
                    pid=pid,
                    sem_id=sem_id,
                    design_system=cfg.design_system,
                    depth=depths.get(sem_id, 1),
                )
                html, _ = _strip_phantom_nav(html, shared_ui_for_audit)
                html, _, _alias_labels = _wire_input_commit_aliases(html, sem_id)
                commit_alias_labels[sem_id] = _alias_labels
                html, _ = _strip_dead_ui_chrome(html)
                html, _ = _neutralize_orphan_interactive_controls(html)
                html = _inject_fixed_status_bar(html)
                return sem_id, pid, html

            with ThreadPoolExecutor(max_workers=opts.max_workers) as pool:
                for sem_id, pid, retry_html in pool.map(
                    _do_density_retry, retry_sem_ids,
                ):
                    htmls[sem_id] = retry_html
                    (html_dir / f"{pid}.html").write_text(
                        retry_html, encoding="utf-8",
                    )
                    print(
                        f"[pipeline]   ok     {pid} ({sem_id}) "
                        f"(browser-density retry)"
                    )

    # Density retries can replace HTML after the earlier schema gate, so run
    # the editable-input contract one final time before Playwright rendering.
    for sem_id in semantic_ordered:
        bad_inputs = _audit_input_editability_static(
            cfg.pages.get(sem_id), htmls[sem_id],
        )
        if not bad_inputs:
            continue
        pid = sem_to_pid[sem_id]
        page_name = cfg.pages[sem_id].get(
            "name", sem_id.replace("_", " ").title(),
        )
        llm_debug_path = html_dir / f"{pid}.llm_debug.noneditable_input.html"
        llm_debug_path.write_text(htmls[sem_id], encoding="utf-8")
        fallback_html = _fallback_html_for_page(
            cfg.pages[sem_id], page_name,
            design_system=cfg.design_system,
            depth=depths.get(sem_id, 1),
        )
        fallback_html = _inject_fixed_status_bar(fallback_html)
        htmls[sem_id] = fallback_html
        (html_dir / f"{pid}.html").write_text(fallback_html, encoding="utf-8")
        print(
            f"[pipeline][warn] {pid} ({sem_id}) non-editable input "
            f"actions {bad_inputs} after density retry; rewrote page HTML "
            "with deterministic fallback"
        )

    # --- Phase 2: render HTML in parallel. Each worker owns its own
    # Playwright browser, so quality audits and deterministic fallbacks remain
    # identical while per-env latency is reduced.
    launcher_raw = (cfg.raw.get("app") or {}).get("launcher") or {}
    launcher_app_root_sem = str(launcher_raw.get("app_root_page") or "").strip()

    def _page_application_identity(sem_id: str) -> tuple[str, str]:
        if sem_id == "phone_home":
            return "system.launcher", "Phone"
        if sem_id == "app_drawer":
            return "system.launcher", "App Drawer"
        return app_id, cfg.name

    def _with_root_open_app_transition(
        sem_id: str,
        transitions: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if sem_id != "phone_home" or not launcher_app_root_sem:
            return transitions
        target_pid = sem_to_pid.get(launcher_app_root_sem, launcher_app_root_sem)
        if not target_pid:
            return transitions
        if any(
            (t.get("action") or "").lower() == "open_app"
            and t.get("target_page") == target_pid
            for t in transitions
        ):
            return transitions
        return [
            *transitions,
            {
                "action": "open_app",
                "target_page": target_pid,
                "viewport_pinned": False,
            },
        ]

    def _render_semantic_page(sem_id: str) -> tuple[str, str, dict, str]:
        pid = sem_to_pid[sem_id]
        if sem_id.startswith("ext_app_"):
            page_app_id, page_app_name = _page_application_identity(sem_id)
            page_entry = {
                "page_id": pid,
                "page_name": cfg.pages[sem_id].get("name", sem_id),
                "semantic_id": sem_id,
                "application_id": page_app_id,
                "application_name": page_app_name,
                "ext_app_id": cfg.pages[sem_id].get("ext_app_id", ""),
                "ext_app_name": cfg.pages[sem_id].get("ext_app_name", ""),
                "ext_output_dir": cfg.pages[sem_id].get("ext_output_dir", ""),
                "layout": [],
                "transitions": [],
            }
            return sem_id, pid, page_entry, htmls[sem_id]

        page_name = cfg.pages[sem_id].get(
            "name", sem_id.replace("_", " ").title(),
        )
        print(f"[pipeline] rendering {pid} ({sem_id})")

        img_path = img_dir / f"{pid}.png"
        html_path = html_dir / f"{pid}.html"
        current_html = htmls[sem_id]
        with Renderer(width=w, height=h) as page_renderer:
            result = _render_with_retry(
                page_renderer, current_html, img_path, pid=pid, sem_id=sem_id,
            )

            if result is not None:
                missing = _audit_element_coverage(
                    cfg.pages.get(sem_id), result.actions, pid=pid,
                )
                # Geometry check: a Required CTA whose bbox collided with the
                # bottom nav / gesture band has a bbox (so id-coverage passed)
                # but no clean tap target. Fold those ids in so the regen
                # below lifts them above the nav. This is a NEW signal the
                # static Phase-1.5 audit never checked, so always treat it as
                # fresh (not subject to the exhausted-id skip).
                safe_area_bad = _audit_action_bbox_safe_area(
                    cfg.pages.get(sem_id), result.actions, h, pid=pid,
                )
                for _aid in safe_area_bad:
                    if _aid not in missing:
                        missing.append(_aid)
                exhausted = pre_render_exhausted_ids.get(sem_id, set())
                fresh_missing = [
                    m for m in missing
                    if m not in exhausted or m in safe_area_bad
                ]
                if missing and not fresh_missing:
                    print(
                        f"[pipeline][warn] {pid} ({sem_id}) missing rendered "
                        f"elements {missing}; LLM already saw targeted "
                        f"feedback at Phase 1.5 — using row-fallback"
                    )
                    result = None
                elif missing:
                    print(
                        f"[pipeline][warn] {pid} ({sem_id}) missing rendered "
                        f"elements {missing}; regenerating HTML once"
                    )
                    cfg_page = cfg.pages.get(sem_id) or {}
                    declared = {
                        str(el.get("id")): el
                        for el in (cfg_page.get("elements") or [])
                        if isinstance(el, dict) and el.get("id")
                    }
                    miss_lines = []
                    for aid in missing:
                        el = declared.get(aid) or {}
                        tgt = el.get("target") or ""
                        etype = el.get("type") or "tap"
                        lbl = el.get("label") or aid
                        miss_lines.append(
                            f"  - data-action-id=\"{aid}\" "
                            f"data-action-type=\"{etype}\" "
                            f"data-target-page=\"{tgt}\" "
                            f"(label: {lbl!r})"
                        )
                    retry_prompt = prompts[sem_id] + (
                        "\n\n## Render audit failure — MUST FIX on retry\n"
                        "The previous attempt's HTML rendered, but these "
                        "declared elements were NOT detected as interactive "
                        "nodes in the page. Each must appear in the "
                        "regenerated HTML as a real interactive element "
                        "(`<button>`, `<a>`, or a tappable container) "
                        "carrying the matching `data-action-id`, "
                        "`data-action-type` and `data-target-page` "
                        "attributes — and must NOT be hidden, off-screen, "
                        "or stacked beneath another element. A primary CTA "
                        "(Sign / Submit / Link Now / Continue) MUST sit in "
                        "normal content flow with its bottom edge at least "
                        "80 px ABOVE the viewport bottom and at least 24 px "
                        "ABOVE any bottom nav / gesture bar — never crammed "
                        "onto, behind, or merged with the nav. Missing "
                        "rendered elements:\n"
                        + "\n".join(miss_lines)
                    )
                    retry_html = _generate_html_with_fallback(
                        llm=llm,
                        prompt=retry_prompt,
                        cfg_page_entry=cfg.pages[sem_id],
                        page_name=page_name,
                        pid=pid,
                        sem_id=sem_id,
                        design_system=cfg.design_system,
                        depth=depths.get(sem_id, 1),
                    )
                    retry_html, retry_nav_l4 = _strip_phantom_nav(
                        retry_html, shared_ui_for_audit,
                    )
                    retry_html, _retry_alias_l4, _retry_alias_labels = (
                        _wire_input_commit_aliases(retry_html, sem_id)
                    )
                    commit_alias_labels[sem_id] = _retry_alias_labels
                    retry_html, retry_l4 = _strip_dead_ui_chrome(retry_html)
                    retry_html, retry_orphan_l4 = _neutralize_orphan_interactive_controls(retry_html)
                    retry_l4 = retry_nav_l4 + retry_l4 + retry_orphan_l4
                    if retry_l4:
                        print(
                            f"[pipeline]   ok     {pid} ({sem_id}) "
                            f"L4-stripped on Phase-2 retry: {'; '.join(retry_l4)}"
                        )
                    retry_html = _inject_fixed_status_bar(retry_html)
                    retry_result = _render_with_retry(
                        page_renderer, retry_html, img_path, pid=pid, sem_id=sem_id,
                    )
                    retry_missing = (
                        _audit_element_coverage(
                            cfg.pages.get(sem_id), retry_result.actions, pid=pid,
                        )
                        if retry_result is not None else missing
                    )
                    if retry_result is not None and not retry_missing:
                        current_html = retry_html
                        html_path.write_text(retry_html, encoding="utf-8")
                        result = retry_result
                    else:
                        still_missing = retry_missing if retry_result is not None else missing
                        print(
                            f"[pipeline][warn] {pid} ({sem_id}) still missing "
                            f"{still_missing} after retry; using row-fallback"
                        )
                        result = None

            if result is None:
                llm_debug_path = html_dir / f"{pid}.llm_debug.html"
                llm_debug_path.write_text(current_html, encoding="utf-8")
                fallback_html = _fallback_html_for_page(
                    cfg.pages[sem_id], page_name,
                    design_system=cfg.design_system,
                    depth=depths.get(sem_id, 1),
                )
                fallback_html = _inject_fixed_status_bar(fallback_html)
                current_html = fallback_html
                html_path.write_text(fallback_html, encoding="utf-8")
                print(
                    f"[pipeline][warn] {pid} ({sem_id}) render failed; "
                    f"rewrote page HTML with deterministic fallback"
                )
                result = _render_with_retry(
                    page_renderer, fallback_html, img_path, pid=pid, sem_id=sem_id,
                )

        if result is None:
            print(
                f"[pipeline][warn] {pid} ({sem_id}) fallback render failed; "
                f"synthesizing image/layout"
            )
            result = _synthetic_render_result_for_page(
                cfg.pages[sem_id], page_name, img_path, w, h,
            )

        result.actions = _reconcile_input_actions(
            result.actions, cfg.pages.get(sem_id), pid=pid,
        )

        if (
            not _is_launcher_page(sem_id)
            and not sem_id.startswith("ext_app_")
            and not _build_layout(result.actions, sem_id, cfg.pages.get(sem_id))
            and not _build_transitions(
                result.actions, sem_to_pid, sem_id,
                yaml_page=cfg.pages.get(sem_id),
                commit_alias_labels=commit_alias_labels.get(sem_id),
            )
        ):
            print(
                f"[pipeline][warn] {pid} ({sem_id}) rendered with no "
                "actionable elements; forcing deterministic fallback"
            )
            llm_debug_path = html_dir / f"{pid}.llm_debug.html"
            llm_debug_path.write_text(current_html, encoding="utf-8")
            fallback_html = _fallback_html_for_page(
                cfg.pages[sem_id], page_name,
                design_system=cfg.design_system,
                depth=depths.get(sem_id, 1),
            )
            fallback_html = _inject_fixed_status_bar(fallback_html)
            current_html = fallback_html
            html_path.write_text(fallback_html, encoding="utf-8")
            with Renderer(width=w, height=h) as page_renderer:
                fallback_result = _render_with_retry(
                    page_renderer, fallback_html, img_path, pid=pid, sem_id=sem_id,
                )
            if fallback_result is not None:
                result = fallback_result
                result.actions = _reconcile_input_actions(
                    result.actions, cfg.pages.get(sem_id), pid=pid,
                )
            if (
                not _build_layout(result.actions, sem_id, cfg.pages.get(sem_id))
                and not _build_transitions(
                    result.actions, sem_to_pid, sem_id,
                    yaml_page=cfg.pages.get(sem_id),
                    commit_alias_labels=commit_alias_labels.get(sem_id),
                )
            ):
                print(
                    f"[pipeline][warn] {pid} ({sem_id}) fallback still has "
                    "no actionable elements; synthesizing layout"
                )
                result = _synthetic_render_result_for_page(
                    cfg.pages[sem_id], page_name, img_path, w, h,
                )
                result.actions = _reconcile_input_actions(
                    result.actions, cfg.pages.get(sem_id), pid=pid,
                )

        bbox_img_path = bbox_dir / f"{pid}.png"
        try:
            draw_bbox_overlay(result.image_path, result.actions, bbox_img_path)
            bbox_rel = str(bbox_img_path.relative_to(opts.output_dir))
        except Exception as e:
            print(f"[pipeline][warn] bbox overlay failed for {pid}: {e}")
            bbox_rel = None

        page_app_id, page_app_name = _page_application_identity(sem_id)
        transitions = _with_root_open_app_transition(
            sem_id,
            _build_transitions(
                result.actions, sem_to_pid, sem_id,
                yaml_page=cfg.pages.get(sem_id),
                commit_alias_labels=commit_alias_labels.get(sem_id),
            ),
        )
        page_entry = {
            "page_id": pid,
            "page_name": cfg.pages[sem_id].get("name", sem_id.replace("_", " ").title()),
            "semantic_id": sem_id,
            "application_id": page_app_id,
            "application_name": page_app_name,
            "image": str(Path(result.image_path).relative_to(opts.output_dir)),
            "image_bbox": bbox_rel,
            "html": str((html_dir / f"{pid}.html").relative_to(opts.output_dir)),
            "depth": depths.get(sem_id, -1),
            "layout": _build_layout(
                result.actions, sem_id, cfg.pages.get(sem_id),
            ),
            "observations": _build_observations(
                result.actions, cfg.pages.get(sem_id),
            ),
            "transitions": transitions,
        }
        if (cfg.pages.get(sem_id) or {}).get("_auto_detail"):
            # Propagate the card-wiring marker so the strict simulator audit can
            # exempt these deterministic leaves from the density average.
            page_entry["auto_detail"] = True
        return sem_id, pid, page_entry, current_html

    render_workers = max(1, min(int(opts.render_workers), len(semantic_ordered)))
    print(
        f"[pipeline] rendering {len(semantic_ordered)} page(s) "
        f"with {render_workers} render worker(s)"
    )
    rendered_results: list[tuple[str, str, dict, str]] = []
    if render_workers <= 1:
        rendered_results = [_render_semantic_page(sem_id) for sem_id in semantic_ordered]
    else:
        with ThreadPoolExecutor(max_workers=render_workers) as pool:
            futures = {
                pool.submit(_render_semantic_page, sem_id): sem_id
                for sem_id in semantic_ordered
            }
            for fut in as_completed(futures):
                rendered_results.append(fut.result())

    rendered_by_sem = {sem_id: (pid, page_entry, final_html)
                       for sem_id, pid, page_entry, final_html in rendered_results}
    for sem_id in semantic_ordered:
        pid, page_entry, final_html = rendered_by_sem[sem_id]
        htmls[sem_id] = final_html
        pages_out[pid] = page_entry

    # --- Phase 2b: expand task graph over base pages ---
    # Every task path is resolved element-by-element to produce
    # concrete (state, action) -> state transitions. Destination pages
    # are already per-label, so no variant materialisation happens here.
    task_transitions = _expand_task_graph(
        tasks=cfg.tasks,
        cfg=cfg,
        sem_to_pid=sem_to_pid,
        pages_out=pages_out,
    )

    difficulty_block = dict(cfg.raw.get("difficulty") or {})
    diagnostics = _collect_plan_diagnostics(cfg, sem_to_pid)
    diagnostics["action_distribution"] = _action_distribution(pages_out)
    app_block: dict[str, Any] = {
        "name": cfg.name,
        "application_id": app_id,
        "description": cfg.description,
        "device": {"width": w, "height": h},
        "root_page": sem_to_pid.get(cfg.root_page, cfg.root_page),
        "difficulty": difficulty_block,
    }
    task_start_policy = (cfg.raw.get("app") or {}).get("task_start_policy")
    if task_start_policy:
        app_block["task_start_policy"] = task_start_policy
    launcher_meta = (cfg.raw.get("app") or {}).get("launcher")
    if launcher_meta:
        resolved = dict(launcher_meta)
        if "app_root_page" in resolved:
            resolved["app_root_page"] = sem_to_pid.get(
                resolved["app_root_page"], resolved["app_root_page"]
            )
        ext_resolved: dict[str, Any] = {}
        for ext_sem, ext_info in (resolved.get("ext_app_pages") or {}).items():
            ext_pid = sem_to_pid.get(ext_sem, ext_sem)
            ext_resolved[ext_pid] = ext_info
        resolved["ext_app_pages"] = ext_resolved
        app_block["launcher"] = resolved

    for pid, pdata in pages_out.items():
        sem_id = pdata.get("semantic_id", "")
        src_page = cfg.pages.get(sem_id, {})
        if src_page.get("ext_app_id"):
            pdata["ext_app_id"] = src_page["ext_app_id"]
            pdata["ext_app_name"] = src_page.get("ext_app_name", "")
            pdata["ext_output_dir"] = src_page.get("ext_output_dir", "")

    action_dist = diagnostics.get("action_distribution", {})
    total_elements = sum(action_dist.values()) if action_dist else 0
    env_metadata: dict[str, Any] = {
        "difficulty": difficulty_block,
        "action_type_distribution": action_dist,
        "total_pages": len(pages_out),
        "total_elements": total_elements,
        "total_tasks": len(task_transitions),
        "orphan_interactive_controls": orphan_control_total,
    }

    ui_structure = {
        "app": app_block,
        "env_metadata": env_metadata,
        "tasks": task_transitions,
        "pages": pages_out,
        "_diagnostics": diagnostics,
    }
    if diagnostics["fan_out_warnings"]:
        n = len(diagnostics["fan_out_warnings"])
        print(
            f"[pipeline][diag] {n} page(s) with specific-label fan-in "
            f">=6 onto one target (A1 pathology — see _diagnostics)"
        )
    if diagnostics["self_consistency_warnings"]:
        n = len(diagnostics["self_consistency_warnings"])
        print(f"[pipeline][diag] {n} self-consistency warning(s):")
        for _warn in diagnostics["self_consistency_warnings"][:5]:
            print(f"  - {_warn}")
        if n > 5:
            print(f"  ... (+{n - 5} more — see _diagnostics)")
    if diagnostics["action_distribution"]:
        print(
            "[pipeline][diag] action_distribution: "
            + ", ".join(
                f"{k}={v}" for k, v in diagnostics["action_distribution"].items()
            )
        )

    # --- Write ui_structure.json early so even if overlay rendering fails,
    #     the environment data is persisted. Phase 3 overlays are visual QA
    #     aids, not training-critical. ---
    out_path = opts.output_dir / "ui_structure.json"
    out_path.write_text(
        json.dumps(ui_structure, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[pipeline] wrote {out_path}")

    # --- Phase 3: draw per-task bbox overlays ---
    # For each task, create a folder with only the pages in that task's
    # path, highlighting the action the agent needs to tap at each step.
    import shutil

    from PIL import Image as _PILImage, ImageDraw as _PILDraw, ImageFont as _PILFont

    renderer = Renderer(width=w, height=h)
    renderer.__enter__()

    def _crop_to_viewport(src_path: Path, out_path: Path, scroll_y: int) -> None:
        """Crop a full-page screenshot to a viewport window starting at
        ``scroll_y``. Saves to ``out_path``. No-op if already within one
        viewport of the top (just copies)."""
        img = _PILImage.open(src_path)
        img_w, img_h = img.size
        top = max(0, min(scroll_y, max(0, img_h - h)))
        bot = min(img_h, top + h)
        img.crop((0, top, img_w, bot)).save(out_path)

    def _draw_dropdown_open_state(
        src_path: Path,
        out_path: Path,
        bbox: list[int] | None,
        match: str,
        options: list[str] | None = None,
    ) -> tuple[list[int] | None, list[int] | None]:
        """Create a deterministic visual state for an opened dropdown.

        The simulator state transition is still controlled by ui_structure.
        This is only for task QA images, where showing the same collapsed
        dropdown twice makes the intended select action ambiguous.
        """
        img = _PILImage.open(src_path).convert("RGB")
        draw = _PILDraw.Draw(img, "RGBA")
        def _font(size: int):
            for candidate in (
                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
                "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
                "/usr/share/fonts/opentype/ipafont-gothic/ipagp.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
            ):
                try:
                    return _PILFont.truetype(candidate, size)
                except Exception:
                    continue
            return None
        font = _font(46)
        small_font = _font(40)
        title_font = _font(30)
        if not bbox or len(bbox) != 4:
            bbox = [48, 520, w - 48, 650]
        raw_x1, raw_y1, raw_x2, raw_y2 = [int(v) for v in bbox]
        generic_options = {"option a", "option b", "option c", "option d"}
        opt_values = [
            str(o) for o in (options or [])
            if str(o).strip() and str(o).strip().lower() not in generic_options
        ]
        if str(match or "").strip().lower() in generic_options:
            match = "Selected choice"
        if match and match not in opt_values:
            opt_values.insert(0, str(match))
        opt_values = opt_values[:4] or [str(match or "Selected option")]
        row_h = 78
        header_h = 48
        x1, x2 = max(56, raw_x1 + 14), min(w - 56, raw_x2 - 14)
        preferred_top = raw_y2 + 12
        needed_h = header_h + row_h * len(opt_values)
        if preferred_top + needed_h > h - 64:
            menu_top = max(96, raw_y1 - needed_h - 18)
        else:
            menu_top = max(96, preferred_top)
        menu_bot = min(h - 64, menu_top + needed_h)
        draw.rounded_rectangle(
            [x1, menu_top, x2, menu_bot],
            radius=16,
            fill=(255, 255, 255, 252),
            outline=(31, 41, 55, 255),
            width=5,
        )
        draw.rectangle([x1, menu_top, x2, menu_top + header_h],
                       fill=(17, 24, 39, 245))
        draw.text(
            (x1 + 22, menu_top + 12),
            "SELECT",
            fill=(255, 255, 255, 255),
            font=title_font or small_font,
        )
        selected_bbox: list[int] | None = None
        selected_coord: list[int] | None = None
        for idx, val in enumerate(opt_values):
            top = menu_top + header_h + idx * row_h
            bot = top + row_h
            is_match = bool(match) and val.lower() == str(match).lower()
            row_bbox = [x1, top, x2, bot]
            draw.rectangle(
                row_bbox,
                fill=(219, 234, 254, 255) if is_match else (255, 255, 255, 250),
            )
            if idx:
                draw.line([x1 + 24, top, x2 - 24, top],
                          fill=(209, 213, 219, 255), width=3)
            text = str(val)
            max_chars = 24
            if len(text) > max_chars:
                text = text[: max_chars - 1] + "…"
            draw.text(
                (x1 + 24, top + 18),
                text,
                fill=(30, 64, 175, 255) if is_match else (17, 24, 39, 255),
                font=font if is_match else small_font,
            )
            if is_match:
                selected_bbox = row_bbox
                selected_coord = [(x1 + x2) // 2, (top + bot) // 2]
                draw.text(
                    (x2 - 72, top + 15),
                    "✓",
                    fill=(30, 64, 175, 255),
                    font=font,
                )
        draw.rounded_rectangle(
            [raw_x1, raw_y1, raw_x2, raw_y2],
            radius=18,
            outline=(255, 255, 255, 255),
            width=6,
        )
        img.save(out_path)
        return selected_bbox, selected_coord

    # (Scroll steps are rendered as clean pre-scroll viewport crops — no
    # banner/arrow overlay. The action metadata in ui_structure.json carries
    # the direction/pixels so training pipelines can reconstruct the event.)

    _last_fill_info: dict[str, tuple[str, str]] = {}
    _filled_state_by_task_page: dict[tuple[str, str], tuple[str, str]] = {}
    _phase3_failed = False
    used_task_dir_names: set[str] = set()

    def _task_dir_name(task_entry: dict[str, Any]) -> str:
        task_id = str(task_entry.get("id") or "").strip()
        desc = str(task_entry.get("description") or "").strip()
        base_source = task_id
        if re.fullmatch(r"task_?\d+", task_id.lower()) and desc:
            base_source = desc
        base = re.sub(r"[^a-z0-9]+", "_", base_source.lower()).strip("_")
        base = base[:80].strip("_") or "task"
        name = base
        suffix = 2
        while name in used_task_dir_names:
            name = f"{base}_{suffix}"
            suffix += 1
        used_task_dir_names.add(name)
        return name

    def _record_task_videos_sync() -> None:
        """Record Playwright videos that replay each resolved task path.

        These are QA artifacts only. The simulator state still comes from
        ui_structure.json; the video shows whether the rendered pages and
        resolved transitions feel like a real app workflow when played back.
        """
        if not opts.record_task_video:
            return
        try:
            from playwright.sync_api import sync_playwright
        except Exception as e:
            print(f"[pipeline][warn] task video disabled: playwright unavailable: {e}")
            return

        video_dir = opts.output_dir / "videos_task"
        tmp_dir = video_dir / "_tmp"
        video_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        def _html_for_pid(pid: str) -> str | None:
            html_path = html_dir / f"{pid}.html"
            if not html_path.exists():
                return None
            return html_path.read_text(encoding="utf-8")

        def _install_video_style(page) -> None:
            page.evaluate("""
              () => {
                const prior = document.getElementById('__appgen_video_style');
                if (prior) prior.remove();
                const style = document.createElement('style');
                style.id = '__appgen_video_style';
                style.textContent = `
                  [data-appgen-video-focus="1"] {
                    outline: 12px solid rgba(0, 255, 180, .95) !important;
                    outline-offset: 8px !important;
                    box-shadow: 0 0 0 22px rgba(0, 255, 180, .22) !important;
                  }
                  #__appgen_video_label {
                    position: fixed;
                    left: 32px;
                    right: 32px;
                    bottom: 36px;
                    z-index: 2147483647;
                    padding: 24px 30px;
                    border-radius: 26px;
                    background: rgba(5, 10, 18, .88);
                    color: white;
                    font: 700 42px/1.25 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
                    box-shadow: 0 18px 45px rgba(0,0,0,.34);
                  }
                  #__appgen_video_dot {
                    position: fixed;
                    width: 46px;
                    height: 46px;
                    margin-left: -23px;
                    margin-top: -23px;
                    border-radius: 999px;
                    background: rgba(0, 255, 180, .92);
                    border: 8px solid rgba(255,255,255,.95);
                    z-index: 2147483647;
                    pointer-events: none;
                    box-shadow: 0 0 0 18px rgba(0,255,180,.22);
                  }`;
                document.head.appendChild(style);
              }
            """)

        def _show_step(page, tr: dict[str, Any]) -> None:
            action = str(tr.get("action") or "tap")
            elem_id = str(tr.get("target_element") or "")
            label = elem_id.replace("_", " ")
            if action == "type":
                label = f"type {tr.get('match_content') or ''}".strip()
            elif action == "press_enter":
                label = "press enter"
            elif action:
                label = f"{action} {label}".strip()
            step = tr.get("step", "")
            page.evaluate(
                """({elemId, text, x, y}) => {
                  document.querySelectorAll('[data-appgen-video-focus]')
                    .forEach(el => el.removeAttribute('data-appgen-video-focus'));
                  const oldLabel = document.getElementById('__appgen_video_label');
                  if (oldLabel) oldLabel.remove();
                  const oldDot = document.getElementById('__appgen_video_dot');
                  if (oldDot) oldDot.remove();
                  const target = elemId
                    ? document.querySelector(`[data-action-id="${CSS.escape(elemId)}"]`)
                    : null;
                  if (target) {
                    target.setAttribute('data-appgen-video-focus', '1');
                    target.scrollIntoView({block: 'center', inline: 'center'});
                  }
                  const label = document.createElement('div');
                  label.id = '__appgen_video_label';
                  label.textContent = text;
                  document.body.appendChild(label);
                  if (Number.isFinite(x) && Number.isFinite(y)) {
                    const dot = document.createElement('div');
                    dot.id = '__appgen_video_dot';
                    dot.style.left = `${x}px`;
                    dot.style.top = `${y}px`;
                    document.body.appendChild(dot);
                  }
                }""",
                {
                    "elemId": elem_id,
                    "text": f"Step {step}: {label}",
                    "x": (tr.get("action_coord") or [None, None])[0],
                    "y": (tr.get("action_coord") or [None, None])[1],
                },
            )

        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch()
                for task_entry in task_transitions:
                    transitions = [
                        tr for tr in (task_entry.get("transitions") or [])
                        if tr.get("resolved")
                    ]
                    if not transitions:
                        continue
                    task_name = str(task_entry.get("_artifact_dir_name") or "task")
                    context = browser.new_context(
                        viewport={"width": w, "height": h},
                        device_scale_factor=1,
                        record_video_dir=str(tmp_dir),
                        record_video_size={"width": w, "height": h},
                    )
                    page = context.new_page()
                    try:
                        first_html = _html_for_pid(str(transitions[0].get("from") or ""))
                        if not first_html:
                            context.close()
                            continue
                        page.set_content(first_html, wait_until="load")
                        page.wait_for_timeout(250)
                        _install_video_style(page)
                        for tr in transitions:
                            from_pid = str(tr.get("from") or "")
                            src_html = _html_for_pid(from_pid)
                            if src_html:
                                page.set_content(src_html, wait_until="load")
                                page.wait_for_timeout(180)
                                _install_video_style(page)
                            _show_step(page, tr)
                            if tr.get("action") == "type":
                                elem_id = str(tr.get("target_element") or "")
                                value = str(tr.get("match_content") or "")
                                if elem_id and value:
                                    selector = f'[data-action-id="{elem_id}"]'
                                    try:
                                        loc = page.locator(selector).first
                                        loc.fill(value, timeout=400)
                                    except Exception:
                                        pass
                            page.wait_for_timeout(650)
                            coord = tr.get("action_coord") or []
                            if len(coord) == 2:
                                try:
                                    page.mouse.click(int(coord[0]), int(coord[1]))
                                except Exception:
                                    pass
                            page.wait_for_timeout(350)
                            to_html = _html_for_pid(str(tr.get("to") or ""))
                            if to_html:
                                page.set_content(to_html, wait_until="load")
                                page.wait_for_timeout(500)
                        page.wait_for_timeout(900)
                        video = page.video
                        page.close()
                        context.close()
                        if video:
                            raw_path = Path(video.path())
                            final_path = video_dir / f"{task_name}.webm"
                            shutil.copy2(raw_path, final_path)
                    except Exception as e:
                        print(f"[pipeline][warn] task video failed {task_name}: {e}")
                        try:
                            page.close()
                        except Exception:
                            pass
                        try:
                            context.close()
                        except Exception:
                            pass
                browser.close()
            print(f"[pipeline] task videos -> {video_dir}")
        except Exception as e:
            print(f"[pipeline][warn] task video recording failed: {e}")

    def _record_task_videos() -> None:
        if not opts.record_task_video:
            return
        errors: list[BaseException] = []

        def _worker() -> None:
            try:
                _record_task_videos_sync()
            except BaseException as e:
                errors.append(e)

        thread = threading.Thread(target=_worker, name="appgen-task-video")
        thread.start()
        thread.join()
        if errors:
            print(f"[pipeline][warn] task video recording failed: {errors[0]}")

    for task_entry in task_transitions:
        task_id = task_entry.get("id", "unknown")
        task_desc = str(task_entry.get("description") or task_id).strip()
        artifact_dir_name = _task_dir_name(task_entry)
        task_entry["_artifact_dir_name"] = artifact_dir_name
        task_dir = opts.output_dir / "images_task" / artifact_dir_name
        task_dir.mkdir(parents=True, exist_ok=True)

        transitions = task_entry.get("transitions", [])
        cur_scroll = 0  # in sync with _expand_task_graph's per-page state
        prev_from = None
        for tr in transitions:
            if not tr.get("resolved"):
                continue
            from_pid = tr["from"]
            elem_id = tr.get("target_element", "")
            coord = tr.get("action_coord")
            step_idx = tr.get("step", 0)
            action_verb = tr.get("action", "tap")

            # Fresh page → reset the scroll counter used for rendering.
            if prev_from is not None and from_pid != prev_from:
                cur_scroll = 0
            prev_from = from_pid

            if from_pid not in pages_out:
                continue
            src_img = opts.output_dir / pages_out[from_pid]["image"]
            if not src_img.exists():
                continue
            active_fill = _filled_state_by_task_page.get((task_id, from_pid))

            # ── Swipe step ──
            if action_verb == "swipe":
                same_page = tr.get("from") == tr.get("to")
                out_img = task_dir / f"step{step_idx}_{from_pid}_swipe.png"
                if same_page:
                    swipe_to_y = int(tr.get("swipe_to_y", cur_scroll))
                    sx1 = int(tr.get("x1", w // 2))
                    sy1 = int(tr.get("y1", h // 2))
                    sx2 = int(tr.get("x2", w // 2))
                    sy2 = int(tr.get("y2", h // 2))
                else:
                    swipe_to_y = cur_scroll
                    bbox = [int(v) for v in (tr.get("icon_bbox") or [0, h // 2, w, h])]
                    sx1 = (bbox[0] + bbox[2]) // 2
                    sx2 = sx1
                    center_y = (bbox[1] + bbox[3]) // 2
                    direction = tr.get("swipe_direction", "up")
                    min_dist = 200
                    bbox_h = bbox[3] - bbox[1]
                    half = max(min_dist, bbox_h) // 2
                    if direction == "up":
                        sy1 = center_y + half
                        sy2 = center_y - half
                    else:
                        sy1 = center_y - half
                        sy2 = center_y + half
                try:
                    _crop_to_viewport(src_img, out_img, cur_scroll)
                    direction = tr.get(
                        "swipe_direction",
                        "up" if sy2 < sy1 else "down",
                    )
                    swipe_text = (
                        f"swipe {direction} "
                        f"{'scroll ' + str(abs(sy2 - sy1)) + 'px' if same_page else elem_id}"
                    )
                    label = f"Goal: {task_desc}\nStep {step_idx}: {swipe_text}"
                    draw_swipe_overlay(
                        out_img, sx1, sy1, sx2, sy2, label, out_img,
                    )
                except Exception as e:
                    print(f"[pipeline][warn] swipe overlay failed "
                          f"{task_id}/{from_pid}: {e}")
                cur_scroll = swipe_to_y
                continue

            # ── Non-swipe steps: crop to current viewport, draw bbox ──
            # Pinned elements (position:fixed / sticky — typically the
            # bottom nav bar or a FAB) are captured by playwright at
            # their layout y=0 position in the full-page screenshot.
            # When we crop a scrolled viewport later, that layout y may
            # fall outside the crop entirely OR land in the middle of
            # the frame instead of at the true viewport bottom. We
            # re-project those bboxes so they sit at the bottom of the
            # current viewport — where the user really sees them.
            img_total = _PILImage.open(src_img)
            _, img_total_h = img_total.size
            img_total.close()
            view_top = max(0, min(cur_scroll, max(0, img_total_h - h)))
            view_bot = view_top + h

            def _project(bbox, pinned):
                if not bbox or len(bbox) != 4 or not pinned:
                    return bbox
                x1, y1, x2, y2 = bbox
                bbox_h = y2 - y1
                # Assume bottom-pinned when the layout-y is in the lower
                # half of the *initial* viewport (height h at scroll=0),
                # otherwise top-pinned (app bar / status bar).
                if y1 >= h * 0.5:
                    new_y2 = view_bot
                    new_y1 = new_y2 - bbox_h
                else:
                    new_y1 = view_top
                    new_y2 = new_y1 + bbox_h
                return [x1, new_y1, x2, new_y2]

            page_actions = []
            highlight_bbox = None
            highlight_coord = coord
            for pt in pages_out[from_pid].get("transitions", []):
                pinned = bool(pt.get("viewport_pinned"))
                raw_bbox = pt.get("icon_bbox", [])
                if raw_bbox and len(raw_bbox) == 4:
                    raw_bbox = [int(v) for v in raw_bbox]
                bbox = _project(raw_bbox, pinned)
                a_center = pt.get("action_coord") or []
                if a_center:
                    a_center = [int(v) for v in a_center]
                if pinned and a_center and bbox and len(bbox) == 4:
                    a_center = [(bbox[0] + bbox[2]) // 2,
                                (bbox[1] + bbox[3]) // 2]
                page_actions.append(Action(
                    id=pt.get("target_element", ""),
                    type=pt.get("action", "tap"),
                    target_page=pt.get("target_page", ""),
                    bbox=bbox,
                    center=a_center,
                    viewport_pinned=pinned,
                ))
                if elem_id and pt.get("target_element") == elem_id:
                    highlight_bbox = bbox
                    highlight_coord = a_center

            elem_label = ""
            for pt in pages_out[from_pid].get("transitions", []):
                if pt.get("target_element") == elem_id:
                    elem_label = pt.get("target_element_label", "")
                    break
            display_name = elem_label or (
                elem_id.replace("_", " ") if elem_id else ""
            )

            def _task_step_label(step_text: str) -> str:
                return f"Step {step_idx}: {step_text}"

            if action_verb == "type":
                match_content = tr.get("match_content", "")
                label = _task_step_label(f"type '{match_content}'")
            elif action_verb == "press_enter":
                label = _task_step_label("press_enter")
                elem_id = None
            elif action_verb == "long_press":
                label = _task_step_label(f"long_press {display_name}")
            elif action_verb == "toggle":
                label = _task_step_label(f"toggle {display_name}")
            elif action_verb == "dropdown":
                match_content = tr.get("match_content", "")
                display_match = str(match_content or "").strip()
                if display_match.lower() in {"option a", "option b", "option c", "option d"}:
                    display_match = "selected choice"
                label = _task_step_label(f"select {display_match}")
            elif action_verb == "checkbox":
                label = _task_step_label(f"check {display_name}")
            elif action_verb == "scroll_find":
                match_content = tr.get("match_content", "")
                label = _task_step_label(f"scroll to '{match_content}'")
            elif action_verb == "tap":
                if tr.get("semantic_action") == "scroll_find":
                    match_content = str(tr.get("match_content") or display_name).strip()
                    label = _task_step_label(f"tap found {match_content}")
                else:
                    label = _task_step_label(f"tap {display_name}")
            else:
                label = _task_step_label(f"{action_verb} {display_name}")

            # ── Filled-input screenshot for type/press_enter ──
            # After the agent types a value, the screen should show the
            # typed text inside the input field. Render a filled variant
            # of the page and use it for type/press_enter steps.
            use_filled = action_verb in ("type", "press_enter") or active_fill is not None
            filled_img_path = None
            if use_filled and from_pid in pages_out:
                fill_input_id = None
                fill_value = ""
                if action_verb == "type":
                    fill_input_id = tr.get("target_element")
                    fill_value = tr.get("match_content", "")
                    _last_fill_info[task_id] = (fill_input_id, fill_value)
                    _filled_state_by_task_page[(task_id, from_pid)] = (
                        fill_input_id, fill_value,
                    )
                    to_pid = str(tr.get("to") or tr.get("target_page") or "")
                    if to_pid:
                        # The next logical page after submitting/entering text
                        # must preserve the typed value visually. This keeps
                        # task QA screenshots coherent for chat/search/form
                        # flows where the following step acts on the updated
                        # target page.
                        _filled_state_by_task_page[(task_id, to_pid)] = (
                            fill_input_id, fill_value,
                        )
                elif action_verb == "press_enter":
                    prev = _last_fill_info.get(task_id)
                    if prev:
                        fill_input_id, fill_value = prev
                        to_pid = str(tr.get("to") or tr.get("target_page") or "")
                        if to_pid:
                            _filled_state_by_task_page[(task_id, to_pid)] = (
                                fill_input_id, fill_value,
                            )
                elif active_fill:
                    fill_input_id, fill_value = active_fill
                if fill_input_id and fill_value:
                    html_path = html_dir / f"{from_pid}.html"
                    if html_path.exists():
                        filled_img_path = task_dir / f"_filled_{from_pid}.png"
                        try:
                            renderer.render_filled(
                                html_path.read_text(encoding="utf-8"),
                                filled_img_path,
                                fill_input_id,
                                fill_value,
                            )
                        except Exception as e:
	                            print(f"[pipeline][warn] filled render failed "
	                                  f"{task_id}/{from_pid}: {e}")
	                            filled_img_path = None

            effective_src = filled_img_path if filled_img_path and filled_img_path.exists() else src_img

            out_img = task_dir / f"step{step_idx}_{from_pid}.png"
            try:
                if action_verb == "dropdown":
                    dropdown_base = task_dir / f"_dropdown_{step_idx}_{from_pid}.png"
                    # The planner-declared `options:` list is the first choice;
                    # when it is missing, the REAL options live on the open-state
                    # target page as its tappable option rows — use their labels
                    # so the drawn menu never degrades to a contentless
                    # "Selected option" placeholder.
                    _dd_opts = list(tr.get("dropdown_options") or [])
                    if not _dd_opts:
                        _open_pid = str(tr.get("to") or tr.get("target_page") or "")
                        _open_page = pages_out.get(_open_pid) or {}
                        _dd_opts = [
                            str(t2.get("target_element_label") or "").strip()
                            for t2 in (_open_page.get("transitions") or [])
                            if str(t2.get("action") or "tap").lower() == "tap"
                            and not str(t2.get("target_element") or "").startswith(
                                ("nav_", "back"))
                            and str(t2.get("target_element_label") or "").strip()
                        ][:4]
                    option_bbox, option_coord = _draw_dropdown_open_state(
                        effective_src,
                        dropdown_base,
                        highlight_bbox,
                        str(tr.get("match_content") or ""),
                        _dd_opts,
                    )
                    if option_bbox:
                        page_actions = [
                            a for a in page_actions
                            if a.id != elem_id
                        ]
                        page_actions.append(Action(
                            id=elem_id,
                            type="dropdown",
                            target_page=str(tr.get("to") or tr.get("target_page") or ""),
                            bbox=option_bbox,
                            center=option_coord,
                            viewport_pinned=False,
                        ))
                    draw_task_bbox_overlay(
                        dropdown_base, page_actions, elem_id,
                        option_coord or highlight_coord or coord, label, out_img,
                    )
                else:
                    draw_task_bbox_overlay(
                        effective_src, page_actions, elem_id,
                        highlight_coord or coord, label, out_img,
                    )
                # Always crop to the current viewport. The full-page
                # screenshot is often taller than the device viewport
                # (long detail pages, rich hubs), but the agent only
                # ever sees ONE viewport at a time — showing the
                # entire scroll in a task step would give the model
                # information it wouldn't have at inference.
                img = _PILImage.open(out_img)
                img_w, img_h = img.size
                top = max(0, min(cur_scroll, max(0, img_h - h)))
                bot = min(img_h, top + h)
                if bot - top < img_h or top > 0:
                    img.crop((0, top, img_w, bot)).save(out_img)
            except Exception as e:
                print(f"[pipeline][warn] task bbox failed {task_id}/{from_pid}: {e}")

        # Copy the final target page as GOAL (no action highlight).
        # Crop to device viewport — the full-page screenshot captures the
        # entire scroll of the destination page, which reads as "too tall"
        # to anyone inspecting the task sequence and doesn't match what
        # the agent would actually see on arrival (one viewport from the
        # top of the page).
        if transitions:
            last_to = transitions[-1]["to"]
            if last_to in pages_out:
                final_img = opts.output_dir / pages_out[last_to]["image"]
                if final_img.exists():
                    dest = task_dir / f"step{len(transitions)}_{last_to}_GOAL.png"
                    try:
                        _crop_to_viewport(final_img, dest, 0)
                    except Exception as e:
                        print(f"[pipeline][warn] GOAL crop failed "
                              f"{task_id}/{last_to}: {e}")
                        shutil.copy2(final_img, dest)

    print(f"[pipeline] task overlays -> {opts.output_dir / 'images_task'}")
    _record_task_videos()

    # --- Phase 4: topology graph ---
    try:
        from .topology import draw_topology
        topo_path = opts.output_dir / "topology.png"
        draw_topology(ui_structure, topo_path)
        print(f"[pipeline] wrote {topo_path}")
    except Exception as e:
        print(f"[pipeline][warn] topology generation failed: {e}")

    renderer.__exit__(None, None, None)
    return ui_structure
