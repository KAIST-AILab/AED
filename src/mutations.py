"""UED mutation operators for existing environments.

Each operator reads a materialised env directory (the layout written by
``pipeline.run``), mutates it in place (or into a cloned sibling dir)
WITHOUT re-prompting the planner, and leaves a state on disk that is
guaranteed to round-trip through ``pipeline.run(..., reuse_existing_html=True)``
to produce a fresh ``ui_structure.json`` with correct bboxes, action
coordinates, transitions, and task paths.

The rule of thumb is: **we never edit ``ui_structure.json`` directly**.
We edit HTML (and when needed, ``app_config.generated.yaml``), then hand
the env back to the pipeline's Phase 2 so Playwright re-renders every
page and re-extracts the layout from the actual DOM. That way the
ground truth the agent consumes is always consistent with what the
camera actually sees.

Operator cost summary:

| operator            | LLM calls | re-renders        | regret axis             |
|---------------------|-----------|-------------------|-------------------------|
| swap_colors         | 0         | all pages         | visual invariance       |
| shuffle_nav         | 0         | all hub pages     | spatial invariance      |
| add_popup           | 1         | all pages         | graph structure         |
| add_tasks           | 1         | all pages         | task distribution       |
| perturb_difficulty  | planner+N | all pages         | task difficulty (full)  |

The cheap mutations share the same parent app's page graph and must
go through ``pipeline.run(reuse_existing_html=True)`` afterwards so
the new PNGs + bboxes + transitions + ui_structure.json land on disk.
``add_tasks`` is special: it does not change any page, element, or
edge — only the `tasks:` section of the YAML — so every HTML file is
reused from disk (0 page-LLM calls in pipeline.run) and the only
model cost is the single generation call inside the mutator itself.
``perturb_difficulty`` is the existing full regen path (see
``ued_teacher.edit_difficulty``) and is not handled here.
"""
from __future__ import annotations

import json
import random
import re
import shutil
import copy
from pathlib import Path
from string import Template
from typing import Any, TYPE_CHECKING

import yaml

if TYPE_CHECKING:
    from .llm_client import LLMClient


# ── Helpers ──────────────────────────────────────────────────────────


_ACCENT_PALETTE = [
    "#0F766E", "#1E3A5F", "#92400E", "#DC2626", "#5B8DEF",
    "#14B8A6", "#7C3AED", "#EF4444", "#F43F5E", "#EC4899",
    "#A16207", "#2563EB", "#E11D48", "#0891B2", "#10B981",
    "#F59E0B", "#A855F7", "#D946EF", "#6366F1", "#F97316",
    "#3B82F6", "#16A34A", "#475569", "#1D4ED8", "#0EA5E9",
    "#38BDF8", "#22C55E", "#EAB308", "#8B5CF6", "#06B6D4",
]


def clone_env(src: Path, dst: Path) -> Path:
    """Copy a materialised env dir to a new location so mutations can
    work in place without clobbering the parent."""
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    return dst


def _load_config(env_dir: Path) -> tuple[Path, dict[str, Any]]:
    config_path = env_dir / "app_config.generated.yaml"
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return config_path, data


def _save_config(config_path: Path, data: dict[str, Any]) -> None:
    config_path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def _html_files(env_dir: Path) -> list[Path]:
    return sorted((env_dir / "html").glob("page_*.html"))


def _slug(s: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", s.strip().lower())
    return re.sub(r"_+", "_", s).strip("_") or "app"


# ── 1. Colour swap ──────────────────────────────────────────────────


_ACCENT_RE = re.compile(r"Accent color:\s*(#[0-9A-Fa-f]{6})")

_BG_THEMES: list[tuple[str, str, str]] = [
    # (background, surface/card, text)
    ("#FDF6EC", "#FFF8F0", "#2D2A24"),  # warm ivory
    ("#F1F5F9", "#FFFFFF", "#1E293B"),  # cool slate
    ("#F0F4F0", "#FAFCFA", "#1A2E1A"),  # sage
    ("#FDF2F8", "#FFFAFD", "#2E1A24"),  # blush
    ("#EEF2FF", "#F8FAFF", "#1E1B4B"),  # indigo tint
    ("#FEF3C7", "#FFFBEB", "#78350F"),  # amber
    ("#1A1A2E", "#16213E", "#E2E8F0"),  # dark navy
    ("#18181B", "#27272A", "#F4F4F5"),  # zinc dark
    ("#0F172A", "#1E293B", "#F1F5F9"),  # slate dark
]

_WHITE_BG_RE = re.compile(
    r"(background(?:-color)?\s*:\s*)"
    r"(#[Ff]{3,6}\b|white\b|#[Ff][A-Fa-f][A-Fa-f][A-Fa-f][A-Fa-f][A-Fa-f]\b"
    r"|#[Ff][0-9A-Fa-f]{5}\b)",
    re.IGNORECASE,
)
_DARK_TEXT_RE = re.compile(
    r"((?:^|;|\{)\s*color\s*:\s*)"
    r"(#(?:0{3,6}|[0-3][0-9A-Fa-f]{5})\b)",
    re.IGNORECASE,
)


def mutate_swap_colors(env_dir: Path) -> dict[str, Any]:
    """Swap accent colour AND background/text theme across the entire app."""
    config_path, cfg = _load_config(env_dir)
    style_guide = cfg.get("app", {}).get("style_guide", "") or ""
    ds = (cfg.get("app", {}) or {}).get("design_system", {}) or {}

    m = _ACCENT_RE.search(style_guide)
    ds_accent = (ds.get("accent") or "").strip()
    _HEX6 = re.compile(r"^#[0-9A-Fa-f]{6}$")

    if m:
        old_accent = m.group(1)
    elif ds_accent and _HEX6.match(ds_accent):
        old_accent = ds_accent
    else:
        raise ValueError(
            f"mutate_swap_colors: could not find accent color "
            f"in style_guide or design_system of {config_path}"
        )

    candidates = [c for c in _ACCENT_PALETTE if c.lower() != old_accent.lower()]
    new_accent = random.choice(candidates)

    if m:
        cfg["app"]["style_guide"] = style_guide.replace(old_accent, new_accent)
    if ds_accent:
        cfg["app"]["design_system"]["accent"] = new_accent
    _save_config(config_path, cfg)

    bg_theme = random.choice(_BG_THEMES)
    new_bg, new_surface, new_text = bg_theme

    patt = re.compile(re.escape(old_accent), re.IGNORECASE)
    n_touched = 0
    for html_file in _html_files(env_dir):
        content = html_file.read_text(encoding="utf-8")
        new_content = patt.sub(new_accent, content)
        new_content = _WHITE_BG_RE.sub(
            lambda mx: mx.group(1) + new_bg, new_content,
        )
        if new_text.startswith("#1") or new_text.startswith("#0") or new_text.startswith("#F"):
            new_content = _DARK_TEXT_RE.sub(
                lambda mx: mx.group(1) + new_text, new_content,
            )
        if new_content != content:
            html_file.write_text(new_content, encoding="utf-8")
            n_touched += 1

    return {
        "mutation": "swap_colors",
        "old_accent": old_accent,
        "new_accent": new_accent,
        "bg_theme": list(bg_theme),
        "pages_touched": n_touched,
    }


# ── 2. Bottom-nav shuffle ───────────────────────────────────────────


# Matches the opening tag of any element that carries a data-action-id
# attribute, capturing the whole tag and its attribute list so we can
# selectively rewrite attributes.
_OPEN_TAG_WITH_ACTION_ID_RE = re.compile(
    r"<(?P<name>[a-zA-Z][a-zA-Z0-9]*)"  # tag name
    r"(?P<attrs>\s[^>]*?data-action-id\s*=\s*\"(?P<action_id>[^\"]+)\"[^>]*?)"
    r"(?P<close>/?)>",
    re.IGNORECASE,
)

_STYLE_ATTR_RE = re.compile(r'style\s*=\s*"([^"]*)"', re.IGNORECASE)


def _inject_style_declaration(attrs: str, declaration: str) -> str:
    """Append a CSS declaration to an element's ``style`` attribute,
    creating the attribute if it doesn't exist."""
    decl = declaration.strip().rstrip(";") + ";"
    m = _STYLE_ATTR_RE.search(attrs)
    if m:
        old_style = m.group(1).strip()
        if old_style and not old_style.endswith(";"):
            old_style += ";"
        new_style = f"{old_style} {decl}".strip()
        return attrs[: m.start()] + f'style="{new_style}"' + attrs[m.end():]
    # No style attr — append one right after the tag-name whitespace.
    return attrs.rstrip() + f' style="{decl}"'


def _patch_open_tag_attrs(html: str, action_id: str, new_attrs: str) -> str:
    """Replace the attribute block of the opening tag whose
    ``data-action-id`` matches ``action_id``. No-op if not found."""

    def repl(m: re.Match[str]) -> str:
        if m.group("action_id") != action_id:
            return m.group(0)
        return f"<{m.group('name')}{new_attrs}{m.group('close')}>"

    return _OPEN_TAG_WITH_ACTION_ID_RE.sub(repl, html, count=1)


def _get_open_tag_attrs(html: str, action_id: str) -> str | None:
    for m in _OPEN_TAG_WITH_ACTION_ID_RE.finditer(html):
        if m.group("action_id") == action_id:
            return m.group("attrs")
    return None


def mutate_shuffle_nav(env_dir: Path) -> dict[str, Any]:
    """Permute the on-screen order of the bottom-nav tabs by injecting
    a CSS ``order: N`` declaration onto each tab's opening tag. Only
    affects HTML files that contain elements matching EVERY bottom-nav
    target (i.e. hub pages).

    For this to produce a visible effect, the page LLM must have placed
    the nav tabs inside a flexbox container. ``prompts/page_prompt.txt``
    already requires the bottom nav to be laid out with flex, so in
    practice this is always satisfied.

    The agent sees a different action coordinate for each tab after
    the pipeline re-extracts bboxes, which is the whole point — a
    policy that memorised "Home is at (540, 2200)" must learn to read
    the label and pick the icon by content.
    """
    config_path, cfg = _load_config(env_dir)
    shared = (cfg.get("app", {}) or {}).get("shared_ui", {}) or {}
    nav = shared.get("bottom_nav") or []
    if len(nav) < 2:
        raise ValueError(
            "mutate_shuffle_nav: app has no shared_ui.bottom_nav with "
            ">=2 entries — nothing to shuffle"
        )

    targets = [tab.get("target") for tab in nav]
    # Pick a non-identity permutation deterministically: try up to
    # 10 random perms, fall back to a single-pair swap if all attempts
    # happen to produce the identity (astronomically unlikely for n>=2
    # but we guard anyway).
    n = len(targets)
    perm: list[int] = list(range(n))
    for _ in range(10):
        random.shuffle(perm)
        if perm != list(range(n)):
            break
    else:
        perm = [1, 0] + list(range(2, n))

    # Map each nav tab's target (which identifies the element in the
    # HTML via its data-target-page attribute) to its new visual order.
    order_by_target = {targets[i]: perm[i] for i in range(n)}

    n_touched = 0
    for html_file in _html_files(env_dir):
        html = html_file.read_text(encoding="utf-8")
        # Find every tab element by data-action-id. We need to match
        # on data-target-page, so iterate and cross-reference.
        # Build a quick map action_id -> target_page by scanning the
        # same regex.
        tab_action_ids: dict[str, int] = {}
        for m in _OPEN_TAG_WITH_ACTION_ID_RE.finditer(html):
            attrs = m.group("attrs")
            tgt_m = re.search(
                r'data-target-page\s*=\s*"([^"]+)"', attrs, re.IGNORECASE
            )
            if not tgt_m:
                continue
            tgt = tgt_m.group(1)
            if tgt in order_by_target:
                tab_action_ids[m.group("action_id")] = order_by_target[tgt]

        # Only mutate pages that contain ALL N nav tabs — non-hub
        # pages (detail screens, popups) may legitimately show only
        # some or none of the nav tabs and shouldn't be touched.
        if len(tab_action_ids) != n:
            continue

        new_html = html
        for action_id, order_val in tab_action_ids.items():
            old_attrs = _get_open_tag_attrs(new_html, action_id)
            if old_attrs is None:
                continue
            new_attrs = _inject_style_declaration(
                old_attrs, f"order: {order_val}"
            )
            new_html = _patch_open_tag_attrs(new_html, action_id, new_attrs)

        if new_html != html:
            html_file.write_text(new_html, encoding="utf-8")
            n_touched += 1

    return {
        "mutation": "shuffle_nav",
        "permutation": perm,
        "targets": targets,
        "pages_touched": n_touched,
    }


# ── 2b. In-page element shuffle ────────────────────────────────────


def _extract_element_block(html: str, start: int) -> tuple[int, int] | None:
    """Given the position of an opening '<tag ...>', find the matching
    closing tag and return (start, end) spanning the full element block
    including the closing tag."""
    # Find the tag name
    m = re.match(r'<(\w+)', html[start:])
    if not m:
        return None
    tag_name = m.group(1)

    # Self-closing tags
    close_bracket = html.find('>', start)
    if close_bracket < 0:
        return None
    if html[close_bracket - 1] == '/':
        return (start, close_bracket + 1)

    depth = 1
    pos = close_bracket + 1
    open_pat = re.compile(rf'<{tag_name}[\s>/]', re.IGNORECASE)
    close_pat = re.compile(rf'</{tag_name}\s*>', re.IGNORECASE)

    while depth > 0 and pos < len(html):
        next_open = open_pat.search(html, pos)
        next_close = close_pat.search(html, pos)

        if next_close is None:
            return None

        if next_open and next_open.start() < next_close.start():
            depth += 1
            pos = next_open.end()
        else:
            depth -= 1
            if depth == 0:
                return (start, next_close.end())
            pos = next_close.end()
    return None


def mutate_shuffle_elements(
    env_dir: Path,
    *,
    max_touched_pages: int | None = None,
) -> dict[str, Any]:
    """Shuffle UI elements by physically reordering HTML DOM blocks.

    Groups consecutive action-id elements as siblings when no major
    structural closing tag (</div>, </section>, </main>, </nav>)
    appears between them at a net-zero nesting level. Then physically
    swaps the full HTML blocks.
    """
    # Pattern to strip HTML comments for between-element analysis
    _COMMENT_RE = re.compile(r'<!--.*?-->', re.DOTALL)

    n_touched = 0
    total_elements_shuffled = 0

    html_files = _html_files(env_dir)
    if max_touched_pages is not None:
        random.shuffle(html_files)
    for html_file in html_files:
        html = html_file.read_text(encoding="utf-8")

        # Find all action-id elements with their block ranges
        elements: list[dict] = []
        for m in _OPEN_TAG_WITH_ACTION_ID_RE.finditer(html):
            block = _extract_element_block(html, m.start())
            if block is None:
                continue
            elements.append({
                "action_id": m.group("action_id"),
                "start": block[0],
                "end": block[1],
            })

        if len(elements) < 2:
            continue

        # Group consecutive elements as siblings:
        # Two consecutive elements are siblings if the HTML between
        # them (after removing comments and the first element's block)
        # has no net-negative nesting (no unclosed </div> etc.)
        def _are_siblings(prev_el: dict, curr_el: dict) -> bool:
            between = html[prev_el["end"]:curr_el["start"]]
            between = _COMMENT_RE.sub('', between)
            # Count opening vs closing tags
            opens = len(re.findall(r'<(?!/)(?!!)([a-zA-Z])', between))
            closes = len(re.findall(r'</', between))
            return opens >= closes

        groups: list[list[int]] = []
        current: list[int] = [0]
        for i in range(1, len(elements)):
            if _are_siblings(elements[i - 1], elements[i]):
                current.append(i)
            else:
                if len(current) >= 2:
                    groups.append(current)
                current = [i]
        if len(current) >= 2:
            groups.append(current)

        if not groups:
            continue

        new_html = html
        page_shuffled = 0

        for group in reversed(groups):
            # Re-extract blocks from current new_html (positions may shift)
            blocks = []
            valid = True
            for idx in group:
                el = elements[idx]
                block = _extract_element_block(new_html, el["start"])
                if block is None:
                    valid = False
                    break
                blocks.append({"start": block[0], "end": block[1],
                               "html": new_html[block[0]:block[1]]})
            if not valid or len(blocks) < 2:
                continue

            originals = [b["html"] for b in blocks]
            shuffled = list(originals)
            for _ in range(10):
                random.shuffle(shuffled)
                if shuffled != originals:
                    break
            else:
                shuffled[0], shuffled[-1] = shuffled[-1], shuffled[0]

            for i in reversed(range(len(blocks))):
                b = blocks[i]
                new_html = new_html[:b["start"]] + shuffled[i] + new_html[b["end"]:]
            page_shuffled += len(blocks)

        if new_html != html:
            html_file.write_text(new_html, encoding="utf-8")
            n_touched += 1
            total_elements_shuffled += page_shuffled
            if (
                max_touched_pages is not None
                and n_touched >= max_touched_pages
            ):
                break

    return {
        "mutation": "shuffle_elements",
        "pages_touched": n_touched,
        "elements_shuffled": total_elements_shuffled,
    }


# ── 3. Popup page insertion ─────────────────────────────────────────


def _semantic_to_pid_from_ui(env_dir: Path) -> dict[str, str]:
    """Read the existing ui_structure.json to recover the semantic id
    → page_N mapping that the pipeline assigned. We need this to know
    which html/page_K.html corresponds to a given YAML page id."""
    ui_path = env_dir / "ui_structure.json"
    if not ui_path.exists():
        return {}
    try:
        data = json.loads(ui_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    mapping: dict[str, str] = {}
    for pid, page in (data.get("pages") or {}).items():
        sem = page.get("semantic_id")
        if sem:
            mapping[sem] = pid
    return mapping


def _find_element_for_hop(
    pages: dict[str, Any],
    src: str,
    dst: str,
) -> dict[str, Any] | None:
    """Find a tap-like element on *src* page that targets *dst*."""
    for el in (pages.get(src) or {}).get("elements", []) or []:
        el_type = (el.get("type") or "").lower()
        if el_type in ("input", "press_back", "press_home",
                        "type", "text_input", "press_enter"):
            continue
        if el.get("target") == dst:
            return el
    return None


def _add_one_popup(
    pages: dict[str, Any],
    p_src_id: str,
    element: dict[str, Any],
    env_dir: Path,
) -> tuple[str, str]:
    """Create one popup for *element* on *p_src_id*. Returns (popup_id, element_id).
    Mutates *pages* and *element* in place, patches HTML on disk."""
    original_target = element["target"]
    element_id = element.get("id", "el")

    base = f"popup_{element_id}"
    popup_id = base
    i = 2
    while popup_id in pages:
        popup_id = f"{base}_{i}"
        i += 1

    pages[popup_id] = {
        "name": f"Confirm: {element.get('label', original_target)}",
        "role": (
            f"Confirmation popup asking the user whether to proceed "
            f"to '{pages.get(original_target, {}).get('name', original_target)}'"
        ),
        "elements": [
            {
                "id": f"{element_id}_confirm",
                "label": "Confirm",
                "type": "tap",
                "target": original_target,
            },
            {
                "id": f"{element_id}_cancel",
                "label": "Cancel",
                "type": "tap",
                "target": p_src_id,
            },
        ],
    }

    element["target"] = popup_id

    sem_to_pid = _semantic_to_pid_from_ui(env_dir)
    parent_html_path: Path | None = None
    if p_src_id in sem_to_pid:
        cand = env_dir / "html" / f"{sem_to_pid[p_src_id]}.html"
        if cand.exists():
            parent_html_path = cand
    if parent_html_path is None:
        for hf in _html_files(env_dir):
            if f'data-action-id="{element_id}"' in hf.read_text(encoding="utf-8"):
                parent_html_path = hf
                break
    if parent_html_path:
        html = parent_html_path.read_text(encoding="utf-8")
        old_attrs = _get_open_tag_attrs(html, element_id)
        if old_attrs:
            new_attrs = re.sub(
                r'data-target-page\s*=\s*"[^"]*"',
                f'data-target-page="{popup_id}"',
                old_attrs, count=1, flags=re.IGNORECASE,
            )
            if new_attrs == old_attrs:
                new_attrs = old_attrs.rstrip() + f' data-target-page="{popup_id}"'
            new_html = _patch_open_tag_attrs(html, element_id, new_attrs)
            parent_html_path.write_text(new_html, encoding="utf-8")

    return popup_id, element_id


def mutate_add_popup(
    env_dir: Path,
    *,
    max_popups: int | None = None,
) -> dict[str, Any]:
    """Insert confirmation popups so that EVERY task path passes through
    at least one popup page. For each task, a random hop is chosen and
    wrapped with a confirm/cancel popup. Hops already wrapped by a
    previous task's popup are reused to avoid duplicate pages."""
    config_path, cfg = _load_config(env_dir)
    pages = cfg.get("pages") or {}
    root_page = cfg.get("app", {}).get("root_page")
    if not pages or not root_page:
        raise ValueError("mutate_add_popup: config missing pages or root_page")

    tasks = cfg.get("tasks", []) or []
    if not tasks:
        raise ValueError("mutate_add_popup: no tasks in config")

    # Track which (src, dst) hops already have a popup
    hop_to_popup: dict[tuple[str, str], str] = {}
    created_popups: list[dict[str, Any]] = []

    for task in tasks:
        path = task.get("path") or []
        if len(path) < 2:
            continue

        # Collect eligible hops for this task (skip root as source)
        eligible_hops = []
        for j in range(len(path) - 1):
            src, dst = path[j], path[j + 1]
            if src == root_page:
                continue
            if (src, dst) in hop_to_popup:
                eligible_hops = []  # already has a popup, skip
                break
            el = _find_element_for_hop(pages, src, dst)
            if el and el.get("target") == dst:
                eligible_hops.append((j, src, dst, el))

        if not eligible_hops:
            # Task already covered or no eligible hop
            # Check if any existing popup is on this path
            already = any(
                (path[j], path[j + 1]) in hop_to_popup
                for j in range(len(path) - 1)
            )
            if already:
                continue
            # Try harder: use any non-root hop
            for j in range(len(path) - 1):
                src, dst = path[j], path[j + 1]
                if src == root_page:
                    continue
                el = _find_element_for_hop(pages, src, dst)
                if el:
                    eligible_hops.append((j, src, dst, el))
                    break
            if not eligible_hops:
                continue

        _, src, dst, el = random.choice(eligible_hops)
        popup_id, el_id = _add_one_popup(pages, src, el, env_dir)
        hop_to_popup[(src, dst)] = popup_id
        created_popups.append({
            "popup_id": popup_id,
            "parent_page": src,
            "element_id": el_id,
            "original_target": dst,
        })
        if max_popups is not None and len(created_popups) >= max_popups:
            break

    # Patch ALL task paths: insert popups for every wrapped hop
    n_tasks_patched = 0
    for task in tasks:
        path = task.get("path") or []
        new_path: list[str] = []
        patched = False
        for j, pid in enumerate(path):
            new_path.append(pid)
            if j + 1 < len(path):
                hop = (pid, path[j + 1])
                if hop in hop_to_popup:
                    new_path.append(hop_to_popup[hop])
                    patched = True
        if patched:
            task["path"] = new_path
            n_tasks_patched += 1

    _save_config(config_path, cfg)

    return {
        "mutation": "add_popup",
        "popups_created": len(created_popups),
        "popup_details": created_popups,
        "tasks_patched": n_tasks_patched,
    }


# ── 4. Task addition (LLM-assisted) ─────────────────────────────────


_ADD_TASKS_PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "add_tasks_prompt.txt"
_FENCE_RE = re.compile(r"^```(?:yaml)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)


def _format_graph_block(pages: dict[str, Any]) -> str:
    """Compact (page → elements → target) listing the task-gen prompt
    uses to know which edges exist. Mirrors the verifier's graph
    serialiser but lighter (no names for targets — the LLM can
    cross-reference the block itself)."""
    lines: list[str] = []
    for pid, pdata in pages.items():
        name = (pdata or {}).get("name", pid)
        role = (pdata or {}).get("role", "")
        lines.append(f"[{pid}] name=\"{name}\"  role=\"{role}\"")
        elements = (pdata or {}).get("elements", []) or []
        if not elements:
            lines.append("    (no elements)")
            continue
        for el in elements:
            el_id = el.get("id", "")
            label = el.get("label", "")
            el_type = el.get("type", "")
            tgt = el.get("target", "")
            lines.append(
                f"    - id={el_id}  type={el_type}  "
                f"label=\"{label}\"  → {tgt}"
            )
        lines.append("")
    return "\n".join(lines).rstrip()


def _format_existing_tasks(tasks: list[dict[str, Any]]) -> str:
    if not tasks:
        return "(none — any first hop from root_page is fair game.)"
    lines: list[str] = []
    for t in tasks:
        tid = t.get("id", "")
        desc = t.get("description", "")
        path = t.get("path", []) or []
        lines.append(f"- id={tid}  path={path}")
        lines.append(f"    description: \"{desc}\"")
    return "\n".join(lines)


def _build_adjacency(pages: dict[str, Any]) -> dict[str, set[str]]:
    """Source-page → set of target pages reachable via ANY element
    (including input fallback_target, so the add_tasks mutator sees
    the same edges the pipeline would resolve)."""
    adj: dict[str, set[str]] = {pid: set() for pid in pages.keys()}
    for pid, page in pages.items():
        for el in (page or {}).get("elements", []) or []:
            tgt = el.get("target")
            if tgt and tgt in pages and tgt != pid:
                adj[pid].add(tgt)
            fb = el.get("fallback_target")
            if fb and fb in pages and fb != pid:
                adj[pid].add(fb)
    return adj


def _strip_fences(text: str) -> str:
    if "```" not in text:
        return text
    return _FENCE_RE.sub("", text)


def mutate_add_tasks(
    env_dir: Path,
    llm: "LLMClient",
    n_new: int = 2,
) -> dict[str, Any]:
    """Append up to ``n_new`` fresh tasks to the env, walking the
    existing page graph only. One LLM call total.

    The mutator does NOT touch any page, element, HTML, or image. It
    rewrites only the ``tasks:`` section of ``app_config.generated.yaml``.
    After this call the caller should run
    ``pipeline.run(reuse_existing_html=True)`` so every page is
    reused from disk (0 page-LLM calls) and the pipeline's Phase 2
    rebuilds ``ui_structure.json`` with the new task entries.

    Returns metadata: requested count, number actually added, and
    the ids of the accepted tasks.
    """
    config_path, cfg = _load_config(env_dir)
    app = cfg.get("app", {}) or {}
    pages = cfg.get("pages") or {}
    root_page = app.get("root_page")
    if not pages or not root_page:
        raise ValueError("mutate_add_tasks: config missing pages or root_page")
    if root_page not in pages:
        raise ValueError(
            f"mutate_add_tasks: root_page '{root_page}' not in pages"
        )

    existing_tasks = list(cfg.get("tasks", []) or [])
    existing_ids = {str(t.get("id", "")) for t in existing_tasks}
    used_endings: set[tuple[str, str]] = set()
    for t in existing_tasks:
        path = t.get("path", []) or []
        if len(path) >= 2:
            used_endings.add((path[-2], path[-1]))

    # Diversity is enforced on the (penultimate, terminal) pair. A new
    # task needs at least one reachable ending pair that is not already
    # claimed by an existing task. We approximate the set of available
    # pairs as (predecessor, successor) edges in the reachable
    # subgraph, minus pairs already used.
    adjacency = _build_adjacency(pages)
    reachable: set[str] = set([root_page])
    _stack = [root_page]
    while _stack:
        cur = _stack.pop()
        for nxt in adjacency.get(cur, set()):
            if nxt not in reachable:
                reachable.add(nxt)
                _stack.append(nxt)
    all_endings: set[tuple[str, str]] = set()
    for src in reachable:
        for dst in adjacency.get(src, set()):
            if dst in reachable:
                all_endings.add((src, dst))
    free_endings = all_endings - used_endings
    if not free_endings:
        return {
            "mutation": "add_tasks",
            "n_requested": n_new,
            "n_added": 0,
            "added_task_ids": [],
            "reason": "no free (penultimate, terminal) pair reachable",
        }

    # Cap the request at the number of free ending pairs available,
    # so we don't waste LLM budget asking for tasks the diversity
    # rule can't possibly admit.
    effective_n = max(1, min(n_new, len(free_endings)))

    prompt_raw = _ADD_TASKS_PROMPT_PATH.read_text(encoding="utf-8")
    prompt = Template(prompt_raw).safe_substitute(
        app_name=app.get("name", ""),
        category_name=app.get("app_id", ""),
        app_description=app.get("description", ""),
        root_page=root_page,
        graph_block=_format_graph_block(pages),
        existing_tasks_block=_format_existing_tasks(existing_tasks),
        n_new=effective_n,
    )

    response = _strip_fences(llm.generate_html(prompt)).strip()
    try:
        parsed = yaml.safe_load(response)
    except yaml.YAMLError as e:
        raise RuntimeError(
            f"mutate_add_tasks: LLM returned unparseable YAML: {e}\n"
            f"--- raw response ---\n{response}"
        ) from e

    if not isinstance(parsed, dict):
        raise RuntimeError(
            f"mutate_add_tasks: LLM response is not a YAML mapping "
            f"(got {type(parsed).__name__})"
        )
    raw_tasks = parsed.get("tasks") or []
    if not isinstance(raw_tasks, list):
        raise RuntimeError(
            "mutate_add_tasks: LLM response missing 'tasks:' list"
        )

    # Validate each candidate task against the frozen graph AND the
    # diversity rule, then append only the survivors. Any malformed
    # task is silently dropped — the LLM is instructed to emit fewer
    # rather than padding, so losing a few is expected.
    accepted: list[dict[str, Any]] = []
    accepted_ids: list[str] = []
    local_endings = set(used_endings)
    for t in raw_tasks:
        if not isinstance(t, dict):
            continue
        tid = str(t.get("id", "")).strip()
        desc = str(t.get("description", "")).strip()
        path = t.get("path") or []
        if not tid or not desc or not isinstance(path, list) or len(path) < 2:
            continue
        if tid in existing_ids or tid in accepted_ids:
            continue
        # Every hop must be a real existing edge.
        if path[0] != root_page:
            continue
        if any(p not in pages for p in path):
            continue
        valid = True
        for a, b in zip(path, path[1:]):
            if b not in adjacency.get(a, set()):
                valid = False
                break
        if not valid:
            continue
        # Diversity rule: distinct (penultimate, terminal) pair.
        ending = (path[-2], path[-1])
        if ending in local_endings:
            continue
        local_endings.add(ending)
        accepted.append({
            "id": tid,
            "description": desc,
            "path": list(path),
        })
        accepted_ids.append(tid)
        if len(accepted) >= effective_n:
            break

    if accepted:
        cfg["tasks"] = existing_tasks + accepted
        _save_config(config_path, cfg)

    return {
        "mutation": "add_tasks",
        "n_requested": n_new,
        "n_effective": effective_n,
        "n_added": len(accepted),
        "added_task_ids": accepted_ids,
    }


# ── 5. Home page (phone launcher) ──────────────────────────────────

_DUMMY_APPS: list[tuple[str, str, str]] = [
    ("\U0001F4DE", "Phone", "#34C759"),
    ("\U0001F4F7", "Camera", "#FF3B30"),
    ("⚙️", "Settings", "#8E8E93"),
    ("\U0001F5D3️", "Calendar", "#FF2D55"),
    ("\U0001F3B5", "Music", "#FC3C44"),
    ("\U0001F4E7", "Mail", "#007AFF"),
    ("\U0001F5FA️", "Maps", "#4CAF50"),
    ("\U0001F4DD", "Notes", "#FFD60A"),
    ("\U0001F554", "Clock", "#1C1C1E"),
    ("\U0001F4AC", "Messages", "#34C759"),
    ("\U0001F310", "Browser", "#007AFF"),
    ("\U0001F4F8", "Photos", "#FF6B6B"),
    ("\U0001F3AE", "Games", "#5856D6"),
    ("\U0001F4CA", "Stocks", "#1C1C1E"),
    ("\U0001F324️", "Weather", "#5AC8FA"),
    ("\U0001F4DA", "Books", "#FF9500"),
    ("\U0001F4B3", "Wallet", "#1C1C1E"),
    ("\U0001F3CB️", "Fitness", "#30D158"),
    ("\U0001F3AC", "TV", "#1C1C1E"),
    ("\U0001F6D2", "Store", "#0071E3"),
]

_WALLPAPERS = [
    "linear-gradient(135deg, #667eea 0%, #764ba2 100%)",
    "linear-gradient(135deg, #4facfe 0%, #00f2fe 100%)",
    "linear-gradient(135deg, #43e97b 0%, #38f9d7 100%)",
    "linear-gradient(135deg, #fa709a 0%, #fee140 100%)",
    "linear-gradient(135deg, #a18cd1 0%, #fbc2eb 100%)",
    "linear-gradient(180deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%)",
]


def _compute_bfs_order(pages: dict[str, Any], root_page: str) -> list[str]:
    """BFS from root_page, then append disconnected. Mirrors
    ``pipeline._assign_page_order``."""
    from collections import deque
    order: list[str] = []
    seen: set[str] = set()
    queue: deque[str] = deque([root_page])
    seen.add(root_page)
    while queue:
        pid = queue.popleft()
        order.append(pid)
        for el in (pages.get(pid) or {}).get("elements", []) or []:
            tgt = el.get("target")
            if tgt and tgt in pages and tgt not in seen:
                seen.add(tgt)
                queue.append(tgt)
    for pid in pages:
        if pid not in seen:
            seen.add(pid)
            order.append(pid)
    return order


def _remap_html_files(env_dir: Path, cfg: dict[str, Any]) -> dict[str, str]:
    """Rename ``html/page_K.html`` files so they match the new BFS page
    order after a root_page or page-graph change. Returns the new
    ``{semantic_id: "page_N"}`` mapping."""
    old_mapping = _semantic_to_pid_from_ui(env_dir)
    pages = cfg.get("pages") or {}
    root_page = (cfg.get("app") or {}).get("root_page", "")
    new_order = _compute_bfs_order(pages, root_page)
    new_mapping = {sem: f"page_{i}" for i, sem in enumerate(new_order)}

    html_dir = env_dir / "html"
    if not html_dir.exists() or not old_mapping:
        return new_mapping

    # Phase 1: old names → temp names keyed by semantic id
    temp: dict[str, Path] = {}
    for sem_id, old_pid in old_mapping.items():
        src = html_dir / f"{old_pid}.html"
        if src.exists():
            tmp = html_dir / f"_tmp_{sem_id}.html"
            src.rename(tmp)
            temp[sem_id] = tmp

    # Phase 2: temp names → new page_N names
    for sem_id, tmp_path in temp.items():
        if sem_id in new_mapping:
            dst = html_dir / f"{new_mapping[sem_id]}.html"
            tmp_path.rename(dst)
        else:
            tmp_path.unlink(missing_ok=True)

    return new_mapping


def _build_icon_grid(
    items: list[tuple[str, str, str]],
    real_app: tuple[str, str, str, str, str],
    app_pos: int,
    *,
    badge_indices: set[int] | None = None,
) -> str:
    """Build HTML for a grid of app icons. ``real_app`` is
    ``(first_letter, app_name, accent, action_id, target_page)``."""
    fl, aname, accent, aid, tgt = real_app
    badge_indices = badge_indices or set()
    parts: list[str] = []
    idx = 0
    for i, (emoji, name, color) in enumerate(items):
        if i == app_pos:
            parts.append(
                f'      <div class="ic" data-action-id="{aid}" '
                f'data-action-type="tap" data-target-page="{tgt}" '
                f'role="button" tabindex="0">'
                f'<div class="ig" style="background:{accent}">'
                f'<span class="lt">{fl}</span></div>'
                f'<div class="lb">{aname[:14]}</div></div>'
            )
            idx += 1
        badge = '<div class="bd">3</div>' if idx in badge_indices else ""
        parts.append(
            f'      <div class="ic"><div class="ig" '
            f'style="background:{color}"><span>{emoji}</span></div>'
            f'{badge}<div class="lb">{name}</div></div>'
        )
        idx += 1
    if app_pos >= len(items):
        parts.append(
            f'      <div class="ic" data-action-id="{aid}" '
            f'data-action-type="tap" data-target-page="{tgt}" '
            f'role="button" tabindex="0">'
            f'<div class="ig" style="background:{accent}">'
            f'<span class="lt">{fl}</span></div>'
            f'<div class="lb">{aname[:14]}</div></div>'
        )
    return "\n".join(parts)


def _home_screen_html(
    app_name: str,
    accent: str,
    old_root: str,
    *,
    drawer_id: str | None = None,
) -> str:
    """Realistic 1080x2400 phone home-screen."""
    grid = random.sample(_DUMMY_APPS, min(15, len(_DUMMY_APPS)))
    app_pos = random.randint(4, min(11, len(grid)))
    wallpaper = random.choice(_WALLPAPERS)
    fl = (app_name or "A")[0].upper()
    badges = set(random.sample(range(len(grid) + 1), min(3, len(grid))))

    grid_html = _build_icon_grid(
        grid,
        (fl, app_name, accent, "launch_app", old_root),
        app_pos,
        badge_indices=badges,
    )

    drawer_swipe = ""
    if drawer_id:
        drawer_swipe = (
            '  <div class="sw" data-action-id="swipe_to_drawer" '
            f'data-action-type="swipe" data-target-page="{drawer_id}" '
            'role="button" tabindex="0">\n'
            '    <svg class="sw-arr" width="48" height="28" viewBox="0 0 48 28" fill="none">'
            '<path d="M4 24L24 6L44 24" stroke="rgba(255,255,255,.7)" '
            'stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/></svg>\n'
            '    <svg class="sw-arr a2" width="48" height="28" viewBox="0 0 48 28" fill="none">'
            '<path d="M4 24L24 6L44 24" stroke="rgba(255,255,255,.45)" '
            'stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/></svg>\n'
            '    <div class="sw-handle"></div>\n'
            '  </div>\n'
        )

    return f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=1080,initial-scale=1">
<title>Home</title>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
html,body{{width:1080px;height:2400px;overflow:hidden}}
body{{background:{wallpaper};font-family:'SF Pro Display','Roboto',
  -apple-system,'Segoe UI',sans-serif;color:#fff;
  -webkit-font-smoothing:antialiased}}
#app{{width:1080px;height:2400px;position:relative;
  display:flex;flex-direction:column}}

/* ── dynamic island ── */
.di-island{{width:248px;height:72px;background:#000;border-radius:40px;
  margin:18px auto 0;z-index:20;position:relative}}

/* ── status bar ── */
.sb{{height:72px;padding:0 48px;display:flex;align-items:center;
  justify-content:space-between;font-size:28px;font-weight:600;
  color:rgba(255,255,255,.95);margin-top:-52px}}
.sb-l{{display:flex;gap:8px;align-items:center}}
.sb-r{{display:flex;gap:14px;align-items:center}}
.sb-bat{{width:50px;height:22px;border:2px solid rgba(255,255,255,.7);
  border-radius:5px;position:relative}}
.sb-bat::after{{content:'';position:absolute;right:-7px;top:5px;
  width:4px;height:10px;background:rgba(255,255,255,.6);border-radius:0 2px 2px 0}}
.sb-bat-fill{{height:100%;width:75%;background:#30D158;border-radius:3px}}

/* ── clock widget ── */
.wg{{text-align:center;padding:44px 0 0}}
.wg-time{{font-size:200px;font-weight:100;letter-spacing:-8px;line-height:.88}}
.wg-date{{font-size:32px;font-weight:400;color:rgba(255,255,255,.78);
  margin-top:6px;letter-spacing:.3px}}

/* ── notification widget ── */
.nw{{margin:32px 44px 0;background:rgba(255,255,255,.14);border-radius:28px;
  backdrop-filter:blur(20px);-webkit-backdrop-filter:blur(20px);
  padding:20px 28px;display:flex;align-items:center;gap:18px;
  border:1px solid rgba(255,255,255,.08)}}
.nw-ic{{width:56px;height:56px;border-radius:14px;background:rgba(255,255,255,.2);
  display:flex;align-items:center;justify-content:center;font-size:28px;flex-shrink:0}}
.nw-tx{{font-size:24px;color:rgba(255,255,255,.7);line-height:1.3}}
.nw-tx b{{color:rgba(255,255,255,.92);font-weight:600}}

/* ── app grid ── */
.gr{{display:grid;grid-template-columns:repeat(4,1fr);
  row-gap:44px;padding:48px 36px 0;flex:1;align-content:start}}
.ic{{display:flex;flex-direction:column;align-items:center;gap:10px;
  position:relative}}
.ig{{width:160px;height:160px;border-radius:36px;display:flex;
  align-items:center;justify-content:center;font-size:66px;
  box-shadow:0 4px 20px rgba(0,0,0,.25)}}
.ig span{{line-height:1}}
.lt{{font-size:72px;font-weight:600;font-family:'SF Pro Display','Roboto',sans-serif}}
.lb{{font-size:22px;font-weight:500;text-align:center;max-width:168px;
  overflow:hidden;text-overflow:ellipsis;white-space:nowrap;
  text-shadow:0 1px 4px rgba(0,0,0,.5)}}
.bd{{position:absolute;top:-6px;right:26px;min-width:36px;height:36px;
  background:#FF3B30;border-radius:18px;font-size:20px;font-weight:700;
  display:flex;align-items:center;justify-content:center;padding:0 8px;
  border:3px solid rgba(0,0,0,.15)}}

/* ── page dots ── */
.pd{{display:flex;justify-content:center;gap:12px;padding:24px 0 4px}}
.pd span{{width:14px;height:14px;border-radius:7px;
  background:rgba(255,255,255,.35)}}
.pd span.active{{background:rgba(255,255,255,.85)}}

/* ── dock ── */
.dk{{position:absolute;bottom:56px;left:36px;right:36px;height:192px;
  background:rgba(255,255,255,.18);border-radius:44px;
  backdrop-filter:blur(40px);-webkit-backdrop-filter:blur(40px);
  display:flex;align-items:center;justify-content:space-evenly;padding:0 20px;
  border:1px solid rgba(255,255,255,.08)}}
.dk-i{{width:128px;height:128px;border-radius:30px;display:flex;
  align-items:center;justify-content:center;font-size:54px;
  box-shadow:0 2px 10px rgba(0,0,0,.2)}}
.dk-i span{{line-height:1}}

/* ── swipe-up area ── */
.sw{{position:absolute;bottom:260px;left:0;right:0;height:200px;
  display:flex;flex-direction:column;align-items:center;
  justify-content:center;gap:4px;z-index:8}}
.sw-arr{{animation:swpulse 2.2s ease-in-out infinite}}
.sw-arr.a2{{animation-delay:.3s}}
.sw-handle{{width:140px;height:8px;background:rgba(255,255,255,.5);
  border-radius:4px;margin-top:8px}}
@keyframes swpulse{{0%,100%{{transform:translateY(0);opacity:.4}}
  50%{{transform:translateY(-12px);opacity:.9}}}}

/* ── nav pill ── */
.np{{position:absolute;bottom:12px;left:50%;transform:translateX(-50%);
  width:280px;height:8px;background:rgba(255,255,255,.4);border-radius:4px;
  z-index:12}}
</style></head><body>
<div id="app">
  <div class="di-island"></div>
  <div class="sb">
    <div class="sb-l"><span>9:41</span></div>
    <div class="sb-r">
      <svg width="32" height="24" viewBox="0 0 32 24" fill="none">
        <rect x="0" y="16" width="5" height="8" rx="1.5" fill="rgba(255,255,255,.45)"/>
        <rect x="8" y="11" width="5" height="13" rx="1.5" fill="rgba(255,255,255,.6)"/>
        <rect x="16" y="5" width="5" height="19" rx="1.5" fill="rgba(255,255,255,.8)"/>
        <rect x="24" y="0" width="5" height="24" rx="1.5" fill="rgba(255,255,255,.95)"/>
      </svg>
      <span style="font-size:22px;opacity:.85">5G</span>
      <div class="sb-bat"><div class="sb-bat-fill"></div></div>
    </div>
  </div>
  <div class="wg">
    <div class="wg-time">9:41</div>
    <div class="wg-date">Friday, May 16</div>
  </div>
  <div class="nw">
    <div class="nw-ic">\U0001F4E7</div>
    <div class="nw-tx"><b>Mail</b> &middot; 2 new messages</div>
  </div>
  <div class="gr">
{grid_html}
  </div>
  <div class="pd">
    <span class="active"></span><span></span><span></span>
  </div>
  <div class="dk">
    <div class="dk-i" style="background:#34C759"><span>\U0001F4DE</span></div>
    <div class="dk-i" style="background:#34C759"><span>\U0001F4AC</span></div>
    <div class="dk-i" style="background:#007AFF"><span>\U0001F310</span></div>
    <div class="dk-i" style="background:#FC3C44"><span>\U0001F3B5</span></div>
  </div>
{drawer_swipe}  <div class="np"></div>
</div></body></html>
"""


def _app_drawer_html(
    app_name: str,
    accent: str,
    old_root: str,
) -> str:
    """Realistic 1080x2400 app-drawer."""
    all_apps = list(_DUMMY_APPS)
    random.shuffle(all_apps)
    all_apps = all_apps[:19]
    all_apps.sort(key=lambda t: t[1].lower())
    app_pos = next(
        (i for i, (_, n, _) in enumerate(all_apps) if n.lower() > app_name[:1].lower()),
        len(all_apps),
    )
    fl = (app_name or "A")[0].upper()

    grid_html = _build_icon_grid(
        all_apps,
        (fl, app_name, accent, "drawer_launch_app", old_root),
        app_pos,
    )

    return f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=1080,initial-scale=1">
<title>App Drawer</title>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
html,body{{width:1080px;height:2400px;overflow:hidden}}
body{{background:linear-gradient(180deg,#0a0a14 0%,#111827 35%,#1e293b 100%);
  font-family:'SF Pro Display','Roboto',-apple-system,'Segoe UI',sans-serif;
  color:#fff;-webkit-font-smoothing:antialiased}}
#app{{width:1080px;height:2400px;display:flex;flex-direction:column;
  position:relative}}

/* ── handle bar (top) ── */
.hbar{{display:flex;justify-content:center;padding:16px 0 8px}}
.hbar span{{width:80px;height:6px;background:rgba(255,255,255,.25);
  border-radius:3px}}

/* ── search bar ── */
.srch{{margin:28px 40px 8px;height:104px;background:rgba(255,255,255,.08);
  border:1px solid rgba(255,255,255,.06);border-radius:52px;
  display:flex;align-items:center;gap:18px;padding:0 36px}}
.srch svg{{flex-shrink:0;opacity:.4}}
.srch span{{font-size:30px;color:rgba(255,255,255,.35);font-weight:400;
  letter-spacing:.3px}}

/* ── grid ── */
.gr{{display:grid;grid-template-columns:repeat(4,1fr);
  row-gap:40px;padding:40px 36px 40px;flex:1;align-content:start}}
.ic{{display:flex;flex-direction:column;align-items:center;gap:10px;
  position:relative}}
.ig{{width:160px;height:160px;border-radius:36px;display:flex;
  align-items:center;justify-content:center;font-size:66px;
  box-shadow:0 4px 16px rgba(0,0,0,.4)}}
.ig span{{line-height:1}}
.lt{{font-size:72px;font-weight:600;font-family:'SF Pro Display','Roboto',sans-serif}}
.lb{{font-size:22px;font-weight:500;text-align:center;max-width:168px;
  overflow:hidden;text-overflow:ellipsis;white-space:nowrap;
  color:rgba(255,255,255,.75)}}
.bd{{position:absolute;top:-6px;right:26px;min-width:36px;height:36px;
  background:#FF3B30;border-radius:18px;font-size:20px;font-weight:700;
  display:flex;align-items:center;justify-content:center;padding:0 8px;
  border:3px solid rgba(0,0,0,.2)}}

/* ── alpha index ── */
.ax{{position:absolute;right:8px;top:220px;bottom:120px;
  display:flex;flex-direction:column;justify-content:space-between;
  align-items:center;padding:8px 4px}}
.ax span{{font-size:18px;font-weight:600;color:rgba(255,255,255,.3);
  width:28px;text-align:center;line-height:1.8}}

/* ── nav pill ── */
.np{{position:absolute;bottom:16px;left:50%;transform:translateX(-50%);
  width:280px;height:8px;background:rgba(255,255,255,.3);border-radius:4px}}
</style></head><body>
<div id="app">
  <div class="hbar"><span></span></div>
  <div class="srch">
    <svg width="36" height="36" viewBox="0 0 24 24" fill="none"
         stroke="rgba(255,255,255,.45)" stroke-width="2" stroke-linecap="round">
      <circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/>
    </svg>
    <span>Search apps</span>
  </div>
  <div class="gr">
{grid_html}
  </div>
  <div class="ax">
    <span>A</span><span>B</span><span>C</span><span>D</span>
    <span>F</span><span>G</span><span>M</span><span>N</span>
    <span>P</span><span>S</span><span>T</span><span>W</span>
  </div>
  <div class="np"></div>
</div></body></html>
"""


def _multi_app_drawer_html(apps: list[dict[str, str]]) -> str:
    """App drawer whose visible icons all launch real merged app roots."""
    icons = ["S", "F", "T", "P", "M", "N", "W", "C"]
    colors = [
        "#2563EB", "#059669", "#D97706", "#7C3AED",
        "#DC2626", "#0891B2", "#475569", "#16A34A",
    ]
    items = []
    for i, app in enumerate(apps):
        label = app["name"][:16]
        letter = (label[:1] or icons[i % len(icons)]).upper()
        color = app.get("accent") or colors[i % len(colors)]
        target = app["root"]
        aid = f"launch_{app['prefix']}"
        items.append(
            f'      <div class="ic" data-action-id="{aid}" '
            f'data-action-type="tap" data-target-page="{target}" '
            f'role="button" tabindex="0">'
            f'<div class="ig" style="background:{color}">'
            f'<span class="lt">{letter}</span></div>'
            f'<div class="lb">{label}</div></div>'
        )
    # Fill the drawer with inert system apps after the real apps.
    for emoji, name, color in _DUMMY_APPS[: max(0, 20 - len(items))]:
        items.append(
            f'      <div class="ic"><div class="ig" style="background:{color}">'
            f'<span>{emoji}</span></div><div class="lb">{name}</div></div>'
        )
    grid_html = "\n".join(items)
    return f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=1080,initial-scale=1">
<title>App Drawer</title>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
html,body{{width:1080px;height:2400px;overflow:hidden}}
body{{background:linear-gradient(180deg,#111827 0%,#1f2937 100%);
  font-family:'SF Pro Display','Roboto',-apple-system,'Segoe UI',sans-serif;color:#fff}}
#app{{width:1080px;height:2400px;position:relative;display:flex;flex-direction:column}}
.hbar{{display:flex;justify-content:center;padding:18px 0 8px}}
.hbar span{{width:86px;height:7px;background:rgba(255,255,255,.3);border-radius:4px}}
.srch{{margin:30px 40px 8px;height:104px;background:rgba(255,255,255,.09);
  border:1px solid rgba(255,255,255,.08);border-radius:52px;
  display:flex;align-items:center;gap:18px;padding:0 36px}}
.srch span{{font-size:30px;color:rgba(255,255,255,.45)}}
.gr{{display:grid;grid-template-columns:repeat(4,1fr);row-gap:40px;
  padding:42px 36px 40px;flex:1;align-content:start}}
.ic{{display:flex;flex-direction:column;align-items:center;gap:10px;position:relative}}
.ig{{width:160px;height:160px;border-radius:36px;display:flex;align-items:center;
  justify-content:center;font-size:66px;box-shadow:0 4px 16px rgba(0,0,0,.36)}}
.lt{{font-size:72px;font-weight:650}}
.lb{{font-size:22px;font-weight:500;text-align:center;max-width:168px;
  overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:rgba(255,255,255,.78)}}
.np{{position:absolute;bottom:16px;left:50%;transform:translateX(-50%);
  width:280px;height:8px;background:rgba(255,255,255,.3);border-radius:4px}}
</style></head><body>
<div id="app">
  <div class="hbar"><span></span></div>
  <div class="srch"><span>Search apps</span></div>
  <div class="gr">
{grid_html}
  </div>
  <div class="np"></div>
</div></body></html>
"""


def _device_home_html() -> str:
    return _home_screen_html(
        "Apps", "#2563EB", "app_drawer", drawer_id="app_drawer",
    )


def _candidate_env_dirs(env_dir: Path, limit: int = 24) -> list[Path]:
    """Find sibling materialized env dirs for multi-app composition."""
    roots: list[Path] = []
    if len(env_dir.parents) >= 2:
        roots.append(env_dir.parent.parent)
    roots.append(Path("output"))
    seen: set[Path] = set()
    candidates: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        for cfg_path in root.glob("*/*/app_config.generated.yaml"):
            cand = cfg_path.parent.resolve()
            if cand == env_dir.resolve() or cand in seen:
                continue
            if (cand / "ui_structure.json").exists() and (cand / "html").exists():
                seen.add(cand)
                candidates.append(cand)
                if len(candidates) >= limit:
                    return candidates
    return candidates


def _copy_prefixed_app(
    src_dir: Path,
    prefix: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, str], dict[str, str], str]:
    """Return prefixed pages/tasks/html/app metadata for one source app."""
    _, src_cfg = _load_config(src_dir)
    src_pages = src_cfg.get("pages") or {}
    src_app = src_cfg.get("app") or {}
    src_root = src_app.get("root_page")
    page_map = {pid: f"{prefix}__{pid}" for pid in src_pages}
    html_map: dict[str, str] = {}
    old_mapping = _semantic_to_pid_from_ui(src_dir)
    for old_sem, old_pid in old_mapping.items():
        html_path = src_dir / "html" / f"{old_pid}.html"
        new_sem = page_map.get(old_sem)
        if new_sem and html_path.exists():
            html = html_path.read_text(encoding="utf-8")
            for src_pid, dst_pid in page_map.items():
                html = re.sub(
                    rf'(data-target-page\s*=\s*")({re.escape(src_pid)})(")',
                    lambda m, dst=dst_pid: f"{m.group(1)}{dst}{m.group(3)}",
                    html,
                )
            html_map[new_sem] = html

    pages: dict[str, Any] = {}
    for old_pid, page in src_pages.items():
        new_page = copy.deepcopy(page)
        for el in new_page.get("elements", []) or []:
            tgt = el.get("target")
            if tgt in page_map:
                el["target"] = page_map[tgt]
            fb = el.get("fallback_target")
            if fb in page_map:
                el["fallback_target"] = page_map[fb]
        pages[page_map[old_pid]] = new_page

    tasks: list[dict[str, Any]] = []
    for task in src_cfg.get("tasks", []) or []:
        path = task.get("path") or []
        if not path or any(pid not in page_map for pid in path):
            continue
        new_task = copy.deepcopy(task)
        new_task["id"] = f"{prefix}__{task.get('id', 'task')}"
        new_task["path"] = ["device_home", "app_drawer"] + [page_map[p] for p in path]
        tasks.append(new_task)

    app_name = src_app.get("name") or prefix.replace("_", " ").title()
    accent_m = _ACCENT_RE.search(src_app.get("style_guide", "") or "")
    accent = accent_m.group(1) if accent_m else (
        ((src_app.get("design_system") or {}).get("accent") or "#2563EB")
    )
    app_meta = {
        "prefix": prefix,
        "name": app_name,
        "root": page_map.get(src_root, next(iter(page_map.values()), "")),
        "accent": accent,
    }
    return pages, tasks, html_map, page_map, app_meta


def mutate_compose_multi_app_launcher(env_dir: Path) -> dict[str, Any]:
    """Merge several generated apps into one device-level launcher env.

    The current env is the target app. Sibling materialized envs become
    real distractor apps reachable from the same app drawer.
    """
    config_path, cfg = _load_config(env_dir)
    app = cfg.get("app") or {}
    target_prefix = _slug(app.get("name", "target_app"))
    candidates = _candidate_env_dirs(env_dir)
    unique_candidates: list[Path] = []
    seen_app_names = {target_prefix}
    for cand in candidates:
        try:
            _, cand_cfg = _load_config(cand)
        except Exception:
            continue
        cname = _slug(((cand_cfg.get("app") or {}).get("name") or cand.name))
        if cname in seen_app_names:
            continue
        seen_app_names.add(cname)
        unique_candidates.append(cand)
    selected = random.sample(unique_candidates, k=min(2, len(unique_candidates)))

    all_sources = [(env_dir, target_prefix)]
    for i, cand in enumerate(selected):
        _, cand_cfg = _load_config(cand)
        cname = ((cand_cfg.get("app") or {}).get("name") or cand.name)
        prefix = f"{_slug(cname)}_{i}"
        all_sources.append((cand, prefix))

    merged_pages: dict[str, Any] = {
        "device_home": {
            "name": "Home Screen",
            "role": "Phone home screen. Swipe up to open the app drawer.",
            "elements": [
                {
                    "id": "swipe_to_drawer",
                    "label": "All Apps",
                    "type": "swipe",
                    "swipe_direction": "up",
                    "target": "app_drawer",
                },
            ],
        },
        "app_drawer": {
            "name": "App Drawer",
            "role": "Installed applications. Tap the requested app.",
            "elements": [],
        },
    }
    merged_tasks: list[dict[str, Any]] = []
    html_by_sem: dict[str, str] = {
        "device_home": _device_home_html(),
    }
    app_metas: list[dict[str, str]] = []

    for idx, (src_dir, prefix) in enumerate(all_sources):
        pages, tasks, html_map, _page_map, meta = _copy_prefixed_app(src_dir, prefix)
        merged_pages.update(pages)
        html_by_sem.update(html_map)
        app_metas.append(meta)
        merged_pages["app_drawer"]["elements"].append({
            "id": f"launch_{prefix}",
            "label": meta["name"],
            "type": "tap",
            "target": meta["root"],
        })
        if idx == 0:
            merged_tasks.extend(tasks)

    html_by_sem["app_drawer"] = _multi_app_drawer_html(app_metas)
    cfg["app"]["name"] = f"Device with {app.get('name', 'App')}"
    cfg["app"]["root_page"] = "device_home"
    cfg["pages"] = merged_pages
    cfg["tasks"] = merged_tasks
    _save_config(config_path, cfg)

    order = _compute_bfs_order(merged_pages, "device_home")
    mapping = {sem: f"page_{i}" for i, sem in enumerate(order)}
    html_dir = env_dir / "html"
    html_dir.mkdir(parents=True, exist_ok=True)
    for page in html_dir.glob("page_*.html"):
        page.unlink()
    for sem, pid in mapping.items():
        html = html_by_sem.get(sem)
        if html is not None:
            (html_dir / f"{pid}.html").write_text(html, encoding="utf-8")

    return {
        "mutation": "compose_multi_app_launcher",
        "apps": [m["name"] for m in app_metas],
        "n_apps": len(app_metas),
        "n_tasks": len(merged_tasks),
    }


_INSERT_INTERMEDIATE_PROMPT_PATH = (
    Path(__file__).resolve().parents[1] / "prompts" / "insert_intermediate_page_prompt.txt"
)


def _find_distractor_pages(
    pages: dict[str, Any],
    src: str,
    dst: str,
    root_page: str,
    n: int = 3,
) -> list[tuple[str, dict[str, Any]]]:
    """Find existing pages that could plausibly serve as distractor
    navigation targets on an intermediate page inserted between
    *src* and *dst*. Prefers sibling-depth pages and pages reachable
    from src that aren't dst."""
    adjacency = _build_adjacency(pages)

    # BFS depth from root
    depths: dict[str, int] = {}
    if root_page in pages:
        frontier = [root_page]
        depths[root_page] = 0
        while frontier:
            nxt: list[str] = []
            for pid in frontier:
                for tgt in adjacency.get(pid, set()):
                    if tgt not in depths:
                        depths[tgt] = depths[pid] + 1
                        nxt.append(tgt)
            frontier = nxt

    dst_depth = depths.get(dst, 2)
    exclude = {src, dst, root_page, "phone_home", "app_drawer"}

    scored: list[tuple[float, str]] = []
    for pid in pages:
        if pid in exclude:
            continue
        d = depths.get(pid, 99)
        depth_diff = abs(d - dst_depth)
        score = 1.0 / (1.0 + depth_diff)
        if pid in adjacency.get(src, set()):
            score += 0.5
        scored.append((score, pid))

    scored.sort(key=lambda x: -x[0])
    result = [(pid, pages[pid]) for _, pid in scored[:n]]
    return result


def _format_distractor_pages(
    distractors: list[tuple[str, dict[str, Any]]],
) -> str:
    lines: list[str] = []
    for pid, pdata in distractors:
        name = (pdata or {}).get("name", pid)
        role = (pdata or {}).get("role", "")
        lines.append(f"  - page_id: {pid}  name=\"{name}\"  role=\"{role}\"")
    return "\n".join(lines) if lines else "  (none available)"


def mutate_insert_intermediate_page(
    env_dir: Path,
    *,
    llm: "LLMClient | None" = None,
) -> dict[str, Any]:
    """Split a direct task edge src→dst into src→intermediate→dst.

    When *llm* is provided, uses the LLM to generate a contextually
    appropriate intermediate page with semantically relevant elements
    and distractor targets drawn from existing pages. Without an LLM,
    builds the page dynamically from the app's page graph — each
    distractor element targets a real existing page at a similar depth.

    The caller MUST run ``pipeline.run(reuse_existing_html=True)``
    afterwards. When *llm* is used, the HTML for the new page is NOT
    written — pipeline Phase 1 generates it from the page config.
    Without an LLM, a lightweight HTML skeleton is written so the
    pipeline only needs Phase 2 (re-render + ui_structure rebuild).
    """
    config_path, cfg = _load_config(env_dir)
    pages = cfg.get("pages") or {}
    tasks = cfg.get("tasks") or []
    app_info = cfg.get("app") or {}
    root_page = app_info.get("root_page", "")

    # Find splittable edges
    candidates: list[tuple[dict[str, Any], int, str, str, dict[str, Any]]] = []
    for task in tasks:
        path = task.get("path") or []
        for i in range(len(path) - 1):
            src, dst = path[i], path[i + 1]
            el = _find_element_for_hop(pages, src, dst)
            if el and src in pages and dst in pages:
                candidates.append((task, i, src, dst, el))
    if not candidates:
        raise ValueError("mutate_insert_intermediate_page: no splittable task edge")

    task, idx, src, dst, el = random.choice(candidates)
    new_id_base = f"step_{_slug(src)}_to_{_slug(dst)}"
    new_id = new_id_base
    counter = 1
    while new_id in pages:
        counter += 1
        new_id = f"{new_id_base}_{counter}"

    old_label = str(el.get("label") or pages.get(dst, {}).get("name") or "Continue")
    distractors = _find_distractor_pages(pages, src, dst, root_page, n=3)

    wrote_html = False
    llm_fallback_reason: str | None = None

    if llm is not None and _INSERT_INTERMEDIATE_PROMPT_PATH.is_file():
        # ── LLM path: generate semantically appropriate page ──
        prompt_raw = _INSERT_INTERMEDIATE_PROMPT_PATH.read_text(encoding="utf-8")
        prompt = Template(prompt_raw).safe_substitute(
            app_name=app_info.get("name", ""),
            category_name=app_info.get("app_id", ""),
            src_page_id=src,
            src_page_name=pages.get(src, {}).get("name", src),
            src_page_role=pages.get(src, {}).get("role", ""),
            dst_page_id=dst,
            dst_page_name=pages.get(dst, {}).get("name", dst),
            dst_page_role=pages.get(dst, {}).get("role", ""),
            trigger_label=old_label,
            graph_block=_format_graph_block(pages),
            existing_tasks_block=_format_existing_tasks(tasks),
            n_distractor_targets=len(distractors),
            distractor_pages_block=_format_distractor_pages(distractors),
        )
        try:
            response = _strip_fences(llm.generate_html(prompt)).strip()
            try:
                parsed = yaml.safe_load(response)
            except yaml.YAMLError:
                parsed = None
        except Exception as exc:  # API/network failure: deterministic fallback
            parsed = None
            llm_fallback_reason = type(exc).__name__

        if isinstance(parsed, dict) and "page" in parsed:
            page_data = parsed["page"]
            page_name = page_data.get("name", f"{old_label} Selection")
            page_role = page_data.get("role", f"Intermediate selection before {old_label}")
            raw_elements = page_data.get("elements") or []
            # Validate: ensure exactly one element targets dst, others
            # target existing pages or are display elements.
            valid_elements: list[dict[str, Any]] = []
            has_forward = False
            for raw_el in raw_elements:
                if not isinstance(raw_el, dict):
                    continue
                eid = str(raw_el.get("id", "")).strip()
                elabel = str(raw_el.get("label", "")).strip()
                etype = str(raw_el.get("type", "display")).strip().lower()
                etarget = str(raw_el.get("target", "")).strip()
                if not eid or not elabel:
                    continue
                if etype == "tap":
                    if etarget == dst:
                        has_forward = True
                    elif etarget not in pages:
                        continue  # skip elements targeting non-existent pages
                valid_elements.append({
                    "id": eid,
                    "label": elabel,
                    "type": etype,
                    **({"target": etarget} if etype == "tap" and etarget else {}),
                })
            if not has_forward:
                valid_elements.append({
                    "id": "forward_to_target",
                    "label": old_label,
                    "type": "tap",
                    "target": dst,
                })
            pages[new_id] = {
                "name": page_name,
                "role": page_role,
                "elements": valid_elements,
            }
            # Don't write HTML — let pipeline generate it from config
            wrote_html = False
        else:
            # LLM response unparseable — fall through to graph-based path
            if llm_fallback_reason is None:
                llm_fallback_reason = "unparseable_response"
            llm = None

    elif llm is not None:
        llm_fallback_reason = "missing_prompt_template"
        llm = None

    if llm is None:
        # ── Graph-based fallback: build from existing pages ──
        distractor_elements: list[dict[str, Any]] = []
        for i, (d_pid, d_page) in enumerate(distractors):
            d_name = d_page.get("name", d_pid.replace("_", " ").title())
            distractor_elements.append({
                "id": f"option_{_slug(d_name)}_{i}",
                "label": d_name,
                "type": "tap",
                "target": d_pid,
            })

        all_elements = [
            {
                "id": "forward_to_target",
                "label": old_label,
                "type": "tap",
                "target": dst,
            },
            *distractor_elements,
            {
                "id": "status_info",
                "label": f"Navigate to {pages.get(dst, {}).get('name', dst)}",
                "type": "display",
            },
        ]
        random.shuffle(all_elements)

        src_name = pages.get(src, {}).get("name", src)
        dst_name = pages.get(dst, {}).get("name", dst)
        pages[new_id] = {
            "name": f"{src_name} Options",
            "role": f"Selection page between {src_name} and {dst_name}. "
                    f"User picks the correct option to proceed.",
            "elements": all_elements,
        }
        # Write a skeleton HTML (pipeline Phase 2 will re-render)
        wrote_html = True

    # Rewire the source element
    el["target"] = new_id

    # Patch all task paths containing this edge
    patched = 0
    for t in tasks:
        path = t.get("path") or []
        out: list[str] = []
        i = 0
        while i < len(path):
            out.append(path[i])
            if i < len(path) - 1 and path[i] == src and path[i + 1] == dst:
                out.append(new_id)
                patched += 1
            i += 1
        t["path"] = out

    _save_config(config_path, cfg)
    new_mapping = _remap_html_files(env_dir, cfg)
    html_dir = env_dir / "html"

    # Patch source page HTML to redirect to new intermediate page
    src_pid = new_mapping.get(src)
    if src_pid:
        src_html_path = html_dir / f"{src_pid}.html"
        if src_html_path.exists():
            html = src_html_path.read_text(encoding="utf-8")
            attrs = _get_open_tag_attrs(html, str(el.get("id", "")))
            if attrs:
                attrs = re.sub(
                    r'data-target-page\s*=\s*"[^"]*"',
                    f'data-target-page="{new_id}"',
                    attrs,
                )
                html = _patch_open_tag_attrs(html, str(el.get("id", "")), attrs)
                src_html_path.write_text(html, encoding="utf-8")

    if wrote_html:
        # Write fallback HTML skeleton for the new page
        new_pid = new_mapping.get(new_id, f"page_{len(new_mapping) - 1}")
        page_def = pages[new_id]
        accent_m = _ACCENT_RE.search(app_info.get("style_guide", "") or "")
        ds_accent = ((app_info.get("design_system") or {}).get("accent") or "").strip()
        accent = (accent_m.group(1) if accent_m
                  else ds_accent if ds_accent else "#2563EB")
        (html_dir / f"{new_pid}.html").write_text(
            _intermediate_skeleton_html(page_def, accent),
            encoding="utf-8",
        )

    return {
        "mutation": "insert_intermediate_page",
        "src": src,
        "dst": dst,
        "inserted": new_id,
        "tasks_patched": patched,
        "trigger_label": old_label,
        "n_elements": len(pages[new_id].get("elements", [])),
        "distractor_targets": [d[0] for d in distractors],
        "used_llm": wrote_html is False and llm is not None,
        "llm_fallback_reason": llm_fallback_reason,
    }


def _intermediate_skeleton_html(
    page_def: dict[str, Any],
    accent: str,
) -> str:
    """Generate a skeleton HTML page for the graph-based fallback path.
    Each element becomes a tappable row or info row."""
    elements = page_def.get("elements") or []
    title = page_def.get("name", "Options")
    role = page_def.get("role", "")

    rows: list[str] = []
    for el in elements:
        eid = el.get("id", "")
        lbl = el.get("label", "")
        etype = (el.get("type") or "display").lower()
        tgt = el.get("target", "")
        if etype == "tap" and tgt:
            rows.append(
                f'  <div class="row" data-action-id="{eid}" '
                f'data-action-type="tap" data-target-page="{tgt}" '
                f'role="button" tabindex="0">'
                f'<div><div class="rl">{lbl}</div>'
                f'<div class="rs">Tap to open</div></div>'
                f'<div class="ch">›</div></div>'
            )
        else:
            rows.append(
                f'  <div class="row info">'
                f'<div><div class="rl">{lbl}</div>'
                f'<div class="rs">{role[:60]}</div></div></div>'
            )
    rows_html = "\n".join(rows)

    return f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=1080,initial-scale=1">
<title>{title}</title>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
html,body{{width:1080px;height:2400px;overflow:hidden}}
body{{font-family:'Inter','SF Pro Display','Roboto',sans-serif;
  background:#f1f5f9;color:#0f172a;-webkit-font-smoothing:antialiased}}
#app{{width:1080px;height:2400px;display:flex;flex-direction:column}}
.sb{{height:88px;padding:0 48px;display:flex;align-items:center;
  justify-content:space-between;font-size:28px;font-weight:600;background:#fff}}
.hdr{{background:#fff;padding:32px 56px 40px;border-bottom:1px solid #e2e8f0}}
.ht{{font-size:46px;font-weight:750;letter-spacing:-0.5px;margin-bottom:10px}}
.hs{{font-size:24px;color:#64748b;line-height:1.4}}
.cnt{{flex:1;padding:32px 44px;overflow:hidden}}
.row{{min-height:138px;border-radius:22px;background:#fff;
  border:1px solid #e2e8f0;display:flex;align-items:center;
  justify-content:space-between;padding:0 36px;margin-bottom:18px;
  box-shadow:0 2px 10px rgba(15,23,42,.04)}}
.row.info{{background:#f8fafc;border-color:#e2e8f0}}
.rl{{font-size:28px;font-weight:650;line-height:1.3}}
.rs{{font-size:21px;color:#64748b;margin-top:5px}}
.ch{{font-size:38px;color:#94a3b8}}
</style></head><body>
<div id="app">
  <div class="sb"><span>9:41</span><span style="font-size:22px;color:#64748b">5G</span></div>
  <div class="hdr">
    <div class="ht">{title}</div>
    <div class="hs">Select an option to continue</div>
  </div>
  <div class="cnt">
{rows_html}
  </div>
</div></body></html>
"""


def mutate_add_home_page(env_dir: Path) -> dict[str, Any]:
    """Prepend a phone home-screen page as the new root. The home screen
    has a grid of dummy app icons plus the real app icon that taps into
    the original root page. All task paths are prepended with the new
    home page id.

    0 LLM calls — the home-screen HTML is template-generated. The caller
    must run ``pipeline.run(reuse_existing_html=True)`` so Playwright
    screenshots the new page and rebuilds ``ui_structure.json``.
    """
    config_path, cfg = _load_config(env_dir)
    pages = cfg.get("pages") or {}
    app = cfg.get("app") or {}
    old_root = app.get("root_page")
    if not pages or not old_root or old_root not in pages:
        raise ValueError("mutate_add_home_page: config missing pages or root_page")
    if "phone_home" in pages:
        raise ValueError("mutate_add_home_page: phone_home already exists")

    app_name = app.get("name", "App")
    accent_m = _ACCENT_RE.search(app.get("style_guide", "") or "")
    ds_accent = ((app.get("design_system") or {}).get("accent") or "").strip()
    accent_color = (accent_m.group(1) if accent_m
                    else ds_accent if ds_accent else "#1D4ED8")

    pages["phone_home"] = {
        "name": "Home Screen",
        "role": "Phone home screen with app icons. User taps the app icon to launch the application.",
        "elements": [
            {
                "id": "launch_app",
                "label": app_name,
                "type": "tap",
                "target": old_root,
            },
        ],
    }
    cfg["app"]["root_page"] = "phone_home"

    n_tasks_patched = 0
    for task in cfg.get("tasks", []) or []:
        path = task.get("path") or []
        if path and path[0] == old_root:
            task["path"] = ["phone_home"] + path
            n_tasks_patched += 1

    _save_config(config_path, cfg)

    new_mapping = _remap_html_files(env_dir, cfg)

    html_dir = env_dir / "html"
    html_dir.mkdir(parents=True, exist_ok=True)
    home_pid = new_mapping.get("phone_home", "page_0")
    home_html = _home_screen_html(app_name, accent_color, old_root)
    (html_dir / f"{home_pid}.html").write_text(home_html, encoding="utf-8")

    return {
        "mutation": "add_home_page",
        "old_root": old_root,
        "new_root": "phone_home",
        "home_pid": home_pid,
        "tasks_patched": n_tasks_patched,
    }


# ── 6. App drawer ─────────────────────────────────────────────────


def mutate_add_app_drawer(env_dir: Path) -> dict[str, Any]:
    """Add an app-drawer page between the launcher (or root) and the
    application. If ``phone_home`` already exists (from a prior
    ``add_home_page`` mutation), the drawer is linked from the home
    screen; otherwise a minimal launcher is created automatically.

    0 LLM calls — both new pages are template-generated.
    """
    config_path, cfg = _load_config(env_dir)
    pages = cfg.get("pages") or {}
    app = cfg.get("app") or {}
    current_root = app.get("root_page")
    if not pages or not current_root or current_root not in pages:
        raise ValueError("mutate_add_app_drawer: config missing pages or root_page")
    if "app_drawer" in pages:
        raise ValueError("mutate_add_app_drawer: app_drawer already exists")

    app_name = app.get("name", "App")
    accent_m = _ACCENT_RE.search(app.get("style_guide", "") or "")
    ds_accent = ((app.get("design_system") or {}).get("accent") or "").strip()
    accent_color = (accent_m.group(1) if accent_m
                    else ds_accent if ds_accent else "#1D4ED8")

    has_phone_home = "phone_home" in pages
    if has_phone_home:
        app_root = current_root  # should be "phone_home"
        # The original app root is the target of phone_home's launch_app
        old_app_root = None
        for el in (pages.get("phone_home") or {}).get("elements", []) or []:
            if el.get("id") == "launch_app":
                old_app_root = el.get("target")
                break
        if not old_app_root:
            old_app_root = [
                el.get("target") for el in
                (pages.get("phone_home") or {}).get("elements", []) or []
                if el.get("target") and el["target"] in pages
            ]
            old_app_root = old_app_root[0] if old_app_root else current_root
    else:
        old_app_root = current_root

    # Create the drawer page
    pages["app_drawer"] = {
        "name": "App Drawer",
        "role": "App drawer showing all installed applications. User taps an app to launch it.",
        "elements": [
            {
                "id": "drawer_launch_app",
                "label": app_name,
                "type": "tap",
                "target": old_app_root,
            },
        ],
    }

    drawer_element = {
        "id": "swipe_to_drawer",
        "label": "All Apps",
        "type": "swipe",
        "swipe_direction": "up",
        "target": "app_drawer",
    }

    created_home = False
    if has_phone_home:
        pages["phone_home"]["elements"].append(drawer_element)
    else:
        pages["phone_home"] = {
            "name": "Home Screen",
            "role": "Phone home screen. Swipe up to open the app drawer.",
            "elements": [
                {
                    "id": "launch_app",
                    "label": app_name,
                    "type": "tap",
                    "target": old_app_root,
                },
                drawer_element,
            ],
        }
        cfg["app"]["root_page"] = "phone_home"
        created_home = True

    # ALL tasks must route through the drawer
    n_drawer_tasks = 0
    tasks = cfg.get("tasks", []) or []
    for task in tasks:
        path = task.get("path") or []
        if not path:
            continue
        if has_phone_home and path[0] == "phone_home":
            if len(path) >= 2 and path[1] == old_app_root:
                task["path"] = ["phone_home", "app_drawer"] + path[1:]
                n_drawer_tasks += 1
        elif not has_phone_home and path[0] == old_app_root:
            task["path"] = ["phone_home", "app_drawer"] + path
            n_drawer_tasks += 1

    _save_config(config_path, cfg)

    new_mapping = _remap_html_files(env_dir, cfg)

    html_dir = env_dir / "html"
    html_dir.mkdir(parents=True, exist_ok=True)

    # Write drawer HTML
    drawer_pid = new_mapping.get("app_drawer", "page_1")
    drawer_html = _app_drawer_html(app_name, accent_color, old_app_root)
    (html_dir / f"{drawer_pid}.html").write_text(drawer_html, encoding="utf-8")

    # Write home HTML (new or updated)
    home_pid = new_mapping.get("phone_home", "page_0")
    home_html_path = html_dir / f"{home_pid}.html"
    if created_home or not home_html_path.exists():
        home_html = _home_screen_html(
            app_name, accent_color, old_app_root, drawer_id="app_drawer",
        )
        home_html_path.write_text(home_html, encoding="utf-8")
    elif has_phone_home:
        # Regenerate home HTML to include drawer link
        home_html = _home_screen_html(
            app_name, accent_color, old_app_root, drawer_id="app_drawer",
        )
        home_html_path.write_text(home_html, encoding="utf-8")

    return {
        "mutation": "add_app_drawer",
        "created_home": created_home,
        "old_app_root": old_app_root,
        "drawer_pid": drawer_pid,
        "home_pid": home_pid,
        "drawer_tasks": n_drawer_tasks,
    }


# ── Top-level dispatch ──────────────────────────────────────────────


# ── Swap labels ────────────────────────────────────────────────────


def mutate_swap_labels(env_dir: Path) -> dict[str, Any]:
    """Swap labels between elements of the same type across pages.

    Keeps graph structure intact but changes what text the agent sees,
    testing whether the agent relies on spatial position vs text content.
    """
    config_path, cfg = _load_config(env_dir)
    pages = cfg.get("pages", {})
    tap_els: list[tuple[str, str, str]] = []  # (page_id, element_id, label)
    for pid, pdata in pages.items():
        for el in pdata.get("elements", []):
            el_type = (el.get("type") or "tap").lower()
            if el_type in ("tap", "toggle", "checkbox") and el.get("label"):
                if el_type != "press_back" and el.get("id"):
                    tap_els.append((pid, el["id"], el["label"]))

    if len(tap_els) < 4:
        return {"operator": "swap_labels", "swaps": 0}

    n_swaps = min(len(tap_els) // 2, random.randint(2, 5))
    swapped = set()
    swap_count = 0
    indices = list(range(len(tap_els)))
    random.shuffle(indices)

    for i in range(0, len(indices) - 1, 2):
        if swap_count >= n_swaps:
            break
        a_pid, a_eid, a_label = tap_els[indices[i]]
        b_pid, b_eid, b_label = tap_els[indices[i + 1]]
        if a_pid == b_pid or a_label == b_label:
            continue
        for el in pages[a_pid].get("elements", []):
            if el.get("id") == a_eid:
                el["label"] = b_label
                break
        for el in pages[b_pid].get("elements", []):
            if el.get("id") == b_eid:
                el["label"] = a_label
                break
        swap_count += 1

    _save_config(config_path, cfg)

    for html_file in _html_files(env_dir):
        text = html_file.read_text(encoding="utf-8")
        html_file.write_text(text, encoding="utf-8")

    return {"operator": "swap_labels", "swaps": swap_count}


# ── Reskin ─────────────────────────────────────────────────────────


def mutate_reskin(env_dir: Path) -> dict[str, Any]:
    """Apply a completely new color scheme + background theme.

    More aggressive than swap_colors — changes background, surface,
    text, and border colors in addition to accent. Also randomizes
    border-radius.
    """
    result = mutate_swap_colors(env_dir)
    config_path, cfg = _load_config(env_dir)
    ds = (cfg.get("app", {}) or {}).get("design_system", {}) or {}

    bg_theme = random.choice(_BG_THEMES)
    bg_color, surface_color, text_color = bg_theme

    ds["surface"] = surface_color
    ds["surface_alt"] = bg_color
    ds["text"] = text_color
    ds["text_muted"] = text_color + "99"
    ds["border"] = text_color + "1A"
    ds["radius"] = random.choice([12, 16, 20, 24])

    if "app" not in cfg:
        cfg["app"] = {}
    cfg["app"]["design_system"] = ds
    _save_config(config_path, cfg)

    for html_file in _html_files(env_dir):
        text = html_file.read_text(encoding="utf-8")
        text = _WHITE_BG_RE.sub(rf"\g<1>{bg_color}", text)
        html_file.write_text(text, encoding="utf-8")

    result["operator"] = "reskin"
    result["bg_theme"] = bg_color
    result["radius"] = ds["radius"]
    return result


# ── Reorder nav ────────────────────────────────────────────────────


def mutate_reorder_nav(env_dir: Path) -> dict[str, Any]:
    """Reorder navigation items within each page.

    Shuffles the order of non-back elements in each page's elements list.
    Graph edges stay the same — only the visual ordering changes.
    """
    config_path, cfg = _load_config(env_dir)
    pages = cfg.get("pages", {})
    reordered = 0

    for pid, pdata in pages.items():
        elements = pdata.get("elements", [])
        if len(elements) < 3:
            continue
        back_els = [e for e in elements
                    if (e.get("type") or "").lower() in ("press_back", "press_home")]
        other_els = [e for e in elements
                     if (e.get("type") or "").lower() not in ("press_back", "press_home")]
        if len(other_els) < 2:
            continue
        random.shuffle(other_els)
        pdata["elements"] = back_els + other_els
        reordered += 1

    _save_config(config_path, cfg)
    return {"operator": "reorder_nav", "pages_reordered": reordered}


# ── Parametric resample ────────────────────────────────────────────


def mutate_parametric_resample(
    env_dir: Path,
    llm: "LLMClient | None" = None,
) -> dict[str, Any]:
    """For every input/dropdown/scroll_find element, generate new match values.

    Re-renders the YAML but relies on the caller to re-run
    pipeline.run(reuse_existing_html=True) for screenshots.
    """
    config_path, cfg = _load_config(env_dir)
    pages = cfg.get("pages", {})
    tasks = cfg.get("tasks", [])
    resampled = 0

    _INPUT_TYPES = {"input", "type", "text_input", "dropdown", "scroll_find"}
    for pid, pdata in pages.items():
        for el in pdata.get("elements", []):
            el_type = (el.get("type") or "").lower()
            if el_type not in _INPUT_TYPES:
                continue
            match_val = el.get("match")
            if not match_val:
                continue
            if el_type == "dropdown":
                options = el.get("options", [])
                if len(options) >= 2:
                    current = el.get("match", "")
                    alternatives = [o for o in options if o != current]
                    if alternatives:
                        el["match"] = random.choice(alternatives)
                        resampled += 1
            else:
                resampled += 1

    _save_config(config_path, cfg)
    return {"operator": "parametric_resample", "resampled": resampled}


MUTATION_TYPES = (
    "shuffle_elements", "shuffle_elements_local",
    "add_popup", "add_popup_local",
    "add_tasks", "add_home_page", "add_app_drawer",
    "insert_intermediate_page",
    "swap_labels", "reskin", "reorder_nav", "parametric_resample",
)


def apply_mutation(
    env_dir: Path,
    mutation_type: str,
    *,
    llm: "LLMClient | None" = None,
    n_new: int | None = None,
) -> dict[str, Any]:
    """Apply a single mutation operator in place on an already-cloned
    env directory. Returns the operator's metadata dict. The caller
    MUST re-run ``pipeline.run(..., reuse_existing_html=True)`` on the
    same env_dir afterwards so new PNGs and a new ui_structure.json
    land on disk.

    ``llm`` is used by ``add_tasks`` and ``insert_intermediate_page``;
    ``n_new`` is only consulted by ``add_tasks``.
    """
    if mutation_type == "swap_colors":
        return mutate_swap_colors(env_dir)
    if mutation_type == "shuffle_nav":
        return mutate_shuffle_nav(env_dir)
    if mutation_type == "shuffle_elements":
        return mutate_shuffle_elements(env_dir)
    if mutation_type == "shuffle_elements_local":
        result = mutate_shuffle_elements(env_dir, max_touched_pages=1)
        result["mutation"] = "shuffle_elements_local"
        return result
    if mutation_type == "add_popup":
        return mutate_add_popup(env_dir)
    if mutation_type == "add_popup_local":
        result = mutate_add_popup(env_dir, max_popups=1)
        result["mutation"] = "add_popup_local"
        return result
    if mutation_type == "add_tasks":
        if llm is None:
            raise ValueError(
                "apply_mutation: mutation_type='add_tasks' requires an "
                "`llm` client — pass one through from the caller."
            )
        return mutate_add_tasks(env_dir, llm, n_new=n_new if n_new is not None else 2)
    if mutation_type == "add_home_page":
        return mutate_add_home_page(env_dir)
    if mutation_type == "add_app_drawer":
        return mutate_add_app_drawer(env_dir)
    if mutation_type == "compose_multi_app_launcher":
        return mutate_compose_multi_app_launcher(env_dir)
    if mutation_type == "insert_intermediate_page":
        return mutate_insert_intermediate_page(env_dir, llm=llm)
    if mutation_type == "swap_labels":
        return mutate_swap_labels(env_dir)
    if mutation_type == "reskin":
        return mutate_reskin(env_dir)
    if mutation_type == "reorder_nav":
        return mutate_reorder_nav(env_dir)
    if mutation_type == "parametric_resample":
        return mutate_parametric_resample(env_dir, llm=llm)
    raise ValueError(
        f"apply_mutation: unknown mutation_type '{mutation_type}' "
        f"(expected one of {MUTATION_TYPES})"
    )
