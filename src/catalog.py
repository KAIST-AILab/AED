"""App catalog: pick a predefined app archetype and hand it to the planner.

A catalog file (see `config/app_catalog.yaml`) groups multiple app archetypes
under a shared `defaults` block (device, difficulty). Each entry is a
seed-lite — the planner then expands it into a full app_config (visual
identity, layout idiom, page graph, every page's elements).

## Task mixing

Each catalog entry carries a *library* of representative tasks for the
category. For every run we decide a `task_mode`:
  - ``reuse``  → pass the whole library to the planner, which uses it verbatim
  - ``invent`` → pass nothing; planner invents everything from scratch
  - ``mix``    → pass a random subset; planner uses those + invents the rest

Modes default to random per run so repeated runs of the same category yield
distinct apps. Pin a mode in the catalog (``task_mode: reuse``) or pass it
to ``build_seed`` for reproducibility. The page graph is always invented
from scratch by the planner — there are no pre-supplied page hints.
"""
from __future__ import annotations

import copy
import random
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

import yaml

from .difficulty import repair_difficulty_dict


_RECENT_TASK_MODE: list[str] = []


def load_catalog(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ── Category-based keys ──────────────────────────────────────────────

def _slugify_category(name: str) -> str:
    """'Books & Reference' → 'books_and_reference'. Filesystem-safe."""
    s = (name or "").lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s


# Legacy pool layouts used short directory names for the four compound
# categories below.  Keep the mapping next to the canonical catalog helpers so
# every ingestion path (preload, static new-level pool, resume, and generation)
# applies one contract instead of carrying slightly different local fallbacks.
_LEGACY_CATEGORY_ALIASES: dict[str, str] = {
    "maps": "maps_and_navigation",
    "food": "food_and_drink",
    "travel": "travel_and_local",
    "health": "health_and_fitness",
}


def category_slug(entry: dict[str, Any]) -> str:
    """Canonical slug for a catalog entry, derived from its category_name."""
    return _slugify_category(entry.get("category_name", ""))


def category_alias_map(catalog: dict[str, Any]) -> dict[str, str]:
    """Return every accepted category spelling -> canonical catalog slug.

    Unknown aliases are deliberately not passed through.  A pool entry that
    cannot be tied to exactly one catalog category would otherwise become an
    orphan that the UED teacher can register but can never propose.
    """
    canonical = {
        category_slug(entry): entry for entry in catalog.get("apps", [])
    }
    aliases: dict[str, str] = {}

    def _add(alias: Any, target: str) -> None:
        slug = _slugify_category(str(alias or ""))
        if not slug:
            return
        previous = aliases.get(slug)
        if previous is not None and previous != target:
            raise ValueError(
                f"ambiguous category alias {slug!r}: {previous!r} vs {target!r}"
            )
        aliases[slug] = target

    for slug, entry in canonical.items():
        _add(slug, slug)
        _add(entry.get("category_name"), slug)
        _add(entry.get("id"), slug)
        configured = entry.get("category_aliases", entry.get("aliases", []))
        if isinstance(configured, str):
            configured = [configured]
        for alias in configured or []:
            _add(alias, slug)

    for alias, target in _LEGACY_CATEGORY_ALIASES.items():
        if target in canonical:
            _add(alias, target)
    return aliases


def resolve_category_slug(catalog: dict[str, Any], key: str) -> str:
    """Resolve a raw name/legacy alias to one canonical catalog slug.

    This is intentionally strict: silently returning a best-effort slug makes
    an environment invisible to teacher categories while still counting it in
    pool-size preflights.
    """
    wanted = _slugify_category(key)
    resolved = category_alias_map(catalog).get(wanted)
    if resolved is None:
        raise KeyError(
            f"catalog has no category alias for {key!r}; "
            f"available categories: {list_categories(catalog)}"
        )
    return resolved


def resolve_category_from_path(
    catalog: dict[str, Any], parts: list[str] | tuple[str, ...]
) -> str:
    """Resolve the unique catalog category represented in path components."""
    aliases = category_alias_map(catalog)
    matches = {
        aliases[slug]
        for part in parts
        if (slug := _slugify_category(str(part))) in aliases
    }
    if not matches:
        raise KeyError(
            f"path has no catalog category component: {tuple(parts)!r}; "
            f"available categories: {list_categories(catalog)}"
        )
    if len(matches) != 1:
        raise ValueError(
            f"path contains conflicting catalog categories: "
            f"parts={tuple(parts)!r} matches={sorted(matches)!r}"
        )
    return next(iter(matches))


class CategoryPathResolutionError(ValueError):
    """All category-path failures found during one fail-closed pool preflight."""


def resolve_category_paths_or_raise(
    catalog: dict[str, Any],
    entries: Iterable[tuple[str | Path, Sequence[str]]],
    *,
    context: str,
) -> list[str]:
    """Resolve an entire eligible pool before callers mutate curriculum state.

    Category resolution remains fail-closed, but a malformed pool reports every
    orphan/conflicting path from the scan in one exception instead of forcing a
    start-fail-fix-relaunch cycle for each bad directory.
    """
    resolved: list[str] = []
    failures: list[tuple[str, BaseException]] = []
    for label, parts in entries:
        try:
            resolved.append(resolve_category_from_path(catalog, tuple(parts)))
        except (KeyError, ValueError) as exc:
            failures.append((str(label), exc))
            # Preserve positional alignment for callers that zip after a
            # successful preflight.  The placeholder is never returned when
            # any failure exists.
            resolved.append("")

    if failures:
        details = "\n".join(
            f"  - {label}: {type(exc).__name__}: {exc}"
            for label, exc in failures
        )
        raise CategoryPathResolutionError(
            f"{context}: {len(failures)} path(s) have no unique catalog "
            f"category:\n{details}"
        )
    return resolved


def list_categories(catalog: dict[str, Any]) -> list[str]:
    """List catalog entries by their category slug (e.g. 'books_and_reference')."""
    return [category_slug(a) for a in catalog.get("apps", [])]


# Kept for backwards compatibility — same as list_categories now.
def list_app_ids(catalog: dict[str, Any]) -> list[str]:
    return list_categories(catalog)


def get_app(catalog: dict[str, Any], key: str) -> dict[str, Any]:
    """Look up a catalog entry. ``key`` can be the category slug, the raw
    ``category_name``, or the legacy ``id`` nickname."""
    wanted = resolve_category_slug(catalog, key)
    for a in catalog.get("apps", []):
        if category_slug(a) == wanted:
            return a
    raise KeyError(
        f"catalog has no entry for '{key}'; available categories: {list_categories(catalog)}"
    )


TASK_MODES = ("reuse", "invent", "mix")

# Weighted sampling for random task-mode pick (RL/GRPO only).
# reuse is excluded here — it is reserved for SFT via --task-mode reuse.
# When no mode is pinned, only mix/invent are drawn.
_TASK_MODE_WEIGHTS = {"mix": 0.5, "invent": 0.5}


_LAYOUT_ARCHETYPES = [
    "bottom navigation tabs (3-5 tabs) — primary sections accessed via persistent bottom bar",
    "hamburger drawer with floating action button — side menu + FAB for primary creation action",
    "top tab bar with search-first — prominent search bar + horizontal tabs below",
    "bottom sheet dominant — content card that slides up from the bottom over a map or hero",
    "segmented control header — toggle between 2-3 views via segmented control in the header",
]

_DENSITY_FEELS = [
    "spacious — generous whitespace, large touch targets, 1-2 cards visible per screen, airy and calm",
    "moderate — balanced padding, 3-4 items visible per screen, clean but not sparse",
    "dense — compact rows, 6-8 items visible, information-heavy, data-forward layout",
    "card-grid — 2-column card grid with images, prices or thumbnails, Pinterest-style",
]

_COLOR_TEMPS = [
    "warm — amber, coral, terracotta, cream backgrounds",
    "cool — slate, teal, cerulean, blue-gray tones",
    "neutral — true grays, black text on white, minimal color accent",
    "dark mode — dark surface (#1A1A2E or similar), light text, accent-color highlights",
    "vibrant — saturated primary color, strong contrast, energetic feel",
]


def _generate_visual_direction(
    rng: random.Random | None = None,
    category_slug_value: str = "",
) -> dict[str, str]:
    """Generate a random visual identity combining a real-app reference
    with randomized layout archetype, density feel, and color temperature.

    The combination of these axes ensures that even two apps in the same
    category look visually distinct, reducing template smell.
    """
    _rng = rng or random.Random()
    _randint = _rng.randint
    _choice = _rng.choice
    visual_seed = _randint(0, 999_999)

    layout = _choice(_LAYOUT_ARCHETYPES)
    density = _choice(_DENSITY_FEELS)
    color_temp = _choice(_COLOR_TEMPS)

    creative_direction = (
        f"Visual seed: {visual_seed}. "
        f"STEP 0 — VISUAL REFERENCE APP: Before designing anything, think of "
        f"a SPECIFIC real app on the Google Play Store in the "
        f"'{category_slug_value or 'general'}' category that you know well "
        f"(e.g. for finance: Robinhood, Revolut, Mint, Cash App, Wise, "
        f"SoFi, Venmo; for shopping: Amazon, SHEIN, Nike, Etsy, Shopee, "
        f"Zalando; etc.). Pick a DIFFERENT reference app every time — use "
        f"the visual seed number to vary your choice. "
        f"Then design THIS app's visual identity by studying that reference: "
        f"its color palette, layout structure, card density, typography weight, "
        f"surface treatment, navigation pattern, hero module style, content "
        f"composition, and spacing rhythm. The result should look like it "
        f"belongs on the Play Store next to that reference — a real, polished, "
        f"shipping Android app — but with its own unique brand identity. "
        f"LAYOUT ARCHETYPE: {layout}. "
        f"DENSITY FEEL: {density}. "
        f"COLOR TEMPERATURE: {color_temp}. "
        f"Material Design 3 is mandatory: Roboto/sans-serif, rounded corners "
        f"(12-24px), subtle elevation. NEVER neo-brutalist, NEVER zero-radius, "
        f"NEVER handwritten/script fonts."
    )
    return {"name": "llm_generated", "creative_direction": creative_direction}


_DEFAULT_SEMANTIC_PROFILE = {
    "operations": [
        "search_or_lookup",
        "filter_or_scope",
        "compare_or_rank",
        "configure_or_select_option",
        "create_or_submit",
        "review_or_confirm",
    ],
    "states": [
        "selected versus unselected options",
        "non-empty list plus realistic empty/error variant when touched",
        "review or confirmation state after a write action",
    ],
    "distractors": [
        "nearby rows with similar names but different attributes",
        "secondary options that look plausible but do not satisfy the task",
        "one visible status/price/date/count that must be read correctly",
        "buttons with task-relevant labels that navigate to wrong sections",
        "near-duplicate list items differing by one character or digit",
    ],
    "dead_ends": [
        "about or info page with only back navigation",
        "privacy policy or terms page with only back navigation",
        "empty state page reached by search or filter with no results",
    ],
}


_CATEGORY_SEMANTIC_PROFILES: dict[str, dict[str, list[str]]] = {
    "shopping": {
        "operations": [
            "query_search",
            "filter_by_attribute",
            "sort_or_rank",
            "compare_product_evidence",
            "configure_variant",
            "cart_checkout",
        ],
        "states": [
            "filter chips selected/unselected",
            "variant picker state such as size/color/storage",
            "cart subtotal or quantity state after adding an item",
        ],
        "distractors": [
            "similarly named products with different prices or ratings",
            "out-of-stock or sponsored rows near the target",
            "nearby variants that differ by one option",
        ],
    },
    "maps": {
        "operations": [
            "place_search",
            "route_mode_select",
            "compare_eta_distance",
            "filter_place_type",
            "save_or_share_place",
            "open_navigation_step",
        ],
        "states": [
            "transport mode selected/unselected",
            "route alternative selected state",
            "open/closed or rating filter state",
        ],
        "distractors": [
            "places with similar names in different neighborhoods",
            "routes with shorter distance but longer time",
            "closed or lower-rated options near the target",
        ],
    },
    "communication": {
        "operations": [
            "find_contact_or_thread",
            "compose_message",
            "attach_or_insert_content",
            "schedule_or_send",
            "manage_notification_state",
            "search_message_history",
        ],
        "states": [
            "draft versus sent confirmation",
            "muted/unmuted thread state",
            "recipient chip selected state",
        ],
        "distractors": [
            "contacts with similar names",
            "threads with overlapping subject words",
            "send/schedule controls placed near save-draft controls",
        ],
    },
    "social": {
        "operations": [
            "search_profile_or_topic",
            "compose_post",
            "privacy_or_audience_select",
            "react_or_follow",
            "filter_feed_or_activity",
            "open_entity_detail",
        ],
        "states": [
            "audience selector state",
            "followed/unfollowed or liked/unliked state",
            "draft preview before publish",
        ],
        "distractors": [
            "profiles/topics with similar names",
            "public/private/friends-only options near each other",
            "posts with similar captions but different authors",
        ],
    },
    "productivity": {
        "operations": [
            "create_item",
            "assign_or_schedule",
            "filter_by_status",
            "reorder_or_prioritize",
            "edit_metadata",
            "complete_or_archive",
        ],
        "states": [
            "status filter selected state",
            "assignee/date/priority fields on review",
            "completed versus active item state",
        ],
        "distractors": [
            "tasks with similar titles but different due dates",
            "adjacent priority/status options",
            "projects or lists with overlapping names",
        ],
    },
    "finance": {
        "operations": [
            "find_account_or_payee",
            "enter_amount",
            "review_transfer_or_payment",
            "filter_transaction",
            "compare_balance_or_due_date",
            "confirm_security_sensitive_action",
        ],
        "states": [
            "selected source/destination account",
            "review screen before final confirmation",
            "paid/unpaid bill state",
        ],
        "distractors": [
            "payees or accounts with similar names",
            "amounts/dates that differ by small margins",
            "scheduled versus immediate payment controls",
        ],
    },
    "food": {
        "operations": [
            "search_restaurant_or_menu",
            "filter_diet_or_cuisine",
            "configure_menu_item",
            "compare_eta_fee_rating",
            "cart_quantity_update",
            "checkout_or_reserve",
        ],
        "states": [
            "modifier selected/unselected",
            "cart quantity/subtotal state",
            "delivery/pickup time selected state",
        ],
        "distractors": [
            "menu items with similar names but different modifiers",
            "restaurants with better rating but wrong cuisine/time",
            "nearby add-ons that conflict with the requested option",
        ],
    },
    "travel": {
        "operations": [
            "search_trip_inventory",
            "filter_dates_or_stops",
            "compare_price_time_policy",
            "select_seat_or_room",
            "save_itinerary",
            "book_or_check_in",
        ],
        "states": [
            "date/passenger/stop filter selected state",
            "seat or room selected state",
            "review itinerary before booking",
        ],
        "distractors": [
            "similar flights/hotels with different dates or fees",
            "cheaper options that violate a constraint",
            "seat/room choices adjacent to the target",
        ],
    },
    "health": {
        "operations": [
            "find_provider_or_metric",
            "filter_by_availability",
            "schedule_or_log",
            "compare_plan_or_result",
            "configure_reminder",
            "review_care_action",
        ],
        "states": [
            "time slot selected state",
            "metric trend or target state",
            "reminder enabled/disabled state",
        ],
        "distractors": [
            "providers with similar specialties or locations",
            "times that differ by one slot",
            "metrics/medications with similar names",
        ],
    },
    "tools": {
        "operations": [
            "scan_or_import",
            "convert_or_transform",
            "configure_setting",
            "select_output_format",
            "save_or_share_result",
            "inspect_status_or_error",
        ],
        "states": [
            "format/quality option selected state",
            "processing complete/error state",
            "saved/exported result confirmation",
        ],
        "distractors": [
            "format options with similar names",
            "settings that affect output but are not requested",
            "old and new results shown together",
        ],
    },
}


_OPERATION_HINTS = (
    ("search", "query_search"),
    ("filter", "filter_by_attribute"),
    ("sort", "sort_or_rank"),
    ("review", "compare_product_evidence"),
    ("rated", "compare_product_evidence"),
    ("option", "configure_variant"),
    ("cart", "cart_checkout"),
    ("route", "route_mode_select"),
    ("nearby", "place_search"),
    ("message", "compose_message"),
    ("send", "compose_message"),
    ("compose", "compose_message"),
    ("post", "compose_post"),
    ("privacy", "privacy_or_audience_select"),
    ("task", "create_item"),
    ("due", "assign_or_schedule"),
    ("bill", "review_transfer_or_payment"),
    ("transfer", "review_transfer_or_payment"),
    ("amount", "enter_amount"),
    ("menu", "search_restaurant_or_menu"),
    ("order", "checkout_or_reserve"),
    ("flight", "search_trip_inventory"),
    ("hotel", "search_trip_inventory"),
    ("book", "book_or_check_in"),
    ("appointment", "schedule_or_log"),
    ("log", "schedule_or_log"),
    ("scan", "scan_or_import"),
    ("convert", "convert_or_transform"),
    ("save", "save_or_share_result"),
)


def _semantic_profile_for(entry: dict[str, Any], slug: str) -> dict[str, list[str]]:
    profile = entry.get("semantic_profile") or _CATEGORY_SEMANTIC_PROFILES.get(slug)
    if not profile:
        profile = _DEFAULT_SEMANTIC_PROFILE
    return copy.deepcopy(profile)


def _task_operation(task: dict[str, Any]) -> str:
    explicit = str(task.get("operation") or task.get("op") or "").strip()
    if explicit:
        return explicit
    text = f"{task.get('id', '')} {task.get('name', '')} {task.get('description', '')}".lower()
    for needle, operation in _OPERATION_HINTS:
        if needle in text:
            return operation
    return "general_intent"


def _diverse_sample(
    tasks: list[dict[str, Any]],
    take: int,
    rng: random.Random | None = None,
) -> list[dict[str, Any]]:
    if take <= 0:
        return []
    by_op: dict[str, list[dict[str, Any]]] = {}
    for task in tasks:
        by_op.setdefault(_task_operation(task), []).append(task)
    ops = list(by_op)
    if rng is not None:
        rng.shuffle(ops)
        for bucket in by_op.values():
            rng.shuffle(bucket)
    else:
        random.shuffle(ops)
        for bucket in by_op.values():
            random.shuffle(bucket)

    selected: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for op in ops:
        if len(selected) >= take:
            break
        task = by_op[op][0]
        selected.append(task)
        used_ids.add(task["id"])
    if len(selected) < take:
        remaining = [t for t in tasks if t["id"] not in used_ids]
        need = min(take - len(selected), len(remaining))
        selected.extend(
            rng.sample(remaining, need) if rng is not None else random.sample(remaining, need)
        )
    return selected


def _pick_mode(
    pinned: str | None,
    weights: dict[str, float],
    recent: list[str] | None = None,
    window: int = 2,
    rng: random.Random | None = None,
) -> str:
    if pinned and pinned in weights:
        return pinned
    modes, probs = zip(*weights.items())
    if rng is not None:
        return rng.choices(modes, weights=probs, k=1)[0]
    # Anti-recent: drop modes used in the last `window` picks before
    # sampling, falling back to weighted draw if every mode is recent.
    if recent is not None and len(recent) >= 1:
        blocked = set(recent[-window:])
        fresh = [(m, p) for m, p in zip(modes, probs) if m not in blocked]
        if fresh:
            modes, probs = zip(*fresh)
    chosen = random.choices(modes, weights=probs, k=1)[0]
    if recent is not None:
        recent.append(chosen)
        if len(recent) > 64:
            del recent[:32]
    return chosen


def _sample_tasks(
    library: list[dict[str, Any]],
    mode: str,
    task_count: int,
    rng: random.Random | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Return (selected_tasks, invent_count) for the requested mode.

    ``selected_tasks`` are taken verbatim from the catalog library; the
    planner is asked to generate ``invent_count`` additional tasks on top.
    Invariant: ``len(selected_tasks) + invent_count == task_count``.
    """
    lib = [t for t in (library or []) if t.get("id") and t.get("name")]
    if not lib or mode == "invent":
        return [], task_count

    if mode == "reuse":
        take = min(len(lib), task_count)
        selected = _diverse_sample(lib, take, rng=rng)
        return selected, task_count - take
    # mode == "mix": roughly half from library, rest invented.
    half = max(1, task_count // 2)
    take = min(len(lib), half)
    selected = _diverse_sample(lib, take, rng=rng)
    return selected, task_count - take


def build_seed(
    catalog: dict[str, Any],
    key: str,
    difficulty_override: dict[str, Any] | None = None,
    *,
    task_mode: str | None = None,
    variant_seed: int | None = None,
) -> dict[str, Any]:
    """Merge defaults + catalog entry (+ optional difficulty override) into the
    seed dict shape expected by planner.plan_app_config_from_dict.

    ``key`` is a category slug (preferred) but also accepts the raw
    category name or the legacy id for backwards compatibility.

    ``task_mode`` pins the library-mixing strategy; when omitted a mode
    is drawn per-run from the weighted defaults in ``_TASK_MODE_WEIGHTS``
    so that repeated runs of the same category produce different app
    variants. The page graph is always invented by the planner.

    Visual identity is seeded by a dynamically composed creative direction
    (random combination of independent visual axes) that is passed to the
    planner LLM — the planner then expands it into the final style_guide,
    layout_guide, and design_system.
    """
    defaults = catalog.get("defaults", {}) or {}
    entry = get_app(catalog, key)
    slug = category_slug(entry)
    rng = random.Random(variant_seed) if variant_seed is not None else None
    difficulty = repair_difficulty_dict(
        copy.deepcopy(defaults.get("difficulty", {}))
    )
    if difficulty_override:
        difficulty.update(difficulty_override)
    difficulty = repair_difficulty_dict(difficulty)

    task_count = int(difficulty.get("task_count", 4))

    tm = _pick_mode(
        task_mode or entry.get("task_mode"), _TASK_MODE_WEIGHTS,
        recent=_RECENT_TASK_MODE,
        rng=rng,
    )

    tasks_reused, tasks_to_invent = _sample_tasks(
        entry.get("tasks", []), tm, task_count, rng=rng,
    )
    semantic_profile = _semantic_profile_for(entry, slug)
    visual_profile = _generate_visual_direction(rng, slug)

    app_name = entry.get("name", "")

    seed = {
        "seed": {
            "name":          app_name,
            "app_id":        slug,
            "description":   entry.get("description", ""),
            "category":      entry.get("category"),
            "category_name": entry.get("category_name", ""),
            "device":        copy.deepcopy(defaults.get("device", {"width": 1080, "height": 2400})),
        },
        "difficulty":       difficulty,
        "tasks":            copy.deepcopy(tasks_reused),
        "tasks_to_invent":  tasks_to_invent,
        "task_mode":        tm,
        "semantic_profile": semantic_profile,
        "visual_profile":   visual_profile,
        "variant_seed":     variant_seed,
    }
    direction_summary = visual_profile.get("creative_direction", "")[:80]
    print(
        f"[catalog] {slug}: task_mode={tm} "
        f"(reuse={len(tasks_reused)}, invent={tasks_to_invent})"
        f"  visual={direction_summary}..."
        + (f"  seed={variant_seed}" if variant_seed is not None else "")
    )
    return seed
