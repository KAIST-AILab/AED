"""Replace emoji icon placeholders with real (Feather, MIT-licensed) SVG icons.

The page LLM emits icons as `<i class="ic" data-icon="search"></i>` (no emoji).
`inject_icons()` swaps each marker for a crisp inline stroke SVG that inherits
the element's color (`currentColor`) and scales with its `font-size` (1em).
This kills the #1 "mockup / toy app" tell (emoji nav icons) with zero API,
fully offline and deterministic. Unknown names resolve via an alias map, then
fall back to a neutral dot.
"""
from __future__ import annotations

import re

# Feather icon inner markup (viewBox 0 0 24 24, stroke-based).
_ICONS: dict[str, str] = {
    "search": '<circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/>',
    "home": '<path d="M3 9l9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><polyline points="9 22 9 12 15 12 15 22"/>',
    "user": '<path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/>',
    "users": '<path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
    "bag": '<path d="M6 2L3 6v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2V6l-3-4z"/><line x1="3" y1="6" x2="21" y2="6"/><path d="M16 10a4 4 0 0 1-8 0"/>',
    "cart": '<circle cx="9" cy="21" r="1"/><circle cx="20" cy="21" r="1"/><path d="M1 1h4l2.68 13.39a2 2 0 0 0 2 1.61h9.72a2 2 0 0 0 2-1.61L23 6H6"/>',
    "heart": '<path d="M20.84 4.61a5.5 5.5 0 0 0-7.78 0L12 5.67l-1.06-1.06a5.5 5.5 0 1 0-7.78 7.78L12 21.23l8.84-8.84a5.5 5.5 0 0 0 0-7.78z"/>',
    "star": '<polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26"/>',
    "plus": '<line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/>',
    "minus": '<line x1="5" y1="12" x2="19" y2="12"/>',
    "check": '<polyline points="20 6 9 17 4 12"/>',
    "x": '<line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/>',
    "chevron-right": '<polyline points="9 18 15 12 9 6"/>',
    "chevron-left": '<polyline points="15 18 9 12 15 6"/>',
    "chevron-down": '<polyline points="6 9 12 15 18 9"/>',
    "chevron-up": '<polyline points="18 15 12 9 6 15"/>',
    "arrow-left": '<line x1="19" y1="12" x2="5" y2="12"/><polyline points="12 19 5 12 12 5"/>',
    "arrow-right": '<line x1="5" y1="12" x2="19" y2="12"/><polyline points="12 5 19 12 12 19"/>',
    "menu": '<line x1="3" y1="12" x2="21" y2="12"/><line x1="3" y1="6" x2="21" y2="6"/><line x1="3" y1="18" x2="21" y2="18"/>',
    "filter": '<polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3"/>',
    "sliders": '<line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/>',
    "settings": '<circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/>',
    "bell": '<path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"/><path d="M13.73 21a2 2 0 0 1-3.46 0"/>',
    "mail": '<path d="M4 4h16a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2z"/><polyline points="22,6 12,13 2,6"/>',
    "message": '<path d="M21 11.5a8.38 8.38 0 0 1-.9 3.8 8.5 8.5 0 0 1-7.6 4.7 8.38 8.38 0 0 1-3.8-.9L3 21l1.9-5.7a8.38 8.38 0 0 1-.9-3.8 8.5 8.5 0 0 1 4.7-7.6 8.38 8.38 0 0 1 3.8-.9h.5a8.48 8.48 0 0 1 8 8z"/>',
    "calendar": '<rect x="3" y="4" width="18" height="18" rx="2" ry="2"/><line x1="16" y1="2" x2="16" y2="6"/><line x1="8" y1="2" x2="8" y2="6"/><line x1="3" y1="10" x2="21" y2="10"/>',
    "map-pin": '<path d="M21 10c0 7-9 13-9 13s-9-6-9-13a9 9 0 0 1 18 0z"/><circle cx="12" cy="10" r="3"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
    "credit-card": '<rect x="1" y="4" width="22" height="16" rx="2" ry="2"/><line x1="1" y1="10" x2="23" y2="10"/>',
    "trash": '<polyline points="3 6 5 6 21 6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/>',
    "edit": '<path d="M11 4H4a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7"/><path d="M18.5 2.5a2.121 2.121 0 0 1 3 3L12 15l-4 1 1-4 9.5-9.5z"/>',
    "share": '<circle cx="18" cy="5" r="3"/><circle cx="6" cy="12" r="3"/><circle cx="18" cy="19" r="3"/><line x1="8.59" y1="13.51" x2="15.42" y2="17.49"/><line x1="15.41" y1="6.51" x2="8.59" y2="10.49"/>',
    "grid": '<rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/>',
    "list": '<line x1="8" y1="6" x2="21" y2="6"/><line x1="8" y1="12" x2="21" y2="12"/><line x1="8" y1="18" x2="21" y2="18"/><line x1="3" y1="6" x2="3.01" y2="6"/><line x1="3" y1="12" x2="3.01" y2="12"/><line x1="3" y1="18" x2="3.01" y2="18"/>',
    "play": '<polygon points="5 3 19 12 5 21 5 3"/>',
    "pause": '<rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/>',
    "more-horizontal": '<circle cx="12" cy="12" r="1"/><circle cx="19" cy="12" r="1"/><circle cx="5" cy="12" r="1"/>',
    "more-vertical": '<circle cx="12" cy="12" r="1"/><circle cx="12" cy="5" r="1"/><circle cx="12" cy="19" r="1"/>',
    "camera": '<path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/>',
    "image": '<rect x="3" y="3" width="18" height="18" rx="2" ry="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/>',
    "dollar": '<line x1="12" y1="1" x2="12" y2="23"/><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/>',
    "lock": '<rect x="3" y="11" width="18" height="11" rx="2" ry="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/>',
    "globe": '<circle cx="12" cy="12" r="10"/><line x1="2" y1="12" x2="22" y2="12"/><path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/>',
    "info": '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/>',
    "log-out": '<path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4"/><polyline points="16 17 21 12 16 7"/><line x1="21" y1="12" x2="9" y2="12"/>',
}

# common label aliases -> canonical icon
_ALIAS: dict[str, str] = {
    "profile": "user", "account": "user", "person": "user", "contact": "user",
    "back": "arrow-left", "prev": "chevron-left", "previous": "chevron-left",
    "next": "chevron-right", "forward": "chevron-right", "expand": "chevron-down",
    "shop": "bag", "store": "bag", "basket": "cart", "checkout": "cart",
    "favorite": "heart", "favorites": "heart", "like": "heart", "save": "heart",
    "wishlist": "heart", "rating": "star", "reviews": "star",
    "add": "plus", "new": "plus", "create": "plus", "remove": "minus",
    "done": "check", "confirm": "check", "select": "check", "selected": "check",
    "close": "x", "cancel": "x", "delete": "trash", "options": "more-vertical",
    "sort": "sliders", "settings": "settings", "config": "settings",
    "notifications": "bell", "alerts": "bell", "inbox": "mail", "email": "mail",
    "chat": "message", "messages": "message", "date": "calendar", "schedule": "calendar",
    "location": "map-pin", "place": "map-pin", "address": "map-pin", "map": "map-pin",
    "time": "clock", "history": "clock", "recent": "clock",
    "payment": "credit-card", "card": "credit-card", "wallet": "credit-card",
    "price": "dollar", "money": "dollar", "wishlist-add": "plus",
    "menu": "menu", "more": "more-horizontal", "photo": "image", "gallery": "image",
    "security": "lock", "privacy": "lock", "language": "globe", "region": "globe",
    "help": "info", "about": "info", "logout": "log-out", "signout": "log-out",
    "category": "grid", "categories": "grid", "feed": "list",
    "orders": "list", "order": "list", "delivery": "bag", "deliveries": "bag",
    "tracking": "map-pin", "track": "map-pin", "stores": "bag", "store": "bag",
    "explore": "search", "discover": "search", "browse": "grid",
    "trending": "star", "popular": "star", "deals": "dollar", "offers": "dollar",
    "promo": "dollar", "coupon": "dollar", "wishlist": "heart", "saved": "heart",
    "library": "grid", "collection": "grid", "activity": "clock", "dashboard": "grid",
    "filter-list": "filter", "sort": "sliders", "apply": "check", "submit": "check",
    "phone": "user", "call": "user", "name": "user", "email": "mail",
    "shop": "bag", "shopping": "bag", "alerts": "bell", "alert": "bell",
    "preview": "info", "review": "check", "summary": "list", "details": "info",
    "gift": "bag", "wrapping": "bag", "apply": "check", "continue": "chevron-right",
}

_ICON_TAG_RE = re.compile(
    r'<i\b([^>]*?)\bdata-icon\s*=\s*["\']([a-z0-9 _-]+)["\']([^>]*?)>\s*(?:</i>)?',
    re.I,
)
_CLASS_RE = re.compile(r'\bclass\s*=\s*"([^"]*)"', re.I)
_STYLE_RE = re.compile(r'\bstyle\s*=\s*"([^"]*)"', re.I)


def _resolve(name: str) -> str:
    n = name.strip().lower().replace(" ", "-").replace("_", "-")
    if n in _ICONS:
        return _ICONS[n]
    if n in _ALIAS:
        return _ICONS[_ALIAS[n]]
    # token fallback: any alias/icon word contained in the name
    for k, v in _ALIAS.items():
        if k in n:
            return _ICONS[v]
    for k in _ICONS:
        if k in n:
            return _ICONS[k]
    return '<circle cx="12" cy="12" r="3"/>'  # neutral dot


def _svg(name: str, cls: str = "ic", style: str = "") -> str:
    sty_a = f' style="{style}"' if style else ""
    return (
        f'<svg class="{cls}"{sty_a} viewBox="0 0 24 24" width="1em" height="1em" '
        f'fill="none" stroke="currentColor" stroke-width="2" '
        f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        f'{_resolve(name)}</svg>'
    )


def icon_for_label(label: str, cls: str = "ic") -> str:
    """Full inline SVG chosen from a free-text label (nav tab / card glyph)."""
    return _svg(label, cls)


def inject_icons(html: str) -> str:
    """Replace <i data-icon=...> markers with inline Feather SVGs.

    Doubled-glyph guard: the page prompt asks for ONE glyph per icon slot,
    but the LLM sometimes emits the marker AND its own hand-drawn ``<svg>``
    in the same control. Converting the marker then renders TWO icons (two
    chevrons, stacked nav-tab glyphs, double back arrows). If a real
    ``<svg`` already sits in the marker's immediate vicinity, DROP the
    marker instead of converting it.
    """
    if not html or "data-icon" not in html:
        return html

    def repl(m: re.Match) -> str:
        # Tight window: a doubled glyph sits immediately beside the marker;
        # a wider window would catch a row's unrelated trailing chevron and
        # wrongly drop a legitimate leading icon.
        start, end = m.start(), m.end()
        vicinity = html[max(0, start - 100):start] + html[end:end + 100]
        if "<svg" in vicinity:
            return ""
        attrs = (m.group(1) or "") + " " + (m.group(3) or "")
        cls = _CLASS_RE.search(attrs)
        sty = _STYLE_RE.search(attrs)
        return _svg(m.group(2), cls.group(1) if cls else "ic", sty.group(1) if sty else "")

    return _ICON_TAG_RE.sub(repl, html)


# raw emoji the LLM still uses for icons -> canonical icon name (replaced with
# an SVG); every OTHER emoji is stripped entirely.
_EMOJI_ICON: dict[str, str] = {
    "🏠": "home", "🏡": "home", "🔍": "search", "🔎": "search",
    "🛒": "cart", "🛍️": "bag", "🛍": "bag", "👜": "bag", "👛": "bag",
    "❤️": "heart", "❤": "heart", "🤍": "heart", "♥": "heart", "💗": "heart",
    "⭐": "star", "★": "star", "✩": "star", "👤": "user", "👥": "users",
    "🔔": "bell", "📅": "calendar", "📆": "calendar", "📍": "map-pin",
    "⏰": "clock", "🕐": "clock", "💳": "credit-card", "⚙️": "settings", "⚙": "settings",
    "✉️": "mail", "📧": "mail", "💬": "message", "📷": "camera", "🖼️": "image",
    "🗑️": "trash", "✏️": "edit", "📤": "share", "🔗": "share",
    "➕": "plus", "✓": "check", "✔️": "check", "❌": "x", "✖️": "x",
    "🔒": "lock", "🌐": "globe", "ℹ️": "info", "📋": "list", "☰": "menu",
    "💲": "dollar", "💰": "dollar", "🏷️": "dollar", "🔼": "chevron-up", "🔽": "chevron-down",
    "▶️": "play", "◀": "chevron-left", "▶": "chevron-right", "⋯": "more-horizontal",
}

# broad emoji ranges to strip after the known-icon swap
_EMOJI_STRIP_RE = re.compile(
    "["
    "\U0001F000-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U00002B00-\U00002BFF"
    "\U0001F1E6-\U0001F1FF"
    "\U0000FE00-\U0000FE0F"
    "\U0000200D"
    "\U00002190-\U000021FF"
    "]+",
    flags=re.UNICODE,
)


def normalize_emoji(html: str) -> str:
    """Backstop: swap any RAW emoji the LLM used as an icon for a real SVG, and
    strip every remaining (decorative) emoji. Guarantees zero emoji output."""
    if not html:
        return html
    for ch, name in _EMOJI_ICON.items():
        if ch in html:
            html = html.replace(ch, _svg(name, "ic"))
    if _EMOJI_STRIP_RE.search(html):
        html = _EMOJI_STRIP_RE.sub("", html)
    return html
