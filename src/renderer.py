"""Render HTML via Playwright and extract action coordinates.

For each element carrying `data-action-id`, we record:
  - action id
  - action type
  - target page (for transition graph)
  - bounding box (x, y, w, h) in screen pixels
  - center point (cx, cy) — the tap coordinate

For inert observation-only elements carrying `data-layout-id`, we record
the same bbox with type="display" and no target. The pipeline keeps those
in layout only; they never become transitions.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from playwright.sync_api import sync_playwright


@dataclass
class Action:
    id: str
    type: str
    target_page: str
    bbox: list[int]      # [x1, y1, x2, y2]
    center: list[int]    # [cx, cy]
    # True when the element has CSS position:fixed or sticky so it stays
    # glued to the viewport regardless of scroll. Used by the pipeline
    # to re-project its bbox when cropping a scrolled viewport.
    viewport_pinned: bool = False


@dataclass
class RenderResult:
    image_path: str
    actions: list[Action]


import threading

# playwright's sync driver spawns a subprocess on start(); two threads doing
# this concurrently inside a process that also runs an asyncio/uvloop loop
# race in event-loop child-watcher setup ("Racing with another loop to spawn
# a process", observed ~15x/day from the async env-generation pool). Startup
# is cheap relative to rendering, so serialise it.
_PW_START_LOCK = threading.Lock()


class Renderer:
    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self._pw = None
        self._browser = None

    def __enter__(self) -> "Renderer":
        with _PW_START_LOCK:
            self._pw = sync_playwright().start()
            self._browser = self._pw.chromium.launch()
        return self

    def __exit__(self, *exc) -> None:
        if self._browser:
            self._browser.close()
            self._browser = None
        if self._pw:
            self._pw.stop()
            self._pw = None

    def _get_browser(self):
        if self._browser is not None:
            return self._browser
        with _PW_START_LOCK:
            self._pw = sync_playwright().start()
            self._browser = self._pw.chromium.launch()
        return self._browser

    def _lock_roots(self, page) -> None:
        page.evaluate(f"""
          () => {{
            const H = {self.height};
            const lockRoot = el => {{
              if (!el) return;
              el.style.height = H + 'px';
              el.style.minHeight = H + 'px';
              el.style.maxHeight = H + 'px';
              el.style.overflow = 'hidden';
            }};
            lockRoot(document.documentElement);
            lockRoot(document.body);
            const body = document.body;
            if (body && body.children && body.children.length === 1) {{
              lockRoot(body.firstElementChild);
            }} else {{
              const wrapper = body && body.querySelector('#app');
              if (wrapper && wrapper.parentElement === body) lockRoot(wrapper);
            }}
          }}
        """)

    def _extract_actions(self, page, *, diag_prefix: str | None = None) -> list[Action]:
        if diag_prefix:
            diag = page.evaluate(f"""
              () => {{
                const report = [];
                document.querySelectorAll('[data-action-id],[data-layout-id]').forEach(el => {{
                  const aid = el.getAttribute('data-action-id') || el.getAttribute('data-layout-id');
                  const box = el.getBoundingClientRect();
                  const cs = getComputedStyle(el);
                  const vis = cs.visibility;
                  const disp = cs.display;
                  const opa = cs.opacity;
                  let clipAnc = '';
                  let p = el.parentElement;
                  while (p && p !== document.documentElement) {{
                    const pcs = getComputedStyle(p);
                    if (pcs.overflow === 'hidden' || pcs.overflowY === 'hidden') {{
                      const pbox = p.getBoundingClientRect();
                      clipAnc = p.tagName + '#' + (p.id||'') + '.' + (p.className||'').split(' ')[0]
                                + ' h=' + Math.round(pbox.height) + ' oflow=' + pcs.overflow;
                      break;
                    }}
                    p = p.parentElement;
                  }}
                  report.push({{
                    id: aid,
                    x: Math.round(box.x), y: Math.round(box.y),
                    w: Math.round(box.width), h: Math.round(box.height),
                    vis, disp, opa, clipAnc
                  }});
                }});
                return report;
              }}
            """)
            for d in diag:
                status = "OK"
                if d["w"] < 10 or d["h"] < 10:
                    status = "ZERO-SIZE"
                elif d["y"] + d["h"] < 0 or d["y"] > self.height:
                    status = "OFF-VIEWPORT"
                elif d["vis"] == "hidden":
                    status = "VIS-HIDDEN"
                elif d["disp"] == "none":
                    status = "DISP-NONE"
                print(
                    f"{diag_prefix} {status} id={d['id']} "
                    f"box=({d['x']},{d['y']},{d['w']},{d['h']}) "
                    f"display={d['disp']} vis={d['vis']} opa={d['opa']}"
                    + (f" clipAnc={d['clipAnc']}" if d.get('clipAnc') else "")
                )

        handles = page.query_selector_all("[data-action-id], [data-layout-id]")
        actions: list[Action] = []
        seen_ids: set[str] = set()
        for h in handles:
            box = h.bounding_box()
            action_id = (
                h.get_attribute("data-action-id")
                or h.get_attribute("data-layout-id")
                or ""
            )
            if box is None:
                if diag_prefix:
                    print(f"{diag_prefix} BBOX-NONE id={action_id}")
                continue
            nested_action = h.query_selector("[data-action-id]")
            if nested_action is not None:
                if diag_prefix:
                    print(
                        f"{diag_prefix} NESTED-ACTION-PARENT id={action_id} "
                        "contains another data-action-id; dropping parent bbox"
                    )
                continue
            if action_id and action_id in seen_ids:
                continue
            action_type = (
                h.get_attribute("data-action-type")
                or h.get_attribute("data-layout-type")
                or "display"
            )
            target = h.get_attribute("data-target-page") or ""
            x, y, w, ht = box["x"], box["y"], box["width"], box["height"]
            x1, y1 = int(round(x)), int(round(y))
            x2, y2 = int(round(x + w)), int(round(y + ht))
            if x2 <= 0 or x1 >= self.width:
                continue
            if y2 <= 0 or y1 >= self.height:
                continue
            x1 = max(0, min(x1, self.width))
            x2 = max(0, min(x2, self.width))
            y1 = max(0, min(y1, self.height))
            y2 = max(0, min(y2, self.height))
            if (x2 - x1) < 10 or (y2 - y1) < 10:
                continue
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            if action_id:
                seen_ids.add(action_id)
            actions.append(
                Action(
                    id=action_id,
                    type=action_type,
                    target_page=target,
                    bbox=[x1, y1, x2, y2],
                    center=[cx, cy],
                    viewport_pinned=False,
                )
            )
        return actions

    def measure_actions(self, html: str) -> list[Action]:
        """Extract bboxes without saving a screenshot."""
        browser = self._get_browser()
        context = browser.new_context(
            viewport={"width": self.width, "height": self.height},
            device_scale_factor=1,
        )
        try:
            page = context.new_page()
            # Cap EVERY page op at 15s so a single page can never hang a render
            # worker forever (a missing external <img>/font under `load` used to
            # block all workers → 0 screenshots). The timeout raises, the caller
            # retries / falls back, and rendering keeps moving.
            page.set_default_timeout(15000)
            # `domcontentloaded` does NOT wait for external resources (images,
            # fonts) — pages here use inline SVG / emoji / data-URIs, and any
            # stray external ref must never block. The 200ms wait below lets
            # inline content paint before the screenshot.
            page.set_content(html, wait_until="domcontentloaded")
            page.wait_for_timeout(200)
            self._lock_roots(page)
            page.wait_for_timeout(100)
            return self._extract_actions(page)
        finally:
            context.close()

    def render(self, html: str, image_out: str | Path) -> RenderResult:
        image_out = Path(image_out)
        image_out.parent.mkdir(parents=True, exist_ok=True)

        browser = self._get_browser()
        context = browser.new_context(
            viewport={"width": self.width, "height": self.height},
            device_scale_factor=1,
        )
        try:
            page = context.new_page()
            # Cap EVERY page op at 15s so a single page can never hang a render
            # worker forever (a missing external <img>/font under `load` used to
            # block all workers → 0 screenshots). The timeout raises, the caller
            # retries / falls back, and rendering keeps moving.
            page.set_default_timeout(15000)
            # `domcontentloaded` does NOT wait for external resources (images,
            # fonts) — pages here use inline SVG / emoji / data-URIs, and any
            # stray external ref must never block. The 200ms wait below lets
            # inline content paint before the screenshot.
            page.set_content(html, wait_until="domcontentloaded")
            page.wait_for_timeout(200)

            self._lock_roots(page)
            page.wait_for_timeout(100)

            # Clip screenshot to exactly width × height. Independent of
            # document height — content below y=height is discarded.
            page.screenshot(
                path=str(image_out),
                clip={"x": 0, "y": 0, "width": self.width, "height": self.height},
            )

            actions = self._extract_actions(page, diag_prefix="[render][diag]")

        finally:
            context.close()

        return RenderResult(image_path=str(image_out), actions=actions)

    def render_filled(
        self,
        html: str,
        image_out: str | Path,
        input_action_id: str,
        value: str,
    ) -> None:
        """Re-render HTML with a specific input field filled with ``value``.

        Used for task step screenshots: after the agent types a value,
        the screen should show the typed text inside the input field.
        """
        image_out = Path(image_out)
        image_out.parent.mkdir(parents=True, exist_ok=True)

        browser = self._get_browser()
        context = browser.new_context(
            viewport={"width": self.width, "height": self.height},
            device_scale_factor=1,
        )
        try:
            page = context.new_page()
            # Cap EVERY page op at 15s so a single page can never hang a render
            # worker forever (a missing external <img>/font under `load` used to
            # block all workers → 0 screenshots). The timeout raises, the caller
            # retries / falls back, and rendering keeps moving.
            page.set_default_timeout(15000)
            # `domcontentloaded` does NOT wait for external resources (images,
            # fonts) — pages here use inline SVG / emoji / data-URIs, and any
            # stray external ref must never block. The 200ms wait below lets
            # inline content paint before the screenshot.
            page.set_content(html, wait_until="domcontentloaded")
            page.wait_for_timeout(200)

            page.evaluate(f"""
              () => {{
                const H = {self.height};
                const lockRoot = el => {{
                  if (!el) return;
                  el.style.height = H + 'px';
                  el.style.minHeight = H + 'px';
                  el.style.maxHeight = H + 'px';
                  el.style.overflow = 'hidden';
                }};
                lockRoot(document.documentElement);
                lockRoot(document.body);
                const body = document.body;
                if (body && body.children && body.children.length === 1) {{
                  lockRoot(body.firstElementChild);
                }} else {{
                  const wrapper = body && body.querySelector('#app');
                  if (wrapper && wrapper.parentElement === body) lockRoot(wrapper);
                }}
              }}
            """)

            selector = f'[data-action-id="{input_action_id}"]'
            el = page.query_selector(selector)
            if el:
                tag = el.evaluate("e => e.tagName.toLowerCase()")
                if tag in ("input", "textarea"):
                    el.fill(value)
                    el.evaluate(
                        """(inp, val) => {
                          inp.setAttribute('value', val);
                          inp.dispatchEvent(new Event('input', {bubbles: true}));
                          inp.dispatchEvent(new Event('change', {bubbles: true}));
                        }""",
                        value,
                    )
                else:
                    page.evaluate(
                        """({sel, val}) => {
                          const el = document.querySelector(sel);
                          if (!el) return;
                          const inp = el.querySelector('input, textarea');
                          if (inp) {
                            inp.value = val;
                            inp.setAttribute('value', val);
                            inp.dispatchEvent(new Event('input', {bubbles: true}));
                            inp.dispatchEvent(new Event('change', {bubbles: true}));
                          }
                          else { el.textContent = val; }
                        }""",
                        {"sel": selector, "val": value},
                    )
            page.wait_for_timeout(100)

            page.screenshot(
                path=str(image_out),
                clip={
                    "x": 0, "y": 0,
                    "width": self.width, "height": self.height,
                },
            )
        finally:
            context.close()


def action_to_dict(a: Action) -> dict:
    return asdict(a)


# Color-per-action-type so a human eyeballing the overlay can quickly tell
# which elements are tappable vs swipeable vs typeable vs system bars.
_BBOX_COLORS: dict[str, tuple[int, int, int]] = {
    "tap":         (16, 185, 129),   # emerald
    "input":       (234, 179, 8),    # amber
    "type":        (234, 179, 8),
    "long_press":  (168, 85, 247),   # purple
    "swipe":       (236, 72, 153),   # pink
    "press_back":  (148, 163, 184),  # slate
    "press_home":  (148, 163, 184),
    "press_enter": (148, 163, 184),
    "open_app":    (59, 130, 246),
}
_BBOX_DEFAULT_COLOR = (239, 68, 68)  # red


def draw_bbox_overlay(
    image_path: str | Path,
    actions: list[Action],
    out_path: str | Path,
) -> Path:
    """Draw labeled bounding boxes over a screenshot and save a copy.

    The overlay copy is saved at ``out_path``; boxes are colored by
    ``action.type`` and labeled with ``<id> [<type>]``.
    """
    from PIL import Image, ImageDraw, ImageFont

    img = Image.open(image_path).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    font = None
    for candidate in (
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "/usr/share/fonts/opentype/ipafont-gothic/ipagp.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    ):
        try:
            font = ImageFont.truetype(candidate, 40)
            break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default()

    for a in actions:
        if (a.type or "").lower() == "display":
            continue
        if not a.bbox or len(a.bbox) != 4:
            continue
        x1, y1, x2, y2 = a.bbox
        rgb = _BBOX_COLORS.get(a.type.lower(), _BBOX_DEFAULT_COLOR)
        color = rgb + (255,)
        fill_color = rgb + (30,)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=6, fill=fill_color)

        label = f"{a.id} [{a.type}]"
        lx, ly = x1 + 8, max(0, y1 - 52)
        try:
            tb = draw.textbbox((lx, ly), label, font=font)
        except Exception:
            tb = (lx, ly, lx + 300, ly + 44)
        draw.rectangle(
            (tb[0] - 6, tb[1] - 4, tb[2] + 6, tb[3] + 4),
            fill=rgb + (220,),
        )
        draw.text((lx, ly), label, fill=(255, 255, 255, 255), font=font)

    merged = Image.alpha_composite(img, overlay).convert("RGB")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.save(out_path)
    return out_path


def draw_swipe_overlay(
    image_path: str | Path,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    label: str,
    out_path: str | Path,
) -> Path:
    """Overlay a finger-frame arrow + distance banner onto a viewport crop
    to signal a swipe gesture.

    ``(x1,y1)`` / ``(x2,y2)`` are finger-frame coordinates in the viewport
    crop: the finger starts at (x1,y1) and ends at (x2,y2). For a viewport
    that moves down, the finger swipes UP, so y2 < y1. ``image_path`` is a
    viewport-sized crop of the pre-swipe state.
    """
    from PIL import Image, ImageDraw, ImageFont

    img = Image.open(image_path).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    font = None
    for candidate in (
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "/usr/share/fonts/opentype/ipafont-gothic/ipagp.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    ):
        try:
            font = ImageFont.truetype(candidate, 44)
            break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default()

    img_w, img_h = img.size
    x1 = max(0, min(img_w - 1, int(x1)))
    y1 = max(0, min(img_h - 1, int(y1)))
    x2 = max(0, min(img_w - 1, int(x2)))
    y2 = max(0, min(img_h - 1, int(y2)))
    if abs(x2 - x1) < 8 and abs(y2 - y1) < 8:
        min_dist = min(360, max(180, img_h // 8))
        if y1 >= img_h // 2:
            y2 = max(0, y1 - min_dist)
        else:
            y2 = min(img_h - 1, y1 + min_dist)
    dy = y2 - y1
    direction = "down" if dy > 0 else ("up" if dy < 0 else "flat")
    blue = (37, 99, 235, 255)  # blue-600

    # Arrow in finger frame from (x1,y1) to (x2,y2). Head at (x2,y2).
    draw.line([(x1, y1), (x2, y2)], fill=blue, width=14)
    head = 36
    if direction == "down":
        tri = [
            (x2 - head, y2 - head),
            (x2 + head, y2 - head),
            (x2, y2 + head),
        ]
    elif direction == "up":
        tri = [
            (x2 - head, y2 + head),
            (x2 + head, y2 + head),
            (x2, y2 - head),
        ]
    else:
        tri = [(x2, y2)]  # degenerate
    draw.polygon(tri, fill=blue, outline=(255, 255, 255, 255))

    def _overlay_label(text: str) -> str:
        lines = [ln.strip() for ln in str(text or "").splitlines() if ln.strip()]
        if len(lines) >= 2 and lines[0].lower().startswith("goal:"):
            text = lines[1]
        elif lines:
            text = lines[-1]
        else:
            text = f"swipe {direction} {abs(dy)}px"
        return text if len(text) <= 42 else text[:41] + "…"

    # Bottom banner describing the swipe. Keep it small so it does not
    # obscure the app screen or turn the task image into a prompt card.
    banner_h = 112
    banner_w = min(920, img_w - 96)
    bx1 = (img_w - banner_w) // 2
    by1 = img_h - banner_h - 40
    bx2 = bx1 + banner_w
    by2 = by1 + banner_h
    draw.rectangle(
        [bx1, by1, bx2, by2],
        fill=(37, 99, 235, 210),
        outline=(255, 255, 255, 255),
        width=4,
    )
    banner_text = _overlay_label(label)
    try:
        tb = draw.textbbox((0, 0), banner_text, font=font)
        tw = tb[2] - tb[0]
        th = tb[3] - tb[1]
    except Exception:
        tw, th = 300, 40
    tx = bx1 + (banner_w - tw) // 2
    ty = by1 + (banner_h - th) // 2
    draw.text((tx, ty), banner_text, fill=(255, 255, 255, 255), font=font)

    merged = Image.alpha_composite(img, overlay).convert("RGB")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.save(out_path)
    return out_path


def draw_task_bbox_overlay(
    image_path: str | Path,
    actions: list[Action],
    task_action_id: str | None,
    task_coord: list[int] | None,
    task_label: str,
    out_path: str | Path,
) -> Path:
    """Draw bbox overlay highlighting only the task-relevant action.

    All elements are drawn as faint grey boxes. The task-relevant action
    (matched by ``task_action_id``) is drawn in bold red with a filled
    bounding box and a prominent label.
    """
    from PIL import Image, ImageDraw, ImageFont

    img = Image.open(image_path).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    def _load_font(size: int):
        for candidate in (
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
            "/usr/share/fonts/opentype/ipafont-gothic/ipagp.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        ):
            try:
                return ImageFont.truetype(candidate, size)
            except Exception:
                continue
        return ImageFont.load_default()

    font = None
    for candidate in (
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "/usr/share/fonts/opentype/ipafont-gothic/ipagp.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    ):
        try:
            font = ImageFont.truetype(candidate, 48)
            break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default()

    big_font = None
    for candidate in (
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "/usr/share/fonts/opentype/ipafont-gothic/ipagp.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    ):
        try:
            big_font = ImageFont.truetype(candidate, 64)
            break
        except Exception:
            continue
    if big_font is None:
        big_font = font

    label_font = None
    for candidate in (
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "/usr/share/fonts/opentype/ipafont-gothic/ipagp.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    ):
        try:
            label_font = ImageFont.truetype(candidate, 28)
            break
        except Exception:
            continue
    if label_font is None:
        label_font = font

    panel_step_font = _load_font(28)

    def _short(text: str, limit: int) -> str:
        text = str(text or "")
        return text if len(text) <= limit else text[: max(1, limit - 1)] + "…"

    grey = (180, 180, 180, 95)
    for a in actions:
        if not a.bbox or len(a.bbox) != 4:
            continue
        x1, y1, x2, y2 = a.bbox
        draw.rectangle([x1, y1, x2, y2], outline=grey, width=4)

    highlight = (239, 68, 68, 255)
    highlight_fill = (239, 68, 68, 48)
    target_action = None
    if task_action_id:
        for a in actions:
            if a.id == task_action_id:
                target_action = a
                break

    if target_action and target_action.bbox:
        x1, y1, x2, y2 = target_action.bbox
        draw.rectangle([x1, y1, x2, y2], outline=highlight, width=8, fill=highlight_fill)

        label_lines = [ln.strip() for ln in str(task_label or "").splitlines() if ln.strip()]
        if len(label_lines) >= 2:
            lines = [("step", _short(label_lines[1], 42))]
        else:
            lines = [("step", _short(task_label, 42))]
        panel_w = img.width - 64
        panel_h = 18 + 36 * len(lines)
        px1 = 32
        py1 = y1 - panel_h - 28
        if py1 < 84:
            py1 = y2 + 28
        if py1 + panel_h > img.height - 48:
            py1 = max(84, img.height - panel_h - 48)
        px2 = px1 + panel_w
        py2 = py1 + panel_h
        draw.rounded_rectangle(
            (px1, py1, px2, py2),
            radius=16,
            fill=(239, 68, 68, 242),
        )
        lx = px1 + 24
        cy = py1 + 14
        for kind, line in lines:
            draw.text(
                (lx, cy),
                line,
                fill=(255, 255, 255, 255),
                font=panel_step_font,
            )
            cy += 36
    elif task_action_id is None and "press_enter" in task_label.lower():
        img_w, img_h = img.size
        banner_h = 150
        banner_w = min(1040, img_w - 40)
        bx1 = (img_w - banner_w) // 2
        by1 = img_h - banner_h - 60
        bx2 = bx1 + banner_w
        by2 = by1 + banner_h
        draw.rectangle([bx1, by1, bx2, by2], fill=(239, 68, 68, 235),
                        outline=(255, 255, 255, 255), width=6)
        banner_text = task_label
        try:
            tb = draw.textbbox((0, 0), banner_text, font=big_font)
            tw = tb[2] - tb[0]
            th = tb[3] - tb[1]
        except Exception:
            tw, th = 400, 56
        tx = bx1 + (banner_w - tw) // 2
        ty = by1 + (banner_h - th) // 2
        draw.text((tx, ty), banner_text, fill=(255, 255, 255, 255),
                  font=big_font)

    merged = Image.alpha_composite(img, overlay).convert("RGB")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.save(out_path)
    return out_path
