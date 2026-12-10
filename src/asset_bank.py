"""Inject real Unsplash photos into LLM-generated page HTML.

The asset bank (built by scripts/build_asset_bank.py into /data/assets) maps
  category -> slot -> ["category/slot/NNN.jpg", ...]
via /data/assets/index.json. The page LLM emits a media placeholder as

    <img class="ua" data-kind="hero|card|avatar|place" ...>   (no src)

At page-finalize time `inject_real_assets()` fills each marker's `src` with a
real photograph encoded as a base64 data-URI, chosen DETERMINISTICALLY from
(category, kind, page-key, occurrence) so the same page always renders the
same images but different pages/kinds differ. If the bank is absent or the
category is unknown, the HTML is returned unchanged (markers fall back to the
LLM's own styling), so this is safe off-cluster.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import urllib.parse
import urllib.request
from functools import lru_cache
from pathlib import Path

ASSET_ROOT = "/data/assets"
CACHE_ROOT = "/data/assets_cache"  # on-demand Unsplash downloads

# matches an <img ...> tag that carries data-kind="..."
_IMG_RE = re.compile(r'<img\b[^>]*?\bdata-kind\s*=\s*["\']([a-z_]+)["\'][^>]*?>', re.I)
_SRC_RE = re.compile(r'\bsrc\s*=\s*["\'][^"\']*["\']', re.I)
_STYLE_RE = re.compile(r'\bstyle\s*=\s*"([^"]*)"', re.I)
_DQ_RE = re.compile(r'\bdata-q\s*=\s*["\']([^"\']+)["\']', re.I)
_GRAD_RE = re.compile(r'background(?:-image)?\s*:\s*[^;"]*gradient[^;"]*;?', re.I)

# Unsplash on-demand search (content-matched real photos).
_UNSPLASH_API = "https://api.unsplash.com/search/photos"
_SLOT_ORIENT = {"hero": "landscape", "place": "landscape", "card": "squarish", "avatar": "squarish"}


@lru_cache(maxsize=8192)
def _unsplash_search(query: str, orientation: str, key: str, cache_dir: str = CACHE_ROOT) -> tuple:
    """Return raw Unsplash image URLs for `query`.

    Disk-cached (cache_dir/search/<hash>.json) so re-runs and other gen jobs
    never re-spend API quota on a query already searched. In-process lru_cache
    on top. Returns () on miss/error -> caller falls back to the local bank.
    """
    if not key or not query:
        return ()
    qn = query.strip().lower()[:60]
    h = hashlib.md5(f"{qn}|{orientation}".encode("utf-8")).hexdigest()
    cpath = Path(cache_dir) / "search" / f"{h}.json"
    if cpath.exists():
        try:
            return tuple(json.loads(cpath.read_text()))
        except Exception:
            pass
    try:
        q = urllib.parse.quote(qn)
        url = f"{_UNSPLASH_API}?query={q}&per_page=8&orientation={orientation}&content_filter=high"
        req = urllib.request.Request(
            url, headers={"Authorization": f"Client-ID {key}", "Accept-Version": "v1"}
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read())
        urls = [
            p["urls"]["raw"] for p in data.get("results", [])
            if isinstance(p.get("urls"), dict) and p["urls"].get("raw")
        ]
        cpath.parent.mkdir(parents=True, exist_ok=True)
        cpath.write_text(json.dumps(urls))
        return tuple(urls)
    except Exception:
        return ()


def _fetch_uri_cached(raw_url: str, w: int, cache_dir: str) -> str:
    """Download a sized Unsplash image to disk cache, return base64 data-URI."""
    sized = f"{raw_url}&w={w}&q=80&fm=jpg&fit=crop"
    h = hashlib.md5(sized.encode("utf-8")).hexdigest()
    cache_path = Path(cache_dir) / f"{h}.jpg"
    if cache_path.exists():
        return _data_uri(str(cache_path))
    try:
        req = urllib.request.Request(sized, headers={"User-Agent": "appgen/1.0"})
        with urllib.request.urlopen(req, timeout=25) as r:
            data = r.read()
        if len(data) < 1500:
            return ""
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(data)
        _data_uri.cache_clear()
        return _data_uri(str(cache_path))
    except Exception:
        return ""


@lru_cache(maxsize=4)
def _index(root: str) -> dict:
    p = Path(root) / "index.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


@lru_cache(maxsize=2048)
def _data_uri(abs_path: str) -> str:
    try:
        data = Path(abs_path).read_bytes()
    except Exception:
        return ""
    if len(data) < 1000:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")


def _slot_files(idx: dict, category: str, kind: str) -> list[str]:
    cat = idx.get(category) or {}
    if cat.get(kind):
        return cat[kind]
    # graceful fallback within the same category: prefer card, then any slot
    for alt in ("card", "hero", "place", "avatar"):
        if cat.get(alt):
            return cat[alt]
    for v in cat.values():
        if v:
            return v
    return []


def _stable_offset(key: str, kind: str) -> int:
    return int(hashlib.md5(f"{key}:{kind}".encode("utf-8")).hexdigest()[:8], 16)


def has_bank(root: str = ASSET_ROOT) -> bool:
    return bool(_index(root))


_SLOT_W = {"hero": 1000, "place": 1000, "card": 600, "avatar": 320}


def _apply_style(tag: str) -> str:
    """Drop placeholder gradient + force object-fit:cover so the real photo
    fills its styled box without distorting/breaking the layout."""
    m = _STYLE_RE.search(tag)
    extra = "object-fit:cover;display:block;"
    if m:
        style = _GRAD_RE.sub("", m.group(1)).strip().rstrip(";")
        if "object-fit" not in style:
            style = (style + ";" if style else "") + extra
        return _STYLE_RE.sub(f'style="{style}"', tag, count=1)
    return tag[:-1].rstrip() + f' style="{extra}">'


def inject_real_assets(
    html: str,
    category: str,
    page_key: str,
    root: str = ASSET_ROOT,
    api_key: str = "",
    cache_dir: str = CACHE_ROOT,
) -> str:
    """Fill <img data-kind=...> markers with real photos.

    If the marker carries `data-q` (what the image should depict) and an
    Unsplash `api_key` is available, fetch a CONTENT-MATCHED photo by search
    (cached on disk). Otherwise fall back to the prebuilt category bank.
    Always normalises styling (object-fit:cover, no gradient) so injected
    photos can't break the layout.
    """
    if not html or "data-kind" not in html:
        return html
    idx = _index(root)
    has_local = bool(idx and category in idx)
    if not has_local and not api_key:
        return html

    counters: dict[str, int] = {}

    def repl(m: re.Match) -> str:
        tag = m.group(0)
        kind = m.group(1).lower()
        n = counters.get(kind, 0)
        counters[kind] = n + 1
        off = _stable_offset(page_key, kind) + n

        uri = ""
        # 1) content-matched on-demand search (preferred when data-q present)
        if api_key:
            qm = _DQ_RE.search(tag)
            query = (qm.group(1) if qm else "").strip()
            if query:
                urls = _unsplash_search(query, _SLOT_ORIENT.get(kind, "squarish"), api_key)
                if urls:
                    # prefer the top (most relevant) results; small spread for variety
                    top = urls[: min(3, len(urls))]
                    uri = _fetch_uri_cached(top[off % len(top)], _SLOT_W.get(kind, 600), cache_dir)
        # 2) fall back to the prebuilt category bank
        if not uri and has_local:
            files = _slot_files(idx, category, kind)
            if files:
                uri = _data_uri(str(Path(root) / files[off % len(files)]))
        if not uri:
            return tag

        if _SRC_RE.search(tag):
            tag = _SRC_RE.sub(f'src="{uri}"', tag, count=1)
        else:
            tag = tag[:-1].rstrip() + f' src="{uri}">'
        return _apply_style(tag)

    return _IMG_RE.sub(repl, html)
