"""Image-level quality gates for generated AppGen simulator environments."""
from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

from PIL import Image, ImageFilter, ImageStat


def _is_launcher_or_external_page(page_id: str, page: dict[str, Any] | None = None) -> bool:
    page = page or {}
    name = str(page.get("name") or "").lower()
    role = str(page.get("role") or "").lower()
    logical_id = str(page.get("id") or page.get("page_id") or "").lower()
    text = f"{page_id.lower()} {logical_id} {name} {role}"
    return (
        page_id in {"phone_home", "app_drawer"}
        or page_id.startswith("home_open_")
        or page_id.startswith("ext_app_")
        or page_id.startswith("external_app_")
        or logical_id in {"phone_home", "app_drawer"}
        or logical_id.startswith("home_open_")
        or logical_id.startswith("ext_app_")
        or logical_id.startswith("external_app_")
        or ("home-screen app shortcut" in text)
        or ("phone launcher home screen" in text)
        or ("app drawer" in text)
        or (name.startswith("open ") and "shortcut" in text)
    )


def _sample_unique_colors(img: Image.Image) -> int:
    small = img.convert("RGB").resize((108, 240))
    return len(set(small.getdata()))


def _valid_bbox(bbox: Any, w: int, h: int) -> tuple[bool, str]:
    if not isinstance(bbox, list) or len(bbox) != 4:
        return False, "bbox is not [x1,y1,x2,y2]"
    try:
        x1, y1, x2, y2 = [int(v) for v in bbox]
    except (TypeError, ValueError):
        return False, "bbox has non-integer coordinates"
    if x2 <= x1 or y2 <= y1:
        return False, f"bbox has non-positive area {bbox}"
    if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
        return False, f"bbox outside image bounds {bbox}"
    bw, bh = x2 - x1, y2 - y1
    # Compact GUI targets exist in real mobile apps: text links, small
    # overflow/menu icons, star/heart buttons, and dense chips can be
    # visually small while still valid. Hard-fail only near-point bboxes
    # that are effectively impossible to ground; leave compact-but-visible
    # targets to warning logic at the call site.
    if bw < 8 or bh < 8 or bw * bh < 96:
        return False, f"bbox too small for reliable grounding {bbox}"
    if bw * bh > 0.85 * w * h:
        return False, f"bbox covers most of screen {bbox}"
    return True, ""


def _iou(a: list[int], b: list[int]) -> float:
    ax1, ay1, ax2, ay2 = [int(v) for v in a]
    bx1, by1, bx2, by2 = [int(v) for v in b]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom else 0.0


def _local_region_stats(img: Image.Image, bbox: list[int]) -> tuple[float, float]:
    x1, y1, x2, y2 = [int(v) for v in bbox]
    pad = 8
    region = img.crop((
        max(0, x1 - pad),
        max(0, y1 - pad),
        min(img.width, x2 + pad),
        min(img.height, y2 + pad),
    )).convert("L")
    stat = ImageStat.Stat(region)
    edge = region.filter(ImageFilter.FIND_EDGES)
    return float(stat.stddev[0]), float(ImageStat.Stat(edge).mean[0])


def _ahash(img: Image.Image) -> int:
    small = img.convert("L").resize((8, 8))
    vals = list(small.getdata())
    avg = sum(vals) / len(vals)
    bits = 0
    for idx, val in enumerate(vals):
        if val >= avg:
            bits |= 1 << idx
    return bits


def _hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def _page_report(ui_path: Path, page_id: str, page: dict[str, Any]) -> dict[str, Any]:
    root = ui_path.parent
    img_rel = str(page.get("image", "") or "").strip()
    if not img_rel:
        return {
            "page_id": page_id,
            "ok": True,
            "image": "",
            "issues": [],
            "skipped": True,
        }
    img_path = root / img_rel
    issues: list[str] = []
    non_blocking: list[str] = []
    is_launcher = _is_launcher_or_external_page(page_id, page)
    if not img_path.exists() or img_path.is_dir():
        return {
            "page_id": page_id,
            "ok": False,
            "image": str(img_path),
            "issues": ["missing image file"],
        }

    try:
        img = Image.open(img_path).convert("RGB")
    except Exception as exc:
        return {
            "page_id": page_id,
            "ok": False,
            "image": str(img_path),
            "issues": [f"cannot open image: {exc}"],
        }

    w, h = img.size
    gray = img.convert("L")
    stat = ImageStat.Stat(gray)
    mean = float(stat.mean[0])
    std = float(stat.stddev[0])
    unique = _sample_unique_colors(img)
    edge = gray.filter(ImageFilter.FIND_EDGES)
    edge_mean = float(ImageStat.Stat(edge).mean[0])
    transitions = page.get("transitions") or []
    layout = page.get("layout") or {}

    if (w, h) != (1080, 2400):
        issues.append(f"unexpected image size {w}x{h}")
    visual_issues: list[str] = []
    if std < 8.0:
        visual_issues.append(f"near-blank luminance std={std:.2f}")
    if (mean < 10.0 or mean > 252.0) and std < 15.0:
        visual_issues.append(f"extreme luminance mean={mean:.2f} std={std:.2f}")
    if unique < 32:
        visual_issues.append(f"too few sampled colors={unique}")
    if edge_mean < 1.0:
        visual_issues.append(f"too little visual structure edge_mean={edge_mean:.2f}")
    if is_launcher:
        non_blocking.extend(visual_issues)
    else:
        issues.extend(visual_issues)
    if transitions and not layout:
        issues.append("transitions exist but layout is empty")
    if transitions and len(layout) < min(len(transitions), 2):
        issues.append(
            f"layout has too few elements layout={len(layout)} transitions={len(transitions)}"
        )

    bbox_rows: list[tuple[str, str, list[int]]] = []
    for t in transitions:
        eid = str(t.get("target_element") or "?")
        action = str(t.get("action") or "tap")
        bbox = t.get("icon_bbox")
        ok, reason = _valid_bbox(bbox, w, h)
        if not ok:
            if "_shortcut_" in eid and (
                "bbox too small for reliable grounding" in reason
                or "bbox covers most of screen" in reason
            ):
                non_blocking.append(f"{eid}: {reason}")
                continue
            if "bbox covers most of screen" in reason:
                non_blocking.append(f"{eid}: {reason}")
                continue
            if (
                action in ("swipe", "scroll_find")
                and (
                    "bbox too small for reliable grounding" in reason
                )
            ):
                non_blocking.append(f"{eid}: {reason}")
                continue
            issues.append(f"{eid}: {reason}")
            continue
        try:
            bx1, by1, bx2, by2 = [int(v) for v in bbox]
            bw, bh = bx2 - bx1, by2 - by1
        except (TypeError, ValueError):
            bw = bh = 0
        if (bw < 24 or bh < 24) and action not in ("swipe", "scroll_find"):
            non_blocking.append(
                f"{eid}: compact action bbox {bbox} "
                f"({bw}x{bh}); accepted as small GUI target"
            )
        bbox_i = [int(v) for v in bbox]
        if action not in ("swipe", "scroll_find"):
            local_std, local_edge = _local_region_stats(img, bbox_i)
            if local_std < 3.0 and local_edge < 0.5:
                issues.append(
                    f"{eid}: bbox region lacks visible control detail "
                    f"std={local_std:.2f} edge={local_edge:.2f}"
                )
        bbox_rows.append((eid, action, bbox_i))

    for i, (eid_a, action_a, bbox_a) in enumerate(bbox_rows):
        for eid_b, action_b, bbox_b in bbox_rows[i + 1:]:
            if _iou(bbox_a, bbox_b) >= 0.92 and (eid_a, action_a) != (eid_b, action_b):
                # Swipe/scroll_find bboxes are gesture start/drag regions,
                # not tap hit targets. They can legitimately cover the same
                # list row or scroll area that later receives a tap after the
                # gesture reveals content. Hard-fail only same-gesture click
                # ambiguity, where two tap-like actions cannot be separated.
                if {action_a, action_b} & {"swipe", "scroll_find"}:
                    non_blocking.append(
                        f"overlapping gesture/action bboxes "
                        f"{eid_a}/{action_a} and {eid_b}/{action_b}"
                    )
                else:
                    issues.append(
                        f"overlapping action bboxes {eid_a}/{action_a} and "
                        f"{eid_b}/{action_b}"
                    )
                break

    return {
        "page_id": page_id,
        "ok": not issues,
        "image": str(img_path),
        "issues": issues,
        "warnings": non_blocking,
        "launcher_chrome": is_launcher,
        "size": [w, h],
        "luminance_mean": round(mean, 2),
        "luminance_std": round(std, 2),
        "sampled_unique_colors": unique,
        "edge_mean": round(edge_mean, 2),
        "n_transitions": len(transitions),
        "n_layout": len(layout),
        "ahash": _ahash(img),
    }


def audit_env_images_path(ui_path: str | Path) -> dict[str, Any]:
    path = Path(ui_path)
    ui = json.loads(path.read_text(encoding="utf-8"))
    page_reports = [
        _page_report(path, pid, page)
        for pid, page in sorted((ui.get("pages") or {}).items())
    ]
    bad = [r for r in page_reports if not r["ok"]]
    near_duplicates: list[dict[str, Any]] = []
    for i, left in enumerate(page_reports):
        for right in page_reports[i + 1:]:
            if not left.get("ok") or not right.get("ok"):
                continue
            if left.get("skipped") or right.get("skipped"):
                continue
            if left.get("launcher_chrome") or right.get("launcher_chrome"):
                continue
            dist = _hamming(int(left["ahash"]), int(right["ahash"]))
            if dist <= 3:
                near_duplicates.append({
                    "page_a": left["page_id"],
                    "page_b": right["page_id"],
                    "hash_distance": dist,
                })
                break
    stds = [r.get("luminance_std", 0.0) for r in page_reports]
    if near_duplicates:
        for nd in near_duplicates[:5]:
            print(f"[image-audit][warn] near-duplicate (non-blocking): "
                  f"{nd['page_a']} ↔ {nd['page_b']} (dist={nd['hash_distance']})")
    warnings = [
        f"near-duplicate screenshots: {r['page_a']} and {r['page_b']} "
        f"(hash_distance={r['hash_distance']})"
        for r in near_duplicates[:20]
    ]
    for r in page_reports:
        for warning in r.get("warnings", [])[:5]:
            warnings.append(f"{r['page_id']}: {warning}")
    env_ok = not bad and bool(page_reports)
    return {
        "ok": env_ok,
        "path": str(path),
        "n_pages": len(page_reports),
        "n_bad_pages": len(bad),
        "mean_luminance_std": round(statistics.mean(stds), 2) if stds else 0.0,
        "bad_pages": bad[:20],
        "issues": [],
        "warnings": warnings[:40],
        "near_duplicate_pages": near_duplicates[:20],
    }


def audit_env_images_paths(paths: list[str | Path]) -> dict[str, Any]:
    reports = [audit_env_images_path(path) for path in paths]
    return {
        "ok": bool(reports) and all(r["ok"] for r in reports),
        "count": len(reports),
        "reports": reports,
    }
