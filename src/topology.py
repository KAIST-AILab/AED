"""Render a clean, readable PNG of the page topology.

Each page is a compact rounded node showing `page_N` + its semantic id.
Pages are arranged in columns by BFS depth (layer 0 = root on the left).
All transitions are drawn as faint gray arrows; task paths are overlaid
in distinct colors so the task flow is visible at a glance. A right-side
legend lists the tasks with their path in semantic ids.

The renderer is tuned to stay readable for apps with up to ~70 pages.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


_TASK_COLORS = [
    "#e74c3c", "#27ae60", "#2980b9", "#f39c12",
    "#8e44ad", "#16a085", "#d35400", "#c0392b",
    "#1abc9c", "#9b59b6", "#e67e22", "#34495e",
]
_ROOT_FILL = "#c0392b"
_ROOT_EDGE = "#7a1f12"
_PAGE_FILL = "#2c3e50"
_PAGE_EDGE = "#1b2633"
_BASE_EDGE = "#cfd6dd"


def _short(label: str, n: int) -> str:
    if len(label) <= n:
        return label
    return label[: n - 1] + "…"


def draw_topology(
    ui_structure: dict[str, Any],
    out_path: str | Path,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pages: dict[str, dict] = ui_structure.get("pages", {}) or {}
    tasks: list[dict] = ui_structure.get("tasks", []) or []
    app_block = ui_structure.get("app", {}) or {}
    app_name = app_block.get("name", "App")
    root_page = app_block.get("root_page") or ui_structure.get("root_page") or ""

    # ── Page → outgoing targets (skip self-loops & nav chrome) ──
    adj: dict[str, set[str]] = {pid: set() for pid in pages}
    for pid, pdata in pages.items():
        for t in pdata.get("transitions", []) or []:
            tgt = t.get("target_page", "")
            eid = (t.get("target_element") or "").lower()
            if not tgt or tgt == pid or tgt not in pages:
                continue
            # bottom nav bars dominate every page — drop them from the base
            # edge set so the diagram isn't swamped by nav clutter.
            if "nav_" in eid or "bottom_nav" in eid:
                continue
            adj[pid].add(tgt)

    # ── Depth (BFS from root; fall back to stored depth) ──
    depths: dict[str, int] = {}
    if root_page in pages:
        depths[root_page] = 0
        q: deque[str] = deque([root_page])
        while q:
            cur = q.popleft()
            for nb in adj.get(cur, set()):
                if nb not in depths:
                    depths[nb] = depths[cur] + 1
                    q.append(nb)
    for pid, pdata in pages.items():
        if pid not in depths:
            d = pdata.get("depth", -1)
            depths[pid] = d if d >= 0 else 0
    # Orphans that still landed at -1 → push to the far right.
    max_known = max((d for d in depths.values() if d >= 0), default=0)
    for pid in depths:
        if depths[pid] < 0:
            depths[pid] = max_known + 1
    max_depth = max(depths.values(), default=0)

    # ── Column layout ──
    columns: dict[int, list[str]] = {}
    for pid in sorted(pages, key=lambda p: (depths[p], p)):
        columns.setdefault(depths[pid], []).append(pid)

    # Box geometry tuned for readability at both 10 and 70 pages.
    BOX_W = 2.6
    BOX_H = 0.85
    COL_GAP = 4.5
    row_gap_map = {
        True:  0.45,   # dense columns (>= 10 nodes)
        False: 0.75,
    }

    pos: dict[str, tuple[float, float]] = {}
    for d in range(max_depth + 1):
        col = columns.get(d, [])
        if not col:
            continue
        dense = len(col) >= 10
        row_gap = row_gap_map[dense]
        total_h = len(col) * BOX_H + max(0, len(col) - 1) * row_gap
        y_top = total_h / 2
        x = d * COL_GAP
        for i, pid in enumerate(col):
            cy = y_top - i * (BOX_H + row_gap) - BOX_H / 2
            pos[pid] = (x, cy)

    # ── Task edge lookup (resolved pid-level hops) ──
    task_edges: dict[tuple[str, str], list[int]] = {}
    for i, task in enumerate(tasks):
        path = task.get("path") or []
        for j in range(len(path) - 1):
            a, b = path[j], path[j + 1]
            if a in pages and b in pages and a != b:
                task_edges.setdefault((a, b), []).append(i)

    # ── Figure sizing ──
    xs = [p[0] for p in pos.values()] or [0.0]
    ys = [p[1] for p in pos.values()] or [0.0]
    fig_w = max(12.0, (max(xs) - min(xs)) + BOX_W + 6.0)
    fig_h = max(8.0, (max(ys) - min(ys)) + BOX_H + 3.0)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(min(xs) - 2.5, max(xs) + BOX_W + 4.0)
    ax.set_ylim(min(ys) - 2.0, max(ys) + 3.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(
        f"UI Topology  ·  {app_name}  ·  "
        f"{len(pages)} pages  ·  {len(tasks)} tasks  ·  "
        f"depth {max_depth}",
        fontsize=15, fontweight="bold", pad=16,
    )

    # ── Column headers ──
    header_y = max(ys) + 1.5
    for d in range(max_depth + 1):
        if d not in columns:
            continue
        ax.text(
            d * COL_GAP + BOX_W / 2, header_y,
            f"depth {d}  ({len(columns[d])})",
            ha="center", va="bottom",
            fontsize=10, color="#6c7a89", fontweight="bold",
        )

    # ── Base edges (all transitions, light) ──
    drawn_base: set[tuple[str, str]] = set()
    for src, targets in adj.items():
        for tgt in targets:
            key = (src, tgt)
            if key in drawn_base:
                continue
            drawn_base.add(key)
            sx, sy = pos[src]
            tx, ty = pos[tgt]
            # Start from right edge of src box, end on left edge of tgt
            sx_e = sx + BOX_W / 2
            tx_e = tx - BOX_W / 2
            sy_e = sy
            ty_e = ty
            rad = 0.08 if tx > sx else -0.18
            arr = FancyArrowPatch(
                (sx_e, sy_e), (tx_e, ty_e),
                arrowstyle="-|>,head_width=3,head_length=4",
                connectionstyle=f"arc3,rad={rad}",
                color=_BASE_EDGE, lw=0.7, alpha=0.55,
            )
            ax.add_patch(arr)

    # ── Task edges (drawn on top) ──
    for (src, tgt), tidxs in task_edges.items():
        color = _TASK_COLORS[tidxs[0] % len(_TASK_COLORS)]
        sx, sy = pos[src]
        tx, ty = pos[tgt]
        sx_e = sx + BOX_W / 2
        tx_e = tx - BOX_W / 2
        rad = 0.12 if tx > sx else -0.25
        arr = FancyArrowPatch(
            (sx_e, sy), (tx_e, ty),
            arrowstyle="-|>,head_width=5,head_length=6",
            connectionstyle=f"arc3,rad={rad}",
            color=color, lw=2.4, alpha=0.92,
        )
        ax.add_patch(arr)

    # ── Nodes ──
    for pid, (cx, cy) in pos.items():
        is_root = pid == root_page
        fill = _ROOT_FILL if is_root else _PAGE_FILL
        edge = _ROOT_EDGE if is_root else _PAGE_EDGE
        box = FancyBboxPatch(
            (cx - BOX_W / 2, cy - BOX_H / 2), BOX_W, BOX_H,
            boxstyle="round,pad=0.04,rounding_size=0.14",
            fc=fill, ec=edge, lw=1.4,
        )
        ax.add_patch(box)

        sem = pages[pid].get("semantic_id") or pid
        header = pid
        body = _short(sem, 28) if sem != pid else ""
        if body:
            ax.text(
                cx, cy + 0.14, header,
                ha="center", va="center",
                fontsize=8, fontweight="bold", color="white",
            )
            ax.text(
                cx, cy - 0.18, body,
                ha="center", va="center",
                fontsize=7, color="#ecf0f1",
            )
        else:
            ax.text(
                cx, cy, header,
                ha="center", va="center",
                fontsize=9, fontweight="bold", color="white",
            )

    # ── Legend ──
    handles = [
        mpatches.Patch(
            color=_ROOT_FILL,
            label=f"Root page: {root_page}" if root_page else "Root page",
        ),
        mpatches.Patch(color=_PAGE_FILL, label="Other pages"),
        mpatches.Patch(color=_BASE_EDGE, label="All transitions"),
    ]
    for i, task in enumerate(tasks):
        color = _TASK_COLORS[i % len(_TASK_COLORS)]
        desc = _short(task.get("description", "") or task.get("id", ""), 48)
        path_semantic = task.get("path_semantic") or task.get("path") or []
        path_str = " → ".join(_short(p, 14) for p in path_semantic)
        label = f"T{i + 1}: {desc}\n       {path_str}"
        handles.append(mpatches.Patch(color=color, label=label))
    legend = ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 0.0),
        fontsize=8,
        framealpha=0.95,
        handlelength=1.4,
        borderaxespad=0.6,
    )
    legend.get_frame().set_edgecolor("#bdc3c7")

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=160, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    return out_path
