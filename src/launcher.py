"""Launcher wrapper for AppGen simulator configs.

The launcher is part of the generated MDP, not a post-hoc augmentation:
tasks start from ``phone_home`` and enter the app through ``open_app`` or
via the app drawer. The target app is intentionally not rendered on the
phone home screen, so home cannot leak the task app name or icon.
"""
from __future__ import annotations

import json
import os
import random
import shutil
import tempfile
import threading
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from .difficulty import horizon_floor, repair_difficulty_dict


_REGISTRY_THREAD_LOCK = threading.Lock()
_SOURCE_INDEX_THREAD_LOCK = threading.Lock()


def launcher_hops(mode: str) -> int:
    if mode == "auto":
        return 2
    if mode == "none":
        return 0
    if mode in {"direct", "open_app"}:
        return 1
    if mode == "drawer":
        return 2
    raise ValueError(f"unknown launcher mode: {mode}")


def normalize_difficulty_for_launcher(
    final_difficulty: dict[str, Any],
    mode: str,
) -> dict[str, Any]:
    """Make a final difficulty feasible after launcher pages are prepended.

    The in-app planner needs at least a 3-page task path. A launcher wrapper
    then prepends 1-2 pages, so final ``max_task_path`` must be at least
    ``3 + launcher_hops(mode)``. Without this normalization, strict difficulty
    correctly rejects every low-horizon launcher env and curriculum rounds are
    wasted on impossible proposals.
    """
    diff = repair_difficulty_dict(final_difficulty)
    hops = launcher_hops(mode)
    if hops <= 0:
        return diff
    out = dict(diff)
    out["max_task_path"] = max(int(out["max_task_path"]), 3 + hops)
    return repair_difficulty_dict(out)


def planner_difficulty_for_launcher(
    final_difficulty: dict[str, Any],
    mode: str,
) -> dict[str, Any]:
    """Reserve path budget for launcher pages before planning the app body."""
    diff = normalize_difficulty_for_launcher(final_difficulty, mode)
    hops = launcher_hops(mode)
    if hops <= 0:
        return diff
    planned = dict(diff)
    planned["max_task_path"] = max(3, int(diff["max_task_path"]) - hops)
    return repair_difficulty_dict(planned)


def _accent(app: dict[str, Any]) -> str:
    ds = (app.get("design_system") or {})
    return str(ds.get("accent") or "#1D4ED8")




def load_launcher_registry(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    apps = data.get("apps") or []
    return [a for a in apps if isinstance(a, dict)]


def save_launcher_registry(path: Path, apps: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = yaml.safe_dump(
        {"apps": apps}, sort_keys=False, allow_unicode=True
    )
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    finally:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass


def upsert_launcher_app(
    apps: list[dict[str, Any]],
    *,
    app_id: str,
    name: str,
    category: str,
    root_page: str = "",
    output_dir: str = "",
) -> list[dict[str, Any]]:
    # Identity is the env's output_dir (a globally unique path), NOT the
    # app_id: two independently generated apps can legitimately end up with the
    # same name -> same slug-derived app_id. Re-running the SAME env (same
    # output_dir) updates its row in place; a DIFFERENT env that collides on
    # app_id gets a disambiguated unique app_id so both apps coexist in the
    # launcher instead of one silently overwriting the other.
    out = [
        a for a in apps
        if (str(a.get("output_dir") or "") != str(output_dir or ""))
        or not output_dir
    ]
    if not output_dir:
        # No stable identity to dedup on — fall back to app_id replacement.
        out = [a for a in out if a.get("app_id") != app_id]
    existing_ids = {str(a.get("app_id") or "") for a in out}
    unique_id = app_id
    suffix = 2
    while unique_id in existing_ids:
        unique_id = f"{app_id}_{suffix}"
        suffix += 1
    row = {
        "app_id": unique_id,
        "name": name,
        "category": category,
        "root_page": root_page,
        "output_dir": output_dir,
    }
    out.append(row)
    return out


def launcher_source_is_launchable(output_dir: str | Path) -> bool:
    """Return whether an external app has a resolvable real first screen.

    Do not cache negative results here.  Online generation can probe an output
    directory before its renderer has committed ``ui_structure.json`` and the
    first-screen image; caching that transient miss would make the completed
    app remain unlaunchable for the rest of the worker's lifetime.
    """
    output = Path(output_dir)
    ui_path = output / "ui_structure.json"
    if not ui_path.is_file():
        return False
    try:
        ui = json.loads(ui_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(ui, dict):
        return False
    app = ui.get("app") or {}
    if not isinstance(app, dict):
        return False
    launcher = app.get("launcher") or {}
    if not isinstance(launcher, dict):
        launcher = {}
    root = str(
        launcher.get("app_root_page") or app.get("root_page") or ""
    ).strip()
    pages = ui.get("pages") or {}
    if not isinstance(pages, dict):
        return False
    page = pages.get(root) or {}
    if not isinstance(page, dict):
        return False
    image = str(page.get("image") or "").strip()
    return bool(root and image and (output / image).is_file())


def _launcher_alias(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return "".join(char for char in text if char.isalnum())


LauncherSourceRow = tuple[str, str, str, str]


@lru_cache(maxsize=32)
def _launcher_registry_snapshot(
    path_text: str, mtime_ns: int, size: int
) -> tuple[LauncherSourceRow, ...]:
    del mtime_ns, size  # cache-key-only file version markers
    path = Path(path_text)
    rows = load_launcher_registry(path)
    return tuple(
        (
            str(row.get("app_id") or ""),
            str(row.get("name") or ""),
            str(row.get("category") or ""),
            str(row.get("output_dir") or ""),
        )
        for row in rows
        if str(row.get("output_dir") or "").strip()
    )


@lru_cache(maxsize=8)
def _launcher_pool_snapshot(source_spec: str) -> tuple[LauncherSourceRow, ...]:
    """Index fully materialised primary apps under configured pool roots.

    Old portable pools sometimes kept an empty external ``output_dir`` even
    though an environment for that logical app exists elsewhere in ENV_POOL.
    The index is built once per process and is used only as a conservative
    exact-alias fallback after the direct path and launcher registry fail.
    """
    rows: list[LauncherSourceRow] = []
    seen_outputs: set[str] = set()
    for raw_root in source_spec.split(os.pathsep):
        root_text = raw_root.strip()
        if not root_text:
            continue
        root = Path(root_text)
        if not root.is_dir():
            continue
        try:
            ui_paths = root.rglob("ui_structure.json")
            for ui_path in ui_paths:
                output = str(ui_path.parent.resolve())
                if output in seen_outputs:
                    continue
                try:
                    ui = json.loads(ui_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if not isinstance(ui, dict):
                    continue
                app = ui.get("app") or {}
                if not isinstance(app, dict):
                    continue
                launcher = app.get("launcher") or {}
                if not isinstance(launcher, dict):
                    launcher = {}
                app_root = str(
                    launcher.get("app_root_page")
                    or app.get("root_page")
                    or ""
                ).strip()
                pages = ui.get("pages") or {}
                if not isinstance(pages, dict):
                    continue
                page = pages.get(app_root) or {}
                if not isinstance(page, dict):
                    continue
                image = str(page.get("image") or "").strip()
                if not (
                    app_root
                    and image
                    and (ui_path.parent / image).is_file()
                ):
                    continue
                seen_outputs.add(output)
                rows.append(
                    (
                        str(
                            app.get("application_id")
                            or app.get("app_id")
                            or ""
                        ),
                        str(
                            app.get("name")
                            or launcher.get("target_app_name")
                            or ""
                        ),
                        str(
                            app.get("category_name")
                            or app.get("category")
                            or ""
                        ),
                        output,
                    )
                )
        except OSError:
            continue
    return tuple(rows)


def _resolve_unique_launcher_alias(
    meta: dict[str, Any],
    rows: tuple[LauncherSourceRow, ...],
    *,
    validate_sources: bool = True,
) -> str:
    """Resolve only an exact, filesystem-valid, unambiguous logical app."""
    wanted_name = _launcher_alias(meta.get("name"))
    wanted_id = _launcher_alias(meta.get("app_id"))

    def _outputs(index: int, wanted: str) -> set[str]:
        if not wanted:
            return set()
        return {
            row[3]
            for row in rows
            if _launcher_alias(row[index]) == wanted
            and row[3]
            and (
                not validate_sources
                or launcher_source_is_launchable(row[3])
            )
        }

    by_name = _outputs(1, wanted_name)
    by_id = _outputs(0, wanted_id)
    if by_name and by_id:
        candidates = by_name & by_id
    else:
        candidates = by_name or by_id
    return next(iter(candidates)) if len(candidates) == 1 else ""


def resolve_launcher_output_dir(
    meta: dict[str, Any], registry_path: str | Path | None = None
) -> str:
    """Resolve a launcher target to one unambiguous, launchable app source.

    New environments carry a direct output_dir.  Older portable pools may
    contain an empty/stale path; for those, recover only an exact unique app
    name/app-id alias from the configured launcher registry and then the
    configured source pools. Ambiguous matches remain inert rather than
    opening the wrong generated variant.
    """
    direct = str(meta.get("output_dir") or "").strip()
    if direct and launcher_source_is_launchable(direct):
        return direct

    configured = registry_path or os.environ.get("LAUNCHER_REGISTRY")
    if configured:
        path = Path(configured)
        try:
            stat = path.stat()
        except OSError:
            pass
        else:
            rows = _launcher_registry_snapshot(
                str(path), int(stat.st_mtime_ns), int(stat.st_size)
            )
            resolved = _resolve_unique_launcher_alias(meta, rows)
            if resolved:
                return resolved

    source_spec = str(
        os.environ.get("LAUNCHER_SOURCE_ROOTS")
        or os.environ.get("ENV_POOL")
        or ""
    ).strip()
    if source_spec:
        # ``functools.lru_cache`` protects its cache dictionary but does not
        # coalesce concurrent misses. AppGen resets many environment slots in
        # a thread pool; on the first reset every slot can otherwise rglob and
        # parse the complete source pool independently. Serialize the cached
        # lookup so only the first caller builds the snapshot and every waiter
        # observes that result.
        with _SOURCE_INDEX_THREAD_LOCK:
            source_rows = _launcher_pool_snapshot(source_spec)
        resolved = _resolve_unique_launcher_alias(
            meta,
            source_rows,
            validate_sources=False,
        )
        if resolved:
            return resolved
    return ""


def register_launcher_app(
    path: Path,
    *,
    app_id: str,
    name: str,
    category: str,
    root_page: str = "",
    output_dir: str,
) -> list[dict[str, Any]]:
    """Atomically register one fully materialised launcher app.

    Online UED can generate several environments concurrently.  The lock
    covers the complete read/modify/write transaction so two successful
    generators cannot overwrite each other's registry rows.  Callers must
    only register after ``ui_structure.json`` exists; an empty output path
    would create a visible icon that can never be launched.
    """
    if not output_dir:
        raise ValueError("launcher apps must be registered with an output_dir")
    if not launcher_source_is_launchable(output_dir):
        raise ValueError(
            "launcher app must have a readable ui_structure and first-screen image: "
            f"{output_dir}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".lock")
    with _REGISTRY_THREAD_LOCK:
        with open(lock_path, "a+", encoding="utf-8") as lock_file:
            try:
                import fcntl

                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            except (ImportError, OSError):
                # AppGen's production targets are Linux and support flock.
                # Keep a best-effort fallback for non-POSIX development
                # environments; save_launcher_registry is still atomic
                # against partial reads.
                pass
            apps = load_launcher_registry(path)
            apps = upsert_launcher_app(
                apps,
                app_id=app_id,
                name=name,
                category=category,
                root_page=root_page,
                output_dir=output_dir,
            )
            save_launcher_registry(path, apps)
            return apps


HOME_SLOTS = 8
DRAWER_SLOTS = 20


def select_installed_apps(
    registry_apps: list[dict[str, Any]],
    *,
    current_app: dict[str, Any],
    max_apps: int = DRAWER_SLOTS,
    max_per_category: int = 2,
) -> list[dict[str, Any]]:
    """Return installed app descriptors for phone_home and app_drawer.

    Only includes the current app + registry apps. No system fillers —
    during UED training, the registry grows naturally as new envs are
    generated, progressively filling the launcher.
    """
    current_id = str(current_app.get("app_id") or "")
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for app in [current_app, *registry_apps]:
        app_id = str(app.get("app_id") or app.get("name") or "").strip()
        name = str(app.get("name") or app_id).strip()
        if not app_id or app_id in seen:
            continue
        # The current app is being generated and is routed to its local root.
        # Every *other* visible icon must already have a concrete environment
        # to launch.  Stale/placeholder registry rows are excluded instead of
        # producing an ext_app_* stub with no usable first screen.
        if app is not current_app:
            output_dir = str(app.get("output_dir") or "").strip()
            if not output_dir or not launcher_source_is_launchable(output_dir):
                continue
        seen.add(app_id)
        merged.append({
            "app_id": app_id,
            "name": name,
            "category": str(app.get("category") or "unknown"),
            "output_dir": str(app.get("output_dir") or ""),
        })

    counts: dict[str, int] = {}
    selected: list[dict[str, Any]] = [
        app for app in merged if app.get("app_id") == current_id
    ]
    for app in selected:
        cat = str(app.get("category") or "unknown")
        counts[cat] = counts.get(cat, 0) + 1

    candidates = [app for app in merged if app.get("app_id") != current_id]
    random.shuffle(candidates)

    for app in candidates:
        cat = str(app.get("category") or "unknown")
        if counts.get(cat, 0) >= max_per_category:
            continue
        selected.append(app)
        counts[cat] = counts.get(cat, 0) + 1
        if len(selected) >= max_apps:
            break

    return selected[:max_apps]


def neutralize_unmounted_external_transitions(
    pages: dict[str, Any], unresolved_ids: set[str]
) -> int:
    """Make launcher icons for unresolved external apps inert in-place.

    The rendered icon may remain visible in an older/prebuilt environment, but
    it must not navigate to an image-less ``ext_app_*`` stub.  Removing only
    the executable transition gives the desired simulator behavior: a tap on
    that area is a normal dead tap and the page, image, state, and back stack
    all remain unchanged.
    """
    unresolved = {str(pid) for pid in unresolved_ids if pid}
    if not unresolved:
        return 0

    removed = 0
    for pdata in pages.values():
        if not isinstance(pdata, dict):
            continue
        transitions = pdata.get("transitions") or []
        if not isinstance(transitions, list):
            continue
        kept: list[dict[str, Any]] = []
        for transition in transitions:
            if not isinstance(transition, dict):
                continue

            branches = transition.get("branches")
            if isinstance(branches, list) and branches:
                kept_branches = [
                    branch
                    for branch in branches
                    if not (
                        isinstance(branch, dict)
                        and str(branch.get("target_page") or "") in unresolved
                    )
                ]
                removed += len(branches) - len(kept_branches)
                transition["branches"] = kept_branches
                if str(transition.get("target_page") or "") in unresolved:
                    transition.pop("target_page", None)
                if not kept_branches and not transition.get("target_page"):
                    removed += 1
                    continue
            elif str(transition.get("target_page") or "") in unresolved:
                removed += 1
                continue

            if str(transition.get("fallback_page") or "") in unresolved:
                transition.pop("fallback_page", None)
                removed += 1
            kept.append(transition)
        pdata["transitions"] = kept
    return removed


def external_mountable_page_ids(
    pages: dict[str, Any], output_dir: str | Path
) -> set[str]:
    """Pages safe to expose from another app in the online simulator."""
    output = Path(output_dir)
    skip = {"phone_home", "app_drawer"}
    mountable: set[str] = set()
    for raw_pid, pdata in pages.items():
        pid = str(raw_pid)
        semantic_id = (
            str(pdata.get("semantic_id") or pid)
            if isinstance(pdata, dict)
            else pid
        )
        if (
            semantic_id in skip
            or semantic_id.startswith("ext_app_")
            or "::" in pid
            or "::" in semantic_id
            or not isinstance(pdata, dict)
        ):
            continue
        image = str(pdata.get("image") or "").strip()
        if image and (output / image).is_file():
            mountable.add(pid)
    return mountable


def _namespace_state_mapping(value: Any, prefix: str) -> Any:
    if not prefix or not isinstance(value, dict):
        return value
    return {f"{prefix}{key}": val for key, val in value.items()}


def namespace_external_page_state(page: dict[str, Any], prefix: str) -> None:
    """Namespace state-image guards for one mounted external app page."""
    if not prefix:
        return
    for entry in page.get("state_images") or []:
        if isinstance(entry, dict) and isinstance(entry.get("when"), dict):
            entry["when"] = _namespace_state_mapping(entry["when"], prefix)


def rewrite_external_transitions(
    transitions: list[Any],
    *,
    prefix: str,
    mountable_page_ids: set[str],
    home_target: str,
    state_prefix: str = "",
) -> list[dict[str, Any]]:
    """Namespace only transitions whose destination is a real imaged page.

    Broken internal edges are made inert instead of being rewritten to a
    non-existent namespaced page.  Back/Home are launcher-level operations for
    a mounted external app and therefore resolve directly to the primary home.
    """
    rewritten: list[dict[str, Any]] = []
    for transition in transitions:
        if not isinstance(transition, dict):
            continue
        action = str(transition.get("action") or "").lower()
        if state_prefix:
            if isinstance(transition.get("when"), dict):
                transition["when"] = _namespace_state_mapping(
                    transition["when"], state_prefix
                )
            if isinstance(transition.get("set"), dict):
                transition["set"] = _namespace_state_mapping(
                    transition["set"], state_prefix
                )

        def _mapped(raw_target: Any) -> str:
            target = str(raw_target or "")
            if not target:
                return ""
            if action in {"press_back", "back", "press_home", "home"}:
                return home_target
            if target in mountable_page_ids:
                return f"{prefix}{target}"
            return ""

        branches = transition.get("branches")
        if isinstance(branches, list) and branches:
            mapped_branches: list[dict[str, Any]] = []
            for branch in branches:
                if not isinstance(branch, dict):
                    continue
                if state_prefix:
                    if isinstance(branch.get("when"), dict):
                        branch["when"] = _namespace_state_mapping(
                            branch["when"], state_prefix
                        )
                    if isinstance(branch.get("set"), dict):
                        branch["set"] = _namespace_state_mapping(
                            branch["set"], state_prefix
                        )
                target = _mapped(branch.get("target_page"))
                if not target:
                    continue
                branch["target_page"] = target
                mapped_branches.append(branch)
            transition["branches"] = mapped_branches

            if transition.get("target_page"):
                target = _mapped(transition.get("target_page"))
                if target:
                    transition["target_page"] = target
                else:
                    transition.pop("target_page", None)
            if not mapped_branches and not transition.get("target_page"):
                continue
        elif transition.get("target_page"):
            target = _mapped(transition.get("target_page"))
            if not target:
                continue
            transition["target_page"] = target

        if transition.get("fallback_page"):
            fallback = _mapped(transition.get("fallback_page"))
            if fallback:
                transition["fallback_page"] = fallback
            else:
                transition.pop("fallback_page", None)
        rewritten.append(transition)
    return rewritten


def apply_launcher_to_config_path(
    config_path: Path,
    *,
    mode: str,
    final_difficulty: dict[str, Any],
    installed_apps: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    meta = apply_launcher_to_config(
        cfg,
        mode=mode,
        final_difficulty=final_difficulty,
        installed_apps=installed_apps,
    )
    config_path.write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return meta


def apply_launcher_to_config(
    cfg: dict[str, Any],
    *,
    mode: str,
    final_difficulty: dict[str, Any],
    installed_apps: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if mode == "none":
        cfg["difficulty"] = repair_difficulty_dict(final_difficulty)
        _validate_strict_difficulty(cfg, final_difficulty)
        return {"mode": "none", "launcher_hops": 0}
    if mode not in {"direct", "drawer", "open_app"}:
        raise ValueError(
            f"launcher mode must be none/direct/drawer/open_app, got {mode!r}"
        )
    # A visible direct home-icon target leaks the app name on the root page.
    # Keep accepting the legacy spelling but generate the non-visual open_app
    # entry route instead.
    if mode == "direct":
        mode = "open_app"

    app = cfg.get("app") or {}
    pages = cfg.get("pages") or {}
    tasks = cfg.get("tasks") or []
    old_root = app.get("root_page")
    if not old_root or old_root not in pages:
        raise ValueError("launcher wrapper requires app.root_page in pages")
    if "phone_home" in pages or "app_drawer" in pages:
        raise ValueError("launcher wrapper found pre-existing phone_home/app_drawer")

    app_name = str(app.get("name") or "App")
    task_start_policy = str(app.get("task_start_policy") or "root").strip().lower()
    if task_start_policy not in {"root", "reachable"}:
        task_start_policy = "root"
    app_id = str(app.get("app_id") or app_name.lower().replace(" ", "_"))
    current_app = {
        "app_id": app_id,
        "name": app_name,
        "category": str(app.get("category_name") or app.get("category") or "current"),
    }
    selected_apps = select_installed_apps(
        installed_apps or [],
        current_app=current_app,
        max_apps=20,
        max_per_category=2,
    )
    accent = _accent(app)

    phone_elements: list[dict[str, Any]] = []
    ext_app_pages: dict[str, dict[str, Any]] = {}

    def _add_icon(
        elements: list[dict[str, Any]],
        item: dict[str, Any],
        prefix: str,
    ) -> None:
        if item["app_id"] == app_id:
            elements.append({
                "id": f"{prefix}_icon_{item['app_id']}",
                "label": item["name"],
                "type": "tap",
                "target": old_root,
            })
        else:
            ext_id = f"ext_app_{item['app_id']}"
            elements.append({
                "id": f"{prefix}_icon_{item['app_id']}",
                "label": item["name"],
                "type": "tap",
                "target": ext_id,
            })
            if ext_id not in ext_app_pages:
                ext_app_pages[ext_id] = {
                    "name": item["name"],
                    "role": f"External app landing page for {item['name']}. "
                            f"This is a cross-environment link — the RL env "
                            f"loader should redirect to {item['app_id']}'s root.",
                    "ext_app_id": item["app_id"],
                    "ext_app_name": item["name"],
                    "ext_output_dir": item.get("output_dir", ""),
                    "elements": [{
                        "id": f"back_home_from_{item['app_id']}",
                        "type": "press_back",
                        "label": "Back",
                        "target": "phone_home",
                    }],
                }

    target_needle = app_name.lower()
    home_apps = [
        item for item in selected_apps
        if item["app_id"] != app_id
        and target_needle not in str(item.get("name") or "").lower()
        and target_needle not in str(item.get("app_id") or "").lower()
    ]
    for item in home_apps[:HOME_SLOTS]:
        _add_icon(phone_elements, item, "home")

    phone_elements.append({
        "id": "open_app_drawer",
        "label": "App Drawer",
        "type": "swipe",
        "swipe_direction": "up",
        "target": "app_drawer",
    })
    drawer_elements: list[dict[str, Any]] = []
    for item in selected_apps:
        _add_icon(drawer_elements, item, "drawer")
    pages["app_drawer"] = {
        "name": "App Drawer",
        "role": (
            "App drawer. Render ONLY the app icon(s) explicitly listed in this "
            "page's elements (one tappable icon each, with its app name). Do "
            "NOT invent any additional, default, or stock apps (no Photos, "
            "Settings, Calendar, Messages, Search, Cart, etc.) and no launcher "
            "search widget — only the real installed apps belong here. "
            f"Tap an app icon to launch it; the current task target is {app_name}."
        ),
        "elements": drawer_elements,
    }

    if mode in {"direct", "open_app"}:
        prefix = ["phone_home"]
    else:
        prefix = ["phone_home", "app_drawer"]

    pages["phone_home"] = {
        "name": "Phone Home",
        "role": (
            "Phone launcher home screen. Render ONLY the app icon(s) explicitly "
            "listed in this page's elements (one tappable icon each, with its app "
            "name). The task target app is intentionally NOT listed on this "
            "home screen. Do NOT invent any additional, default, or stock app "
            "icons (no Photos, Settings, Calendar, Messages, Phone, a separate "
            "'Search' or 'Cart' app, etc.) and do NOT add a launcher/Google "
            "search widget — the home screen is otherwise empty wallpaper. "
            "Swipe up opens the app drawer; the target app may be opened from "
            "there or by the non-visual open_app action."
        ),
        "elements": phone_elements,
    }

    for ext_id, ext_page in ext_app_pages.items():
        pages[ext_id] = ext_page

    app["root_page"] = "phone_home"
    app["task_start_policy"] = "root"
    app["launcher"] = {
        "mode": mode,
        "app_root_page": old_root,
        "target_app_name": app_name,
        "installed_app_count": len(selected_apps),
        "max_per_category": 2,
        "accent": accent,
        "ext_app_pages": {
            ext_id: {
                "app_id": p.get("ext_app_id", ext_id),
                "name": p.get("ext_app_name", p.get("name", "")),
                "output_dir": p.get("ext_output_dir", ""),
                "is_system_app": p.get("is_system_app", False),
            }
            for ext_id, p in ext_app_pages.items()
        },
    }
    cfg["app"] = app
    launcher_page_ids = {"phone_home", "app_drawer"} | set(ext_app_pages.keys())
    cfg["pages"] = {
        "phone_home": pages["phone_home"],
        "app_drawer": pages["app_drawer"],
        **{k: v for k, v in ext_app_pages.items()},
        **{k: v for k, v in pages.items() if k not in launcher_page_ids},
    }

    drawer_prefix = ["phone_home", "app_drawer"] if mode == "drawer" else ["phone_home"]
    if mode == "drawer":
        launcher_action_prefix = ["swipe", "tap"]
    elif mode == "open_app":
        launcher_action_prefix = ["open_app"]
    else:
        launcher_action_prefix = ["tap"]
    patched = 0
    if task_start_policy == "root":
        for idx, task in enumerate(tasks):
            path = task.get("path") or []
            if path and path[0] == old_root:
                task["path"] = drawer_prefix + path
                plan = task.get("edge_action_plan")
                if isinstance(plan, list):
                    existing = [str(a or "tap").strip().lower() for a in plan]
                    if len(existing) == max(0, len(path) - 1):
                        task["edge_action_plan"] = launcher_action_prefix + existing
                patched += 1
    cfg["tasks"] = tasks
    cfg["difficulty"] = repair_difficulty_dict(final_difficulty)

    _validate_strict_difficulty(
        cfg, final_difficulty,
        mixed_launcher=(mode == "drawer"),
    )
    return {
        "mode": mode,
        "old_root": old_root,
        "new_root": "phone_home",
        "launcher_hops": launcher_hops(mode),
        "tasks_patched": patched,
    }


_INPUT_TYPES = {"input", "type", "text_input"}
_TWO_ACTION_TYPES = {"dropdown", "scroll_find"}


def _edge_action_cost(action: str) -> int:
    action = (action or "tap").lower()
    if action in _INPUT_TYPES:
        return 3
    if action in _TWO_ACTION_TYPES:
        return 2
    return 1


def _edge_action_by_pair(edges: list[Any]) -> dict[tuple[str, str], str]:
    out: dict[tuple[str, str], str] = {}
    for edge in edges:
        if not isinstance(edge, dict):
            continue
        src = edge.get("from")
        dst = edge.get("to")
        action = str(edge.get("action") or "").strip().lower()
        if isinstance(src, str) and isinstance(dst, str) and action:
            out[(src, dst)] = action
    return out


def _count_path_actions(
    path: list[str],
    pages: dict[str, Any],
    edge_actions: dict[tuple[str, str], str] | None = None,
) -> int:
    """Count expanded agent actions for a task path.

    Action costs: input=3, dropdown/scroll_find=2, everything else=1.
    """
    n = 0
    for i in range(len(path) - 1):
        src, dst = path[i], path[i + 1]
        if edge_actions and (src, dst) in edge_actions:
            n += _edge_action_cost(edge_actions[(src, dst)])
            continue
        src_page = pages.get(src, {})
        hop_cost = 1
        for el in src_page.get("elements", []):
            tgt = el.get("target") or ""
            tgt_off = el.get("toggle_off_target") or ""
            if tgt == dst or tgt_off == dst:
                hop_cost = _edge_action_cost((el.get("type") or "tap").lower())
                break
        n += hop_cost
    return n


def _validate_strict_difficulty(
    cfg: dict[str, Any],
    final_difficulty: dict[str, Any],
    *,
    mixed_launcher: bool = False,
) -> None:
    diff = repair_difficulty_dict(final_difficulty)
    tasks = cfg.get("tasks") or []
    pages = cfg.get("pages") or {}
    edge_actions = _edge_action_by_pair(cfg.get("edges") or [])
    expected_count = int(diff["task_count"])
    if len(tasks) != expected_count:
        raise ValueError(
            f"strict difficulty failed: task_count={len(tasks)} "
            f"!= {expected_count}"
        )
    # The caller may have just PREFIXED every task path with launcher hops
    # (phone_home [+ app_drawer]); the difficulty contract is about the
    # IN-APP path, so count from the app's own root — otherwise a launcher
    # env can never pass (every task counts target+1/+2 and training-side
    # generation fails wholesale: "action counts [N+1...] != N").
    _launcher_pages = {"phone_home", "app_drawer"}

    def _in_app_path(p: list[str]) -> list[str]:
        i = 0
        while i < len(p) and p[i] in _launcher_pages:
            i += 1
        return p[i:]

    action_counts = [
        _count_path_actions(_in_app_path(t.get("path") or []), pages, edge_actions)
        for t in tasks
    ]
    if not action_counts:
        raise ValueError("strict difficulty failed: no task paths")
    max_path = int(diff["max_task_path"])
    bad = [n for n in action_counts if n != max_path]
    if bad:
        raise ValueError(
            f"strict difficulty failed: action counts {action_counts} "
            f"do not exactly match required max_task_path={max_path}"
        )


def bake_cross_app(env_dir: str | Path) -> dict[str, Any]:
    """Bake external-app cross-navigation into a generated env's ui_structure.

    For each app the launcher links to, mount that app's REAL pages under an
    ``{app_id}::`` namespace (rewriting internal targets so the sub-graph is
    self-consistent), copy its page images into THIS env's ``images/`` dir under
    namespaced filenames (so the rollout's same-dir image lookup keeps working
    with zero changes), re-point the primary launcher icon from the inert
    ``ext_app_<id>`` stub to the external app's real first page, and add a
    ``press_home`` transition on every mounted page so the agent can return to
    ``phone_home`` and open the correct app.

    Best-effort + idempotent: external apps with a missing/unreadable
    ui_structure are skipped and their executable icon transition is removed,
    so a tap stays on the launcher instead of entering an image-less stub.
    No-op for single-app / no-launcher envs. Returns a summary dict.
    """
    env_dir = Path(env_dir)
    ui_path = env_dir / "ui_structure.json"
    if not ui_path.is_file():
        return {"mounted": 0}
    try:
        ui = json.loads(ui_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"mounted": 0}
    launcher = (ui.get("app") or {}).get("launcher") or {}
    ext_pages = launcher.get("ext_app_pages") or {}
    if not isinstance(ext_pages, dict) or not ext_pages:
        return {"mounted": 0}

    pages = ui.get("pages") or {}
    primary_app = ui.get("app")
    if not isinstance(primary_app, dict):
        primary_app = {}
        ui["app"] = primary_app
    primary_home = str(primary_app.get("root_page") or "")
    primary_initial_state = primary_app.get("initial_state")
    if not isinstance(primary_initial_state, dict):
        primary_initial_state = {}
        primary_app["initial_state"] = primary_initial_state
    img_dir = env_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    mounted = 0
    mounted_ext_ids: set[str] = set()

    for ext_id, meta in ext_pages.items():
        if not isinstance(meta, dict):
            continue
        app_id = str(meta.get("app_id") or "").strip()
        out_dir = resolve_launcher_output_dir(meta)
        if not app_id or not out_dir:
            continue
        ext_ui_path = Path(out_dir) / "ui_structure.json"
        if not ext_ui_path.is_file():
            continue
        try:
            ext_ui = json.loads(ext_ui_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        ext_app = ext_ui.get("app") or {}
        ext_launcher = ext_app.get("launcher") or {}
        ext_root = str(
            ext_launcher.get("app_root_page") or ext_app.get("root_page") or ""
        ).strip()
        ext_app_pages = ext_ui.get("pages") or {}
        mountable_page_ids = external_mountable_page_ids(
            ext_app_pages, out_dir
        )
        if not ext_root or ext_root not in mountable_page_ids:
            continue

        prefix = f"{app_id}::"
        ext_initial_state = ext_app.get("initial_state") or {}
        if isinstance(ext_initial_state, dict):
            for key, value in ext_initial_state.items():
                primary_initial_state.setdefault(
                    f"{prefix}{key}", json.loads(json.dumps(value))
                )
        ext_img_dir = Path(out_dir) / "images"
        for raw_pid, pdata in ext_app_pages.items():
            pid = str(raw_pid)
            if pid not in mountable_page_ids:
                continue
            npid = prefix + pid
            if npid in pages:
                continue  # idempotent: already mounted
            new_page = json.loads(json.dumps(pdata))  # deep copy
            namespace_external_page_state(new_page, prefix)
            new_page["transitions"] = rewrite_external_transitions(
                new_page.get("transitions", []),
                prefix=prefix,
                mountable_page_ids=mountable_page_ids,
                home_target=primary_home,
                state_prefix=prefix,
            )
            # Return-to-launcher: pressing Home from inside the wrong app goes
            # back to phone_home so the agent can open the correct app.
            if not any(
                str(t.get("action") or "").lower() in {"press_home", "home"}
                for t in new_page.get("transitions", [])
                if isinstance(t, dict)
            ):
                new_page.setdefault("transitions", []).append({
                    "action": "press_home",
                    "target_page": primary_home,
                })
            pages[npid] = new_page
            src_img = ext_img_dir / f"{pid}.png"
            dst_img = img_dir / f"{npid}.png"
            if src_img.is_file() and not dst_img.exists():
                # symlink (not copy) → cross-app images cost ~0 disk/time
                try:
                    os.symlink(os.path.abspath(src_img), dst_img)
                except OSError:
                    try:
                        shutil.copyfile(src_img, dst_img)
                    except OSError:
                        pass

        # Re-point the primary launcher icon: taps that targeted the inert
        # ext_app_<id> stub now land on the external app's real first page.
        dest = prefix + ext_root
        for pdata in pages.values():
            if not isinstance(pdata, dict):
                continue
            for t in pdata.get("transitions", []):
                if not isinstance(t, dict):
                    continue
                if t.get("target_page") == ext_id:
                    t["target_page"] = dest
                for b in t.get("branches") or []:
                    if isinstance(b, dict) and b.get("target_page") == ext_id:
                        b["target_page"] = dest
        mounted += 1
        mounted_ext_ids.add(str(ext_id))

    neutralize_unmounted_external_transitions(
        pages, {str(ext_id) for ext_id in ext_pages} - mounted_ext_ids
    )

    ui["pages"] = pages
    ui_path.write_text(
        json.dumps(ui, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"mounted": mounted, "total_pages": len(pages)}
