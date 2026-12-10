"""Load and validate the app config YAML.

Validation is *repairing*: minor issues from the planner LLM (a dangling
element target, a task path that mentions a page that wasn't generated) are
fixed in place with a warning instead of raising. Only conditions that make
the rest of the pipeline impossible (missing root_page, no pages at all)
abort.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class AppConfig:
    raw: dict[str, Any]

    @property
    def name(self) -> str:
        return self.raw["app"]["name"]

    @property
    def description(self) -> str:
        return self.raw["app"]["description"]

    @property
    def style_guide(self) -> str:
        return self.raw["app"]["style_guide"]

    @property
    def layout_guide(self) -> str:
        return (self.raw.get("app") or {}).get("layout_guide") or ""

    @property
    def design_system(self) -> dict[str, Any]:
        """Design tokens shared by every page render. Falls back to a
        neutral light-mode palette when the planner omits the field."""
        ds = (self.raw.get("app") or {}).get("design_system") or {}
        defaults = {
            "accent": "#1D4ED8",
            "on_accent": "#FFFFFF",
            "surface": "#FFFFFF",
            "surface_alt": "#F3F4F6",
            "text": "#111827",
            "text_muted": "#6B7280",
            "border": "#E5E7EB",
            "radius": 28,
        }
        merged = dict(defaults)
        for k, v in ds.items():
            if v not in (None, ""):
                merged[k] = v
        return merged

    @property
    def device(self) -> tuple[int, int]:
        d = self.raw["app"]["device"]
        return int(d["width"]), int(d["height"])

    @property
    def root_page(self) -> str:
        return self.raw["app"]["root_page"]

    @property
    def depth(self) -> int:
        # Actual BFS max depth from root, surfaced only as telemetry.
        from collections import deque
        root = self.raw["app"]["root_page"]
        pages = self.raw.get("pages", {}) or {}
        if root not in pages:
            return 0
        dist = {root: 0}
        q = deque([root])
        while q:
            u = q.popleft()
            for el in pages.get(u, {}).get("elements", []) or []:
                for key in ("target", "fallback_target"):
                    v = el.get(key)
                    if v and v in pages and v not in dist:
                        dist[v] = dist[u] + 1
                        q.append(v)
        return max(dist.values()) if dist else 0

    @property
    def pages(self) -> dict[str, dict[str, Any]]:
        return self.raw["pages"]

    @property
    def tasks(self) -> list[dict[str, Any]]:
        return self.raw.get("tasks", [])

    def repair_and_validate(self) -> list[str]:
        """Drop dangling refs in place, return a list of warning messages.

        Hard failures (no pages, missing root_page) still raise ValueError.
        """
        warnings: list[str] = []
        # Self-loop rows on `tap` elements. We keep two views:
        #   - every self-loop tap the planner emitted
        #   - the subset we auto-converted to `display`
        # The planner-side structural checks use this to reject fake
        # form rows and dead UI instead of silently accepting them.
        self_loop_tap_rows: list[tuple[str, str, str]] = []
        # Self-loop rows on `tap` elements that the loader silently
        # rewrote to `display` — collected so the structural verifier
        # can surface them as a planning failure (dead UI: row looked
        # selectable but had no real destination).
        dead_ui_self_loops: list[tuple[str, str, str]] = []

        if not self.pages:
            raise ValueError("config has no pages")

        # Snapshot pages before repair so code_level_issues can detect
        # dangling references that we are about to drop.
        import copy
        self.raw["_pre_repair_pages"] = copy.deepcopy(self.pages)

        # Page count is no longer capped — the planner pipeline runs a
        # BFS-reachability orphan sweep from `root_page` over real
        # element edges; every page reached that way survives, including
        # per-entity detail pages a list row points at. The difficulty
        # block now carries `avg_elements_per_page` (page density
        # target), task_count, and max_task_path; no max_pages field
        # exists.
        diff = self.raw.get("difficulty") or {}

        page_ids = set(self.pages.keys())
        if self.root_page not in page_ids:
            raise ValueError(
                f"root_page '{self.root_page}' not in pages {sorted(page_ids)}"
            )

        # 1. Strict element-connectivity enforcement. Every element MUST
        #    have a target pointing to a DIFFERENT, valid page. We drop
        #    any element that:
        #      - has no target (None / empty),
        #      - targets a page id that doesn't exist,
        #      - self-loops (target equals its own page).
        #    For `input` elements we additionally require a distinct
        #    `fallback_target` page + a `match` keyword, so that typing
        #    wrong content leads somewhere real instead of a no-op.
        #    No silent nullification — a broken element is removed
        #    entirely so downstream stages only see live links.
        # Narrow label vocabulary for non-navigation affordances
        # (toggles, chips, rating stars, tier badges, option pickers,
        # tab-at-self). When a `tap` element self-loops AND its label
        # matches this closed set, we rewrite it to `type: display`
        # rather than drop it — the schema stays clean but realistic
        # UX affordances survive.
        _NON_NAV_LABEL_RX = re.compile(
            r"^\s*(?:"
            r"toggle|switch|on|off|yes|no|"
            r"\d+(?:\s*(?:stars?|%|mins?|kr|\$|€|£))?|"
            r"\$\d+|€\d+|£\d+|★+|"
            r"veg|vegan|halal|kosher|gluten|nut|dairy|keto|paleo|"
            r"mild|spicy|hot|mid|light|medium|large|small|regular|xl|xs|"
            r"bronze|silver|gold|platinum|diamond|pro|plus|lite|basic|"
            r"map|list|grid|card"
            r")\s*$",
            re.IGNORECASE,
        )

        def _looks_like_non_nav(label: str) -> bool:
            if not label:
                return False
            lbl = label.strip()
            if _NON_NAV_LABEL_RX.match(lbl):
                return True
            # Single short word (≤10 chars, no whitespace, no verb
            # suffix) is likely a chip/tag rather than a navigation cue.
            if (len(lbl) <= 10 and " " not in lbl
                    and not re.search(r"(ing|ed|en|er|or)$",
                                       lbl, re.IGNORECASE)):
                return True
            return False

        _DISPLAY_TYPES = {"display", "chip", "rating", "badge"}

        task_edges: set[tuple[str, str]] = set()
        for task in self.raw.get("tasks", []) or []:
            path = list(task.get("path", []) or [])
            for src, dst in zip(path, path[1:]):
                if isinstance(src, str) and isinstance(dst, str):
                    task_edges.add((src, dst))
        graph_input_edges: set[tuple[str, str]] = set()
        for edge in self.raw.get("edges", []) or []:
            if not isinstance(edge, dict):
                continue
            src = edge.get("from")
            dst = edge.get("to")
            action = str(edge.get("action") or "").lower()
            if (
                isinstance(src, str)
                and isinstance(dst, str)
                and action in {"input", "type", "text_input"}
            ):
                graph_input_edges.add((src, dst))

        for pid, page in self.pages.items():
            kept: list[dict[str, Any]] = []
            for el in page.get("elements", []):
                tgt = el.get("target")
                el_id = el.get("id")
                el_type = (el.get("type") or "").lower()
                if el_type in _DISPLAY_TYPES:
                    # Display rows are valid read-only evidence: status text,
                    # carried form values, totals, receipt numbers, and other
                    # proof that makes a task semantically checkable. They do
                    # not create simulator transitions, but the renderer keeps
                    # them visible in the page layout.
                    el.pop("target", None)
                    kept.append(el)
                    continue
                if not tgt:
                    warnings.append(
                        f"page '{pid}' element '{el_id}' has no target — "
                        f"dropping element (strict connectivity)"
                    )
                    continue
                if tgt == pid:
                    # D3.3 collapsed in-place state control: a self-target
                    # element carrying a `set` effect changes app state WITHOUT
                    # navigating (a toggle/checkbox/select/input that stays on
                    # the same screen — the collapsed sibling). The env applies
                    # the state change + serves the matching state_image, so it
                    # is a REAL transition, not a dead self-loop. Keep it.
                    if el.get("set"):
                        kept.append(el)
                        continue
                    # Belt-and-suspenders: a self-looping `tap` whose
                    # label reads like a non-nav affordance is rewritten
                    # to `type: display` instead of dropped. Keeps
                    # rating stars / filter chips / tab-at-self alive
                    # without letting generic labels squeak through.
                    if el_type == "tap":
                        lbl = (el.get("label") or "")
                        self_loop_tap_rows.append((pid, el_id or "", lbl))
                        if _looks_like_non_nav(lbl):
                            warnings.append(
                                f"page '{pid}' element '{el_id}' "
                                f"self-loop on non-nav label {lbl!r} — "
                                f"dropping (all elements must be clickable with target)"
                            )
                            dead_ui_self_loops.append(
                                (pid, el_id or "", lbl)
                            )
                            continue
                    warnings.append(
                        f"page '{pid}' element '{el_id}' self-loops to "
                        f"'{pid}' — dropping element (strict connectivity)"
                    )
                    continue
                if tgt not in page_ids:
                    warnings.append(
                        f"page '{pid}' element '{el_id}' targets missing "
                        f"page '{tgt}' — dropping element (strict "
                        f"connectivity)"
                    )
                    continue
                # Inputs come in two flavors:
                #   (a) SEARCH inputs — typed text picks a result page;
                #       require a distinct `fallback_target` + `match`.
                #   (b) TYPED-VALUE inputs — content/name/amount values;
                #       the input edge itself may advance to a typed-value
                #       state on a task path. Any later Submit/Save/Review
                #       action is represented by a separate skeleton edge.
                if el_type in ("input", "type", "text_input"):
                    # Discriminate search vs typed-value structurally.
                    # Search inputs are the only ones annotated with BOTH
                    # `fallback_target` and `match`. Other inputs are kept
                    # when the skeleton sanctioned that graph edge as an input
                    # action, when they are task-path typed-value edges, or
                    # when legacy configs provide an explicit submit fallback.
                    fb_raw = el.get("fallback_target")
                    match_raw = (el.get("match") or "").strip().lower()
                    is_search_style = bool(fb_raw and match_raw)
                    siblings = page.get("elements", [])
                    has_sibling_submit = any(
                        str(s.get("type") or "").lower() == "tap"
                        and s.get("target") == tgt
                        for s in siblings
                        if isinstance(s, dict) and s.get("id") != el_id
                    )
                    if not is_search_style:
                        # Typed-value input. Keep it if the skeleton declared
                        # this graph edge as an input action, or if it is on a
                        # task path. Legacy non-task forms without an input
                        # skeleton edge still need a sibling submit tap.
                        if (
                            not has_sibling_submit
                            and (pid, tgt) not in task_edges
                            and (pid, tgt) not in graph_input_edges
                        ):
                            warnings.append(
                                f"page '{pid}' input '{el_id}' is "
                                f"typed-value input without search "
                                f"fallback/match and no input graph edge, "
                                f"task-path edge, or "
                                f"sibling submit tap to '{tgt}' — dropping "
                                f"element"
                            )
                            continue
                        # Strip any stray fallback_target — that key
                        # only applies to search-style inputs. KEEP
                        # `match`: for content-entry / naming / money
                        # the planner uses it to carry the verbatim
                        # typed value so the typing overlay matches
                        # the entity shown on downstream pages.
                        el = {k: v for k, v in el.items()
                              if k != "fallback_target"}
                        kept.append(el)
                        continue
                    # Search-style input: validate fallback_target/match.
                    # When the LLM emits these keys but the values would
                    # render the input invalid as a search bar (fb self-
                    # loops, fb == tgt, fb missing from pages, missing
                    # match keyword), prefer to STRIP the search-only
                    # keys and reclassify as a content-entry input —
                    # provided the skeleton edge is an input action or a
                    # sibling submit-tap exists on this page also targeting
                    # `tgt`. This rescues form inputs
                    # the LLM mis-annotated rather than dropping them
                    # silently and breaking the task path.
                    fb = fb_raw
                    match_kw = match_raw
                    invalid_search = (
                        fb == pid
                        or fb == tgt
                        or fb not in page_ids
                        or not match_kw
                    )
                    if invalid_search:
                        if has_sibling_submit or (pid, tgt) in graph_input_edges:
                            warnings.append(
                                f"page '{pid}' input '{el_id}' looked "
                                f"search-style but the search annotation "
                                f"is invalid (fb='{fb}', match='{match_kw}', "
                                f"tgt='{tgt}'); a sibling submit-tap "
                                f"exists, so stripping fallback_target "
                                f"and treating as content-entry "
                                f"(match preserved as typed value)"
                            )
                            el = {k: v for k, v in el.items()
                                  if k != "fallback_target"}
                            kept.append(el)
                            continue
                        warnings.append(
                            f"page '{pid}' input '{el_id}' has invalid "
                            f"search annotation (fb='{fb}', match='{match_kw}', "
                            f"tgt='{tgt}') AND no sibling submit-tap to "
                            f"rescue as content-entry — dropping element"
                        )
                        continue
                    el = {**el, "match": match_kw, "fallback_target": fb}
                kept.append(el)
            page["elements"] = kept

        # 1c. (removed) Unconditional force-injection of bottom_nav links
        #     into every page used to hard-lock the topology to "bottom-
        #     nav app with persistent tab bar", regardless of the layout
        #     idiom the planner picked (top-tabs, drawer-first, no-chrome
        #     content-led, FAB-driven, etc.). The planner is now
        #     responsible for placing nav-style elements as the idiom
        #     requires; we no longer paper over missing edges in general.
        #
        # 1c'. Persistent bottom-nav reachability (ONLY when the planner
        #      explicitly declared a shared `bottom_nav`). A declared
        #      bottom_nav is persistent chrome: the renderer paints the
        #      whole tab bar on every page, but a tab only becomes
        #      *interactive* when a matching `Elements` entry carries its
        #      id+target. Pages that never list a nav tab therefore render
        #      a dead tab the user cannot tap (e.g. the home Search tab).
        #      We inject ONLY the missing nav-tab elements, and ONLY where
        #      the page has no existing control to that destination — so we
        #      never create a second control for the same hop (which the
        #      duplicate-hop audit rejects) and never override a task
        #      control the planner already placed. This is scoped to the
        #      bottom-nav idiom, so it does not re-introduce the old
        #      topology hard-lock.
        _nav_shared = (self.raw.get("app") or {}).get("shared_ui") or {}
        _nav_tabs = [
            t for t in (_nav_shared.get("bottom_nav") or [])
            if isinstance(t, dict)
            and t.get("id") and t.get("target") and t.get("label")
            and t.get("target") in page_ids
        ]
        if _nav_tabs:
            for pid, page in self.pages.items():
                # Launcher-frame pages (phone home, app drawer, external-app
                # landings) are not part of the app and must not carry the
                # app's bottom nav — otherwise the renderer draws those tabs as
                # extra launcher "app icons" (a fake Search/Lists app).
                if pid in {"phone_home", "app_drawer"} or pid.startswith("ext_app_"):
                    continue
                elements = page.setdefault("elements", [])
                existing_targets = {
                    str(el.get("target")) for el in elements
                    if isinstance(el, dict) and el.get("target")
                }
                existing_ids = {
                    str(el.get("id")) for el in elements
                    if isinstance(el, dict) and el.get("id")
                }
                for tab in _nav_tabs:
                    tgt = str(tab["target"])
                    nid = str(tab["id"])
                    if tgt == pid:
                        continue  # current tab = selected visual-only state
                    if tgt in existing_targets or nid in existing_ids:
                        continue  # a control already covers this hop; no dup
                    elements.append({
                        "id": nid,
                        "type": "tap",
                        "label": str(tab["label"]),
                        "target": tgt,
                    })
                    existing_targets.add(tgt)
                    existing_ids.add(nid)
                    warnings.append(
                        f"persistent-nav: injected dead nav tab '{nid}' -> "
                        f"{tgt} on page '{pid}' (bottom_nav declared but the "
                        f"page did not list it)"
                    )

        # 1d. (removed) Task-path connectivity repair used to
        #     silently inject `goto_{dst}_from_{src}` tap elements for
        #     every hop whose source page had no matching element.
        #     That converted planner hallucinations into fake UI
        #     buttons, so create_post-style tasks ended up walking
        #     unrelated auto-generated transitions that the rendered
        #     page never intended to expose. Fail-closed now: tasks
        #     with disconnected hops are dropped by step 2 and fed
        #     back to the planner retry loop, which has to fix the
        #     path instead of papering over it.

        # Build a (src -> {dst}) adjacency map from the surviving
        # elements so we can verify every task hop. Inputs contribute
        # both their `target` (correct branch) and `fallback_target`
        # (wrong branch) as reachable edges.
        adjacency: dict[str, set[str]] = {pid: set() for pid in page_ids}
        for pid, page in self.pages.items():
            for el in page.get("elements", []):
                tgt = el.get("target")
                if tgt and tgt in page_ids:
                    adjacency[pid].add(tgt)
                fb = el.get("fallback_target")
                if fb and fb in page_ids:
                    adjacency[pid].add(fb)

        # 1c. Remove orphan pages — pages unreachable from root_page.
        #      Element dropping above may sever the only incoming edge
        #      to a page. Such pages are dead weight: the agent can
        #      never visit them and they waste page budget.
        from collections import deque as _deque
        reachable: set[str] = set()
        _q: _deque[str] = _deque([self.root_page])
        reachable.add(self.root_page)
        while _q:
            cur = _q.popleft()
            for dst in adjacency.get(cur, set()):
                if dst not in reachable:
                    reachable.add(dst)
                    _q.append(dst)
        orphans = page_ids - reachable
        if orphans:
            for opid in sorted(orphans):
                warnings.append(
                    f"page '{opid}' is unreachable from root — "
                    f"removing orphan page"
                )
                del self.pages[opid]
            # Refresh page_ids and adjacency after removal
            page_ids = set(self.pages.keys())
            adjacency = {pid: set() for pid in page_ids}
            for pid, page in self.pages.items():
                for el in page.get("elements", []):
                    tgt = el.get("target")
                    if tgt and tgt in page_ids:
                        adjacency[pid].add(tgt)
                    fb = el.get("fallback_target")
                    if fb and fb in page_ids:
                        adjacency[pid].add(fb)

        # Auth-related page ids — tasks must never route through these.
        # Auth friction is not the RL target, so any auth page that
        # creeps in stays out of every task path.
        _AUTH_KEYWORDS = {
            "login", "log_in", "signin", "sign_in", "signup", "sign_up",
            "register", "auth", "password", "reset_password", "forgot",
            "verify_email", "otp",
        }

        def _is_auth_page(pid: str) -> bool:
            pid_lower = pid.lower()
            return any(kw in pid_lower for kw in _AUTH_KEYWORDS)

        def _find_existing_subpath(
            src: str,
            dst: str,
            current_path: list[str],
        ) -> list[str] | None:
            """Shortest existing route from src to dst using surviving edges.

            This salvages planner paths that picked the wrong direct hop
            even though a realistic multi-hop route already exists in the
            emitted graph. We avoid reusing pages already present in the
            task path (except the destination) so the repair does not
            create cycles or inflate the path with repeated screens.
            """
            if src == dst:
                return [src]
            forbidden = set(current_path)
            forbidden.discard(src)
            forbidden.discard(dst)
            q: _deque[tuple[str, list[str]]] = _deque([(src, [src])])
            seen: set[str] = {src}
            while q:
                cur, route = q.popleft()
                for nxt in sorted(adjacency.get(cur, set())):
                    if nxt in seen:
                        continue
                    if nxt != dst and nxt in forbidden:
                        continue
                    new_route = route + [nxt]
                    if nxt == dst:
                        return new_route
                    seen.add(nxt)
                    q.append((nxt, new_route))
            return None

        # 2. Drop tasks whose path references a missing page, whose
        #    starting page violates the configured task_start_policy,
        #    whose path passes through
        #    auth pages, or whose adjacent hops are not actually
        #    connected by a surviving element.
        kept_tasks: list[dict[str, Any]] = []
        dropped_tasks: list[dict[str, str]] = []  # {id, reason}
        rerouted_tasks: list[dict[str, Any]] = []
        seen_endings: set[tuple[str, str]] = set()
        root = self.root_page
        start_policy = str(
            ((self.raw.get("app") or {}).get("task_start_policy"))
            or self.raw.get("task_start_policy")
            or "reachable"
        ).strip().lower()
        if start_policy not in {"root", "reachable"}:
            start_policy = "reachable"
        for task in self.tasks:
            path = list(task.get("path", []) or [])
            original_path = list(path)
            bad = [p for p in path if p not in page_ids]
            tid = task.get("id", "?")
            if bad:
                reason = f"references missing pages {bad}"
                warnings.append(f"task '{tid}' {reason} — dropping task")
                dropped_tasks.append({"id": tid, "reason": reason})
                continue
            if len(path) < 2:
                reason = f"path too short (length {len(path)})"
                warnings.append(f"task '{tid}' {reason} — dropping task")
                dropped_tasks.append({"id": tid, "reason": reason})
                continue
            # max_task_path is a HINT, not a hard constraint — paths
            # longer or shorter than the suggestion are kept. Only
            # truly-broken paths (length < 2, dangling page refs,
            # disconnected hops) are dropped.
            if start_policy == "root" and path[0] != root:
                reason = (f"starts at '{path[0]}' instead of "
                          f"root_page '{root}'")
                warnings.append(f"task '{tid}' {reason} — dropping task")
                dropped_tasks.append({"id": tid, "reason": reason})
                continue
            if start_policy == "reachable" and path[0] not in reachable:
                reason = (f"starts at unreachable page '{path[0]}' from "
                          f"root_page '{root}'")
                warnings.append(f"task '{tid}' {reason} — dropping task")
                dropped_tasks.append({"id": tid, "reason": reason})
                continue
            # Drop tasks with truly circular hops (same A→B edge repeated),
            # but ALLOW page revisits where the next destination differs
            # (e.g. list→itemA→list→itemB is a valid compare pattern).
            hops = [(path[j], path[j + 1]) for j in range(len(path) - 1)]
            repeated_hops = [h for h in hops if hops.count(h) > 1]
            if repeated_hops:
                reason = f"circular path — repeated hop(s) {list(set(repeated_hops))}"
                warnings.append(f"task '{tid}' {reason} — dropping task")
                dropped_tasks.append({"id": tid, "reason": reason})
                continue
            # Drop tasks that route through auth pages.
            auth_pages = [p for p in path if _is_auth_page(p)]
            if auth_pages:
                reason = f"routes through auth pages {auth_pages}"
                warnings.append(f"task '{tid}' {reason} — dropping task")
                dropped_tasks.append({"id": tid, "reason": reason})
                continue
            # Every adjacent pair must be connected by a surviving element.
            # Do not auto-reroute task paths: a reroute can turn an intended
            # human workflow into a stitched-together path through unrelated
            # pages, which is bad training data. Broken tasks are dropped so
            # the planner can regenerate a coherent graph/task pair.
            broken_hop: tuple[str, str] | None = None
            for src, dst in hops:
                if dst not in adjacency.get(src, set()):
                    broken_hop = (src, dst)
                    break
            if broken_hop is not None:
                reason = (f"disconnected hop {broken_hop[0]} → "
                          f"{broken_hop[1]} (no element on page "
                          f"'{broken_hop[0]}' targets '{broken_hop[1]}')")
                warnings.append(f"task '{tid}' {reason} — dropping task")
                dropped_tasks.append({"id": tid, "reason": reason,
                                      "path": " → ".join(path)})
                continue
            # Enforce diversity on the (penultimate, terminal) page
            # pair: every task must end at a distinct (approach →
            # completion) pair. This keeps tasks legitimately sharing a
            # terminal (e.g. `add_to_cart` and `reorder` both ending
            # at `cart`) while preventing duplicate completion paths
            # that would collapse RL coverage. For length-2 tasks
            # (path = [root, terminal]), the pair collapses to
            # (root, terminal) which still uniquely identifies the hop.
            ending = (path[-2], path[-1])
            if ending in seen_endings:
                reason = (
                    f"shares terminal '{path[-1]}' AND penultimate "
                    f"'{path[-2]}' with an earlier task — the full "
                    f"completion hop must be distinct"
                )
                warnings.append(f"task '{tid}' {reason} — dropping task")
                dropped_tasks.append({"id": tid, "reason": reason})
                continue
            seen_endings.add(ending)
            kept_tasks.append(task)
        self.raw["tasks"] = kept_tasks
        self.raw["_dropped_tasks"] = dropped_tasks
        self.raw["_rerouted_tasks"] = rerouted_tasks

        # Non-task elements are EXPECTED under the dense-population
        # rule: tasks walk a small subset of a large graph, so we no
        # longer warn about "uncovered" edges.

        # 3. Structural quality checks (advisory — stored for planner
        #    code-level issue detection, not task-dropping).
        # Compute BFS depths for forward-edge analysis.
        bfs_depths: dict[str, int] = {root: 0}
        _bfs_q: _deque[str] = _deque([root])
        while _bfs_q:
            cur = _bfs_q.popleft()
            d = bfs_depths[cur]
            for dst in adjacency.get(cur, set()):
                if dst not in bfs_depths:
                    bfs_depths[dst] = d + 1
                    _bfs_q.append(dst)

        # 3a. Dead-end detection: pages that sit in the MIDDLE of a
        #     task path but have no forward-navigation element targeting
        #     the next hop. Legitimate leaf pages (at the end of task
        #     paths or at max depth) are NOT flagged.
        # Collect pages that appear mid-path in at least one task.
        mid_path_pages: set[str] = set()
        for task in kept_tasks:
            path = task.get("path") or []
            # All pages except the last one are "mid-path"
            for p in path[:-1]:
                mid_path_pages.add(p)

        dead_ends: list[str] = []
        for pid in mid_path_pages:
            page = self.pages.get(pid)
            if not page:
                continue
            elements = page.get("elements", [])
            # Check if this page has ANY non-back/home element targeting
            # a different page (forward or lateral — either counts).
            has_outgoing = False
            for el in elements:
                tgt = el.get("target", "")
                el_type = (el.get("type") or "").lower()
                if el_type in ("press_back", "press_home"):
                    continue
                # Nav elements injected by config_loader are fine too
                if tgt and tgt in page_ids and tgt != pid:
                    has_outgoing = True
                    break
            if not has_outgoing:
                dead_ends.append(pid)
        if dead_ends:
            for de in dead_ends:
                warnings.append(
                    f"page '{de}' is mid-task but has no outgoing "
                    f"navigation elements — dead end in task flow"
                )

        # Store structural metadata for code-level issue detection
        self.raw["_bfs_depths"] = bfs_depths
        self.raw["_dead_ends"] = dead_ends
        self.raw["_self_loop_tap_rows"] = self_loop_tap_rows
        self.raw["_dead_ui_self_loops"] = dead_ui_self_loops

        return warnings

    # Backwards-compat alias — old call sites used .validate()
    def validate(self) -> None:
        self.repair_and_validate()


def load_config(path: str | Path) -> AppConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    cfg = AppConfig(raw=raw)
    warnings = cfg.repair_and_validate()
    # Stash on cfg.raw so downstream stages (planner structural check)
    # can re-surface loader-applied repairs as their own diagnostics —
    # critical for orphan-removal cases where the planner emitted a
    # page (e.g. signin) that was silently stripped, leaving cfg.pages
    # without it. Without this, the structural check sees a clean
    # post-stripped graph and can't tell the planner what went wrong.
    cfg.raw["_loader_warnings"] = list(warnings)
    for w in warnings:
        print(f"[config][warn] {w}")
    return cfg
