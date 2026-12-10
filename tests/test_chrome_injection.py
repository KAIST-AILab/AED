"""Deterministic unit checks for _inject_persistent_chrome (D2).

No LLM. Verifies: declared bottom_nav slots with REAL targets are injected as
tap elements on every non-modal page (skipping the current/target page and
modal pages), and slots whose target is not a real page are pruned from BOTH
the injected elements AND the shared_ui.bottom_nav spec (so the renderer never
paints a dead tab). Run in-container: python3 tests/test_chrome_injection.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.planner import _inject_persistent_chrome  # noqa: E402

ok = True


def check(cond, msg):
    global ok
    print(("PASS" if cond else "FAIL"), msg)
    ok = ok and cond


def build():
    return {
        "app": {
            "root_page": "dashboard",
            "shared_ui": {
                "bottom_nav": [
                    {"id": "nav_home", "label": "Home", "target": "dashboard", "icon": "H"},
                    {"id": "nav_proj", "label": "Projects", "target": "projects", "icon": "P"},
                    # invalid: target page does not exist
                    {"id": "nav_cal", "label": "Calendar", "target": "calendar_view", "icon": "C"},
                ],
            },
        },
        "pages": {
            "dashboard": {"name": "Dashboard", "role": "home", "elements": []},
            "projects": {"name": "Projects", "role": "projects hub", "elements": []},
            "task_detail": {"name": "Task", "role": "detail", "elements": []},
            "confirm_sheet": {"name": "Confirm", "role": "modal confirmation dialog", "elements": []},
        },
    }


def nav_ids_on(page):
    return {e.get("id") for e in page.get("elements", []) if isinstance(e, dict)}


def main():
    m = build()
    _inject_persistent_chrome(m)

    nav = m["app"]["shared_ui"]["bottom_nav"]
    nav_ids = [t["id"] for t in nav]
    check(set(nav_ids) == {"nav_home", "nav_proj"},
          f"invalid slot pruned from spec -> {nav_ids}")
    check(all(t["target"] in m["pages"] for t in nav),
          "every remaining spec slot targets a real page")

    pages = m["pages"]
    # task_detail: not a nav target, not modal -> gets both valid tabs
    td = nav_ids_on(pages["task_detail"])
    check({"nav_home", "nav_proj"} <= td and "nav_cal" not in td,
          f"non-target page gets valid tabs, not the invalid one -> {td}")
    # dashboard: it's the Home target -> Home tab skipped (selected), Projects present
    dh = nav_ids_on(pages["dashboard"])
    check("nav_home" not in dh and "nav_proj" in dh,
          f"current-tab (Home) skipped on its own page -> {dh}")
    # projects page: Projects tab skipped, Home present
    pr = nav_ids_on(pages["projects"])
    check("nav_proj" not in pr and "nav_home" in pr,
          f"current-tab (Projects) skipped on its own page -> {pr}")
    # modal page: no nav injected
    cf = nav_ids_on(pages["confirm_sheet"])
    check(not ({"nav_home", "nav_proj"} & cf),
          f"modal page skipped (no nav) -> {cf}")

    print("\nALL PASS" if ok else "\nSOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
