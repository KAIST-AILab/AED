"""Unit checks for the AppGenEnv conditional-transition state engine.

No rendering / Playwright needed. The fixture writes tiny placeholder image
files because runtime navigation now rejects destinations that cannot produce
an observation. Run: python tests/test_state_engine.py
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.environment import AppGenEnv, format_tap_action  # noqa: E402

CANVAS_W, CANVAS_H = 1080, 2400


def tap_at(bbox):
    """Build a tap response whose 0-1000 normalized coord lands in `bbox`."""
    cx = (bbox[0] + bbox[2]) // 2
    cy = (bbox[1] + bbox[3]) // 2
    nx = round(cx * 1000 / CANVAS_W)
    ny = round(cy * 1000 / CANVAS_H)
    return format_tap_action("tap", nx, ny)


# bboxes
BB_CHECKOUT = [100, 100, 500, 200]
BB_LOGIN_SUBMIT = [100, 300, 500, 400]
BB_ADD = [100, 500, 500, 600]
BB_TOGGLE = [100, 700, 500, 800]


def build_ui():
    return {
        "app": {
            "name": "T", "application_id": "t",
            "device": {"width": CANVAS_W, "height": CANVAS_H},
            "root_page": "home",
            "initial_state": {"logged_in": False, "cart_count": 0, "roundup": False},
        },
        "pages": {
            "home": {
                "page_name": "Home", "image": "images/home.png",
                "state_images": [
                    {"when": {"roundup": True}, "image": "images/home_roundup_on.png"},
                ],
                "transitions": [
                    {  # conditional checkout: login-gate
                        "action": "tap", "target_element": "checkout",
                        "icon_bbox": BB_CHECKOUT, "action_coord": [300, 150],
                        "branches": [
                            {"when": {"logged_in": False}, "target_page": "login"},
                            {"target_page": "payment", "set": {"checkout_started": True}},
                        ],
                    },
                    {  # counter effect, stays on home
                        "action": "tap", "target_element": "add_item",
                        "icon_bbox": BB_ADD, "action_coord": [300, 550],
                        "branches": [{"target_page": "home", "set": {"cart_count": {"+": 1}}}],
                    },
                    {  # toggle flips roundup in place (same page)
                        "action": "toggle", "target_element": "sw_roundup",
                        "icon_bbox": BB_TOGGLE, "action_coord": [300, 750],
                        "branches": [{"target_page": "home", "set": {"roundup": True}}],
                    },
                ],
            },
            "login": {
                "page_name": "Login", "image": "images/login.png",
                "transitions": [
                    {  # legacy single-target (no branches): sets logged_in
                        "action": "tap", "target_element": "login_submit",
                        "icon_bbox": BB_LOGIN_SUBMIT, "action_coord": [300, 350],
                        "target_page": "home", "set": {"logged_in": True},
                    },
                ],
            },
            "payment": {"page_name": "Payment", "image": "images/payment.png", "transitions": []},
        },
    }


def build_legacy_ui():
    """No initial_state, no branches — must behave exactly like before."""
    return {
        "app": {"name": "L", "application_id": "l",
                "device": {"width": CANVAS_W, "height": CANVAS_H}, "root_page": "a"},
        "pages": {
            "a": {"page_name": "A", "image": "images/a.png",
                  "transitions": [{"action": "tap", "target_element": "go",
                                   "icon_bbox": BB_CHECKOUT, "target_page": "b"}]},
            "b": {"page_name": "B", "image": "images/b.png", "transitions": []},
        },
    }


def load_env(ui):
    d = Path(tempfile.mkdtemp())
    (d / "ui_structure.json").write_text(json.dumps(ui))
    for page in (ui.get("pages") or {}).values():
        image_paths = []
        if page.get("image"):
            image_paths.append(page["image"])
        image_paths.extend(
            entry["image"]
            for entry in page.get("state_images") or []
            if isinstance(entry, dict) and entry.get("image")
        )
        image_paths.extend(
            value
            for value in (page.get("filled_images") or {}).values()
            if value
        )
        for image in image_paths:
            image_path = d / image
            image_path.parent.mkdir(parents=True, exist_ok=True)
            image_path.write_bytes(b"image")
    env = AppGenEnv()
    env.load(d / "ui_structure.json")
    return env


def main():
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("PASS" if cond else "FAIL"), msg)
        ok = ok and cond

    # ── Conditional checkout: logged-out → login ──
    env = load_env(build_ui())
    env.reset("home", "payment")
    obs, r, done, info = env.step(tap_at(BB_CHECKOUT))
    check(info.get("navigated_to") == "login", "logged-out checkout routes to login")

    # login submit (legacy single-target with effect) sets logged_in
    obs, r, done, info = env.step(tap_at(BB_LOGIN_SUBMIT))
    check(info.get("navigated_to") == "home", "login submit returns home")
    check(info.get("state", {}).get("logged_in") is True, "login set logged_in=True")

    # now checkout routes to payment (default branch) + sets checkout_started
    obs, r, done, info = env.step(tap_at(BB_CHECKOUT))
    check(info.get("navigated_to") == "payment", "logged-in checkout routes to payment")
    check(info.get("state", {}).get("checkout_started") is True, "payment branch effect applied")

    # ── Counter effect ──
    env = load_env(build_ui())
    env.reset("home", "home")
    env.step(tap_at(BB_ADD))
    obs, r, done, info = env.step(tap_at(BB_ADD))
    check(info.get("state", {}).get("cart_count") == 2, "add_item increments counter to 2")

    # ── Toggle flips state in place + state_images picks ON image ──
    env = load_env(build_ui())
    env.reset("home", "home")
    obs0 = env._make_obs()
    check(obs0["image"].endswith("images/home.png"), "OFF state shows base home image")
    obs, r, done, info = env.step(tap_at(BB_TOGGLE))
    check(info.get("navigated_to") == "home", "toggle stays on home")
    check(info.get("state", {}).get("roundup") is True, "toggle set roundup=True")
    check(obs["image"].endswith("images/home_roundup_on.png"),
          "ON state selects state_images variant (D7 fix)")

    # ── Backward compat: legacy env steps identically, no state ──
    env = load_env(build_legacy_ui())
    env.reset("a", "b")
    obs, r, done, info = env.step(tap_at(BB_CHECKOUT))
    check(info.get("navigated_to") == "b", "legacy single-target tap navigates")
    check("state" not in info, "legacy env exposes no state in info")
    check(obs["image"].endswith("images/b.png"), "legacy obs uses static image")

    print("\nALL PASS" if ok else "\nSOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
