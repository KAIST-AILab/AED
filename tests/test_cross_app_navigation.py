from __future__ import annotations

import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from src.environment import AppGenEnv, format_system_action, format_tap_action
from src.launcher import (
    launcher_source_is_launchable,
    load_launcher_registry,
    register_launcher_app,
    select_installed_apps,
)
from src.swift_plugin_mobile import (
    _advance_page_mobile,
    _mobile_resolve_transition,
    _replay_navigation_mobile,
    _rollout_back,
    _rollout_goto,
    _rollout_home,
    _rollout_transition,
    _ui_xapp,
    appgen_multi_turn_mobile,
)


def _write_ui(env_dir: Path, payload: dict) -> Path:
    env_dir.mkdir(parents=True, exist_ok=True)
    (env_dir / "images").mkdir(exist_ok=True)
    ui_path = env_dir / "ui_structure.json"
    ui_path.write_text(json.dumps(payload), encoding="utf-8")
    for page in (payload.get("pages") or {}).values():
        images = [str((page or {}).get("image") or "")]
        images.extend(
            str(entry.get("image") or "")
            for entry in (page or {}).get("state_images") or []
            if isinstance(entry, dict)
        )
        images.extend(
            str(value or "")
            for value in ((page or {}).get("filled_images") or {}).values()
        )
        for image in images:
            if not image:
                continue
            image_path = env_dir / image
            image_path.parent.mkdir(parents=True, exist_ok=True)
            image_path.write_bytes(b"image")
    return ui_path


def _external_ui() -> dict:
    return {
        "app": {
            "root_page": "external_first",
            "launcher": {"app_root_page": "external_first"},
        },
        "pages": {
            "external_first": {
                "image": "images/external_first.png",
                "transitions": [
                    {
                        "action": "tap",
                        "target_page": "external_detail",
                        "target_element": "open_detail",
                        "target_element_label": "Open detail",
                        "icon_bbox": [0, 100, 99, 199],
                    },
                    {
                        "action": "tap",
                        "target_page": "external_missing_image",
                        "target_element": "broken_detail",
                        "target_element_label": "Broken detail",
                        "icon_bbox": [200, 100, 299, 199],
                    },
                ],
            },
            "external_detail": {
                "image": "images/external_detail.png",
                "transitions": [
                    {
                        "action": "press_home",
                        "target_page": "rendered_phone_home",
                    }
                ],
            },
            "external_missing_image": {"image": "", "transitions": []},
            # Rendered pools use opaque page_N keys; semantic_id is the only
            # reliable way to exclude another app's own launcher chrome.
            "rendered_phone_home": {
                "semantic_id": "phone_home",
                "image": "images/rendered_phone_home.png",
                "transitions": [],
            },
            "rendered_ext_stub": {
                "semantic_id": "ext_app_nested",
                "image": "",
                "transitions": [],
            },
        },
    }


def _minimal_launchable_ui() -> dict:
    return {
        "app": {"root_page": "first"},
        "pages": {
            "first": {"image": "images/first.png", "transitions": []}
        },
    }


def _stateful_external_ui() -> dict:
    ui = _external_ui()
    ui["app"]["initial_state"] = {"enabled": False}
    ui["pages"]["external_first"]["transitions"].append(
        {
            "action": "tap",
            "target_element": "conditional",
            "target_element_label": "Conditional",
            "icon_bbox": [400, 100, 499, 199],
            "branches": [
                {
                    "when": {"enabled": False},
                    "target_page": "external_enabled",
                    "set": {"enabled": True},
                },
                {"when": {}, "target_page": "external_detail"},
            ],
        }
    )
    ui["pages"]["external_enabled"] = {
        "image": "images/external_enabled.png",
        "transitions": [],
        "state_images": [
            {
                "when": {"enabled": True},
                "image": "images/external_enabled_on.png",
            }
        ],
    }
    return ui


def _primary_ui(external_dir: Path) -> dict:
    valid_icon = {
        "action": "tap",
        "target_page": "ext_app_other",
        "target_element": "other_icon",
        "target_element_label": "Other",
        "icon_bbox": [0, 0, 99, 99],
    }
    missing_icon = {
        "action": "tap",
        "target_page": "ext_app_missing",
        "target_element": "missing_icon",
        "target_element_label": "Missing",
        "icon_bbox": [100, 0, 199, 99],
    }
    return {
        "app": {
            "root_page": "phone_home",
            "launcher": {
                "app_root_page": "primary_first",
                "ext_app_pages": {
                    "ext_app_other": {
                        "app_id": "other",
                        "name": "Other",
                        "output_dir": str(external_dir),
                    },
                    "ext_app_missing": {
                        "app_id": "missing",
                        "name": "Missing",
                        "output_dir": "",
                    },
                },
            },
        },
        "pages": {
            "phone_home": {
                "image": "images/phone_home.png",
                "transitions": [valid_icon, missing_icon],
            },
            "app_drawer": {
                "image": "images/app_drawer.png",
                "transitions": [dict(valid_icon), dict(missing_icon)],
            },
            "primary_first": {
                "image": "images/primary_first.png",
                "transitions": [
                    {
                        "action": "tap",
                        "target_page": "primary_missing_image",
                        "target_element": "broken_primary",
                        "target_element_label": "Broken primary",
                        "icon_bbox": [300, 100, 399, 199],
                    }
                ],
            },
            "primary_missing_image": {"image": "", "transitions": []},
            "ext_app_other": {"image": "", "transitions": []},
            "ext_app_missing": {"image": "", "transitions": []},
        },
    }


def _tap(env: AppGenEnv, x: int, y: int):
    return env.step(format_tap_action("test tap", x, y), coord_space="pixel")


def _system(env: AppGenEnv, action: str):
    return env.step(format_system_action("test system action", action))


def test_external_icon_opens_real_first_screen_and_back_returns_home(
    tmp_path: Path,
) -> None:
    external_dir = tmp_path / "external"
    _write_ui(external_dir, _external_ui())
    primary_path = _write_ui(
        tmp_path / "primary", _primary_ui(external_dir)
    )

    env = AppGenEnv()
    env.load(primary_path)
    env.reset("app_drawer", "primary_first")

    obs, _, _, info = _tap(env, 50, 50)
    assert obs["page_id"] == "other::external_first"
    assert obs["image"] == str(
        external_dir / "images" / "external_first.png"
    )
    assert info["navigated_to"] == "other::external_first"
    assert "other::rendered_phone_home" not in env._pages
    assert "other::rendered_ext_stub" not in env._pages
    assert env._pages["other::external_detail"]["transitions"][0][
        "target_page"
    ] == "phone_home"

    obs, _, _, _ = _tap(env, 50, 150)
    assert obs["page_id"] == "other::external_detail"

    obs, _, _, info = _system(env, "press_back")
    assert obs["page_id"] == "phone_home"
    assert info["returned_to_launcher"] is True
    assert env._nav_stack == []


def test_home_clears_external_history_and_back_does_not_reopen_app(
    tmp_path: Path,
) -> None:
    external_dir = tmp_path / "external"
    _write_ui(external_dir, _external_ui())
    primary_path = _write_ui(
        tmp_path / "primary", _primary_ui(external_dir)
    )

    env = AppGenEnv()
    env.load(primary_path)
    env.reset("phone_home", "primary_first")
    _tap(env, 50, 50)

    obs, _, _, info = _system(env, "press_home")
    assert obs["page_id"] == "phone_home"
    assert info["returned_to_launcher"] is True
    assert env._nav_stack == []

    obs, _, _, info = _system(env, "press_back")
    assert obs["page_id"] == "phone_home"
    assert info["navigated_to"] is None


def test_broken_internal_external_edge_is_noop_not_blank(tmp_path: Path) -> None:
    external_dir = tmp_path / "external"
    _write_ui(external_dir, _external_ui())
    primary_path = _write_ui(
        tmp_path / "primary", _primary_ui(external_dir)
    )

    env = AppGenEnv()
    env.load(primary_path)
    env.reset("phone_home", "primary_first")
    first, _, _, _ = _tap(env, 50, 50)
    assert first["page_id"] == "other::external_first"

    obs, _, _, info = _tap(env, 250, 150)
    assert obs["page_id"] == "other::external_first"
    assert obs["image"] == first["image"]
    assert info["navigated_to"] is None
    assert env._nav_stack == ["phone_home"]


def test_external_branch_state_is_namespaced_and_matches_swift(
    tmp_path: Path,
) -> None:
    external_dir = tmp_path / "external"
    _write_ui(external_dir, _stateful_external_ui())
    primary_path = _write_ui(
        tmp_path / "primary", _primary_ui(external_dir)
    )

    env = AppGenEnv()
    env.load(primary_path)
    env.reset("phone_home", "primary_first")
    _tap(env, 50, 50)
    obs, _, _, _ = _tap(env, 450, 150)
    assert obs["page_id"] == "other::external_enabled"
    assert obs["image"] == str(
        external_dir / "images" / "external_enabled_on.png"
    )
    assert env._state["other::enabled"] is True
    assert "enabled" not in env._state

    ui, page_dir = _ui_xapp(str(primary_path.parent))
    transition = next(
        t
        for t in ui["pages"]["other::external_first"]["transitions"]
        if t.get("target_element") == "conditional"
    )
    state = dict((ui.get("app") or {}).get("initial_state") or {})
    target, _ = _mobile_resolve_transition(transition, state)
    assert target == "other::external_enabled"
    assert transition["branches"][0]["when"] == {
        "other::enabled": False
    }
    assert ui["pages"]["other::external_enabled"]["state_images"][0][
        "when"
    ] == {"other::enabled": True}

    inp = {
        "curr_page": "other::external_first",
        "images": [{
            "bytes": None,
            "path": str(external_dir / "images" / "external_first.png"),
        }],
        "_nav_stack": ["phone_home"],
    }
    assert _rollout_transition(
        inp,
        str(primary_path.parent),
        page_dir,
        transition,
        state,
    )
    assert inp["curr_page"] == "other::external_enabled"
    assert state["other::enabled"] is True

    tool_call = (
        '<tool_call>{"name":"mobile_use","arguments":'
        '{"action":"tap","coordinate":[450,150]}}</tool_call>'
    )
    with mock.patch(
        "src.swift_plugin_mobile._find_transition_by_coord",
        return_value=transition,
    ):
        replay_page = _replay_navigation_mobile(
            str(primary_path.parent),
            "other::external_first",
            [{"role": "assistant", "content": tool_call}],
        )
    assert replay_page == "other::external_enabled"

    dense_state = dict((ui.get("app") or {}).get("initial_state") or {})
    with mock.patch(
        "src.swift_plugin_mobile._find_transition_by_coord",
        return_value=transition,
    ):
        dense_page, _ = _advance_page_mobile(
            {"action": "tap", "coordinate": [450, 150]},
            "tap",
            "other::external_first",
            ui["pages"],
            str(primary_path.parent),
            "",
            page_dir,
            dense_state,
            coord_mode="absolute",
        )
    assert dense_page == "other::external_enabled"
    assert dense_state["other::enabled"] is True

    live_input = {
        "messages": [
            {"role": "user", "content": "Goal: test conditional navigation"},
            {"role": "assistant", "content": tool_call},
        ],
        "images": [{
            "bytes": None,
            "path": str(external_dir / "images" / "external_first.png"),
        }],
        "env_dir": str(primary_path.parent),
        "curr_page": "other::external_first",
        "initial_state": {},
        "_nav_stack": ["phone_home"],
    }
    with mock.patch(
        "src.swift_plugin_mobile._find_transition_by_coord",
        return_value=transition,
    ):
        live_output = appgen_multi_turn_mobile([live_input])[0]
    assert live_output["curr_page"] == "other::external_enabled"
    assert live_output["_app_state"]["other::enabled"] is True
    assert live_output["images"][0]["path"] == str(
        external_dir / "images" / "external_enabled_on.png"
    )


def test_unmounted_icon_and_empty_area_are_launcher_noops(tmp_path: Path) -> None:
    external_dir = tmp_path / "external"
    _write_ui(external_dir, _external_ui())
    primary_path = _write_ui(
        tmp_path / "primary", _primary_ui(external_dir)
    )

    env = AppGenEnv()
    env.load(primary_path)
    initial = env.reset("phone_home", "primary_first")

    obs, _, _, info = _tap(env, 150, 50)
    assert obs["page_id"] == initial["page_id"] == "phone_home"
    assert obs["image"] == initial["image"]
    assert info["navigated_to"] is None
    assert env._nav_stack == []

    obs, _, _, info = _tap(env, 500, 500)
    assert obs["page_id"] == "phone_home"
    assert obs["image"] == initial["image"]
    assert info["navigated_to"] is None
    assert env._nav_stack == []


def test_primary_internal_edge_without_observation_is_noop(tmp_path: Path) -> None:
    external_dir = tmp_path / "external"
    _write_ui(external_dir, _external_ui())
    primary_path = _write_ui(
        tmp_path / "primary", _primary_ui(external_dir)
    )

    env = AppGenEnv()
    env.load(primary_path)
    initial = env.reset("primary_first", "phone_home")
    obs, _, _, info = _tap(env, 350, 150)

    assert obs["page_id"] == initial["page_id"] == "primary_first"
    assert obs["image"] == initial["image"]
    assert info["unavailable_target"] == "primary_missing_image"
    assert info["navigated_to"] is None
    assert env._nav_stack == []


def test_launcher_selection_excludes_placeholder_and_stale_apps(
    tmp_path: Path,
) -> None:
    valid_dir = tmp_path / "valid"
    _write_ui(valid_dir, _minimal_launchable_ui())
    stale_dir = tmp_path / "stale"

    selected = select_installed_apps(
        [
            {"app_id": "placeholder", "name": "Placeholder", "output_dir": ""},
            {"app_id": "stale", "name": "Stale", "output_dir": str(stale_dir)},
            {"app_id": "valid", "name": "Valid", "output_dir": str(valid_dir)},
        ],
        current_app={"app_id": "current", "name": "Current"},
        max_apps=20,
        max_per_category=20,
    )

    assert {app["app_id"] for app in selected} == {"current", "valid"}


def test_transient_missing_source_becomes_launchable_after_render(
    tmp_path: Path,
) -> None:
    app_dir = tmp_path / "rendering_app"
    assert launcher_source_is_launchable(app_dir) is False

    _write_ui(app_dir, _minimal_launchable_ui())

    assert launcher_source_is_launchable(app_dir) is True


def test_empty_legacy_output_dir_recovers_by_unique_registry_name(
    tmp_path: Path,
) -> None:
    external_dir = tmp_path / "external"
    _write_ui(external_dir, _external_ui())
    registry = tmp_path / "launcher.yaml"
    register_launcher_app(
        registry,
        app_id="registry_other",
        name="Other",
        category="test",
        output_dir=str(external_dir),
    )
    primary = _primary_ui(external_dir)
    primary["app"]["launcher"]["ext_app_pages"]["ext_app_other"][
        "output_dir"
    ] = ""
    primary_path = _write_ui(tmp_path / "primary", primary)

    with mock.patch.dict(
        "os.environ", {"LAUNCHER_REGISTRY": str(registry)}, clear=False
    ):
        env = AppGenEnv()
        env.load(primary_path)
        env.reset("phone_home", "primary_first")
        obs, _, _, _ = _tap(env, 50, 50)

    assert obs["page_id"] == "other::external_first"
    assert obs["image"] == str(
        external_dir / "images" / "external_first.png"
    )


def test_empty_legacy_output_dir_recovers_from_unique_env_pool_alias(
    tmp_path: Path,
) -> None:
    pool_root = tmp_path / "pool"
    external_dir = pool_root / "test" / "external"
    external_ui = _external_ui()
    external_ui["app"].update(
        {"name": "Other", "application_id": "other"}
    )
    _write_ui(external_dir, external_ui)

    primary = _primary_ui(tmp_path / "missing_direct_source")
    primary["app"]["launcher"]["ext_app_pages"]["ext_app_other"][
        "output_dir"
    ] = ""
    primary_path = _write_ui(tmp_path / "primary", primary)

    with mock.patch.dict(
        "os.environ",
        {
            "LAUNCHER_REGISTRY": "",
            "LAUNCHER_SOURCE_ROOTS": str(pool_root),
            "ENV_POOL": "",
        },
        clear=False,
    ):
        env = AppGenEnv()
        env.load(primary_path)
        env.reset("phone_home", "primary_first")
        obs, _, _, _ = _tap(env, 50, 50)

    assert obs["page_id"] == "other::external_first"


def test_conflicting_registry_name_and_id_stays_on_launcher(
    tmp_path: Path,
) -> None:
    registry = tmp_path / "launcher.yaml"
    name_match = tmp_path / "name_match"
    id_match = tmp_path / "id_match"
    _write_ui(name_match, _external_ui())
    _write_ui(id_match, _external_ui())
    register_launcher_app(
        registry,
        app_id="different_id",
        name="Other",
        category="test",
        output_dir=str(name_match),
    )
    register_launcher_app(
        registry,
        app_id="other",
        name="Different Name",
        category="test",
        output_dir=str(id_match),
    )

    primary = _primary_ui(tmp_path / "missing_direct_source")
    primary["app"]["launcher"]["ext_app_pages"]["ext_app_other"][
        "output_dir"
    ] = ""
    primary_path = _write_ui(tmp_path / "primary", primary)

    with mock.patch.dict(
        "os.environ",
        {
            "LAUNCHER_REGISTRY": str(registry),
            "LAUNCHER_SOURCE_ROOTS": "",
            "ENV_POOL": "",
        },
        clear=False,
    ):
        env = AppGenEnv()
        env.load(primary_path)
        initial = env.reset("phone_home", "primary_first")
        obs, _, _, info = _tap(env, 50, 50)

    assert obs["page_id"] == initial["page_id"] == "phone_home"
    assert info["navigated_to"] is None


def test_ambiguous_registry_alias_does_not_open_wrong_app(tmp_path: Path) -> None:
    registry = tmp_path / "launcher.yaml"
    for index in range(2):
        external_dir = tmp_path / f"external_{index}"
        _write_ui(external_dir, _external_ui())
        register_launcher_app(
            registry,
            app_id=f"registry_other_{index}",
            name="Other",
            category="test",
            output_dir=str(external_dir),
        )

    primary = _primary_ui(tmp_path / "does_not_exist")
    meta = primary["app"]["launcher"]["ext_app_pages"]["ext_app_other"]
    meta["output_dir"] = ""
    meta["app_id"] = "unmatched_category"
    primary_path = _write_ui(tmp_path / "primary", primary)

    with mock.patch.dict(
        "os.environ", {"LAUNCHER_REGISTRY": str(registry)}, clear=False
    ):
        env = AppGenEnv()
        env.load(primary_path)
        initial = env.reset("phone_home", "primary_first")
        obs, _, _, info = _tap(env, 50, 50)

    assert obs["page_id"] == initial["page_id"] == "phone_home"
    assert obs["image"] == initial["image"]
    assert info["navigated_to"] is None


def test_concurrent_registry_updates_do_not_lose_apps(tmp_path: Path) -> None:
    registry = tmp_path / "launcher.yaml"
    app_dirs = []
    for index in range(12):
        app_dir = tmp_path / f"app_{index}"
        _write_ui(app_dir, _minimal_launchable_ui())
        app_dirs.append(app_dir)

    def _register(index: int) -> None:
        register_launcher_app(
            registry,
            app_id=f"app_{index}",
            name=f"App {index}",
            category="test",
            output_dir=str(app_dirs[index]),
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_register, range(len(app_dirs))))

    registered = load_launcher_registry(registry)
    assert {app["app_id"] for app in registered} == {
        f"app_{index}" for index in range(len(app_dirs))
    }


def test_swift_online_rollout_matches_environment_contract(tmp_path: Path) -> None:
    external_dir = tmp_path / "external"
    _write_ui(external_dir, _external_ui())
    primary_path = _write_ui(
        tmp_path / "primary", _primary_ui(external_dir)
    )
    env_dir = str(primary_path.parent)

    ui, page_dir = _ui_xapp(env_dir)
    home_transitions = ui["pages"]["phone_home"]["transitions"]
    targets = {str(t.get("target_page") or "") for t in home_transitions}
    assert "other::external_first" in targets
    assert "ext_app_missing" not in targets

    inp = {
        "curr_page": "phone_home",
        "images": [{"bytes": None, "path": str(primary_path.parent / "images" / "phone_home.png")}],
        "_nav_stack": [],
    }
    assert _rollout_goto(
        inp, env_dir, page_dir, "other::external_first"
    )
    assert _rollout_goto(
        inp, env_dir, page_dir, "other::external_detail"
    )
    assert _rollout_back(
        inp, env_dir, page_dir, "", home_target="phone_home"
    )
    assert inp["curr_page"] == "phone_home"
    assert inp["_nav_stack"] == []

    assert _rollout_goto(
        inp, env_dir, page_dir, "other::external_first"
    )
    assert _rollout_home(inp, env_dir, page_dir, "phone_home")
    assert inp["curr_page"] == "phone_home"
    assert inp["_nav_stack"] == []


def load_tests(loader, tests, pattern):
    """Allow the contract suite to run without installing pytest locally."""
    suite = unittest.TestSuite()
    cases = [
        test_external_icon_opens_real_first_screen_and_back_returns_home,
        test_home_clears_external_history_and_back_does_not_reopen_app,
        test_broken_internal_external_edge_is_noop_not_blank,
        test_external_branch_state_is_namespaced_and_matches_swift,
        test_unmounted_icon_and_empty_area_are_launcher_noops,
        test_primary_internal_edge_without_observation_is_noop,
        test_launcher_selection_excludes_placeholder_and_stale_apps,
        test_transient_missing_source_becomes_launchable_after_render,
        test_empty_legacy_output_dir_recovers_by_unique_registry_name,
        test_empty_legacy_output_dir_recovers_from_unique_env_pool_alias,
        test_conflicting_registry_name_and_id_stays_on_launcher,
        test_ambiguous_registry_alias_does_not_open_wrong_app,
        test_concurrent_registry_updates_do_not_lose_apps,
        test_swift_online_rollout_matches_environment_contract,
    ]

    for case in cases:
        def _run(fn=case):
            with tempfile.TemporaryDirectory() as tmp:
                fn(Path(tmp))

        suite.addTest(unittest.FunctionTestCase(_run, description=case.__name__))
    return suite
