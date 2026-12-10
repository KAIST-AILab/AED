# Copyright 2025 appgen / UED-GRPO integration.
#
# Fast unit tests (NO GPU, NO LLM, NO real env generation) for the verl-agent
# mobilegui (AppGen) integration package. Mocks generation; loads only on-disk
# fixtures. Run:  pytest verl_integration/tests/test_mobilegui.py
#
# Each test cites the exact source it pins (file:line) so a future refactor that
# breaks the contract fails here loudly.
#
# WHAT IS GROUNDED ON WHAT (read & confirmed before writing):
#   (A) appgen_projection  — verl_integration/mobilegui/projection.py:51
#         mirror of search_projection
#         (/private/tmp/verl-agent-src/.../env_package/search/projection.py:34):
#         returns (results, valids); passthrough text; valids[i]=0 when
#         parse_action(text)["type"]=="invalid" (src/environment.py:218/272).
#         The trained Qwen2.5-VL emits the mobile_use <tool_call> grammar parsed
#         by _parse_mobile_use (src/environment.py:169-215).
#   (B) build_text_obs byte-parity — verl_integration/mobilegui/env_manager.py:182
#         returns "<image> " + obs['instruction']; obs['instruction'] is the SFT
#         single-turn inline-history string (src/environment.py:1011-1018). The
#         eval path feeds exactly obs["instruction"] as the user text
#         (eval/eval_appgen.py:223-225 -> LocalQwenVL.predict text block
#         eval/eval_appgen.py:489). So manager text == "<image> " + eval text.
#   (C) worker reset/step — verl_integration/mobilegui/envs.py
#         build_appgen_envs(...) -> AppGenMultiProcessEnv; _sync_reset returns a
#         np.uint8 HWC image (envs.py:200/86) + info with 'won' (envs.py:207);
#         _sync_step sets info['won'] (envs.py:234). The manager's step() adds
#         info['is_action_valid'] (env_manager.py:170, mirror of base.py:91-92).
#   (D) env_kwargs->reset injection — verl.protocol.DataProto.repeat(
#         repeat_times=N, interleave=True) uses np.repeat(val, N, axis=0) on the
#         non_tensor_batch (/private/tmp/verl-agent-src/verl/protocol.py:720/749),
#         so each contiguous block of N rows shares one env_id == one uid-group
#         == one level (ray_trainer.py:1062-1067 + rollout_loop.py:309/504).
#         REQUIRES the verl package on PYTHONPATH (skipped otherwise).
#   (E) report regret — verl_integration/ued_bridge.py:256 UEDBridge.report
#         computes pos_adv = mean(max(0, a - a_bar)) per uid (train_swift.py:1545)
#         and calls teacher.report_result(..., learning_signal=pos_adv)
#         (src/ued_teacher.py:425). Default max-mode remains backward
#         compatible; episode-mode keeps dense components telemetry-only.
#
# Import note: appgen_projection / env_manager import ``src.*`` (our repo) and
# ``agent_system.environments.base`` (verl). The base-manager import is guarded
# at module top: when verl is not importable we still run the verl-free tests
# (A is parse-only, E is teacher-only) and SKIP the verl-dependent ones (C/D and
# the manager half of B) with a clear reason.

from __future__ import annotations

import ast
import json
import random
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

# ── make our repo importable (src.*, verl_integration.*) ──────────────────────
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Dependency tiers (each test skips with the right reason when its tier's deps
# are absent — e.g. local dev outside the Docker image that clones
# verl-agent@20bd331 and installs gym/omegaconf/networkx/torch):
#
#   _HAVE_SRC_ENV  : src.environment (needs networkx) + appgen_projection.
#                    projection.py imports ONLY src.environment.parse_action,
#                    but the package __init__ also imports .envs (-> gym), so we
#                    import the projection SUBMODULE BY FILE PATH to keep tier A
#                    free of the gym/verl dep (matching projection.py's own
#                    verl-free contract).  -> tests (A), (B-instruction).
#   _HAVE_UED      : src.ued_teacher + verl_integration.ued_bridge (torch-free:
#                    train_swift's top-level imports are stdlib + src only).
#                    -> tests (E).
#   _HAVE_VERL_BASE: env_manager + worker (need agent_system.environments.base
#                    [verl] and gym).  -> tests (C), (B-manager).
#   _HAVE_VERL_PROTOCOL: verl.protocol.DataProto.  -> test (D).
import importlib.util


def _import_by_path(mod_name: str, file_path: Path):
    """Import a single module file WITHOUT triggering its package __init__
    (so importing projection.py does not pull in .envs -> gym)."""
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_MOBILEGUI_DIR = _REPO_ROOT / "verl_integration" / "mobilegui"
_truncation = _import_by_path(
    "appgen_truncation_mod", _MOBILEGUI_DIR / "truncation.py"
)
apply_external_truncation = _truncation.apply_external_truncation

try:
    from src.environment import AppGenEnv, parse_action  # noqa: E402

    # Submodule-by-path: avoids the package __init__'s `.envs` (gym) import.
    _proj = _import_by_path("appgen_projection_mod", _MOBILEGUI_DIR / "projection.py")
    appgen_projection = _proj.appgen_projection

    _HAVE_SRC_ENV = True
    _SRC_ENV_SKIP_REASON = ""
except Exception as exc:  # pragma: no cover - depends on env
    AppGenEnv = None
    parse_action = None
    appgen_projection = None
    _HAVE_SRC_ENV = False
    _SRC_ENV_SKIP_REASON = (
        f"src.environment / projection not importable: {type(exc).__name__}: {exc}"
    )

try:
    from src.ued_teacher import UEDConfig, UEDTeacher  # noqa: E402
    from verl_integration.ued_bridge import UEDBridge  # noqa: E402

    _HAVE_UED = True
    _UED_SKIP_REASON = ""
except Exception as exc:  # pragma: no cover - depends on env
    UEDConfig = UEDTeacher = UEDBridge = None
    _HAVE_UED = False
    _UED_SKIP_REASON = f"ued_teacher / ued_bridge not importable: {type(exc).__name__}: {exc}"

# env_manager.py + envs.py import ``agent_system.environments.base`` (verl) + gym.
try:
    from verl_integration.mobilegui.env_manager import (  # noqa: E402
        AppGenEnvironmentManager,
    )
    from verl_integration.mobilegui.envs import build_appgen_envs  # noqa: E402

    _HAVE_VERL_BASE = True
    _VERL_SKIP_REASON = ""
except Exception as exc:  # pragma: no cover - depends on env
    AppGenEnvironmentManager = None
    build_appgen_envs = None
    _HAVE_VERL_BASE = False
    _VERL_SKIP_REASON = (
        "verl env package not importable (agent_system.environments.base / gym): "
        f"{type(exc).__name__}: {exc}"
    )

# verl.protocol.DataProto for the real repeat() injection test (D).
try:
    from verl.protocol import DataProto  # noqa: E402

    _HAVE_VERL_PROTOCOL = True
    _PROTOCOL_SKIP_REASON = ""
except Exception as exc:  # pragma: no cover - depends on env
    DataProto = None
    _HAVE_VERL_PROTOCOL = False
    _PROTOCOL_SKIP_REASON = f"verl.protocol not importable: {type(exc).__name__}: {exc}"


# ──────────────────────────────────────────────────────────────────────────────
# Fixtures: a minimal 2-page AppGen ui_structure.json + real page PNGs.
# ──────────────────────────────────────────────────────────────────────────────

CANVAS_W, CANVAS_H = 1080, 2400
# A tap-target bbox on the home page. Coordinates are RAW DEVICE PIXELS (the
# ui_structure convention, src/environment.py:284); the worker drives the env
# with coord_space="absolute" (envs.py:124) so the agent emits these pixels
# directly (no 0-1000 scaling).
BB_SHOP = [100, 200, 500, 360]
SHOP_CX, SHOP_CY = (BB_SHOP[0] + BB_SHOP[2]) // 2, (BB_SHOP[1] + BB_SHOP[3]) // 2  # 300,280


def _build_ui() -> dict:
    """Minimal 2-page app: home --tap btn_shop--> shop, plus one task whose
    optimal path is [home, shop]. ``btn_shop`` has NO target_element_label, so
    history_format.element_label -> id_to_readable('btn_shop') -> 'shop'
    (src/history_format.py:32-48). This makes the post-tap inline-History
    fragment deterministically 'tap shop'."""
    return {
        "app": {
            "name": "FixtureShop",
            "application_id": "fixtureshop",
            "device": {"width": CANVAS_W, "height": CANVAS_H},
            "root_page": "home",
        },
        "pages": {
            "home": {
                "page_name": "Home",
                "image": "images/home.png",
                "transitions": [
                    {
                        "action": "tap",
                        "target_element": "btn_shop",
                        "icon_bbox": BB_SHOP,
                        "action_coord": [SHOP_CX, SHOP_CY],
                        "target_page": "shop",
                    },
                ],
            },
            "shop": {
                "page_name": "Shop",
                "image": "images/shop.png",
                "transitions": [],
            },
        },
        "tasks": [
            {
                "id": "t0",
                "name": "go to shop",
                "description": "Open the shop page",
                "path": ["home", "shop"],
                "transitions": [
                    {
                        "action": "tap",
                        "target_element": "btn_shop",
                        "icon_bbox": BB_SHOP,
                        "action_coord": [SHOP_CX, SHOP_CY],
                    }
                ],
            }
        ],
    }


def _write_fixture_app(tmp: Path) -> Path:
    """Write ui_structure.json + two real PNG page images into ``tmp`` and
    return the ui_structure.json path. Real PNGs are required for test (C):
    the worker loads obs['image'] (a FILE PATH) into a uint8 array via
    PIL.Image.open (envs.py:73-88)."""
    from PIL import Image

    (tmp / "images").mkdir(parents=True, exist_ok=True)
    # Distinct solid colors so a path<->pixel mixup would be visible.
    Image.new("RGB", (CANVAS_W, CANVAS_H), (10, 20, 30)).save(tmp / "images" / "home.png")
    Image.new("RGB", (CANVAS_W, CANVAS_H), (200, 100, 50)).save(tmp / "images" / "shop.png")
    ui_path = tmp / "ui_structure.json"
    ui_path.write_text(json.dumps(_build_ui()), encoding="utf-8")
    return ui_path


def _load_fixture_env(tmp: Path) -> tuple[AppGenEnv, Path]:
    ui_path = _write_fixture_app(tmp)
    env = AppGenEnv()
    env.load(ui_path)
    return env, ui_path


# Canonical mobile_use <tool_call> action strings the trained model emits
# (src/environment.py:169-215 _parse_mobile_use). Coordinates are absolute
# pixels for the worker (coord_space="absolute").
def _tool_call(args: dict) -> str:
    return '<tool_call>{"name": "mobile_use", "arguments": %s}</tool_call>' % json.dumps(args)


ACT_TAP = _tool_call({"action": "click", "coordinate": [SHOP_CX, SHOP_CY]})
ACT_TYPE = _tool_call({"action": "type", "text": "hello"})
ACT_SWIPE = _tool_call(
    {"action": "swipe", "coordinate": [540, 1800], "coordinate2": [540, 600]}
)
ACT_COMPLETE = _tool_call({"action": "terminate", "status": "success"})
ACT_TERMINATE_FAILURE = _tool_call({"action": "terminate", "status": "failure"})
ACT_SCROLL_UP = _tool_call({"action": "scroll", "direction": "up"})
ACT_MENU = _tool_call({"action": "system_button", "button": "Menu"})
ACT_WAIT = _tool_call({"action": "wait", "time": 1.5})
ACT_ANSWER = _tool_call({"action": "answer", "text": "done"})
# Malformed: empty string and pure prose (no parseable tool_call / Action:).
ACT_BAD_EMPTY = ""
ACT_BAD_PROSE = "I think I should tap the shop button now."


def _gt_home_to_shop() -> list[dict]:
    """Dense-scorer transition schema, including explicit from/to page ids."""
    return [
        {
            "from": "home",
            "to": "shop",
            "action": "tap",
            "target_element": "btn_shop",
            "icon_bbox": BB_SHOP,
            "action_coord": [SHOP_CX, SHOP_CY],
            "target_page": "shop",
        }
    ]


def _tap_at(x: int, y: int) -> str:
    return _tool_call({"action": "click", "coordinate": [x, y]})


# ──────────────────────────────────────────────────────────────────────────────
# Multi-turn SFT transcript conversion.
# ──────────────────────────────────────────────────────────────────────────────


def test_multiturn_sft_prefix_messages_strip_inline_history(tmp_path: Path):
    """Multi-turn SFT rows keep one supervised target per sample while prior
    gold actions are represented as real assistant messages and prior user
    screenshots are replaced by a placeholder."""
    _write_fixture_app(tmp_path)
    from src.mobile_transcript import PREVIOUS_USER_PLACEHOLDER
    from src.sft_data_generator_qwen3 import harvest_env

    samples = harvest_env(tmp_path, transcript_format="multi_turn")

    assert len(samples) == 2
    first, second = samples
    assert [m["role"] for m in first["messages"]] == ["user", "assistant"]
    assert first["messages"][0]["content"].startswith("<image> Goal:")
    assert "History:" not in first["messages"][0]["content"]

    assert [m["role"] for m in second["messages"]] == [
        "user", "assistant", "user", "assistant"
    ]
    assert second["messages"][0]["content"] == PREVIOUS_USER_PLACEHOLDER
    assert second["messages"][1]["content"] == first["messages"][1]["content"]
    assert second["messages"][2]["content"].startswith("<image> Goal:")
    assert "History:" not in second["messages"][2]["content"]
    assert sum("<image>" in m["content"] for m in second["messages"]) == 1


@pytest.mark.skipif(not _HAVE_SRC_ENV, reason=_SRC_ENV_SKIP_REASON)
def test_parse_mobile_use_malformed_coordinate_is_invalid_not_crash():
    """Weak policies may emit malformed numeric coordinates like ``50...``.
    The env must treat them as invalid actions instead of crashing rollout."""
    bad = _tool_call({"action": "click", "coordinate": [123, "50..."]})
    assert parse_action(bad)["type"] == "invalid"

    bad_swipe = (
        '<tool_call>{"name": "mobile_use", "arguments": '
        '{"action": "swipe", "coordinate": [10,20], '
        '"coordinate2": [30, 40...]}}</tool_call>'
    )
    assert parse_action(bad_swipe)["type"] == "invalid"


@pytest.mark.skipif(not _HAVE_SRC_ENV, reason=_SRC_ENV_SKIP_REASON)
def test_exact_system_prompt_action_vocabulary_is_fully_mapped():
    """Every action exposed by the exact reference/GRPO system prompt is parsed.

    In particular, terminate(success) is the verified-completion alias while
    terminate(failure) remains a distinct unsuccessful terminal action.
    """
    expected = {
        ACT_TAP: "tap",
        _tool_call({"action": "long_press", "coordinate": [300, 280], "time": 1}): "long_press",
        ACT_SWIPE: "swipe",
        ACT_SCROLL_UP: "scroll",
        ACT_TYPE: "type",
        _tool_call({"action": "open_app", "app_name": "Contacts"}): "open_app",
        ACT_ANSWER: "answer",
        _tool_call({"action": "system_button", "button": "Back"}): "press_back",
        _tool_call({"action": "system_button", "button": "Home"}): "press_home",
        ACT_MENU: "press_menu",
        _tool_call({"action": "system_button", "button": "Enter"}): "press_enter",
        ACT_WAIT: "wait",
        ACT_COMPLETE: "complete",
        ACT_TERMINATE_FAILURE: "terminate_failure",
    }
    for raw, action_type in expected.items():
        assert parse_action(raw)["type"] == action_type


@pytest.mark.skipif(not _HAVE_SRC_ENV, reason=_SRC_ENV_SKIP_REASON)
def test_terminate_status_and_direction_scroll_have_correct_env_semantics(tmp_path: Path):
    env, _ = _load_fixture_env(tmp_path)

    # Failure must remain failure even when issued on the goal page.
    env.reset("shop", "shop", task_description="already at goal")
    _obs, reward, done, info = env.step(ACT_TERMINATE_FAILURE, coord_space="absolute")
    assert done is True and reward == pytest.approx(0.0)
    assert info["success"] is False
    assert info["terminate_status"] == "failure"

    # Success is the public tool alias of the internal verified-complete action.
    env.reset("shop", "shop", task_description="already at goal")
    _obs, reward, done, info = env.step(ACT_COMPLETE, coord_space="absolute")
    assert done is True and reward == pytest.approx(1.0)
    assert info["success"] is True

    # Direction-only scroll follows the matching generated swipe transition.
    env._pages["home"]["transitions"].append({
        "action": "swipe",
        "swipe_direction": "up",
        "target_element": "feed",
        "target_page": "shop",
    })
    env.reset("home", "shop", task_description="scroll to shop")
    _obs, reward, done, info = env.step(ACT_SCROLL_UP, coord_space="absolute")
    assert done is False and reward == pytest.approx(0.0)
    assert info["navigated_to"] == "shop"

    # Coordinate swipes use the same direction resolver.  A free-screen
    # gesture must not become a no-op merely because its start point is
    # outside the small generated affordance bbox.
    env.reset("home", "shop", task_description="swipe to shop")
    _obs, reward, done, info = env.step(ACT_SWIPE, coord_space="absolute")
    assert done is False and reward == pytest.approx(0.0)
    assert info["navigated_to"] == "shop"

    assert env._gesture_direction(500, 900, 490, 100) == "up"
    assert env._gesture_direction(500, 100, 490, 900) == "down"
    assert env._gesture_direction(900, 500, 100, 490) == "left"
    assert env._gesture_direction(100, 500, 900, 490) == "right"
    # Equal deltas deterministically select the horizontal axis.
    assert env._gesture_direction(100, 100, 900, 900) == "right"

    # Schema-only no-op actions remain valid and do not accidentally succeed.
    env.reset("home", "shop", task_description="wait")
    _obs, reward, done, info = env.step(ACT_WAIT, coord_space="absolute")
    assert done is False and reward == pytest.approx(0.0)
    assert info["waited"] == pytest.approx(1.5)

    env.reset("home", "shop", task_description="answer")
    _obs, reward, done, info = env.step(ACT_ANSWER, coord_space="absolute")
    assert done is True and reward == pytest.approx(0.0)
    assert info["success"] is False


# ──────────────────────────────────────────────────────────────────────────────
# (A) appgen_projection: passthrough + validity flags.
# ──────────────────────────────────────────────────────────────────────────────

def test_projection_passthrough_and_valids():
    """appgen_projection (projection.py:51) returns the ORIGINAL action text
    unchanged (env.step parses it itself, src/environment.py:543) and valids[i]
    in {0,1}; well-formed mobile_use calls -> 1, malformed -> 0."""
    if not _HAVE_SRC_ENV:
        pytest.skip(_SRC_ENV_SKIP_REASON)
    actions = [ACT_TAP, ACT_TYPE, ACT_SWIPE, ACT_COMPLETE, ACT_BAD_EMPTY, ACT_BAD_PROSE]
    results, valids = appgen_projection(actions)

    # Passthrough: results == inputs verbatim (no rewrite/normalization).
    assert results == actions
    # Same length as input (mirror search_projection contract).
    assert len(valids) == len(actions)
    # tap / type / swipe / complete are well-formed -> 1; the 2 malformed -> 0.
    assert valids == [1, 1, 1, 1, 0, 0]


def test_projection_validity_matches_parse_action():
    """valids is exactly: parse_action(text)["type"] != "invalid"
    (projection.py:88, src/environment.py:272)."""
    if not _HAVE_SRC_ENV:
        pytest.skip(_SRC_ENV_SKIP_REASON)
    for act in (ACT_TAP, ACT_TYPE, ACT_SWIPE, ACT_COMPLETE):
        assert parse_action(act)["type"] != "invalid"
    for bad in (ACT_BAD_EMPTY, ACT_BAD_PROSE):
        assert parse_action(bad)["type"] == "invalid"

    _, valids = appgen_projection([ACT_TAP, ACT_BAD_PROSE])
    assert valids == [1, 0]


def test_projection_never_raises_on_bad_input():
    """Projection must never raise (base.py:82 has no try/except). Non-str /
    None inputs are coerced to invalid, not exceptions (projection.py:76/83)."""
    if not _HAVE_SRC_ENV:
        pytest.skip(_SRC_ENV_SKIP_REASON)
    results, valids = appgen_projection([None, 123, {"x": 1}])
    assert len(results) == 3 and len(valids) == 3
    assert valids == [0, 0, 0]


@pytest.mark.parametrize("coord_mode", ["normalized", "absolute"])
def test_dense_replay_coordinate_mode_matches_live_action_space(
    tmp_path: Path,
    monkeypatch,
    coord_mode: str,
):
    """A valid target+complete trajectory must remain a verified success when
    replayed in either model action space.

    This pins the paper-critical contract that was violated when B200 used
    ``COORD_SPACE=normalized`` while the dense scorer silently fell back to
    pixel coordinates.  The mode is passed explicitly; the ambient legacy
    ``COORD_MODE`` value must not affect the result.
    """
    _write_fixture_app(tmp_path)
    try:
        from src.swift_plugin import _resized_dims_qwen
        from src.swift_plugin_mobile import _replay_and_score_steps_mobile
    except Exception as exc:  # pragma: no cover - dependency-tier specific
        pytest.skip(f"mobile dense scorer unavailable: {type(exc).__name__}: {exc}")

    if coord_mode == "normalized":
        x = round(SHOP_CX / CANVAS_W * 1000)
        y = round(SHOP_CY / CANVAS_H * 1000)
    else:
        resized_w, resized_h = _resized_dims_qwen(CANVAS_W, CANVAS_H)
        x = round(SHOP_CX / CANVAS_W * resized_w)
        y = round(SHOP_CY / CANVAS_H * resized_h)

    monkeypatch.setenv("REWARD_SHAPING", "verified_progress")
    # Deliberately poison the legacy global fallback. Explicit coord_mode must
    # win, otherwise one of these two parameterizations will fail.
    monkeypatch.setenv("COORD_MODE", "pixel")
    reward, components = _replay_and_score_steps_mobile(
        str(tmp_path),
        "home",
        [
            {"role": "assistant", "content": _tap_at(x, y)},
            {"role": "assistant", "content": ACT_COMPLETE},
        ],
        _gt_home_to_shop(),
        return_components=True,
        coord_mode=coord_mode,
    )

    assert reward == pytest.approx(1.0)
    assert components["target_reach"] == pytest.approx(1.0)
    assert components["complete_correct"] == pytest.approx(1.0)
    assert components["wrong_complete"] == pytest.approx(0.0)

    state_reward, state_components = _replay_and_score_steps_mobile(
        str(tmp_path),
        "home",
        [
            {"role": "assistant", "content": _tap_at(x, y)},
            {"role": "assistant", "content": ACT_COMPLETE},
        ],
        _gt_home_to_shop(),
        return_components=True,
        coord_mode=coord_mode,
        terminal_complete_correct=False,
    )
    assert state_reward < 1.0
    assert state_components["target_reach"] == pytest.approx(1.0)
    assert state_components["complete_correct"] == pytest.approx(0.0)
    assert state_components["wrong_complete"] == pytest.approx(1.0)


def test_dense_replay_normalized_canary_fails_under_legacy_pixel_fallback(
    tmp_path: Path,
    monkeypatch,
):
    """Regression canary proving the old missing-mode configuration is caught."""
    _write_fixture_app(tmp_path)
    try:
        from src.swift_plugin_mobile import _replay_and_score_steps_mobile
    except Exception as exc:  # pragma: no cover - dependency-tier specific
        pytest.skip(f"mobile dense scorer unavailable: {type(exc).__name__}: {exc}")

    x = round(SHOP_CX / CANVAS_W * 1000)
    y = round(SHOP_CY / CANVAS_H * 1000)
    monkeypatch.setenv("REWARD_SHAPING", "verified_progress")
    monkeypatch.setenv("COORD_MODE", "pixel")
    reward, components = _replay_and_score_steps_mobile(
        str(tmp_path),
        "home",
        [
            {"role": "assistant", "content": _tap_at(x, y)},
            {"role": "assistant", "content": ACT_COMPLETE},
        ],
        _gt_home_to_shop(),
        return_components=True,
    )

    assert reward < 1.0
    assert components["complete_correct"] == pytest.approx(0.0)


def test_potential_gated_never_rewards_verified_wrong_complete(
    tmp_path: Path,
    monkeypatch,
):
    """A target-page/state-mismatch stop must not inherit page potential."""
    _write_fixture_app(tmp_path)
    try:
        from src.swift_plugin_mobile import _replay_and_score_steps_mobile
    except Exception as exc:  # pragma: no cover - dependency-tier specific
        pytest.skip(f"mobile dense scorer unavailable: {type(exc).__name__}: {exc}")

    monkeypatch.setenv("REWARD_SHAPING", "potential_gated")
    monkeypatch.setenv("POTENTIAL_ALPHA", "0.5")
    reward, components = _replay_and_score_steps_mobile(
        str(tmp_path),
        "home",
        [
            {"role": "assistant", "content": ACT_TAP},
            {"role": "assistant", "content": ACT_COMPLETE},
        ],
        _gt_home_to_shop(),
        return_components=True,
        coord_mode="pixel",
        # The live simulator knows target_state is unsatisfied even though the
        # lightweight replay has reached the target page.
        terminal_complete_correct=False,
    )

    assert components["target_reach"] == pytest.approx(1.0)
    assert components["wrong_complete"] == pytest.approx(1.0)
    assert reward == pytest.approx(0.0)


def test_potential_pbrs_is_dense_but_terminal_policy_invariant(
    tmp_path: Path,
    monkeypatch,
):
    """Prefix scores expose graph progress, while every failed terminal has
    the same shaping return because the absorbing-state potential is zero."""
    _write_fixture_app(tmp_path)
    try:
        from src.swift_plugin_mobile import _replay_and_score_steps_mobile
    except Exception as exc:  # pragma: no cover - dependency-tier specific
        pytest.skip(f"mobile dense scorer unavailable: {type(exc).__name__}: {exc}")

    monkeypatch.setenv("REWARD_SHAPING", "potential_pbrs")
    monkeypatch.setenv("POTENTIAL_ALPHA", "0.5")

    start_prefix = _replay_and_score_steps_mobile(
        str(tmp_path),
        "home",
        [],
        _gt_home_to_shop(),
        coord_mode="pixel",
    )
    reached_prefix = _replay_and_score_steps_mobile(
        str(tmp_path),
        "home",
        [{"role": "assistant", "content": ACT_TAP}],
        _gt_home_to_shop(),
        coord_mode="pixel",
    )
    failed_terminal = _replay_and_score_steps_mobile(
        str(tmp_path),
        "home",
        [{"role": "assistant", "content": ACT_TAP}],
        _gt_home_to_shop(),
        coord_mode="pixel",
        terminal_complete_correct=False,
    )
    failed_terminal_without_progress = _replay_and_score_steps_mobile(
        str(tmp_path),
        "home",
        [],
        _gt_home_to_shop(),
        coord_mode="pixel",
        terminal_complete_correct=False,
    )
    successful_terminal = _replay_and_score_steps_mobile(
        str(tmp_path),
        "home",
        [
            {"role": "assistant", "content": ACT_TAP},
            {"role": "assistant", "content": ACT_COMPLETE},
        ],
        _gt_home_to_shop(),
        coord_mode="pixel",
        terminal_complete_correct=True,
    )

    assert start_prefix == pytest.approx(0.0)
    assert reached_prefix > start_prefix
    assert failed_terminal == pytest.approx(1.0 / 3.0)
    assert failed_terminal_without_progress == pytest.approx(failed_terminal)
    assert successful_terminal == pytest.approx(1.0)


def test_completion_ordered_reward_has_strict_terminal_ordering(
    tmp_path: Path,
    monkeypatch,
):
    """success > bounded prefix > timeout > wrong stop, with telescoping-safe
    prefix credit and all legacy diagnostics retained."""
    _write_fixture_app(tmp_path)
    try:
        from src.swift_plugin_mobile import _replay_and_score_steps_mobile
    except Exception as exc:  # pragma: no cover - dependency-tier specific
        pytest.skip(f"mobile dense scorer unavailable: {type(exc).__name__}: {exc}")

    monkeypatch.setenv("REWARD_SHAPING", "completion_ordered")
    messages = [
        {"role": "assistant", "content": ACT_TAP},
        {"role": "assistant", "content": ACT_COMPLETE},
    ]

    success, success_components = _replay_and_score_steps_mobile(
        str(tmp_path),
        "home",
        messages,
        _gt_home_to_shop(),
        return_components=True,
        coord_mode="pixel",
        terminal_complete_correct=True,
    )
    wrong, wrong_components = _replay_and_score_steps_mobile(
        str(tmp_path),
        "home",
        messages,
        _gt_home_to_shop(),
        return_components=True,
        coord_mode="pixel",
        terminal_complete_correct=False,
    )
    timeout, timeout_components = _replay_and_score_steps_mobile(
        str(tmp_path),
        "home",
        [{"role": "assistant", "content": ACT_TAP}],
        _gt_home_to_shop(),
        return_components=True,
        coord_mode="pixel",
        terminal_complete_correct=False,
    )
    replay_timeout = _replay_and_score_steps_mobile(
        str(tmp_path),
        "home",
        [{"role": "assistant", "content": ACT_TAP}],
        _gt_home_to_shop(),
        coord_mode="pixel",
        trajectory_final=True,
    )
    prefix, _prefix_components = _replay_and_score_steps_mobile(
        str(tmp_path),
        "home",
        [{"role": "assistant", "content": ACT_TAP}],
        _gt_home_to_shop(),
        return_components=True,
        coord_mode="pixel",
        # None is the live delta-emission prefix sentinel (episode not done).
        terminal_complete_correct=None,
    )

    assert success == pytest.approx(1.0)
    assert 0.0 < prefix <= 0.1
    assert timeout == pytest.approx(0.0)
    assert replay_timeout == pytest.approx(0.0)
    assert wrong == pytest.approx(-0.2)
    assert success > prefix > timeout > wrong
    assert success_components["complete_correct"] == pytest.approx(1.0)
    assert wrong_components["wrong_complete"] == pytest.approx(1.0)
    assert timeout_components["wrong_complete"] == pytest.approx(0.0)

    existing_component_keys = {
        "process",
        "outcome",
        "progress",
        "imitation",
        "terminate",
        "complete",
        "app_entry",
        "target_reach",
        "complete_correct",
        "wrong_complete",
        "final_page_match",
        "target_reached_no_complete",
        "n_steps",
        "spa_eff",
        "progress_potential",
        "verified_progress",
    }
    assert existing_component_keys <= success_components.keys()


def test_completion_ordered_wrong_reward_override_stays_negative(
    tmp_path: Path,
    monkeypatch,
):
    _write_fixture_app(tmp_path)
    try:
        from src.swift_plugin_mobile import _replay_and_score_steps_mobile
    except Exception as exc:  # pragma: no cover - dependency-tier specific
        pytest.skip(f"mobile dense scorer unavailable: {type(exc).__name__}: {exc}")

    monkeypatch.setenv("REWARD_SHAPING", "completion_ordered")
    monkeypatch.setenv("COMPLETION_ORDERED_WRONG_REWARD", "-0.35")
    reward = _replay_and_score_steps_mobile(
        str(tmp_path),
        "home",
        [{"role": "assistant", "content": ACT_COMPLETE}],
        _gt_home_to_shop(),
        coord_mode="pixel",
        terminal_complete_correct=False,
    )
    assert reward == pytest.approx(-0.35)

    # A bad operator override cannot silently reward wrong termination.
    monkeypatch.setenv("COMPLETION_ORDERED_WRONG_REWARD", "0.35")
    reward = _replay_and_score_steps_mobile(
        str(tmp_path),
        "home",
        [{"role": "assistant", "content": ACT_COMPLETE}],
        _gt_home_to_shop(),
        coord_mode="pixel",
        terminal_complete_correct=False,
    )
    assert reward < 0.0


# ──────────────────────────────────────────────────────────────────────────────
# (B) build_text_obs byte-parity with the eval single-turn user text.
# ──────────────────────────────────────────────────────────────────────────────

def _eval_user_text(env: AppGenEnv, obs: dict) -> str:
    """The EXACT user text eval_appgen feeds the model: it reads
    ``instruction = obs["instruction"]`` (eval/eval_appgen.py:223) and passes it
    as the text content block verbatim (eval/eval_appgen.py:489). So the eval
    single-turn user text == obs["instruction"]."""
    return obs["instruction"]


def test_build_text_obs_byte_parity_initial():
    """Manager.build_text_obs([obs]) == "<image> " + eval user text, and starts
    with "<image> Goal:" (env_manager.py:182-197, src/environment.py:1013)."""
    if not _HAVE_SRC_ENV:
        pytest.skip(_SRC_ENV_SKIP_REASON)
    if not _HAVE_VERL_BASE:
        pytest.skip(_VERL_SKIP_REASON)

    with tempfile.TemporaryDirectory() as d:
        env, _ = _load_fixture_env(Path(d))
        obs = env.reset("home", "shop", task_description="Open the shop page")

        mgr = AppGenEnvironmentManager.__new__(AppGenEnvironmentManager)
        # Avoid the real-worker dependency while preserving the constructor's
        # transcript contract used by build_text_obs.
        mgr.transcript_format = "inline_history"
        text = AppGenEnvironmentManager.build_text_obs(mgr, [obs])[0]

        assert text == "<image> " + _eval_user_text(env, obs)
        assert text.startswith("<image> Goal:")
        # Initial obs has no history yet (src/environment.py:1012-1013).
        assert text == "<image> Goal: Open the shop page"


def test_build_text_obs_byte_parity_after_tap():
    """After one tap into btn_shop the inline History is 'step1: tap shop'
    (src/history_format.py + src/environment.py:600/1015-1018), and the manager
    text stays byte-identical to the eval user text."""
    if not _HAVE_SRC_ENV:
        pytest.skip(_SRC_ENV_SKIP_REASON)
    if not _HAVE_VERL_BASE:
        pytest.skip(_VERL_SKIP_REASON)

    with tempfile.TemporaryDirectory() as d:
        env, _ = _load_fixture_env(Path(d))
        env.reset("home", "shop", task_description="Open the shop page")
        # Worker convention: absolute pixels, no scaling (envs.py:124).
        obs, _r, _done, _info = env.step(ACT_TAP, coord_space="absolute")

        mgr = AppGenEnvironmentManager.__new__(AppGenEnvironmentManager)
        mgr.transcript_format = "inline_history"
        text = AppGenEnvironmentManager.build_text_obs(mgr, [obs])[0]

        # Exact SFT inline-history string.
        assert obs["instruction"] == "Goal: Open the shop page History: step1: tap shop"
        assert text == "<image> " + _eval_user_text(env, obs)
        assert text == "<image> Goal: Open the shop page History: step1: tap shop"


def test_state_fingerprint_is_canonical_history_free_and_state_sensitive(
    tmp_path: Path,
):
    """Same simulator state groups together; same page with different app/input
    state does not. The value is deterministic and JSON-serializable."""
    if not _HAVE_SRC_ENV:
        pytest.skip(_SRC_ENV_SKIP_REASON)

    env, _ = _load_fixture_env(tmp_path)
    env.reset("home", "shop", task_description="Open the shop page")
    env._state = {"z": {"enabled": True, "count": 2}, "a": "한글"}
    env._typed_text = {"input_b": "second", "input_a": "first"}
    env._focused_input = "input_a"
    env._nav_stack = ["phone_home", "app_drawer"]
    first = env._make_obs()

    # Reordered dict insertion and a different transcript must not change the
    # history-free fingerprint.
    env._state = {"a": "한글", "z": {"count": 2, "enabled": True}}
    env._typed_text = {"input_a": "first", "input_b": "second"}
    env._history.append({"turn": 1, "page": "home", "summary": "tap shop"})
    reordered_with_history = env._make_obs()
    assert reordered_with_history["instruction"] != first["instruction"]
    assert reordered_with_history["state_fingerprint"] == first["state_fingerprint"]
    json.dumps(reordered_with_history["state_fingerprint"])

    env._state["z"]["enabled"] = False
    changed_state = env._make_obs()["state_fingerprint"]
    assert changed_state != first["state_fingerprint"]

    env._state["z"]["enabled"] = True
    env._typed_text["input_a"] = "changed"
    changed_text = env._make_obs()["state_fingerprint"]
    assert changed_text != first["state_fingerprint"]

    env._typed_text["input_a"] = "first"
    env._focused_input = "input_b"
    changed_focus = env._make_obs()["state_fingerprint"]
    assert changed_focus != first["state_fingerprint"]

    env._focused_input = "input_a"
    env._nav_stack = ["phone_home", "different_parent"]
    changed_back_destination = env._make_obs()["state_fingerprint"]
    assert changed_back_destination != first["state_fingerprint"]


def test_manager_anchor_prefers_state_fingerprint_with_legacy_fallback():
    if not _HAVE_VERL_BASE:
        pytest.skip(_VERL_SKIP_REASON)
    mgr = AppGenEnvironmentManager.__new__(AppGenEnvironmentManager)
    anchors = AppGenEnvironmentManager._build_anchor(
        mgr,
        [
            {"page_id": "same", "state_fingerprint": "state-a"},
            {"page_id": "same", "state_fingerprint": "state-b"},
            {"page_id": "legacy"},
            None,
        ],
    )
    assert anchors == ["state-a", "state-b", "legacy", ""]


# ──────────────────────────────────────────────────────────────────────────────
# (C) worker reset/step: obs is a uint8 HWC ndarray; info has won + valid.
# ──────────────────────────────────────────────────────────────────────────────

def _make_worker(ui_path: Path, env_config=None):
    """Build a single-slot AppGenMultiProcessEnv via the factory (envs.py:303).
    env_config=None -> coord_space defaults to "absolute" (envs.py:124)."""
    return build_appgen_envs(
        seed=0,
        env_num=1,
        group_n=1,
        is_train=True,
        env_config=env_config,
    )


def _reset_kwargs(env_id: str, ui_path: Path) -> dict:
    """One env_kwargs SCHEMA row for the fixture task (ued_bridge.py:208-218)."""
    return {
        "env_id": env_id,
        "ui_structure_path": str(ui_path),
        "start_page": "home",
        "target_page": "shop",
        "target_state": {},
        "task_description": "Open the shop page",
        "mode": "replay",
        "score_only": False,
    }


def _dense_reset_kwargs(
    env_id: str,
    ui_path: Path,
    *,
    target_state: dict | None = None,
) -> dict:
    kwargs = _reset_kwargs(env_id, ui_path)
    kwargs["transitions"] = _gt_home_to_shop()
    if target_state is not None:
        kwargs["target_state"] = target_state
    return kwargs


def _dense_worker(ui_path: Path, emission: str | None = None):
    class _AttrConfig(dict):
        __getattr__ = dict.__getitem__

    # Pixel space avoids making these reward-emission tests depend on the
    # optional qwen_vl_utils smart-resize package. The live env and replay
    # scorer both accept this explicit raw-canvas convention.
    config = _AttrConfig(dense_reward=True, coord_space="pixel")
    if emission is not None:
        config["dense_reward_emission"] = emission
    return _make_worker(ui_path, env_config=config)


def _two_step_rewards(worker, kwargs: dict):
    worker.reset(kwargs=[kwargs])
    _obs, first_rewards, first_dones, first_infos = worker.step([ACT_TAP])
    _obs, final_rewards, final_dones, final_infos = worker.step([ACT_COMPLETE])
    assert first_dones == [False]
    assert final_dones == [True]
    return (
        [float(first_rewards[0]), float(final_rewards[0])],
        [first_infos[0], final_infos[0]],
    )


def test_dense_reward_terminal_emission_is_unchanged(tmp_path: Path, monkeypatch):
    """Omitted emission and explicit terminal preserve legacy [0, final]."""
    if not _HAVE_VERL_BASE:
        pytest.skip(_VERL_SKIP_REASON)
    ui_path = _write_fixture_app(tmp_path)
    monkeypatch.setenv("REWARD_SHAPING", "verified_progress")
    default_worker = _dense_worker(ui_path)
    terminal_worker = _dense_worker(ui_path, "terminal")
    try:
        default_rewards, default_infos = _two_step_rewards(
            default_worker, _dense_reset_kwargs("default", ui_path)
        )
        terminal_rewards, terminal_infos = _two_step_rewards(
            terminal_worker, _dense_reset_kwargs("terminal", ui_path)
        )
        assert default_worker.dense_reward_emission == "terminal"
        assert default_rewards == pytest.approx([0.0, 1.0])
        assert terminal_rewards == pytest.approx(default_rewards)
        assert terminal_infos[-1]["complete_correct"] == pytest.approx(
            default_infos[-1]["complete_correct"]
        )
    finally:
        default_worker.close()
        terminal_worker.close()


def test_dense_reward_delta_success_telescopes(tmp_path: Path, monkeypatch):
    """A successful two-step delta trajectory gets progress before terminal."""
    if not _HAVE_VERL_BASE:
        pytest.skip(_VERL_SKIP_REASON)
    ui_path = _write_fixture_app(tmp_path)
    monkeypatch.setenv("REWARD_SHAPING", "verified_progress")
    worker = _dense_worker(ui_path, "delta")
    try:
        rewards, infos = _two_step_rewards(
            worker, _dense_reset_kwargs("delta-success", ui_path)
        )
        assert rewards[0] > 0.0
        assert sum(rewards) == pytest.approx(1.0)
        assert infos[-1]["complete_correct"] == pytest.approx(1.0)
        assert infos[-1]["wrong_complete"] == pytest.approx(0.0)
    finally:
        worker.close()


def test_dense_reward_delta_incorrect_terminal_correction_telescopes(
    tmp_path: Path,
    monkeypatch,
):
    """Live target-state failure corrects prefix credit to the final score."""
    if not _HAVE_VERL_BASE:
        pytest.skip(_VERL_SKIP_REASON)
    ui_path = _write_fixture_app(tmp_path)
    monkeypatch.setenv("REWARD_SHAPING", "verified_progress")
    worker = _dense_worker(ui_path, "delta")
    kwargs = _dense_reset_kwargs(
        "delta-wrong",
        ui_path,
        target_state={"required_state": True},
    )
    try:
        rewards, infos = _two_step_rewards(worker, kwargs)
        final_score, final_components = worker._dense_score(
            worker._dense[0],
            return_components=True,
            terminal_complete_correct=False,
        )
        assert rewards[0] > 0.0
        assert rewards[1] < 0.0
        assert sum(rewards) == pytest.approx(final_score)
        assert final_components["complete_correct"] == pytest.approx(0.0)
        assert infos[-1]["target_reach"] == pytest.approx(1.0)
        assert infos[-1]["complete_correct"] == pytest.approx(0.0)
        assert infos[-1]["wrong_complete"] == pytest.approx(1.0)
        assert infos[-1]["outcome"] == pytest.approx(0.0)
    finally:
        worker.close()


def test_dense_reward_delta_reset_clears_previous_score(
    tmp_path: Path,
    monkeypatch,
):
    """A reused persistent slot starts every episode's delta from zero."""
    if not _HAVE_VERL_BASE:
        pytest.skip(_VERL_SKIP_REASON)
    ui_path = _write_fixture_app(tmp_path)
    monkeypatch.setenv("REWARD_SHAPING", "verified_progress")
    worker = _dense_worker(ui_path, "delta")
    kwargs = _dense_reset_kwargs("delta-reset", ui_path)
    try:
        worker.reset(kwargs=[kwargs])
        _obs, first_rewards, first_dones, _infos = worker.step([ACT_TAP])
        first_progress = float(first_rewards[0])
        assert first_dones == [False]
        assert first_progress > 0.0
        assert worker._dense_previous_score[0] == pytest.approx(first_progress)

        worker.reset(kwargs=[kwargs])
        assert worker._dense_previous_score[0] == pytest.approx(0.0)
        _obs, reset_rewards, reset_dones, _infos = worker.step([ACT_TAP])
        assert reset_dones == [False]
        assert float(reset_rewards[0]) == pytest.approx(first_progress)
    finally:
        worker.close()


def test_external_truncation_helper_cancels_episode_and_last_step_once():
    """The rollout-side correction reaches both GRPO reward views exactly once."""

    class _FakeManager:
        calls = 0

        def finalize_truncated(self, active_masks):
            self.calls += 1
            assert list(active_masks) == [True, False]
            return (
                [-0.10, -999.0],
                [True, True],
                [
                    {
                        "won": False,
                        "target_reach": 1.0,
                        "complete": 0.0,
                        "complete_correct": 0.0,
                        "target_reached_no_complete": 1.0,
                    },
                    {"won": False},
                ],
            )

    manager = _FakeManager()
    done = np.array([False, True], dtype=bool)
    episode_rewards = np.array([0.10, 1.0], dtype=np.float32)
    batches = [
        [{"rewards": 0.04}, {"rewards": 0.06, "complete_correct": 9.0}],
        [{"rewards": 1.0}],
    ]
    infos = [
        [{"won": False}, {"won": True, "complete_correct": 9.0}],
        [{"won": True}],
    ]

    done = apply_external_truncation(
        envs=manager,
        is_done=done,
        total_batch_list=batches,
        total_infos=infos,
        episode_rewards=episode_rewards,
    )

    assert done.tolist() == [True, True]
    assert float(episode_rewards[0]) == pytest.approx(0.0, abs=1e-7)
    assert batches[0][0]["rewards"] + batches[0][1]["rewards"] == pytest.approx(0.0)
    assert batches[0][-1]["rewards"] == pytest.approx(-0.04)
    assert batches[0][-1]["complete_correct"] == pytest.approx(0.0)
    assert batches[0][-1]["target_reached_no_complete"] == pytest.approx(1.0)
    assert infos[0][-1]["external_truncation"] is True
    # The already-done trajectory is untouched even if a buggy manager marks
    # its aligned return as finalized.
    assert float(episode_rewards[1]) == pytest.approx(1.0)
    assert batches[1][-1]["rewards"] == pytest.approx(1.0)

    # A second application sees no active slot and never calls the manager.
    apply_external_truncation(
        envs=manager,
        is_done=done,
        total_batch_list=batches,
        total_infos=infos,
        episode_rewards=episode_rewards,
    )
    assert manager.calls == 1


def test_delta_external_truncation_emits_timeout_correction_once(
    tmp_path: Path,
    monkeypatch,
):
    """An outer-loop cutoff cancels completion_ordered prefix credit to zero."""
    if not _HAVE_VERL_BASE:
        pytest.skip(_VERL_SKIP_REASON)
    ui_path = _write_fixture_app(tmp_path)
    monkeypatch.setenv("REWARD_SHAPING", "completion_ordered")
    worker = _dense_worker(ui_path, "delta")
    try:
        worker.reset(kwargs=[_dense_reset_kwargs("outer-cutoff", ui_path)])
        _obs, rewards, dones, _infos = worker.step([ACT_TAP])
        prefix = float(rewards[0])
        assert dones == [False]
        assert prefix > 0.0

        corrections, finalized, infos = worker.finalize_truncated([True])
        correction = float(corrections[0])
        assert finalized == [True]
        assert correction < 0.0
        assert prefix + correction == pytest.approx(0.0)
        assert worker._dense_previous_score[0] == pytest.approx(0.0)
        assert worker.envs[0]._done is True
        assert infos[0]["won"] is False
        assert infos[0]["external_truncation"] is True
        assert infos[0]["complete"] == pytest.approx(0.0)
        assert infos[0]["complete_correct"] == pytest.approx(0.0)
        assert infos[0]["target_reached_no_complete"] == pytest.approx(1.0)
        assert worker._term_n == 1
        assert worker._term_k == 0

        # Idempotence: even an erroneously repeated active mask cannot apply a
        # second terminal correction after the worker marked the env done.
        corrections2, finalized2, _infos2 = worker.finalize_truncated([True])
        assert corrections2 == pytest.approx([0.0])
        assert finalized2 == [False]
        assert worker._term_n == 1
        assert worker._term_k == 0
    finally:
        worker.close()


def test_patch_source_injects_external_truncation_before_success_eval():
    src = (_REPO_ROOT / "verl_integration" / "patch_verl_agent.py").read_text()
    compile(src, "patch_verl_agent.py", "exec")
    assert "AppGen-external-truncation-finalizer-v1" in src
    assert "from verl_integration.mobilegui.truncation import apply_external_truncation" in src
    assert src.index("AppGen-external-truncation-finalizer-v1") < src.index(
        'core_gigpo_py = gigpo_dir / "core_gigpo.py"'
    )

    # Evaluate the two patch constants from the real patch source (without
    # executing its install-time side effects), then apply them to the exact
    # live verl-agent anchor shape around vanilla_multi_turn_loop's exit.
    values = {}

    def _eval_patch_expr(node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return values[node.id]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return _eval_patch_expr(node.left) + _eval_patch_expr(node.right)
        raise AssertionError(f"unsupported patch expression: {ast.dump(node)}")

    for node in ast.parse(src).body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id in {"P3D_ANCHOR", "P3D_NEW"}:
            values[target.id] = _eval_patch_expr(node.value)

    live_fixture = (
        "            if is_done.all():\n"
        "                break\n"
        "        \n"
        "        success: Dict[str, np.ndarray] = envs.success_evaluator(\n"
        "                    total_infos=total_infos,\n"
        "                    total_batch_list=total_batch_list,\n"
        "                    episode_rewards=episode_rewards, \n"
        "                    episode_lengths=episode_lengths,\n"
        "                    )\n"
    )
    assert live_fixture.count(values["P3D_ANCHOR"]) == 1
    patched = live_fixture.replace(
        values["P3D_ANCHOR"], values["P3D_NEW"], 1
    )
    assert patched.count("AppGen-external-truncation-finalizer-v1") == 1
    assert patched.index("apply_external_truncation(") < patched.index(
        "envs.success_evaluator("
    )


def test_patch_row_fraction_metrics_exclude_both_padding_sources():
    """Fresh and persistent staged verl trees receive the same v2 mask."""
    src = (_REPO_ROOT / "verl_integration" / "patch_verl_agent.py").read_text()
    wanted = {
        "P2C_ANCHOR",
        "P2C_NEW",
        "P2C_OBSERVABILITY_BLOCK",
        "P2C_GROUP_GATED_BLOCK",
        "P2C_MODE_METRICS_NEW",
        "P2C_ROW_FRACTIONS_SCORE_V2_ANCHOR",
        "P2C_ROW_FRACTIONS_SCORE_V2_NEW",
        "P2C_ROW_FRACTIONS_MODE_V2_ANCHOR",
        "P2C_ROW_FRACTIONS_MODE_V2_NEW",
    }
    values = {}

    def _eval_patch_expr(node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return values[node.id]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return _eval_patch_expr(node.left) + _eval_patch_expr(node.right)
        raise AssertionError(f"unsupported patch expression: {ast.dump(node)}")

    for node in ast.parse(src).body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id in wanted:
            values[target.id] = _eval_patch_expr(node.value)

    for name in (
        "P2C_NEW",
        "P2C_MODE_METRICS_NEW",
        "P2C_ROW_FRACTIONS_SCORE_V2_NEW",
        "P2C_ROW_FRACTIONS_MODE_V2_NEW",
    ):
        assert "ued_pad" in values[name]
        assert "verl_adjust_pad" in values[name]

    # Simulate the exact upgrade path for a persistent tree that already has
    # the old new/replay sentinel, so the earlier P2c2c patch is skipped.
    staged = "\n".join(
        (
            values["P2C_ROW_FRACTIONS_SCORE_V2_ANCHOR"],
            values["P2C_ROW_FRACTIONS_MODE_V2_ANCHOR"],
            "metrics['ued/new_row_frac'] = 0.0",
        )
    )
    for kind in ("SCORE", "MODE"):
        anchor = values[f"P2C_ROW_FRACTIONS_{kind}_V2_ANCHOR"]
        replacement = values[f"P2C_ROW_FRACTIONS_{kind}_V2_NEW"]
        assert staged.count(anchor) == 1
        staged = staged.replace(anchor, replacement, 1)
    assert "P2c-row-fractions-adjust-pad-v2" in staged
    assert "P2c-mode-fractions-adjust-pad-v2" in staged
    assert "verl_adjust_pad" in staged

    # Mirror _apply's sentinel guard and prove a second image/staged-tree patch
    # run cannot duplicate either metrics block.
    patched_once = staged
    for kind, sentinel in (
        ("SCORE", "P2c-row-fractions-adjust-pad-v2"),
        ("MODE", "P2c-mode-fractions-adjust-pad-v2"),
    ):
        if sentinel in staged:
            continue
        staged = staged.replace(
            values[f"P2C_ROW_FRACTIONS_{kind}_V2_ANCHOR"],
            values[f"P2C_ROW_FRACTIONS_{kind}_V2_NEW"],
            1,
        )
    assert staged == patched_once
    assert staged.count("P2c-row-fractions-adjust-pad-v2") == 1
    assert staged.count("P2c-mode-fractions-adjust-pad-v2") == 1


def test_dense_reward_emission_rejects_invalid_mode(tmp_path: Path):
    if not _HAVE_VERL_BASE:
        pytest.skip(_VERL_SKIP_REASON)
    ui_path = _write_fixture_app(tmp_path)
    with pytest.raises(ValueError, match="dense_reward_emission"):
        _make_worker(
            ui_path,
            env_config={"dense_reward_emission": "not-a-mode"},
        )


def test_ued_bridge_from_config_overrides_warmup_levels(tmp_path: Path):
    """Performance arms may shorten scored-level warmup without parser drift."""
    if not _HAVE_UED:
        pytest.skip(_UED_SKIP_REASON)
    preload = tmp_path / "preload"
    preload.mkdir()
    config = SimpleNamespace(
        env=SimpleNamespace(
            env_name="appgen/MobileGUI",
            catalog=str(_REPO_ROOT / "config" / "app_catalog.yaml"),
            output_dir=str(tmp_path / "output"),
            preload_envs=str(preload),
            env_pool=None,
            warmup_levels=8,
            level_score_mode="episode",
            replay_buffer_size=100,
            async_pool_workers=0,
            async_pool_depth=0,
            upfront_score=False,
        )
    )
    bridge = UEDBridge.from_config(config)
    try:
        assert bridge._enabled is True
        assert bridge.teacher.config.warmup_levels == 8
        assert bridge.teacher.config.buffer_capacity == 100
        assert bridge.teacher.config.level_score_mode == "episode"
    finally:
        bridge.close()


def test_worker_reset_returns_make_obs_dict_and_won():
    """Worker.reset (envs.py:241) -> (obs_list, info_list); obs is the
    AppGenEnv._make_obs() DICT (image is a FILE PATH, instruction is the SFT
    inline-history string), info has 'won'/'env_id' (envs.py:201-208). Image
    materialization to a uint8 ndarray happens in the MANAGER (_build_image_obs),
    not the worker — the worker passes the _make_obs dict through verbatim so the
    manager can build text/image/anchor off it."""
    if not _HAVE_VERL_BASE:
        pytest.skip(_VERL_SKIP_REASON)

    with tempfile.TemporaryDirectory() as d:
        ui_path = _write_fixture_app(Path(d))
        worker = _make_worker(ui_path)
        try:
            obs_list, info_list = worker.reset(kwargs=[_reset_kwargs("e0", ui_path)])
            assert len(obs_list) == 1 and len(info_list) == 1

            obs = obs_list[0]
            assert isinstance(obs, dict), "worker obs must be the _make_obs dict"
            # image is a FILE PATH string (env._make_obs, environment.py:1020/1026);
            # the manager loads it to a uint8 ndarray.
            assert isinstance(obs.get("image"), str)
            # SFT inline-history "Goal: ..." string; initial obs has no history.
            assert obs.get("instruction") == "Goal: Open the shop page"
            assert "page_id" in obs

            info = info_list[0]
            assert "won" in info and info["won"] is False
            assert info.get("env_id") == "e0"
        finally:
            worker.close()


def test_worker_step_success_sets_won_and_valid_via_manager():
    """A tap into btn_shop then complete -> reward 1.0, done, info['won']=True
    (envs.py:228-234, src/environment.py:564-570). Driving through the manager
    also stamps info['is_action_valid'] (env_manager.py:170)."""
    if not (_HAVE_VERL_BASE and _HAVE_SRC_ENV):
        pytest.skip(_VERL_SKIP_REASON or _SRC_ENV_SKIP_REASON)

    with tempfile.TemporaryDirectory() as d:
        ui_path = _write_fixture_app(Path(d))
        worker = _make_worker(ui_path)
        try:
            mgr = AppGenEnvironmentManager(worker, appgen_projection, config=None)
            mgr.reset(kwargs=[_reset_kwargs("e0", ui_path)])

            # Step 1: tap shop -> navigates home->shop, no done yet.
            obs, rewards, dones, infos = mgr.step([ACT_TAP])
            assert isinstance(obs["image"], np.ndarray)
            assert isinstance(obs["image"][0], np.ndarray)
            assert obs["image"][0].dtype == np.uint8 and obs["image"][0].ndim == 3
            assert "is_action_valid" in infos[0]
            assert float(infos[0]["is_action_valid"]) == 1.0
            assert float(infos[0]["tool_calling"]) == 1.0
            assert "won" in infos[0]
            assert float(rewards[0]) == 0.0 and bool(dones[0]) is False

            # Step 2: complete on the target page -> success.
            obs, rewards, dones, infos = mgr.step([ACT_COMPLETE])
            assert bool(dones[0]) is True
            assert float(rewards[0]) == 1.0
            assert bool(infos[0]["won"]) is True
        finally:
            worker.close()


def test_worker_step_invalid_action_flagged():
    """A malformed action is forwarded verbatim (passthrough) but flagged
    is_action_valid=0 (projection.py:88 -> env_manager.py:170)."""
    if not (_HAVE_VERL_BASE and _HAVE_SRC_ENV):
        pytest.skip(_VERL_SKIP_REASON or _SRC_ENV_SKIP_REASON)

    with tempfile.TemporaryDirectory() as d:
        ui_path = _write_fixture_app(Path(d))
        worker = _make_worker(ui_path)
        try:
            mgr = AppGenEnvironmentManager(worker, appgen_projection, config=None)
            mgr.reset(kwargs=[_reset_kwargs("e0", ui_path)])
            _obs, _rewards, _dones, infos = mgr.step([ACT_BAD_PROSE])
            assert float(infos[0]["is_action_valid"]) == 0.0
            assert float(infos[0]["tool_calling"]) == 0.0
        finally:
            worker.close()


# ──────────────────────────────────────────────────────────────────────────────
# (D) env_kwargs -> reset injection: real DataProto.repeat groups N rows / level.
# ──────────────────────────────────────────────────────────────────────────────

def test_env_kwargs_repeat_groups_one_level_per_uid():
    """One dataset row == one env_kwargs level == one uid-group of rollout.n
    trajectories. We build a DataProto whose non_tensor_batch carries per-row
    env_id + env_kwargs, then call the REAL DataProto.repeat(repeat_times=N,
    interleave=True) (verl/protocol.py:720; np.repeat axis=0 :749). Each
    contiguous block of N rows must share one env_id (== one level)."""
    if not _HAVE_VERL_PROTOCOL:
        pytest.skip(_PROTOCOL_SKIP_REASON)

    N = 4  # rollout.n
    # 3 distinct levels (env_kwargs rows), as ray_trainer.py pops onto gen_batch
    # (ray_trainer.py:1062-1067); each becomes one uid-group after repeat.
    env_kwargs = [
        {"env_id": "lvlA", "ui_structure_path": "/x/A", "start_page": "home"},
        {"env_id": "lvlB", "ui_structure_path": "/x/B", "start_page": "home"},
        {"env_id": "lvlC", "ui_structure_path": "/x/C", "start_page": "home"},
    ]
    n_rows = len(env_kwargs)

    non_tensor = {
        "env_id": np.array([k["env_id"] for k in env_kwargs], dtype=object),
        "env_kwargs": np.array(env_kwargs, dtype=object),
    }
    proto = DataProto(batch=None, non_tensor_batch=non_tensor, meta_info={})
    assert len(proto) == n_rows

    repeated = proto.repeat(repeat_times=N, interleave=True)
    assert len(repeated) == n_rows * N

    rep_env_id = repeated.non_tensor_batch["env_id"]
    rep_kwargs = repeated.non_tensor_batch["env_kwargs"]

    # Each contiguous block of N rows shares ONE env_id (interleave=True ->
    # np.repeat: [A,A,A,A,B,B,B,B,C,C,C,C]). This is exactly how uid groups form
    # (rollout_loop.py:316-320 start a new uid every rollout.n rows).
    for level_idx, kw in enumerate(env_kwargs):
        block = rep_env_id[level_idx * N : (level_idx + 1) * N]
        assert set(block.tolist()) == {kw["env_id"]}, (
            f"block {level_idx} not a single level: {block.tolist()}"
        )
        # The full env_kwargs dict rides along, byte-identical, on every row of
        # the group (so env_id can be re-attached per-step, contract note in the
        # GOAL: rollout_loop.py:358).
        for row in rep_kwargs[level_idx * N : (level_idx + 1) * N]:
            assert row == kw

    # Distinct levels never share a uid block (3 distinct env_ids).
    assert len(set(rep_env_id.tolist())) == n_rows


# ──────────────────────────────────────────────────────────────────────────────
# (E) report regret: UEDBridge.report -> teacher score == latest learnability,
#     and a higher-regret level scores higher.
# ──────────────────────────────────────────────────────────────────────────────

def _make_teacher_with_levels(env_ids) -> UEDTeacher:
    """Teacher seeded with one level per env_id, all in category 'shopping'.
    register_env writes a LevelRecord with ui_path set so it is 'materialized'
    (src/ued_teacher.py:403/440)."""
    catalog = {"apps": [{"category_name": "Shopping"}]}
    teacher = UEDTeacher(catalog, UEDConfig())
    for eid in env_ids:
        teacher.register_env(
            env_id=eid,
            category="shopping",
            difficulty={"avg_elements_per_page": 5, "task_count": 3, "max_task_path": 4},
            ui_structure_path=f"/fake/{eid}/ui_structure.json",
        )
    return teacher


def _bridge_for(teacher: UEDTeacher) -> UEDBridge:
    """UEDBridge wrapping a pre-built teacher with NO async pool (no generation,
    no threads) — report() only touches teacher.buffer (ued_bridge.py:308-326)."""
    return UEDBridge(
        catalog={"apps": [{"category_name": "Shopping"}]},
        output_dir=tempfile.mkdtemp(),
        args=None,
        teacher=teacher,
        start_async_pool=False,
    )


def test_random_pool_rows_are_uniform_source_and_gradient_bearing(tmp_path: Path):
    """The sparse ablation bypasses PLR and samples immutable pool members.

    Two levels selected in one round must be distinct and neither may be
    score-only when plr_perp is explicitly disabled.
    """
    if not _HAVE_UED:
        pytest.skip(_UED_SKIP_REASON)
    ui_a = _write_fixture_app(tmp_path / "pool-a")
    ui_b = _write_fixture_app(tmp_path / "pool-b")
    catalog = {"apps": [{"category_name": "Shopping"}]}
    teacher = UEDTeacher(catalog, UEDConfig(seed=19, replay_prob=0.0))
    args = SimpleNamespace(
        all_tasks_per_level=False,
        levels_per_round=2,
        tasks_per_level=0,
        group_size=8,
        sft_goal_dataset_path="",
        sampling_strategy="random_pool",
        plr_perp=False,
        launcher="none",
    )
    bridge = UEDBridge(
        catalog=catalog,
        output_dir=tmp_path / "out",
        args=args,
        teacher=teacher,
        env_pool=[
            ("shopping", ui_a.parent, str(ui_a), -1, "easy"),
            ("shopping", ui_b.parent, str(ui_b), -1, "easy"),
        ],
        start_async_pool=False,
    )
    rows = bridge.propose_env_kwargs(2, round_idx=0)
    assert rows is not None
    assert len(rows) == 2
    assert all(row["score_only"] is False for row in rows)
    assert {row["ui_structure_path"] for row in rows} == {
        str(ui_a),
        str(ui_b),
    }


def _expected_pos_adv(group):
    """train_swift.py:1545 — positive-advantage regret of one uid group."""
    a_bar = sum(group) / len(group)
    return sum(max(0.0, a - a_bar) for a in group) / len(group)


class _FakeRewardMatrix:
    """Tiny tensor-like matrix for report_from_batch tests.

    UEDBridge intentionally avoids importing torch; it only needs the tensor
    protocol used below, so this keeps the test in the torch-free UED tier.
    """

    def __init__(self, rows):
        self.rows = [[float(v) for v in row] for row in rows]

    def __mul__(self, other):
        return _FakeRewardMatrix(
            [
                [a * b for a, b in zip(row, other_row)]
                for row, other_row in zip(self.rows, other.rows)
            ]
        )

    def sum(self, dim=-1):
        assert dim == -1
        return _FakeRewardVector([sum(row) for row in self.rows])


class _FakeRewardVector:
    def __init__(self, values):
        self.values = [float(v) for v in values]

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return list(self.values)


def test_report_from_batch_dedupes_step_rows_by_traj_uid():
    """report_from_batch must score one reward per trajectory, not per active
    step row. rollout_loop.gather_rollout_data copies each trajectory's
    episode_rewards onto every active step row, so without traj_uid dedupe a
    longer trajectory is over-weighted in PLR."""
    if not _HAVE_UED:
        pytest.skip(_UED_SKIP_REASON)
    teacher = _make_teacher_with_levels(["lvl"])
    bridge = _bridge_for(teacher)

    # One uid group, two trajectories:
    #   t1: reward 1.0 repeated across 10 active step rows
    #   t2: reward 0.0 on one active step row
    # Correct trajectory group = [1.0, 0.0], not ten 1s plus one 0.
    batch = SimpleNamespace(
        non_tensor_batch={
            "uid": np.array(["u"] * 11, dtype=object),
            "env_id": np.array(["lvl"] * 11, dtype=object),
            "traj_uid": np.array(["t1"] * 10 + ["t2"], dtype=object),
        },
        batch={
            "token_level_scores": _FakeRewardMatrix([[1.0]] * 10 + [[0.0]]),
            "response_mask": _FakeRewardMatrix([[1.0]] * 11),
        },
    )

    out = bridge.report_from_batch(batch)

    assert out["lvl"]["mean_reward"] == pytest.approx(0.5)
    assert out["lvl"]["learning_signal"] == pytest.approx(0.25)
    assert teacher.buffer["lvl"].score == pytest.approx(0.25)


def test_report_score_equals_pos_adv_first_visit():
    """First report on a level sets record.score == pos_adv exactly (EWMA seeds
    to the value on the first visit: src/ued_teacher.py:396-401)."""
    if not _HAVE_UED:
        pytest.skip(_UED_SKIP_REASON)
    teacher = _make_teacher_with_levels(["lvlA"])
    bridge = _bridge_for(teacher)

    # One uid group of rollout.n=4 advantages for level A.
    group = [2.0, -1.0, 0.0, -1.0]  # a_bar=0 -> pos_adv = 2/4 = 0.5
    uid_to_envid = {"uid0": "lvlA"}
    advantages = {"uid0": group}

    out = bridge.report(uid_to_envid, advantages)

    expected = _expected_pos_adv(group)
    assert out["lvlA"]["learning_signal"] == pytest.approx(expected)
    rec = teacher.buffer["lvlA"]
    # record.score = learnability; first visit == latest value.
    assert rec.score == pytest.approx(expected)
    assert rec.learnability == pytest.approx(expected)
    assert rec.n_visits == 1


def test_report_higher_regret_level_scores_higher():
    """Two levels reported in the same round: the one whose group has higher
    positive-advantage regret gets the higher PLR score (the core PLR ordering
    UEDBridge.report must preserve)."""
    if not _HAVE_UED:
        pytest.skip(_UED_SKIP_REASON)
    teacher = _make_teacher_with_levels(["lo", "hi"])
    bridge = _bridge_for(teacher)

    lo_group = [0.1, -0.1, 0.0, 0.0]   # small spread -> small pos_adv
    hi_group = [3.0, -3.0, 1.0, -1.0]  # large spread -> large pos_adv
    uid_to_envid = {"u_lo": "lo", "u_hi": "hi"}
    advantages = {"u_lo": lo_group, "u_hi": hi_group}

    bridge.report(uid_to_envid, advantages)

    score_lo = teacher.buffer["lo"].score
    score_hi = teacher.buffer["hi"].score
    assert score_lo == pytest.approx(_expected_pos_adv(lo_group))
    assert score_hi == pytest.approx(_expected_pos_adv(hi_group))
    assert score_hi > score_lo


def test_report_aggregates_multiple_uids_per_level():
    """A level owning several task uids averages their pos_adv into one
    learning_signal (ued_bridge.py:310-314 mirrors train_swift.py:1548-1550)."""
    if not _HAVE_UED:
        pytest.skip(_UED_SKIP_REASON)
    teacher = _make_teacher_with_levels(["lvl"])
    bridge = _bridge_for(teacher)

    g1 = [2.0, -2.0, 0.0, 0.0]  # pos_adv = 2/4 = 0.5
    g2 = [1.0, -1.0, 0.0, 0.0]  # pos_adv = 1/4 = 0.25
    uid_to_envid = {"u1": "lvl", "u2": "lvl"}
    advantages = {"u1": g1, "u2": g2}

    out = bridge.report(uid_to_envid, advantages)

    expected = (_expected_pos_adv(g1) + _expected_pos_adv(g2)) / 2.0
    assert out["lvl"]["learning_signal"] == pytest.approx(expected)
    assert out["lvl"]["n_groups"] == pytest.approx(2.0)
    assert teacher.buffer["lvl"].score == pytest.approx(expected)


def test_report_averages_tasks_and_ignores_padding():
    """All-task UED scores a level as the mean over real task scores, not over
    row multiplicity; inert ued_pad rows are ignored completely."""
    if not _HAVE_UED:
        pytest.skip(_UED_SKIP_REASON)
    teacher = _make_teacher_with_levels(["lvl"])
    bridge = _bridge_for(teacher)

    g_task_a_1 = [2.0, -2.0, 0.0, 0.0]  # pos_adv = 0.5
    g_task_a_2 = [4.0, -4.0, 0.0, 0.0]  # same task duplicate, pos_adv = 1.0
    g_task_b = [1.0, -1.0, 0.0, 0.0]    # pos_adv = 0.25
    g_pad = [100.0, -100.0, 0.0, 0.0]   # must not affect the score

    uid_to_envid = {
        "u_a1": "lvl",
        "u_a2": "lvl",
        "u_b": "lvl",
        "u_pad": "lvl",
    }
    advantages = {
        "u_a1": g_task_a_1,
        "u_a2": g_task_a_2,
        "u_b": g_task_b,
        "u_pad": g_pad,
    }
    uid_to_taskid = {
        "u_a1": "task_a",
        "u_a2": "task_a",
        "u_b": "task_b",
        "u_pad": "__ued_pad__",
    }
    uid_is_pad = {"u_pad": True}

    out = bridge.report(
        uid_to_envid,
        advantages,
        uid_to_taskid=uid_to_taskid,
        uid_is_pad=uid_is_pad,
    )

    task_a = (_expected_pos_adv(g_task_a_1) + _expected_pos_adv(g_task_a_2)) / 2
    task_b = _expected_pos_adv(g_task_b)
    expected = (task_a + task_b) / 2
    assert out["lvl"]["learning_signal"] == pytest.approx(expected)
    assert out["lvl"]["n_tasks"] == pytest.approx(2.0)
    assert out["lvl"]["n_groups"] == pytest.approx(3.0)
    assert teacher.buffer["lvl"].score == pytest.approx(expected)


def test_report_raw_replacement_on_second_visit():
    """On a level's SECOND report the score is raw replacement, not EWMA."""
    if not _HAVE_UED:
        pytest.skip(_UED_SKIP_REASON)
    teacher = _make_teacher_with_levels(["lvl"])
    bridge = _bridge_for(teacher)

    g1 = [2.0, -2.0, 0.0, 0.0]   # pos_adv = 0.5
    g2 = [4.0, -4.0, 0.0, 0.0]   # pos_adv = 1.0
    p1, p2 = _expected_pos_adv(g1), _expected_pos_adv(g2)

    bridge.report({"u": "lvl"}, {"u": g1})
    assert teacher.buffer["lvl"].score == pytest.approx(p1)

    bridge.report({"u": "lvl"}, {"u": g2})
    assert teacher.buffer["lvl"].score == pytest.approx(p2)
    assert teacher.buffer["lvl"].learnability == pytest.approx(p2)
    assert teacher.buffer["lvl"].n_visits == 2


def test_category_ucb_uses_mean_level_score_not_last_observation():
    """Category UCB exploit is the category buffer mean, not a sampled-stream EMA."""
    if not _HAVE_UED:
        pytest.skip(_UED_SKIP_REASON)

    catalog = {
        "apps": [
            {"category_name": "Shopping"},
            {"category_name": "Finance"},
        ]
    }
    teacher = UEDTeacher(catalog, UEDConfig(use_ucb=True, ucb_beta_category=0.0))
    for eid, category, score in [
        ("shop_low", "shopping", 0.0),
        ("shop_high", "shopping", 1.0),
        ("fin_mid", "finance", 0.4),
    ]:
        teacher.register_env(
            env_id=eid,
            category=category,
            difficulty={},
            ui_structure_path=f"/fake/{eid}/ui_structure.json",
        )
        rec = teacher.buffer[eid]
        rec.score = score
        rec.learnability = score
        rec.n_visits = 1

    assert teacher._category_score("shopping") == pytest.approx(0.5)
    assert teacher._category_score("finance") == pytest.approx(0.4)
    assert teacher._select_category_ucb() == "shopping"


def test_category_ucb_covers_distinct_categories_within_one_round(tmp_path):
    """Four batched UCB slots cover four categories before any repeat."""
    if not _HAVE_UED:
        pytest.skip(_UED_SKIP_REASON)

    catalog = {
        "apps": [
            {"category_name": "Shopping"},
            {"category_name": "Finance"},
            {"category_name": "Health & Fitness"},
            {"category_name": "Tools"},
        ]
    }
    teacher = UEDTeacher(
        catalog,
        UEDConfig(
            seed=23,
            use_ucb=True,
            ucb_beta_category=0.0,
            warmup_levels=0,
            replay_prob=1.0,
            adaptive_replay=False,
            edit_prob=0.0,
        ),
    )
    for idx, category in enumerate(
        ("shopping", "finance", "health_and_fitness", "tools")
    ):
        env_id = f"ucb_category_{idx}"
        teacher.register_env(
            env_id=env_id,
            category=category,
            difficulty={},
            ui_structure_path=f"/fake/{env_id}/ui_structure.json",
        )
        teacher.report_result(
            env_id,
            reward=0.25,
            category=category,
            learning_signal=0.1,
        )

    teacher.clear_pending_scores()
    proposals = [teacher.propose() for _ in range(4)]
    assert {proposal["category"] for proposal in proposals} == {
        "shopping",
        "finance",
        "health_and_fitness",
        "tools",
    }
    assert teacher.get_stats()["pending_categories"] == 4

    # The reservation is batch-local; the next trainer round may pick the
    # globally highest-priority category again.
    teacher.clear_pending_scores()
    assert teacher.get_stats()["pending_categories"] == 0
    assert teacher.propose()["category"] in {
        "shopping",
        "finance",
        "health_and_fitness",
        "tools",
    }

    # Checkpoints are round-boundary snapshots. Loading one on the same object
    # must discard any in-flight category/replay reservations from the caller.
    state_path = tmp_path / "teacher_state.json"
    teacher.save(state_path)
    assert teacher.get_stats()["pending_categories"] == 1
    assert teacher.get_stats()["pending_replay"] == 1
    teacher.load(state_path)
    assert teacher.get_stats()["pending_categories"] == 0
    assert teacher.get_stats()["pending_replay"] == 0


def test_frontier_adaptive_replay_uses_scored_learnability_not_capacity():
    if not _HAVE_UED:
        pytest.skip(_UED_SKIP_REASON)
    teacher = UEDTeacher(
        {"apps": [{"category_name": "Shopping"}]},
        UEDConfig(
            warmup_levels=0,
            adaptive_replay=True,
            adaptive_replay_strategy="frontier",
            replay_prob_min=0.5,
            replay_prob_max=0.9,
            buffer_capacity=500,
        ),
    )
    for idx, reward in enumerate((0.0, 0.5, 1.0)):
        env_id = f"frontier_{idx}"
        teacher.register_env(
            env_id=env_id,
            category="shopping",
            difficulty={},
            ui_structure_path=f"/fake/{env_id}/ui_structure.json",
        )
        teacher.report_result(
            env_id,
            reward=reward,
            category="shopping",
            learning_signal=0.1,
        )

    assert teacher._adaptive_replay_signal() == pytest.approx(1.0 / 3.0)
    assert teacher._current_replay_probability() == pytest.approx(
        0.5 + 0.4 / 3.0
    )
    stats = teacher.get_stats()
    assert stats["adaptive_replay_strategy"] == "frontier"
    assert stats["adaptive_replay_signal"] == pytest.approx(1.0 / 3.0, abs=1e-4)


def test_gradient_support_adaptive_replay_uses_actual_group_variance():
    if not _HAVE_UED:
        pytest.skip(_UED_SKIP_REASON)
    teacher = UEDTeacher(
        {"apps": [{"category_name": "Shopping"}]},
        UEDConfig(
            warmup_levels=0,
            adaptive_replay=True,
            adaptive_replay_strategy="gradient_support",
            replay_prob_min=0.5,
            replay_prob_max=0.7,
            gradient_support_eps=0.01,
        ),
    )
    # Identical mean rewards are deliberately uninformative. Only the two
    # levels with non-zero positive-advantage estimates support GRPO updates.
    for idx, learning_signal in enumerate((0.0, 0.0, 0.1, 0.2)):
        env_id = f"support_{idx}"
        teacher.register_env(
            env_id=env_id,
            category="shopping",
            difficulty={},
            ui_structure_path=f"/fake/{env_id}/ui_structure.json",
        )
        teacher.report_result(
            env_id,
            reward=0.2,
            category="shopping",
            learning_signal=learning_signal,
        )

    assert teacher._adaptive_replay_signal() == pytest.approx(0.5)
    assert teacher._current_replay_probability() == pytest.approx(0.6)
    stats = teacher.get_stats()
    assert stats["gradient_supported_levels"] == 2
    assert stats["gradient_support_eps"] == pytest.approx(0.01)


def test_episode_only_level_score_ignores_navigation_only_variance():
    """All-zero exact outcomes stay unsupported even when progress varies."""
    if not _HAVE_UED:
        pytest.skip(_UED_SKIP_REASON)
    teacher = UEDTeacher(
        {"apps": [{"category_name": "Shopping"}]},
        UEDConfig(
            warmup_levels=0,
            adaptive_replay=True,
            adaptive_replay_strategy="gradient_support",
            replay_prob_min=0.5,
            replay_prob_max=0.7,
            gradient_support_eps=0.01,
            level_score_mode="episode",
        ),
    )
    for env_id in ("all_zero_exact", "mixed_exact"):
        teacher.register_env(
            env_id=env_id,
            category="shopping",
            difficulty={},
            ui_structure_path=f"/fake/{env_id}/ui_structure.json",
        )
    bridge = _bridge_for(teacher)

    all_zero = [0.0] * 8
    out = bridge.report(
        {"zero_uid": "all_zero_exact"},
        {"zero_uid": all_zero},
        rewards_grouped_by_uid={"zero_uid": all_zero},
        component_scores_grouped_by_uid={
            "zero_uid": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
        },
    )
    zero_record = teacher.buffer["all_zero_exact"]
    assert out["all_zero_exact"]["learning_signal"] == pytest.approx(0.0)
    assert out["all_zero_exact"]["component_learning_signal"] > 0.01
    assert zero_record.score == pytest.approx(0.0)
    assert zero_record.component_learnability > 0.01
    assert teacher._adaptive_replay_signal() == pytest.approx(0.0)
    assert teacher._current_replay_probability() == pytest.approx(0.5)

    mixed_exact = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
    bridge.report(
        {"mixed_uid": "mixed_exact"},
        {"mixed_uid": mixed_exact},
        rewards_grouped_by_uid={"mixed_uid": mixed_exact},
        component_scores_grouped_by_uid={"mixed_uid": [0.0] * 8},
    )
    mixed_record = teacher.buffer["mixed_exact"]
    assert mixed_record.score == pytest.approx(mixed_record.learnability)
    assert mixed_record.score > 0.01
    stats = teacher.get_stats()
    assert stats["level_score_mode"] == "episode"
    assert stats["gradient_supported_levels"] == 1
    assert stats["adaptive_replay_signal"] == pytest.approx(0.5)
    assert stats["replay_prob"] == pytest.approx(0.6)


def test_level_score_mode_default_preserves_component_support():
    """The opt-in exact mode must not silently change historical runs."""
    if not _HAVE_UED:
        pytest.skip(_UED_SKIP_REASON)
    teacher = _make_teacher_with_levels(["legacy"])
    teacher.report_result(
        "legacy",
        reward=0.0,
        category="shopping",
        learning_signal=0.0,
        component_learning_signal=0.2,
    )
    assert teacher.config.level_score_mode == "max"
    assert teacher.buffer["legacy"].score == pytest.approx(0.2)


def test_level_score_mode_rejects_unknown_values():
    if not _HAVE_UED:
        pytest.skip(_UED_SKIP_REASON)
    with pytest.raises(ValueError, match="level_score_mode"):
        UEDTeacher(
            {"apps": [{"category_name": "Shopping"}]},
            UEDConfig(level_score_mode="unknown"),
        )


def test_launcher_maps_ued_level_score_mode_to_hydra():
    launcher = (
        _REPO_ROOT / "verl_integration" / "config" / "uedgpo_qwen25vl.sh"
    ).read_text(encoding="utf-8")
    assert launcher.count(
        '+env.level_score_mode="${UED_LEVEL_SCORE_MODE:-max}"'
    ) == 1


@pytest.mark.parametrize("use_ucb", [False, True])
def test_replay_levels_are_distinct_within_a_multi_level_round(use_ucb):
    if not _HAVE_UED:
        pytest.skip(_UED_SKIP_REASON)
    teacher = UEDTeacher(
        {"apps": [{"category_name": "Shopping"}]},
        UEDConfig(
            seed=37,
            warmup_levels=0,
            replay_prob=1.0,
            adaptive_replay=False,
            edit_prob=0.0,
            use_ucb=use_ucb,
        ),
    )
    for idx in range(2):
        env_id = f"distinct_replay_{idx}"
        teacher.register_env(
            env_id=env_id,
            category="shopping",
            difficulty={},
            ui_structure_path=f"/fake/{env_id}/ui_structure.json",
        )
        teacher.report_result(
            env_id,
            reward=0.25,
            category="shopping",
            learning_signal=0.1,
        )

    first, second = teacher.propose(), teacher.propose()
    assert first["mode"] == second["mode"] == "replay"
    assert first["env_id"] != second["env_id"]

    teacher.clear_pending_scores()
    assert teacher.propose()["mode"] == "replay"


@pytest.mark.parametrize("use_ucb", [False, True])
def test_unscored_preloads_are_score_only_before_any_replay(use_ucb):
    """A materialized preload is not replay-eligible until it has a report.

    Two proposals in the same batch must also reserve different preloads; the
    actor will score both with zero loss before either can be replayed.
    """
    if not _HAVE_UED:
        pytest.skip(_UED_SKIP_REASON)
    teacher = UEDTeacher(
        {"apps": [{"category_name": "Shopping"}]},
        UEDConfig(
            seed=17,
            warmup_levels=2,
            replay_prob=1.0,
            adaptive_replay=False,
            edit_prob=0.0,
            use_ucb=use_ucb,
        ),
    )
    for idx in range(3):
        teacher.register_env(
            env_id=f"seed_{idx}",
            category="shopping",
            difficulty={"max_task_path": 4},
            ui_structure_path=f"/fake/seed_{idx}/ui_structure.json",
        )

    first = teacher.propose()
    second = teacher.propose()
    assert first["mode"] == second["mode"] == "new"
    assert first["preloaded_score_only"] is True
    assert second["preloaded_score_only"] is True
    assert first["env_id"] != second["env_id"]
    assert teacher.buffer[first["env_id"]].n_visits == 0
    assert teacher.buffer[second["env_id"]].n_visits == 0

    for proposal, signal in ((first, 0.1), (second, 0.2)):
        teacher.report_result(
            proposal["env_id"],
            reward=0.25,
            category="shopping",
            learning_signal=signal,
        )

    replay = teacher.propose()
    assert replay["mode"] == "replay"
    assert teacher.buffer[replay["env_id"]].n_visits > 0
    stats = teacher.get_stats()
    assert stats["scored_materialised"] == 2
    assert stats["unscored_materialised"] == 1


@pytest.mark.parametrize("use_ucb", [False, True])
def test_new_path_uses_generated_pool_after_scored_warmup(use_ucb):
    """Remaining preload backlog must not starve the generated curriculum."""
    if not _HAVE_UED:
        pytest.skip(_UED_SKIP_REASON)
    teacher = UEDTeacher(
        {"apps": [{"category_name": "Shopping"}]},
        UEDConfig(
            seed=29,
            warmup_levels=2,
            replay_prob=0.0,
            adaptive_replay=False,
            edit_prob=0.0,
            use_ucb=use_ucb,
        ),
    )
    for idx in range(3):
        teacher.register_env(
            env_id=f"seed_pool_{idx}",
            category="shopping",
            difficulty={"max_task_path": 4},
            ui_structure_path=f"/fake/seed_pool_{idx}/ui_structure.json",
        )

    warmup = [teacher.propose(), teacher.propose()]
    for proposal in warmup:
        teacher.report_result(
            proposal["env_id"],
            reward=0.25,
            category="shopping",
            learning_signal=0.1,
        )

    generated = teacher.propose()
    assert generated["mode"] == "new"
    assert generated["ui_structure_path"] is None
    assert generated.get("preloaded_score_only") is not True
    assert generated["env_id"] not in teacher.buffer
    assert teacher.buffer["seed_pool_2"].n_visits == 0


@pytest.mark.parametrize("use_ucb", [False, True])
def test_replay_selector_excludes_unscored_materialized_levels(use_ucb):
    if not _HAVE_UED:
        pytest.skip(_UED_SKIP_REASON)
    teacher = UEDTeacher(
        {"apps": [{"category_name": "Shopping"}]},
        UEDConfig(
            seed=23,
            warmup_levels=0,
            replay_prob=1.0,
            adaptive_replay=False,
            edit_prob=0.0,
            use_ucb=use_ucb,
        ),
    )
    for env_id in ("scored", "unscored"):
        teacher.register_env(
            env_id=env_id,
            category="shopping",
            difficulty={"max_task_path": 4},
            ui_structure_path=f"/fake/{env_id}/ui_structure.json",
        )
    teacher.report_result(
        "scored",
        reward=0.25,
        category="shopping",
        learning_signal=0.1,
    )

    proposal = teacher.propose()
    assert proposal["mode"] == "replay"
    assert proposal["env_id"] == "scored"
    assert teacher.buffer["unscored"].n_visits == 0


def _make_seeded_teacher(seed: int) -> UEDTeacher:
    catalog = {
        "apps": [
            {"category_name": "Shopping"},
            {"category_name": "Finance"},
        ]
    }
    teacher = UEDTeacher(
        catalog,
        UEDConfig(
            seed=seed,
            warmup_levels=0,
            replay_prob=0.55,
            adaptive_replay=False,
            edit_prob=0.0,
        ),
    )
    for category in ("shopping", "finance"):
        for idx in range(2):
            teacher.register_env(
                env_id=f"{category}_{idx}",
                category=category,
                difficulty={
                    "avg_elements_per_page": 5,
                    "task_count": 3,
                    "max_task_path": 4,
                },
                ui_structure_path=f"/fake/{category}_{idx}/ui_structure.json",
            )
    return teacher


def test_teacher_curriculum_rng_is_seeded_and_global_rng_independent():
    if not _HAVE_UED:
        pytest.skip(_UED_SKIP_REASON)
    first = _make_seeded_teacher(73)
    second = _make_seeded_teacher(73)

    seq_first = [first.propose() for _ in range(20)]
    random.seed(999)
    _ = [random.random() for _ in range(100)]
    seq_second = [second.propose() for _ in range(20)]

    assert seq_first == seq_second


def test_teacher_save_load_restores_curriculum_rng_state(tmp_path):
    if not _HAVE_UED:
        pytest.skip(_UED_SKIP_REASON)
    original = _make_seeded_teacher(91)
    _ = [original.propose() for _ in range(7)]
    state_path = tmp_path / "teacher_state.json"
    original.save(state_path)
    expected = [original.propose() for _ in range(20)]

    resumed = _make_seeded_teacher(123456)
    resumed.load(state_path)
    actual = [resumed.propose() for _ in range(20)]

    assert actual == expected


def _four_bridge_tasks():
    return [
        {
            "task_id": f"task_{idx}",
            "start_page": "start",
            "target_page": f"target_{idx}",
            "target_state": {},
            "task_description": f"Reach target {idx}",
            "transitions": [{"from": "start", "to": f"target_{idx}"}],
        }
        for idx in range(4)
    ]


def _capped_bridge(
    teacher,
    *,
    levels_per_round=8,
    sft_goal_dataset_path="",
    all_tasks_per_level=True,
    tasks_per_level=2,
):
    return UEDBridge(
        {"apps": [{"category_name": "Shopping"}]},
        ".",
        SimpleNamespace(
            all_tasks_per_level=all_tasks_per_level,
            levels_per_round=levels_per_round,
            tasks_per_level=tasks_per_level,
            sft_goal_dataset_path=sft_goal_dataset_path,
        ),
        teacher=teacher,
        env_pool=[],
        start_async_pool=False,
    )


def test_tasks_per_level_rotation_save_load_is_reproducible(tmp_path):
    if not _HAVE_UED:
        pytest.skip(_UED_SKIP_REASON)
    catalog = {"apps": [{"category_name": "Shopping"}]}
    original = _capped_bridge(UEDTeacher(catalog, UEDConfig(seed=73)))
    tasks = _four_bridge_tasks()

    first = original._select_tasks_for_level("level_a", tasks)
    second = original._select_tasks_for_level("level_a", tasks)
    assert len(first) == len(second) == 2
    assert {task["task_id"] for task in first + second} == {
        task["task_id"] for task in tasks
    }

    state_path = tmp_path / "teacher_state.json"
    original.save(state_path)
    expected = original._select_tasks_for_level("level_a", tasks)

    resumed = _capped_bridge(UEDTeacher(catalog, UEDConfig(seed=999)))
    resumed.load(state_path)
    actual = resumed._select_tasks_for_level("level_a", tasks)
    assert [task["task_id"] for task in actual] == [
        task["task_id"] for task in expected
    ]


def test_legacy_single_task_rotation_does_not_consume_teacher_rng(tmp_path):
    if not _HAVE_UED:
        pytest.skip(_UED_SKIP_REASON)
    catalog = {"apps": [{"category_name": "Shopping"}]}
    original = _capped_bridge(
        UEDTeacher(catalog, UEDConfig(seed=79)),
        all_tasks_per_level=False,
        tasks_per_level=0,
    )
    tasks = _four_bridge_tasks()
    rng_before = original.teacher.rng.getstate()

    first_cycle = [
        original._select_tasks_for_level("level_a", tasks)[0]["task_id"]
        for _ in range(4)
    ]
    assert len(set(first_cycle)) == 4
    assert original.teacher.rng.getstate() == rng_before

    state_path = tmp_path / "teacher_state.json"
    original.save(state_path)
    expected = original._select_tasks_for_level("level_a", tasks)

    resumed = _capped_bridge(
        UEDTeacher(catalog, UEDConfig(seed=999)),
        all_tasks_per_level=False,
        tasks_per_level=0,
    )
    resumed.load(state_path)
    actual = resumed._select_tasks_for_level("level_a", tasks)
    assert [task["task_id"] for task in actual] == [
        task["task_id"] for task in expected
    ]


def test_preload_category_preflight_is_aggregate_and_atomic(tmp_path):
    if not _HAVE_UED:
        pytest.skip(_UED_SKIP_REASON)
    from src.catalog import CategoryPathResolutionError

    catalog = {
        "apps": [
            {"category_name": "Shopping"},
            {"category_name": "Food & Drink"},
            {"category_name": "Travel & Local"},
        ]
    }
    preload_root = tmp_path / "preload"
    ui = {
        "pages": {"start": {"elements": []}, "target": {"elements": []}},
        "tasks": [{"id": "task", "path": ["start", "target"]}],
    }
    for relative in (
        Path("shopping/g0/good"),
        Path("unknown/g0/orphan"),
        Path("food/travel/conflict"),
    ):
        env_dir = preload_root / relative
        env_dir.mkdir(parents=True)
        (env_dir / "ui_structure.json").write_text(json.dumps(ui))

    teacher = UEDTeacher(catalog, UEDConfig(seed=31))
    bridge = UEDBridge(
        catalog,
        tmp_path / "output",
        SimpleNamespace(
            preload_envs=str(preload_root),
            launcher="none",
            all_tasks_per_level=False,
            levels_per_round=0,
            tasks_per_level=0,
            sft_goal_dataset_path="",
        ),
        teacher=teacher,
        env_pool=[],
        start_async_pool=False,
    )

    with pytest.raises(CategoryPathResolutionError) as raised:
        bridge._preload_pool()
    message = str(raised.value)
    assert "UEDBridge preload environment scan: 2 path(s)" in message
    assert "orphan/ui_structure.json" in message
    assert "conflict/ui_structure.json" in message
    assert teacher.buffer == {}
    assert bridge._preload_ui_paths == set()


def test_tasks_per_level_warmup_yields_exact_8x2_rows(monkeypatch):
    if not _HAVE_UED:
        pytest.skip(_UED_SKIP_REASON)
    catalog = {"apps": [{"category_name": "Shopping"}]}
    teacher = UEDTeacher(catalog, UEDConfig(seed=37))
    for idx in range(8):
        teacher.register_env(
            env_id=f"warm_{idx}",
            category="shopping",
            difficulty={},
            ui_structure_path=f"/fake/warm_{idx}/ui_structure.json",
        )
    bridge = _capped_bridge(teacher)
    monkeypatch.setattr(bridge, "_load_tasks", lambda _path: _four_bridge_tasks())

    assert bridge._build_warmup_queue() == 16
    rows = bridge.propose_env_kwargs(16)
    counts = {
        env_id: sum(row["env_id"] == env_id for row in rows)
        for env_id in {row["env_id"] for row in rows}
    }
    assert len(rows) == 16
    assert not any(row["ued_pad"] for row in rows)
    assert len(counts) == 8
    assert set(counts.values()) == {2}


def test_tasks_per_level_normal_proposal_rotates_8x2(monkeypatch):
    if not _HAVE_UED:
        pytest.skip(_UED_SKIP_REASON)
    import verl_integration.ued_bridge as ued_bridge_module

    catalog = {"apps": [{"category_name": "Shopping"}]}
    teacher = UEDTeacher(
        catalog,
        UEDConfig(
            seed=41,
            warmup_levels=0,
            replay_prob=1.0,
            adaptive_replay=False,
            edit_prob=0.0,
        ),
    )
    for idx in range(8):
        env_id = f"replay_{idx}"
        teacher.register_env(
            env_id=env_id,
            category="shopping",
            difficulty={},
            ui_structure_path=f"/fake/{env_id}/ui_structure.json",
        )
        teacher.report_result(
            env_id, reward=0.25, category="shopping", learning_signal=0.1
        )

    def _materialize(proposals, _catalog, _output, source_teacher, _args, **_kwargs):
        proposal = proposals[0]
        record = source_teacher.buffer[proposal["env_id"]]
        return [(proposal["env_id"], str(Path(record.ui_path).parent))]

    monkeypatch.setattr(ued_bridge_module, "_gen", lambda: (None, _materialize))
    bridge = _capped_bridge(teacher)
    monkeypatch.setattr(bridge, "_load_tasks", lambda _path: _four_bridge_tasks())

    first = bridge.propose_env_kwargs(16)
    second = bridge.propose_env_kwargs(16)
    for rows in (first, second):
        assert len(rows) == 16
        assert not any(row["ued_pad"] for row in rows)
        assert len({row["env_id"] for row in rows}) == 8
    for env_id in {row["env_id"] for row in first}:
        task_ids = {
            row["task_id"]
            for row in first + second
            if row["env_id"] == env_id
        }
        assert task_ids == {f"task_{idx}" for idx in range(4)}


def test_all_task_mode_8_levels_fills_64_rows_with_inert_padding(monkeypatch):
    """The uncapped production-shaped all-task contract is batch-safe.

    Generated levels span 1--8 tasks, so cover the full representative range
    and the worst-case eight-level/eight-task fit. Every real task becomes one
    dataset row/GRPO uid group exactly once; only the fixed-width remainder is
    filled by inert ``ued_pad`` groups.
    """
    if not _HAVE_UED:
        pytest.skip(_UED_SKIP_REASON)
    import verl_integration.ued_bridge as ued_bridge_module

    train_data_size = 64
    group_size = 8
    catalog = {"apps": [{"category_name": "Shopping"}]}

    def _materialize(proposals, _catalog, _output, source_teacher, _args, **_kwargs):
        proposal = proposals[0]
        record = source_teacher.buffer[proposal["env_id"]]
        return [(proposal["env_id"], str(Path(record.ui_path).parent))]

    monkeypatch.setattr(ued_bridge_module, "_gen", lambda: (None, _materialize))

    def _run_case(task_count_values, *, prefix, seed):
        task_counts = {
            f"{prefix}_{idx}": task_count
            for idx, task_count in enumerate(task_count_values)
        }
        teacher = UEDTeacher(
            catalog,
            UEDConfig(
                seed=seed,
                warmup_levels=0,
                replay_prob=1.0,
                adaptive_replay=False,
                edit_prob=0.0,
            ),
        )
        for env_id, task_count in task_counts.items():
            teacher.register_env(
                env_id=env_id,
                category="shopping",
                difficulty={"task_count": task_count},
                ui_structure_path=f"/fake/{env_id}/ui_structure.json",
            )
            teacher.report_result(
                env_id,
                reward=0.25,
                category="shopping",
                learning_signal=0.1,
            )

        def _tasks_for(ui_path):
            env_id = Path(ui_path).parent.name
            return [
                {
                    "task_id": f"{env_id}_task_{task_idx}",
                    "start_page": "start",
                    "target_page": f"target_{task_idx}",
                    "target_state": {},
                    "task_description": f"Reach target {task_idx}",
                    "transitions": [
                        {"from": "start", "to": f"target_{task_idx}"}
                    ],
                }
                for task_idx in range(task_counts[env_id])
            ]

        bridge = UEDBridge(
            catalog,
            ".",
            SimpleNamespace(
                all_tasks_per_level=True,
                levels_per_round=8,
                tasks_per_level=0,
                sft_goal_dataset_path="",
            ),
            teacher=teacher,
            env_pool=[],
            start_async_pool=False,
        )
        monkeypatch.setattr(bridge, "_load_tasks", _tasks_for)

        rows = bridge.propose_env_kwargs(train_data_size)
        real_rows = [row for row in rows if not row["ued_pad"]]
        pad_rows = [row for row in rows if row["ued_pad"]]
        expected_real = sum(task_counts.values())

        assert len(rows) == train_data_size
        assert {row["env_id"] for row in real_rows} == set(task_counts)
        assert len(real_rows) == expected_real
        assert len(pad_rows) == train_data_size - expected_real

        real_keys = [(row["env_id"], row["task_id"]) for row in real_rows]
        assert len(real_keys) == len(set(real_keys))
        for env_id, task_count in task_counts.items():
            actual = [
                row["task_id"]
                for row in real_rows
                if row["env_id"] == env_id
            ]
            assert actual == [
                f"{env_id}_task_{task_idx}"
                for task_idx in range(task_count)
            ]

        assert all(row["env_id"] is None for row in pad_rows)
        assert all(row["task_id"] == "__ued_pad__" for row in pad_rows)
        assert all(row["score_only"] is True for row in pad_rows)
        assert all(row["ui_structure_path"] == "" for row in pad_rows)

        # verl assigns one uid per dataset-row position, then interleave-repeats
        # it ``rollout.n`` times. Identical pad payloads therefore remain
        # distinct fully formed groups; no real group is short or merged.
        repeated_group_ids = np.repeat(np.arange(train_data_size), group_size)
        assert len(repeated_group_ids) == train_data_size * group_size == 512
        assert len(np.unique(repeated_group_ids)) == train_data_size
        assert all(
            np.count_nonzero(repeated_group_ids == row_idx) == group_size
            for row_idx in range(train_data_size)
        )
        assert sum(
            not rows[idx]["ued_pad"] for idx in np.unique(repeated_group_ids)
        ) == expected_real
        assert sum(
            rows[idx]["ued_pad"] for idx in np.unique(repeated_group_ids)
        ) == train_data_size - expected_real
        return rows

    representative = _run_case(
        range(1, 9),
        prefix="representative",
        seed=113,
    )
    assert sum(not row["ued_pad"] for row in representative) == 36
    assert sum(row["ued_pad"] for row in representative) == 28

    worst_case = _run_case(
        [8] * 8,
        prefix="worst_case",
        seed=127,
    )
    assert len(worst_case) == 64
    assert all(not row["ued_pad"] for row in worst_case)


def test_sft_goal_override_is_preload_only(tmp_path):
    if not _HAVE_UED:
        pytest.skip(_UED_SKIP_REASON)
    preload_env = tmp_path / "preload" / "fixture_env"
    generated_env = tmp_path / "generated" / "fixture_env"
    preload_ui = _write_fixture_app(preload_env)
    generated_ui = _write_fixture_app(generated_env)
    sft_path = tmp_path / "sft.json"
    sft_path.write_text(
        json.dumps(
            [
                {
                    "env_dir": "/different/pvc/root/fixture_env",
                    "task_id": "t0",
                    "start_page": "home",
                    "target_page": "shop",
                    "step": 0,
                    "task": "Use the exact SFT wording",
                    "messages": [
                        {
                            "role": "user",
                            "content": "<image> Goal: Use the exact SFT wording",
                        }
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    catalog = {"apps": [{"category_name": "Shopping"}]}
    bridge = _capped_bridge(
        UEDTeacher(catalog, UEDConfig(seed=3)),
        sft_goal_dataset_path=str(sft_path),
    )
    bridge._preload_ui_paths.add(str(preload_ui.resolve()))

    preload_task = bridge._load_tasks(preload_ui)[0]
    generated_task = bridge._load_tasks(generated_ui)[0]
    assert preload_task["task_description"] == "Use the exact SFT wording"
    assert generated_task["task_description"] == "Open the shop page"


def test_drawer_launcher_injects_open_app_globally_without_invisible_tap():
    from src.swift_plugin_mobile import _inject_launcher_routes

    ui = {
        "app": {
            "application_id": "com.target",
            "root_page": "phone",
            "launcher": {
                "app_root_page": "inbox",
                "target_app_name": "VeloChat",
            },
        },
        "pages": {
            "phone": {
                "application_id": "com.target",
                "semantic_id": "phone_home",
                "transitions": [
                    {
                        "action": "tap",
                        "target_page": "ext_app_decoy",
                        "target_element_label": "Decoy Chat",
                        "icon_bbox": [1, 1, 20, 20],
                    },
                    {
                        "action": "swipe",
                        "target_page": "drawer",
                        "swipe_direction": "up",
                    },
                ],
            },
            "drawer": {
                "application_id": "com.target",
                "semantic_id": "app_drawer",
                "transitions": [
                    {
                        "action": "tap",
                        "target_page": "inbox",
                        "target_element": "target_icon",
                        "target_element_label": "VeloChat",
                        "action_coord": [100, 200],
                        "icon_bbox": [50, 150, 150, 250],
                    }
                ],
            },
            "inbox": {"application_id": "com.target", "transitions": []},
            "ext_app_decoy": {"application_id": "com.target", "transitions": []},
        },
    }
    _inject_launcher_routes(ui)
    phone = ui["pages"]["phone"]["transitions"]
    drawer = ui["pages"]["drawer"]["transitions"]
    phone_target = [t for t in phone if t.get("target_page") == "inbox"]
    assert [t["action"] for t in phone_target] == ["open_app"]
    assert phone_target[0]["target_element_label"] == "VeloChat"
    assert not any(t.get("action") == "tap" and t.get("target_page") == "inbox" for t in phone)
    assert any(t.get("action") == "tap" and t.get("target_page") == "ext_app_decoy" for t in phone)
    assert any(t.get("action") == "open_app" and t.get("target_page") == "inbox" for t in drawer)

    _inject_launcher_routes(ui)
    assert sum(t.get("action") == "open_app" and t.get("target_page") == "inbox" for t in phone) == 1
    assert sum(t.get("action") == "tap" and t.get("target_page") == "inbox" for t in phone) == 0
    assert sum(t.get("action") == "open_app" and t.get("target_page") == "inbox" for t in drawer) == 1
    assert sum(t.get("action") == "tap" and t.get("target_page") == "inbox" for t in drawer) == 1


def test_launcher_route_injection_is_noop_without_launcher_metadata():
    from copy import deepcopy
    from src.swift_plugin_mobile import _inject_launcher_routes

    ui = {
        "app": {"application_id": "com.legacy", "root_page": "home"},
        "pages": {"home": {"semantic_id": "phone_home", "transitions": []}},
    }
    before = deepcopy(ui)
    _inject_launcher_routes(ui)
    assert ui == before


def test_primary_app_entry_excludes_launcher_and_external_chrome():
    from src.swift_plugin_mobile import _has_entered_primary_app

    ui = {
        "app": {
            "application_id": "com.target",
            "root_page": "phone",
            "launcher": {"app_root_page": "inbox"},
        }
    }
    pages = {
        "phone": {"application_id": "com.target", "semantic_id": "phone_home"},
        "drawer": {"application_id": "com.target", "semantic_id": "app_drawer"},
        "external": {
            "application_id": "com.target",
            "semantic_id": "ext_app_maps",
            "ext_app_id": "maps",
        },
        "inbox": {"application_id": "com.target", "semantic_id": "inbox"},
        "detail": {"application_id": "com.target", "semantic_id": "detail"},
        "other": {"application_id": "com.other", "semantic_id": "detail"},
    }
    assert not _has_entered_primary_app(ui, pages, "phone")
    assert not _has_entered_primary_app(ui, pages, "drawer")
    assert not _has_entered_primary_app(ui, pages, "external")
    assert not _has_entered_primary_app(ui, pages, "other")
    assert _has_entered_primary_app(ui, pages, "inbox")
    assert _has_entered_primary_app(ui, pages, "detail")


def test_primary_app_entry_keeps_legacy_unwrapped_semantics():
    from src.swift_plugin_mobile import _has_entered_primary_app

    ui = {"app": {"application_id": "com.legacy", "root_page": "home"}}
    pages = {"home": {"application_id": "com.legacy"}}
    assert _has_entered_primary_app(ui, pages, "home")


if __name__ == "__main__":  # pragma: no cover
    sys.exit(pytest.main([__file__, "-v"]))
