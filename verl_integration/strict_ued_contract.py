"""Fail-closed checks for AppGen's strict PLR-perp curriculum contract.

The required ordering is:

1. a never-scored materialized level is proposed as ``new``;
2. the trainer reports its regret/reward but masks every actor-loss token;
3. only a level with ``n_visits > 0`` may later be proposed as ``replay``.

The optional data audit also enforces the corrected data roles: 50 SFT seed
levels in preload and 331 generated levels in the new-level pool.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from collections import Counter
from types import SimpleNamespace

from src.ued_teacher import UEDConfig, UEDTeacher
from src.catalog import load_catalog, list_categories, resolve_category_from_path


def check_dense_reward_coordinate_parity() -> None:
    """Both supported model action spaces must replay to the same success.

    The live environment consumes ``env.coord_space`` while the historical
    dense scorer read a separate ``COORD_MODE`` global.  This canary passes the
    mode explicitly and also proves that the old normalized-as-pixel fallback
    does *not* accidentally pass.
    """
    from PIL import Image

    from src.swift_plugin import _resized_dims_qwen
    from src.swift_plugin_mobile import _replay_and_score_steps_mobile

    width, height = 1080, 2400
    bbox = [100, 200, 500, 360]
    center_x = (bbox[0] + bbox[2]) // 2
    center_y = (bbox[1] + bbox[3]) // 2
    gt = [
        {
            "from": "home",
            "to": "shop",
            "action": "tap",
            "target_element": "btn_shop",
            "icon_bbox": bbox,
            "action_coord": [center_x, center_y],
            "target_page": "shop",
        }
    ]

    def tool_call(arguments: dict) -> str:
        return (
            '<tool_call>{"name":"mobile_use","arguments": '
            + json.dumps(arguments, separators=(",", ":"))
            + "}</tool_call>"
        )

    complete = tool_call({"action": "terminate", "status": "success"})
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "images").mkdir()
        Image.new("RGB", (width, height), (10, 20, 30)).save(
            root / "images" / "home.png"
        )
        Image.new("RGB", (width, height), (20, 30, 40)).save(
            root / "images" / "shop.png"
        )
        ui = {
            "app": {
                "name": "CoordParity",
                "application_id": "coord_parity",
                "device": {"width": width, "height": height},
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
                            "icon_bbox": bbox,
                            "action_coord": [center_x, center_y],
                            "target_page": "shop",
                        }
                    ],
                },
                "shop": {
                    "page_name": "Shop",
                    "image": "images/shop.png",
                    "transitions": [],
                },
            },
            "tasks": [],
        }
        (root / "ui_structure.json").write_text(
            json.dumps(ui), encoding="utf-8"
        )

        # Minimal developer machines may lack qwen_vl_utils; production images
        # must use the real package.  A same-size stub still exercises the
        # explicit absolute-mode routing instead of skipping the contract.
        qwen_stubbed = False
        try:
            import qwen_vl_utils  # noqa: F401
        except ImportError:
            sys.modules["qwen_vl_utils"] = SimpleNamespace(
                smart_resize=lambda h, w, **_kwargs: (h, w)
            )
            qwen_stubbed = True
        resized_w, resized_h = _resized_dims_qwen(width, height)
        coordinates = {
            "normalized": (
                round(center_x / width * 1000),
                round(center_y / height * 1000),
            ),
            "absolute": (
                round(center_x / width * resized_w),
                round(center_y / height * resized_h),
            ),
        }
        previous_shaping = os.environ.get("REWARD_SHAPING")
        previous_mode = os.environ.get("COORD_MODE")
        os.environ["REWARD_SHAPING"] = "verified_progress"
        os.environ["COORD_MODE"] = "pixel"
        try:
            for mode, (x, y) in coordinates.items():
                messages = [
                    {
                        "role": "assistant",
                        "content": tool_call(
                            {"action": "click", "coordinate": [x, y]}
                        ),
                    },
                    {"role": "assistant", "content": complete},
                ]
                reward, components = _replay_and_score_steps_mobile(
                    str(root),
                    "home",
                    messages,
                    gt,
                    return_components=True,
                    coord_mode=mode,
                )
                assert reward == 1.0, (mode, reward, components)
                assert components["target_reach"] == 1.0
                assert components["complete_correct"] == 1.0

                # A stateful task can finish on the target page without
                # satisfying target_state. The verified live result must
                # override the page-only replay inference and prevent a false
                # terminal reward of 1.0.
                state_reward, state_components = _replay_and_score_steps_mobile(
                    str(root),
                    "home",
                    messages,
                    gt,
                    return_components=True,
                    coord_mode=mode,
                    terminal_complete_correct=False,
                )
                assert state_reward < 1.0
                assert state_components["target_reach"] == 1.0
                assert state_components["complete_correct"] == 0.0
                assert state_components["wrong_complete"] == 1.0

            # Reproduce the old B200 bug: normalized coordinates interpreted
            # through the legacy pixel fallback fail to reach the target.
            x, y = coordinates["normalized"]
            bad_reward, bad_components = _replay_and_score_steps_mobile(
                str(root),
                "home",
                [
                    {
                        "role": "assistant",
                        "content": tool_call(
                            {"action": "click", "coordinate": [x, y]}
                        ),
                    },
                    {"role": "assistant", "content": complete},
                ],
                gt,
                return_components=True,
            )
            assert bad_reward < 1.0
            assert bad_components["complete_correct"] == 0.0
        finally:
            if previous_shaping is None:
                os.environ.pop("REWARD_SHAPING", None)
            else:
                os.environ["REWARD_SHAPING"] = previous_shaping
            if previous_mode is None:
                os.environ.pop("COORD_MODE", None)
            else:
                os.environ["COORD_MODE"] = previous_mode
            if qwen_stubbed:
                sys.modules.pop("qwen_vl_utils", None)


def check_teacher_score_then_replay() -> None:
    teacher = UEDTeacher(
        {"apps": [{"category_name": "Shopping"}]},
        UEDConfig(
            seed=17,
            warmup_levels=2,
            replay_prob=1.0,
            adaptive_replay=False,
            edit_prob=0.0,
            use_ucb=True,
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
    assert first.get("preloaded_score_only") is True
    assert second.get("preloaded_score_only") is True
    assert first["env_id"] != second["env_id"]
    assert teacher._select_instance_ucb("shopping") is None

    teacher.report_result(
        first["env_id"], 0.25, "shopping", learning_signal=0.1
    )
    teacher.report_result(
        second["env_id"], 0.25, "shopping", learning_signal=0.2
    )
    replay = teacher.propose()
    assert replay["mode"] == "replay"
    assert teacher.buffer[replay["env_id"]].n_visits > 0
    stats = teacher.get_stats()
    assert stats["scored_materialised"] == 2
    assert stats["unscored_materialised"] == 1


def check_frontier_adaptive_replay() -> None:
    """Frontier replay reacts to learnability, not nominal buffer capacity."""
    teacher = UEDTeacher(
        {"apps": [{"category_name": "Shopping"}]},
        UEDConfig(
            seed=31,
            warmup_levels=0,
            adaptive_replay=True,
            adaptive_replay_strategy="frontier",
            replay_prob_min=0.5,
            replay_prob_max=0.9,
        ),
    )
    for idx, reward in enumerate((0.0, 0.5, 1.0)):
        env_id = f"frontier_{idx}"
        teacher.register_env(
            env_id=env_id,
            category="shopping",
            difficulty={"max_task_path": 4},
            ui_structure_path=f"/fake/{env_id}/ui_structure.json",
        )
        teacher.report_result(
            env_id, reward, "shopping", learning_signal=0.1
        )
    # Mean frontier = (0 + 1 + 0) / 3, independent of capacity=500.
    assert abs(teacher._adaptive_replay_signal() - (1.0 / 3.0)) < 1e-9
    assert abs(teacher._current_replay_probability() - (0.5 + 0.4 / 3.0)) < 1e-9


def check_gradient_support_adaptive_replay() -> None:
    """Adaptive replay follows non-zero GRPO support, not equal reward means."""
    teacher = UEDTeacher(
        {"apps": [{"category_name": "Shopping"}]},
        UEDConfig(
            seed=41,
            warmup_levels=0,
            adaptive_replay=True,
            adaptive_replay_strategy="gradient_support",
            replay_prob_min=0.5,
            replay_prob_max=0.7,
            gradient_support_eps=0.01,
        ),
    )
    for idx, signal in enumerate((0.0, 0.0, 0.1, 0.2)):
        env_id = f"support_{idx}"
        teacher.register_env(
            env_id=env_id,
            category="shopping",
            difficulty={"max_task_path": 4},
            ui_structure_path=f"/fake/{env_id}/ui_structure.json",
        )
        teacher.report_result(
            env_id, 0.2, "shopping", learning_signal=signal
        )
    assert abs(teacher._adaptive_replay_signal() - 0.5) < 1e-9
    assert abs(teacher._current_replay_probability() - 0.6) < 1e-9
    assert teacher.get_stats()["gradient_supported_levels"] == 2
    assert abs(teacher.get_stats()["gradient_support_eps"] - 0.01) < 1e-12


def check_episode_only_level_score() -> None:
    """Dense navigation variance must not impersonate exact-outcome support."""
    from verl_integration.ued_bridge import UEDBridge

    catalog = {"apps": [{"category_name": "Shopping"}]}
    try:
        UEDTeacher(catalog, UEDConfig(level_score_mode="unknown"))
    except ValueError as exc:
        assert "level_score_mode" in str(exc)
    else:
        raise AssertionError("invalid level_score_mode did not fail closed")

    teacher = UEDTeacher(
        catalog,
        UEDConfig(
            seed=43,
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
            difficulty={"max_task_path": 4},
            ui_structure_path=f"/fake/{env_id}/ui_structure.json",
        )
    bridge = UEDBridge(
        catalog,
        ".",
        args=None,
        teacher=teacher,
        start_async_pool=False,
    )

    all_zero = [0.0] * 8
    navigation_varies = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    out = bridge.report(
        {"zero_uid": "all_zero_exact"},
        {"zero_uid": all_zero},
        rewards_grouped_by_uid={"zero_uid": all_zero},
        component_scores_grouped_by_uid={"zero_uid": navigation_varies},
    )
    zero_record = teacher.buffer["all_zero_exact"]
    assert out["all_zero_exact"]["learning_signal"] == 0.0
    assert out["all_zero_exact"]["component_learning_signal"] > 0.01
    assert zero_record.learnability == 0.0
    assert zero_record.component_learnability > 0.01
    assert zero_record.score == 0.0
    assert teacher._adaptive_replay_signal() == 0.0
    assert teacher._current_replay_probability() == 0.5

    mixed_exact = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
    bridge.report(
        {"mixed_uid": "mixed_exact"},
        {"mixed_uid": mixed_exact},
        rewards_grouped_by_uid={"mixed_uid": mixed_exact},
        component_scores_grouped_by_uid={"mixed_uid": [0.0] * 8},
    )
    mixed_record = teacher.buffer["mixed_exact"]
    assert mixed_record.learnability > 0.01
    assert mixed_record.score == mixed_record.learnability
    stats = teacher.get_stats()
    assert stats["level_score_mode"] == "episode"
    assert stats["gradient_supported_levels"] == 1
    assert abs(teacher._adaptive_replay_signal() - 0.5) < 1e-12
    assert abs(teacher._current_replay_probability() - 0.6) < 1e-12


def check_replay_without_replacement_within_round() -> None:
    teacher = UEDTeacher(
        {"apps": [{"category_name": "Shopping"}]},
        UEDConfig(
            seed=37,
            warmup_levels=0,
            replay_prob=1.0,
            adaptive_replay=False,
            edit_prob=0.0,
            use_ucb=True,
        ),
    )
    for idx in range(2):
        env_id = f"distinct_replay_{idx}"
        teacher.register_env(
            env_id=env_id,
            category="shopping",
            difficulty={"max_task_path": 4},
            ui_structure_path=f"/fake/{env_id}/ui_structure.json",
        )
        teacher.report_result(
            env_id, 0.25, "shopping", learning_signal=0.1
        )
    first = teacher.propose()
    second = teacher.propose()
    assert first["mode"] == second["mode"] == "replay"
    assert first["env_id"] != second["env_id"]
    teacher.clear_pending_scores()
    third = teacher.propose()
    assert third["mode"] == "replay"
    assert third["env_id"] in {first["env_id"], second["env_id"]}


def check_category_ucb_without_replacement_within_round() -> None:
    """A batched four-level UCB pull must cover four categories first."""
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
            seed=41,
            warmup_levels=0,
            replay_prob=1.0,
            adaptive_replay=False,
            edit_prob=0.0,
            use_ucb=True,
            ucb_beta_category=0.0,
        ),
    )
    expected = {"shopping", "finance", "health_and_fitness", "tools"}
    for idx, category in enumerate(sorted(expected)):
        env_id = f"category_distinct_{idx}"
        teacher.register_env(
            env_id=env_id,
            category=category,
            difficulty={"max_task_path": 4},
            ui_structure_path=f"/fake/{env_id}/ui_structure.json",
        )
        teacher.report_result(
            env_id, 0.25, category, learning_signal=0.1
        )

    teacher.clear_pending_scores()
    proposals = [teacher.propose() for _ in range(4)]
    assert {proposal["category"] for proposal in proposals} == expected
    assert teacher.get_stats()["pending_categories"] == 4
    teacher.clear_pending_scores()
    assert teacher.get_stats()["pending_categories"] == 0


def check_generated_new_path_after_warmup() -> None:
    """High replay must not starve the generated pool behind preload backlog."""
    teacher = UEDTeacher(
        {"apps": [{"category_name": "Shopping"}]},
        UEDConfig(
            seed=29,
            warmup_levels=2,
            replay_prob=0.0,
            adaptive_replay=False,
            edit_prob=0.0,
            use_ucb=True,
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
            proposal["env_id"], 0.25, "shopping", learning_signal=0.1
        )

    generated = teacher.propose()
    assert generated["mode"] == "new"
    assert generated["ui_structure_path"] is None
    assert generated.get("preloaded_score_only") is not True
    assert generated["env_id"] not in teacher.buffer
    assert teacher.buffer["seed_pool_2"].n_visits == 0


def check_upfront_bridge_uses_new_mode() -> None:
    """The optional eager-seeding path must obey the same strict mode contract."""
    from verl_integration.ued_bridge import UEDBridge

    catalog = {"apps": [{"category_name": "Shopping"}]}
    teacher = UEDTeacher(catalog, UEDConfig(seed=23))
    teacher.register_env(
        env_id="seed_upfront",
        category="shopping",
        difficulty={"max_task_path": 4},
        ui_structure_path="/fake/seed_upfront/ui_structure.json",
    )
    bridge = UEDBridge(
        catalog,
        ".",
        SimpleNamespace(all_tasks_per_level=True, levels_per_round=2),
        teacher=teacher,
        env_pool=[],
        start_async_pool=False,
    )
    bridge._load_tasks = lambda _path: [
        {
            "task_id": "task_0",
            "start_page": "start",
            "target_page": "target",
            "target_state": {},
            "task_description": "Reach target",
            "transitions": [{"from": "start", "to": "target"}],
        }
    ]
    assert bridge._build_warmup_queue() == 1
    row = bridge._warmup_groups[0][0]
    assert row["mode"] == "new"
    assert row["score_only"] is True
    assert teacher.buffer["seed_upfront"].n_visits == 0


def check_resume_filters_consumed_generated_pool() -> None:
    """A resumed without-replacement pool must not re-offer consumed UI paths."""
    from verl_integration.ued_bridge import UEDBridge

    catalog = {"apps": [{"category_name": "Shopping"}]}
    teacher = UEDTeacher(catalog, UEDConfig(seed=31))
    used = "/fake/generated_used/ui_structure.json"
    fresh = "/fake/generated_fresh/ui_structure.json"
    teacher.register_env(
        env_id="generated_used",
        category="shopping",
        difficulty={"max_task_path": 4},
        ui_structure_path=used,
    )
    teacher.report_result(
        "generated_used", 0.25, "shopping", learning_signal=0.1
    )
    bridge = UEDBridge(
        catalog,
        ".",
        SimpleNamespace(all_tasks_per_level=True, levels_per_round=2),
        teacher=teacher,
        env_pool=[
            ("shopping", "/fake/generated_used", used, 0, "easy"),
            ("shopping", "/fake/generated_fresh", fresh, 0, "easy"),
        ],
        start_async_pool=False,
    )
    with tempfile.TemporaryDirectory() as directory:
        state = Path(directory) / "teacher_state.json"
        teacher.save(state)
        bridge.load(state)
    assert len(bridge.env_pool) == 1
    assert bridge.env_pool[0][2] == fresh


def check_tasks_per_level_rotation_resume() -> None:
    """The 16-row diversified recipe is 8 levels x 2 rotating tasks."""
    from verl_integration.ued_bridge import UEDBridge

    catalog = {"apps": [{"category_name": "Shopping"}]}
    teacher = UEDTeacher(catalog, UEDConfig(seed=43))
    for idx in range(8):
        teacher.register_env(
            env_id=f"capped_{idx}",
            category="shopping",
            difficulty={},
            ui_structure_path=f"/fake/capped_{idx}/ui_structure.json",
        )
    args = SimpleNamespace(
        all_tasks_per_level=True,
        levels_per_round=8,
        tasks_per_level=2,
    )
    bridge = UEDBridge(
        catalog,
        ".",
        args,
        teacher=teacher,
        env_pool=[],
        start_async_pool=False,
    )
    tasks = [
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
    bridge._load_tasks = lambda _path: tasks
    assert bridge._build_warmup_queue() == 16
    rows = bridge.propose_env_kwargs(16)
    assert len(rows) == 16 and not any(row["ued_pad"] for row in rows)
    assert len({row["env_id"] for row in rows}) == 8
    assert all(
        sum(row["env_id"] == env_id for row in rows) == 2
        for env_id in {row["env_id"] for row in rows}
    )

    # Exercise the normal materialization path too, not only upfront warmup.
    import verl_integration.ued_bridge as bridge_module

    replay_teacher = UEDTeacher(
        catalog,
        UEDConfig(
            seed=47,
            warmup_levels=0,
            replay_prob=1.0,
            adaptive_replay=False,
            edit_prob=0.0,
        ),
    )
    for idx in range(8):
        env_id = f"replay_capped_{idx}"
        replay_teacher.register_env(
            env_id=env_id,
            category="shopping",
            difficulty={},
            ui_structure_path=f"/fake/{env_id}/ui_structure.json",
        )
        replay_teacher.report_result(
            env_id, 0.25, "shopping", learning_signal=0.1
        )
    replay_bridge = UEDBridge(
        catalog,
        ".",
        args,
        teacher=replay_teacher,
        env_pool=[],
        start_async_pool=False,
    )
    replay_bridge._load_tasks = lambda _path: tasks

    def materialize(proposals, _catalog, _output, source_teacher, _args, **_kwargs):
        proposal = proposals[0]
        record = source_teacher.buffer[proposal["env_id"]]
        return [(proposal["env_id"], str(Path(record.ui_path).parent))]

    original_gen = bridge_module._gen
    bridge_module._gen = lambda: (None, materialize)
    try:
        first_rows = replay_bridge.propose_env_kwargs(16)
        second_rows = replay_bridge.propose_env_kwargs(16)
    finally:
        bridge_module._gen = original_gen
    for proposed_rows in (first_rows, second_rows):
        assert len(proposed_rows) == 16
        assert not any(row["ued_pad"] for row in proposed_rows)
        assert len({row["env_id"] for row in proposed_rows}) == 8
    for env_id in {row["env_id"] for row in first_rows}:
        covered = {
            row["task_id"]
            for row in first_rows + second_rows
            if row["env_id"] == env_id
        }
        assert covered == {f"task_{idx}" for idx in range(4)}

    first = bridge._select_tasks_for_level("resume_level", tasks)
    with tempfile.TemporaryDirectory() as directory:
        state = Path(directory) / "teacher_state.json"
        bridge.save(state)
        expected = bridge._select_tasks_for_level("resume_level", tasks)
        resumed = UEDBridge(
            catalog,
            ".",
            args,
            teacher=UEDTeacher(catalog, UEDConfig(seed=999)),
            env_pool=[],
            start_async_pool=False,
        )
        resumed.load(state)
        actual = resumed._select_tasks_for_level("resume_level", tasks)
    assert [task["task_id"] for task in actual] == [
        task["task_id"] for task in expected
    ]
    assert {task["task_id"] for task in first + actual} == {
        task["task_id"] for task in tasks
    }

    # The legacy one-task branch must use the same isolated rotation stream,
    # not consume teacher.rng and perturb subsequent PLR proposals.
    single_args = SimpleNamespace(
        all_tasks_per_level=False,
        levels_per_round=4,
        tasks_per_level=0,
    )
    single_bridge = UEDBridge(
        catalog,
        ".",
        single_args,
        teacher=UEDTeacher(catalog, UEDConfig(seed=53)),
        env_pool=[],
        start_async_pool=False,
    )
    rng_before = single_bridge.teacher.rng.getstate()
    first_cycle = [
        single_bridge._select_tasks_for_level("single_level", tasks)[0]["task_id"]
        for _ in range(4)
    ]
    assert len(set(first_cycle)) == 4
    assert single_bridge.teacher.rng.getstate() == rng_before
    with tempfile.TemporaryDirectory() as directory:
        state = Path(directory) / "teacher_state.json"
        single_bridge.save(state)
        expected = single_bridge._select_tasks_for_level("single_level", tasks)
        resumed = UEDBridge(
            catalog,
            ".",
            single_args,
            teacher=UEDTeacher(catalog, UEDConfig(seed=999)),
            env_pool=[],
            start_async_pool=False,
        )
        resumed.load(state)
        actual = resumed._select_tasks_for_level("single_level", tasks)
    assert [task["task_id"] for task in actual] == [
        task["task_id"] for task in expected
    ]


def check_sft_goal_override_is_preload_only() -> None:
    """Preload tasks recover exact SFT goals without touching other roles."""
    from verl_integration.ued_bridge import UEDBridge

    catalog = {"apps": [{"category_name": "Shopping"}]}
    ui = {
        "pages": {
            "home": {
                "transitions": [
                    {"action": "tap", "target_page": "shop"}
                ]
            },
            "shop": {"transitions": []},
        },
        "tasks": [
            {
                "id": "t0",
                "name": "shop",
                "description": "Open the canonical shop page",
                "path": ["home", "shop"],
                "transitions": [],
            }
        ],
    }
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        preload_ui = root / "preload" / "fixture_env" / "ui_structure.json"
        generated_ui = root / "generated" / "fixture_env" / "ui_structure.json"
        preload_ui.parent.mkdir(parents=True)
        generated_ui.parent.mkdir(parents=True)
        preload_ui.write_text(json.dumps(ui), encoding="utf-8")
        generated_ui.write_text(json.dumps(ui), encoding="utf-8")
        sft_path = root / "sft.json"
        sft_path.write_text(
            json.dumps(
                [
                    {
                        "env_dir": "/pvc/elsewhere/fixture_env",
                        "task_id": "t0",
                        "start_page": "home",
                        "target_page": "shop",
                        "step": 0,
                        "task": "Use the exact SFT goal",
                        "messages": [
                            {
                                "role": "user",
                                "content": "<image> Goal: Use the exact SFT goal",
                            }
                        ],
                    }
                ]
            ),
            encoding="utf-8",
        )
        bridge = UEDBridge(
            catalog,
            ".",
            SimpleNamespace(
                all_tasks_per_level=True,
                levels_per_round=1,
                tasks_per_level=2,
                sft_goal_dataset_path=str(sft_path),
            ),
            teacher=UEDTeacher(catalog, UEDConfig(seed=5)),
            env_pool=[],
            start_async_pool=False,
        )
        bridge._preload_ui_paths.add(os.path.realpath(str(preload_ui)))
        assert bridge._load_tasks(preload_ui)[0]["task_description"] == (
            "Use the exact SFT goal"
        )
        assert bridge._load_tasks(generated_ui)[0]["task_description"] == (
            "Open the canonical shop page"
        )


def check_score_only_actor_mask() -> None:
    import torch

    from verl_integration.score_only_mask import apply_score_only_loss_mask

    class Batch:
        batch = {
            "advantages": torch.ones(2, 4),
            "attention_mask": torch.ones(2, 7, dtype=torch.long),
            "responses": torch.zeros(2, 4, dtype=torch.long),
            "response_mask": torch.tensor(
                [[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.long
            ),
        }

    batch = Batch()
    apply_score_only_loss_mask(batch, [False, True])
    assert batch.batch["advantages"][1].sum().item() == 0
    assert batch.batch["loss_mask"][1].sum().item() == 0
    assert batch.batch["loss_mask"][0].sum().item() > 0


def _load_envs(root: Path) -> list[tuple[Path, int, str]]:
    rows: list[tuple[Path, int, str]] = []
    for path in sorted(root.rglob("ui_structure.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        tasks = data.get("tasks") or []
        if not tasks:
            raise AssertionError(f"environment has no tasks: {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        rows.append((path, len(tasks), digest))
    return rows


def audit_curriculum_seed(manifest_path: Path, catalog_path: Path) -> None:
    """Verify the exact score-only seed against live task files and UED gates."""
    from verl_integration.ued_bridge import UEDBridge

    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    entries = manifest.get("environments", [])
    expected_count = int(manifest.get("expected_environment_count", -1))
    assert expected_count > 0, expected_count
    assert isinstance(entries, list) and len(entries) == expected_count

    catalog = load_catalog(catalog_path)
    bridge = UEDBridge(
        catalog,
        ".",
        args=None,
        start_async_pool=False,
    )
    category_counts: Counter[str] = Counter()
    band_task_rows: Counter[str] = Counter()
    seen_paths: set[str] = set()
    try:
        for entry in entries:
            path = Path(str(entry["path"]))
            real_path = os.path.realpath(str(path))
            assert real_path not in seen_paths, f"duplicate seed path: {path}"
            seen_paths.add(real_path)
            assert path.is_file(), f"missing curriculum seed: {path}"
            ui = json.loads(path.read_text(encoding="utf-8"))
            loaded_tasks = bridge._load_tasks(path)
            assert len(loaded_tasks) == len(ui.get("tasks", []) or []), (
                f"seed contains invalid/unreachable tasks: {path}"
            )

            category = resolve_category_from_path(catalog, path.parts)
            assert category == entry["category"], (
                path, category, entry["category"]
            )
            category_counts[category] += 1

            lengths = sorted(
                len(task.get("transitions", []) or [])
                for task in ui.get("tasks", []) or []
            )
            assert lengths == sorted(int(v) for v in entry["task_lengths"]), path
            band = str(entry["band"])
            for length in lengths:
                actual_band = "easy" if length <= 4 else "mid" if length <= 8 else "hard"
                assert actual_band == band, (path, length, band)
                band_task_rows[band] += 1
    finally:
        bridge.close()

    expected_rows = manifest["expected_task_rows"]
    assert dict(band_task_rows) == {
        band: int(expected_rows[band]) for band in ("easy", "mid", "hard")
    }
    assert sum(band_task_rows.values()) == int(expected_rows["total"])
    expected_categories = manifest.get("expected_categories")
    if expected_categories is None:
        # Backward-compatible full-catalog contract used by the original
        # 16-environment seed manifest.
        expected_categories = list_categories(catalog)
    assert isinstance(expected_categories, list) and expected_categories
    assert len(expected_categories) == len(set(expected_categories))
    assert set(category_counts) == set(expected_categories), category_counts
    digest = hashlib.sha256(manifest_bytes).hexdigest()
    print(
        "[strict-ued] CURRICULUM_SEED_OK "
        f"envs={len(entries)} task_rows={dict(band_task_rows)} "
        f"categories={dict(sorted(category_counts.items()))} "
        f"manifest_sha256={digest} unreachable=0"
    )


def audit_data(
    preload_root: Path,
    pool_roots: list[Path],
    *,
    catalog_path: Path,
    sft_manifest: Path | None,
    expected_preload_digest: str | None,
    expected_preload: int,
    expected_pool: int,
    train_rows: int,
    levels_per_round: int,
    tasks_per_level: int,
) -> None:
    catalog = load_catalog(catalog_path)
    preload = _load_envs(preload_root)
    pools = [_load_envs(root) for root in pool_roots]
    generated = [row for pool in pools for row in pool]
    assert len(preload) == expected_preload, (
        f"preload count {len(preload)} != {expected_preload}"
    )
    preload_digest_rows = [
        f"{path.parent.relative_to(preload_root)}|{digest}"
        for path, _, digest in preload
    ]
    preload_digest = hashlib.sha256(
        ";".join(sorted(preload_digest_rows)).encode("utf-8")
    ).hexdigest()
    if expected_preload_digest is not None:
        assert preload_digest == expected_preload_digest, (
            f"preload digest {preload_digest} != {expected_preload_digest}"
        )
    assert len(generated) == expected_pool, (
        f"generated pool count {len(generated)} != {expected_pool}"
    )
    generated_hashes = [row[2] for row in generated]
    assert len(set(generated_hashes)) == len(generated_hashes), (
        "generated pool roots contain duplicate ui_structure content"
    )
    preload_hashes = {row[2] for row in preload}
    assert not preload_hashes.intersection(generated_hashes), (
        "SFT preload content leaked into generated new-level pool"
    )

    category_counts: Counter[str] = Counter()
    alias_resolved = 0
    for root, rows in [(preload_root, preload), *zip(pool_roots, pools)]:
        for path, _task_count, _digest in rows:
            parts = path.parent.relative_to(root).parts
            category = resolve_category_from_path(catalog, parts)
            category_counts[category] += 1
            if category not in parts:
                alias_resolved += 1
    assert sum(category_counts.values()) == len(preload) + len(generated)
    if sft_manifest is not None:
        manifest_rows = json.loads(sft_manifest.read_text(encoding="utf-8"))
        manifest_envs = sorted(
            {Path(str(row["env_dir"])) for row in manifest_rows if row.get("env_dir")}
        )
        assert len(manifest_envs) == expected_preload, (
            f"SFT manifest env count {len(manifest_envs)} != {expected_preload}"
        )
        manifest_root = Path(os.path.commonpath([str(path) for path in manifest_envs]))
        # commonpath may itself be one environment if a malformed single-env
        # manifest slips through; the expected count assertion above prevents it.
        manifest_rel = {path.relative_to(manifest_root) for path in manifest_envs}
        preload_rel = {path.parent.relative_to(preload_root) for path, _, _ in preload}
        assert manifest_rel == preload_rel, (
            "preload relative environment set differs from SFT manifest"
        )
        for rel in sorted(manifest_rel):
            manifest_ui = manifest_root / rel / "ui_structure.json"
            preload_ui = preload_root / rel / "ui_structure.json"
            assert manifest_ui.is_file() and preload_ui.is_file()
            assert hashlib.sha256(manifest_ui.read_bytes()).digest() == hashlib.sha256(
                preload_ui.read_bytes()
            ).digest(), f"SFT/preload ui mismatch: {rel}"
    max_tasks = max((row[1] for row in generated), default=0)
    assert tasks_per_level >= 0, "tasks_per_level must be >= 0"
    effective_tasks = (
        min(max_tasks, tasks_per_level) if tasks_per_level > 0 else max_tasks
    )
    assert effective_tasks * levels_per_round <= train_rows, (
        f"all-task row budget unsafe: max_tasks={max_tasks}, "
        f"tasks_per_level={tasks_per_level}, effective_tasks={effective_tasks}, "
        f"levels={levels_per_round}, rows={train_rows}"
    )
    print(
        "[strict-ued] DATA_ROLE_OK "
        f"preload_sft={len(preload)} generated_pool={len(generated)} "
        f"max_tasks={max_tasks} tasks_per_level={tasks_per_level} "
        f"effective_tasks={effective_tasks} row_budget={train_rows} "
        f"preload_digest={preload_digest} "
        f"sft_manifest={'verified' if sft_manifest is not None else 'not_requested'} "
        f"canonical_categories={dict(sorted(category_counts.items()))} "
        f"alias_resolved={alias_resolved} orphan_categories=0"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preload-root", type=Path)
    parser.add_argument("--catalog", type=Path, default=Path("config/app_catalog.yaml"))
    parser.add_argument("--curriculum-seed-manifest", type=Path)
    parser.add_argument("--pool-root", action="append", type=Path, default=[])
    parser.add_argument("--sft-manifest", type=Path)
    parser.add_argument("--expected-preload-digest")
    parser.add_argument("--expected-preload", type=int, default=50)
    parser.add_argument("--expected-pool", type=int, default=331)
    parser.add_argument("--train-rows", type=int, default=16)
    parser.add_argument("--levels-per-round", type=int, default=2)
    parser.add_argument("--tasks-per-level", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    check_dense_reward_coordinate_parity()
    check_teacher_score_then_replay()
    check_frontier_adaptive_replay()
    check_gradient_support_adaptive_replay()
    check_episode_only_level_score()
    check_replay_without_replacement_within_round()
    check_category_ucb_without_replacement_within_round()
    check_generated_new_path_after_warmup()
    check_upfront_bridge_uses_new_mode()
    check_resume_filters_consumed_generated_pool()
    check_tasks_per_level_rotation_resume()
    check_sft_goal_override_is_preload_only()
    check_score_only_actor_mask()
    if args.curriculum_seed_manifest is not None:
        audit_curriculum_seed(args.curriculum_seed_manifest, args.catalog)
    print(
        "[strict-ued] SCORE_THEN_REPLAY_OK "
        "lazy_new=1 upfront_new=1 generated_new=1 resume_pool_dedup=1 "
        "new_grad=0 replay_grad=1 frontier_adaptive_replay=1 "
        "gradient_support_adaptive_replay=1 "
        "episode_only_level_score=1 "
        "replay_without_replacement=1 category_ucb_batch_distinct=1 "
        "tasks_per_level_8x2=1 task_rng_isolated=1 rotation_resume=1 "
        "sft_goal_preload_only=1"
    )
    print(
        "[strict-ued] DENSE_REWARD_COORD_PARITY_OK "
        "normalized=1 absolute=1 stateful_terminal_override=1 "
        "legacy_mismatch_canary=1"
    )
    if args.preload_root is not None:
        if not args.pool_root:
            raise SystemExit("--pool-root is required with --preload-root")
        audit_data(
            args.preload_root,
            args.pool_root,
            catalog_path=args.catalog,
            sft_manifest=args.sft_manifest,
            expected_preload_digest=args.expected_preload_digest,
            expected_preload=args.expected_preload,
            expected_pool=args.expected_pool,
            train_rows=args.train_rows,
            levels_per_round=args.levels_per_round,
            tasks_per_level=args.tasks_per_level,
        )


if __name__ == "__main__":
    main()
