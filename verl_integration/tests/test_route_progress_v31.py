"""Route-neutral progress contracts for the group-gated v31 arm."""

from __future__ import annotations

import __future__
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

from src import swift_plugin_mobile
from src.environment import AppGenEnv


class RouteProgressV31Tests(unittest.TestCase):
    def test_live_target_reach_requires_state_and_same_page_is_guarded(
        self,
    ) -> None:
        # Load the worker module with tiny dependency shims so this verifier
        # contract remains runnable even on the lightweight local test host.
        gym = types.ModuleType("gym")
        gym.Env = object
        omegaconf = types.ModuleType("omegaconf")
        class _UnionCompatibleMeta(type):
            def __or__(cls, _other):
                return cls

        class _DictConfig(metaclass=_UnionCompatibleMeta):
            pass

        omegaconf.DictConfig = _DictConfig
        module_path = (
            Path(__file__).resolve().parents[1] / "mobilegui" / "envs.py"
        )
        module = types.ModuleType("_appgen_v31_envs_contract")
        module.__file__ = str(module_path)
        with patch.dict(
            sys.modules,
            {"gym": gym, "omegaconf": omegaconf},
        ):
            code = compile(
                module_path.read_text(encoding="utf-8"),
                str(module_path),
                "exec",
                flags=__future__.annotations.compiler_flag,
            )
            exec(code, module.__dict__)

        env = AppGenEnv()
        env._ui = {"app": {"application_id": "target.app"}}
        env._pages = {
            "home": {"application_id": "target.app"},
        }
        env._current_page = "home"
        env._target_page = "home"
        env._target_state = {"roundup": True}
        env._state = {"roundup": False}
        env._appgen_task_start_page = "home"
        worker = module.AppGenMultiProcessEnv.__new__(
            module.AppGenMultiProcessEnv
        )

        before = worker._step_components(
            env,
            {"action": {"type": "tap"}, "success": False},
            dense_components={
                # The lightweight replay sees only page equality.  Live state
                # must overwrite these values.
                "target_reach": 1.0,
                "final_page_match": 1.0,
                "route_progress": 1.0,
            },
        )
        self.assertEqual(before["final_page_match"], 1.0)
        self.assertEqual(before["target_reach"], 0.0)
        self.assertEqual(before["stateful_same_page"], 1.0)

        env._state["roundup"] = True
        after = worker._step_components(
            env,
            {"action": {"type": "tap"}, "success": False},
        )
        self.assertEqual(after["target_reach"], 1.0)
        self.assertEqual(after["target_reached_no_complete"], 1.0)

    def test_shortest_graph_progress_is_independent_of_actor_reward_mode(self) -> None:
        ui = {
            "app": {"app_id": "target.app", "initial_state": {}},
            "pages": {
                "start": {
                    "application_id": "launcher",
                    "transitions": [
                        {"action": "tap", "target_page": "middle"}
                    ],
                },
                "middle": {
                    "application_id": "target.app",
                    "transitions": [
                        {"action": "tap", "target_page": "goal"}
                    ],
                },
                "goal": {
                    "application_id": "target.app",
                    "transitions": [],
                },
            },
        }
        messages = [{"role": "assistant", "content": "ignored-by-mock"}]
        demonstrated_transition = [
            {
                "from": "start",
                "to": "goal",
                "action": "tap",
            }
        ]

        with (
            patch.object(
                swift_plugin_mobile,
                "_ui_xapp",
                return_value=(ui, {}),
            ),
            patch.object(
                swift_plugin_mobile,
                "_parse_action",
                return_value={"action": "tap"},
            ),
            patch.object(
                swift_plugin_mobile,
                "_advance_page_mobile",
                return_value=("middle", ""),
            ),
            patch.dict(
                swift_plugin_mobile.os.environ,
                {"REWARD_SHAPING": "gated_spa", "SPA_ALPHA": "0.0"},
            ),
        ):
            reward, components = (
                swift_plugin_mobile._replay_and_score_steps_mobile(
                    "/unused",
                    "start",
                    messages,
                    demonstrated_transition,
                    return_components=True,
                )
            )

        # Sparse actor reward remains untouched for an incomplete trajectory.
        self.assertEqual(reward, 0.0)
        # Graph distance changed 2 -> 1 even though the demonstrated transition
        # was start -> goal, so this signal cannot be GT-path matching.
        self.assertEqual(components["route_progress"], 0.5)
        self.assertEqual(components["progress_potential"], 0.0)

    def test_unreachable_and_regressive_routes_never_receive_credit(self) -> None:
        pages = {
            "start": {
                "transitions": [{"target_page": "goal"}],
            },
            "far": {"transitions": []},
            "goal": {"transitions": []},
        }
        self.assertEqual(
            swift_plugin_mobile._page_graph_distance(
                pages, "start", "goal"
            ),
            1,
        )
        self.assertIsNone(
            swift_plugin_mobile._page_graph_distance(pages, "far", "goal")
        )


if __name__ == "__main__":
    unittest.main()
