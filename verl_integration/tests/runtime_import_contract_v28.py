#!/usr/bin/env python3
"""Import/signature contract for the mixed AppGen + veRL v28 runtime image."""

from __future__ import annotations

import inspect
from pathlib import Path

import train_swift
from src.mobile_transcript import (
    MULTI_TURN,
    normalize_transcript_format,
    strip_inline_history,
)
from src.sft_data_generator import _to_instruction
from src.simulator_audit import measured_difficulty_from_ui
from src.swift_plugin import _find_transition_by_coord
from src.swift_plugin_mobile import (
    _page_graph_distance,
    _replay_and_score_steps_mobile,
)
from verl_integration.mobilegui import env_manager, envs
from verl_integration.ued_bridge import UEDBridge


def _parameters(callable_object) -> set[str]:
    return set(inspect.signature(callable_object).parameters)


def main() -> None:
    assert callable(train_swift.AsyncEnvPool)
    assert callable(train_swift.materialize_proposals)
    assert callable(train_swift.register_launcher_app)
    assert envs is not None and env_manager is not None

    assert {"coord_mode", "terminal_complete_correct", "trajectory_final"} <= (
        _parameters(_replay_and_score_steps_mobile)
    )
    assert "coord_mode" in _parameters(_find_transition_by_coord)
    assert callable(_page_graph_distance)
    assert callable(_to_instruction)
    assert callable(measured_difficulty_from_ui)
    assert callable(normalize_transcript_format)
    assert callable(strip_inline_history)
    assert isinstance(MULTI_TURN, str)

    disabled = UEDBridge._disabled()
    assert disabled._enabled is False
    assert disabled._sft_goal_index == {}
    assert disabled._preload_ui_paths == set()
    assert disabled._heldout_rows_cache == []

    pipeline_source = Path("src/pipeline.py").read_text(encoding="utf-8")
    assert "def _with_root_open_app_transition(" in pipeline_source
    assert '"action": "open_app"' in pipeline_source
    assert "launcher_app_root_sem" in pipeline_source
    print("[v28-runtime-contract] IMPORT_SIGNATURE_AND_OPEN_APP_OK")


if __name__ == "__main__":
    main()
