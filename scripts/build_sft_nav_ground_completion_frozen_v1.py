#!/usr/bin/env python3
"""Build the paired AppGen frozen v1 SFT datasets from sealed v2r7 inputs.

The recipe keeps the canonical 2,768 navigation rows unchanged, converts the
already-selected low-dose G400 rows to direct action-only supervision, and
replays each navigation trajectory's verified final action/termination pair
once.  It never renders images or harvests new examples.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence


SOURCE_MANIFEST_SHA256 = (
    "efc7f7117575fbcc54d95d8a98756376ba2c7ea09346979225f1fd5ae37ce942"
)
CANONICAL_SHA256 = {
    "qwen25": "6d60ffaf0e4593fa64b5a89082229f27cc793e16a6121bf3ae616ef7eab7c878",
    "qwen3": "0f6817d5c522d629437389aeec02d4d4f1fa88e7b10dd9770ad9d9569557f8bf",
}
G400_SOURCE_SHA256 = {
    "qwen25": "8a0561405e4010a7ede5fa81fad04896cbbb2c3e9ec95b9d5352186e1ae54b76",
    "qwen3": "19511ed439f59e7a17a2b451d9aaeba41cc06b432d4ddbd8034e40e0f9624475",
}

NAV_ROWS = 2768
TASKS = 210
ENVS = 50
GROUNDING_ROWS = 400
GROUNDING_PER_ENV = 8
COMPLETION_ROWS = TASKS * 2
TOTAL_ROWS = NAV_ROWS + GROUNDING_ROWS + COMPLETION_ROWS
UNIQUE_SEMANTIC_ROWS = NAV_ROWS + GROUNDING_ROWS
GLOBAL_BATCH = 32
OPTIMIZER_UPDATES = math.ceil(TOTAL_ROWS / GLOBAL_BATCH)

GROUNDING_SOURCE = "appgen_direct_grounding_v2"
THINK_PREFIX = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)
TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_path(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _json_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return _sha256_bytes(payload.encode("utf-8"))


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _assistant_content(row: dict[str, Any]) -> str:
    messages = row.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("row has no messages")
    assistant = messages[-1]
    if assistant.get("role") != "assistant" or not isinstance(assistant.get("content"), str):
        raise ValueError("row does not end in an assistant message")
    return assistant["content"]


def _tool_arguments(row: dict[str, Any]) -> dict[str, Any]:
    content = _assistant_content(row)
    matches = TOOL_CALL.findall(content)
    if len(matches) != 1:
        raise ValueError(f"expected exactly one tool call, got {len(matches)}")
    payload = json.loads(matches[0])
    if payload.get("name") != "mobile_use" or not isinstance(payload.get("arguments"), dict):
        raise ValueError("unexpected mobile tool-call payload")
    return payload["arguments"]


def strip_grounding_think(row: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(row)
    before = _assistant_content(result)
    match = THINK_PREFIX.match(before)
    if match is None:
        raise ValueError("grounding target lacks an anchored think prefix")
    after = before[match.end():]
    if not after.startswith("<tool_call>") or "<think>" in after or "</think>" in after:
        raise ValueError("grounding target did not reduce to an action-only tool call")
    if before[match.end():] != after:
        raise AssertionError("tool-call suffix changed while stripping grounding think")
    result["messages"][-1]["content"] = after
    result["appgen_sft_v1_target_style"] = "action_only"
    return result


def _nav_semantic_id(row: dict[str, Any]) -> str:
    return "nav:" + _json_sha256([
        str(row.get("env_dir") or ""),
        str(row.get("task_id") or ""),
        int(row.get("step") or 0),
    ])


def semantic_id(row: dict[str, Any]) -> str:
    if row.get("source") == GROUNDING_SOURCE:
        value = str(row.get("sft_v2_semantic_id") or "")
        if not value:
            raise ValueError("grounding row lacks sft_v2_semantic_id")
        return value
    return _nav_semantic_id(row)


def semantic_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        semantic_id(row),
        str(row.get("appgen_sft_v1_replay_role") or "original"),
        str(row.get("action_type") or ""),
        str(row.get("current_page") or ""),
        str(row.get("target_label") or ""),
    )


def select_completion_pairs(nav_rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in nav_rows:
        key = (str(row.get("env_dir") or ""), str(row.get("task_id") or ""))
        if not all(key):
            raise ValueError(f"navigation row has incomplete task key: {key}")
        grouped[key].append(row)
    if len(grouped) != TASKS:
        raise ValueError(f"expected {TASKS} navigation tasks, got {len(grouped)}")

    selected: list[dict[str, Any]] = []
    penultimate_actions: Counter[str] = Counter()
    for key in sorted(grouped):
        rows = sorted(grouped[key], key=lambda row: int(row.get("step") or 0))
        if len(rows) < 2:
            raise ValueError(f"task {key} has fewer than two rows")
        steps = [int(row.get("step") or 0) for row in rows]
        if len(set(steps)) != len(steps):
            raise ValueError(f"task {key} contains duplicate step indices")
        penultimate, terminal = rows[-2], rows[-1]
        penultimate_args = _tool_arguments(penultimate)
        terminal_args = _tool_arguments(terminal)
        if penultimate_args.get("action") == "terminate":
            raise ValueError(f"task {key} has a terminal penultimate action")
        if terminal_args != {"action": "terminate", "status": "success"}:
            raise ValueError(f"task {key} does not end in verified success terminate")
        penultimate_actions[str(penultimate_args.get("action") or "")] += 1
        for role, original in (
            ("penultimate_action", penultimate),
            ("success_terminate", terminal),
        ):
            replay = copy.deepcopy(original)
            replay["appgen_sft_v1_original_idx"] = int(original["idx"])
            replay["appgen_sft_v1_replay_role"] = role
            selected.append(replay)
    if penultimate_actions != Counter({"click": 186, "system_button": 24}):
        raise ValueError(f"completion boundary action contract drifted: {penultimate_actions}")
    if len(selected) != COMPLETION_ROWS:
        raise AssertionError("completion replay count drifted")
    return selected


def _validate_images(rows: Iterable[dict[str, Any]]) -> None:
    missing: list[str] = []
    for row in rows:
        images = row.get("images")
        if not isinstance(images, list) or len(images) != 1:
            raise ValueError("every AppGen frozen row must contain exactly one image")
        path = Path(str(images[0]))
        if not path.is_file() and len(missing) < 5:
            missing.append(str(path))
    if missing:
        raise FileNotFoundError(f"AppGen frozen image paths are missing: {missing}")


def _validate_coordinate_pair(q25: dict[str, Any], q3: dict[str, Any]) -> None:
    a25 = _tool_arguments(q25)
    a3 = _tool_arguments(q3)
    if a25.get("action") != "click" or a3.get("action") != "click":
        raise ValueError("direct grounding must supervise click actions")
    c25, c3 = a25.get("coordinate"), a3.get("coordinate")
    size = q25.get("grounding_image_size")
    if not (
        isinstance(c25, list) and len(c25) == 2
        and isinstance(c3, list) and len(c3) == 2
        and isinstance(size, list) and len(size) == 2
    ):
        raise ValueError("grounding coordinate metadata is malformed")
    expected = [round(float(c25[0]) / float(size[0]) * 1000), round(float(c25[1]) / float(size[1]) * 1000)]
    if any(abs(float(actual) - float(target)) > 1 for actual, target in zip(c3, expected)):
        raise ValueError(f"Qwen2.5/Qwen3 coordinate parity failed: {c25}, {c3}, {size}")
    if not (0 <= float(c3[0]) <= 1000 and 0 <= float(c3[1]) <= 1000):
        raise ValueError(f"Qwen3 grounding coordinate is not normalized: {c3}")


def _build_family(
    family: str,
    nav_rows: list[dict[str, Any]],
    mixed_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if len(nav_rows) != NAV_ROWS or len(mixed_rows) != UNIQUE_SEMANTIC_ROWS:
        raise ValueError(f"{family}: input row count mismatch")
    nav_indices = [int(row.get("idx", -1)) for row in nav_rows]
    if len(set(nav_indices)) != NAV_ROWS or min(nav_indices) < 0:
        raise ValueError(f"{family}: canonical navigation idx contract drifted")
    grounding = [copy.deepcopy(row) for row in mixed_rows if row.get("source") == GROUNDING_SOURCE]
    if len(grounding) != GROUNDING_ROWS:
        raise ValueError(f"{family}: expected G400, got {len(grounding)}")
    grounding_by_env = Counter(str(row.get("env_dir") or "") for row in grounding)
    if set(grounding_by_env.values()) != {GROUNDING_PER_ENV}:
        raise ValueError(f"{family}: grounding quota is not exactly {GROUNDING_PER_ENV}/env")
    if len({str(row.get("env_dir") or "") for row in grounding}) != ENVS:
        raise ValueError(f"{family}: grounding examples do not cover {ENVS} environments")
    if len({semantic_id(row) for row in grounding}) != GROUNDING_ROWS:
        raise ValueError(f"{family}: grounding semantic IDs are not unique")
    grounding.sort(key=lambda row: int(row.get("idx", -1)))
    grounding = [strip_grounding_think(row) for row in grounding]

    replay = select_completion_pairs(nav_rows)
    output = [copy.deepcopy(row) for row in nav_rows]
    output.extend(grounding)
    output.extend(replay)
    if len(output) != TOTAL_ROWS:
        raise AssertionError(f"{family}: output row count drifted")
    for idx, row in enumerate(output):
        if idx < NAV_ROWS and row != nav_rows[idx]:
            raise AssertionError(f"{family}: canonical prefix changed at row {idx}")
        if idx >= UNIQUE_SEMANTIC_ROWS:
            row["idx"] = idx
    replay_indices = [int(row.get("idx", -1)) for row in output[UNIQUE_SEMANTIC_ROWS:]]
    if replay_indices != list(range(UNIQUE_SEMANTIC_ROWS, TOTAL_ROWS)):
        raise ValueError(f"{family}: completion replay idx contract drifted")

    for row in output[:NAV_ROWS]:
        content = _assistant_content(row)
        if not THINK_PREFIX.match(content):
            raise ValueError(f"{family}: navigation target lost think contract")
    for row in output[NAV_ROWS:UNIQUE_SEMANTIC_ROWS]:
        if not _assistant_content(row).startswith("<tool_call>"):
            raise ValueError(f"{family}: grounding target is not action-only")
    for row in output[UNIQUE_SEMANTIC_ROWS:]:
        if not THINK_PREFIX.match(_assistant_content(row)):
            raise ValueError(f"{family}: completion replay lost think contract")
        if row.get("source") == GROUNDING_SOURCE:
            raise ValueError(f"{family}: grounding row leaked into completion replay")
    if len({semantic_id(row) for row in output}) != UNIQUE_SEMANTIC_ROWS:
        raise ValueError(f"{family}: unique semantic row count mismatch")
    _validate_images(output)
    return output, {
        "semantic_multiset": sorted(semantic_key(row) for row in output),
        "grounding_ids": sorted(semantic_id(row) for row in grounding),
        "completion_keys": sorted(
            (semantic_id(row), str(row["appgen_sft_v1_replay_role"])) for row in replay
        ),
        "grounding_action_only_sha256": _json_sha256([
            _assistant_content(row) for row in grounding
        ]),
        "completion_replay_sha256": _json_sha256(replay),
    }


def build(source_manifest_path: Path, output_root: Path) -> dict[str, Any]:
    source_manifest_sha = _sha256_path(source_manifest_path)
    if source_manifest_sha != SOURCE_MANIFEST_SHA256:
        raise ValueError(f"sealed source manifest SHA mismatch: {source_manifest_sha}")
    source_manifest = _load_json(source_manifest_path)
    nav_spec = source_manifest["variants"]["nav"]
    g400_spec = source_manifest["variants"]["nav_ground_400"]
    if int(nav_spec["rows"]) != NAV_ROWS or int(g400_spec["rows"]) != UNIQUE_SEMANTIC_ROWS:
        raise ValueError("sealed source variant counts drifted")

    built: dict[str, list[dict[str, Any]]] = {}
    audits: dict[str, dict[str, Any]] = {}
    inputs: dict[str, dict[str, Any]] = {}
    for family in ("qwen25", "qwen3"):
        nav_path = Path(nav_spec[f"{family}_path"])
        mixed_path = Path(g400_spec[f"{family}_path"])
        nav_sha = _sha256_path(nav_path)
        mixed_sha = _sha256_path(mixed_path)
        if nav_sha != CANONICAL_SHA256[family] or nav_sha != nav_spec[f"{family}_sha256"]:
            raise ValueError(f"{family}: canonical navigation SHA mismatch")
        if mixed_sha != G400_SOURCE_SHA256[family] or mixed_sha != g400_spec[f"{family}_sha256"]:
            raise ValueError(f"{family}: G400 source SHA mismatch")
        built[family], audits[family] = _build_family(
            family, _load_json(nav_path), _load_json(mixed_path)
        )
        inputs[family] = {
            "nav_path": str(nav_path),
            "nav_sha256": nav_sha,
            "grounding_source_path": str(mixed_path),
            "grounding_source_sha256": mixed_sha,
        }

    if audits["qwen25"]["semantic_multiset"] != audits["qwen3"]["semantic_multiset"]:
        raise ValueError("Qwen2.5/Qwen3 AppGen frozen semantic multisets differ")
    if audits["qwen25"]["grounding_ids"] != audits["qwen3"]["grounding_ids"]:
        raise ValueError("Qwen2.5/Qwen3 grounding IDs differ")
    if audits["qwen25"]["completion_keys"] != audits["qwen3"]["completion_keys"]:
        raise ValueError("Qwen2.5/Qwen3 completion replay keys differ")

    q25_grounding = {
        semantic_id(row): row for row in built["qwen25"] if row.get("source") == GROUNDING_SOURCE
    }
    q3_grounding = {
        semantic_id(row): row for row in built["qwen3"] if row.get("source") == GROUNDING_SOURCE
    }
    for key in sorted(q25_grounding):
        _validate_coordinate_pair(q25_grounding[key], q3_grounding[key])

    output_root.mkdir(parents=True, exist_ok=True)
    output_paths = {
        "qwen25": output_root / "qwen25_nav_ground_completion_frozen_v1.json",
        "qwen3": output_root / "qwen3_nav_ground_completion_frozen_v1.json",
    }
    for family, path in output_paths.items():
        _atomic_json(path, built[family])

    semantic_sha = _json_sha256(audits["qwen25"]["semantic_multiset"])
    family_payload: dict[str, dict[str, Any]] = {}
    for family, path in output_paths.items():
        family_payload[family] = {
            "path": str(path),
            "sha256": _sha256_path(path),
            "rows": TOTAL_ROWS,
            "unique_semantic_rows": UNIQUE_SEMANTIC_ROWS,
            "nav_sha256": inputs[family]["nav_sha256"],
            "grounding_source_sha256": inputs[family]["grounding_source_sha256"],
            "grounding_action_only_sha256": audits[family]["grounding_action_only_sha256"],
            "completion_replay_sha256": audits[family]["completion_replay_sha256"],
            "semantic_multiset_sha256": semantic_sha,
        }
    manifest = {
        "schema_version": "appgen-sft-nav-ground-completion-frozen-v1",
        "source": {
            "manifest_path": str(source_manifest_path),
            "manifest_sha256": source_manifest_sha,
            "inputs": inputs,
        },
        "recipe": {
            "name": "navigation-grounding-completion-frozen-v1",
            "grounding_target_style": "action_only_tool_call",
            "completion_replay": "one_extra_final_action_and_success_terminate_per_task",
            "recovery_rows": 0,
            "back_target_rows": 0,
            "learning_rate": "5e-7",
            "epochs": 1,
            "global_batch": GLOBAL_BATCH,
            "optimizer_updates": OPTIMIZER_UPDATES,
            "freeze_vit": True,
            "freeze_aligner": True,
            "freeze_llm": False,
        },
        "counts": {
            "nav_rows": NAV_ROWS,
            "grounding_rows": GROUNDING_ROWS,
            "completion_replay_rows": COMPLETION_ROWS,
            "penultimate_replay_rows": TASKS,
            "terminate_replay_rows": TASKS,
            "rows": TOTAL_ROWS,
            "unique_semantic_rows": UNIQUE_SEMANTIC_ROWS,
            "tasks": TASKS,
            "envs": ENVS,
        },
        "families": family_payload,
        "paired": {
            "semantic_multiset_equal": True,
            "semantic_multiset_sha256": semantic_sha,
            "grounding_semantic_ids_equal": True,
            "completion_semantic_keys_equal": True,
        },
        "checks": {
            "canonical_prefix_object_identical": True,
            "grounding_action_only": True,
            "completion_targets_keep_think": True,
            "all_images_exist": True,
            "coordinate_family_contract": True,
            "ready_written_last": True,
        },
    }
    manifest_path = output_root / "manifest.json"
    _atomic_json(manifest_path, manifest)
    ready = {
        "schema_version": "appgen-sft-nav-ground-completion-frozen-v1-ready",
        "validated": True,
        "manifest_path": str(manifest_path),
        "manifest_sha256": _sha256_path(manifest_path),
        "rows": TOTAL_ROWS,
        "unique_semantic_rows": UNIQUE_SEMANTIC_ROWS,
        "optimizer_updates": OPTIMIZER_UPDATES,
        "outputs": {
            family: {
                "path": str(path),
                "sha256": family_payload[family]["sha256"],
                "rows": TOTAL_ROWS,
            }
            for family, path in output_paths.items()
        },
    }
    _atomic_json(output_root / "READY.json", ready)
    print(json.dumps({"manifest": manifest, "ready": ready}, indent=2, sort_keys=True))
    return manifest


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-manifest",
        type=Path,
        default=Path("/data/appgen/sft_nav_ground_recovery_v2r7/audit_manifest.json"),
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("/data/appgen/sft_nav_ground_completion_frozen_v1")
    )
    args = parser.parse_args(argv)
    build(args.source_manifest, args.output_root)


if __name__ == "__main__":
    main()
