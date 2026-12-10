#!/usr/bin/env python3
"""Upgrade the immutable v30 ten-environment seed to the v32 twelve-env seed."""

from __future__ import annotations

import json
import sys
from copy import deepcopy
from pathlib import Path


EXTRA = (
    {
        "band": "hard",
        "category": "shopping",
        "path": (
            "/data/appgen/preload_v5/base/shopping/g1/shopping/"
            "gala_grocer/ui_structure.json"
        ),
        "task_lengths": [9, 9, 9, 9],
    },
    {
        "band": "hard",
        "category": "social",
        "path": (
            "/data/appgen/preload_v5/base/social/g1/social/"
            "vibecheck/ui_structure.json"
        ),
        "task_lengths": [9, 9, 9, 9],
    },
)


def upgrade(payload: dict) -> dict:
    payload = deepcopy(payload)
    payload["environments"] = list(payload["environments"]) + list(EXTRA)
    payload["expected_environment_count"] = 12
    rows = payload.get("expected_task_rows") or {}
    rows["hard"] = int(rows.get("hard", 0)) + 8
    rows["total"] = int(rows.get("total", 0)) + 8
    payload["expected_task_rows"] = rows
    return payload


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: build_seed12_v32.py MANIFEST")
    path = Path(sys.argv[1])
    payload = upgrade(json.loads(path.read_text(encoding="utf-8")))
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
