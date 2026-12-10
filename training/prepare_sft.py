"""Materialize the portable Qwen3 NGC training split for ms-swift."""

import argparse
from collections import Counter
import json
from pathlib import Path

from scripts.build_sft_nav_ground_completion_frozen_v1 import (
    _tool_arguments, _assistant_content, THINK_PREFIX,
)
from training.inputs import load_lock, verify

def prepare(bundle: Path, output: Path):
    lock = load_lock("ngc")
    verify(lock, bundle)
    contract = lock["dataset"]
    counts = Counter()
    replay = Counter()
    image_paths = set()
    training_rows = []
    semantic_rows = Counter()
    for line in (bundle / contract["data_file"]).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        messages = row["messages"]
        images = row["images"]
        if [m.get("role") for m in messages] != ["user", "assistant"]:
            raise ValueError("Expected exactly one user and one supervised assistant message")
        user = messages[0]["content"]
        if not user.startswith("<image> ") or user.count("<image>") != 1:
            raise ValueError("Expected a single current screenshot at the start of the user turn")
        if len(images) != 1 or images[0] not in lock["files"] or not images[0].startswith("images/sha256/"):
            raise ValueError("Expected one locked screenshot per row")
        target = _assistant_content(row)
        tool = _tool_arguments(row)
        for field in ("coordinate", "coordinate2"):
            if field in tool and (
                not isinstance(tool[field], list) or len(tool[field]) != 2
                or any(type(coord) is not int or not 0 <= coord <= 1000 for coord in tool[field])
            ):
                raise ValueError(f"Invalid normalized coordinate: {tool[field]}")
        src = row["source"]
        if src == "appgen_direct_grounding_v2":
            if not target.startswith("<tool_call>") or "<think>" in target or tool["action"] != "click":
                raise ValueError("Expected action-only grounding click")
        elif not user.startswith("<image> Goal: ") or not THINK_PREFIX.match(target):
            raise ValueError("Expected an inline navigation goal and reasoning target")
        if role := row.get("ngcf_v1_replay_role"):
            replay[role] += 1
        counts[src] += 1
        image_paths.add(images[0])
        semantic_rows[(user, target, images[0])] += 1
        training_rows.append({"messages": messages, "images": [str((bundle / images[0]).absolute())]})
    if (len(training_rows) != contract["rows"] or len(image_paths) != contract["unique_images"]
            or counts != contract["source_tags"]
            or len(semantic_rows) != contract["unique_semantic_rows"]
            or replay != {"penultimate_action": 210, "success_terminate": 210}):
        raise ValueError(f"Unexpected NGC inventory: {counts}, {len(image_paths)} images")
    # Keep every exposure, including the intentional duplicates at task completion.
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        for row in training_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({
        "split": "train",
        "rows": len(training_rows),
        "images": len(image_paths),
        "unique_message_image_tuples": len(semantic_rows),
        "bundle_revision": lock["revision"],
        "bundle_data_sha256": contract["data_sha256"],
    }))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.bundle, args.output)


if __name__ == "__main__":
    main()
