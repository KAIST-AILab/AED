"""Privacy-safe per-sample records for static AndroidWorld-style evaluations.

Records intentionally omit prompts, images, responses, and target boxes.  The
stable identifier is SHA-256 over ``suite/revision/zero_based_index``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping


SCHEMA_VERSION = 1
FORMAT_OK = "ok"
FORMAT_INVALID = "wrong_format"
FORMAT_NOT_EVALUATED = "not_evaluated"


def make_sample_id(suite: str, revision: str, index: int) -> str:
    if not suite or not revision:
        raise ValueError("suite and immutable dataset revision are required")
    if not isinstance(index, int) or isinstance(index, bool) or index < 0:
        raise ValueError(f"sample index must be a non-negative integer: {index!r}")
    return hashlib.sha256(f"{suite}/{revision}/{index}".encode("utf-8")).hexdigest()


def make_record(
    suite: str,
    revision: str,
    index: int,
    *,
    normalized_coordinate: tuple[float, float] | None,
    correct: bool,
    evaluated: bool = True,
) -> dict[str, Any]:
    coordinate: list[float] | None
    if not evaluated:
        if normalized_coordinate is not None or correct:
            raise ValueError("non-evaluated records cannot have a coordinate or be correct")
        coordinate = None
        status = FORMAT_NOT_EVALUATED
    elif normalized_coordinate is None:
        coordinate = None
        status = FORMAT_INVALID
    else:
        x, y = normalized_coordinate
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("predicted coordinate must be finite")
        coordinate = [float(x), float(y)]
        status = FORMAT_OK
    return {
        "schema_version": SCHEMA_VERSION,
        "sample_id": make_sample_id(suite, revision, index),
        "predicted_normalized_coordinate": coordinate,
        "correct": bool(correct),
        "format_status": status,
    }


def validate_records(
    records: Iterable[Mapping[str, Any]],
    *,
    suite: str,
    revision: str,
    expected_total: int,
) -> list[dict[str, Any]]:
    materialized = [dict(record) for record in records]
    if len(materialized) != expected_total:
        raise ValueError(
            f"prediction record count mismatch: expected {expected_total}, got {len(materialized)}"
        )
    by_id: dict[str, dict[str, Any]] = {}
    allowed = {
        "schema_version",
        "sample_id",
        "predicted_normalized_coordinate",
        "correct",
        "format_status",
    }
    for position, record in enumerate(materialized):
        if set(record) != allowed:
            raise ValueError(f"prediction record {position} has unexpected fields")
        sample_id = record.get("sample_id")
        if not isinstance(sample_id, str) or len(sample_id) != 64:
            raise ValueError(f"prediction record {position} has invalid sample_id")
        if sample_id in by_id:
            raise ValueError(f"duplicate prediction sample_id: {sample_id}")
        if record.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"prediction record {position} has invalid schema version")
        if not isinstance(record.get("correct"), bool):
            raise ValueError(f"prediction record {position} has non-boolean correctness")
        status = record.get("format_status")
        coordinate = record.get("predicted_normalized_coordinate")
        if status in (FORMAT_INVALID, FORMAT_NOT_EVALUATED):
            if coordinate is not None or record["correct"]:
                raise ValueError(f"invalid-format record {position} is inconsistent")
        elif status == FORMAT_OK:
            if (
                not isinstance(coordinate, list)
                or len(coordinate) != 2
                or any(
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not math.isfinite(float(value))
                    for value in coordinate
                )
            ):
                raise ValueError(f"prediction record {position} has invalid coordinate")
        else:
            raise ValueError(f"prediction record {position} has invalid format_status")
        by_id[sample_id] = record

    expected_ids = {make_sample_id(suite, revision, index) for index in range(expected_total)}
    if set(by_id) != expected_ids:
        raise ValueError("prediction sample IDs do not match the pinned suite/revision/index set")
    return [by_id[make_sample_id(suite, revision, index)] for index in range(expected_total)]


def collect_worker_results(result_queue: Any, processes: Iterable[Any], *, label: str) -> list[Any]:
    """Drain potentially large worker payloads before joining their processes."""

    import queue

    workers = list(processes)
    results = []
    while len(results) < len(workers):
        try:
            results.append(result_queue.get(timeout=5.0))
        except queue.Empty:
            failed = [process.exitcode for process in workers if process.exitcode not in (None, 0)]
            if failed:
                raise RuntimeError(f"{label} evaluator workers failed: {failed}")
            if all(process.exitcode is not None for process in workers):
                raise RuntimeError(
                    f"{label} evaluator workers exited without all result payloads"
                )
    for process in workers:
        process.join()
    failed = [process.exitcode for process in workers if process.exitcode != 0]
    if failed:
        raise RuntimeError(f"{label} evaluator workers failed: {failed}")
    return results


def write_records(
    path: str | os.PathLike[str],
    records: Iterable[Mapping[str, Any]],
    *,
    suite: str,
    revision: str,
    expected_total: int,
) -> None:
    destination = Path(path)
    validated = validate_records(
        records,
        suite=suite,
        revision=revision,
        expected_total=expected_total,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            for record in validated:
                stream.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def read_records(
    path: str | os.PathLike[str],
    *,
    suite: str,
    revision: str,
    expected_total: int,
) -> list[dict[str, Any]]:
    records = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                raise ValueError(f"blank prediction record at line {line_number}")
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"prediction record line {line_number} is not an object")
            records.append(value)
    return validate_records(
        records,
        suite=suite,
        revision=revision,
        expected_total=expected_total,
    )
