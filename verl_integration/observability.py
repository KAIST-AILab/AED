"""Read-only GRPO/UED batch observability.

The multi-turn collector expands one trajectory into several step rows.  These
helpers deliberately collapse rows by ``(uid, traj_uid)`` before computing any
statistics and ignore both UED padding and VERL ``adjust_batch(mode=copy)``
padding.  They do not mutate the DataProto, teacher, rewards, or loss masks.
"""

from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
import math
import re
from typing import Any, Mapping


class ObservabilityContractError(RuntimeError):
    """The batch cannot be interpreted without silently corrupting telemetry."""


def _sequence(mapping: Mapping[str, Any], key: str, size: int | None = None) -> Any:
    value = mapping.get(key)
    if value is None:
        raise ObservabilityContractError(f"missing observability field: {key}")
    try:
        length = len(value)
    except Exception as exc:  # pragma: no cover - defensive for exotic arrays
        raise ObservabilityContractError(
            f"observability field {key!r} has no row dimension"
        ) from exc
    if size is not None and length != size:
        raise ObservabilityContractError(
            f"observability field {key!r} has {length} rows; expected {size}"
        )
    return value


def _scalar(value: Any, *, field: str, row: int) -> float:
    try:
        if hasattr(value, "item"):
            value = value.item()
        result = float(value)
    except Exception as exc:
        raise ObservabilityContractError(
            f"observability field {field!r} row {row} is not scalar"
        ) from exc
    if not math.isfinite(result):
        raise ObservabilityContractError(
            f"observability field {field!r} row {row} is non-finite"
        )
    return result


def _episode_rewards(signal: Any, mask: Any, size: int) -> list[float]:
    """Reduce all rows with one device-to-host synchronization when possible."""

    try:
        reduced = (signal * mask).sum(dim=-1)
        if hasattr(reduced, "detach"):
            reduced = reduced.detach()
        if hasattr(reduced, "cpu"):
            reduced = reduced.cpu()
        values = reduced.tolist()
    except Exception:
        # Dependency-free tests and non-Torch tensor-like containers use the
        # same semantics without imposing a Torch import on this helper.
        try:
            values = [(signal[row] * mask[row]).sum() for row in range(size)]
        except Exception as exc:
            raise ObservabilityContractError(
                "cannot reduce pre-mask episode rewards"
            ) from exc
    if len(values) != size:
        raise ObservabilityContractError(
            f"pre-mask episode rewards have {len(values)} rows; expected {size}"
        )
    return [
        _scalar(value, field="token_level_scores", row=row)
        for row, value in enumerate(values)
    ]


def _metric_slug(category: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", category.strip().lower()).strip("_")
    if not slug:
        raise ObservabilityContractError(f"invalid empty category label: {category!r}")
    return slug


def _category_snapshot(bridge: Any) -> dict[str, Any]:
    teacher = getattr(bridge, "teacher", None)
    if teacher is None:
        raise ObservabilityContractError("UED bridge has no teacher")
    buffer = getattr(teacher, "buffer", None)
    if buffer is None:
        raise ObservabilityContractError("UED teacher has no level buffer")
    lock = getattr(teacher, "_lock", None)
    context = lock if lock is not None else nullcontext()
    try:
        with context:
            records = list(buffer.values())
            categories = [
                str(category).strip()
                for category in (getattr(teacher, "categories", None) or [])
                if str(category).strip()
            ]
            select_counts = {
                str(category).strip(): int(count)
                for category, count in dict(
                    getattr(teacher, "category_select_counts", {}) or {}
                ).items()
                if str(category).strip()
            }
            generation_counts = {
                str(category).strip(): int(count)
                for category, count in dict(
                    getattr(teacher, "category_generation_counts", {}) or {}
                ).items()
                if str(category).strip()
            }
            use_ucb = bool(getattr(getattr(teacher, "config", None), "use_ucb", False))
            ucb_variant = str(
                getattr(
                    getattr(teacher, "config", None),
                    "ucb_variant",
                    "stationary",
                )
            )
            sampling_scope = str(
                getattr(
                    getattr(teacher, "config", None),
                    "sampling_scope",
                    "hierarchical",
                )
            )
    except Exception as exc:
        raise ObservabilityContractError("cannot snapshot UED category state") from exc

    configured = set(categories)
    buffer_counts = Counter()
    for record in records:
        category = str(getattr(record, "category", "") or "").strip()
        if not category:
            raise ObservabilityContractError("teacher buffer record has no category")
        buffer_counts[category] += 1
    unexpected = (
        set(select_counts) | set(generation_counts) | set(buffer_counts)
    ) - configured
    if unexpected:
        raise ObservabilityContractError(
            f"teacher category state contains unconfigured categories: {sorted(unexpected)!r}"
        )
    if any(count < 0 for count in select_counts.values()):
        raise ObservabilityContractError("teacher category selection count is negative")
    if any(count < 0 for count in generation_counts.values()):
        raise ObservabilityContractError("teacher category generation count is negative")
    return {
        "categories": categories,
        # These counts come only from teacher.propose(); upfront seed warmup is
        # deliberately excluded and is visible in per-batch exposure instead.
        "select_counts": Counter(select_counts),
        "generation_counts": Counter(generation_counts),
        "buffer_counts": buffer_counts,
        "use_ucb": use_ucb,
        "ucb_variant": ucb_variant,
        "sampling_scope": sampling_scope,
        "levels_per_round": int(getattr(bridge, "levels_per_round", 0) or 0),
    }


def _entropy(counts: Mapping[str, int]) -> tuple[float, float, int]:
    total = int(sum(counts.values()))
    if total <= 0:
        return 0.0, 0.0, 0
    entropy = -sum(
        (count / total) * math.log(count / total)
        for count in counts.values()
        if count > 0
    )
    return float(entropy), float(math.exp(entropy)), total


def compute_batch_observability(
    batch: Any,
    bridge: Any,
    *,
    expected_group_size: int = 8,
) -> dict[str, float]:
    """Compute additive telemetry from the unmasked post-advantage batch.

    A *success* is the simulator-verified ``complete_correct`` component, not a
    terminate call and not a shaped positive reward.  Pre-mask episode rewards
    are reduced separately from ``token_level_scores`` for reward-support
    diagnostics.  Histogram/fraction denominators contain only complete groups;
    incomplete groups are surfaced explicitly rather than mislabelled all-fail.
    """

    if expected_group_size <= 0:
        raise ObservabilityContractError(
            f"expected_group_size must be positive, got {expected_group_size}"
        )
    non_tensor = getattr(batch, "non_tensor_batch", None)
    tensor = getattr(batch, "batch", None)
    if non_tensor is None or tensor is None:
        raise ObservabilityContractError("batch has no tensor/non-tensor payload")

    uid = _sequence(non_tensor, "uid")
    size = len(uid)
    traj_uid = _sequence(non_tensor, "traj_uid", size)
    env_id = _sequence(non_tensor, "env_id", size)
    task_id = _sequence(non_tensor, "task_id", size)
    ued_category = _sequence(non_tensor, "ued_category", size)
    ued_warmup = _sequence(non_tensor, "ued_warmup", size)
    ued_task_length = _sequence(non_tensor, "ued_task_length", size)
    complete_correct = _sequence(non_tensor, "complete_correct", size)
    ued_pad = non_tensor.get("ued_pad", [False] * size)
    adjust_pad = non_tensor.get("verl_adjust_pad", [False] * size)
    if len(ued_pad) != size or len(adjust_pad) != size:
        raise ObservabilityContractError("padding metadata length does not match batch")

    signal = _sequence(tensor, "token_level_scores", size)
    response_mask = _sequence(tensor, "response_mask", size)
    episode_rewards = _episode_rewards(signal, response_mask, size)
    category_state = _category_snapshot(bridge)
    configured_categories = category_state["categories"]
    configured_set = set(configured_categories)

    # key -> [success, reward, env_id, task_id, category, warmup, task_length]
    trajectories: dict[tuple[str, str], list[Any]] = {}
    task_groups: dict[str, tuple[str, str, str, bool, int]] = {}
    for row in range(size):
        if bool(ued_pad[row]) or bool(adjust_pad[row]):
            continue
        group = str(uid[row])
        trajectory = str(traj_uid[row])
        level = str(env_id[row] or "").strip()
        task = str(task_id[row] or "").strip()
        category = str(ued_category[row] or "").strip()
        is_warmup = bool(ued_warmup[row])
        task_length_value = _scalar(
            ued_task_length[row], field="ued_task_length", row=row
        )
        if task_length_value <= 0 or not task_length_value.is_integer():
            raise ObservabilityContractError(
                f"ued_task_length row {row} must be a positive integer; "
                f"got {task_length_value}"
            )
        task_length = int(task_length_value)
        if not group or not trajectory or not level or not task or not category:
            raise ObservabilityContractError(
                f"empty uid/traj_uid/env_id/task_id/ued_category at valid row {row}"
            )
        if category not in configured_set:
            raise ObservabilityContractError(
                f"row category {category!r} is not configured in the teacher"
            )

        task_contract = (level, task, category, is_warmup, task_length)
        previous_task = task_groups.setdefault(group, task_contract)
        if previous_task != task_contract:
            raise ObservabilityContractError(
                f"uid {group!r} maps to multiple level/tasks: "
                f"{previous_task!r} vs {task_contract!r}"
            )

        success_value = _scalar(
            complete_correct[row], field="complete_correct", row=row
        )
        if success_value < 0.0 or success_value > 1.0:
            raise ObservabilityContractError(
                f"complete_correct row {row} is outside [0,1]: {success_value}"
            )
        reward_value = episode_rewards[row]
        key = (group, trajectory)
        previous = trajectories.get(key)
        if previous is None:
            trajectories[key] = [
                success_value,
                reward_value,
                level,
                task,
                category,
                is_warmup,
                task_length,
            ]
        else:
            if tuple(previous[2:7]) != task_contract:
                raise ObservabilityContractError(
                    f"trajectory {key!r} changes level/task across step rows"
                )
            # Components can be terminal-only and rewards can be copied or
            # terminal-only depending on the pinned VERL collector.  Max is the
            # invariant reduction for non-negative exact-completion rewards.
            previous[0] = max(float(previous[0]), success_value)
            previous[1] = max(float(previous[1]), reward_value)

    by_group: dict[str, list[list[Any]]] = {}
    for (group, _trajectory), record in trajectories.items():
        by_group.setdefault(group, []).append(record)

    histogram = Counter()
    incomplete = 0
    reward_stds: list[float] = []
    for records in by_group.values():
        if len(records) > expected_group_size:
            raise ObservabilityContractError(
                f"uid group has {len(records)} trajectories; expected at most "
                f"{expected_group_size} after padding exclusion"
            )
        if len(records) != expected_group_size:
            incomplete += 1
            continue
        successes = sum(float(record[0]) > 0.5 for record in records)
        histogram[int(successes)] += 1
        rewards = [float(record[1]) for record in records]
        mean_reward = sum(rewards) / len(rewards)
        reward_stds.append(
            math.sqrt(sum((reward - mean_reward) ** 2 for reward in rewards) / len(rewards))
        )

    complete_groups = sum(histogram.values())
    observed_groups = len(by_group)
    denominator = max(complete_groups, 1)
    metrics: dict[str, float] = {
        "ued/group_observed_count": float(observed_groups),
        "ued/group_complete_count": float(complete_groups),
        "ued/group_incomplete_count": float(incomplete),
        "ued/group_incomplete_frac": float(incomplete / max(observed_groups, 1)),
        "ued/all_fail_group_frac": float(histogram[0] / denominator),
        "ued/all_pass_group_frac": float(
            histogram[expected_group_size] / denominator
        ),
        "ued/informative_group_frac": float(
            sum(histogram[k] for k in range(1, expected_group_size)) / denominator
        ),
        "ued/pre_mask_episode_reward_mean": float(
            sum(float(record[1]) for record in trajectories.values())
            / max(len(trajectories), 1)
        ),
        "ued/pre_mask_group_reward_std_mean": float(
            sum(reward_stds) / max(len(reward_stds), 1)
        ),
    }
    for successes in range(expected_group_size + 1):
        count = histogram[successes]
        metrics[f"ued/group_success_k_{successes}"] = float(count)
        metrics[f"ued/group_success_k_{successes}_frac"] = float(count / denominator)

    # A selected UED level can expand into several task rows and each task row
    # into N trajectories.  Slots therefore count distinct env_ids, while task
    # exposure counts distinct uid groups; neither is step/trajectory weighted.
    selected_levels: dict[str, tuple[str, bool]] = {}
    for record in trajectories.values():
        level_contract = (str(record[4]), bool(record[5]))
        previous_level = selected_levels.setdefault(str(record[2]), level_contract)
        if previous_level != level_contract:
            raise ObservabilityContractError(
                f"env_id {record[2]!r} changes category/warmup metadata: "
                f"{previous_level!r} vs {level_contract!r}"
            )
    slot_counts = Counter(category for category, _warmup in selected_levels.values())
    task_counts = Counter(
        category
        for _level, _task, category, _warmup, _length in task_groups.values()
    )
    slot_total = sum(slot_counts.values())
    task_total = sum(task_counts.values())
    entropy, effective_categories, _ = _entropy(slot_counts)
    duplicate_slots = slot_total - len(slot_counts)
    has_warmup = any(warmup for _category, warmup in selected_levels.values())
    distinctness_audit = bool(
        category_state["use_ucb"]
        # Legacy stationary UCB explicitly hard-reserves categories within a
        # batch. Discounted UCB instead uses pending pulls in its confidence
        # denominator, so a repeated category is a valid soft allocation.
        and category_state["ucb_variant"] == "stationary"
        and not has_warmup
        and len(configured_categories) >= slot_total
    )
    if distinctness_audit and duplicate_slots:
        raise ObservabilityContractError(
            "UCB proposal batch selected duplicate categories despite sufficient "
            f"coverage: slots={slot_total} unique={len(slot_counts)} "
            f"counts={dict(slot_counts)!r}"
        )
    levels_per_round = int(category_state["levels_per_round"])
    metrics.update(
        {
            "ued/category_slot_count": float(slot_total),
            "ued/category_unique_count": float(len(slot_counts)),
            "ued/category_slot_entropy": float(entropy),
            "ued/category_effective_categories": effective_categories,
            "ued/category_slot_entropy_normalized": float(
                entropy / math.log(slot_total) if slot_total > 1 else 0.0
            ),
            "ued/category_task_row_count": float(task_total),
            "ued/category_duplicate_slot_count": float(duplicate_slots),
            "ued/category_slot_shortfall": float(
                max(levels_per_round - slot_total, 0)
            ),
            "ued/category_distinctness_audit_applied": float(distinctness_audit),
            "ued/category_warmup_batch": float(has_warmup),
        }
    )

    # Declared transition length is one immutable value per task uid.  These
    # bins expose whether the curriculum is actually moving among short/long
    # tasks without trajectory-count or episode-length weighting.
    task_lengths = [
        length for _level, _task, _category, _warmup, length in task_groups.values()
    ]
    length_total = len(task_lengths)
    length_bins = {
        "1_4": sum(length <= 4 for length in task_lengths),
        "5_8": sum(5 <= length <= 8 for length in task_lengths),
        "9_12": sum(9 <= length <= 12 for length in task_lengths),
        "13_16": sum(13 <= length <= 16 for length in task_lengths),
        "17_plus": sum(length >= 17 for length in task_lengths),
    }
    metrics.update(
        {
            "ued/task_length_mean": float(
                sum(task_lengths) / max(length_total, 1)
            ),
            "ued/task_length_min": float(min(task_lengths) if task_lengths else 0),
            "ued/task_length_max": float(max(task_lengths) if task_lengths else 0),
            "ued/task_length_task_row_count": float(length_total),
        }
    )
    for label, count in length_bins.items():
        metrics[f"ued/task_length_bin_{label}_count"] = float(count)
        metrics[f"ued/task_length_bin_{label}_frac"] = float(
            count / max(length_total, 1)
        )

    cumulative_counts = category_state["select_counts"]
    generation_counts = category_state["generation_counts"]
    buffer_counts = category_state["buffer_counts"]
    cumulative_entropy, cumulative_effective, cumulative_total = _entropy(
        cumulative_counts
    )
    buffer_entropy, buffer_effective, buffer_total = _entropy(buffer_counts)
    generation_entropy, generation_effective, generation_total = _entropy(
        generation_counts
    )
    metrics.update(
        {
            "ued/category_cumulative_proposal_total": float(cumulative_total),
            "ued/category_cumulative_proposal_entropy": cumulative_entropy,
            "ued/category_cumulative_proposal_effective_categories": cumulative_effective,
            "ued/category_buffer_total": float(buffer_total),
            "ued/category_buffer_entropy": buffer_entropy,
            "ued/category_buffer_effective_categories": buffer_effective,
            "ued/category_generation_total": float(generation_total),
            "ued/category_generation_entropy": generation_entropy,
            "ued/category_generation_effective_categories": generation_effective,
            "ued/flat_sampling_scope": float(
                category_state["sampling_scope"] == "flat"
            ),
        }
    )

    all_categories = sorted(
        set(configured_categories)
        | set(slot_counts)
        | set(task_counts)
        | set(cumulative_counts)
        | set(generation_counts)
        | set(buffer_counts)
    )
    for category in all_categories:
        slug = _metric_slug(category)
        slots = slot_counts[category]
        tasks = task_counts[category]
        metrics[f"ued/category_slot_count/{slug}"] = float(slots)
        metrics[f"ued/category_slot_frac/{slug}"] = float(
            slots / max(slot_total, 1)
        )
        metrics[f"ued/category_task_row_count/{slug}"] = float(tasks)
        metrics[f"ued/category_task_row_frac/{slug}"] = float(
            tasks / max(task_total, 1)
        )
        cumulative = cumulative_counts[category]
        generated = generation_counts[category]
        buffered = buffer_counts[category]
        metrics[f"ued/category_cumulative_proposal_count/{slug}"] = float(cumulative)
        metrics[f"ued/category_cumulative_proposal_frac/{slug}"] = float(
            cumulative / max(cumulative_total, 1)
        )
        metrics[f"ued/category_generation_count/{slug}"] = float(generated)
        metrics[f"ued/category_generation_frac/{slug}"] = float(
            generated / max(generation_total, 1)
        )
        metrics[f"ued/category_buffer_count/{slug}"] = float(buffered)
        metrics[f"ued/category_buffer_frac/{slug}"] = float(
            buffered / max(buffer_total, 1)
        )
    return metrics
