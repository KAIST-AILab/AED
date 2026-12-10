"""Completion-first, group-gated credit assignment for AppGen GRPO.

The curriculum and the actor answer different questions:

* ``complete_correct`` decides *where* to train through the binary completion
  frontier ``4 * p * (1 - p)``.
* this module decides *how* to train a sampled task when terminal completion
  provides no within-group contrast.

For each task/uid group, one scalar is computed per unique trajectory:

* mixed success/failure: normalize the binary completion bits;
* all failure: normalize route-neutral, simulator-verified progress;
* all success, constant progress, or incomplete group: zero policy advantage.

The resulting trajectory scalar is broadcast to active response tokens and
balanced by each trajectory's active-token count against one batch-wide
reference.  Under VERL's pinned ``token-mean`` actor loss, this preserves one
trajectory/one vote both within and across task groups instead of letting
longer trajectories dominate.  Absolute progress weights are intentionally
irrelevant: GRPO standardization would cancel any common multiplier in an
all-failure group.  Only the ordering and verification contract matter.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Mapping, Sequence


_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off", ""}


class GroupGatedCreditError(ValueError):
    """Raised when rollout metadata cannot support the gated objective."""


@dataclass
class _Trajectory:
    rows: list[int]
    active_tokens: float = 0.0
    final_n_steps: float = -1.0
    complete_correct: float = 0.0
    wrong_complete: float = 0.0
    target_reach: float = 0.0
    target_reached_no_complete: float = 0.0
    app_entry: float = 0.0
    stateful_same_page: float = 0.0
    route_progress: float = 0.0


def group_gated_credit_enabled(value: bool | str | None = None) -> bool:
    """Resolve the explicit feature gate.

    The default is disabled so historical sparse and dense arms remain
    reproducible.  The final group-gated arm opts in with
    ``APPGEN_GROUP_GATED_CREDIT=True``.
    """

    if isinstance(value, bool):
        return value
    raw = (
        os.environ.get("APPGEN_GROUP_GATED_CREDIT", "False")
        if value is None
        else str(value)
    )
    normalized = raw.strip().lower()
    if normalized in _TRUE:
        return True
    if normalized in _FALSE:
        return False
    raise GroupGatedCreditError(
        "APPGEN_GROUP_GATED_CREDIT must be a boolean value, "
        f"got {raw!r}"
    )


def _sequence(
    values: Mapping[str, Any],
    key: str,
    size: int | None = None,
) -> Sequence[Any]:
    result = values.get(key)
    if result is None:
        raise GroupGatedCreditError(f"missing rollout metadata field {key!r}")
    if size is not None and len(result) != size:
        raise GroupGatedCreditError(
            f"rollout metadata field {key!r} has {len(result)} rows; "
            f"expected {size}"
        )
    return result


def _scalar(value: Any, *, field: str, row: int) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise GroupGatedCreditError(
            f"{field} row {row} is not numeric: {value!r}"
        ) from exc
    if not math.isfinite(result):
        raise GroupGatedCreditError(
            f"{field} row {row} is not finite: {result!r}"
        )
    return result


def token_balance_enabled(value: bool | str | None = None) -> bool:
    """Resolve the token-balance rescaling gate.

    Default is DISABLED: the v31 A/B contract requires mixed groups to be
    bit-identical to the sparse v30 baseline, and the batch-wide token
    rescaling couples a group's advantage magnitude to unrelated groups'
    lengths.  Opt in explicitly with ``APPGEN_CREDIT_TOKEN_BALANCE=True``.
    """

    if isinstance(value, bool):
        return value
    raw = (
        os.environ.get("APPGEN_CREDIT_TOKEN_BALANCE", "False")
        if value is None
        else str(value)
    )
    normalized = raw.strip().lower()
    if normalized in _TRUE:
        return True
    if normalized in _FALSE:
        return False
    raise GroupGatedCreditError(
        "APPGEN_CREDIT_TOKEN_BALANCE must be a boolean value, "
        f"got {raw!r}"
    )


def _binary(value: Any, *, field: str, row: int) -> float:
    result = _scalar(value, field=field, row=row)
    if math.isclose(result, 0.0, abs_tol=1e-8):
        return 0.0
    if math.isclose(result, 1.0, abs_tol=1e-8):
        return 1.0
    raise GroupGatedCreditError(
        f"{field} row {row} must be exactly 0 or 1, got {result!r}"
    )


def _route_neutral_progress(trajectory: _Trajectory) -> float:
    """Return ordered, non-survival progress for a failed trajectory.

    The score only uses simulator state:

    * wrong completion is never rewarded;
    * reaching the target state/page boundary is the strongest failed signal;
    * target-app entry plus shortest-route progress provides intermediate
      resolution;
    * merely taking actions, surviving, or matching a demonstrated action path
      earns nothing.
    """

    if trajectory.complete_correct > 0.5:
        return 1.0
    if trajectory.wrong_complete > 0.5:
        # S4 ordering: an incorrect terminate must rank STRICTLY BELOW a
        # zero-progress timeout (0.0).  A tie at 0.0 collapses all-fail
        # groups made of wrong-stops plus do-nothing timeouts to zero
        # variance (no gradient, no terminate-discipline pressure).
        return -0.2

    route = max(0.0, min(1.0, trajectory.route_progress))
    reached_target = max(
        trajectory.target_reach,
        trajectory.target_reached_no_complete,
    )
    if reached_target > 0.5:
        return 0.65
    # Page distance and app entry are not progress on a same-page state task:
    # they are already true at reset.  Only the live target-state predicate
    # above can distinguish genuine progress for this task class.
    if trajectory.stateful_same_page > 0.5:
        return 0.0
    if trajectory.app_entry > 0.5:
        return 0.25 + 0.35 * route
    return 0.20 * route


def _standardize(
    values: Sequence[float],
    *,
    epsilon: float,
) -> tuple[list[float], float]:
    if not values:
        return [], 0.0
    mean = sum(values) / len(values)
    if len(values) == 1:
        return [0.0], 0.0
    # Match VERL's GRPO implementation, which uses torch.std with the default
    # Bessel correction (sample standard deviation).  This keeps the mixed
    # completion groups numerically identical to ordinary binary-outcome GRPO.
    variance = (
        sum((value - mean) ** 2 for value in values)
        / (len(values) - 1)
    )
    if variance <= epsilon * epsilon:
        return [0.0] * len(values), math.sqrt(max(variance, 0.0))
    std = math.sqrt(variance)
    return [(value - mean) / (std + epsilon) for value in values], std


def apply_group_gated_advantages(
    batch: Any,
    *,
    expected_group_size: int,
    curriculum_score_mode: str,
    enabled: bool | str | None = None,
    epsilon: float | None = None,
) -> dict[str, float]:
    """Replace GRPO advantages with the completion-first gated objective.

    ``batch`` is the post-``compute_advantage`` VERL ``DataProto``.  Multiple
    step rows belonging to one trajectory are collapsed by ``(uid, traj_uid)``
    before normalization.  State milestones are read from the latest
    ``n_steps`` row (not the best-ever prefix), and active-token balancing
    prevents long trajectories from receiving extra loss weight.
    """

    active = group_gated_credit_enabled(enabled)
    metrics = {"ued/group_gated_credit_enabled": float(active)}
    if not active:
        return metrics
    if curriculum_score_mode != "binary_frontier":
        raise GroupGatedCreditError(
            "group-gated credit requires curriculum_score_mode="
            f"'binary_frontier', got {curriculum_score_mode!r}"
        )
    if expected_group_size <= 1:
        raise GroupGatedCreditError(
            "group-gated credit requires a fixed rollout group size > 1, "
            f"got {expected_group_size}"
        )

    if epsilon is None:
        try:
            epsilon = float(
                os.environ.get("APPGEN_GROUP_GATED_CREDIT_EPS", "1e-6")
            )
        except ValueError as exc:
            raise GroupGatedCreditError(
                "APPGEN_GROUP_GATED_CREDIT_EPS must be numeric"
            ) from exc
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise GroupGatedCreditError(
            f"group-gated epsilon must be finite and positive, got {epsilon!r}"
        )

    non_tensor = getattr(batch, "non_tensor_batch", None)
    tensor = getattr(batch, "batch", None)
    if non_tensor is None or tensor is None:
        raise GroupGatedCreditError("batch has no tensor/non-tensor payload")

    uid = _sequence(non_tensor, "uid")
    size = len(uid)
    traj_uid = _sequence(non_tensor, "traj_uid", size)
    complete_correct = _sequence(non_tensor, "complete_correct", size)
    wrong_complete = _sequence(non_tensor, "wrong_complete", size)
    target_reach = _sequence(non_tensor, "target_reach", size)
    target_reached_no_complete = _sequence(
        non_tensor, "target_reached_no_complete", size
    )
    app_entry = _sequence(non_tensor, "app_entry", size)
    stateful_same_page = _sequence(
        non_tensor, "stateful_same_page", size
    )
    route_progress = _sequence(non_tensor, "route_progress", size)
    n_steps = _sequence(non_tensor, "n_steps", size)
    score_only = non_tensor.get("score_only", [False] * size)
    ued_pad = non_tensor.get("ued_pad", [False] * size)
    adjust_pad = non_tensor.get("verl_adjust_pad", [False] * size)
    for field, values in (
        ("score_only", score_only),
        ("ued_pad", ued_pad),
        ("verl_adjust_pad", adjust_pad),
    ):
        if len(values) != size:
            raise GroupGatedCreditError(
                f"{field} has {len(values)} rows; expected {size}"
            )

    advantages = tensor.get("advantages")
    if advantages is None:
        raise GroupGatedCreditError("post-compute batch has no advantages")
    if len(advantages) != size:
        raise GroupGatedCreditError(
            f"advantages has {len(advantages)} rows; expected {size}"
        )
    response_mask = tensor.get("response_mask")
    if response_mask is not None and len(response_mask) != size:
        raise GroupGatedCreditError(
            f"response_mask has {len(response_mask)} rows; expected {size}"
        )
    if (
        response_mask is not None
        and tuple(response_mask.shape) != tuple(advantages.shape)
    ):
        raise GroupGatedCreditError(
            "response_mask and advantages must have the same shape, got "
            f"{tuple(response_mask.shape)!r} and "
            f"{tuple(advantages.shape)!r}"
        )
    if response_mask is None:
        tokens_per_row = float(
            math.prod(tuple(advantages.shape)[1:])
            if advantages.dim() > 1
            else 1
        )
        active_tokens_by_row = [tokens_per_row] * size
    else:
        active_tokens_by_row = (
            response_mask.detach()
            .float()
            .reshape(size, -1)
            .sum(dim=-1)
            .cpu()
            .tolist()
        )

    trajectories: dict[tuple[str, str], _Trajectory] = {}
    group_order: dict[str, list[tuple[str, str]]] = {}
    group_score_only: dict[str, bool] = {}
    for row in range(size):
        if bool(ued_pad[row]) or bool(adjust_pad[row]):
            continue
        group = str(uid[row] or "").strip()
        trajectory_id = str(traj_uid[row] or "").strip()
        if not group or not trajectory_id:
            raise GroupGatedCreditError(
                f"empty uid/traj_uid at valid row {row}"
            )
        row_score_only = bool(score_only[row])
        previous_score_only = group_score_only.setdefault(
            group, row_score_only
        )
        if previous_score_only != row_score_only:
            raise GroupGatedCreditError(
                f"uid={group!r} changes score_only contract across rows"
            )

        key = (group, trajectory_id)
        if key not in trajectories:
            trajectories[key] = _Trajectory(rows=[])
            group_order.setdefault(group, []).append(key)
        trajectory = trajectories[key]
        trajectory.rows.append(row)
        row_active_tokens = _scalar(
            active_tokens_by_row[row],
            field="response_mask_active_tokens",
            row=row,
        )
        if row_active_tokens < 0.0:
            raise GroupGatedCreditError(
                f"response_mask row {row} has negative active-token mass"
            )
        trajectory.active_tokens += row_active_tokens
        trajectory.complete_correct = max(
            trajectory.complete_correct,
            _binary(
                complete_correct[row],
                field="complete_correct",
                row=row,
            ),
        )
        trajectory.wrong_complete = max(
            trajectory.wrong_complete,
            _binary(wrong_complete[row], field="wrong_complete", row=row),
        )
        row_target_reach = _binary(
            target_reach[row], field="target_reach", row=row
        )
        row_target_no_complete = _binary(
            target_reached_no_complete[row],
            field="target_reached_no_complete",
            row=row,
        )
        row_app_entry = _binary(
            app_entry[row], field="app_entry", row=row
        )
        row_stateful_same_page = _binary(
            stateful_same_page[row],
            field="stateful_same_page",
            row=row,
        )
        row_route_progress = max(
            0.0,
            min(
                1.0,
                _scalar(
                    route_progress[row],
                    field="route_progress",
                    row=row,
                ),
            ),
        )
        row_n_steps = _scalar(n_steps[row], field="n_steps", row=row)
        if row_n_steps < 0.0:
            raise GroupGatedCreditError(
                f"n_steps row {row} must be non-negative, got {row_n_steps!r}"
            )
        # State milestones come from the latest trajectory prefix/final row,
        # never a best-ever max.  This prevents a timeout that briefly visited
        # the target and then regressed from retaining target credit.
        if row_n_steps >= trajectory.final_n_steps:
            trajectory.final_n_steps = row_n_steps
            trajectory.target_reach = row_target_reach
            trajectory.target_reached_no_complete = row_target_no_complete
            trajectory.app_entry = row_app_entry
            trajectory.stateful_same_page = row_stateful_same_page
            trajectory.route_progress = row_route_progress

    row_values = [0.0] * size
    update_rows = [False] * size
    counts = {
        "train": 0,
        "mixed": 0,
        "all_fail": 0,
        "all_success": 0,
        "progress": 0,
        "constant_progress": 0,
        "incomplete": 0,
        "score_only": 0,
    }
    progress_stds: list[float] = []
    token_balance_scales: list[float] = []

    # A group-local reference would equalize trajectories only within a uid:
    # a uid containing uniformly long rollouts would still outweigh a uid
    # containing uniformly short rollouts.  Use one batch-wide reference over
    # every structurally complete training trajectory so token-mean loss gives
    # each trajectory the same aggregate advantage mass across uid groups.
    eligible_token_counts = [
        trajectories[key].active_tokens
        for group, keys in group_order.items()
        if (
            not group_score_only.get(group, False)
            and len(keys) == expected_group_size
            and all(
                trajectories[key].final_n_steps > 0.0
                and trajectories[key].active_tokens > 0.0
                for key in keys
            )
        )
        for key in keys
    ]
    token_balance_reference = (
        sum(eligible_token_counts) / len(eligible_token_counts)
        if eligible_token_counts
        else 0.0
    )

    for group, keys in group_order.items():
        if group_score_only.get(group, False):
            counts["score_only"] += 1
            continue
        counts["train"] += 1
        values: list[float]
        malformed_terminal = any(
            trajectories[key].complete_correct > 0.5
            and trajectories[key].wrong_complete > 0.5
            for key in keys
        )
        if malformed_terminal:
            raise GroupGatedCreditError(
                f"uid={group!r} has a trajectory marked both "
                "complete_correct and wrong_complete"
            )
        incomplete_group = (
            len(keys) != expected_group_size
            or any(
                trajectories[key].final_n_steps <= 0.0
                or trajectories[key].active_tokens <= 0.0
                for key in keys
            )
        )
        if incomplete_group:
            counts["incomplete"] += 1
            values = [0.0] * len(keys)
        else:
            completions = [
                trajectories[key].complete_correct for key in keys
            ]
            success_count = sum(value > 0.5 for value in completions)
            if 0 < success_count < expected_group_size:
                counts["mixed"] += 1
                values, _ = _standardize(completions, epsilon=epsilon)
            elif success_count == expected_group_size:
                counts["all_success"] += 1
                values = [0.0] * len(keys)
            else:
                counts["all_fail"] += 1
                progress = [
                    _route_neutral_progress(trajectories[key])
                    for key in keys
                ]
                values, progress_std = _standardize(
                    progress, epsilon=epsilon
                )
                progress_stds.append(progress_std)
                if progress_std <= epsilon:
                    counts["constant_progress"] += 1
                    values = [0.0] * len(keys)
                else:
                    counts["progress"] += 1

        if not incomplete_group and token_balance_enabled():
            # OFF by default (A/B purity): mixed groups must stay bit-identical
            # to the sparse v30 baseline; batch-wide token rescaling couples a
            # group's magnitude to unrelated groups' lengths.
            token_counts = [
                trajectories[key].active_tokens for key in keys
            ]
            scales = [
                token_balance_reference / token_count
                for token_count in token_counts
            ]
            token_balance_scales.extend(scales)
            values = [
                value * scale for value, scale in zip(values, scales)
            ]

        for key, value in zip(keys, values):
            for row in trajectories[key].rows:
                row_values[row] = float(value)
                update_rows[row] = True

    # Build the replacement in one device operation.  A rollout batch may
    # contain thousands of active step rows; assigning row-by-row would launch
    # one CUDA kernel per row and add avoidable latency to every GRPO update.
    row_value_tensor = advantages.new_tensor(row_values)
    update_tensor = advantages.new_tensor(update_rows).bool()
    broadcast_shape = (size,) + (1,) * max(advantages.dim() - 1, 0)
    replacement = row_value_tensor.view(broadcast_shape)
    update_tensor = update_tensor.view(broadcast_shape)
    if response_mask is not None:
        replacement = response_mask.to(
            device=advantages.device,
            dtype=advantages.dtype,
        ) * replacement
    updated = replacement.where(update_tensor, advantages)
    tensor["advantages"] = updated
    train_groups = max(counts["train"], 1)
    metrics.update(
        {
            "ued/credit_train_group_count": float(counts["train"]),
            "ued/credit_mixed_group_count": float(counts["mixed"]),
            "ued/credit_all_fail_group_count": float(counts["all_fail"]),
            "ued/credit_all_success_group_count": float(
                counts["all_success"]
            ),
            "ued/credit_progress_group_count": float(counts["progress"]),
            "ued/credit_constant_progress_group_count": float(
                counts["constant_progress"]
            ),
            "ued/credit_incomplete_group_count": float(
                counts["incomplete"]
            ),
            "ued/credit_score_only_group_count": float(
                counts["score_only"]
            ),
            "ued/credit_mixed_group_frac": float(
                counts["mixed"] / train_groups
            ),
            "ued/credit_progress_fallback_frac": float(
                counts["progress"] / train_groups
            ),
            "ued/credit_zero_policy_group_frac": float(
                (
                    counts["all_success"]
                    + counts["constant_progress"]
                    + counts["incomplete"]
                )
                / train_groups
            ),
            "ued/credit_progress_std_mean": float(
                sum(progress_stds) / len(progress_stds)
                if progress_stds
                else 0.0
            ),
            "ued/credit_token_balance_scale_max": float(
                max(token_balance_scales)
                if token_balance_scales
                else 0.0
            ),
            "ued/credit_token_balance_reference_tokens": float(
                token_balance_reference
            ),
        }
    )
    return metrics
