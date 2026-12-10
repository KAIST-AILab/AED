"""Rollout-side finalization for AppGen trajectories cut off externally.

The installed verl-agent owns ``rollout_loop.py``, so the integration patch
calls this small repo-owned helper after the outer ``max_steps`` loop.  Keeping
the mutation here makes the reward-accounting contract directly unit-testable.
"""

from __future__ import annotations

from typing import Any, MutableSequence

import numpy as np


TRUNCATION_COMPONENT_KEYS = (
    "app_entry",
    "target_reach",
    "complete",
    "complete_correct",
    "wrong_complete",
    "target_reached_no_complete",
    "final_page_match",
    "stateful_same_page",
    "route_progress",
    "progress_potential",
    "process",
    "outcome",
    "terminate",
    "verified_progress",
    "n_steps",
)


def apply_external_truncation(
    *,
    envs: Any,
    is_done: np.ndarray,
    total_batch_list: MutableSequence[list[dict]],
    total_infos: MutableSequence[list[dict]],
    episode_rewards: np.ndarray,
) -> np.ndarray:
    """Finalize active AppGen trajectories and patch their final policy row.

    ``envs.finalize_truncated`` returns the terminal delta missing from each
    active trajectory.  That correction must be reflected in two places:

    * ``episode_rewards`` used for episode-level GRPO/UED statistics; and
    * the last active row's ``rewards`` used for step-level GiGPO credit.

    No new row is appended because external truncation is not an action.  A
    worker may decline a slot (``finalized=False``) if it was already done;
    that guard prevents double-finalization.
    """
    done = np.asarray(is_done, dtype=bool).copy()
    active = np.logical_not(done)
    if not bool(active.any()):
        return done

    finalize = getattr(envs, "finalize_truncated", None)
    if not callable(finalize):
        return done

    corrections, finalized, final_infos = finalize(active)
    corrections = np.asarray(corrections, dtype=np.float64).reshape(-1)
    finalized = np.asarray(finalized, dtype=bool).reshape(-1)
    if not (
        len(corrections) == len(done)
        and len(finalized) == len(done)
        and len(final_infos) == len(done)
    ):
        raise ValueError(
            "finalize_truncated must return one correction/finalized/info "
            f"per trajectory ({len(done)} expected; got "
            f"{len(corrections)}/{len(finalized)}/{len(final_infos)})"
        )

    for idx in range(len(done)):
        if not active[idx] or not finalized[idx]:
            continue
        if not total_batch_list[idx] or not total_infos[idx]:
            raise RuntimeError(
                "cannot attach an external-truncation correction without a "
                f"final active rollout row (trajectory index {idx})"
            )

        correction = float(corrections[idx])
        episode_rewards[idx] += correction

        final_row = total_batch_list[idx][-1]
        final_row["rewards"] = float(final_row.get("rewards", 0.0)) + correction

        info = dict(final_infos[idx] or {})
        info["won"] = False
        info["external_truncation"] = True
        total_infos[idx][-1].update(info)
        for key in TRUNCATION_COMPONENT_KEYS:
            if key in info:
                final_row[key] = float(info[key])

        done[idx] = True

    return done
