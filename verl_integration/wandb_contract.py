"""Audited W&B initialization shared by the patched VERL tracker."""

from __future__ import annotations

import os
from typing import Any, Mapping


def init_audited_wandb(
    wandb: Any,
    *,
    project_name: str,
    experiment_name: str,
    config: Any,
    environ: Mapping[str, str] | None = None,
) -> Any:
    """Initialize either a fresh run or one explicitly audited run identity.

    ``must`` is the continuation contract.  ``never`` asks W&B to create the
    supplied new ID and lets W&B reject it if that ID already exists.  Omitting
    both variables preserves upstream fresh-run ID generation.
    """

    env = os.environ if environ is None else environ
    run_id_raw = env.get("WANDB_RUN_ID")
    resume_raw = env.get("WANDB_RESUME")
    entity = env.get("WANDB_ENTITY") or None
    run_id = str(run_id_raw).strip() if run_id_raw is not None else ""

    if not run_id:
        if resume_raw is not None:
            raise RuntimeError("WANDB_RESUME requires a non-empty WANDB_RUN_ID")
        return wandb.init(
            project=project_name,
            entity=entity,
            name=experiment_name,
            config=config,
        )

    resume = str(resume_raw) if resume_raw is not None else None
    if resume not in {"must", "never"}:
        raise RuntimeError(
            "WANDB_RUN_ID requires audited WANDB_RESUME mode 'must' or 'never'; "
            f"got {resume!r}"
        )
    if resume == "must":
        print(f"[patch_verl_agent] resuming exact W&B run {run_id}")
        return wandb.init(
            project=project_name,
            entity=entity,
            name=experiment_name,
            config=config,
            id=run_id,
            resume="must",
            allow_val_change=True,
        )

    print(f"[patch_verl_agent] creating fresh audited W&B run {run_id}")
    return wandb.init(
        project=project_name,
        entity=entity,
        name=experiment_name,
        config=config,
        id=run_id,
        resume="never",
    )
