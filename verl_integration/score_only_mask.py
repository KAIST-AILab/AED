"""UED actor masking shared by the VERL patch and regression tests."""

from __future__ import annotations

from typing import Any, Sequence


def find_mode_score_only_contract_violations(
    modes: Sequence[str],
    score_only: Sequence[bool],
    is_pad: Sequence[bool],
    *,
    plr_perp: bool,
) -> list[tuple[str, bool]]:
    """Return real rows whose actor-mask state violates the selected UED mode.

    PLR-perp trains replay rows only, so new/edit/warm-up rows are score-only.
    A non-PLR arm (including random-pool GRPO) trains every real sampled row,
    regardless of its proposal label. Padding never carries gradients and is
    validated by the separate padding mask contract.
    """
    if not (len(modes) == len(score_only) == len(is_pad)):
        raise ValueError("UED mode, score-only, and padding arrays must align")

    invalid: list[tuple[str, bool]] = []
    use_plr_perp = bool(plr_perp)
    for raw_mode, raw_score_only, raw_is_pad in zip(modes, score_only, is_pad):
        if bool(raw_is_pad):
            continue
        mode = str(raw_mode)
        masked = bool(raw_score_only)
        expected = (
            mode not in {"replay", "simple"}
            if use_plr_perp
            else False
        )
        if masked != expected:
            invalid.append((mode, masked))
    return invalid


def apply_score_only_loss_mask(batch: Any, score_only: Sequence[bool]) -> None:
    """Remove PG, entropy, and KL gradients from score-only trajectory rows."""
    import torch

    row_count = len(score_only)
    if "advantages" not in batch.batch:
        raise KeyError("advantages missing while applying score-only mask")
    if batch.batch["advantages"].shape[0] != row_count:
        raise ValueError("score-only mask length does not match batch rows")

    score_only_rows = torch.as_tensor(
        score_only,
        dtype=torch.bool,
        device=batch.batch["advantages"].device,
    )
    keep = (~score_only_rows).view(
        -1, *([1] * (batch.batch["advantages"].dim() - 1))
    )
    batch.batch["advantages"] = batch.batch["advantages"] * keep

    required = ("attention_mask", "responses", "response_mask")
    missing = [key for key in required if key not in batch.batch]
    if missing:
        raise KeyError(f"cannot synthesize actor loss_mask; missing {missing}")

    response_mask = batch.batch["response_mask"]
    response_keep = (~score_only_rows.to(response_mask.device)).view(
        -1, *([1] * (response_mask.dim() - 1))
    )
    response_mask = response_mask * response_keep
    batch.batch["response_mask"] = response_mask

    if "loss_mask" in batch.batch:
        loss_mask = batch.batch["loss_mask"]
        loss_keep = (~score_only_rows.to(loss_mask.device)).view(
            -1, *([1] * (loss_mask.dim() - 1))
        )
        loss_mask = loss_mask * loss_keep
    else:
        response_length = batch.batch["responses"].shape[-1]
        if response_mask.shape[-1] != response_length:
            raise ValueError(
                "response_mask width does not match generated response width"
            )
        _appgen_loss_mask = torch.zeros_like(batch.batch["attention_mask"])
        _appgen_loss_mask[:, -response_length:] = response_mask.to(
            device=_appgen_loss_mask.device,
            dtype=_appgen_loss_mask.dtype,
        )
        loss_mask = _appgen_loss_mask

    batch.batch["loss_mask"] = loss_mask
    score_only_on_loss_device = score_only_rows.to(loss_mask.device)
    if score_only_on_loss_device.any():
        assert loss_mask[score_only_on_loss_device].sum().item() == 0, (
            "score-only actor loss mask is nonzero"
        )
    replay_rows = ~score_only_on_loss_device
    replay_response_tokens = response_mask[replay_rows.to(response_mask.device)].sum()
    if replay_rows.any() and replay_response_tokens.item() > 0:
        assert loss_mask[replay_rows].sum().item() > 0, (
            "replay actor loss mask unexpectedly removed all response tokens"
        )
