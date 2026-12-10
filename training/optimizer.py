"""Rebuild the six AdamW parameter groups recorded for SFT arm E."""

from swift.plugin import optimizers_map
from torch.optim import AdamW
from transformers import Trainer

# Last parameter and global element count from the published SFT run sidecar.
DECAY_GROUPS = (
    ("model.language_model.layers.7.self_attn.v_proj.weight", 1_998_061_568),
    ("model.language_model.layers.17.mlp.gate_proj.weight", 1_996_488_704),
    ("model.language_model.layers.27.mlp.up_proj.weight", 1_979_711_488),
    ("model.language_model.layers.35.mlp.down_proj.weight", 1_593_835_520),
    ("lm_head.weight", 622_329_856),
)


def create_optimizer(args, model, dataset):
    decay = set(Trainer.get_decay_parameter_names(None, model))
    groups = []
    decay_params = []
    other_params = []
    frozen = 0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            frozen += param.numel()
            continue
        if name.startswith("model.visual."):
            raise ValueError(f"Unexpected trainable vision parameter: {name}")
        if name not in decay:
            other_params.append(param)
            continue
        decay_params.append(param)
        if len(groups) >= len(DECAY_GROUPS):
            raise ValueError(f"Unexpected decay parameter: {name}")
        last, expected = DECAY_GROUPS[len(groups)]
        if name == last:
            if sum(value.numel() for value in decay_params) != expected:
                raise ValueError(f"Parameter group changed at {name}")
            groups.append({"params": decay_params, "weight_decay": args.weight_decay})
            decay_params = []
    if (len(groups) != len(DECAY_GROUPS) or decay_params or frozen != 576_388_336
            or sum(value.numel() for value in other_params) != 308_224):
        raise ValueError("The SFT model does not match the recorded optimizer partition")
    groups.append({"params": other_params, "weight_decay": 0.0})
    return AdamW(
        groups, lr=args.learning_rate, betas=(args.adam_beta1, args.adam_beta2), eps=args.adam_epsilon,
    ), None


optimizers_map["aed_arm_e_adamw"] = create_optimizer
