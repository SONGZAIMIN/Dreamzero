from __future__ import annotations
import math
import torch
from torch import nn

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 4, alpha: int = 4) -> None:
        super().__init__()
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank
        self.lora_A = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device, dtype=base.weight.dtype)
        self.lora_B = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device, dtype=base.weight.dtype)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        self.base.requires_grad_(False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.base(value) + self.lora_B(self.lora_A(value)) * self.scale


def inject_verified_l2(model: nn.Module, rank: int = 4, alpha: int = 4) -> list[str]:
    if rank != 4 or alpha != 4:
        raise ValueError("Phase 3 verified L2 requires rank=4 and alpha=4")
    targets: list[str] = []
    for block_index, block in enumerate(model.blocks):
        for projection in ("q", "k", "v", "o"):
            base = getattr(block.self_attn, projection)
            if not isinstance(base, nn.Linear):
                raise TypeError(f"unexpected target {block_index}.{projection}: {type(base)}")
            setattr(block.self_attn, projection, LoRALinear(base, rank, alpha))
            targets.append(f"blocks.{block_index}.self_attn.{projection}")
    if len(targets) != 160:
        raise RuntimeError(f"expected 160 verified L2 targets, got {len(targets)}")
    return targets


def set_phase3_trainable(model: nn.Module) -> dict:
    model.requires_grad_(False)
    targets = inject_verified_l2(model.action_head.model, 4, 4)
    model.action_head.model.action_encoder.W1.requires_grad_(True)
    lora_params = sum(p.numel() for n,p in model.named_parameters() if p.requires_grad and ("lora_A" in n or "lora_B" in n))
    action_projection_params = sum(p.numel() for p in model.action_head.model.action_encoder.W1.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    trainable = lora_params + action_projection_params
    unexpected = [n for n,p in model.named_parameters() if p.requires_grad and "action_encoder.W1" not in n and "lora_" not in n]
    if unexpected:
        raise RuntimeError(f"unexpected trainable backbone parameters: {unexpected[:10]}")
    return {"targets":targets,"total_params":total,"frozen_params":total-trainable,
            "lora_params":lora_params,"action_projection_params":action_projection_params,
            "trainable_params":trainable,"trainable_percent":100*trainable/total}
