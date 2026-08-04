from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ActionQuantileNormalizer:
    q01: torch.Tensor
    q99: torch.Tensor

    def __post_init__(self) -> None:
        if self.q01.shape != self.q99.shape or self.q01.ndim != 1:
            raise ValueError("q01 and q99 must be same-shaped 1D tensors")

    def normalize(self, value: torch.Tensor) -> torch.Tensor:
        q01 = self.q01.to(device=value.device, dtype=value.dtype)
        q99 = self.q99.to(device=value.device, dtype=value.dtype)
        span = q99 - q01
        valid = span > 0
        safe_span = torch.where(valid, span, torch.ones_like(span))
        clipped = torch.minimum(torch.maximum(value, q01), q99)
        normalized = 2 * (clipped - q01) / safe_span - 1
        return torch.where(valid, normalized, torch.zeros_like(normalized))

    def denormalize(self, value: torch.Tensor) -> torch.Tensor:
        q01 = self.q01.to(device=value.device, dtype=value.dtype)
        q99 = self.q99.to(device=value.device, dtype=value.dtype)
        valid = q99 > q01
        denormalized = (value.clamp(-1, 1) + 1) * 0.5 * (q99 - q01) + q01
        return torch.where(valid, denormalized, q01.expand_as(denormalized))


def zero_pad_action(action: torch.Tensor, model_dim: int = 32) -> torch.Tensor:
    """Right-pad a real action vector to DreamZero's fixed maximum width."""
    input_dim = action.shape[-1]
    if input_dim > model_dim:
        raise ValueError(f"action dimension {input_dim} exceeds model dimension {model_dim}")
    padded = action.new_zeros(*action.shape[:-1], model_dim)
    padded[..., :input_dim] = action
    return padded
