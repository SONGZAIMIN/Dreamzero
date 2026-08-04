from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class INHATemporalContract:
    """One condition plus sixteen future targets in Wan's causal representation."""

    condition_frames: int = 1
    future_target_frames: int = 16
    submitted_frames: int = 16
    action_horizon: int = 16
    action_dim: int = 6
    internal_rgb_frames: int = 17
    latent_frames: int = 5
    condition_latents: int = 1
    future_latents: int = 4
    latent_frames_per_block: int = 2
    future_blocks: int = 2
    actions_per_block: int = 8

    def validate(self) -> None:
        assert self.internal_rgb_frames == 1 + 4 * (self.latent_frames - 1)
        assert self.future_latents == self.latent_frames - self.condition_latents
        assert self.future_latents == self.future_blocks * self.latent_frames_per_block
        assert self.action_horizon == self.future_blocks * self.actions_per_block

    def join_condition_and_targets(self, condition: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Build the joint training trajectory; layout is B,C,T,H,W."""
        self.validate()
        if condition.ndim != 5 or condition.shape[2] != self.condition_frames:
            raise ValueError(f"expected B,C,{self.condition_frames},H,W condition, got {tuple(condition.shape)}")
        if targets.ndim != 5 or targets.shape[2] != self.future_target_frames:
            raise ValueError(f"expected B,C,{self.future_target_frames},H,W targets, got {tuple(targets.shape)}")
        if condition.shape[:2] + condition.shape[3:] != targets.shape[:2] + targets.shape[3:]:
            raise ValueError("condition and targets must match in batch/channel/spatial dimensions")
        return torch.cat((condition, targets), dim=2)

    def crop_decoded_for_submission(self, video: torch.Tensor) -> torch.Tensor:
        if video.ndim != 5 or video.shape[2] != self.internal_rgb_frames:
            raise ValueError(f"expected B,C,{self.internal_rgb_frames},H,W, got {tuple(video.shape)}")
        return video[:, :, self.condition_frames : self.condition_frames + self.submitted_frames]

    def group_actions(self, actions: torch.Tensor) -> torch.Tensor:
        if actions.ndim != 3 or tuple(actions.shape[1:]) != (self.action_horizon, self.action_dim):
            raise ValueError(f"expected B,{self.action_horizon},{self.action_dim}, got {tuple(actions.shape)}")
        return actions.reshape(actions.shape[0], self.future_blocks, self.actions_per_block, self.action_dim)
