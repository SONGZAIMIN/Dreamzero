from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F

TARGET_HEIGHT = 320
TARGET_WIDTH = 512
BASELINE_PAD_VERSION = "baseline_full_frame_pad_v1"
LEGACY_CROP_VERSION = "legacy_center_crop_v1"


@dataclass(frozen=True)
class GeometrySpec:
    source_height: int
    source_width: int
    resized_height: int
    resized_width: int
    pad_top: int
    pad_bottom: int
    pad_left: int
    pad_right: int
    target_height: int = TARGET_HEIGHT
    target_width: int = TARGET_WIDTH
    interpolation: str = "bilinear"
    align_corners: bool = False
    pad_value_before_normalization: float = 0.0
    version: str = BASELINE_PAD_VERSION

    def as_dict(self) -> dict:
        return asdict(self)


def baseline_geometry_spec(source_height: int, source_width: int,
                           target_height: int = TARGET_HEIGHT,
                           target_width: int = TARGET_WIDTH) -> GeometrySpec:
    if min(source_height, source_width, target_height, target_width) <= 0:
        raise ValueError("spatial dimensions must be positive")
    scale = min(target_height / source_height, target_width / source_width)
    resized_height = max(1, round(source_height * scale))
    resized_width = max(1, round(source_width * scale))
    pad_top = (target_height - resized_height) // 2
    pad_bottom = target_height - resized_height - pad_top
    pad_left = (target_width - resized_width) // 2
    pad_right = target_width - resized_width - pad_left
    return GeometrySpec(source_height, source_width, resized_height, resized_width,
                        pad_top, pad_bottom, pad_left, pad_right,
                        target_height, target_width)


def preprocess_rgb_video(video_thwc: np.ndarray,
                         target_height: int = TARGET_HEIGHT,
                         target_width: int = TARGET_WIDTH) -> torch.Tensor:
    """Baseline-identical full-frame geometry; returns normalized C,T,H,W."""
    if video_thwc.ndim != 4 or video_thwc.shape[-1] != 3:
        raise ValueError(f"expected T,H,W,3 RGB video, got {video_thwc.shape}")
    if video_thwc.dtype != np.uint8:
        raise ValueError(f"expected uint8 RGB video, got {video_thwc.dtype}")
    _, source_height, source_width, _ = video_thwc.shape
    spec = baseline_geometry_spec(source_height, source_width, target_height, target_width)
    video = torch.from_numpy(np.ascontiguousarray(video_thwc)).float().permute(0, 3, 1, 2) / 255.0
    video = F.interpolate(video, size=(spec.resized_height, spec.resized_width),
                          mode="bilinear", align_corners=False)
    video = F.pad(video, (spec.pad_left, spec.pad_right, spec.pad_top, spec.pad_bottom),
                  value=spec.pad_value_before_normalization)
    if video.shape[-2:] != (target_height, target_width):
        raise RuntimeError(f"geometry contract failed: {video.shape}")
    return ((video - 0.5) * 2.0).permute(1, 0, 2, 3).contiguous()


def preprocess_rgb_frame(frame_hwc: np.ndarray,
                         target_height: int = TARGET_HEIGHT,
                         target_width: int = TARGET_WIDTH) -> torch.Tensor:
    if frame_hwc.ndim != 3 or frame_hwc.shape[-1] != 3:
        raise ValueError(f"expected H,W,3 RGB frame, got {frame_hwc.shape}")
    return preprocess_rgb_video(frame_hwc[None], target_height, target_width)


def legacy_center_crop_resize_rgb(rgb: np.ndarray,
                                  target_hw: tuple[int, int] = (TARGET_HEIGHT, TARGET_WIDTH)) -> np.ndarray:
    """Frozen old experiment geometry; never used by the new pad experiment."""
    import cv2
    th, tw = target_hw
    h, w = rgb.shape[:2]
    target, source = tw / th, w / h
    if source > target:
        crop_w = max(1, round(h * target)); left = (w - crop_w) // 2; rgb = rgb[:, left:left + crop_w]
    elif source < target:
        crop_h = max(1, round(w / target)); top = (h - crop_h) // 2; rgb = rgb[top:top + crop_h]
    return cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
