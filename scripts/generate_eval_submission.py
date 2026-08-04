#!/usr/bin/env python3
"""Generate the 216 INHA evaluation videos from a production checkpoint."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import torch
from accelerate import load_checkpoint_and_dispatch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_checkpoint import build_meta_model
from dreamzero_inha.action import ActionQuantileNormalizer, zero_pad_action
from dreamzero_inha.lora import set_phase3_trainable
from dreamzero_inha.geometry import BASELINE_PAD_VERSION, preprocess_rgb_frame
from dreamzero_inha.runtime import initialize_runtime_tables, known_action_generate
from dreamzero_inha.video_io import save_h264_mp4


def paired_ids(eval_root: Path) -> list[str]:
    images = {path.stem for path in (eval_root / "images").glob("*.png")}
    actions = {path.stem for path in (eval_root / "actions").glob("*.npy")}
    result = sorted(images & actions)
    if len(result) != 216:
        raise RuntimeError(f"expected 216 paired eval samples, found {len(result)}")
    return result


def valid_video(path: Path) -> bool:
    cap = cv2.VideoCapture(str(path))
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    return frames == 16 and (height, width) == (320, 512) and abs(fps - 6.0) < 0.01


def load_condition(path: Path, device: torch.device) -> torch.Tensor:
    rgb = np.asarray(Image.open(path).convert("RGB"))
    return preprocess_rgb_frame(rgb).unsqueeze(0).to(device=device, dtype=torch.bfloat16)


def write_manifest(path: Path, manifest: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("--adapted", type=Path, required=True)
    parser.add_argument("--statistics", type=Path, required=True)
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1140)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            "exactly one GPU must be visible; set CUDA_VISIBLE_DEVICES to the selected GPU"
        )
    if args.steps <= 0:
        raise ValueError("--steps must be positive")

    sample_ids = paired_ids(args.eval_root)
    checkpoint = torch.load(args.adapted, map_location="cpu", weights_only=False)
    if checkpoint.get("format") != "dreamzero_inha_pad_official_action_v2":
        raise RuntimeError("unsupported adapted checkpoint format")
    statistics = json.loads(args.statistics.read_text())
    if checkpoint["normalization"]["manifest_sha256"] != statistics["manifest_sha256"]:
        raise RuntimeError("checkpoint/statistics identity mismatch")

    device = torch.device("cuda:0")
    model = build_meta_model(args.base, inha_temporal_override=True)
    model = load_checkpoint_and_dispatch(
        model,
        str(args.base),
        device_map={"": "cuda:0"},
        dtype=torch.bfloat16,
        offload_state_dict=True,
        strict=True,
    )
    head = model.action_head
    initialize_runtime_tables(head)
    set_phase3_trainable(model)
    named = dict(model.named_parameters())
    expected = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    if set(checkpoint["model_trainable"]) != expected:
        raise RuntimeError("adapted checkpoint trainable-key mismatch")
    with torch.no_grad():
        for name, value in checkpoint["model_trainable"].items():
            named[name].copy_(value.to(device=named[name].device, dtype=named[name].dtype))
    model.eval()
    normalizer = ActionQuantileNormalizer(
        torch.tensor(statistics["q01"]), torch.tensor(statistics["q99"])
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "RUNNING",
        "base": str(args.base.resolve()),
        "adapted": str(args.adapted.resolve()),
        "checkpoint_step": int(checkpoint["global_step"]),
        "eval_root": str(args.eval_root.resolve()),
        "output_dir": str(args.output_dir.resolve()),
        "inference_steps": args.steps,
        "seed": args.seed,
        "expected_samples": len(sample_ids),
        "completed": [],
        "skipped": [],
        "failed": [],
        "samples": {},
        "video_contract": {
            "frames": 16,
            "height": 320,
            "width": 512,
            "fps": 6,
            "condition_included": True,
            "codec": "h264/libx264",
            "pixel_format": "yuv420p",
            "condition_geometry": BASELINE_PAD_VERSION,
            "frame_selection": "condition frame + predicted future frames [0:15]",
        },
    }
    started = time.perf_counter()
    for index, sample_id in enumerate(sample_ids):
        output_path = args.output_dir / f"{sample_id}.mp4"
        if output_path.exists() and not args.overwrite and valid_video(output_path):
            manifest["skipped"].append(sample_id)
            write_manifest(args.report, manifest)
            continue
        sample_started = time.perf_counter()
        try:
            raw_array = np.load(args.eval_root / "actions" / f"{sample_id}.npy").astype(np.float32)
            if raw_array.shape != (16, 6) or not np.isfinite(raw_array).all():
                raise ValueError(f"invalid action array {raw_array.shape}")
            condition = load_condition(args.eval_root / "images" / f"{sample_id}.png", device)
            raw = torch.from_numpy(raw_array).unsqueeze(0).to(device=device, dtype=torch.bfloat16)
            action = zero_pad_action(normalizer.normalize(raw))
            future, _ = known_action_generate(
                head, condition, action, seed=args.seed + index, steps=args.steps
            )
            submission = torch.cat([condition, future[:, :, :15]], dim=2)
            if submission.shape != (1, 3, 16, 320, 512):
                raise RuntimeError(f"submission temporal contract failed: {submission.shape}")
            save_h264_mp4(submission, output_path, fps=6)
            if not valid_video(output_path):
                raise RuntimeError("written video failed the 16x320x512@6 contract")
            seconds = time.perf_counter() - sample_started
            manifest["completed"].append(sample_id)
            manifest["samples"][sample_id] = {
                "path": str(output_path.resolve()),
                "seed": args.seed + index,
                "seconds": seconds,
            }
            print(
                json.dumps(
                    {
                        "sample": index + 1,
                        "total": len(sample_ids),
                        "sample_id": sample_id,
                        "seconds": seconds,
                    }
                ),
                flush=True,
            )
            del condition, raw, action, future, submission
        except Exception as exc:
            manifest["failed"].append(
                {
                    "sample_id": sample_id,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
            )
            manifest["status"] = "FAIL"
            write_manifest(args.report, manifest)
            raise
        write_manifest(args.report, manifest)

    manifest["wall_seconds"] = time.perf_counter() - started
    manifest["video_count"] = len(list(args.output_dir.glob("sample_*.mp4")))
    manifest["status"] = "PASS" if manifest["video_count"] == 216 else "FAIL"
    write_manifest(args.report, manifest)
    if manifest["status"] != "PASS":
        raise SystemExit(1)
    print(json.dumps({key: value for key, value in manifest.items() if key != "samples"}, indent=2))


if __name__ == "__main__":
    main()
