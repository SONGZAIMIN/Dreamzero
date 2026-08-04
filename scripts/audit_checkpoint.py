#!/usr/bin/env python3
"""Audit a DreamZero checkpoint against a meta-device model structure.

This deliberately avoids the upstream ``from_pretrained`` implementation,
which materializes every checkpoint shard in one CPU dictionary and uses
``strict=False``.  Component bootstrap loads are suppressed because the full
DreamZero checkpoint already contains those parameters.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open

from groot.vla.model.dreamzero.base_vla import VLA, VLAConfig


def checkpoint_schema(checkpoint_dir: Path) -> dict[str, tuple[tuple[int, ...], str]]:
    index = json.loads((checkpoint_dir / "model.safetensors.index.json").read_text())
    schema: dict[str, tuple[tuple[int, ...], str]] = {}
    for shard_name in sorted(set(index["weight_map"].values())):
        with safe_open(checkpoint_dir / shard_name, framework="pt", device="cpu") as shard:
            for key in shard.keys():
                tensor = shard.get_slice(key)
                if key in schema:
                    raise RuntimeError(f"duplicate checkpoint key: {key}")
                schema[key] = (tuple(tensor.get_shape()), str(tensor.get_dtype()))
    if set(schema) != set(index["weight_map"]):
        raise RuntimeError("checkpoint shard keys do not match weight_map")
    return schema


def build_meta_model(checkpoint_dir: Path, inha_temporal_override: bool = False) -> VLA:
    raw_config = json.loads((checkpoint_dir / "config.json").read_text())
    if inha_temporal_override:
        # Runtime topology scalars only; no checkpoint tensor shapes change.
        # INHA has two future latent blocks and eight commands per block.
        raw_config["action_horizon"] = 16
        head = raw_config["action_head_cfg"]["config"]
        head["action_horizon"] = 16
        head["num_frames"] = 17
        head["num_frame_per_block"] = 2
        head["diffusion_model_cfg"]["num_frame_per_block"] = 2
        head["diffusion_model_cfg"]["num_action_per_block"] = 8
        head["diffusion_model_cfg"]["num_state_per_block"] = 1
        head["diffusion_model_cfg"]["frame_seqlen"] = 640
    config = VLAConfig(**raw_config)
    # The full checkpoint owns all component weights. Avoid downloads and
    # bootstrap load_state_dict calls while constructing the shape-only model.
    with ExitStack() as stack:
        stack.enter_context(
            patch(
                "groot.vla.model.dreamzero.action_head.wan_flow_matching_action_tf.ensure_file",
                return_value="/dev/null",
            )
        )
        stack.enter_context(patch("torch.load", return_value={}))
        stack.enter_context(
            patch.object(
                torch.nn.Module,
                "load_state_dict",
                return_value=torch.nn.modules.module._IncompatibleKeys([], []),
            )
        )
        with torch.device("meta"):
            model = VLA(config)
    return model


def meta_model_schema(checkpoint_dir: Path) -> dict[str, tuple[tuple[int, ...], str]]:
    model = build_meta_model(checkpoint_dir)
    return {
        key: (tuple(value.shape), str(value.dtype).removeprefix("torch."))
        for key, value in model.state_dict().items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    checkpoint = checkpoint_schema(args.checkpoint_dir)
    model = meta_model_schema(args.checkpoint_dir)

    # Released LoRA checkpoints sometimes wrap base weights in ``base_layer``;
    # upstream removes this segment before loading.
    normalized_checkpoint = {key.replace(".base_layer.", "."): value for key, value in checkpoint.items()}
    collisions = len(normalized_checkpoint) != len(checkpoint)
    missing = sorted(set(model) - set(normalized_checkpoint))
    unexpected = sorted(set(normalized_checkpoint) - set(model))
    shape_mismatch = sorted(
        key
        for key in set(model) & set(normalized_checkpoint)
        if model[key][0] != normalized_checkpoint[key][0]
    )
    dtype_counts = Counter(dtype for _, dtype in checkpoint.values())
    parameter_count = sum(torch.tensor(shape).prod().item() for shape, _ in checkpoint.values())

    report = {
        "checkpoint_dir": str(args.checkpoint_dir.resolve()),
        "checkpoint_keys": len(checkpoint),
        "model_keys": len(model),
        "parameter_count": int(parameter_count),
        "checkpoint_dtype_counts": dict(sorted(dtype_counts.items())),
        "base_layer_normalization_collision": collisions,
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "shape_mismatches": {
            key: {"model": model[key], "checkpoint": normalized_checkpoint[key]}
            for key in shape_mismatch
        },
        "strict_schema_match": not collisions and not missing and not unexpected and not shape_mismatch,
    }
    rendered = json.dumps(report, indent=2, sort_keys=True)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n")
    if not report["strict_schema_match"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
