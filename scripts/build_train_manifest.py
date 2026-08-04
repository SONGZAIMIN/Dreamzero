#!/usr/bin/env python3
"""Freeze INHA episode splits and compute action statistics from train only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def format_path(template: str, episode: int, chunk_size: int, video_key: str | None = None) -> str:
    values = {
        "episode_index": episode,
        "episode_chunk": episode // chunk_size,
        "video_key": video_key,
    }
    return template.format(**values)


def split_for(sample_id: str, seed: str, val_percent: int) -> str:
    digest = hashlib.sha256(f"{seed}:{sample_id}".encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") % 100
    return "val" if bucket < val_percent else "train"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--statistics", type=Path, required=True)
    parser.add_argument("--seed", default="dreamzero-inha-v0")
    parser.add_argument("--val-percent", type=int, default=5)
    args = parser.parse_args()

    entries = []
    excluded = []
    train_actions = []
    for info_path in sorted(args.root.glob("**/meta/info.json")):
        dataset_dir = info_path.parent.parent
        dataset_id = str(dataset_dir.relative_to(args.root))
        info = json.loads(info_path.read_text())
        fps = int(info["fps"])
        if fps != 6:
            excluded.append({"dataset": dataset_id, "fps": fps, "reason": "V0 requires native 6 fps; no implicit resampling"})
            continue
        video_keys = sorted(key for key, feature in info["features"].items() if feature.get("dtype") == "video")
        if len(video_keys) != 1:
            raise RuntimeError(f"{dataset_id}: expected exactly one selected video key, got {video_keys}")
        video_key = video_keys[0]
        episodes = [json.loads(line) for line in (dataset_dir / "meta/episodes.jsonl").read_text().splitlines()]
        chunk_size = int(info.get("chunks_size", 1000))
        for episode in episodes:
            episode_index = int(episode["episode_index"])
            sample_id = f"{dataset_id}/episode_{episode_index:06d}"
            split = split_for(sample_id, args.seed, args.val_percent)
            data_rel = format_path(info["data_path"], episode_index, chunk_size)
            video_rel = format_path(info["video_path"], episode_index, chunk_size, video_key)
            entry = {
                "sample_id": sample_id,
                "dataset": dataset_id,
                "episode_index": episode_index,
                "length": int(episode["length"]),
                "fps": fps,
                "camera_key": video_key,
                "data_path": str((dataset_dir / data_rel).relative_to(args.root)),
                "video_path": str((dataset_dir / video_rel).relative_to(args.root)),
                "split": split,
            }
            entries.append(entry)
            if split == "train":
                table = pd.read_parquet(args.root / entry["data_path"], columns=["action"])
                action = np.stack(table["action"].to_numpy()).astype(np.float32)
                if action.ndim != 2 or action.shape[1] != 6 or not np.isfinite(action).all():
                    raise RuntimeError(f"invalid action array in {entry['data_path']}: {action.shape}")
                train_actions.append(action)

    values = np.concatenate(train_actions, axis=0).astype(np.float64)
    stats = {
        "source": "fixed train episodes only; eval excluded",
        "manifest": str(args.manifest.resolve()),
        "split_seed": args.seed,
        "excluded_datasets": excluded,
        "count": int(values.shape[0]),
        "action_dim": int(values.shape[1]),
        "q01": np.quantile(values, 0.01, axis=0).tolist(),
        "q99": np.quantile(values, 0.99, axis=0).tolist(),
        "min": values.min(axis=0).tolist(),
        "max": values.max(axis=0).tolist(),
        "mean": values.mean(axis=0).tolist(),
        "std": values.std(axis=0).tolist(),
        "normalization": {
            "name": "bounded_q01_q99",
            "forward": "clip raw to [q01,q99], affine q01->-1 and q99->+1",
            "degenerate_dimension": "normalized value 0; inverse value q01",
        },
    }
    manifest = {
        "root": str(args.root.resolve()),
        "split_seed": args.seed,
        "val_percent_hash_rule": args.val_percent,
        "eval_used": False,
        "excluded_datasets": excluded,
        "counts": {
            "train_episodes": sum(x["split"] == "train" for x in entries),
            "val_episodes": sum(x["split"] == "val" for x in entries),
            "total_included_episodes": len(entries),
        },
        "episodes": entries,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.statistics.parent.mkdir(parents=True, exist_ok=True)
    manifest_text = json.dumps(manifest, indent=2) + "\n"
    args.manifest.write_text(manifest_text)
    stats["manifest_sha256"] = hashlib.sha256(manifest_text.encode()).hexdigest()
    args.statistics.write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps({"manifest_counts": manifest["counts"], "statistics": stats}, indent=2))


if __name__ == "__main__":
    main()
