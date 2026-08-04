# Data layout

The repository does not distribute competition data. Configure absolute paths in
`reproduce.env`.

## TRAIN

TRAIN must use the LeRobot-style metadata referenced by `meta/info.json`:

```text
TRAIN_ROOT/
  dataset_name/
    meta/info.json
    meta/episodes.jsonl
    data/.../episode_XXXXXX.parquet
    videos/.../episode_XXXXXX.mp4
```

Requirements:

- native FPS is 6;
- exactly one selected video feature exists per included dataset;
- parquet contains `frame_index` and six-dimensional `action` columns;
- included episodes have at least 17 RGB frames;
- TRAIN paths must not contain an EVAL/test split;
- q01/q99 and all other fitted statistics are generated from the hashed TRAIN
  split only.

## EVAL

EVAL is read only by final inference:

```text
EVAL_ROOT/
  images/sample_000000.png
  actions/sample_000000.npy
  ...
```

Every action array must have shape `(16, 6)`. The condition image receives the
same full-frame aspect-ratio resize and centered horizontal zero padding as TRAIN.

Do not use EVAL to build statistics, validate, tune, adapt, or select checkpoints.
Run the unmodified official submission kit only after all final MP4 files have
been generated and fixed.
