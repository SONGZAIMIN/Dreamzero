#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ENV_FILE=${1:-"$PROJECT_ROOT/reproduce.env"}
[[ -f "$ENV_FILE" ]] || { echo "Missing $ENV_FILE" >&2; exit 2; }
set -a
source "$ENV_FILE"
set +a

: "${DREAMZERO_ENV:=dreamzero-inha}"
: "${TRAIN_ROOT:?TRAIN_ROOT must be set}"
: "${BASE_CHECKPOINT:?BASE_CHECKPOINT must be set}"
: "${OUTPUT_DIR:?OUTPUT_DIR must be set}"
: "${REPORT_DIR:?REPORT_DIR must be set}"
: "${CUDA_VISIBLE_DEVICES:=0}"
: "${TRAIN_STEPS:=30000}"
: "${SEED:=1140}"
: "${NUM_WORKERS:=4}"
: "${CHECKPOINT_INTERVAL:=250}"

if [[ "$CUDA_VISIBLE_DEVICES" != 0 ]]; then
  echo "This validated production recipe requires CUDA_VISIBLE_DEVICES=0." >&2
  exit 3
fi
[[ -d "$TRAIN_ROOT" ]] || { echo "Missing TRAIN_ROOT=$TRAIN_ROOT" >&2; exit 4; }
[[ -f "$BASE_CHECKPOINT/config.json" ]] || { echo "Invalid BASE_CHECKPOINT=$BASE_CHECKPOINT" >&2; exit 4; }
mkdir -p "$REPORT_DIR"
MANIFEST="$REPORT_DIR/train_episode_manifest.json"
STATISTICS="$REPORT_DIR/train_action_statistics.json"

if [[ ! -f "$MANIFEST" || ! -f "$STATISTICS" ]]; then
  conda run -n "$DREAMZERO_ENV" python "$PROJECT_ROOT/scripts/build_train_manifest.py" \
    --root "$TRAIN_ROOT" --manifest "$MANIFEST" --statistics "$STATISTICS" \
    --seed dreamzero-inha-v0 --val-percent 5
fi

if [[ -e "$OUTPUT_DIR" ]]; then
  echo "OUTPUT_DIR already exists: $OUTPUT_DIR" >&2
  echo "Refusing to overwrite. Set a new OUTPUT_DIR, or use the explicit --resume command." >&2
  exit 5
fi

CUDA_VISIBLE_DEVICES=0 conda run -n "$DREAMZERO_ENV" \
  python "$PROJECT_ROOT/scripts/train_pad_production.py" "$BASE_CHECKPOINT" \
  --manifest "$MANIFEST" --statistics "$STATISTICS" --train-root "$TRAIN_ROOT" \
  --output-dir "$OUTPUT_DIR" --report "$REPORT_DIR/dreamzero_so100_officialpad_loss32_v1.json" \
  --steps "$TRAIN_STEPS" --lr 1e-4 --warmup 50 --weight-decay 0.01 \
  --grad-clip 1.0 --seed "$SEED" --num-workers "$NUM_WORKERS" \
  --prefetch-factor 2 --checkpoint-interval "$CHECKPOINT_INTERVAL"
