#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ENV_FILE=${1:-"$PROJECT_ROOT/reproduce.env"}
CHECKPOINT=${2:-}
[[ -f "$ENV_FILE" ]] || { echo "Missing $ENV_FILE" >&2; exit 2; }
[[ -n "$CHECKPOINT" && -f "$CHECKPOINT" ]] || {
  echo "Usage: $0 [reproduce.env] /path/to/corrected-step.pt" >&2; exit 2;
}
set -a
source "$ENV_FILE"
set +a

: "${DREAMZERO_ENV:=dreamzero-inha}"
: "${EVAL_ROOT:?EVAL_ROOT must be set}"
: "${BASE_CHECKPOINT:?BASE_CHECKPOINT must be set}"
: "${OUTPUT_DIR:?OUTPUT_DIR must be set}"
: "${REPORT_DIR:?REPORT_DIR must be set}"
: "${INFERENCE_STEPS:=16}"
: "${SEED:=1140}"

STATISTICS="$REPORT_DIR/train_action_statistics.json"
[[ -f "$STATISTICS" ]] || { echo "Missing TRAIN-only statistics: $STATISTICS" >&2; exit 4; }
[[ -d "$EVAL_ROOT/images" && -d "$EVAL_ROOT/actions" ]] || {
  echo "EVAL_ROOT must contain images/ and actions/" >&2; exit 4;
}
INFERENCE_DIR="${OUTPUT_DIR}_submission/videos"
INFERENCE_REPORT="${OUTPUT_DIR}_submission/inference_manifest.json"

CUDA_VISIBLE_DEVICES=0 conda run -n "$DREAMZERO_ENV" \
  python "$PROJECT_ROOT/scripts/generate_eval_submission.py" "$BASE_CHECKPOINT" \
  --adapted "$CHECKPOINT" --statistics "$STATISTICS" --eval-root "$EVAL_ROOT" \
  --output-dir "$INFERENCE_DIR" --report "$INFERENCE_REPORT" \
  --steps "$INFERENCE_STEPS" --seed "$SEED"
