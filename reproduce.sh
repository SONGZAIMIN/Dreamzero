#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
COMMAND=${1:-}
ENV_FILE=${2:-"$ROOT/reproduce.env"}
case "$COMMAND" in
  setup) exec bash "$ROOT/scripts/bootstrap_reproduction.sh" "$ENV_FILE" ;;
  train) exec bash "$ROOT/scripts/run_corrected_30k.sh" "$ENV_FILE" ;;
  infer)
    CHECKPOINT=${3:-}
    exec bash "$ROOT/scripts/run_corrected_inference.sh" "$ENV_FILE" "$CHECKPOINT"
    ;;
  all)
    bash "$ROOT/scripts/bootstrap_reproduction.sh" "$ENV_FILE"
    exec bash "$ROOT/scripts/run_corrected_30k.sh" "$ENV_FILE"
    ;;
  *)
    echo "Usage: $0 {setup|train|all} [reproduce.env]" >&2
    echo "       $0 infer [reproduce.env] /path/to/corrected-step.pt" >&2
    exit 2
    ;;
esac
