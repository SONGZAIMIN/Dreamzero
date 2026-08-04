#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ENV_FILE=${1:-"$PROJECT_ROOT/reproduce.env"}
if [[ ! -f "$ENV_FILE" ]]; then
  echo "Missing $ENV_FILE. Copy reproduce.env.example to reproduce.env and edit paths." >&2
  exit 2
fi
set -a
source "$ENV_FILE"
set +a

: "${DREAMZERO_ENV:=dreamzero-inha}"
: "${WORKSPACE_ROOT:?WORKSPACE_ROOT must be set}"
: "${UPSTREAM_DIR:=$WORKSPACE_ROOT/dreamzero_upstream}"
: "${BASE_CHECKPOINT:=$WORKSPACE_ROOT/checkpoints/DreamZero-AgiBot}"

UPSTREAM_URL=https://github.com/dreamzero0/dreamzero.git
UPSTREAM_COMMIT=ab790c198fbce33503358efbbd4187ce9a89adf3

command -v conda >/dev/null || { echo "conda is required" >&2; exit 3; }
command -v git >/dev/null || { echo "git is required" >&2; exit 3; }
mkdir -p "$WORKSPACE_ROOT" "$(dirname "$BASE_CHECKPOINT")"

if ! conda env list | awk '{print $1}' | grep -Fxq "$DREAMZERO_ENV"; then
  conda create -y -n "$DREAMZERO_ENV" python=3.11
fi

if [[ ! -e "$UPSTREAM_DIR" ]]; then
  git clone "$UPSTREAM_URL" "$UPSTREAM_DIR"
  git -C "$UPSTREAM_DIR" checkout "$UPSTREAM_COMMIT"
elif [[ -d "$UPSTREAM_DIR/.git" ]]; then
  actual=$(git -C "$UPSTREAM_DIR" rev-parse HEAD)
  if [[ "$actual" != "$UPSTREAM_COMMIT" ]]; then
    echo "$UPSTREAM_DIR exists at $actual; expected $UPSTREAM_COMMIT. Refusing to modify it." >&2
    exit 4
  fi
else
  echo "$UPSTREAM_DIR exists but is not a Git checkout. Refusing to overwrite it." >&2
  exit 4
fi

conda run -n "$DREAMZERO_ENV" python -m pip install --upgrade pip setuptools wheel
conda run -n "$DREAMZERO_ENV" python -m pip install -e "$UPSTREAM_DIR" \
  --extra-index-url https://download.pytorch.org/whl/cu129
conda run -n "$DREAMZERO_ENV" python -m pip install -e "$PROJECT_ROOT" \
  pytest pyarrow accelerate

if ! conda run -n "$DREAMZERO_ENV" python -c 'import flash_attn' >/dev/null 2>&1; then
  env MAX_JOBS="${MAX_JOBS:-8}" conda run -n "$DREAMZERO_ENV" \
    python -m pip install --no-build-isolation flash-attn==2.8.3.post1
fi

if [[ ! -f "$BASE_CHECKPOINT/config.json" ]]; then
  conda run -n "$DREAMZERO_ENV" hf download GEAR-Dreams/DreamZero-AgiBot \
    --repo-type model --local-dir "$BASE_CHECKPOINT"
fi

CUDA_VISIBLE_DEVICES='' conda run -n "$DREAMZERO_ENV" python -m pytest -q "$PROJECT_ROOT/tests"
echo "Bootstrap complete. Upstream=$UPSTREAM_COMMIT checkpoint=$BASE_CHECKPOINT"
