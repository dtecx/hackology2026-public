#!/usr/bin/env bash
set -euo pipefail

COPY_IMAGES="${COPY_IMAGES:-0}"
ARGS=(
  --annotations data/train/annotations.json
  --images-dir data/train/images
  --output-root data
  --splits-dir data/splits
  --summary-output reports/dataset_preparation.json
)

if [[ "$COPY_IMAGES" == "1" ]]; then
  ARGS+=(--copy-images)
fi

uv run python -m shelfsight.data.prepare_datasets "${ARGS[@]}" "$@"
