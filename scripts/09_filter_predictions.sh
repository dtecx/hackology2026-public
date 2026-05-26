#!/usr/bin/env bash
set -euo pipefail

INPUT_PATH="${INPUT_PATH:-/tmp/shelfsight_sample_predictions.json}"
OUTPUT_PATH="${OUTPUT_PATH:-submissions/predictions_filtered.json}"
MIN_SCORE="${MIN_SCORE:-0.01}"
MAX_PER_IMAGE="${MAX_PER_IMAGE:-300}"
NMS_IOU="${NMS_IOU:-}"

args=(
  --input "${INPUT_PATH}"
  --output "${OUTPUT_PATH}"
  --min-score "${MIN_SCORE}"
  --max-per-image "${MAX_PER_IMAGE}"
)

if [[ -n "${NMS_IOU}" ]]; then
  args+=(--nms-iou "${NMS_IOU}")
fi

uv run python -m shelfsight.inference.filter_predictions "${args[@]}"
