#!/usr/bin/env bash
set -euo pipefail

INPUT_DIR="${INPUT_DIR:-examples/sample_input}"
OUTPUT_PATH="${OUTPUT_PATH:-/tmp/shelfsight_release_check_predictions.json}"
if [[ -z "${CONFIG_PATH+x}" ]]; then
  CONFIG_PATH="configs/inference_best.yaml"
fi

SECONDS=0

uv sync --locked
uv run pytest

if [[ -n "${CONFIG_PATH}" && -f "${CONFIG_PATH}" ]]; then
  eval "$(uv run python -m shelfsight.inference.config --config "${CONFIG_PATH}")"
fi

SHELFSIGHT_SKIP_MODEL="${SHELFSIGHT_SKIP_MODEL:-1}" uv run python predict.py --input "${INPUT_DIR}" --output "${OUTPUT_PATH}"
uv run python -m shelfsight.inference.validate_predictions --predictions "${OUTPUT_PATH}" --input "${INPUT_DIR}"

echo "final submission check completed in ${SECONDS}s"
echo "validated predictions: ${OUTPUT_PATH}"
