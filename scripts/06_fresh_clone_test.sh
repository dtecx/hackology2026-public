#!/usr/bin/env bash
set -euo pipefail

INPUT_DIR="${INPUT_DIR:-examples/sample_input}"
OUTPUT_PATH="${OUTPUT_PATH:-/tmp/shelfsight_smoke_predictions.json}"

SECONDS=0

uv sync --locked
SHELFSIGHT_SKIP_MODEL="${SHELFSIGHT_SKIP_MODEL:-1}" uv run python predict.py --input "${INPUT_DIR}" --output "${OUTPUT_PATH}"
uv run python -m shelfsight.inference.validate_predictions --predictions "${OUTPUT_PATH}" --input "${INPUT_DIR}"

echo "fresh-clone smoke completed in ${SECONDS}s"
