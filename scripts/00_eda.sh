#!/usr/bin/env bash
set -euo pipefail

uv run python -m shelfsight.data.inspect_coco --annotations data/train/annotations.json
