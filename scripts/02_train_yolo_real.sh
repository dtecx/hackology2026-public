#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-yolo11n.pt}"
DATA="${DATA:-data/yolo_custom/data.yaml}"
IMGSZ="${IMGSZ:-640}"
EPOCHS="${EPOCHS:-5}"
BATCH="${BATCH:--1}"
WORKERS="${WORKERS:-4}"
PATIENCE="${PATIENCE:-10}"
PROJECT="${PROJECT:-runs}"
NAME="${NAME:-baseline_yolo_real}"
DEVICE="${DEVICE:-$(uv run python - <<'PY'
import torch

if torch.cuda.is_available():
    print("0")
elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    print("mps")
else:
    print("cpu")
PY
)}"

if [[ ! -f "$DATA" ]]; then
  echo "Missing YOLO data config: $DATA" >&2
  echo "Run scripts/01_prepare_data.sh first." >&2
  exit 1
fi

uv run yolo detect train \
  model="$MODEL" \
  data="$DATA" \
  imgsz="$IMGSZ" \
  epochs="$EPOCHS" \
  batch="$BATCH" \
  device="$DEVICE" \
  workers="$WORKERS" \
  patience="$PATIENCE" \
  project="$PROJECT" \
  name="$NAME"
