#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-yolo11n.pt}"
PRETRAIN_DATA="${PRETRAIN_DATA:-data/yolo_synthetic/data.yaml}"
FINETUNE_DATA="${FINETUNE_DATA:-data/yolo_custom/data.yaml}"
IMGSZ="${IMGSZ:-640}"
SYNTH_EPOCHS="${SYNTH_EPOCHS:-5}"
FINETUNE_EPOCHS="${FINETUNE_EPOCHS:-10}"
BATCH="${BATCH:--1}"
WORKERS="${WORKERS:-4}"
PATIENCE="${PATIENCE:-10}"
PROJECT="${PROJECT:-runs}"
SYNTH_NAME="${SYNTH_NAME:-yolo_synth_pretrain}"
FINETUNE_NAME="${FINETUNE_NAME:-yolo_synth_to_real}"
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

for data_config in "$PRETRAIN_DATA" "$FINETUNE_DATA"; do
  if [[ ! -f "$data_config" ]]; then
    echo "Missing YOLO data config: $data_config" >&2
    echo "Run scripts/01_prepare_data.sh first." >&2
    exit 1
  fi
done

uv run yolo detect train \
  model="$MODEL" \
  data="$PRETRAIN_DATA" \
  imgsz="$IMGSZ" \
  epochs="$SYNTH_EPOCHS" \
  batch="$BATCH" \
  device="$DEVICE" \
  workers="$WORKERS" \
  patience="$PATIENCE" \
  project="$PROJECT" \
  name="$SYNTH_NAME"

PRETRAIN_WEIGHTS="$(find runs -path "*/${SYNTH_NAME}*/weights/best.pt" -print | sort | tail -n 1)"
if [[ -z "$PRETRAIN_WEIGHTS" ]]; then
  echo "Could not find pretrain best.pt for run name: $SYNTH_NAME" >&2
  exit 1
fi

uv run yolo detect train \
  model="$PRETRAIN_WEIGHTS" \
  data="$FINETUNE_DATA" \
  imgsz="$IMGSZ" \
  epochs="$FINETUNE_EPOCHS" \
  batch="$BATCH" \
  device="$DEVICE" \
  workers="$WORKERS" \
  patience="$PATIENCE" \
  project="$PROJECT" \
  name="$FINETUNE_NAME"

find runs -path "*/${FINETUNE_NAME}*/weights/best.pt" -print | sort | tail -n 1
