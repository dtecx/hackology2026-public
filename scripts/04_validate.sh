#!/usr/bin/env bash
set -euo pipefail

# ShelfSight local validation pipeline for Oleh.
#
# Usage from repo root:
#   WEIGHTS=runs/detect/train/weights/best.pt DATA=data/yolo_custom/data.yaml bash scripts/04_validate.sh
#
# This script does not train the model.
# It only evaluates an existing YOLO weights file and generates reports.

WEIGHTS="${WEIGHTS:-runs/detect/train/weights/best.pt}"
DATA="${DATA:-data/yolo_custom/data.yaml}"
TAXONOMY="${TAXONOMY:-taxonomy.json}"

CONF="${CONF:-0.25}"
IOU="${IOU:-0.70}"
IMGSZ="${IMGSZ:-1280}"
BATCH="${BATCH:-8}"
DEVICE="${DEVICE:-0}"
MAX_DET="${MAX_DET:-1000}"

TOP_N="${TOP_N:-15}"
QUAL_K="${QUAL_K:-24}"

REPORTS_DIR="${REPORTS_DIR:-reports}"
FIGURES_DIR="${FIGURES_DIR:-${REPORTS_DIR}/figures}"

PREDICTIONS="${PREDICTIONS:-${REPORTS_DIR}/val_predictions.json}"
GROUND_TRUTH="${GROUND_TRUTH:-${REPORTS_DIR}/val_ground_truth.json}"
METRICS="${METRICS:-${REPORTS_DIR}/local_metrics.json}"
ERROR_MD="${ERROR_MD:-${REPORTS_DIR}/error_analysis.md}"
CLASS_CSV="${CLASS_CSV:-${REPORTS_DIR}/class_level.csv}"

mkdir -p "${REPORTS_DIR}" "${FIGURES_DIR}"

echo "[04_validate] Starting local validation"
echo "[04_validate] weights:  ${WEIGHTS}"
echo "[04_validate] data:     ${DATA}"
echo "[04_validate] taxonomy: ${TAXONOMY}"
echo "[04_validate] reports:  ${REPORTS_DIR}"

uv run python src/shelfsight/evaluation/local_score.py \
  --weights "${WEIGHTS}" \
  --data "${DATA}" \
  --taxonomy "${TAXONOMY}" \
  --predictions "${PREDICTIONS}" \
  --ground-truth "${GROUND_TRUTH}" \
  --out-json "${METRICS}" \
  --conf "${CONF}" \
  --iou "${IOU}" \
  --imgsz "${IMGSZ}" \
  --batch "${BATCH}" \
  --device "${DEVICE}" \
  --max-det "${MAX_DET}"

uv run python src/shelfsight/evaluation/error_analysis.py \
  --predictions "${PREDICTIONS}" \
  --ground-truth "${GROUND_TRUTH}" \
  --metrics "${METRICS}" \
  --out-md "${ERROR_MD}" \
  --out-csv "${CLASS_CSV}" \
  --figures-dir "${FIGURES_DIR}" \
  --top-n "${TOP_N}"

uv run python src/shelfsight/evaluation/visualize_predictions.py \
  --predictions "${PREDICTIONS}" \
  --ground-truth "${GROUND_TRUTH}" \
  --out-dir "${FIGURES_DIR}/qualitative" \
  --k "${QUAL_K}"

echo "[04_validate] Done"
echo "[04_validate] metrics: ${METRICS}"
echo "[04_validate] summary: ${ERROR_MD}"
echo "[04_validate] figures: ${FIGURES_DIR}"
