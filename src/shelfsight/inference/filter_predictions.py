from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def filter_predictions(
    predictions: list[dict[str, Any]],
    min_score: float = 0.0,
    max_per_image: int | None = None,
    nms_iou: float | None = None,
) -> list[dict[str, Any]]:
    if not 0.0 <= min_score <= 1.0:
        raise ValueError("min_score must be in [0, 1]")
    if max_per_image is not None and max_per_image <= 0:
        raise ValueError("max_per_image must be positive")
    if nms_iou is not None and not 0.0 <= nms_iou <= 1.0:
        raise ValueError("nms_iou must be in [0, 1]")

    by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for prediction in predictions:
        if float(prediction["score"]) >= min_score:
            by_image[int(prediction["image_id"])].append(prediction)

    filtered: list[dict[str, Any]] = []
    for image_id in sorted(by_image):
        image_predictions = sorted(by_image[image_id], key=lambda item: float(item["score"]), reverse=True)
        if nms_iou is not None:
            image_predictions = _same_category_nms(image_predictions, iou_threshold=nms_iou)
        if max_per_image is not None:
            image_predictions = image_predictions[:max_per_image]
        filtered.extend(image_predictions)
    return filtered


def _same_category_nms(predictions: list[dict[str, Any]], iou_threshold: float) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for prediction in predictions:
        if any(
            prediction["category_id"] == existing["category_id"]
            and _iou_xywh(prediction["bbox"], existing["bbox"]) >= iou_threshold
            for existing in kept
        ):
            continue
        kept.append(prediction)
    return kept


def _iou_xywh(first: list[float], second: list[float]) -> float:
    ax, ay, aw, ah = [float(value) for value in first]
    bx, by, bw, bh = [float(value) for value in second]
    ax2 = ax + aw
    ay2 = ay + ah
    bx2 = bx + bw
    by2 = by + bh

    intersection_width = max(0.0, min(ax2, bx2) - max(ax, bx))
    intersection_height = max(0.0, min(ay2, by2) - max(ay, by))
    intersection = intersection_width * intersection_height
    if intersection <= 0.0:
        return 0.0

    union = aw * ah + bw * bh - intersection
    if union <= 0.0:
        return 0.0
    return intersection / union


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create filtered ShelfSight prediction candidates.")
    parser.add_argument("--input", type=Path, required=True, help="Input COCO predictions JSON.")
    parser.add_argument("--output", type=Path, required=True, help="Output filtered predictions JSON.")
    parser.add_argument("--min-score", type=float, default=0.0, help="Drop predictions below this score.")
    parser.add_argument("--max-per-image", type=int, default=None, help="Keep at most this many predictions per image.")
    parser.add_argument(
        "--nms-iou",
        type=float,
        default=None,
        help="Optional conservative same-category NMS IoU threshold.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predictions = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(predictions, list):
        raise ValueError("Input predictions JSON must be an array")
    filtered = filter_predictions(
        predictions=predictions,
        min_score=args.min_score,
        max_per_image=args.max_per_image,
        nms_iou=args.nms_iou,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(filtered, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(filtered)} filtered predictions to {args.output}")


if __name__ == "__main__":
    main()
