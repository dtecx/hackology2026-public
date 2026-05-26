from __future__ import annotations

import math
from typing import Iterable


def xyxy_to_xywh_clipped(
    xyxy: Iterable[float],
    image_width: int,
    image_height: int,
) -> list[float] | None:
    x1, y1, x2, y2 = [float(value) for value in xyxy]
    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
        return None

    left = min(max(x1, 0.0), float(image_width))
    top = min(max(y1, 0.0), float(image_height))
    right = min(max(x2, 0.0), float(image_width))
    bottom = min(max(y2, 0.0), float(image_height))

    width = right - left
    height = bottom - top
    if width <= 0.0 or height <= 0.0:
        return None

    return [round(left, 3), round(top, 3), round(width, 3), round(height, 3)]


def prediction_from_detection(
    image_id: int,
    category_id: int,
    xyxy: Iterable[float],
    score: float,
    image_width: int,
    image_height: int,
) -> dict | None:
    if not isinstance(image_id, int):
        raise TypeError(f"image_id must be int, got {type(image_id).__name__}")
    if not isinstance(category_id, int):
        raise TypeError(f"category_id must be int, got {type(category_id).__name__}")
    if not math.isfinite(float(score)):
        return None

    bbox = xyxy_to_xywh_clipped(xyxy, image_width=image_width, image_height=image_height)
    if bbox is None:
        return None

    clipped_score = min(max(float(score), 0.0), 1.0)
    return {
        "image_id": image_id,
        "category_id": category_id,
        "bbox": bbox,
        "score": round(clipped_score, 6),
    }


def validate_coco_predictions(predictions: list[dict], valid_category_ids: set[int] | None = None) -> None:
    for idx, prediction in enumerate(predictions):
        missing = {"image_id", "category_id", "bbox", "score"} - prediction.keys()
        if missing:
            raise ValueError(f"Prediction {idx} is missing fields: {sorted(missing)}")
        if not isinstance(prediction["image_id"], int):
            raise ValueError(f"Prediction {idx} image_id must be an integer")
        if not isinstance(prediction["category_id"], int):
            raise ValueError(f"Prediction {idx} category_id must be an integer")
        if valid_category_ids is not None and prediction["category_id"] not in valid_category_ids:
            raise ValueError(f"Prediction {idx} uses invalid category_id {prediction['category_id']}")

        bbox = prediction["bbox"]
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ValueError(f"Prediction {idx} bbox must be a four-element list")
        if not all(isinstance(value, (int, float)) and math.isfinite(float(value)) for value in bbox):
            raise ValueError(f"Prediction {idx} bbox contains non-finite values")
        if bbox[2] <= 0 or bbox[3] <= 0:
            raise ValueError(f"Prediction {idx} bbox width and height must be positive")

        score = prediction["score"]
        if not isinstance(score, (int, float)) or not math.isfinite(float(score)):
            raise ValueError(f"Prediction {idx} score must be finite")
        if not 0.0 <= float(score) <= 1.0:
            raise ValueError(f"Prediction {idx} score must be in [0, 1]")
