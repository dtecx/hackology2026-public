from __future__ import annotations

from shelfsight.inference.filter_predictions import filter_predictions


def test_filter_predictions_applies_min_score_and_max_per_image() -> None:
    predictions = [
        {"image_id": 2, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.9},
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.8},
        {"image_id": 1, "category_id": 1, "bbox": [20, 20, 10, 10], "score": 0.7},
        {"image_id": 1, "category_id": 1, "bbox": [40, 40, 10, 10], "score": 0.01},
    ]

    filtered = filter_predictions(predictions, min_score=0.05, max_per_image=1)

    assert filtered == [predictions[1], predictions[0]]


def test_filter_predictions_same_category_nms_keeps_cross_category_overlap() -> None:
    predictions = [
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 100, 100], "score": 0.9},
        {"image_id": 1, "category_id": 1, "bbox": [5, 5, 100, 100], "score": 0.8},
        {"image_id": 1, "category_id": 2, "bbox": [5, 5, 100, 100], "score": 0.7},
    ]

    filtered = filter_predictions(predictions, nms_iou=0.70)

    assert filtered == [predictions[0], predictions[2]]
