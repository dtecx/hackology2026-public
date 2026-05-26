from __future__ import annotations

import pytest

from shelfsight.inference.coco_writer import prediction_from_detection, validate_coco_predictions


def test_prediction_from_detection_writes_valid_coco_record() -> None:
    prediction = prediction_from_detection(
        image_id=123,
        category_id=45,
        xyxy=[100.5, 72.0, 134.7, 123.8],
        score=0.9132,
        image_width=400,
        image_height=300,
    )

    assert prediction == {
        "image_id": 123,
        "category_id": 45,
        "bbox": [100.5, 72.0, 34.2, 51.8],
        "score": 0.9132,
    }
    validate_coco_predictions([prediction], valid_category_ids={45})


def test_validate_coco_predictions_rejects_invalid_category() -> None:
    with pytest.raises(ValueError, match="invalid category_id"):
        validate_coco_predictions(
            [{"image_id": 1, "category_id": 99, "bbox": [0, 0, 1, 1], "score": 0.5}],
            valid_category_ids={1},
        )
