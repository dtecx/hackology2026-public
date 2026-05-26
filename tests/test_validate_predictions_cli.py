from __future__ import annotations

import json

import pytest
from PIL import Image

from shelfsight.inference.validate_predictions import validate_prediction_file


def test_validate_prediction_file_accepts_valid_predictions(tmp_path) -> None:
    input_dir = tmp_path / "images"
    input_dir.mkdir()
    Image.new("RGB", (16, 16), color="white").save(input_dir / "nested-name.jpg")
    (tmp_path / "image_metadata.json").write_text(
        json.dumps({"images": [{"id": 42, "file_name": "nested-name.jpg"}]}),
        encoding="utf-8",
    )
    taxonomy_path = tmp_path / "taxonomy.json"
    taxonomy_path.write_text(
        json.dumps({"categories": [{"id": 7, "name": "class-a"}]}),
        encoding="utf-8",
    )
    predictions_path = tmp_path / "predictions.json"
    predictions_path.write_text(
        json.dumps([{"image_id": 42, "category_id": 7, "bbox": [1, 2, 3, 4], "score": 0.5}]),
        encoding="utf-8",
    )

    assert validate_prediction_file(predictions_path, input_dir, taxonomy_path) == 1


def test_validate_prediction_file_rejects_unknown_image_id(tmp_path) -> None:
    input_dir = tmp_path / "images"
    input_dir.mkdir()
    Image.new("RGB", (16, 16), color="white").save(input_dir / "000123.jpg")
    taxonomy_path = tmp_path / "taxonomy.json"
    taxonomy_path.write_text(
        json.dumps({"categories": [{"id": 7, "name": "class-a"}]}),
        encoding="utf-8",
    )
    predictions_path = tmp_path / "predictions.json"
    predictions_path.write_text(
        json.dumps([{"image_id": 999, "category_id": 7, "bbox": [1, 2, 3, 4], "score": 0.5}]),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="image_id values not found"):
        validate_prediction_file(predictions_path, input_dir, taxonomy_path)


def test_validate_prediction_file_rejects_box_outside_image_bounds(tmp_path) -> None:
    input_dir = tmp_path / "images"
    input_dir.mkdir()
    Image.new("RGB", (16, 16), color="white").save(input_dir / "000123.jpg")
    taxonomy_path = tmp_path / "taxonomy.json"
    taxonomy_path.write_text(
        json.dumps({"categories": [{"id": 7, "name": "class-a"}]}),
        encoding="utf-8",
    )
    predictions_path = tmp_path / "predictions.json"
    predictions_path.write_text(
        json.dumps([{"image_id": 123, "category_id": 7, "bbox": [10, 10, 12, 4], "score": 0.5}]),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="outside image bounds"):
        validate_prediction_file(predictions_path, input_dir, taxonomy_path)
