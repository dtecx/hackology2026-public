from __future__ import annotations

import pytest

from shelfsight.training.train_yolo import _load_train_args, _validate_train_args


def test_load_train_args_parses_simple_config(tmp_path) -> None:
    data_path = tmp_path / "data.yaml"
    data_path.write_text("path: .\n", encoding="utf-8")
    config_path = tmp_path / "train.yaml"
    config_path.write_text(
        "\n".join(
            [
                "model: yolo11n.pt",
                f"data: {data_path}",
                "imgsz: 640",
                "epochs: 5",
            ]
        ),
        encoding="utf-8",
    )

    train_args = _load_train_args(config_path)
    _validate_train_args(train_args, config_path)

    assert train_args["model"] == "yolo11n.pt"
    assert train_args["imgsz"] == 640


def test_validate_train_args_requires_existing_data_file(tmp_path) -> None:
    config_path = tmp_path / "train.yaml"

    with pytest.raises(FileNotFoundError, match="YOLO data config"):
        _validate_train_args({"model": "yolo11n.pt", "data": tmp_path / "missing.yaml"}, config_path)
