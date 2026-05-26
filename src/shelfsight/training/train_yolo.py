from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from shelfsight.inference.config import load_inference_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an Ultralytics YOLO detector.")
    parser.add_argument("--config", type=Path, default=Path("configs/train_yolo_l_1280.yaml"))
    parser.add_argument("--dry-run", action="store_true", help="Print parsed training arguments without training.")
    args = parser.parse_args()

    train_args = _load_train_args(args.config)
    if args.dry_run:
        for key, value in train_args.items():
            print(f"{key}: {value}")
        return

    _validate_train_args(train_args, args.config)

    from ultralytics import YOLO

    model_name = str(train_args.pop("model"))
    model = YOLO(model_name)
    model.train(**train_args)


def _load_train_args(config_path: Path) -> dict[str, Any]:
    config = load_inference_config(config_path)
    if not config:
        raise ValueError(f"Training config is empty: {config_path}")
    return config


def _validate_train_args(train_args: dict[str, Any], config_path: Path) -> None:
    required = {"model", "data"}
    missing = sorted(required - train_args.keys())
    if missing:
        raise ValueError(f"Training config {config_path} is missing required keys: {missing}")

    data_path = Path(str(train_args["data"]))
    if not data_path.is_file():
        raise FileNotFoundError(f"YOLO data config does not exist: {data_path}")


if __name__ == "__main__":
    main()
