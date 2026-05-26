from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from shelfsight.inference.category_mapping import CategoryMapper
from shelfsight.inference.coco_writer import validate_coco_predictions
from shelfsight.inference.image_ids import discover_images, load_image_id_mapping, resolve_image_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate ShelfSight COCO detection predictions JSON.")
    parser.add_argument("--predictions", type=Path, required=True, help="Path to predictions JSON array.")
    parser.add_argument("--input", type=Path, required=True, help="Directory containing evaluated images.")
    parser.add_argument(
        "--taxonomy",
        type=Path,
        default=None,
        help="Path to taxonomy.json. Defaults to the repository taxonomy.json.",
    )
    return parser.parse_args()


def validate_prediction_file(predictions_path: Path, input_dir: Path, taxonomy_path: Path) -> int:
    if not predictions_path.is_file():
        raise FileNotFoundError(f"Predictions file does not exist: {predictions_path}")
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input path is not a directory: {input_dir}")

    predictions = _load_predictions(predictions_path)
    category_mapper = CategoryMapper.from_taxonomy(taxonomy_path)
    validate_coco_predictions(predictions, valid_category_ids=category_mapper.valid_category_ids)

    valid_image_ids = _valid_image_ids(input_dir=input_dir, repo_root=taxonomy_path.parent)
    invalid_image_ids = sorted(
        {prediction["image_id"] for prediction in predictions if prediction["image_id"] not in valid_image_ids}
    )
    if invalid_image_ids:
        preview = ", ".join(str(image_id) for image_id in invalid_image_ids[:10])
        suffix = "..." if len(invalid_image_ids) > 10 else ""
        raise ValueError(f"Predictions contain image_id values not found in input metadata/images: {preview}{suffix}")

    if predictions:
        image_sizes = _image_sizes_by_id(input_dir=input_dir, repo_root=taxonomy_path.parent)
        _validate_boxes_within_images(predictions, image_sizes)

    return len(predictions)


def _load_predictions(predictions_path: Path) -> list[dict[str, Any]]:
    try:
        raw = json.loads(predictions_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Predictions file is not valid JSON: {predictions_path}") from exc

    if not isinstance(raw, list):
        raise ValueError("Predictions JSON must be an array")
    if not all(isinstance(item, dict) for item in raw):
        raise ValueError("Every prediction must be a JSON object")
    return raw


def _valid_image_ids(input_dir: Path, repo_root: Path) -> set[int]:
    images = discover_images(input_dir)
    if not images:
        raise ValueError(f"No supported image files found under {input_dir}")

    mapping = load_image_id_mapping(input_dir=input_dir, repo_root=repo_root)
    valid_ids: set[int] = set()
    unresolved: list[Path] = []
    for image_path in images:
        try:
            valid_ids.add(resolve_image_id(image_path=image_path, input_dir=input_dir, mapping=mapping))
        except KeyError:
            unresolved.append(image_path)

    if unresolved:
        preview = ", ".join(path.name for path in unresolved[:10])
        suffix = "..." if len(unresolved) > 10 else ""
        raise ValueError(f"Cannot resolve image_id for input images: {preview}{suffix}")

    return valid_ids


def _image_sizes_by_id(input_dir: Path, repo_root: Path) -> dict[int, tuple[int, int]]:
    from PIL import Image

    images = discover_images(input_dir)
    mapping = load_image_id_mapping(input_dir=input_dir, repo_root=repo_root)
    sizes: dict[int, tuple[int, int]] = {}
    for image_path in images:
        image_id = resolve_image_id(image_path=image_path, input_dir=input_dir, mapping=mapping)
        with Image.open(image_path) as image:
            sizes[image_id] = image.size
    return sizes


def _validate_boxes_within_images(
    predictions: list[dict[str, Any]],
    image_sizes: dict[int, tuple[int, int]],
) -> None:
    for idx, prediction in enumerate(predictions):
        image_size = image_sizes.get(prediction["image_id"])
        if image_size is None:
            continue
        image_width, image_height = image_size
        x, y, width, height = [float(value) for value in prediction["bbox"]]
        if x < 0 or y < 0:
            raise ValueError(f"Prediction {idx} bbox starts outside image bounds")
        if x + width > image_width + 1e-6 or y + height > image_height + 1e-6:
            raise ValueError(f"Prediction {idx} bbox extends outside image bounds")


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[3]
    taxonomy_path = args.taxonomy if args.taxonomy is not None else repo_root / "taxonomy.json"

    try:
        count = validate_prediction_file(
            predictions_path=args.predictions,
            input_dir=args.input,
            taxonomy_path=taxonomy_path,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    print(f"Validated {count} predictions in {args.predictions}")


if __name__ == "__main__":
    main()
