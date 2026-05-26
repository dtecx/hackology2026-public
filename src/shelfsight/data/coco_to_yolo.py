from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any


def build_category_mapping(annotation_path: Path) -> dict[str, dict[str, int]]:
    raw = json.loads(annotation_path.read_text(encoding="utf-8"))
    categories = sorted(raw["categories"], key=lambda category: category["id"])
    yolo_idx_to_category_id = {str(idx): int(category["id"]) for idx, category in enumerate(categories)}
    category_id_to_yolo_idx = {str(category_id): int(idx) for idx, category_id in yolo_idx_to_category_id.items()}
    return {
        "yolo_idx_to_category_id": yolo_idx_to_category_id,
        "category_id_to_yolo_idx": category_id_to_yolo_idx,
    }


def coco_bbox_to_yolo(
    bbox: list[float],
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float] | None:
    x, y, width, height = [float(value) for value in bbox]
    left = min(max(x, 0.0), float(image_width))
    top = min(max(y, 0.0), float(image_height))
    right = min(max(x + width, 0.0), float(image_width))
    bottom = min(max(y + height, 0.0), float(image_height))
    clipped_width = right - left
    clipped_height = bottom - top
    if clipped_width <= 0.0 or clipped_height <= 0.0:
        return None

    x_center = (left + clipped_width / 2.0) / image_width
    y_center = (top + clipped_height / 2.0) / image_height
    return (
        x_center,
        y_center,
        clipped_width / image_width,
        clipped_height / image_height,
    )


def convert_coco_to_yolo(
    annotation_path: Path,
    images_dir: Path,
    output_dir: Path,
    split_path: Path,
    copy_images: bool = False,
) -> dict[str, Any]:
    raw = json.loads(annotation_path.read_text(encoding="utf-8"))
    split = json.loads(split_path.read_text(encoding="utf-8"))
    train_ids = {int(image_id) for image_id in split["train_image_ids"]}
    val_ids = {int(image_id) for image_id in split["val_image_ids"]}
    selected_ids = train_ids | val_ids

    category_mapping = build_category_mapping(annotation_path)
    category_id_to_yolo_idx = {
        int(category_id): yolo_idx
        for category_id, yolo_idx in category_mapping["category_id_to_yolo_idx"].items()
    }

    images_by_id = {int(image["id"]): image for image in raw["images"] if int(image["id"]) in selected_ids}
    annotations_by_image = _annotations_by_image(raw.get("annotations", []), selected_ids)
    categories = sorted(raw["categories"], key=lambda category: category["id"])

    _prepare_output(output_dir)
    stats = {
        "train_images": 0,
        "val_images": 0,
        "labels": 0,
        "skipped_annotations": 0,
        "missing_images": [],
    }

    for image_id, image in images_by_id.items():
        split_name = "train" if image_id in train_ids else "val"
        source = images_dir / image["file_name"]
        target_image = output_dir / "images" / split_name / image["file_name"]
        target_label = output_dir / "labels" / split_name / f"{Path(image['file_name']).stem}.txt"

        if not source.exists():
            stats["missing_images"].append(str(source))
            continue

        _link_or_copy(source, target_image, copy_images=copy_images)
        lines: list[str] = []
        seen_labels: set[str] = set()
        for annotation in annotations_by_image.get(image_id, []):
            category_id = int(annotation["category_id"])
            yolo_idx = category_id_to_yolo_idx.get(category_id)
            if yolo_idx is None:
                stats["skipped_annotations"] += 1
                continue
            converted = coco_bbox_to_yolo(annotation["bbox"], int(image["width"]), int(image["height"]))
            if converted is None:
                stats["skipped_annotations"] += 1
                continue
            x_center, y_center, width, height = converted
            label = f"{yolo_idx} {x_center:.8f} {y_center:.8f} {width:.8f} {height:.8f}"
            if label in seen_labels:
                stats["skipped_annotations"] += 1
                continue
            seen_labels.add(label)
            lines.append(label)

        target_label.parent.mkdir(parents=True, exist_ok=True)
        target_label.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        stats[f"{split_name}_images"] += 1
        stats["labels"] += len(lines)

    mapping_dir = output_dir / "mapping"
    mapping_dir.mkdir(parents=True, exist_ok=True)
    (mapping_dir / "category_mapping.json").write_text(
        json.dumps(category_mapping, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_data_yaml(output_dir / "data.yaml", output_dir, categories)
    stats["output_dir"] = str(output_dir)
    stats["data_yaml"] = str(output_dir / "data.yaml")
    stats["category_mapping"] = str(mapping_dir / "category_mapping.json")
    return stats


def _annotations_by_image(annotations: list[dict[str, Any]], selected_ids: set[int]) -> dict[int, list[dict[str, Any]]]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in annotations:
        image_id = int(annotation["image_id"])
        if image_id in selected_ids:
            grouped[image_id].append(annotation)
    return grouped


def _prepare_output(output_dir: Path) -> None:
    for child in ("images", "labels", "mapping"):
        target = output_dir / child
        if target.exists():
            shutil.rmtree(target)
    output_dir.mkdir(parents=True, exist_ok=True)


def _link_or_copy(source: Path, target: Path, copy_images: bool) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        target.unlink()
    if copy_images:
        shutil.copy2(source, target)
        return
    try:
        os.symlink(source.resolve(), target)
    except OSError:
        shutil.copy2(source, target)


def _write_data_yaml(path: Path, output_dir: Path, categories: list[dict[str, Any]]) -> None:
    lines = [
        f"path: {output_dir.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "names:",
    ]
    for idx, category in enumerate(categories):
        lines.append(f"  {idx}: {json.dumps(category['name'])}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert COCO annotations into an Ultralytics YOLO dataset.")
    parser.add_argument("--annotations", type=Path, default=Path("data/train/annotations.json"))
    parser.add_argument("--images-dir", type=Path, default=Path("data/train/images"))
    parser.add_argument("--split", type=Path, default=Path("data/splits/real_80_20.json"))
    parser.add_argument("--output", type=Path, default=Path("data/yolo_custom"))
    parser.add_argument("--copy-images", action="store_true", help="Copy images instead of creating symlinks.")
    args = parser.parse_args()

    stats = convert_coco_to_yolo(
        annotation_path=args.annotations,
        images_dir=args.images_dir,
        output_dir=args.output,
        split_path=args.split,
        copy_images=args.copy_images,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
