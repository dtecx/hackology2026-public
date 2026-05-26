from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from shelfsight.data.balance_dataset import select_synthetic_images_for_rare_categories
from shelfsight.data.coco_to_yolo import convert_coco_to_yolo
from shelfsight.data.make_splits import is_synthetic_source, split_image_ids


def prepare_training_datasets(
    annotation_path: Path,
    images_dir: Path,
    output_root: Path,
    splits_dir: Path,
    val_fraction: float = 0.2,
    seed: int = 42,
    copy_images: bool = False,
    rare_threshold: int = 20,
    max_synth_images_per_rare_class: int = 30,
) -> dict[str, Any]:
    raw = json.loads(annotation_path.read_text(encoding="utf-8"))
    all_images = {int(image["id"]): image for image in raw["images"]}
    source_counts = Counter(image.get("source_dataset", "unknown") for image in raw["images"])

    real_train_ids, real_val_ids, real_metadata = split_image_ids(
        annotation_path,
        val_fraction=val_fraction,
        seed=seed,
        source_mode="real",
    )
    synthetic_ids = sorted(
        image_id
        for image_id, image in all_images.items()
        if is_synthetic_source(image.get("source_dataset"))
    )
    rare_synthetic_ids, rare_metadata = select_synthetic_images_for_rare_categories(
        raw=raw,
        real_train_ids=set(real_train_ids),
        threshold=rare_threshold,
        max_images_per_category=max_synth_images_per_rare_class,
    )

    split_specs = {
        "real_80_20": {
            "train_image_ids": real_train_ids,
            "val_image_ids": real_val_ids,
            "metadata": {
                **real_metadata,
                "description": "Real images only, real validation.",
            },
        },
        "synth_train_real_val": {
            "train_image_ids": synthetic_ids,
            "val_image_ids": real_val_ids,
            "metadata": {
                "seed": seed,
                "source_mode": "synthetic_train_real_val",
                "train_images": len(synthetic_ids),
                "val_images": len(real_val_ids),
                "description": "All synthetic images for pretraining, real validation for domain signal.",
            },
        },
        "real_synth_train_real_val": {
            "train_image_ids": sorted(set(real_train_ids) | set(synthetic_ids)),
            "val_image_ids": real_val_ids,
            "metadata": {
                "seed": seed,
                "source_mode": "real_synth_train_real_val",
                "train_images": len(set(real_train_ids) | set(synthetic_ids)),
                "val_images": len(real_val_ids),
                "description": "Real train plus all synthetic images, real validation.",
            },
        },
        "real_rare_synth_train_real_val": {
            "train_image_ids": sorted(set(real_train_ids) | set(rare_synthetic_ids)),
            "val_image_ids": real_val_ids,
            "metadata": {
                **rare_metadata,
                "seed": seed,
                "source_mode": "real_rare_synth_train_real_val",
                "real_train_images": len(real_train_ids),
                "synthetic_train_images": len(rare_synthetic_ids),
                "train_images": len(set(real_train_ids) | set(rare_synthetic_ids)),
                "val_images": len(real_val_ids),
                "description": "Real train plus selected synthetic images covering rare real-data categories.",
            },
        },
    }

    dataset_specs = {
        "real": ("real_80_20", output_root / "yolo_real"),
        "synth": ("synth_train_real_val", output_root / "yolo_synth"),
        "real_synth": ("real_synth_train_real_val", output_root / "yolo_real_synth"),
        "real_rare_synth": ("real_rare_synth_train_real_val", output_root / "yolo_real_rare_synth"),
    }

    splits_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "annotation_path": str(annotation_path),
        "images_dir": str(images_dir),
        "source_counts": dict(sorted(source_counts.items())),
        "splits": {},
        "datasets": {},
    }
    for split_name, split_data in split_specs.items():
        split_path = splits_dir / f"{split_name}.json"
        split_path.write_text(json.dumps(split_data, indent=2) + "\n", encoding="utf-8")
        summary["splits"][split_name] = {
            "path": str(split_path),
            "train_images": len(split_data["train_image_ids"]),
            "val_images": len(split_data["val_image_ids"]),
        }

    for dataset_name, (split_name, dataset_output) in dataset_specs.items():
        stats = convert_coco_to_yolo(
            annotation_path=annotation_path,
            images_dir=images_dir,
            output_dir=dataset_output,
            split_path=splits_dir / f"{split_name}.json",
            copy_images=copy_images,
        )
        summary["datasets"][dataset_name] = stats

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare all ShelfSight YOLO training datasets.")
    parser.add_argument("--annotations", type=Path, default=Path("data/train/annotations.json"))
    parser.add_argument("--images-dir", type=Path, default=Path("data/train/images"))
    parser.add_argument("--output-root", type=Path, default=Path("data"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--summary-output", type=Path, default=Path("reports/dataset_preparation.json"))
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rare-threshold", type=int, default=20)
    parser.add_argument("--max-synth-images-per-rare-class", type=int, default=30)
    parser.add_argument("--copy-images", action="store_true", help="Copy images instead of symlinking them.")
    args = parser.parse_args()

    summary = prepare_training_datasets(
        annotation_path=args.annotations,
        images_dir=args.images_dir,
        output_root=args.output_root,
        splits_dir=args.splits_dir,
        val_fraction=args.val_fraction,
        seed=args.seed,
        copy_images=args.copy_images,
        rare_threshold=args.rare_threshold,
        max_synth_images_per_rare_class=args.max_synth_images_per_rare_class,
    )
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
