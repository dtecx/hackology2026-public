from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from shelfsight.data.make_splits import is_synthetic_source


def category_counts_for_images(raw: dict[str, Any], image_ids: set[int]) -> Counter[int]:
    counts: Counter[int] = Counter()
    for annotation in raw.get("annotations", []):
        image_id = int(annotation["image_id"])
        if image_id in image_ids:
            counts[int(annotation["category_id"])] += 1
    return counts


def image_categories(raw: dict[str, Any]) -> dict[int, set[int]]:
    categories_by_image: dict[int, set[int]] = defaultdict(set)
    for annotation in raw.get("annotations", []):
        categories_by_image[int(annotation["image_id"])].add(int(annotation["category_id"]))
    return categories_by_image


def rare_category_ids(category_counts: Counter[int], threshold: int = 20) -> list[int]:
    return sorted(category_id for category_id, count in category_counts.items() if count < threshold)


def select_synthetic_images_for_rare_categories(
    raw: dict[str, Any],
    real_train_ids: set[int],
    threshold: int = 20,
    max_images_per_category: int = 30,
) -> tuple[list[int], dict[str, Any]]:
    all_annotated_categories = {
        int(annotation["category_id"])
        for annotation in raw.get("annotations", [])
    }
    real_counts = category_counts_for_images(raw, real_train_ids)
    rare_ids = {
        category_id
        for category_id in all_annotated_categories
        if real_counts.get(category_id, 0) < threshold
    }
    categories_by_image = image_categories(raw)
    synthetic_ids = sorted(
        int(image["id"])
        for image in raw.get("images", [])
        if is_synthetic_source(image.get("source_dataset"))
    )

    selected_ids: set[int] = set()
    selected_counts: Counter[int] = Counter()
    ranked_synthetic_ids = sorted(
        synthetic_ids,
        key=lambda image_id: (
            -len(categories_by_image.get(image_id, set()) & rare_ids),
            image_id,
        ),
    )
    for image_id in ranked_synthetic_ids:
        rare_image_categories = categories_by_image.get(image_id, set()) & rare_ids
        if not rare_image_categories:
            continue
        if not any(selected_counts[category_id] < max_images_per_category for category_id in rare_image_categories):
            continue
        selected_ids.add(image_id)
        selected_counts.update(rare_image_categories)

    metadata = {
        "rare_threshold": threshold,
        "max_images_per_category": max_images_per_category,
        "rare_category_count": len(rare_ids),
        "synthetic_candidates": len(synthetic_ids),
        "selected_synthetic_images": len(selected_ids),
        "selected_instances_by_rare_category": dict(sorted(selected_counts.items())),
    }
    return sorted(selected_ids), metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Select synthetic images that cover real-data rare categories.")
    parser.add_argument("--annotations", type=Path, default=Path("data/train/annotations.json"))
    parser.add_argument("--real-split", type=Path, default=Path("data/splits/real_80_20.json"))
    parser.add_argument("--output", type=Path, default=Path("data/splits/rare_synthetic_image_ids.json"))
    parser.add_argument("--threshold", type=int, default=20)
    parser.add_argument("--max-images-per-category", type=int, default=30)
    args = parser.parse_args()

    raw = json.loads(args.annotations.read_text(encoding="utf-8"))
    split = json.loads(args.real_split.read_text(encoding="utf-8"))
    selected_ids, metadata = select_synthetic_images_for_rare_categories(
        raw=raw,
        real_train_ids={int(image_id) for image_id in split["train_image_ids"]},
        threshold=args.threshold,
        max_images_per_category=args.max_images_per_category,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"image_ids": selected_ids, "metadata": metadata}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
