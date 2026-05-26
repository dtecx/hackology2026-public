from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def is_synthetic_source(source: str | None) -> bool:
    if not source:
        return False
    normalized = source.upper()
    return normalized.startswith("SYNTH") or normalized.startswith("SYNTHETIC")


def split_image_ids(
    annotation_path: Path,
    val_fraction: float = 0.2,
    seed: int = 42,
    source_mode: str = "real",
) -> tuple[list[int], list[int], dict[str, Any]]:
    raw = json.loads(annotation_path.read_text(encoding="utf-8"))
    image_by_id = {int(image["id"]): image for image in raw["images"]}
    image_categories = _image_categories(raw)

    candidate_ids = [
        image_id
        for image_id, image in image_by_id.items()
        if _source_mode_matches(image.get("source_dataset"), source_mode)
    ]
    if len(candidate_ids) < 2:
        raise ValueError("Need at least two candidate images to create a train/val split")

    train_ids, val_ids = _greedy_multilabel_split(
        image_ids=candidate_ids,
        image_categories=image_categories,
        val_fraction=val_fraction,
        seed=seed,
    )

    metadata = {
        "seed": seed,
        "val_fraction": val_fraction,
        "source_mode": source_mode,
        "candidate_images": len(candidate_ids),
        "train_images": len(train_ids),
        "val_images": len(val_ids),
        "source_counts": dict(Counter(image_by_id[image_id].get("source_dataset", "unknown") for image_id in candidate_ids)),
        "train_category_count": len(_categories_for_images(train_ids, image_categories)),
        "val_category_count": len(_categories_for_images(val_ids, image_categories)),
    }
    return sorted(train_ids), sorted(val_ids), metadata


def _source_mode_matches(source: str | None, source_mode: str) -> bool:
    if source_mode == "all":
        return True
    if source_mode == "synthetic":
        return is_synthetic_source(source)
    if source_mode == "real":
        return not is_synthetic_source(source)
    raise ValueError(f"Unsupported source_mode: {source_mode}")


def _image_categories(raw: dict[str, Any]) -> dict[int, set[int]]:
    image_categories: dict[int, set[int]] = defaultdict(set)
    for annotation in raw.get("annotations", []):
        image_categories[int(annotation["image_id"])].add(int(annotation["category_id"]))
    return image_categories


def _greedy_multilabel_split(
    image_ids: list[int],
    image_categories: dict[int, set[int]],
    val_fraction: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    rng = random.Random(seed)
    shuffled = list(image_ids)
    rng.shuffle(shuffled)

    target_val_count = max(1, int(round(len(shuffled) * val_fraction)))
    category_image_counts = Counter(
        category_id
        for image_id in shuffled
        for category_id in image_categories.get(image_id, set())
    )
    target_val_category_counts = {
        category_id: max(1, int(round(count * val_fraction))) if count > 1 else 0
        for category_id, count in category_image_counts.items()
    }

    val_ids: list[int] = []
    val_category_counts: Counter[int] = Counter()
    remaining_category_counts: Counter[int] = Counter(category_image_counts)

    def score(image_id: int) -> tuple[int, int]:
        cats = image_categories.get(image_id, set())
        unmet = sum(
            1
            for category_id in cats
            if val_category_counts[category_id] < target_val_category_counts[category_id]
        )
        rare = sum(1 for category_id in cats if category_image_counts[category_id] <= 5)
        return unmet, rare

    order = {image_id: idx for idx, image_id in enumerate(shuffled)}
    remaining = list(shuffled)
    while remaining and len(val_ids) < target_val_count:
        eligible = [
            image_id
            for image_id in remaining
            if all(
                remaining_category_counts[category_id] > 1
                for category_id in image_categories.get(image_id, set())
            )
        ]
        if not eligible:
            break
        best_image_id = max(eligible, key=lambda image_id: (*score(image_id), -order[image_id]))
        remaining.remove(best_image_id)
        val_ids.append(best_image_id)
        selected_categories = image_categories.get(best_image_id, set())
        val_category_counts.update(selected_categories)
        remaining_category_counts.subtract(selected_categories)

    train_ids = sorted(remaining)
    return train_ids, val_ids


def _categories_for_images(image_ids: list[int], image_categories: dict[int, set[int]]) -> set[int]:
    return {
        category_id
        for image_id in image_ids
        for category_id in image_categories.get(image_id, set())
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Create deterministic train/val image ID split.")
    parser.add_argument("--annotations", type=Path, default=Path("data/train/annotations.json"))
    parser.add_argument("--output", type=Path, default=Path("data/splits/real_80_20.json"))
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--source-mode",
        choices=["real", "synthetic", "all"],
        default="real",
        help="Which image sources can be split.",
    )
    args = parser.parse_args()

    train_ids, val_ids, metadata = split_image_ids(
        args.annotations,
        args.val_fraction,
        args.seed,
        source_mode=args.source_mode,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "train_image_ids": train_ids,
                "val_image_ids": val_ids,
                "metadata": metadata,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
