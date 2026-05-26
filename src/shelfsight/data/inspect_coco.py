from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any


def summarize_coco(annotation_path: Path) -> dict[str, Any]:
    raw = json.loads(annotation_path.read_text(encoding="utf-8"))
    images_by_id = {int(image["id"]): image for image in raw.get("images", [])}
    category_counts = Counter(int(annotation["category_id"]) for annotation in raw.get("annotations", []))
    image_category_counts: Counter[int] = Counter()
    image_categories: dict[int, set[int]] = {}
    bbox_areas: list[float] = []
    aspect_ratios: list[float] = []
    source_counts = Counter(image.get("source_dataset", "unknown") for image in raw.get("images", []))

    for annotation in raw.get("annotations", []):
        image_id = int(annotation["image_id"])
        image_categories.setdefault(image_id, set()).add(int(annotation["category_id"]))
        _, _, width, height = [float(value) for value in annotation["bbox"]]
        if width > 0 and height > 0:
            bbox_areas.append(width * height)
            aspect_ratios.append(width / height)

    for category_ids in image_categories.values():
        image_category_counts.update(category_ids)

    taxonomy_ids = {int(category["id"]) for category in raw.get("categories", [])}
    annotated_ids = set(category_counts)
    return {
        "images": len(images_by_id),
        "annotations": len(raw.get("annotations", [])),
        "categories": len(raw.get("categories", [])),
        "annotated_categories": len(annotated_ids),
        "source_counts": dict(sorted(source_counts.items())),
        "instances_per_category": dict(sorted(category_counts.items())),
        "images_per_category": dict(sorted(image_category_counts.items())),
        "classes_with_fewer_than_5_instances": sorted(
            category_id for category_id, count in category_counts.items() if count < 5
        ),
        "classes_with_fewer_than_20_instances": sorted(
            category_id for category_id, count in category_counts.items() if count < 20
        ),
        "unannotated_taxonomy_categories": sorted(taxonomy_ids - annotated_ids),
        "bbox_area": _numeric_summary(bbox_areas),
        "bbox_aspect_ratio": _numeric_summary(aspect_ratios),
    }


def write_figures(annotation_path: Path, figures_dir: Path) -> None:
    import matplotlib.pyplot as plt

    raw = json.loads(annotation_path.read_text(encoding="utf-8"))
    category_counts = Counter(int(annotation["category_id"]) for annotation in raw.get("annotations", []))
    bbox_areas = []
    aspect_ratios = []
    for annotation in raw.get("annotations", []):
        _, _, width, height = [float(value) for value in annotation["bbox"]]
        if width > 0 and height > 0:
            bbox_areas.append(width * height)
            aspect_ratios.append(width / height)

    figures_dir.mkdir(parents=True, exist_ok=True)

    _save_bar(
        path=figures_dir / "class_distribution.png",
        values=[count for _, count in sorted(category_counts.items())],
        title="Instances per category",
        ylabel="instances",
    )
    _save_hist(
        path=figures_dir / "bbox_area_distribution.png",
        values=[math.log10(area) for area in bbox_areas if area > 0],
        title="Bounding box area distribution",
        xlabel="log10(pixel area)",
    )
    _save_hist(
        path=figures_dir / "bbox_aspect_ratio_distribution.png",
        values=[min(ratio, 5.0) for ratio in aspect_ratios if ratio > 0],
        title="Bounding box aspect ratio distribution",
        xlabel="width / height, clipped at 5",
    )

    rare = sorted(category_counts.items(), key=lambda item: item[1])[:40]
    plt.figure(figsize=(12, 5))
    plt.bar([str(category_id) for category_id, _ in rare], [count for _, count in rare])
    plt.title("Forty rarest annotated categories")
    plt.xlabel("category_id")
    plt.ylabel("instances")
    plt.xticks(rotation=90, fontsize=7)
    plt.tight_layout()
    plt.savefig(figures_dir / "rare_classes.png", dpi=160)
    plt.close()


def _numeric_summary(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "min": None, "median": None, "max": None}
    sorted_values = sorted(values)
    mid = len(sorted_values) // 2
    median = sorted_values[mid] if len(sorted_values) % 2 else (sorted_values[mid - 1] + sorted_values[mid]) / 2.0
    return {
        "count": len(sorted_values),
        "min": round(sorted_values[0], 4),
        "median": round(median, 4),
        "max": round(sorted_values[-1], 4),
    }


def _save_bar(path: Path, values: list[int], title: str, ylabel: str) -> None:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(14, 5))
    plt.bar(range(len(values)), values)
    plt.title(title)
    plt.xlabel("category index sorted by category_id")
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def _save_hist(path: Path, values: list[float], title: str, xlabel: str) -> None:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(9, 5))
    plt.hist(values, bins=60)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("boxes")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Print a compact COCO annotation summary.")
    parser.add_argument("--annotations", type=Path, default=Path("data/train/annotations.json"))
    parser.add_argument("--summary-output", type=Path, default=Path("reports/data_summary.json"))
    parser.add_argument("--figures-dir", type=Path, default=Path("reports/figures"))
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    summary = summarize_coco(args.annotations)
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if not args.no_figures:
        write_figures(args.annotations, args.figures_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
