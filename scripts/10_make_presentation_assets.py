from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create model-derived charts and overlays for the final deck.")
    parser.add_argument("--predictions", type=Path, default=Path("/tmp/shelfsight_sample_predictions.json"))
    parser.add_argument("--taxonomy", type=Path, default=Path("taxonomy.json"))
    parser.add_argument("--images-json", type=Path, default=Path("examples/sample_images.json"))
    parser.add_argument("--image-dir", type=Path, default=Path("examples/sample_input"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/presentation_assets"))
    parser.add_argument("--fig-dir", type=Path, default=Path("reports/figures"))
    parser.add_argument("--examples", type=int, default=4)
    parser.add_argument("--max-boxes-per-example", type=int, default=35)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predictions = _read_json(args.predictions)
    if not isinstance(predictions, list):
        raise ValueError(f"Predictions must be a JSON array: {args.predictions}")

    categories = _load_categories(args.taxonomy)
    images = _load_images(args.images_json)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    summary = _summarize(predictions=predictions, categories=categories, images=images)
    _write_json(args.out_dir / "model_prediction_summary.json", summary)
    _write_markdown(args.out_dir / "README.md", summary)
    _write_top_classes_csv(args.out_dir / "top_predicted_classes.csv", summary["top_categories"])

    _plot_confidence_histogram(predictions, args.fig_dir / "model_confidence_histogram.png")
    _plot_predictions_per_image(summary, args.fig_dir / "model_predictions_per_image.png")
    _plot_box_area_histogram(predictions, images, args.fig_dir / "model_box_area_distribution.png")
    _plot_top_classes(summary["top_categories"], args.fig_dir / "model_top_predicted_classes.png")
    _render_examples(
        predictions=predictions,
        categories=categories,
        images=images,
        image_dir=args.image_dir,
        output_path=args.fig_dir / "model_prediction_examples.jpg",
        example_count=args.examples,
        max_boxes=args.max_boxes_per_example,
    )

    print(f"Wrote presentation assets to {args.out_dir}")
    print(f"Wrote figures to {args.fig_dir}")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _load_categories(path: Path) -> dict[int, str]:
    data = _read_json(path)
    raw_categories = data["categories"] if isinstance(data, dict) and "categories" in data else data
    return {int(category["id"]): str(category["name"]) for category in raw_categories}


def _load_images(path: Path) -> dict[int, dict[str, Any]]:
    data = _read_json(path)
    raw_images = data["images"] if isinstance(data, dict) and "images" in data else data
    return {int(image["id"]): image for image in raw_images}


def _summarize(
    predictions: list[dict[str, Any]],
    categories: dict[int, str],
    images: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    prediction_count_by_image = Counter(int(item["image_id"]) for item in predictions)
    category_counts = Counter(int(item["category_id"]) for item in predictions)
    scores = [float(item["score"]) for item in predictions]
    image_count = len(images) or len(prediction_count_by_image)
    images_with_predictions = len(prediction_count_by_image)
    counts = [prediction_count_by_image.get(image_id, 0) for image_id in images] if images else list(prediction_count_by_image.values())

    top_categories = [
        {
            "category_id": category_id,
            "name": categories.get(category_id, f"category_{category_id}"),
            "prediction_count": count,
        }
        for category_id, count in category_counts.most_common(20)
    ]

    return {
        "prediction_file": "local_predictions",
        "total_predictions": len(predictions),
        "image_count": image_count,
        "images_with_predictions": images_with_predictions,
        "categories_predicted": len(category_counts),
        "average_predictions_per_image": round(len(predictions) / image_count, 2) if image_count else 0.0,
        "median_predictions_per_image": _quantile(counts, 0.50),
        "max_predictions_per_image": max(counts) if counts else 0,
        "score_min": min(scores) if scores else None,
        "score_p25": _quantile(scores, 0.25),
        "score_median": _quantile(scores, 0.50),
        "score_p75": _quantile(scores, 0.75),
        "score_max": max(scores) if scores else None,
        "top_categories": top_categories,
    }


def _quantile(values: list[float] | list[int], q: float) -> float | None:
    if not values:
        return None
    sorted_values = sorted(float(value) for value in values)
    index = (len(sorted_values) - 1) * q
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return round(sorted_values[lower], 4)
    weight = index - lower
    return round(sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight, 4)


def _write_markdown(path: Path, summary: dict[str, Any]) -> None:
    rows = [
        ("Total predictions", summary["total_predictions"]),
        ("Images", summary["image_count"]),
        ("Images with detections", summary["images_with_predictions"]),
        ("Categories predicted", summary["categories_predicted"]),
        ("Average detections/image", summary["average_predictions_per_image"]),
        ("Median detections/image", summary["median_predictions_per_image"]),
        ("Median confidence", summary["score_median"]),
    ]
    lines = ["# Presentation Assets", "", "Model-derived assets generated from a local predictions JSON.", ""]
    lines.extend(f"- {name}: {value}" for name, value in rows)
    lines.extend(["", "## Figures", ""])
    lines.extend(
        [
            "- `reports/figures/model_confidence_histogram.png`",
            "- `reports/figures/model_predictions_per_image.png`",
            "- `reports/figures/model_box_area_distribution.png`",
            "- `reports/figures/model_top_predicted_classes.png`",
            "- `reports/figures/model_prediction_examples.jpg`",
            "",
            "## Data",
            "",
            "- `reports/presentation_assets/model_prediction_summary.json`",
            "- `reports/presentation_assets/top_predicted_classes.csv`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_top_classes_csv(path: Path, top_categories: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["category_id", "name", "prediction_count"])
        writer.writeheader()
        writer.writerows(top_categories)


def _plot_confidence_histogram(predictions: list[dict[str, Any]], output_path: Path) -> None:
    scores = [float(item["score"]) for item in predictions]
    plt.figure(figsize=(8, 4.5))
    plt.hist(scores, bins=40, color="#2f80ed", edgecolor="white")
    plt.title("Prediction Confidence Distribution")
    plt.xlabel("confidence")
    plt.ylabel("detections")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def _plot_predictions_per_image(summary: dict[str, Any], output_path: Path) -> None:
    values = [
        summary["average_predictions_per_image"],
        summary["median_predictions_per_image"] or 0,
        summary["max_predictions_per_image"],
    ]
    labels = ["average", "median", "max"]
    plt.figure(figsize=(7, 4.5))
    plt.bar(labels, values, color=["#27ae60", "#f2c94c", "#eb5757"])
    plt.title("Detections Per Image")
    plt.ylabel("detections")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def _plot_box_area_histogram(
    predictions: list[dict[str, Any]],
    images: dict[int, dict[str, Any]],
    output_path: Path,
) -> None:
    areas = []
    for item in predictions:
        image = images.get(int(item["image_id"]), {})
        image_area = float(image.get("width", 1) * image.get("height", 1))
        _, _, width, height = [float(value) for value in item["bbox"]]
        areas.append((width * height) / image_area if image_area > 0 else width * height)

    plt.figure(figsize=(8, 4.5))
    plt.hist(areas, bins=50, color="#9b51e0", edgecolor="white")
    plt.title("Predicted Box Area Share")
    plt.xlabel("bbox area / image area")
    plt.ylabel("detections")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def _plot_top_classes(top_categories: list[dict[str, Any]], output_path: Path) -> None:
    rows = list(reversed(top_categories[:12]))
    names = [_short_name(row["name"]) for row in rows]
    counts = [row["prediction_count"] for row in rows]
    plt.figure(figsize=(9, 6))
    plt.barh(names, counts, color="#f2994a")
    plt.title("Top Predicted Categories")
    plt.xlabel("detections")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def _render_examples(
    predictions: list[dict[str, Any]],
    categories: dict[int, str],
    images: dict[int, dict[str, Any]],
    image_dir: Path,
    output_path: Path,
    example_count: int,
    max_boxes: int,
) -> None:
    if not image_dir.is_dir():
        print(f"Skip example overlays; image directory missing: {image_dir}")
        return

    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for item in predictions:
        grouped[int(item["image_id"])].append(item)

    selected = [
        image_id
        for image_id, _ in Counter({image_id: len(items) for image_id, items in grouped.items()}).most_common(example_count)
    ]
    if not selected:
        return

    panels = []
    for image_id in selected:
        image_info = images.get(image_id)
        if not image_info:
            continue
        image_path = image_dir / Path(str(image_info["file_name"])).name
        if not image_path.exists():
            continue
        panel = _draw_prediction_panel(
            image_path=image_path,
            predictions=sorted(grouped[image_id], key=lambda item: float(item["score"]), reverse=True)[:max_boxes],
            categories=categories,
        )
        panels.append(panel)

    if not panels:
        return

    width = max(panel.width for panel in panels)
    height = sum(panel.height for panel in panels)
    canvas = Image.new("RGB", (width, height), "white")
    y = 0
    for panel in panels:
        canvas.paste(panel, (0, y))
        y += panel.height
    canvas.save(output_path, quality=92)


def _draw_prediction_panel(
    image_path: Path,
    predictions: list[dict[str, Any]],
    categories: dict[int, str],
) -> Image.Image:
    image = Image.open(image_path).convert("RGB")
    max_width = 1400
    scale = min(1.0, max_width / image.width)
    if scale < 1.0:
        image = image.resize((int(image.width * scale), int(image.height * scale)))

    draw = ImageDraw.Draw(image)
    font = _font(18)
    for item in predictions:
        x, y, width, height = [float(value) * scale for value in item["bbox"]]
        color = _color_for_category(int(item["category_id"]))
        draw.rectangle([x, y, x + width, y + height], outline=color, width=3)
        label = f"{_short_name(categories.get(int(item['category_id']), str(item['category_id'])))} {float(item['score']):.2f}"
        label_box = draw.textbbox((x, y), label, font=font)
        draw.rectangle(label_box, fill=color)
        draw.text((x, y), label, fill="white", font=font)
    return image


def _font(size: int) -> ImageFont.ImageFont:
    candidates = [
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def _color_for_category(category_id: int) -> tuple[int, int, int]:
    return (
        60 + (category_id * 47) % 180,
        60 + (category_id * 89) % 180,
        60 + (category_id * 131) % 180,
    )


def _short_name(name: str, max_len: int = 32) -> str:
    if len(name) <= max_len:
        return name
    return name[: max_len - 1] + "."


if __name__ == "__main__":
    main()
