"""Create ShelfSight class diagnostics, error tables, figures, and markdown summary.

Example:
    uv run python src/shelfsight/evaluation/error_analysis.py --predictions reports/val_predictions.json --ground-truth reports/val_ground_truth.json --metrics reports/local_metrics.json
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from local_score import bbox_iou_xywh, read_json  # noqa: E402

LOGGER = logging.getLogger("shelfsight.error_analysis")

SMALL_AREA = 32 * 32
LARGE_AREA = 96 * 96


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate error analysis from local validation outputs."
    )

    parser.add_argument("--predictions", type=Path, default=Path("reports/val_predictions.json"))
    parser.add_argument("--ground-truth", type=Path, default=Path("reports/val_ground_truth.json"))
    parser.add_argument("--metrics", type=Path, default=Path("reports/local_metrics.json"))

    parser.add_argument("--out-md", type=Path, default=Path("reports/error_analysis.md"))
    parser.add_argument("--out-csv", type=Path, default=Path("reports/class_level.csv"))
    parser.add_argument("--figures-dir", type=Path, default=Path("reports/figures"))

    parser.add_argument("--top-n", type=int, default=15)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--verbose", action="store_true")

    return parser.parse_args()


def configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )


def area_bucket(area: float) -> str:
    if area < SMALL_AREA:
        return "small"

    if area <= LARGE_AREA:
        return "medium"

    return "large"


def category_lookup(ground_truth: dict[str, Any]) -> dict[int, str]:
    return {
        int(category["id"]): str(category["name"])
        for category in ground_truth.get("categories", [])
    }


def grouped_by_image(items: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    result: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for item in items:
        result[int(item["image_id"])].append(item)

    return result


def precision_recall_f1(row: dict[str, int]) -> tuple[float, float, float]:
    tp = row.get("tp", 0)
    fp = row.get("fp", 0)
    fn = row.get("fn", 0)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return precision, recall, f1


def match_predictions(
    predictions: list[dict[str, Any]],
    ground_truth: dict[str, Any],
    iou_threshold: float,
) -> dict[str, Any]:
    categories = category_lookup(ground_truth)

    class_counts = {
        category_id: {
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "gt_instances": 0,
        }
        for category_id in categories
    }

    bucket_counts = {
        bucket: {
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "gt_instances": 0,
        }
        for bucket in ("small", "medium", "large")
    }

    confusion: Counter[tuple[int, int]] = Counter()
    image_errors: dict[int, dict[str, int]] = defaultdict(
        lambda: {
            "tp": 0,
            "fp": 0,
            "fn": 0,
        }
    )

    gt_by_image = grouped_by_image(ground_truth.get("annotations", []))
    pred_by_image = grouped_by_image(predictions)

    for annotation in ground_truth.get("annotations", []):
        category_id = int(annotation["category_id"])
        area = float(annotation.get("area", annotation["bbox"][2] * annotation["bbox"][3]))
        bucket = area_bucket(area)

        class_counts[category_id]["gt_instances"] += 1
        bucket_counts[bucket]["gt_instances"] += 1

    all_image_ids = set(gt_by_image) | set(pred_by_image)

    for image_id in all_image_ids:
        image_gts = gt_by_image.get(image_id, [])
        image_preds = sorted(
            pred_by_image.get(image_id, []),
            key=lambda item: float(item.get("score", 0.0)),
            reverse=True,
        )

        matched_gt: set[int] = set()

        for prediction in image_preds:
            predicted_category = int(prediction["category_id"])

            best_same_index = None
            best_same_iou = 0.0
            best_any_index = None
            best_any_iou = 0.0

            for gt_index, annotation in enumerate(image_gts):
                if gt_index in matched_gt:
                    continue

                iou = bbox_iou_xywh(prediction["bbox"], annotation["bbox"])

                if iou > best_any_iou:
                    best_any_iou = iou
                    best_any_index = gt_index

                if int(annotation["category_id"]) == predicted_category and iou > best_same_iou:
                    best_same_iou = iou
                    best_same_index = gt_index

            if best_same_index is not None and best_same_iou >= iou_threshold:
                matched_gt.add(best_same_index)

                annotation = image_gts[best_same_index]
                area = float(annotation.get("area", annotation["bbox"][2] * annotation["bbox"][3]))
                bucket = area_bucket(area)

                class_counts[predicted_category]["tp"] += 1
                bucket_counts[bucket]["tp"] += 1
                image_errors[image_id]["tp"] += 1
            else:
                if predicted_category not in class_counts:
                    class_counts[predicted_category] = {
                        "tp": 0,
                        "fp": 0,
                        "fn": 0,
                        "gt_instances": 0,
                    }

                pred_area = float(prediction["bbox"][2] * prediction["bbox"][3])
                bucket = area_bucket(pred_area)

                class_counts[predicted_category]["fp"] += 1
                bucket_counts[bucket]["fp"] += 1
                image_errors[image_id]["fp"] += 1

                if best_any_index is not None and best_any_iou >= iou_threshold:
                    actual_category = int(image_gts[best_any_index]["category_id"])

                    if actual_category != predicted_category:
                        confusion[(actual_category, predicted_category)] += 1

        for gt_index, annotation in enumerate(image_gts):
            if gt_index in matched_gt:
                continue

            actual_category = int(annotation["category_id"])
            area = float(annotation.get("area", annotation["bbox"][2] * annotation["bbox"][3]))
            bucket = area_bucket(area)

            class_counts[actual_category]["fn"] += 1
            bucket_counts[bucket]["fn"] += 1
            image_errors[image_id]["fn"] += 1

    return {
        "class_counts": class_counts,
        "bucket_counts": bucket_counts,
        "confusion": confusion,
        "image_errors": image_errors,
    }


def merge_class_rows(
    metrics: dict[str, Any],
    class_counts: dict[int, dict[str, int]],
) -> list[dict[str, Any]]:
    metric_by_id = {
        int(row["category_id"]): row
        for row in metrics.get("classes", [])
    }

    rows: list[dict[str, Any]] = []

    for category_id in sorted(set(metric_by_id) | set(class_counts)):
        counts = class_counts.get(
            category_id,
            {
                "tp": 0,
                "fp": 0,
                "fn": 0,
                "gt_instances": 0,
            },
        )

        precision, recall, f1 = precision_recall_f1(counts)
        metric = metric_by_id.get(category_id, {})

        rows.append(
            {
                "category_id": category_id,
                "name": metric.get("name", f"category_{category_id}"),
                "gt_instances": counts.get("gt_instances", metric.get("gt_instances", 0)),
                "tp": counts.get("tp", 0),
                "fp": counts.get("fp", 0),
                "fn": counts.get("fn", 0),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "ap50": float(metric.get("ap50", 0.0)),
                "ap5095": float(metric.get("ap5095", 0.0)),
            }
        )

    return rows


def write_class_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "category_id",
        "name",
        "gt_instances",
        "tp",
        "fp",
        "fn",
        "precision",
        "recall",
        "f1",
        "ap50",
        "ap5095",
    ]

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()

        for row in rows:
            serialized = row.copy()

            for key in ("precision", "recall", "f1", "ap50", "ap5095"):
                serialized[key] = f"{float(serialized[key]):.6f}"

            writer.writerow(serialized)


def save_class_distribution(figures_dir: Path, rows: list[dict[str, Any]]) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)

    sorted_rows = sorted(
        rows,
        key=lambda row: int(row["gt_instances"]),
        reverse=True,
    )

    labels = [row["name"][:32] for row in sorted_rows]
    values = [int(row["gt_instances"]) for row in sorted_rows]

    width = max(10, min(28, len(labels) * 0.35))

    plt.figure(figsize=(width, 7))
    plt.bar(range(len(values)), values)
    plt.xticks(range(len(labels)), labels, rotation=75, ha="right", fontsize=8)
    plt.ylabel("Instances")
    plt.title("Validation instances per class")
    plt.tight_layout()
    plt.savefig(figures_dir / "class_distribution.png", dpi=180)
    plt.close()


def save_bbox_area_distribution(figures_dir: Path, ground_truth: dict[str, Any]) -> None:
    areas = [
        float(annotation.get("area", annotation["bbox"][2] * annotation["bbox"][3]))
        for annotation in ground_truth.get("annotations", [])
    ]

    plt.figure(figsize=(10, 6))

    if areas:
        plt.hist(areas, bins=60, log=True)

    plt.axvline(SMALL_AREA, linestyle="--", linewidth=1.5, label="small/medium = 32²")
    plt.axvline(LARGE_AREA, linestyle="--", linewidth=1.5, label="medium/large = 96²")
    plt.xlabel("BBox area [px²]")
    plt.ylabel("Count, log scale")
    plt.title("Bounding-box area distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "bbox_area_distribution.png", dpi=180)
    plt.close()


def save_rare_classes(figures_dir: Path, rows: list[dict[str, Any]]) -> None:
    rare_rows = sorted(
        [row for row in rows if int(row["gt_instances"]) < 20],
        key=lambda row: int(row["gt_instances"]),
    )

    labels = [row["name"][:28] for row in rare_rows]
    counts = [int(row["gt_instances"]) for row in rare_rows]
    missing_to_20 = [20 - value for value in counts]

    x_values = list(range(len(rare_rows)))

    plt.figure(figsize=(max(10, len(rare_rows) * 0.45), 6))

    if rare_rows:
        plt.bar(
            [value - 0.2 for value in x_values],
            counts,
            width=0.4,
            label="instances",
        )
        plt.bar(
            [value + 0.2 for value in x_values],
            missing_to_20,
            width=0.4,
            label="missing to 20",
        )

    plt.axhline(5, linestyle="--", linewidth=1.0, label="<5 critical")
    plt.xticks(x_values, labels, rotation=75, ha="right", fontsize=8)
    plt.ylabel("Count")
    plt.title("Rare validation classes: <20 instances")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "rare_classes.png", dpi=180)
    plt.close()


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    if not rows:
        return "_No rows._\n"

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]

    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")

    return "\n".join(lines) + "\n"


def build_markdown(
    metrics: dict[str, Any],
    rows: list[dict[str, Any]],
    match_payload: dict[str, Any],
    categories: dict[int, str],
    top_n: int,
) -> str:
    setup = metrics.get("setup", {})
    headline = metrics.get("headline", {})

    bucket_rows = []

    for bucket, counts in match_payload["bucket_counts"].items():
        precision, recall, f1 = precision_recall_f1(counts)

        bucket_rows.append(
            [
                bucket,
                counts["gt_instances"],
                counts["tp"],
                counts["fp"],
                counts["fn"],
                f"{precision:.3f}",
                f"{recall:.3f}",
                f"{f1:.3f}",
            ]
        )

    weakest_ap = sorted(
        rows,
        key=lambda row: (
            row["ap50"],
            row["recall"],
            -int(row["gt_instances"]),
        ),
    )[:top_n]

    weakest_recall = sorted(
        rows,
        key=lambda row: (
            row["recall"],
            row["ap50"],
            -int(row["gt_instances"]),
        ),
    )[:top_n]

    confusion_rows = [
        [
            categories.get(actual, actual),
            categories.get(predicted, predicted),
            count,
        ]
        for (actual, predicted), count in match_payload["confusion"].most_common(top_n)
    ]

    rare_critical = [row for row in rows if int(row["gt_instances"]) < 5]
    rare_low = [row for row in rows if 5 <= int(row["gt_instances"]) < 20]

    small_counts = match_payload["bucket_counts"].get(
        "small",
        {
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "gt_instances": 0,
        },
    )
    small_precision, small_recall, _ = precision_recall_f1(small_counts)

    findings = metrics.get("findings", [])

    findings_text = (
        "\n".join(f"- {item}" for item in findings)
        if findings
        else "- No blocking taxonomy or format findings recorded."
    )

    return f"""# ShelfSight local validation — error analysis

## Setup

| Field | Value |
| --- | --- |
| weights | `{setup.get("weights", "")}` |
| data | `{setup.get("data", "")}` |
| taxonomy | `{setup.get("taxonomy", "")}` |
| conf | `{setup.get("conf", "")}` |
| NMS IoU | `{setup.get("nms_iou", "")}` |
| imgsz | `{setup.get("imgsz", "")}` |
| validation images | {setup.get("validation_images", 0)} |
| GT annotations | {setup.get("ground_truth_annotations", 0)} |
| predictions | {setup.get("predictions", 0)} |

## Headline metrics

| Metric | Value |
| --- | ---: |
| mAP@0.5 | {float(headline.get("map50", 0.0)):.4f} |
| mAP@0.5:0.95 | {float(headline.get("map5095", 0.0)):.4f} |
| mAP small | {float(headline.get("map50_small", 0.0)):.4f} |
| mAP medium | {float(headline.get("map50_medium", 0.0)):.4f} |
| mAP large | {float(headline.get("map50_large", 0.0)):.4f} |

## Findings

{findings_text}

## Weakest classes

### Lowest AP@0.5

{markdown_table(
    ["class", "gt", "AP50", "P", "R", "TP", "FP", "FN"],
    [
        [
            row["name"],
            row["gt_instances"],
            f"{row['ap50']:.3f}",
            f"{row['precision']:.3f}",
            f"{row['recall']:.3f}",
            row["tp"],
            row["fp"],
            row["fn"],
        ]
        for row in weakest_ap
    ],
)}

### Lowest recall at submission confidence

{markdown_table(
    ["class", "gt", "AP50", "P", "R", "TP", "FP", "FN"],
    [
        [
            row["name"],
            row["gt_instances"],
            f"{row['ap50']:.3f}",
            f"{row['precision']:.3f}",
            f"{row['recall']:.3f}",
            row["tp"],
            row["fp"],
            row["fn"],
        ]
        for row in weakest_recall
    ],
)}

Rare-class pressure: {len(rare_critical)} classes have <5 validation instances; {len(rare_low)} additional classes have 5–19 instances.

## Small-object behavior

{markdown_table(
    ["bucket", "gt", "TP", "FP", "FN", "precision", "recall", "F1"],
    bucket_rows,
)}

Small-object operating point: precision={small_precision:.3f}, recall={small_recall:.3f}.

If small-object recall is much lower than medium/large, test higher `imgsz`, tiled inference, or small-object oversampling before changing the whole model family.

## Confusion patterns

{markdown_table(
    ["actual GT class", "predicted class", "count"],
    confusion_rows,
)}

## Recommendations

### Dima

- Retrain with targeted oversampling or augmentation for the bottom AP and bottom recall classes above.
- Prioritize classes with `gt >= 5` first because single-instance classes are too noisy for reliable conclusions.
- If rare classes dominate the bottom list, add selected synthetic examples or crop-paste examples for those exact SKUs.

### Vlad

- First post-processing experiment: run a confidence sweep and compare recall/FP growth on small objects.
- If small recall is weak, test `imgsz=1536` or tiled inference before aggressive NMS changes.
- If qualitative panels show duplicate boxes, tune NMS/WBF.

### Katya

- Verify that `predict.py` emits stable COCO `category_id`, not raw YOLO class indices.
- Keep clipping boxes to image bounds and dropping zero-area boxes.
- Check that image IDs in public/private prediction mode match organizer expectations.
"""


def main() -> int:
    args = parse_args()
    configure_logging(args.verbose)

    predictions = read_json(args.predictions)
    ground_truth = read_json(args.ground_truth)
    metrics = read_json(args.metrics)

    categories = category_lookup(ground_truth)

    match_payload = match_predictions(
        predictions=predictions,
        ground_truth=ground_truth,
        iou_threshold=args.iou_threshold,
    )

    rows = merge_class_rows(
        metrics=metrics,
        class_counts=match_payload["class_counts"],
    )

    write_class_csv(args.out_csv, rows)

    save_class_distribution(args.figures_dir, rows)
    save_bbox_area_distribution(args.figures_dir, ground_truth)
    save_rare_classes(args.figures_dir, rows)

    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(
        build_markdown(
            metrics=metrics,
            rows=rows,
            match_payload=match_payload,
            categories=categories,
            top_n=args.top_n,
        ),
        encoding="utf-8",
    )

    LOGGER.info("Wrote markdown summary: %s", args.out_md)
    LOGGER.info("Wrote class CSV: %s", args.out_csv)
    LOGGER.info("Wrote figures to: %s", args.figures_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())