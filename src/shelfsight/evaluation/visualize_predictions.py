"""Render worst validation images as GT-vs-prediction panels.

Example:
    uv run python src/shelfsight/evaluation/visualize_predictions.py --predictions reports/val_predictions.json --ground-truth reports/val_ground_truth.json --k 24
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from local_score import bbox_iou_xywh, read_json  # noqa: E402

LOGGER = logging.getLogger("shelfsight.visualize_predictions")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Save qualitative GT-vs-prediction panels for worst validation images."
    )

    parser.add_argument("--predictions", type=Path, default=Path("reports/val_predictions.json"))
    parser.add_argument("--ground-truth", type=Path, default=Path("reports/val_ground_truth.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/figures/qualitative"))

    parser.add_argument("--k", type=int, default=24)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--score-threshold", type=float, default=0.0)
    parser.add_argument("--max-side", type=int, default=1400)
    parser.add_argument("--verbose", action="store_true")

    return parser.parse_args()


def configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )


def grouped_by_image(items: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    result: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for item in items:
        result[int(item["image_id"])].append(item)

    return result


def load_font(size: int) -> ImageFont.ImageFont:
    font_candidates = (
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    )

    for candidate in font_candidates:
        path = Path(candidate)

        if path.exists():
            return ImageFont.truetype(path.as_posix(), size=size)

    return ImageFont.load_default()


def category_lookup(ground_truth: dict[str, Any]) -> dict[int, str]:
    return {
        int(category["id"]): str(category["name"])
        for category in ground_truth.get("categories", [])
    }


def image_lookup(ground_truth: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {
        int(image["id"]): image
        for image in ground_truth.get("images", [])
    }


def color_for_category(category_id: int) -> tuple[int, int, int]:
    digest = hashlib.md5(
        str(category_id).encode("utf-8"),
        usedforsecurity=False,
    ).digest()

    return (
        64 + digest[0] % 160,
        64 + digest[1] % 160,
        64 + digest[2] % 160,
    )


def score_image_errors(
    predictions: list[dict[str, Any]],
    ground_truth: dict[str, Any],
    iou_threshold: float,
    score_threshold: float,
) -> list[dict[str, int]]:
    annotations_by_image = grouped_by_image(ground_truth.get("annotations", []))

    filtered_predictions = [
        prediction
        for prediction in predictions
        if float(prediction.get("score", 0.0)) >= score_threshold
    ]

    predictions_by_image = grouped_by_image(filtered_predictions)

    image_ids = sorted(set(annotations_by_image) | set(predictions_by_image))

    scores: list[dict[str, int]] = []

    for image_id in image_ids:
        annotations = annotations_by_image.get(image_id, [])
        image_predictions = sorted(
            predictions_by_image.get(image_id, []),
            key=lambda item: float(item.get("score", 0.0)),
            reverse=True,
        )

        matched_gt: set[int] = set()

        tp = 0
        fp = 0

        for prediction in image_predictions:
            best_index = None
            best_iou = 0.0

            for gt_index, annotation in enumerate(annotations):
                if gt_index in matched_gt:
                    continue

                if int(annotation["category_id"]) != int(prediction["category_id"]):
                    continue

                iou = bbox_iou_xywh(prediction["bbox"], annotation["bbox"])

                if iou > best_iou:
                    best_iou = iou
                    best_index = gt_index

            if best_index is not None and best_iou >= iou_threshold:
                matched_gt.add(best_index)
                tp += 1
            else:
                fp += 1

        fn = len(annotations) - len(matched_gt)

        scores.append(
            {
                "image_id": image_id,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "errors": fp + fn,
            }
        )

    return sorted(
        scores,
        key=lambda row: (row["errors"], row["fn"], row["fp"]),
        reverse=True,
    )


def resolve_image_path(image_info: dict[str, Any], ground_truth_path: Path) -> Path:
    if image_info.get("path"):
        path = Path(str(image_info["path"]))

        if path.exists():
            return path.resolve()

    file_name = Path(str(image_info["file_name"]))

    candidates = [
        file_name,
        ground_truth_path.parent / file_name,
        Path.cwd() / file_name,
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    raise FileNotFoundError(f"Cannot resolve image path for image info: {image_info}")


def resize_for_panel(image: Image.Image, max_side: int) -> tuple[Image.Image, float]:
    width, height = image.size

    scale = min(1.0, max_side / max(width, height))

    if scale >= 1.0:
        return image.copy(), 1.0

    new_size = (
        int(width * scale),
        int(height * scale),
    )

    return image.resize(new_size), scale


def label_text(category_name: str, score: float | None) -> str:
    if score is None:
        return category_name

    return f"{category_name} {score:.2f}"


def draw_boxes(
    image: Image.Image,
    boxes: list[dict[str, Any]],
    categories: dict[int, str],
    scale: float,
    title: str,
) -> Image.Image:
    panel = image.copy().convert("RGB")
    draw = ImageDraw.Draw(panel)

    font = load_font(max(12, int(15 * scale)))
    title_font = load_font(max(14, int(19 * scale)))

    draw.rectangle(
        [0, 0, panel.width, 30],
        fill=(255, 255, 255),
    )
    draw.text(
        (8, 5),
        title,
        fill=(0, 0, 0),
        font=title_font,
    )

    for item in boxes:
        category_id = int(item["category_id"])
        color = color_for_category(category_id)

        x, y, w, h = [
            float(value) * scale
            for value in item["bbox"]
        ]

        label = label_text(
            categories.get(category_id, f"cat_{category_id}"),
            item.get("score"),
        )

        draw.rectangle(
            [x, y, x + w, y + h],
            outline=color,
            width=max(2, int(3 * scale)),
        )

        text_bbox = draw.textbbox((x, y), label, font=font)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]

        y_text = max(31, y - text_height - 5)

        draw.rectangle(
            [x, y_text, x + text_width + 6, y_text + text_height + 4],
            fill=color,
        )
        draw.text(
            (x + 3, y_text + 2),
            label,
            fill=(255, 255, 255),
            font=font,
        )

    return panel


def make_side_by_side(left: Image.Image, right: Image.Image) -> Image.Image:
    height = max(left.height, right.height)

    canvas = Image.new(
        "RGB",
        (left.width + right.width + 12, height),
        (245, 245, 245),
    )

    canvas.paste(left, (0, 0))
    canvas.paste(right, (left.width + 12, 0))

    return canvas


def safe_stem(value: str) -> str:
    return "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in value
    )[:80]


def main() -> int:
    args = parse_args()
    configure_logging(args.verbose)

    predictions = read_json(args.predictions)
    ground_truth = read_json(args.ground_truth)

    categories = category_lookup(ground_truth)
    images = image_lookup(ground_truth)

    annotations_by_image = grouped_by_image(ground_truth.get("annotations", []))

    filtered_predictions = [
        prediction
        for prediction in predictions
        if float(prediction.get("score", 0.0)) >= args.score_threshold
    ]

    predictions_by_image = grouped_by_image(filtered_predictions)

    worst_images = score_image_errors(
        predictions=predictions,
        ground_truth=ground_truth,
        iou_threshold=args.iou_threshold,
        score_threshold=args.score_threshold,
    )[: args.k]

    args.out_dir.mkdir(parents=True, exist_ok=True)

    for rank, row in enumerate(worst_images, start=1):
        image_id = int(row["image_id"])
        image_info = images.get(image_id)

        if image_info is None:
            continue

        image_path = resolve_image_path(image_info, args.ground_truth)

        with Image.open(image_path) as raw_image:
            base_image, scale = resize_for_panel(
                raw_image.convert("RGB"),
                args.max_side,
            )

        gt_panel = draw_boxes(
            image=base_image,
            boxes=annotations_by_image.get(image_id, []),
            categories=categories,
            scale=scale,
            title=f"GT | image_id={image_id}",
        )

        pred_panel = draw_boxes(
            image=base_image,
            boxes=predictions_by_image.get(image_id, []),
            categories=categories,
            scale=scale,
            title=f"Pred | TP={row['tp']} FP={row['fp']} FN={row['fn']}",
        )

        combined = make_side_by_side(gt_panel, pred_panel)

        output_name = (
            f"{rank:02d}_"
            f"img{image_id}_"
            f"err{row['errors']}_"
            f"{safe_stem(Path(image_info['file_name']).stem)}.jpg"
        )

        combined.save(
            args.out_dir / output_name,
            quality=92,
        )

    LOGGER.info("Wrote %d qualitative panels to %s", len(worst_images), args.out_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())