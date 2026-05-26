"""Run local ShelfSight validation and COCO-style scoring.

Example:
    uv run python src/shelfsight/evaluation/local_score.py --weights runs/detect/train/weights/best.pt --data data/yolo_custom/data.yaml --taxonomy taxonomy.json
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO

LOGGER = logging.getLogger("shelfsight.local_score")

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class ClassSpec:
    yolo_index: int
    name: str
    category_id: int


@dataclass(frozen=True)
class MatchSummary:
    tp: int
    fp: int
    fn: int

    @property
    def precision(self) -> float:
        if self.tp + self.fp == 0:
            return 0.0
        return self.tp / (self.tp + self.fp)

    @property
    def recall(self) -> float:
        if self.tp + self.fn == 0:
            return 0.0
        return self.tp / (self.tp + self.fn)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run YOLO validation inference and score predictions with COCOeval."
    )
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--taxonomy", type=Path, default=Path("taxonomy.json"))

    parser.add_argument("--predictions", type=Path, default=Path("reports/val_predictions.json"))
    parser.add_argument("--ground-truth", type=Path, default=Path("reports/val_ground_truth.json"))
    parser.add_argument("--out-json", type=Path, default=Path("reports/local_metrics.json"))

    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.70)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--max-det", type=int, default=1000)

    parser.add_argument("--limit-images", type=int, default=None)
    parser.add_argument("--verbose", action="store_true")

    return parser.parse_args()


def configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def load_data_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"data.yaml not found: {path}")

    data = yaml.safe_load(path.read_text(encoding="utf-8"))

    if not isinstance(data, dict):
        raise ValueError("data.yaml must be a YAML mapping")

    if "val" not in data:
        raise ValueError("data.yaml must contain 'val' split")

    if "names" not in data:
        raise ValueError("data.yaml must contain class names under 'names'")

    return data


def parse_yolo_names(names: Any) -> dict[int, str]:
    if isinstance(names, list):
        return {idx: str(name) for idx, name in enumerate(names)}

    if isinstance(names, dict):
        return {int(idx): str(name) for idx, name in names.items()}

    raise ValueError(f"Unsupported YOLO names format: {type(names).__name__}")


def dataset_root(data_yaml: Path, data: dict[str, Any]) -> Path:
    raw_root = data.get("path", "")
    root = Path(raw_root)

    if root.is_absolute():
        return root.resolve()

    return (data_yaml.parent / root).resolve()


def resolve_split_path(root: Path, split_value: str | Path) -> Path:
    split_path = Path(split_value)

    if split_path.is_absolute():
        return split_path.resolve()

    candidate = (root / split_path).resolve()

    if candidate.exists():
        return candidate

    return (root.parent / split_path).resolve()


def list_images_from_split(split_path: Path) -> list[Path]:
    if split_path.is_file() and split_path.suffix.lower() == ".txt":
        base = split_path.parent
        images: list[Path] = []

        for raw_line in split_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()

            if not line:
                continue

            path = Path(line)
            images.append(path if path.is_absolute() else (base / path).resolve())

        return sorted(images)

    if split_path.is_dir():
        return sorted(
            path.resolve()
            for path in split_path.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )

    raise FileNotFoundError(f"Validation split path not found: {split_path}")


def find_label_path(image_path: Path) -> Path:
    parts = list(image_path.parts)

    for index in range(len(parts) - 1, -1, -1):
        if parts[index] == "images":
            label_parts = parts[:]
            label_parts[index] = "labels"
            return Path(*label_parts).with_suffix(".txt")

    return image_path.with_suffix(".txt")


def read_image_size(image_path: Path) -> tuple[int, int]:
    with Image.open(image_path) as image:
        return image.size


def yolo_box_to_coco(values: list[float], width: int, height: int) -> list[float]:
    cx, cy, bw, bh = values

    x = (cx - bw / 2.0) * width
    y = (cy - bh / 2.0) * height
    w = bw * width
    h = bh * height

    x = max(0.0, min(float(width), x))
    y = max(0.0, min(float(height), y))
    w = max(0.0, min(float(width) - x, w))
    h = max(0.0, min(float(height) - y, h))

    return [round(x, 3), round(y, 3), round(w, 3), round(h, 3)]


def parse_yolo_label_file(label_path: Path, width: int, height: int) -> list[tuple[int, list[float]]]:
    if not label_path.exists():
        return []

    result: list[tuple[int, list[float]]] = []

    for line_number, raw_line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()

        if not line:
            continue

        pieces = line.split()

        if len(pieces) < 5:
            raise ValueError(f"Invalid YOLO label at {label_path}:{line_number}: {raw_line}")

        class_index = int(float(pieces[0]))
        box_values = [float(value) for value in pieces[1:5]]
        result.append((class_index, yolo_box_to_coco(box_values, width, height)))

    return result


def normalize_name(value: str) -> str:
    return "".join(ch.lower() for ch in value.strip() if ch.isalnum())


def extract_taxonomy_categories(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]

    if not isinstance(payload, dict):
        return []

    for key in ("categories", "products", "taxonomy", "classes"):
        value = payload.get(key)

        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]

    return []


def extract_explicit_mapping(payload: Any) -> dict[int, int]:
    if not isinstance(payload, dict):
        return {}

    for key in (
        "yolo_idx_to_category_id",
        "yolo_to_category_id",
        "yolo_to_coco",
        "class_to_category_id",
    ):
        value = payload.get(key)

        if isinstance(value, dict):
            return {int(k): int(v) for k, v in value.items()}

    return {}


def get_category_name(item: dict[str, Any]) -> str | None:
    for key in ("name", "sku", "label", "class_name", "product_name"):
        value = item.get(key)

        if value is not None:
            return str(value)

    return None


def get_category_id(item: dict[str, Any]) -> int | None:
    for key in ("id", "category_id", "coco_id"):
        value = item.get(key)

        if value is not None:
            return int(value)

    return None


def get_yolo_index(item: dict[str, Any]) -> int | None:
    for key in ("yolo_id", "yolo_index", "class_id", "train_id", "index"):
        value = item.get(key)

        if value is not None:
            return int(value)

    return None


def resolve_class_specs(yolo_names: dict[int, str], taxonomy_path: Path) -> tuple[list[ClassSpec], list[str]]:
    findings: list[str] = []

    if not taxonomy_path.exists():
        findings.append(
            "P0: taxonomy.json not found. Temporary local validation used YOLO indices as category IDs. "
            "Katya must verify final predict.py category mapping."
        )
        return [ClassSpec(idx, name, idx) for idx, name in yolo_names.items()], findings

    payload = read_json(taxonomy_path)
    explicit_mapping = extract_explicit_mapping(payload)
    categories = extract_taxonomy_categories(payload)

    categories_by_name: dict[str, dict[str, Any]] = {}
    categories_by_yolo_index: dict[int, dict[str, Any]] = {}

    for item in categories:
        cat_name = get_category_name(item)
        cat_id = get_category_id(item)
        yolo_index = get_yolo_index(item)

        if cat_name is not None and cat_id is not None:
            categories_by_name[normalize_name(cat_name)] = item

        if yolo_index is not None and cat_id is not None:
            categories_by_yolo_index[yolo_index] = item

    specs: list[ClassSpec] = []
    missing: list[str] = []

    for yolo_index, yolo_name in yolo_names.items():
        if yolo_index in explicit_mapping:
            specs.append(ClassSpec(yolo_index, yolo_name, explicit_mapping[yolo_index]))
            continue

        if yolo_index in categories_by_yolo_index:
            item = categories_by_yolo_index[yolo_index]
            specs.append(ClassSpec(yolo_index, yolo_name, int(get_category_id(item))))
            continue

        item = categories_by_name.get(normalize_name(yolo_name))

        if item is not None:
            specs.append(ClassSpec(yolo_index, yolo_name, int(get_category_id(item))))
            continue

        missing.append(f"{yolo_index}:{yolo_name}")

    if missing:
        raise ValueError(
            "Cannot map YOLO classes to COCO category_id. Missing: "
            + ", ".join(missing[:30])
        )

    findings.append(f"Taxonomy mapping loaded from {taxonomy_path.as_posix()}.")

    return specs, findings


def build_ground_truth_coco(
    image_paths: list[Path],
    class_specs: list[ClassSpec],
    data_yaml: Path,
    taxonomy_path: Path,
) -> tuple[dict[str, Any], dict[Path, int]]:
    category_by_yolo = {spec.yolo_index: spec.category_id for spec in class_specs}

    categories = [
        {
            "id": spec.category_id,
            "name": spec.name,
            "supercategory": "product",
        }
        for spec in sorted(class_specs, key=lambda item: item.category_id)
    ]

    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    path_to_image_id: dict[Path, int] = {}

    annotation_id = 1

    for image_id, image_path in enumerate(image_paths, start=1):
        width, height = read_image_size(image_path)

        path_to_image_id[image_path] = image_id

        images.append(
            {
                "id": image_id,
                "file_name": image_path.name,
                "path": image_path.as_posix(),
                "width": width,
                "height": height,
            }
        )

        label_path = find_label_path(image_path)

        for yolo_class, bbox in parse_yolo_label_file(label_path, width, height):
            if yolo_class not in category_by_yolo:
                raise ValueError(f"YOLO class {yolo_class} has no category mapping: {image_path}")

            if bbox[2] <= 0 or bbox[3] <= 0:
                continue

            annotations.append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": category_by_yolo[yolo_class],
                    "bbox": bbox,
                    "area": round(bbox[2] * bbox[3], 3),
                    "iscrowd": 0,
                }
            )

            annotation_id += 1

    coco = {
        "info": {
            "description": "ShelfSight local validation ground truth generated from YOLO labels",
            "data_yaml": data_yaml.as_posix(),
            "taxonomy": taxonomy_path.as_posix(),
        },
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }

    return coco, path_to_image_id


def xyxy_to_xywh_clipped(xyxy: Iterable[float], width: int, height: int) -> list[float] | None:
    x1, y1, x2, y2 = [float(value) for value in xyxy]

    x1 = max(0.0, min(float(width), x1))
    y1 = max(0.0, min(float(height), y1))
    x2 = max(0.0, min(float(width), x2))
    y2 = max(0.0, min(float(height), y2))

    w = x2 - x1
    h = y2 - y1

    if w <= 0 or h <= 0:
        return None

    return [round(x1, 3), round(y1, 3), round(w, 3), round(h, 3)]


def run_yolo_predictions(
    weights: Path,
    image_paths: list[Path],
    path_to_image_id: dict[Path, int],
    class_specs: list[ClassSpec],
    conf: float,
    iou: float,
    imgsz: int,
    batch: int,
    device: str,
    max_det: int,
) -> list[dict[str, Any]]:
    class_to_category = {spec.yolo_index: spec.category_id for spec in class_specs}

    model = YOLO(str(weights))

    predictions: list[dict[str, Any]] = []

    results = model.predict(
        source=[path.as_posix() for path in image_paths],
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        batch=batch,
        device=device,
        max_det=max_det,
        verbose=False,
        stream=True,
    )

    for result in results:
        image_path = Path(result.path).resolve()
        image_id = path_to_image_id.get(image_path)

        if image_id is None:
            LOGGER.warning("Skipping unexpected image path: %s", image_path)
            continue

        boxes = result.boxes

        if boxes is None or len(boxes) == 0:
            continue

        width = int(result.orig_shape[1])
        height = int(result.orig_shape[0])

        for xyxy, score, cls in zip(
            boxes.xyxy.cpu().tolist(),
            boxes.conf.cpu().tolist(),
            boxes.cls.cpu().tolist(),
        ):
            yolo_class = int(cls)
            category_id = class_to_category.get(yolo_class)

            if category_id is None:
                raise ValueError(f"Predicted class {yolo_class} has no category_id mapping")

            bbox = xyxy_to_xywh_clipped(xyxy, width, height)

            if bbox is None:
                continue

            predictions.append(
                {
                    "image_id": image_id,
                    "category_id": category_id,
                    "bbox": bbox,
                    "score": round(float(score), 6),
                }
            )

    return predictions


def compute_coco_eval(
    predictions: list[dict[str, Any]],
    ground_truth: dict[str, Any],
) -> COCOeval | None:
    if not predictions:
        return None

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = ground_truth
        coco_gt.createIndex()

        coco_dt = coco_gt.loadRes(predictions)

        coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
        coco_eval.params.imgIds = sorted(image["id"] for image in ground_truth["images"])
        coco_eval.params.catIds = sorted(category["id"] for category in ground_truth["categories"])
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

    return coco_eval


def safe_stat(value: float) -> float:
    if value is None or value < 0 or math.isnan(value):
        return 0.0

    return float(value)


def per_class_ap(
    coco_eval: COCOeval | None,
    categories: list[dict[str, Any]],
) -> dict[int, dict[str, float]]:
    result = {
        int(category["id"]): {
            "ap50": 0.0,
            "ap5095": 0.0,
        }
        for category in categories
    }

    if coco_eval is None:
        return result

    precision = coco_eval.eval["precision"]

    for category_index, category_id in enumerate(coco_eval.params.catIds):
        precision_50 = precision[0, :, category_index, 0, -1]
        precision_all = precision[:, :, category_index, 0, -1]

        valid_50 = precision_50[precision_50 > -1]
        valid_all = precision_all[precision_all > -1]

        result[int(category_id)] = {
            "ap50": float(valid_50.mean()) if valid_50.size else 0.0,
            "ap5095": float(valid_all.mean()) if valid_all.size else 0.0,
        }

    return result


def bbox_iou_xywh(a: list[float], b: list[float]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b

    ax2 = ax1 + aw
    ay2 = ay1 + ah
    bx2 = bx1 + bw
    by2 = by1 + bh

    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))

    intersection = inter_w * inter_h
    union = aw * ah + bw * bh - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def greedy_match_counts(
    predictions: list[dict[str, Any]],
    ground_truth: dict[str, Any],
    iou_threshold: float = 0.5,
) -> dict[int, MatchSummary]:
    category_ids = [int(category["id"]) for category in ground_truth["categories"]]

    raw_counts = {
        category_id: {
            "tp": 0,
            "fp": 0,
            "fn": 0,
        }
        for category_id in category_ids
    }

    gts_by_image_class: dict[tuple[int, int], list[dict[str, Any]]] = {}
    preds_by_image_class: dict[tuple[int, int], list[dict[str, Any]]] = {}

    for annotation in ground_truth["annotations"]:
        key = (int(annotation["image_id"]), int(annotation["category_id"]))
        gts_by_image_class.setdefault(key, []).append(annotation)

    for prediction in predictions:
        key = (int(prediction["image_id"]), int(prediction["category_id"]))
        preds_by_image_class.setdefault(key, []).append(prediction)

    all_keys = set(gts_by_image_class) | set(preds_by_image_class)

    for key in all_keys:
        category_id = key[1]
        gts = gts_by_image_class.get(key, [])
        preds = sorted(
            preds_by_image_class.get(key, []),
            key=lambda item: float(item.get("score", 0.0)),
            reverse=True,
        )

        matched_gt: set[int] = set()

        for prediction in preds:
            best_index = None
            best_iou = 0.0

            for gt_index, annotation in enumerate(gts):
                if gt_index in matched_gt:
                    continue

                iou = bbox_iou_xywh(prediction["bbox"], annotation["bbox"])

                if iou > best_iou:
                    best_iou = iou
                    best_index = gt_index

            if best_index is not None and best_iou >= iou_threshold:
                matched_gt.add(best_index)
                raw_counts[category_id]["tp"] += 1
            else:
                raw_counts[category_id]["fp"] += 1

        raw_counts[category_id]["fn"] += len(gts) - len(matched_gt)

    return {
        category_id: MatchSummary(**values)
        for category_id, values in raw_counts.items()
    }


def build_metrics_payload(
    predictions: list[dict[str, Any]],
    ground_truth: dict[str, Any],
    coco_eval: COCOeval | None,
    matches: dict[int, MatchSummary],
    ap_by_class: dict[int, dict[str, float]],
    args: argparse.Namespace,
    findings: list[str],
) -> dict[str, Any]:
    stats = coco_eval.stats.tolist() if coco_eval is not None else [0.0] * 12

    categories = sorted(
        ground_truth["categories"],
        key=lambda item: int(item["id"]),
    )

    class_rows = []

    for category in categories:
        category_id = int(category["id"])
        match = matches[category_id]
        ap = ap_by_class[category_id]

        class_rows.append(
            {
                "category_id": category_id,
                "name": category["name"],
                "ap50": round(ap["ap50"], 6),
                "ap5095": round(ap["ap5095"], 6),
                "precision_at_conf": round(match.precision, 6),
                "recall_at_conf": round(match.recall, 6),
                "tp": match.tp,
                "fp": match.fp,
                "fn": match.fn,
                "gt_instances": match.tp + match.fn,
            }
        )

    return {
        "setup": {
            "weights": args.weights.as_posix(),
            "data": args.data.as_posix(),
            "taxonomy": args.taxonomy.as_posix(),
            "conf": args.conf,
            "nms_iou": args.iou,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "device": args.device,
            "max_det": args.max_det,
            "validation_images": len(ground_truth["images"]),
            "ground_truth_annotations": len(ground_truth["annotations"]),
            "predictions": len(predictions),
        },
        "headline": {
            "map50": round(safe_stat(stats[1]), 6),
            "map5095": round(safe_stat(stats[0]), 6),
            "map50_small": round(safe_stat(stats[3]), 6),
            "map50_medium": round(safe_stat(stats[4]), 6),
            "map50_large": round(safe_stat(stats[5]), 6),
        },
        "classes": class_rows,
        "findings": findings,
    }


def print_metrics_table(metrics: dict[str, Any], limit: int = 20) -> None:
    headline = metrics["headline"]

    print()
    print("Headline metrics")
    print("----------------")
    print(f"mAP@0.5      : {headline['map50']:.4f}")
    print(f"mAP@0.5:0.95 : {headline['map5095']:.4f}")
    print(f"val images   : {metrics['setup']['validation_images']}")
    print(f"GT boxes     : {metrics['setup']['ground_truth_annotations']}")
    print(f"predictions  : {metrics['setup']['predictions']}")

    rows = sorted(
        metrics["classes"],
        key=lambda row: (
            row["ap50"],
            row["recall_at_conf"],
            -row["gt_instances"],
        ),
    )[:limit]

    print()
    print("Worst classes by AP@0.5")
    print("-----------------------")
    print(f"{'id':<6} {'class':<36} {'gt':<6} {'AP50':<8} {'P':<8} {'R':<8} {'TP':<6} {'FP':<6} {'FN':<6}")

    for row in rows:
        print(
            f"{row['category_id']:<6} "
            f"{row['name'][:35]:<36} "
            f"{row['gt_instances']:<6} "
            f"{row['ap50']:<8.3f} "
            f"{row['precision_at_conf']:<8.3f} "
            f"{row['recall_at_conf']:<8.3f} "
            f"{row['tp']:<6} "
            f"{row['fp']:<6} "
            f"{row['fn']:<6}"
        )


def main() -> int:
    args = parse_args()
    configure_logging(args.verbose)

    args.weights = args.weights.resolve()
    args.data = args.data.resolve()
    args.taxonomy = args.taxonomy.resolve()

    data = load_data_yaml(args.data)
    root = dataset_root(args.data, data)
    split_path = resolve_split_path(root, data["val"])

    image_paths = list_images_from_split(split_path)

    if args.limit_images is not None:
        image_paths = image_paths[: args.limit_images]

    if not image_paths:
        raise ValueError(f"No validation images found in {split_path}")

    LOGGER.info("Validation images: %d", len(image_paths))

    yolo_names = parse_yolo_names(data["names"])
    class_specs, findings = resolve_class_specs(yolo_names, args.taxonomy)

    ground_truth, path_to_image_id = build_ground_truth_coco(
        image_paths=image_paths,
        class_specs=class_specs,
        data_yaml=args.data,
        taxonomy_path=args.taxonomy,
    )

    predictions = run_yolo_predictions(
        weights=args.weights,
        image_paths=image_paths,
        path_to_image_id=path_to_image_id,
        class_specs=class_specs,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        max_det=args.max_det,
    )

    coco_eval = compute_coco_eval(predictions, ground_truth)
    matches = greedy_match_counts(predictions, ground_truth)
    ap_by_class = per_class_ap(coco_eval, ground_truth["categories"])

    metrics = build_metrics_payload(
        predictions=predictions,
        ground_truth=ground_truth,
        coco_eval=coco_eval,
        matches=matches,
        ap_by_class=ap_by_class,
        args=args,
        findings=findings,
    )

    write_json(args.predictions, predictions)
    write_json(args.ground_truth, ground_truth)
    write_json(args.out_json, metrics)

    print_metrics_table(metrics)

    LOGGER.info("Wrote predictions: %s", args.predictions)
    LOGGER.info("Wrote ground truth: %s", args.ground_truth)
    LOGGER.info("Wrote metrics: %s", args.out_json)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
