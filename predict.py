import argparse
import gc
import json
import os
from pathlib import Path

import torch
from ultralytics import YOLO

from shelfsight.inference.image_ids import discover_images, load_image_id_mapping, resolve_image_id


def env_str(name: str, default: str) -> str:
    return os.environ.get(name, default)


def env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))


def env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.lower() in {"1", "true", "yes", "y", "on"}


def load_taxonomy(path: Path) -> dict[str, int]:
    data = json.load(open(path, encoding="utf-8"))
    categories = data["categories"] if isinstance(data, dict) and "categories" in data else data
    return {str(c["name"]): int(c["id"]) for c in categories}


def default_model_reference(repo_root: Path) -> str:
    local_model = repo_root / "weights" / "model.pt"
    if local_model.exists():
        return str(local_model)
    return "yolo11n.pt"


def resolve_model_reference(raw: str, repo_root: Path) -> str:
    candidate = Path(raw).expanduser()
    repo_candidate = repo_root / candidate

    if candidate.is_absolute():
        if not candidate.exists():
            raise FileNotFoundError(f"SHELFSIGHT_MODEL points to a missing file: {candidate}")
        return str(candidate)

    if repo_candidate.exists():
        return str(repo_candidate)

    if "/" in raw or "\\" in raw:
        raise FileNotFoundError(
            f"SHELFSIGHT_MODEL points to a missing file relative to the repository root: {repo_candidate}"
        )

    return raw


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ShelfSight detector and write COCO detection predictions.")
    parser.add_argument("--input", required=True, help="Directory containing images.")
    parser.add_argument("--output", required=True, help="Output predictions JSON path.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    input_dir = Path(args.input)
    output_path = Path(args.output)

    model_ref = resolve_model_reference(
        env_str("SHELFSIGHT_MODEL", default_model_reference(repo_root)),
        repo_root=repo_root,
    )
    taxonomy_path = Path(env_str("SHELFSIGHT_TAXONOMY", str(repo_root / "taxonomy.json")))

    imgsz = env_int("SHELFSIGHT_IMGSZ", 1024)
    conf = env_float("SHELFSIGHT_CONF", 0.001)
    iou = env_float("SHELFSIGHT_IOU", 0.70)
    max_det = env_int("SHELFSIGHT_MAX_DET", 500)
    batch = env_int("SHELFSIGHT_BATCH", 1)

    cuda = torch.cuda.is_available()
    device = env_str("SHELFSIGHT_DEVICE", "0" if cuda else "cpu")
    half = env_bool("SHELFSIGHT_HALF", cuda)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    if not taxonomy_path.exists():
        raise FileNotFoundError(f"taxonomy.json not found: {taxonomy_path}")

    image_paths = discover_images(input_dir)
    if not image_paths:
        raise RuntimeError(f"No images found in {input_dir}")

    if env_bool("SHELFSIGHT_SKIP_MODEL", False):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump([], f)
        print(f"SHELFSIGHT_SKIP_MODEL=1; wrote empty predictions to {output_path}")
        return

    category_id_by_name = load_taxonomy(taxonomy_path)
    image_id_by_name = load_image_id_mapping(input_dir=input_dir, repo_root=repo_root)
    if image_id_by_name:
        print(f"Loaded {len(image_id_by_name)} image-id mapping keys")

    model = YOLO(model_ref)

    model_names = {str(v) for v in model.names.values()}
    missing = model_names - set(category_id_by_name)
    if missing:
        raise RuntimeError(f"Model classes missing from taxonomy: {sorted(missing)[:30]}")

    print("ShelfSight inference config:")
    print(f"  model:   {model_ref}")
    print(f"  classes: {len(model.names)}")
    print(f"  input:   {input_dir}")
    print(f"  images:  {len(image_paths)}")
    print(f"  imgsz:   {imgsz}")
    print(f"  conf:    {conf}")
    print(f"  iou:     {iou}")
    print(f"  max_det: {max_det}")
    print(f"  batch:   {batch}")
    print(f"  device:  {device}")
    print(f"  half:    {half}")

    predictions = []

    for idx, original_path in enumerate(image_paths):
        with torch.inference_mode():
            result = model.predict(
                source=str(original_path),
                imgsz=imgsz,
                conf=conf,
                iou=iou,
                max_det=max_det,
                batch=batch,
                device=device,
                half=half,
                verbose=False,
                stream=False,
            )[0]

        image_id = resolve_image_id(image_path=original_path, input_dir=input_dir, mapping=image_id_by_name)
        image_height, image_width = result.orig_shape[:2]

        if result.boxes is None or len(result.boxes) == 0:
            if cuda:
                torch.cuda.empty_cache()
            continue

        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)

        for box, score, cls_idx in zip(boxes, scores, classes):
            x1, y1, x2, y2 = map(float, box)
            x1 = min(max(x1, 0.0), float(image_width))
            y1 = min(max(y1, 0.0), float(image_height))
            x2 = min(max(x2, 0.0), float(image_width))
            y2 = min(max(y2, 0.0), float(image_height))
            w = x2 - x1
            h = y2 - y1

            if w <= 0 or h <= 0:
                continue

            class_name = str(model.names[int(cls_idx)])
            category_id = category_id_by_name[class_name]

            predictions.append({
                "image_id": int(image_id),
                "category_id": int(category_id),
                "bbox": [round(x1, 3), round(y1, 3), round(w, 3), round(h, 3)],
                "score": round(float(score), 6),
            })

        del result
        if cuda:
            torch.cuda.empty_cache()
        if idx % 25 == 0:
            gc.collect()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(predictions, f, separators=(",", ":"))

    print(f"Wrote {len(predictions)} predictions to {output_path}")


if __name__ == "__main__":
    main()
