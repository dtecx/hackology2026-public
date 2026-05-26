from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlretrieve

from PIL import Image

from shelfsight.inference.config import parse_optional_bool


@dataclass(frozen=True)
class Detection:
    xyxy: tuple[float, float, float, float]
    score: float
    class_index: int
    class_name: str | None = None


@dataclass(frozen=True)
class InferenceSettings:
    imgsz: int = 1024
    conf: float = 0.01
    iou: float = 0.70
    max_det: int = 500
    half: bool | None = None
    enable_tiling: bool = False
    tile_size: int = 1024
    tile_overlap: float = 0.25
    merge_iou: float = 0.70

    @classmethod
    def from_env(cls) -> "InferenceSettings":
        return cls(
            imgsz=int(os.environ.get("SHELFSIGHT_IMGSZ", "1024")),
            conf=float(os.environ.get("SHELFSIGHT_CONF", "0.01")),
            iou=float(os.environ.get("SHELFSIGHT_IOU", "0.70")),
            max_det=int(os.environ.get("SHELFSIGHT_MAX_DET", "500")),
            half=parse_optional_bool(os.environ.get("SHELFSIGHT_HALF")),
            enable_tiling=parse_optional_bool(os.environ.get("SHELFSIGHT_ENABLE_TILING")) or False,
            tile_size=int(os.environ.get("SHELFSIGHT_TILE_SIZE", "1024")),
            tile_overlap=float(os.environ.get("SHELFSIGHT_TILE_OVERLAP", "0.25")),
            merge_iou=float(os.environ.get("SHELFSIGHT_MERGE_IOU", "0.70")),
        )


class UltralyticsDetector:
    def __init__(self, model_ref: str | Path, settings: InferenceSettings | None = None) -> None:
        from ultralytics import YOLO

        self.settings = settings or InferenceSettings.from_env()
        self.model = YOLO(str(model_ref))
        self.device = _default_device()
        if self.settings.half is None:
            self.use_half = self.device != "cpu"
        else:
            self.use_half = self.settings.half and self.device != "cpu"

    @classmethod
    def from_default(cls, repo_root: Path) -> "UltralyticsDetector":
        override = os.environ.get("SHELFSIGHT_MODEL")
        model_ref = (
            _resolve_override_model_reference(override, repo_root=repo_root)
            if override
            else resolve_model_reference(repo_root=repo_root)
        )
        return cls(model_ref=model_ref)

    def predict(self, image_path: Path) -> list[Detection]:
        from shelfsight.inference.ensemble import merge_same_class_detections
        from shelfsight.inference.tiled_inference import predict_tiled, should_use_tiling

        if self.settings.enable_tiling:
            with Image.open(image_path) as image:
                width, height = image.size
            if should_use_tiling(width, height, settings=self.settings):
                return merge_same_class_detections(
                    predict_tiled(detector=self, image_path=image_path, image_width=width, image_height=height),
                    iou_threshold=self.settings.merge_iou,
                )

        return self.predict_source(image_path)

    def predict_source(self, source: str | Path | Image.Image) -> list[Detection]:
        results = self.model.predict(
            source=str(source) if isinstance(source, Path) else source,
            imgsz=self.settings.imgsz,
            conf=self.settings.conf,
            iou=self.settings.iou,
            max_det=self.settings.max_det,
            device=self.device,
            half=self.use_half,
            verbose=False,
        )
        return self._detections_from_results(results)

    def _detections_from_results(self, results) -> list[Detection]:
        detections: list[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            names = getattr(result, "names", {}) or {}
            for idx in range(len(boxes)):
                class_index = int(boxes.cls[idx].item())
                class_name = names.get(class_index)
                x1, y1, x2, y2 = (float(value) for value in boxes.xyxy[idx].tolist())
                detections.append(
                    Detection(
                        xyxy=(x1, y1, x2, y2),
                        score=float(boxes.conf[idx].item()),
                        class_index=class_index,
                        class_name=class_name,
                    )
                )
        return detections


def resolve_model_reference(repo_root: Path) -> str | Path:
    manifest_path = repo_root / "weights" / "manifest.json"
    if not manifest_path.exists():
        return "yolo11n.pt"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model_entry = manifest.get("main_model", {})
    filename = model_entry.get("filename", "yolo11n.pt")
    host = model_entry.get("host", "ultralytics")

    local_path = repo_root / "weights" / filename
    if local_path.exists():
        _verify_sha256_if_present(local_path, model_entry.get("sha256"))
        return local_path

    if host == "local":
        raise FileNotFoundError(f"Local weight file is missing: {local_path}")
    if host == "ultralytics":
        return filename
    if host == "huggingface":
        return _download_from_hugging_face(model_entry)
    if host == "url":
        return _download_from_url(model_entry, repo_root=repo_root)

    raise ValueError(f"Unsupported weight host {host!r} in {manifest_path}")


def _resolve_override_model_reference(override: str, repo_root: Path) -> str | Path:
    override_path = Path(override).expanduser()
    repo_relative_path = repo_root / override_path
    path_like = override_path.is_absolute() or "/" in override or "\\" in override

    if override_path.is_absolute():
        if not override_path.exists():
            raise FileNotFoundError(f"SHELFSIGHT_MODEL points to a missing file: {override_path}")
        return override_path

    if repo_relative_path.exists():
        return repo_relative_path

    if path_like:
        raise FileNotFoundError(
            f"SHELFSIGHT_MODEL points to a missing file relative to the repository root: {repo_relative_path}"
        )

    return override


def _download_from_hugging_face(model_entry: dict) -> Path:
    from huggingface_hub import hf_hub_download

    required = ("repo_id", "filename", "revision")
    missing = [key for key in required if not model_entry.get(key)]
    if missing:
        raise ValueError(f"Hugging Face weight entry is missing: {missing}")

    downloaded = Path(
        hf_hub_download(
            repo_id=model_entry["repo_id"],
            filename=model_entry["filename"],
            revision=model_entry["revision"],
        )
    )
    _verify_sha256_if_present(downloaded, model_entry.get("sha256"))
    return downloaded


def _download_from_url(model_entry: dict, repo_root: Path) -> Path:
    url = model_entry.get("url")
    filename = model_entry.get("filename")
    if not url or not filename:
        raise ValueError("URL weight entry must include url and filename")

    target = repo_root / "weights" / filename
    if target.exists():
        _verify_sha256_if_present(target, model_entry.get("sha256"))
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(url, target)
    _verify_sha256_if_present(target, model_entry.get("sha256"))
    return target


def _verify_sha256_if_present(path: Path, expected_sha256: str | None) -> None:
    if not expected_sha256:
        return
    digest_builder = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest_builder.update(chunk)
    digest = digest_builder.hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"SHA256 mismatch for {path}: expected {expected_sha256}, got {digest}")


def _default_device() -> str:
    try:
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"
