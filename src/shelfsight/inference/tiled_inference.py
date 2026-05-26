from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from PIL import Image

from shelfsight.inference.detector import Detection


@dataclass(frozen=True)
class TileSettings:
    slice_width: int = 1024
    slice_height: int = 1024
    overlap_width_ratio: float = 0.25
    overlap_height_ratio: float = 0.25


@dataclass(frozen=True)
class Tile:
    left: int
    top: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height


class TileDetector(Protocol):
    def predict_source(self, source: Image.Image) -> list[Detection]:
        ...


def should_use_tiling(width: int, height: int, settings=None) -> bool:
    if settings is not None and not getattr(settings, "enable_tiling", False):
        return False
    return max(width, height) >= 1600 or min(width, height) >= 1200


def settings_from_inference(settings) -> TileSettings:
    tile_size = int(getattr(settings, "tile_size", 1024))
    tile_overlap = float(getattr(settings, "tile_overlap", 0.25))
    return TileSettings(
        slice_width=tile_size,
        slice_height=tile_size,
        overlap_width_ratio=tile_overlap,
        overlap_height_ratio=tile_overlap,
    )


def generate_tiles(image_width: int, image_height: int, settings: TileSettings) -> list[Tile]:
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Image dimensions must be positive")
    if settings.slice_width <= 0 or settings.slice_height <= 0:
        raise ValueError("Tile dimensions must be positive")

    tile_width = min(settings.slice_width, image_width)
    tile_height = min(settings.slice_height, image_height)
    step_x = _step_size(tile_width, settings.overlap_width_ratio)
    step_y = _step_size(tile_height, settings.overlap_height_ratio)

    xs = _axis_starts(length=image_width, tile_length=tile_width, step=step_x)
    ys = _axis_starts(length=image_height, tile_length=tile_height, step=step_y)
    return [
        Tile(left=x, top=y, width=min(tile_width, image_width - x), height=min(tile_height, image_height - y))
        for y in ys
        for x in xs
    ]


def offset_detection_to_image(detection: Detection, tile: Tile, image_width: int, image_height: int) -> Detection | None:
    x1, y1, x2, y2 = detection.xyxy
    clipped = _clip_xyxy(
        xyxy=(x1 + tile.left, y1 + tile.top, x2 + tile.left, y2 + tile.top),
        image_width=image_width,
        image_height=image_height,
    )
    if clipped is None:
        return None
    return Detection(
        xyxy=clipped,
        score=detection.score,
        class_index=detection.class_index,
        class_name=detection.class_name,
    )


def predict_tiled(
    detector: TileDetector,
    image_path: Path,
    image_width: int,
    image_height: int,
) -> list[Detection]:
    settings = settings_from_inference(getattr(detector, "settings", None))
    detections: list[Detection] = []
    with Image.open(image_path) as image:
        rgb_image = image.convert("RGB")
        for tile in generate_tiles(image_width=image_width, image_height=image_height, settings=settings):
            crop = rgb_image.crop((tile.left, tile.top, tile.right, tile.bottom))
            for detection in detector.predict_source(crop):
                offset = offset_detection_to_image(detection, tile, image_width=image_width, image_height=image_height)
                if offset is not None:
                    detections.append(offset)
    return detections


def _step_size(tile_length: int, overlap_ratio: float) -> int:
    if not 0.0 <= overlap_ratio < 1.0:
        raise ValueError("Tile overlap ratio must be in [0, 1)")
    return max(1, int(round(tile_length * (1.0 - overlap_ratio))))


def _axis_starts(length: int, tile_length: int, step: int) -> list[int]:
    if length <= tile_length:
        return [0]
    starts = list(range(0, max(length - tile_length, 0) + 1, step))
    last = length - tile_length
    if starts[-1] != last:
        starts.append(last)
    return starts


def _clip_xyxy(
    xyxy: tuple[float, float, float, float],
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float] | None:
    x1, y1, x2, y2 = xyxy
    left = min(max(float(x1), 0.0), float(image_width))
    top = min(max(float(y1), 0.0), float(image_height))
    right = min(max(float(x2), 0.0), float(image_width))
    bottom = min(max(float(y2), 0.0), float(image_height))
    if right <= left or bottom <= top:
        return None
    return (left, top, right, bottom)
