from __future__ import annotations

from PIL import Image

from shelfsight.inference.detector import Detection, InferenceSettings
from shelfsight.inference.tiled_inference import (
    Tile,
    TileSettings,
    generate_tiles,
    offset_detection_to_image,
    predict_tiled,
    should_use_tiling,
)


def test_should_use_tiling_requires_enabled_setting() -> None:
    assert not should_use_tiling(2000, 1000, settings=InferenceSettings(enable_tiling=False))
    assert should_use_tiling(2000, 1000, settings=InferenceSettings(enable_tiling=True))
    assert not should_use_tiling(800, 800, settings=InferenceSettings(enable_tiling=True))


def test_generate_tiles_covers_edges() -> None:
    tiles = generate_tiles(
        image_width=2500,
        image_height=1300,
        settings=TileSettings(
            slice_width=1000,
            slice_height=1000,
            overlap_width_ratio=0.20,
            overlap_height_ratio=0.20,
        ),
    )

    assert tiles[0] == Tile(left=0, top=0, width=1000, height=1000)
    assert tiles[-1].right == 2500
    assert tiles[-1].bottom == 1300
    assert all(tile.right <= 2500 and tile.bottom <= 1300 for tile in tiles)


def test_offset_detection_to_image_offsets_and_clips() -> None:
    detection = Detection(xyxy=(900, 900, 1200, 1300), score=0.8, class_index=3)

    offset = offset_detection_to_image(
        detection=detection,
        tile=Tile(left=1000, top=500, width=1000, height=1000),
        image_width=2100,
        image_height=1600,
    )

    assert offset is not None
    assert offset.xyxy == (1900.0, 1400.0, 2100.0, 1600.0)
    assert offset.class_index == 3
    assert offset.score == 0.8


def test_predict_tiled_runs_detector_on_tiles_and_offsets_results(tmp_path) -> None:
    image_path = tmp_path / "image.jpg"
    Image.new("RGB", (1200, 800), color="white").save(image_path)
    detector = FakeTileDetector()

    detections = predict_tiled(detector=detector, image_path=image_path, image_width=1200, image_height=800)

    assert len(detector.seen_sizes) == 2
    assert detector.seen_sizes == [(800, 800), (800, 800)]
    assert [detection.xyxy for detection in detections] == [
        (10.0, 20.0, 50.0, 60.0),
        (410.0, 20.0, 450.0, 60.0),
    ]


class FakeTileDetector:
    settings = InferenceSettings(tile_size=800, tile_overlap=0.50)

    def __init__(self) -> None:
        self.seen_sizes: list[tuple[int, int]] = []

    def predict_source(self, source: Image.Image) -> list[Detection]:
        self.seen_sizes.append(source.size)
        return [Detection(xyxy=(10, 20, 50, 60), score=0.8, class_index=1)]
