from __future__ import annotations

from shelfsight.inference.coco_writer import xyxy_to_xywh_clipped


def test_xyxy_to_xywh_clipped_inside_image() -> None:
    assert xyxy_to_xywh_clipped([10, 20, 30, 50], 100, 100) == [10.0, 20.0, 20.0, 30.0]


def test_xyxy_to_xywh_clipped_clips_to_bounds() -> None:
    assert xyxy_to_xywh_clipped([-5, 10, 110, 25], 100, 40) == [0.0, 10.0, 100.0, 15.0]


def test_xyxy_to_xywh_clipped_drops_empty_box() -> None:
    assert xyxy_to_xywh_clipped([10, 10, 10, 20], 100, 100) is None
