from __future__ import annotations

from shelfsight.inference.detector import Detection
from shelfsight.inference.ensemble import merge_same_class_detections


def test_merge_same_class_detections_removes_lower_score_duplicate() -> None:
    detections = [
        Detection(xyxy=(0, 0, 100, 100), score=0.9, class_index=1),
        Detection(xyxy=(5, 5, 105, 105), score=0.7, class_index=1),
    ]

    merged = merge_same_class_detections(detections, iou_threshold=0.70)

    assert merged == [detections[0]]


def test_merge_same_class_detections_keeps_different_classes_and_neighbors() -> None:
    detections = [
        Detection(xyxy=(0, 0, 100, 100), score=0.9, class_index=1),
        Detection(xyxy=(5, 5, 105, 105), score=0.7, class_index=2),
        Detection(xyxy=(90, 0, 190, 100), score=0.8, class_index=1),
    ]

    merged = merge_same_class_detections(detections, iou_threshold=0.70)

    assert merged == [detections[0], detections[2], detections[1]]
