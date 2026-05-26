from __future__ import annotations

from shelfsight.inference.detector import Detection


def weighted_boxes_fusion_available() -> bool:
    return False


def merge_same_class_detections(detections: list[Detection], iou_threshold: float = 0.70) -> list[Detection]:
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("IoU threshold must be in [0, 1]")

    kept: list[Detection] = []
    for detection in sorted(detections, key=lambda item: item.score, reverse=True):
        if any(
            detection.class_index == existing.class_index
            and _iou_xyxy(detection.xyxy, existing.xyxy) >= iou_threshold
            for existing in kept
        ):
            continue
        kept.append(detection)
    return sorted(kept, key=lambda item: item.score, reverse=True)


def _iou_xyxy(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second

    intersection_width = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    intersection_height = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = intersection_width * intersection_height
    if intersection <= 0.0:
        return 0.0

    first_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    second_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = first_area + second_area - intersection
    if union <= 0.0:
        return 0.0
    return intersection / union
