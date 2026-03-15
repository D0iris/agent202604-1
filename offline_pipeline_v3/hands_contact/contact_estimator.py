"""Estimate hand-target contact state from hand geometry and target masks."""

from __future__ import annotations

import math


def estimate_contact_state(
    *,
    hand_records: list[dict],
    target_record: dict | None,
    near_threshold_px: float,
    touch_threshold_px: float,
) -> dict:
    if target_record is None:
        return {
            "left_hand_visible": any(item.get("side") == "left" for item in hand_records),
            "right_hand_visible": any(item.get("side") == "right" for item in hand_records),
            "target_contact_state": "none",
            "contact_confidence": 0.0,
        }
    target_center = _bbox_center(tuple(target_record.get("bbox", [0, 0, 0, 0])))
    best_distance = float("inf")
    best_keypoint_distance = float("inf")
    best_overlap = 0.0
    target_bbox = tuple(target_record.get("bbox", [0, 0, 0, 0]))
    mask_area = float(dict(target_record.get("metadata", {})).get("mask_area", 0.0))
    for hand in hand_records:
        hand_bbox = tuple(hand.get("bbox", [0, 0, 0, 0]))
        hand_center = _bbox_center(hand_bbox)
        best_distance = min(best_distance, math.dist(target_center, hand_center))
        best_overlap = max(best_overlap, _bbox_iou(hand_bbox, target_bbox))
        for point in hand.get("keypoints_xy", []):
            if len(point) < 2:
                continue
            best_keypoint_distance = min(best_keypoint_distance, math.dist(target_center, (float(point[0]), float(point[1]))))
    state = "none"
    confidence = 0.0
    if best_overlap >= 0.08 or best_keypoint_distance <= touch_threshold_px * 0.5:
        state = "grasp_like"
        confidence = 0.92
    elif best_overlap >= 0.02 or best_distance <= touch_threshold_px or best_keypoint_distance <= touch_threshold_px:
        state = "touch"
        confidence = 0.78
    elif best_distance <= near_threshold_px:
        state = "near"
        confidence = 0.55
    return {
        "left_hand_visible": any(item.get("side") == "left" for item in hand_records),
        "right_hand_visible": any(item.get("side") == "right" for item in hand_records),
        "target_contact_state": state,
        "contact_confidence": round(confidence, 4),
        "hand_target_overlap": round(best_overlap, 4),
        "keypoint_target_distance_px": None if best_keypoint_distance == float("inf") else round(best_keypoint_distance, 4),
        "target_mask_area": round(mask_area, 2),
    }


def _bbox_center(bbox_xyxy: tuple[int, int, int, int]) -> tuple[float, float]:
    return ((bbox_xyxy[0] + bbox_xyxy[2]) / 2.0, (bbox_xyxy[1] + bbox_xyxy[3]) / 2.0)


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    left = max(a[0], b[0])
    top = max(a[1], b[1])
    right = min(a[2], b[2])
    bottom = min(a[3], b[3])
    if right <= left or bottom <= top:
        return 0.0
    intersection = float((right - left) * (bottom - top))
    area_a = max(1.0, float((a[2] - a[0]) * (a[3] - a[1])))
    area_b = max(1.0, float((b[2] - b[0]) * (b[3] - b[1])))
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0
