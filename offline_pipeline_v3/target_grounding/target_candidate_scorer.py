"""Target candidate scoring for target-centric offline grounding."""

from __future__ import annotations

import math
from typing import Any

from offline_pipeline_v3.target_grounding.task_target_config import TaskTargetSpec, canonicalize_label


def score_target_candidate(
    *,
    candidate: dict[str, Any],
    task_spec: TaskTargetSpec,
    previous_center: tuple[float, float] | None,
    hand_centers: list[tuple[float, float]],
    frame_shape: tuple[int, int],
) -> dict[str, float]:
    label = canonicalize_label(candidate.get("class_name"))
    center = _bbox_center(tuple(candidate.get("bbox_xyxy", (0, 0, 0, 0))))
    category_match = 1.0 if label in task_spec.allowed_alias_set else 0.05
    bbox_confidence = float(candidate.get("confidence", 0.0))
    temporal = 0.2
    if previous_center is not None:
        temporal = max(0.0, 1.0 - math.dist(center, previous_center) / 220.0)
    hand_proximity = 0.0
    if hand_centers:
        frame_diag = math.hypot(frame_shape[1], frame_shape[0])
        hand_proximity = max(0.0, 1.0 - min(math.dist(center, hand) for hand in hand_centers) / max(frame_diag * 0.35, 1.0))
    width = max(1, int(candidate["bbox_xyxy"][2]) - int(candidate["bbox_xyxy"][0]))
    height = max(1, int(candidate["bbox_xyxy"][3]) - int(candidate["bbox_xyxy"][1]))
    area_ratio = min(1.0, (width * height) / max(1.0, frame_shape[0] * frame_shape[1] * 0.18))
    size_sanity = 1.0 - abs(area_ratio - 0.18)
    center_bias = 1.0 - min(math.dist(center, (frame_shape[1] / 2.0, frame_shape[0] / 2.0)) / max(frame_shape[1], 1), 1.0)
    total = (
        category_match * 0.35
        + bbox_confidence * 0.2
        + temporal * 0.2
        + hand_proximity * 0.15
        + max(0.0, size_sanity) * 0.05
        + center_bias * 0.05
    )
    return {
        "class_phrase_match": round(category_match, 4),
        "bbox_confidence": round(bbox_confidence, 4),
        "temporal_continuity": round(temporal, 4),
        "hand_proximity": round(hand_proximity, 4),
        "size_sanity": round(max(0.0, size_sanity), 4),
        "center_bias": round(center_bias, 4),
        "total_score": round(total, 4),
    }


def _bbox_center(bbox_xyxy: tuple[int, int, int, int]) -> tuple[float, float]:
    return ((bbox_xyxy[0] + bbox_xyxy[2]) / 2.0, (bbox_xyxy[1] + bbox_xyxy[3]) / 2.0)
