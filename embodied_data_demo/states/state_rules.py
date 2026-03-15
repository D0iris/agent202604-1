"""Heuristic state rules for motion, visibility, tracking, pose, and semantics."""

from __future__ import annotations

import math

import numpy as np


def bbox_center_xy(bbox_xyxy: list[float]) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox_xyxy
    return (float(x1 + x2) / 2.0, float(y1 + y2) / 2.0)


def bbox_area_px(bbox_xyxy: list[float]) -> float:
    x1, y1, x2, y2 = bbox_xyxy
    return max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))


def infer_motion_state(
    previous_center_xy: tuple[float, float] | None,
    current_center_xy: tuple[float, float],
    bbox_xyxy: list[float],
) -> str:
    """Infer whether the object is static or moving based on center displacement."""

    if previous_center_xy is None:
        return "static"

    dx = current_center_xy[0] - previous_center_xy[0]
    dy = current_center_xy[1] - previous_center_xy[1]
    displacement = math.hypot(dx, dy)
    x1, y1, x2, y2 = bbox_xyxy
    diagonal = math.hypot(float(x2 - x1), float(y2 - y1))
    threshold = max(6.0, diagonal * 0.05)
    return "moving" if displacement >= threshold else "static"


def infer_visibility(mask: np.ndarray, bbox_xyxy: list[float], frame_shape: tuple[int, int, int]) -> dict[str, object]:
    """Infer visibility, occlusion, and truncation from geometry and mask fill ratio."""

    frame_height, frame_width = frame_shape[:2]
    x1, y1, x2, y2 = [float(value) for value in bbox_xyxy]
    bbox_area = max(1.0, bbox_area_px(bbox_xyxy))
    mask_area = float(np.count_nonzero(mask)) if mask is not None and mask.size > 0 else bbox_area
    fill_ratio = mask_area / bbox_area

    margin = 4.0
    truncated = (
        x1 <= margin
        or y1 <= margin
        or x2 >= frame_width - margin
        or y2 >= frame_height - margin
    )
    occluded = fill_ratio < 0.45 and not truncated

    visibility_state = "visible"
    if truncated:
        visibility_state = "truncated"
    elif occluded:
        visibility_state = "occluded"

    return {
        "visibility_state": visibility_state,
        "occluded": occluded,
        "truncated": truncated,
    }


def infer_track_state(is_confirmed: bool, currently_visible: bool = True) -> str:
    """Infer track lifecycle state."""

    if not currently_visible:
        return "lost"
    return "confirmed" if is_confirmed else "tentative"


def infer_pose_state(class_name: str, bbox_xyxy: list[float], mask: np.ndarray) -> str:
    """Infer coarse pose state for supported object categories."""

    del mask  # Reserved for richer shape-based rules in later versions.

    label = class_name.lower()
    x1, y1, x2, y2 = bbox_xyxy
    width = max(1.0, float(x2 - x1))
    height = max(1.0, float(y2 - y1))
    aspect_ratio = height / width
    inverse_aspect_ratio = width / height

    if label in {"cup", "bottle"}:
        if aspect_ratio >= 1.25:
            return "upright"
        if aspect_ratio <= 0.55:
            return "upside_down"
        if aspect_ratio < 1.0:
            return "tilted"
        return "unknown"

    if label == "book":
        if inverse_aspect_ratio >= 1.4:
            return "flat"
        if aspect_ratio >= 1.4:
            return "upright"
        return "unknown"

    return "unknown"


def infer_semantic_state(class_name: str, bbox_xyxy: list[float], mask: np.ndarray) -> str:
    """Infer a small semantic state vocabulary for supported classes."""

    if class_name.lower() != "book":
        return "unknown"

    bbox_area = max(1.0, bbox_area_px(bbox_xyxy))
    mask_area = float(np.count_nonzero(mask)) if mask is not None and mask.size > 0 else bbox_area
    fill_ratio = mask_area / bbox_area
    if fill_ratio <= 0.55:
        return "open"
    if fill_ratio >= 0.8:
        return "closed"
    return "unknown"
