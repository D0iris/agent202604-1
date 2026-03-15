"""Target-centric motion feature extraction."""

from __future__ import annotations

import math


def build_target_motion_features(target_tracks: list[dict]) -> list[dict]:
    features: list[dict] = []
    previous_by_track: dict[str, dict] = {}
    for item in target_tracks:
        track_id = str(item.get("track_id"))
        timestamp_ms = float(item.get("timestamp_ms", 0.0))
        bbox = tuple(item.get("bbox", [0, 0, 0, 0]))
        center = _bbox_center(bbox)
        height = max(1.0, float(bbox[3] - bbox[1]))
        width = max(1.0, float(bbox[2] - bbox[0]))
        mask_area = float(item.get("metadata", {}).get("mask_area", width * height))
        movement_px = 0.0
        speed_px_per_sec = 0.0
        acceleration_px_per_sec2 = 0.0
        vertical_delta_px = 0.0
        height_change_px = 0.0
        mask_area_delta = 0.0
        bbox_iou_prev = float(item.get("metadata", {}).get("iou_with_prev", 0.0))
        previous = previous_by_track.get(track_id)
        if previous is not None:
            elapsed_sec = max(1e-6, (timestamp_ms - float(previous["timestamp_ms"])) / 1000.0)
            movement_px = math.dist(center, previous["center"])
            speed_px_per_sec = movement_px / elapsed_sec
            acceleration_px_per_sec2 = (speed_px_per_sec - float(previous["speed_px_per_sec"])) / elapsed_sec
            vertical_delta_px = center[1] - float(previous["center"][1])
            height_change_px = height - float(previous["height"])
            mask_area_delta = mask_area - float(previous["mask_area"])
        previous_by_track[track_id] = {
            "timestamp_ms": timestamp_ms,
            "center": center,
            "speed_px_per_sec": speed_px_per_sec,
            "height": height,
            "mask_area": mask_area,
        }
        features.append(
            {
                "session_id": item.get("session_id"),
                "pipeline_version": item.get("pipeline_version"),
                "frame_idx": item.get("frame_idx"),
                "timestamp_ms": timestamp_ms,
                "track_id": track_id,
                "movement_px": round(movement_px, 4),
                "speed_px_per_sec": round(speed_px_per_sec, 4),
                "acceleration_px_per_sec2": round(acceleration_px_per_sec2, 4),
                "vertical_delta_px": round(vertical_delta_px, 4),
                "height_change_px": round(height_change_px, 4),
                "mask_area_delta": round(mask_area_delta, 4),
                "bbox_iou_prev": round(bbox_iou_prev, 4),
                "center_x": round(center[0], 4),
                "center_y": round(center[1], 4),
                "bbox_width": round(width, 4),
                "bbox_height": round(height, 4),
            }
        )
    return features


def _bbox_center(bbox_xyxy: tuple[int, int, int, int]) -> tuple[float, float]:
    return ((bbox_xyxy[0] + bbox_xyxy[2]) / 2.0, (bbox_xyxy[1] + bbox_xyxy[3]) / 2.0)
