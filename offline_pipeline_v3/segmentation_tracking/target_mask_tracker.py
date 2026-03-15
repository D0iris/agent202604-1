"""Build target-centric mask tracks."""

from __future__ import annotations

from offline_pipeline_v3.schemas.track_schema import TargetTrackRecord


def build_target_mask_tracks(
    *,
    session_id: str,
    pipeline_version: str,
    task_target_object: str,
    grounding_records: list[dict],
    sam2_adapter,
) -> list[dict]:
    records: list[dict] = []
    track_counter = 0
    active_track_id = None
    previous_bbox = None
    for item in grounding_records:
        best = dict(item.get("best_target_candidate") or {})
        if not best or float(item.get("target_lock_confidence", 0.0)) <= 0:
            active_track_id = None
            previous_bbox = None
            continue
        if active_track_id is None:
            track_counter += 1
            active_track_id = f"target_track_{track_counter:03d}"
        mask_rle = dict(best.get("mask_rle") or {}) or sam2_adapter.segment(
            bbox_xyxy=list(best.get("bbox_xyxy", [0, 0, 0, 0])),
            frame_shape=tuple(best.get("metadata", {}).get("frame_shape", [720, 1280])),
        )
        track_bbox = list(mask_rle.get("bbox_xyxy", best.get("bbox_xyxy", [0, 0, 0, 0])))
        record = TargetTrackRecord(
            session_id=session_id,
            pipeline_version=pipeline_version,
            track_id=active_track_id,
            label=task_target_object,
            alias_group="cup_family" if task_target_object == "cup" else f"{task_target_object}_family",
            frame_idx=int(item.get("frame_idx", 0)),
            timestamp_ms=float(item.get("timestamp_ms", 0.0)),
            bbox=track_bbox,
            mask_rle=mask_rle,
            track_confidence=float(item.get("target_lock_confidence", 0.0)),
            is_task_target=True,
            metadata={
                "grounding_backend": item.get("backend", "unknown"),
                "segmentation_backend": mask_rle.get("backend", "unknown"),
                "mask_area": mask_rle.get("area", 0),
                "center_xy": _bbox_center(tuple(track_bbox)),
                "iou_with_prev": round(_bbox_iou(previous_bbox, tuple(track_bbox)), 4),
            },
        )
        records.append(record.to_record())
        previous_bbox = tuple(track_bbox)
    return records


def _bbox_center(bbox_xyxy: tuple[int, int, int, int]) -> tuple[float, float]:
    return ((bbox_xyxy[0] + bbox_xyxy[2]) / 2.0, (bbox_xyxy[1] + bbox_xyxy[3]) / 2.0)


def _bbox_iou(a: tuple[int, int, int, int] | None, b: tuple[int, int, int, int]) -> float:
    if a is None:
        return 0.0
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
