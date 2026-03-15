"""Build task-target-centric action segments."""

from __future__ import annotations

from offline_pipeline_v3.schemas.action_schema import ActionSegmentRecord


def build_action_segments(
    *,
    session_id: str,
    pipeline_version: str,
    task_target_object: str,
    target_tracks: list[dict],
    contact_records: list[dict],
    motion_features: list[dict],
    min_segment_ms: float,
    move_threshold_px: float,
    lift_threshold_px: float,
    acceleration_threshold_px: float,
    height_change_threshold_px: float,
    iou_drop_threshold: float,
) -> list[dict]:
    frames = _merge_frame_state(target_tracks, contact_records, motion_features)
    if not frames:
        return []
    _infer_action_types(
        frames,
        move_threshold_px=move_threshold_px,
        lift_threshold_px=lift_threshold_px,
        acceleration_threshold_px=acceleration_threshold_px,
        height_change_threshold_px=height_change_threshold_px,
        iou_drop_threshold=iou_drop_threshold,
    )
    segments: list[dict] = []
    current = _start_segment(frames[0])
    for frame in frames[1:]:
        if frame["action_type"] == current["action_type"]:
            current["end_ms"] = frame["timestamp_ms"]
            current["evidence"]["contact"].append(frame["contact_state"])
            current["evidence"]["motion"].append(frame["movement_px"])
            current["evidence"]["track"].append(frame["track_id"])
            current["evidence"]["iou_continuity"].append(frame["bbox_iou_prev"])
            current["evidence"]["height_change"].append(frame["height_change_px"])
            current["evidence"]["contact_confidence"].append(frame["contact_confidence"])
            continue
        _close_segment(segments, current, session_id, pipeline_version, task_target_object, min_segment_ms)
        current = _start_segment(frame)
    _close_segment(segments, current, session_id, pipeline_version, task_target_object, min_segment_ms)
    return segments


def _merge_frame_state(target_tracks: list[dict], contact_records: list[dict], motion_features: list[dict]) -> list[dict]:
    contact_by_ts = {round(float(item.get("timestamp_ms", 0.0)), 3): item for item in contact_records}
    motion_by_ts = {round(float(item.get("timestamp_ms", 0.0)), 3): item for item in motion_features}
    frames: list[dict] = []
    for track in target_tracks:
        timestamp_ms = round(float(track.get("timestamp_ms", 0.0)), 3)
        contact = contact_by_ts.get(timestamp_ms, {})
        motion = motion_by_ts.get(timestamp_ms, {})
        contact_state = str(contact.get("target_contact_state", "none"))
        movement_px = float(motion.get("movement_px", 0.0))
        frames.append(
            {
                "timestamp_ms": timestamp_ms,
                "track_id": track.get("track_id"),
                "contact_state": contact_state,
                "movement_px": movement_px,
                "speed_px_per_sec": float(motion.get("speed_px_per_sec", 0.0)),
                "acceleration_px_per_sec2": float(motion.get("acceleration_px_per_sec2", 0.0)),
                "vertical_delta_px": float(motion.get("vertical_delta_px", 0.0)),
                "height_change_px": float(motion.get("height_change_px", 0.0)),
                "bbox_iou_prev": float(motion.get("bbox_iou_prev", 0.0)),
                "contact_confidence": float(contact.get("contact_confidence", 0.0)),
                "hand_target_overlap": float(contact.get("hand_target_overlap", 0.0)),
                "grasp_state": str(contact.get("grasp_state", "unknown")),
                "action_type": "unknown",
            }
        )
    return frames


def _infer_action_types(
    frames: list[dict],
    *,
    move_threshold_px: float,
    lift_threshold_px: float,
    acceleration_threshold_px: float,
    height_change_threshold_px: float,
    iou_drop_threshold: float,
) -> None:
    previous_action = "idle"
    for frame in frames:
        contact_state = frame["contact_state"]
        movement_px = float(frame["movement_px"])
        accel = abs(float(frame["acceleration_px_per_sec2"]))
        vertical_delta = float(frame["vertical_delta_px"])
        height_change = float(frame["height_change_px"])
        iou_prev = float(frame["bbox_iou_prev"])
        action_type = "idle"
        if contact_state == "near":
            action_type = "approach"
        elif contact_state == "touch":
            action_type = "place" if previous_action in {"move", "lift", "grasp_or_pick"} and movement_px < move_threshold_px * 0.5 else "touch"
        elif contact_state == "grasp_like":
            if previous_action not in {"grasp_or_pick", "lift", "move"}:
                action_type = "grasp_or_pick"
            elif movement_px >= move_threshold_px or accel >= acceleration_threshold_px:
                action_type = "move"
            elif movement_px >= lift_threshold_px or (-vertical_delta) >= height_change_threshold_px or (-height_change) >= height_change_threshold_px:
                action_type = "lift"
            else:
                action_type = "grasp_or_pick"
        elif previous_action in {"move", "lift", "grasp_or_pick"} and iou_prev < iou_drop_threshold:
            action_type = "place"
        elif contact_state == "none" and movement_px <= 1.0:
            action_type = "idle"
        frame["action_type"] = action_type
        previous_action = action_type


def _start_segment(frame: dict) -> dict:
    return {
        "action_type": frame["action_type"],
        "start_ms": frame["timestamp_ms"],
        "end_ms": frame["timestamp_ms"],
        "evidence": {
            "contact": [frame["contact_state"]],
            "motion": [frame["movement_px"]],
            "track": [frame["track_id"]],
            "hand_state": [frame["contact_state"]],
            "iou_continuity": [frame["bbox_iou_prev"]],
            "height_change": [frame["height_change_px"]],
            "contact_confidence": [frame["contact_confidence"]],
        },
    }


def _close_segment(segments: list[dict], current: dict, session_id: str, pipeline_version: str, task_target_object: str, min_segment_ms: float) -> None:
    duration_ms = float(current["end_ms"]) - float(current["start_ms"])
    if duration_ms < min_segment_ms:
        return
    segments.append(
        ActionSegmentRecord(
            session_id=session_id,
            pipeline_version=pipeline_version,
            segment_id=f"{session_id}_seg_{len(segments) + 1:03d}",
            task_target_object=task_target_object,
            action_type=str(current["action_type"]),
            start_ms=float(current["start_ms"]),
            end_ms=float(current["end_ms"]),
            confidence=round(_segment_confidence(current), 4),
            evidence=current["evidence"],
        ).to_record()
    )


def _segment_confidence(segment: dict) -> float:
    contact_strength = 0.9 if "grasp_like" in segment["evidence"]["contact"] else 0.6 if "touch" in segment["evidence"]["contact"] else 0.4
    motion_strength = min(1.0, max(segment["evidence"]["motion"]) / 24.0) if segment["evidence"]["motion"] else 0.0
    iou_strength = max(segment["evidence"].get("iou_continuity", [0.0])) if segment["evidence"].get("iou_continuity") else 0.0
    contact_confidence = max(segment["evidence"].get("contact_confidence", [0.0])) if segment["evidence"].get("contact_confidence") else 0.0
    return min(1.0, contact_strength * 0.35 + motion_strength * 0.3 + iou_strength * 0.15 + contact_confidence * 0.2)
