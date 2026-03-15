"""Replay raw video to extract higher-quality offline evidence."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

from runtime_v2.reason.spoken_target_parser import SpokenTargetParse
from runtime_v2.state.session_state import SessionState
from runtime_v2.tasking.target_object_tracker import TargetObjectTracker
from runtime_v2.tasking.task_target_config import get_task_target_spec
from shared.logging import get_logger
from shared.schemas import HandPose
from shared.vision import DetectorSettings, HandDetectorSettings, HandPresenceDetector, YoloDetector


LOGGER = get_logger("offline_pipeline.replay")


@dataclass(frozen=True)
class OfflineReplayConfig:
    """Config for offline evidence extraction."""

    sample_fps: float
    blur_threshold: float
    motion_threshold_px: float
    contact_near_threshold_px: float
    contact_touch_threshold_px: float
    min_segment_duration_ms: float
    detector_enabled: bool
    detector_model_name: str
    detector_device: str
    detector_conf_threshold: float
    detector_iou_threshold: float
    hand_enabled: bool
    hand_max_num_hands: int
    hand_min_detection_confidence: float
    hand_min_tracking_confidence: float
    task_id: str


def extract_offline_evidence(
    *,
    video_path: Path,
    output_dir: Path,
    config: OfflineReplayConfig,
) -> dict[str, list[dict[str, Any]]]:
    """Replay raw video and write offline evidence artifacts."""

    output_dir.mkdir(parents=True, exist_ok=True)
    detector = YoloDetector(
        DetectorSettings(
            enabled=config.detector_enabled,
            model_name=config.detector_model_name,
            device=config.detector_device,
            conf_threshold=config.detector_conf_threshold,
            iou_threshold=config.detector_iou_threshold,
        )
    )
    hand_detector = HandPresenceDetector(
        HandDetectorSettings(
            enabled=config.hand_enabled,
            max_num_hands=config.hand_max_num_hands,
            min_detection_confidence=config.hand_min_detection_confidence,
            min_tracking_confidence=config.hand_min_tracking_confidence,
        )
    )

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Failed to open raw video for offline replay: {video_path}")

    native_fps = capture.get(cv2.CAP_PROP_FPS)
    if native_fps <= 0:
        native_fps = max(1.0, config.sample_fps)
    frame_stride = max(1, int(round(native_fps / max(0.1, config.sample_fps))))
    frame_records: list[dict[str, Any]] = []
    object_track_samples: list[dict[str, Any]] = []
    hand_track_samples: list[dict[str, Any]] = []
    hand_keypoint_records: list[dict[str, Any]] = []
    hand_contact_records: list[dict[str, Any]] = []
    object_track_state: dict[int, dict[str, Any]] = {}
    hand_track_state: dict[str, dict[str, Any]] = {}
    contact_state: dict[tuple[str, int], str] = {}

    frame_index = 0
    previous_center_by_track: dict[int, tuple[float, float]] = {}
    previous_timestamp_ms_by_track: dict[int, float] = {}
    next_object_track_id = 1
    task_spec = get_task_target_spec(config.task_id)
    target_tracker = TargetObjectTracker()
    tracking_state = SessionState.for_task(config.task_id, recording_status="offline_replay")

    try:
        while True:
            ok, frame_bgr = capture.read()
            if not ok or frame_bgr is None:
                break
            frame_index += 1
            if frame_index % frame_stride != 0:
                continue
            timestamp_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
            if timestamp_ms <= 0.0:
                timestamp_ms = (frame_index / native_fps) * 1000.0

            objects, detector_latency_ms = detector.detect(frame_bgr)
            hand_poses = hand_detector.detect(frame_bgr)
            blur_score = float(cv2.Laplacian(frame_bgr, cv2.CV_64F).var())

            object_entries, next_object_track_id = _assign_object_tracks(
                objects=objects,
                frame_seq=len(frame_records) + 1,
                timestamp_ms=timestamp_ms,
                state=object_track_state,
                next_track_id=next_object_track_id,
            )
            hand_entries = _normalize_hands(
                hand_poses=hand_poses,
                frame_seq=len(frame_records) + 1,
                timestamp_ms=timestamp_ms,
                state=hand_track_state,
            )
            contact_entries = _build_contact_entries(
                hand_entries=hand_entries,
                object_entries=object_entries,
                frame_seq=len(frame_records) + 1,
                timestamp_ms=timestamp_ms,
                near_threshold_px=config.contact_near_threshold_px,
                touch_threshold_px=config.contact_touch_threshold_px,
                state=contact_state,
            )

            tracking_state.current_time_ms = timestamp_ms
            target_lock = target_tracker.track(
                objects=objects,
                hand_poses=hand_poses,
                task_spec=task_spec,
                spoken_target=SpokenTargetParse(spoken_target="unknown", explicitness="none", matches_task_target=False),
                state=tracking_state,
                frame_shape=frame_bgr.shape[:2],
            )
            manipulated = _select_task_target_track(object_entries, task_spec.target_object)
            manipulated_object = task_spec.target_object if target_lock.lock_state != "unknown" else None
            movement_px, speed_px_per_sec = _measure_motion(
                manipulated=manipulated,
                previous_center_by_track=previous_center_by_track,
                previous_timestamp_ms_by_track=previous_timestamp_ms_by_track,
                timestamp_ms=timestamp_ms,
            )
            action_state = _infer_action_state(
                target_lock_state=target_lock.lock_state,
                interaction_type=target_lock.interaction_type,
                blur_score=blur_score,
                blur_threshold=config.blur_threshold,
                contact_entries=contact_entries,
            )

            frame_record = {
                "frame_seq": len(frame_records) + 1,
                "source_frame_index": frame_index,
                "timestamp_ms": round(timestamp_ms, 3),
                "blur_score": round(blur_score, 3),
                "is_blurry": blur_score < config.blur_threshold,
                "hand_visible": bool(hand_entries),
                "hand_count": len(hand_entries),
                "object_count": len(object_entries),
                "objects": [
                    {
                        "track_id": item["track_id"],
                        "class_name": item["class_name"],
                        "confidence": round(item["confidence"], 4),
                        "bbox_xyxy": list(item["bbox_xyxy"]),
                    }
                    for item in object_entries
                ],
                "hands": [
                    {
                        "hand_id": item["hand_id"],
                        "confidence": round(item["confidence"], 4),
                        "bbox_xyxy": list(item["bbox_xyxy"]),
                        "source": item["source"],
                    }
                    for item in hand_entries
                ],
                "contacts": [
                    {
                        "hand_id": item["hand_id"],
                        "object_track_id": item["object_track_id"],
                        "object_class_name": item["object_class_name"],
                        "contact_state": item["contact_state"],
                        "distance_px": round(item["distance_px"], 3),
                    }
                    for item in contact_entries
                ],
                "manipulated_object": manipulated_object,
                "manipulated_track_id": manipulated["track_id"] if manipulated is not None else None,
                "task_target_object": task_spec.target_object,
                "target_lock_state": target_lock.lock_state,
                "target_lock_confidence": round(target_lock.confidence, 4),
                "target_candidate_scores": dict(target_lock.target_candidate_scores),
                "is_interacting_with_task_target": target_lock.is_interacting_with_task_target,
                "interaction_type": target_lock.interaction_type,
                "secondary_object": target_lock.secondary_object,
                "movement_px": round(movement_px, 3),
                "speed_px_per_sec": round(speed_px_per_sec, 3),
                "action_state": action_state,
                "detector_latency_ms": round(detector_latency_ms, 3),
            }
            frame_records.append(frame_record)
            object_track_samples.extend(object_entries)
            hand_track_samples.extend(hand_entries)
            hand_keypoint_records.extend(_keypoint_records_from_hands(hand_entries))
            hand_contact_records.extend(contact_entries)
    finally:
        capture.release()
        hand_detector.close()

    object_tracks = _build_object_tracks(object_track_samples)
    hand_tracks = _build_hand_tracks(hand_track_samples)
    action_segments = build_action_segments(frame_records, min_segment_duration_ms=config.min_segment_duration_ms)

    outputs = {
        "frame_evidence": frame_records,
        "object_tracks": object_tracks,
        "hand_tracks": hand_tracks,
        "hand_keypoints": hand_keypoint_records,
        "hand_object_contact": hand_contact_records,
        "action_segments": action_segments,
    }
    write_jsonl(output_dir / "frame_evidence.jsonl", outputs["frame_evidence"])
    write_jsonl(output_dir / "object_tracks.jsonl", outputs["object_tracks"])
    write_jsonl(output_dir / "hand_tracks.jsonl", outputs["hand_tracks"])
    write_jsonl(output_dir / "hand_keypoints.jsonl", outputs["hand_keypoints"])
    write_jsonl(output_dir / "hand_object_contact.jsonl", outputs["hand_object_contact"])
    write_jsonl(output_dir / "action_segments.jsonl", outputs["action_segments"])
    return outputs


def build_action_segments(
    frame_records: list[dict[str, Any]],
    *,
    min_segment_duration_ms: float,
) -> list[dict[str, Any]]:
    """Compress frame evidence into offline action segments."""

    if not frame_records:
        return []

    segments: list[dict[str, Any]] = []
    current = _start_segment(frame_records[0])
    for record in frame_records[1:]:
        same_state = record["action_state"] == current["action_state"]
        same_object = record.get("manipulated_object") == current.get("manipulated_object")
        if same_state and same_object:
            current["end_time_ms"] = record["timestamp_ms"]
            current["end_frame_seq"] = record["frame_seq"]
            current["frame_count"] += 1
            current["max_speed_px_per_sec"] = max(current["max_speed_px_per_sec"], record["speed_px_per_sec"])
            current["evidence_frames"].append(record["frame_seq"])
            continue
        _close_segment(current, min_segment_duration_ms, segments)
        current = _start_segment(record)
    _close_segment(current, min_segment_duration_ms, segments)
    return segments


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def _assign_object_tracks(
    *,
    objects,
    frame_seq: int,
    timestamp_ms: float,
    state: dict[int, dict[str, Any]],
    next_track_id: int,
) -> tuple[list[dict[str, Any]], int]:
    entries: list[dict[str, Any]] = []
    for item in objects:
        center = _bbox_center(item.bbox_xyxy)
        matched_track_id = None
        best_distance = float("inf")
        for track_id, previous in state.items():
            if previous["class_name"] != item.class_name:
                continue
            distance = math.dist(center, previous["center"])
            if distance < 120.0 and distance < best_distance:
                best_distance = distance
                matched_track_id = track_id
        if matched_track_id is None:
            matched_track_id = next_track_id
            next_track_id += 1
        state[matched_track_id] = {"class_name": item.class_name, "center": center}
        entries.append(
            {
                "track_id": matched_track_id,
                "frame_seq": frame_seq,
                "timestamp_ms": round(timestamp_ms, 3),
                "class_name": item.class_name,
                "confidence": float(item.confidence),
                "bbox_xyxy": item.bbox_xyxy,
                "center_xy": center,
            }
        )
    return entries, next_track_id


def _normalize_hands(
    *,
    hand_poses: list[HandPose],
    frame_seq: int,
    timestamp_ms: float,
    state: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for item in hand_poses:
        center = _bbox_center(item.bbox_xyxy)
        track_id = item.hand_id
        state[track_id] = {"center": center}
        entries.append(
            {
                "hand_id": track_id,
                "frame_seq": frame_seq,
                "timestamp_ms": round(timestamp_ms, 3),
                "confidence": float(item.confidence),
                "bbox_xyxy": item.bbox_xyxy,
                "center_xy": center,
                "keypoints_xy": [list(point) for point in item.keypoints_xy],
                "source": str(item.metadata.get("source", "unknown")),
            }
        )
    return entries


def _build_contact_entries(
    *,
    hand_entries: list[dict[str, Any]],
    object_entries: list[dict[str, Any]],
    frame_seq: int,
    timestamp_ms: float,
    near_threshold_px: float,
    touch_threshold_px: float,
    state: dict[tuple[str, int], str],
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for hand in hand_entries:
        for obj in object_entries:
            distance_px = math.dist(hand["center_xy"], obj["center_xy"])
            pair = (hand["hand_id"], int(obj["track_id"]))
            previous_state = state.get(pair, "far")
            if distance_px <= touch_threshold_px:
                contact_state = "contact_onset" if previous_state not in {"contact_onset", "hold"} else "hold"
            elif distance_px <= near_threshold_px:
                contact_state = "near"
            else:
                contact_state = "release" if previous_state in {"contact_onset", "hold"} else "far"
            state[pair] = "hold" if contact_state == "contact_onset" else contact_state
            if contact_state == "far":
                continue
            entries.append(
                {
                    "frame_seq": frame_seq,
                    "timestamp_ms": round(timestamp_ms, 3),
                    "hand_id": hand["hand_id"],
                    "object_track_id": int(obj["track_id"]),
                    "object_class_name": obj["class_name"],
                    "contact_state": contact_state,
                    "distance_px": float(distance_px),
                }
            )
    return entries


def _measure_motion(
    *,
    manipulated: dict[str, Any] | None,
    previous_center_by_track: dict[int, tuple[float, float]],
    previous_timestamp_ms_by_track: dict[int, float],
    timestamp_ms: float,
) -> tuple[float, float]:
    if manipulated is None:
        return 0.0, 0.0
    track_id = int(manipulated["track_id"])
    center = manipulated["center_xy"]
    previous_center = previous_center_by_track.get(track_id)
    previous_timestamp = previous_timestamp_ms_by_track.get(track_id)
    previous_center_by_track[track_id] = center
    previous_timestamp_ms_by_track[track_id] = timestamp_ms
    if previous_center is None or previous_timestamp is None:
        return 0.0, 0.0
    movement_px = float(math.dist(center, previous_center))
    elapsed_sec = max(1e-6, (timestamp_ms - previous_timestamp) / 1000.0)
    return movement_px, movement_px / elapsed_sec


def _infer_action_state(
    *,
    target_lock_state: str,
    interaction_type: str,
    blur_score: float,
    blur_threshold: float,
    contact_entries: list[dict[str, Any]],
) -> str:
    if blur_score < blur_threshold * 0.5:
        return "uncertain"
    if target_lock_state == "unknown":
        return "idle"
    if any(item["contact_state"] == "release" for item in contact_entries):
        return "place"
    if interaction_type == "move":
        return "transport"
    if interaction_type in {"lift", "grasp"}:
        return "grasp_or_hold"
    if interaction_type in {"touch", "approach"} or any(item["contact_state"] == "near" for item in contact_entries):
        return "approach"
    return "target_visible"


def _select_task_target_track(
    object_entries: list[dict[str, Any]],
    target_object: str,
) -> dict[str, Any] | None:
    candidates = [item for item in object_entries if item.get("class_name") == target_object]
    if not candidates:
        return None
    return max(candidates, key=lambda item: float(item.get("confidence", 0.0)))


def _build_object_tracks(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for item in samples:
        grouped.setdefault(int(item["track_id"]), []).append(item)
    tracks: list[dict[str, Any]] = []
    for track_id, items in sorted(grouped.items()):
        items.sort(key=lambda entry: float(entry["timestamp_ms"]))
        tracks.append(
            {
                "track_id": track_id,
                "class_name": items[0]["class_name"],
                "start_time_ms": items[0]["timestamp_ms"],
                "end_time_ms": items[-1]["timestamp_ms"],
                "frame_count": len(items),
                "avg_confidence": round(sum(float(item["confidence"]) for item in items) / max(1, len(items)), 4),
                "trajectory": [
                    {
                        "frame_seq": item["frame_seq"],
                        "timestamp_ms": item["timestamp_ms"],
                        "bbox_xyxy": list(item["bbox_xyxy"]),
                    }
                    for item in items[:24]
                ],
            }
        )
    return tracks


def _build_hand_tracks(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in samples:
        grouped.setdefault(str(item["hand_id"]), []).append(item)
    tracks: list[dict[str, Any]] = []
    for hand_id, items in sorted(grouped.items()):
        items.sort(key=lambda entry: float(entry["timestamp_ms"]))
        tracks.append(
            {
                "hand_id": hand_id,
                "start_time_ms": items[0]["timestamp_ms"],
                "end_time_ms": items[-1]["timestamp_ms"],
                "frame_count": len(items),
                "avg_confidence": round(sum(float(item["confidence"]) for item in items) / max(1, len(items)), 4),
                "source": items[0]["source"],
                "trajectory": [
                    {
                        "frame_seq": item["frame_seq"],
                        "timestamp_ms": item["timestamp_ms"],
                        "bbox_xyxy": list(item["bbox_xyxy"]),
                    }
                    for item in items[:24]
                ],
            }
        )
    return tracks


def _keypoint_records_from_hands(hand_entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for item in hand_entries:
        records.append(
            {
                "hand_id": item["hand_id"],
                "frame_seq": item["frame_seq"],
                "timestamp_ms": item["timestamp_ms"],
                "keypoints_xy": [list(point) for point in item["keypoints_xy"]],
                "bbox_xyxy": list(item["bbox_xyxy"]),
                "source": item["source"],
            }
        )
    return records


def _bbox_center(bbox_xyxy: tuple[int, int, int, int] | list[int]) -> tuple[float, float]:
    return ((bbox_xyxy[0] + bbox_xyxy[2]) / 2.0, (bbox_xyxy[1] + bbox_xyxy[3]) / 2.0)


def _start_segment(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "segment_id": f"segment_{record['frame_seq']:06d}",
        "action_state": record["action_state"],
        "manipulated_object": record.get("manipulated_object"),
        "manipulated_track_id": record.get("manipulated_track_id"),
        "start_time_ms": record["timestamp_ms"],
        "end_time_ms": record["timestamp_ms"],
        "start_frame_seq": record["frame_seq"],
        "end_frame_seq": record["frame_seq"],
        "frame_count": 1,
        "max_speed_px_per_sec": record["speed_px_per_sec"],
        "evidence_frames": [record["frame_seq"]],
    }


def _close_segment(current: dict[str, Any], min_segment_duration_ms: float, segments: list[dict[str, Any]]) -> None:
    duration_ms = float(current["end_time_ms"]) - float(current["start_time_ms"])
    if duration_ms < min_segment_duration_ms:
        return
    segments.append(
        {
            **current,
            "duration_ms": round(duration_ms, 3),
            "evidence_frames": list(current["evidence_frames"][:12]),
        }
    )
