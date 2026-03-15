"""Bridge processing results into stable payloads for the Qt preview UI."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from runtime.frame_state import PipelineFrameState, PreviewFramePayload


def build_preview_payload(
    frame_state: PipelineFrameState,
    *,
    latest_utterances: list[dict[str, Any]] | None = None,
    latest_reasoning: list[dict[str, Any]] | None = None,
    overlay_enabled: bool = True,
) -> PreviewFramePayload:
    """Convert rich runtime state into a compact payload for the UI."""

    frame_bgr = frame_state.annotated_frame_bgr if overlay_enabled else frame_state.raw_frame_bgr
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    main_object = _resolve_main_object_label(frame_state.tracked_objects)
    main_action = _resolve_main_action_label(
        frame_state.emitted_actions,
        frame_state.emitted_events,
        frame_state.timestamp_ms,
    )
    hand_status = _resolve_hand_status_summary(frame_state.hand_poses, frame_state.hand_contacts)
    utterance_summary = _resolve_latest_utterance(latest_utterances or [], frame_state.timestamp_ms)
    reasoning_summary = _resolve_reasoning_summary(latest_reasoning or [], frame_state.timestamp_ms)
    warning_flags = _resolve_warning_flags(frame_state)

    return PreviewFramePayload(
        frame_rgb=frame_rgb,
        frame_id=frame_state.frame_id,
        timestamp_sec=frame_state.timestamp_sec,
        session_id=frame_state.session_id,
        source_fps=float(frame_state.metrics.capture_fps),
        pipeline_latency_ms=float(frame_state.metrics.total_latency_ms),
        stage_timings=_format_stage_timings(frame_state),
        main_object_label=main_object,
        main_action_label=main_action,
        hand_status_summary=hand_status,
        utterance_summary=utterance_summary,
        reasoning_summary=reasoning_summary,
        warning_flags=warning_flags,
    )


def frame_rgb_to_qimage(frame_rgb: np.ndarray):
    """Convert an RGB numpy image to a detached QImage."""

    from PySide6.QtGui import QImage

    if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
        raise ValueError("Preview frames must be HxWx3 RGB arrays.")

    height, width, channels = frame_rgb.shape
    bytes_per_line = width * channels
    image = QImage(
        frame_rgb.data,
        width,
        height,
        bytes_per_line,
        QImage.Format.Format_RGB888,
    )
    return image.copy()


def truncate_text(text: str, max_length: int = 96) -> str:
    """Clamp overly long text for compact status panels."""

    value = str(text or "").strip()
    if not value:
        return "-"
    if len(value) <= max_length:
        return value
    return value[: max_length - 1] + "…"


def _resolve_main_object_label(tracked_objects: list[Any]) -> str:
    candidates = [item for item in tracked_objects if getattr(item, "track_id", -1) >= 0]
    if not candidates:
        return "none"
    preferred = sorted(
        candidates,
        key=lambda item: (
            0 if str(getattr(item, "class_name", "")).lower() == "cup" else 1,
            -float(getattr(item, "confidence", 0.0)),
        ),
    )[0]
    return (
        f"{preferred.class_name} #{preferred.track_id} "
        f"{float(preferred.confidence):.2f}"
    )


def _resolve_main_action_label(
    emitted_actions: list[dict[str, Any]],
    emitted_events: list[dict[str, Any]],
    timestamp_ms: float,
) -> str:
    if emitted_actions:
        latest = emitted_actions[-1]
        return str(latest.get("action_type", "none"))
    if emitted_events:
        latest = emitted_events[-1]
        return str(latest.get("event_type", "none"))
    del timestamp_ms
    return "none"


def _resolve_hand_status_summary(hand_poses: list[Any], hand_contacts: list[Any]) -> str:
    if hand_contacts:
        top_contact = sorted(
            hand_contacts,
            key=lambda item: (
                -int(getattr(item, "contact_duration", 0)),
                -float(getattr(item, "distance_score", 0.0)),
            ),
        )[0]
        return (
            f"{top_contact.hand_id}:{top_contact.contact_state} "
            f"-> {top_contact.object_class_name}#{top_contact.object_track_id}"
        )
    if hand_poses:
        labels = sorted(str(hand.hand_id) for hand in hand_poses)
        return ",".join(labels)
    return "none"


def _resolve_latest_utterance(records: list[dict[str, Any]], timestamp_ms: float) -> str:
    candidates = [
        record
        for record in records
        if float(record.get("start_time_ms", 0.0)) <= timestamp_ms + 2000.0
    ]
    if not candidates:
        return "-"
    latest = sorted(candidates, key=lambda record: float(record.get("end_time_ms", 0.0)))[-1]
    return truncate_text(str(latest.get("asr_text") or latest.get("raw_text") or "-"), 72)


def _resolve_reasoning_summary(records: list[dict[str, Any]], timestamp_ms: float) -> str:
    candidates = []
    for record in records:
        aligned_start = float(record.get("start_time_ms", record.get("timestamp_ms", 0.0)))
        if aligned_start <= timestamp_ms + 2000.0:
            candidates.append(record)
    if not candidates:
        return "-"
    latest = sorted(
        candidates,
        key=lambda record: float(record.get("end_time_ms", record.get("start_time_ms", 0.0))),
    )[-1]
    consistency = str(latest.get("consistency", "unknown"))
    normalized = truncate_text(str(latest.get("normalized_text", "-")), 72)
    return f"{consistency} | {normalized}"


def _resolve_warning_flags(frame_state: PipelineFrameState) -> list[str]:
    flags: list[str] = []
    if frame_state.metrics.queue_size > 1:
        flags.append(f"queue={frame_state.metrics.queue_size}")
    if frame_state.metrics.dropped_frames > 0:
        flags.append(f"dropped={frame_state.metrics.dropped_frames}")
    if not any(item.class_name.lower() == "cup" for item in frame_state.tracked_objects):
        flags.append("cup_missing")
    if frame_state.metrics.total_latency_ms > 180.0:
        flags.append("high_latency")
    return flags


def _format_stage_timings(frame_state: PipelineFrameState) -> dict[str, float]:
    return {
        "inference_ms": float(frame_state.stage_timings.get("inference_ms", 0.0)),
        "total_latency_ms": float(frame_state.stage_timings.get("total_latency_ms", 0.0)),
        "render_fps": float(frame_state.metrics.render_fps),
    }
