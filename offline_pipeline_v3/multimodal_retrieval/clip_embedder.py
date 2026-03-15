"""Build clip embeddings for v3 retrieval."""

from __future__ import annotations


def build_clip_embeddings(
    *,
    session_id: str,
    pipeline_version: str,
    windows: list[dict],
    action_segments: list[dict],
    target_tracks: list[dict],
    contact_records: list[dict],
    semantic_frames: list[dict],
    adapter,
) -> list[dict]:
    records: list[dict] = []
    for window in windows:
        density = _action_density(window, action_segments)
        feature_summary = _feature_summary(window, target_tracks, contact_records, action_segments, semantic_frames)
        embedding = adapter.embed_clip(
            clip_id=str(window["clip_id"]),
            start_ms=float(window["start_ms"]),
            end_ms=float(window["end_ms"]),
            action_density=density,
            feature_summary=feature_summary,
        )
        records.append(
            {
                "session_id": session_id,
                "pipeline_version": pipeline_version,
                "clip_id": window["clip_id"],
                "timestamp_ms": window["start_ms"],
                "start_ms": window["start_ms"],
                "end_ms": window["end_ms"],
                "embedding": embedding,
                "feature_summary": feature_summary,
                "backend": getattr(adapter, "backend_name", "unknown"),
            }
        )
    return records


def _action_density(window: dict, action_segments: list[dict]) -> float:
    start_ms = float(window["start_ms"])
    end_ms = float(window["end_ms"])
    covered = 0.0
    for segment in action_segments:
        seg_start = float(segment.get("start_ms", 0.0))
        seg_end = float(segment.get("end_ms", 0.0))
        overlap = max(0.0, min(end_ms, seg_end) - max(start_ms, seg_start))
        covered += overlap
    return round(covered / max(end_ms - start_ms, 1.0), 4)


def _feature_summary(window: dict, target_tracks: list[dict], contact_records: list[dict], action_segments: list[dict], semantic_frames: list[dict]) -> dict:
    start_ms = float(window["start_ms"])
    end_ms = float(window["end_ms"])
    tracks = [item for item in target_tracks if start_ms <= float(item.get("timestamp_ms", 0.0)) <= end_ms]
    contacts = [item for item in contact_records if start_ms <= float(item.get("timestamp_ms", 0.0)) <= end_ms]
    segments = [item for item in action_segments if float(item.get("start_ms", 0.0)) <= end_ms and float(item.get("end_ms", 0.0)) >= start_ms]
    frames = [item for item in semantic_frames if start_ms <= float(item.get("timestamp_ms", 0.0)) <= end_ms]
    dominant_action = "idle"
    if segments:
        dominant_action = max(segments, key=lambda item: float(item.get("confidence", 0.0))).get("action_type", "idle")
    avg_contact_conf = sum(float(item.get("contact_confidence", 0.0)) for item in contacts) / max(len(contacts), 1)
    return {
        "target_lock_ratio": round(sum(1 for item in tracks if item.get("is_task_target")) / max(len(tracks), 1), 4),
        "avg_contact_confidence": round(avg_contact_conf, 4),
        "dominant_action": dominant_action,
        "semantic_frame_count": len(frames),
        "segment_count": len(segments),
    }
