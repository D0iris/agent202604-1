"""Fine-grained offline language-action alignment using replay evidence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from offline_pipeline.session_loader import load_session_bundle


def align_language_and_actions(
    session_dir: str | Path,
    *,
    frame_window_ms: float = 1500.0,
    segment_window_ms: float = 5000.0,
) -> list[dict[str, Any]]:
    """Align speech with offline frame evidence and action segments."""

    bundle = load_session_bundle(session_dir)
    offline_root = bundle.root / "offline"
    frame_evidence = _load_jsonl(offline_root / "frame_evidence.jsonl")
    action_segments = _load_jsonl(offline_root / "action_segments.jsonl")

    records: list[dict[str, Any]] = []
    for speech in bundle.speech_events:
        timestamp_ms = float(speech.get("timestamp_ms", 0.0))
        nearby_frames = _records_in_window(frame_evidence, timestamp_ms, frame_window_ms)
        nearby_segments = _segments_in_window(action_segments, timestamp_ms, segment_window_ms)
        nearby_quality = _records_in_window(bundle.realtime_events, timestamp_ms, segment_window_ms, key="timestamp_ms")
        nearby_feedback = _records_in_window(bundle.realtime_feedback, timestamp_ms, segment_window_ms, key="created_at_ms")

        dominant_offline_object = _dominant_object(nearby_frames)
        offline_action = _dominant_action(nearby_frames, nearby_segments)
        spoken_object = speech.get("spoken_object")
        object_consistency = _object_consistency(spoken_object, dominant_offline_object)
        behavior_context_score = _behavior_context_score(nearby_frames, nearby_segments)

        records.append(
            {
                "alignment_id": f"align_{speech.get('event_id', '')}",
                "session_id": bundle.session_id,
                "source_event_id": speech.get("event_id", ""),
                "timestamp_ms": round(timestamp_ms, 3),
                "utterance": speech.get("utterance_text", ""),
                "spoken_object": spoken_object,
                "offline_dominant_object": dominant_offline_object,
                "offline_action_state": offline_action,
                "linked_action_segment_ids": [item.get("segment_id", "") for item in nearby_segments],
                "linked_realtime_event_ids": [item.get("event_id", "") for item in nearby_quality],
                "linked_feedback_ids": [item.get("feedback_id", "") for item in nearby_feedback],
                "missing_slots": list(speech.get("missing_slots", []) or []),
                "risk_flags": list(speech.get("risk_flags", []) or []),
                "offline_frame_context": [
                    {
                        "frame_seq": item.get("frame_seq"),
                        "timestamp_ms": item.get("timestamp_ms"),
                        "manipulated_object": item.get("manipulated_object"),
                        "action_state": item.get("action_state"),
                        "speed_px_per_sec": item.get("speed_px_per_sec"),
                    }
                    for item in nearby_frames[:8]
                ],
                "offline_segment_context": [
                    {
                        "segment_id": item.get("segment_id", ""),
                        "action_state": item.get("action_state", "idle"),
                        "manipulated_object": item.get("manipulated_object"),
                        "duration_ms": item.get("duration_ms", 0.0),
                    }
                    for item in nearby_segments
                ],
                "alignment_summary": {
                    "object_consistency": object_consistency,
                    "behavior_context_score": round(behavior_context_score, 3),
                    "has_behavior_context": bool(nearby_segments or nearby_frames),
                    "has_feedback_context": bool(nearby_feedback),
                    "nearest_segment_gap_ms": _nearest_segment_gap_ms(nearby_segments, timestamp_ms),
                },
            }
        )
    return records


def write_alignment(session_dir: str | Path, records: list[dict[str, Any]]) -> Path:
    root = Path(session_dir).expanduser().resolve()
    output_path = root / "offline" / "alignment.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    return output_path


def _dominant_object(frame_records: list[dict[str, Any]]) -> str | None:
    counts: dict[str, int] = {}
    for item in frame_records:
        name = item.get("manipulated_object")
        if not name:
            continue
        counts[str(name)] = counts.get(str(name), 0) + 1
    if not counts:
        return None
    return max(counts.items(), key=lambda pair: pair[1])[0]


def _dominant_action(frame_records: list[dict[str, Any]], segments: list[dict[str, Any]]) -> str:
    if segments:
        weighted: dict[str, float] = {}
        for item in segments:
            key = str(item.get("action_state", "idle"))
            weighted[key] = weighted.get(key, 0.0) + float(item.get("duration_ms", 0.0))
        return max(weighted.items(), key=lambda pair: pair[1])[0]
    if frame_records:
        counts: dict[str, int] = {}
        for item in frame_records:
            key = str(item.get("action_state", "idle"))
            counts[key] = counts.get(key, 0) + 1
        return max(counts.items(), key=lambda pair: pair[1])[0]
    return "idle"


def _object_consistency(spoken_object: object, offline_object: object) -> str:
    if not spoken_object or not offline_object:
        return "uncertain"
    return "consistent" if str(spoken_object) == str(offline_object) else "inconsistent"


def _behavior_context_score(frame_records: list[dict[str, Any]], segments: list[dict[str, Any]]) -> float:
    if not frame_records and not segments:
        return 0.0
    score = 0.0
    score += min(0.5, len(frame_records) / 10.0)
    score += min(0.5, sum(float(item.get("duration_ms", 0.0)) for item in segments) / 4000.0)
    return min(1.0, score)


def _nearest_segment_gap_ms(segments: list[dict[str, Any]], timestamp_ms: float) -> float | None:
    if not segments:
        return None
    gaps = []
    for item in segments:
        start = float(item.get("start_time_ms", 0.0))
        end = float(item.get("end_time_ms", 0.0))
        if start <= timestamp_ms <= end:
            gaps.append(0.0)
        else:
            gaps.append(min(abs(start - timestamp_ms), abs(end - timestamp_ms)))
    return min(gaps) if gaps else None


def _records_in_window(
    items: list[dict[str, Any]],
    timestamp_ms: float,
    window_ms: float,
    *,
    key: str = "timestamp_ms",
) -> list[dict[str, Any]]:
    return [
        item
        for item in items
        if abs(float(item.get(key, 0.0)) - timestamp_ms) <= window_ms
    ]


def _segments_in_window(items: list[dict[str, Any]], timestamp_ms: float, window_ms: float) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for item in items:
        start = float(item.get("start_time_ms", 0.0))
        end = float(item.get("end_time_ms", 0.0))
        if start <= timestamp_ms <= end or min(abs(start - timestamp_ms), abs(end - timestamp_ms)) <= window_ms:
            results.append(item)
    return results


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            stripped = line.strip()
            if not stripped:
                continue
            payload = json.loads(stripped)
            if isinstance(payload, dict):
                items.append(payload)
    return items
