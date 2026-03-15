"""Build evidence packs for semantic annotation."""

from __future__ import annotations

from offline_pipeline_v3.schemas.evidence_schema import EvidencePackRecord


def build_evidence_packs(
    *,
    session_id: str,
    pipeline_version: str,
    task_id: str,
    task_target_object: str,
    narration_records: list[dict],
    retrieval_records: list[dict],
    target_tracks: list[dict],
    target_locks: list[dict],
    grounding_records: list[dict],
    contact_records: list[dict],
    action_segments: list[dict],
    quality_summary: dict,
    semantic_frames: list[dict],
) -> list[dict]:
    retrieval_by_utterance = {item.get("utterance_id"): item for item in retrieval_records}
    results: list[dict] = []
    for utterance in narration_records:
        retrieval = retrieval_by_utterance.get(utterance.get("utterance_id"), {})
        timestamp_ms = float(utterance.get("timestamp_ms", 0.0))
        candidate_clips = list(retrieval.get("candidate_clips", []))
        clip_ranges = [(float(item.get("start_ms", 0.0)), float(item.get("end_ms", 0.0))) for item in candidate_clips]
        nearby_tracks = [item for item in target_tracks if abs(float(item.get("timestamp_ms", 0.0)) - timestamp_ms) <= 1500.0]
        nearby_locks = [item for item in target_locks if abs(float(item.get("timestamp_ms", 0.0)) - timestamp_ms) <= 1500.0]
        nearby_grounding = [item for item in grounding_records if abs(float(item.get("timestamp_ms", 0.0)) - timestamp_ms) <= 1500.0]
        nearby_contact = [item for item in contact_records if abs(float(item.get("timestamp_ms", 0.0)) - timestamp_ms) <= 1500.0]
        nearby_segments = [item for item in action_segments if float(item.get("start_ms", 0.0)) <= timestamp_ms <= float(item.get("end_ms", 0.0)) + 2000.0]
        if clip_ranges:
            nearby_tracks = nearby_tracks or [item for item in target_tracks if _overlaps_clip(float(item.get("timestamp_ms", 0.0)), clip_ranges)]
            nearby_locks = nearby_locks or [item for item in target_locks if _overlaps_clip(float(item.get("timestamp_ms", 0.0)), clip_ranges)]
            nearby_grounding = nearby_grounding or [item for item in grounding_records if _overlaps_clip(float(item.get("timestamp_ms", 0.0)), clip_ranges)]
            nearby_contact = nearby_contact or [item for item in contact_records if _overlaps_clip(float(item.get("timestamp_ms", 0.0)), clip_ranges)]
            nearby_segments = nearby_segments or [
                item
                for item in action_segments
                if _segment_overlaps_clips(float(item.get("start_ms", 0.0)), float(item.get("end_ms", 0.0)), clip_ranges)
            ]
        clip_ids = {item.get("clip_id") for item in candidate_clips}
        keyframes = [item for item in semantic_frames if item.get("clip_id") in clip_ids][:4]
        pack = EvidencePackRecord(
            session_id=session_id,
            pipeline_version=pipeline_version,
            task_id=task_id,
            task_target_object=task_target_object,
            utterance_id=str(utterance.get("utterance_id", "")),
            timestamp_ms=timestamp_ms,
            utterance=str(utterance.get("asr_text", utterance.get("raw_text", ""))),
            candidate_clips=candidate_clips,
            target_tracks_summary={
                "track_count": len(nearby_tracks),
                "lock_ratio": round(sum(1 for item in nearby_tracks if item.get("is_task_target")) / max(len(nearby_tracks), 1), 4),
                "avg_track_confidence": round(sum(float(item.get("track_confidence", 0.0)) for item in nearby_tracks) / max(len(nearby_tracks), 1), 4),
                "lock_states": _state_counts(nearby_locks, "target_lock_state"),
            },
            contact_summary={
                "nearby_contact_count": len(nearby_contact),
                "dominant_state": _dominant_contact(nearby_contact),
                "state_counts": _state_counts(nearby_contact, "target_contact_state"),
                "max_contact_confidence": round(max([float(item.get("contact_confidence", 0.0)) for item in nearby_contact] + [0.0]), 4),
            },
            action_segments=list(nearby_segments),
            quality_summary=dict(quality_summary),
            keyframes=[
                {
                    "frame_idx": item.get("frame_idx"),
                    "timestamp_ms": item.get("timestamp_ms"),
                    "path": item.get("path"),
                    "clip_id": item.get("clip_id"),
                }
                for item in keyframes
            ],
            background_context=_background_context(nearby_grounding),
            metadata={
                "retrieval_candidate_count": len(candidate_clips),
                "utterance_explicit_target": any(token in str(utterance.get("asr_text", utterance.get("raw_text", ""))) for token in ("杯", "杯子", "cup", "mug", "glass")),
            },
        ).to_record()
        results.append(pack)
    return results


def _dominant_contact(records: list[dict]) -> str:
    counts: dict[str, int] = {}
    for item in records:
        state = str(item.get("target_contact_state", "none"))
        counts[state] = counts.get(state, 0) + 1
    return max(counts.items(), key=lambda pair: pair[1])[0] if counts else "none"


def _state_counts(records: list[dict], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in records:
        state = str(item.get(key, "unknown"))
        counts[state] = counts.get(state, 0) + 1
    return counts


def _background_context(records: list[dict]) -> list[dict]:
    context: list[dict] = []
    seen: set[str] = set()
    for item in records:
        for candidate in item.get("background_candidates", []):
            label = str(candidate.get("class_name", "unknown"))
            if label in seen:
                continue
            seen.add(label)
            context.append(
                {
                    "class_name": label,
                    "confidence": candidate.get("confidence", 0.0),
                    "score_breakdown": candidate.get("score_breakdown", {}),
                }
            )
    return context[:5]


def _overlaps_clip(timestamp_ms: float, clip_ranges: list[tuple[float, float]]) -> bool:
    return any(start_ms <= timestamp_ms <= end_ms for start_ms, end_ms in clip_ranges)


def _segment_overlaps_clips(start_ms: float, end_ms: float, clip_ranges: list[tuple[float, float]]) -> bool:
    return any(start_ms <= clip_end and end_ms >= clip_start for clip_start, clip_end in clip_ranges)
