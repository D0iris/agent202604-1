"""Build phase candidates from action segments."""

from __future__ import annotations


def build_phase_candidates(*, session_id: str, action_segments: list[dict]) -> list[dict]:
    records: list[dict] = []
    mapping = {
        "approach": "reach_contact",
        "touch": "reach_contact",
        "grasp_or_pick": "pick_core",
        "lift": "pick_core",
        "move": "transport",
        "place": "place_confirm",
        "idle": "idle",
        "unknown": "other",
    }
    for index, segment in enumerate(action_segments, start=1):
        records.append(
            {
                "session_id": session_id,
                "pipeline_version": segment.get("pipeline_version"),
                "phase_candidate_id": f"{session_id}_phase_cand_{index:03d}",
                "timestamp_ms": segment.get("start_ms", 0.0),
                "phase_type": mapping.get(str(segment.get("action_type")), "other"),
                "action_segment_id": segment.get("segment_id"),
                "source_action_type": segment.get("action_type"),
                "confidence": segment.get("confidence", 0.0),
            }
        )
    return records
