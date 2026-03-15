"""Layered quality scoring for offline_pipeline_v3."""

from __future__ import annotations

from offline_pipeline_v3.schemas.quality_schema import QualityScoreRecord


def score_quality(
    *,
    session_id: str,
    pipeline_version: str,
    task_id: str,
    quality_states: list[dict],
    target_tracks: list[dict],
    action_segments: list[dict],
    retrieval_records: list[dict],
    required_actions: tuple[str, ...],
    review_focus_shift_ratio: float,
    reject_target_lock_ratio: float,
) -> dict:
    total = max(1, len(quality_states))
    low_ratio = sum(1 for item in quality_states if item.get("low_sharpness")) / total
    focus_ratio = sum(1 for item in quality_states if item.get("possible_focus_shift")) / total
    persistent_ratio = sum(1 for item in quality_states if item.get("persistent_unusable")) / total
    target_lock_ratio = sum(1 for item in target_tracks if item.get("is_task_target")) / max(1, len(target_tracks))
    action_types = {str(item.get("action_type", "")) for item in action_segments}
    required_present = len([item for item in required_actions if _required_action_present(item, action_segments, action_types)])
    required_action_coverage = required_present / max(1, len(required_actions))
    retrieval_aligned = sum(1 for item in retrieval_records if item.get("candidate_clips")) / max(1, len(retrieval_records))
    action_segment_stability = sum(float(item.get("confidence", 0.0)) for item in action_segments) / max(1, len(action_segments))
    reasons = []
    if persistent_ratio > 0.65:
        reasons.append("persistent unusable quality exceeds 0.65")
    if target_lock_ratio < reject_target_lock_ratio:
        reasons.append("task target cannot be stably locked")
    if required_action_coverage < 0.5:
        reasons.append("required task-target actions are missing")
    if retrieval_aligned < 0.4:
        reasons.append("narration-to-action alignment is too weak")
    if focus_ratio > review_focus_shift_ratio:
        reasons.append("focus shift is frequent even though quality partially recovers")
    if action_segment_stability < 0.45:
        reasons.append("action segments are present but not stable enough")
    return QualityScoreRecord(
        session_id=session_id,
        pipeline_version=pipeline_version,
        task_id=task_id,
        low_sharpness_ratio=round(low_ratio, 4),
        possible_focus_shift_ratio=round(focus_ratio, 4),
        persistent_unusable_ratio=round(persistent_ratio, 4),
        target_lock_ratio=round(target_lock_ratio, 4),
        required_action_coverage=round(required_action_coverage, 4),
        narration_alignment_ratio=round(retrieval_aligned, 4),
        quality_failure_reasons=reasons,
        metadata={
            "action_types": sorted(action_types),
            "action_segment_stability": round(action_segment_stability, 4),
            "quality_state_count": total,
        },
    ).to_record()


def _required_action_present(required_action: str, action_segments: list[dict], action_types: set[str]) -> bool:
    if required_action in action_types:
        return True
    if required_action == "contact":
        return "touch" in action_types or any(
            "grasp_like" in item.get("evidence", {}).get("contact", []) for item in action_segments
        )
    if required_action == "grasp_or_pick":
        return "grasp_or_pick" in action_types or "lift" in action_types or "move" in action_types
    if required_action == "approach":
        return "approach" in action_types or "touch" in action_types or "grasp_or_pick" in action_types or "move" in action_types
    return False
