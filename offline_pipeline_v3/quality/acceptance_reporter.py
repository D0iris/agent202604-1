"""Acceptance reporting for offline_pipeline_v3."""

from __future__ import annotations


def build_acceptance_report(
    quality_score: dict,
    *,
    review_focus_shift_ratio: float = 0.25,
    reject_target_lock_ratio: float = 0.25,
) -> dict:
    persistent_ratio = float(quality_score.get("persistent_unusable_ratio", 0.0))
    target_lock_ratio = float(quality_score.get("target_lock_ratio", 0.0))
    required_action_coverage = float(quality_score.get("required_action_coverage", 0.0))
    narration_alignment_ratio = float(quality_score.get("narration_alignment_ratio", 0.0))
    focus_shift_ratio = float(quality_score.get("possible_focus_shift_ratio", 0.0))
    action_segment_stability = float(quality_score.get("metadata", {}).get("action_segment_stability", 0.0))
    acceptance = "accept"
    reasons = list(quality_score.get("quality_failure_reasons", []))
    if persistent_ratio > 0.65 or target_lock_ratio < reject_target_lock_ratio or required_action_coverage < 0.34 or narration_alignment_ratio < 0.2:
        acceptance = "reject_rerecord"
    elif persistent_ratio > 0.5 or target_lock_ratio < 0.45 or required_action_coverage < 0.5 or narration_alignment_ratio < 0.35:
        acceptance = "review_major"
    elif focus_shift_ratio > review_focus_shift_ratio or persistent_ratio > 0.45 or required_action_coverage < 0.67 or narration_alignment_ratio < 0.5 or action_segment_stability < 0.6:
        acceptance = "review"
    if not reasons:
        if acceptance == "review_major" and persistent_ratio > 0.5:
            reasons.append(f"persistent_unusable_ratio={persistent_ratio:.4f} exceeds major-review threshold 0.50")
        elif acceptance == "review_major" and target_lock_ratio < 0.45:
            reasons.append(f"target_lock_ratio={target_lock_ratio:.4f} is below major-review threshold 0.45")
        elif acceptance == "review" and focus_shift_ratio > review_focus_shift_ratio:
            reasons.append(f"possible_focus_shift_ratio={focus_shift_ratio:.4f} exceeds review threshold {review_focus_shift_ratio:.2f}")
        elif acceptance == "review" and persistent_ratio > 0.45:
            reasons.append(f"persistent_unusable_ratio={persistent_ratio:.4f} exceeds review threshold 0.45")
        elif acceptance == "accept":
            reasons.append("target-centric evidence is sufficiently stable")
    return {
        "session_id": quality_score.get("session_id"),
        "pipeline_version": quality_score.get("pipeline_version"),
        "task_id": quality_score.get("task_id"),
        "acceptance": acceptance,
        "acceptance_reason": "; ".join(reasons),
        "metrics": {
            "persistent_unusable_ratio": persistent_ratio,
            "target_lock_ratio": target_lock_ratio,
            "required_action_coverage": required_action_coverage,
            "narration_alignment_ratio": narration_alignment_ratio,
            "low_sharpness_ratio": float(quality_score.get("low_sharpness_ratio", 0.0)),
            "possible_focus_shift_ratio": focus_shift_ratio,
            "action_segment_stability": action_segment_stability,
        },
    }
