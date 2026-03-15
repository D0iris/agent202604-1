"""Convert per-frame target candidates into a task-focused target lock timeline."""

from __future__ import annotations


def build_target_locks(
    grounding_records: list[dict],
    *,
    min_lock_confidence: float,
) -> list[dict]:
    records: list[dict] = []
    for item in grounding_records:
        confidence = float(item.get("target_lock_confidence", 0.0))
        state = "locked" if confidence >= min_lock_confidence else "unknown"
        best = dict(item.get("best_target_candidate") or {})
        records.append(
            {
                "frame_idx": item.get("frame_idx"),
                "timestamp_ms": item.get("timestamp_ms"),
                "target_lock_state": state,
                "target_lock_confidence": confidence,
                "task_target_label": best.get("class_name") if state == "locked" else "unknown",
                "best_target_candidate": best,
                "background_candidates": list(item.get("background_candidates", [])),
            }
        )
    return records
