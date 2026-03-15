"""Narration-to-clip coarse retrieval."""

from __future__ import annotations

from offline_pipeline_v3.target_grounding.task_target_config import canonicalize_label


def retrieve_candidate_clips(
    *,
    session_id: str,
    pipeline_version: str,
    narration_records: list[dict],
    clip_embeddings: list[dict],
    action_segments: list[dict],
    task_target_object: str,
    top_k: int,
) -> list[dict]:
    results: list[dict] = []
    for utterance in narration_records:
        utterance_ts = float(utterance.get("timestamp_ms", 0.0))
        utterance_text = str(utterance.get("asr_text", utterance.get("raw_text", "")))
        candidates = []
        for clip in clip_embeddings:
            score = (
                _time_score(utterance_ts, clip)
                + _action_bonus(clip, action_segments, utterance_text)
                + _target_bonus(task_target_object, utterance_text)
                + _embedding_bonus(clip)
            )
            candidates.append(
                {
                    "clip_id": clip["clip_id"],
                    "score": round(score, 4),
                    "start_ms": clip["start_ms"],
                    "end_ms": clip["end_ms"],
                    "dominant_action": clip.get("feature_summary", {}).get("dominant_action", "idle"),
                }
            )
        candidates.sort(key=lambda item: item["score"], reverse=True)
        results.append(
            {
                "session_id": session_id,
                "pipeline_version": pipeline_version,
                "utterance_id": utterance.get("utterance_id", ""),
                "timestamp_ms": utterance_ts,
                "task_target_object": task_target_object,
                "utterance_text": utterance_text,
                "candidate_clips": candidates[:top_k],
            }
        )
    return results


def _time_score(timestamp_ms: float, clip: dict) -> float:
    clip_mid = (float(clip["start_ms"]) + float(clip["end_ms"])) / 2.0
    return max(0.0, 1.0 - abs(timestamp_ms - clip_mid) / 4000.0)


def _action_bonus(clip: dict, action_segments: list[dict], utterance_text: str) -> float:
    start_ms = float(clip["start_ms"])
    end_ms = float(clip["end_ms"])
    overlap_bonus = 0.35 if any(float(seg.get("start_ms", 0.0)) <= end_ms and float(seg.get("end_ms", 0.0)) >= start_ms for seg in action_segments) else 0.0
    dominant_action = str(clip.get("feature_summary", {}).get("dominant_action", "idle"))
    action_hints = {
        "approach": ("靠近", "伸手", "接近"),
        "touch": ("碰", "摸"),
        "grasp_or_pick": ("拿", "抓", "握"),
        "lift": ("拿起", "抬"),
        "move": ("移动", "放到", "移到"),
        "place": ("放下", "放稳"),
    }
    utterance_bonus = 0.0
    if any(token in utterance_text for token in action_hints.get(dominant_action, ())):
        utterance_bonus = 0.2
    return overlap_bonus + utterance_bonus


def _target_bonus(task_target_object: str, utterance_text: str) -> float:
    canonical = canonicalize_label(task_target_object)
    if canonical and canonical in utterance_text.lower():
        return 0.25
    if utterance_text and any(token in utterance_text for token in ("这个", "它", "杯子", "杯")):
        return 0.1
    return 0.15 if task_target_object else 0.0


def _embedding_bonus(clip: dict) -> float:
    summary = clip.get("feature_summary", {})
    return float(summary.get("target_lock_ratio", 0.0)) * 0.15 + float(summary.get("avg_contact_confidence", 0.0)) * 0.1
