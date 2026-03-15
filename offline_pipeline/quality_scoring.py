"""Production-style offline quality scoring using raw replay evidence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from offline_pipeline.session_loader import load_session_bundle


def score_session_quality(session_dir: str | Path, *, alignment_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Score one session across raw, realtime, and offline evidence layers."""

    bundle = load_session_bundle(session_dir)
    offline_root = bundle.root / "offline"
    frame_evidence = _load_jsonl(offline_root / "frame_evidence.jsonl")
    action_segments = _load_jsonl(offline_root / "action_segments.jsonl")

    total_frames = len(frame_evidence)
    blurry_ratio = _ratio(sum(1 for item in frame_evidence if bool(item.get("is_blurry"))), total_frames)
    hand_visible_ratio = _ratio(sum(1 for item in frame_evidence if bool(item.get("hand_visible"))), total_frames)
    object_detected_ratio = _ratio(sum(1 for item in frame_evidence if int(item.get("object_count", 0)) > 0), total_frames)
    manipulated_ratio = _ratio(sum(1 for item in frame_evidence if item.get("manipulated_object")), total_frames)
    transport_ratio = _ratio(sum(1 for item in frame_evidence if item.get("action_state") == "transport"), total_frames)
    alignment_coverage = _ratio(
        sum(1 for item in alignment_records if dict(item.get("alignment_summary", {})).get("has_behavior_context")),
        len(alignment_records),
    )
    object_consistency_ratio = _ratio(
        sum(1 for item in alignment_records if dict(item.get("alignment_summary", {})).get("object_consistency") == "consistent"),
        len(alignment_records),
    )
    missing_target_count = _count_issue(bundle.realtime_events, "missing_target_mention")
    wrong_target_count = _count_risk(bundle.realtime_events, "speech_mentions_wrong_target")

    score = 100.0
    score -= blurry_ratio * 25.0
    score -= (1.0 - hand_visible_ratio) * 15.0
    score -= (1.0 - object_detected_ratio) * 15.0
    score -= (1.0 - manipulated_ratio) * 10.0
    score -= (1.0 - alignment_coverage) * 15.0
    score -= (1.0 - object_consistency_ratio) * 10.0
    score += min(5.0, len(action_segments))
    score += transport_ratio * 5.0
    score -= min(10.0, missing_target_count * 2.0)
    score -= min(10.0, wrong_target_count * 4.0)
    score = max(0.0, min(100.0, round(score, 2)))

    acceptance = "accept"
    if blurry_ratio > 0.65:
        acceptance = "reject_rerecord"
    elif blurry_ratio > 0.50:
        acceptance = "review_major"
    elif score < 60.0 or object_detected_ratio < 0.3:
        acceptance = "reject"
    elif score < 80.0 or alignment_coverage < 0.5 or object_consistency_ratio < 0.5:
        acceptance = "review"

    return {
        "session_id": bundle.session_id,
        "score": score,
        "acceptance": acceptance,
        "raw_data": {
            "video_exists": bundle.raw_video_path is not None,
            "audio_exists": bundle.raw_audio_path is not None,
            "video_path": str(bundle.raw_video_path) if bundle.raw_video_path is not None else None,
            "audio_path": str(bundle.raw_audio_path) if bundle.raw_audio_path is not None else None,
        },
        "realtime_summary": {
            "event_count": len(bundle.realtime_events),
            "feedback_count": len(bundle.realtime_feedback),
            "speech_event_count": len(bundle.speech_events),
            "missing_target_mention": missing_target_count,
            "speech_mentions_wrong_target": wrong_target_count,
        },
        "offline_summary": {
            "frame_evidence_count": total_frames,
            "action_segment_count": len(action_segments),
            "alignment_count": len(alignment_records),
            "blurry_ratio": round(blurry_ratio, 3),
            "hand_visible_ratio": round(hand_visible_ratio, 3),
            "object_detected_ratio": round(object_detected_ratio, 3),
            "manipulated_ratio": round(manipulated_ratio, 3),
            "transport_ratio": round(transport_ratio, 3),
            "alignment_coverage": round(alignment_coverage, 3),
            "object_consistency_ratio": round(object_consistency_ratio, 3),
        },
        "acceptance_reason": _build_reason(
            score=score,
            acceptance=acceptance,
            blurry_ratio=blurry_ratio,
            object_detected_ratio=object_detected_ratio,
            alignment_coverage=alignment_coverage,
            object_consistency_ratio=object_consistency_ratio,
        ),
        "stage_version": "offline_pipeline_v2",
    }


def write_quality_score(session_dir: str | Path, score_record: dict[str, Any]) -> Path:
    root = Path(session_dir).expanduser().resolve()
    output_path = root / "offline" / "quality_score.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(score_record, file, ensure_ascii=False, indent=2)
    return output_path


def write_acceptance_report(session_dir: str | Path, score_record: dict[str, Any]) -> Path:
    root = Path(session_dir).expanduser().resolve()
    output_path = root / "offline" / "acceptance_report.json"
    report = {
        "session_id": score_record.get("session_id"),
        "acceptance": score_record.get("acceptance"),
        "score": score_record.get("score"),
        "reason": score_record.get("acceptance_reason"),
        "stage_version": score_record.get("stage_version"),
    }
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
    return output_path


def _build_reason(
    *,
    score: float,
    acceptance: str,
    blurry_ratio: float,
    object_detected_ratio: float,
    alignment_coverage: float,
    object_consistency_ratio: float,
) -> str:
    parts = [f"score={score}", f"acceptance={acceptance}"]
    if blurry_ratio > 0.5:
        parts.append("raw video is too blurry for stable annotation")
    if blurry_ratio > 0.65:
        parts.append("session should be rerecorded because blur ratio exceeds 0.65")
    if object_detected_ratio < 0.5:
        parts.append("object evidence coverage is too low")
    if alignment_coverage < 0.5:
        parts.append("speech-to-behavior alignment coverage is too low")
    if object_consistency_ratio < 0.5:
        parts.append("spoken object and offline object evidence are inconsistent")
    if len(parts) == 2:
        parts.append("raw, realtime, and offline evidence are sufficiently coherent")
    return "; ".join(parts)


def _count_issue(events: list[dict[str, Any]], key: str) -> int:
    return sum(1 for item in events if key in list(item.get("missing_slots", []) or []))


def _count_risk(events: list[dict[str, Any]], key: str) -> int:
    return sum(1 for item in events if key in list(item.get("risk_flags", []) or []))


def _ratio(value: float, total: int) -> float:
    return 0.0 if total <= 0 else float(value) / float(total)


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
