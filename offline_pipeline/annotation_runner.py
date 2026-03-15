"""Offline production runner: raw replay, evidence extraction, alignment, and acceptance."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from offline_pipeline.alignment import align_language_and_actions, write_alignment
from offline_pipeline.phase_builder import (
    build_subgoals,
    build_task_phases,
    write_subgoals,
    write_task_phases,
)
from offline_pipeline.quality_scoring import (
    score_session_quality,
    write_acceptance_report,
    write_quality_score,
)
from offline_pipeline.replay_extractor import OfflineReplayConfig, extract_offline_evidence
from offline_pipeline.session_loader import load_session_bundle
from offline_pipeline.thought_builder import build_thought_annotations, write_thought_annotations
from shared.env import load_env_file
from shared.config import load_yaml_config
from shared.logging import get_logger


LOGGER = get_logger("offline_pipeline.runner")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run offline production annotation for one runtime_v2 session.")
    parser.add_argument("--session", type=Path, required=True, help="Path to a runtime_v2 session directory.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "offline_pipeline.yaml",
        help="Path to offline pipeline YAML config.",
    )
    return parser.parse_args()


def run_annotation_pipeline(session_dir: str | Path, *, config_path: str | Path | None = None) -> dict[str, Any]:
    """Run the multi-stage offline production pipeline."""

    load_env_file(Path(__file__).resolve().parents[1] / ".env")
    bundle = load_session_bundle(session_dir)
    if bundle.raw_video_path is None:
        raise FileNotFoundError(f"No raw video found under {bundle.root / 'raw' / 'video'}")

    config_payload = load_yaml_config(
        config_path if config_path is not None else Path(__file__).resolve().parents[1] / "configs" / "offline_pipeline.yaml"
    )
    task_id = str(
        config_payload.get("task", {}).get(
            "id",
            bundle.meta.get("extra", {}).get("task_id", "pick_cup"),
        )
    )
    replay_config = OfflineReplayConfig(
        sample_fps=float(config_payload["replay"].get("sample_fps", 6.0)),
        blur_threshold=float(config_payload["replay"].get("blur_threshold", 80.0)),
        motion_threshold_px=float(config_payload["replay"].get("motion_threshold_px", 20.0)),
        contact_near_threshold_px=float(config_payload["replay"].get("contact_near_threshold_px", 180.0)),
        contact_touch_threshold_px=float(config_payload["replay"].get("contact_touch_threshold_px", 90.0)),
        min_segment_duration_ms=float(config_payload["replay"].get("min_segment_duration_ms", 300.0)),
        detector_enabled=bool(config_payload["detector"].get("enabled", True)),
        detector_model_name=str(config_payload["detector"].get("model_name", "yolo11s-seg.pt")),
        detector_device=str(config_payload["detector"].get("device", "cpu")),
        detector_conf_threshold=float(config_payload["detector"].get("conf_threshold", 0.25)),
        detector_iou_threshold=float(config_payload["detector"].get("iou_threshold", 0.45)),
        hand_enabled=bool(config_payload["hand"].get("enabled", True)),
        hand_max_num_hands=int(config_payload["hand"].get("max_num_hands", 2)),
        hand_min_detection_confidence=float(config_payload["hand"].get("min_detection_confidence", 0.5)),
        hand_min_tracking_confidence=float(config_payload["hand"].get("min_tracking_confidence", 0.5)),
        task_id=task_id,
    )

    offline_root = bundle.root / "offline"
    replay_outputs = extract_offline_evidence(
        video_path=bundle.raw_video_path,
        output_dir=offline_root,
        config=replay_config,
    )
    alignment_records = align_language_and_actions(
        bundle.root,
        frame_window_ms=float(config_payload["alignment"].get("frame_window_ms", 1500.0)),
        segment_window_ms=float(config_payload["alignment"].get("segment_window_ms", 5000.0)),
    )
    alignment_path = write_alignment(bundle.root, alignment_records)
    thought_annotations = build_thought_annotations(
        bundle.root,
        alignment_records=alignment_records,
        llm_config=dict(config_payload.get("llm", {}) or {}),
    )
    thought_path = write_thought_annotations(bundle.root, thought_annotations)
    task_phases = build_task_phases(
        session_id=bundle.session_id,
        action_segments=replay_outputs["action_segments"],
        thought_annotations=thought_annotations,
    )
    task_phases_path = write_task_phases(bundle.root, task_phases)
    subgoals = build_subgoals(
        session_id=bundle.session_id,
        thought_annotations=thought_annotations,
        task_phases=task_phases,
    )
    subgoals_path = write_subgoals(bundle.root, subgoals)
    quality_record = score_session_quality(bundle.root, alignment_records=alignment_records)
    quality_path = write_quality_score(bundle.root, quality_record)
    acceptance_path = write_acceptance_report(bundle.root, quality_record)
    manifest = build_manifest(
        bundle=bundle,
        config=config_payload,
        task_id=task_id,
        replay_outputs=replay_outputs,
        alignment_count=len(alignment_records),
        thought_count=len(thought_annotations),
        task_phase_count=len(task_phases),
        subgoal_count=len(subgoals),
        quality_record=quality_record,
        alignment_path=alignment_path,
        thought_path=thought_path,
        task_phases_path=task_phases_path,
        subgoals_path=subgoals_path,
        quality_path=quality_path,
        acceptance_path=acceptance_path,
    )
    manifest_path = write_manifest(bundle.root, manifest)
    summary = build_annotation_summary(bundle.root, manifest, quality_record)
    summary_path = write_annotation_summary(bundle.root, summary)

    LOGGER.info(
        "offline production pipeline complete | session=%s manifest=%s summary=%s",
        bundle.session_id,
        manifest_path.name,
        summary_path.name,
    )
    return summary


def build_manifest(
    *,
    bundle,
    config: dict[str, Any],
    task_id: str,
    replay_outputs: dict[str, list[dict[str, Any]]],
    alignment_count: int,
    thought_count: int,
    task_phase_count: int,
    subgoal_count: int,
    quality_record: dict[str, Any],
    alignment_path: Path,
    thought_path: Path,
    task_phases_path: Path,
    subgoals_path: Path,
    quality_path: Path,
    acceptance_path: Path,
) -> dict[str, Any]:
    return {
        "session_id": bundle.session_id,
        "pipeline_version": "offline_pipeline_v2",
        "task_id": task_id,
        "stages": {
            "raw_replay": {
                "status": "completed",
                "frame_evidence_count": len(replay_outputs["frame_evidence"]),
                "object_track_count": len(replay_outputs["object_tracks"]),
                "hand_track_count": len(replay_outputs["hand_tracks"]),
                "contact_record_count": len(replay_outputs["hand_object_contact"]),
                "action_segment_count": len(replay_outputs["action_segments"]),
                "video_path": str(bundle.raw_video_path) if bundle.raw_video_path is not None else None,
            },
            "fine_alignment": {
                "status": "completed",
                "alignment_count": alignment_count,
                "output_path": str(alignment_path),
            },
            "thought_annotation": {
                "status": "completed",
                "thought_count": thought_count,
                "output_path": str(thought_path),
            },
            "task_phase_annotation": {
                "status": "completed",
                "task_phase_count": task_phase_count,
                "subgoal_count": subgoal_count,
                "task_phases_path": str(task_phases_path),
                "subgoals_path": str(subgoals_path),
            },
            "quality_acceptance": {
                "status": "completed",
                "score": quality_record.get("score"),
                "acceptance": quality_record.get("acceptance"),
                "quality_path": str(quality_path),
                "acceptance_path": str(acceptance_path),
            },
        },
        "config": config,
        "source_layers": {
            "raw_video": str(bundle.raw_video_path) if bundle.raw_video_path is not None else None,
            "raw_audio": str(bundle.raw_audio_path) if bundle.raw_audio_path is not None else None,
            "realtime_events": str(bundle.root / "realtime" / "events.jsonl"),
            "realtime_narration": str(bundle.root / "realtime" / "narration.jsonl"),
            "realtime_feedback": str(bundle.root / "realtime" / "feedback" / "feedback.jsonl"),
        },
    }


def write_manifest(session_dir: Path, manifest: dict[str, Any]) -> Path:
    output_path = session_dir / "offline" / "manifest.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, ensure_ascii=False, indent=2)
    return output_path


def build_annotation_summary(session_dir: Path, manifest: dict[str, Any], quality_record: dict[str, Any]) -> dict[str, Any]:
    return {
        "session_id": session_dir.name,
        "pipeline_version": manifest.get("pipeline_version", "offline_pipeline_v2"),
        "data_layers": {
            "raw_collection_data": {
                "video_dir": str(session_dir / "raw" / "video"),
                "audio_dir": str(session_dir / "raw" / "audio"),
            },
            "realtime_correction_events": {
                "events_path": str(session_dir / "realtime" / "events.jsonl"),
                "narration_path": str(session_dir / "realtime" / "narration.jsonl"),
                "feedback_path": str(session_dir / "realtime" / "feedback" / "feedback.jsonl"),
            },
            "offline_annotation_results": {
                "manifest_path": str(session_dir / "offline" / "manifest.json"),
                "frame_evidence_path": str(session_dir / "offline" / "frame_evidence.jsonl"),
                "object_tracks_path": str(session_dir / "offline" / "object_tracks.jsonl"),
                "hand_tracks_path": str(session_dir / "offline" / "hand_tracks.jsonl"),
                "hand_keypoints_path": str(session_dir / "offline" / "hand_keypoints.jsonl"),
                "hand_object_contact_path": str(session_dir / "offline" / "hand_object_contact.jsonl"),
                "action_segments_path": str(session_dir / "offline" / "action_segments.jsonl"),
                "alignment_path": str(session_dir / "offline" / "alignment.jsonl"),
                "thought_annotations_path": str(session_dir / "offline" / "thought_annotations.jsonl"),
                "task_phases_path": str(session_dir / "offline" / "task_phases.jsonl"),
                "subgoals_path": str(session_dir / "offline" / "subgoals.jsonl"),
                "quality_path": str(session_dir / "offline" / "quality_score.json"),
                "acceptance_path": str(session_dir / "offline" / "acceptance_report.json"),
            },
        },
        "manifest": manifest,
        "quality_record": quality_record,
    }


def write_annotation_summary(session_dir: Path, summary: dict[str, Any]) -> Path:
    output_path = session_dir / "offline" / "annotation_summary.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    return output_path


def main() -> int:
    args = parse_args()
    run_annotation_pipeline(args.session, config_path=args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
