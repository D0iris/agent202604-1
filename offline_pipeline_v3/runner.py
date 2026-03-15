"""Runner for offline_pipeline_v3."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from offline_pipeline.session_loader import load_session_bundle
from offline_pipeline_v3 import PIPELINE_VERSION
from offline_pipeline_v3.config import load_v3_config
from offline_pipeline_v3.export_annotated_video import export_annotated_video
from offline_pipeline_v3.hands_contact.contact_estimator import estimate_contact_state
from offline_pipeline_v3.hands_contact.grasp_state_estimator import estimate_grasp_state
from offline_pipeline_v3.hands_contact.hand_keypoint_adapter import HandKeypointAdapter
from offline_pipeline_v3.hands_contact.hand_track_builder import build_hand_records
from offline_pipeline_v3.io.artifact_paths import build_artifact_paths
from offline_pipeline_v3.io.jsonl_writer import write_json, write_jsonl
from offline_pipeline_v3.io.manifest_writer import write_manifest, write_report
from offline_pipeline_v3.motion_actions.action_segment_builder import build_action_segments
from offline_pipeline_v3.motion_actions.phase_candidate_builder import build_phase_candidates
from offline_pipeline_v3.motion_actions.target_motion_features import build_target_motion_features
from offline_pipeline_v3.multimodal_retrieval.clip_embedder import build_clip_embeddings
from offline_pipeline_v3.multimodal_retrieval.internvideo_adapter import InternVideoAdapter
from offline_pipeline_v3.multimodal_retrieval.narration_clip_retriever import retrieve_candidate_clips
from offline_pipeline_v3.quality.acceptance_reporter import build_acceptance_report
from offline_pipeline_v3.quality.focus_shift_detector import classify_quality_states
from offline_pipeline_v3.quality.quality_scorer import score_quality
from offline_pipeline_v3.quality.sharpness_estimator import estimate_sharpness
from offline_pipeline_v3.replay.frame_sampler import compute_frame_stride
from offline_pipeline_v3.replay.shot_window_builder import build_windows
from offline_pipeline_v3.replay.video_reader import open_video_reader
from offline_pipeline_v3.segmentation_tracking.grounded_sam2_adapter import GroundedSAM2Adapter
from offline_pipeline_v3.segmentation_tracking.sam2_adapter import SAM2Adapter
from offline_pipeline_v3.segmentation_tracking.target_mask_tracker import build_target_mask_tracks
from offline_pipeline_v3.segmentation_tracking.track_postprocess import postprocess_tracks
from offline_pipeline_v3.semantic_annotation.evidence_pack_builder import build_evidence_packs
from offline_pipeline_v3.semantic_annotation.internvl_adapter import InternVLAdapter
from offline_pipeline_v3.semantic_annotation.phase_annotator import annotate_phases
from offline_pipeline_v3.semantic_annotation.qwen_vl_adapter import QwenVLAdapter
from offline_pipeline_v3.semantic_annotation.subgoal_annotator import annotate_subgoals
from offline_pipeline_v3.semantic_annotation.thought_annotator import annotate_thoughts
from offline_pipeline_v3.target_grounding.grounding_adapter import GroundingAdapter
from offline_pipeline_v3.target_grounding.target_lock_builder import build_target_locks
from offline_pipeline_v3.target_grounding.task_target_config import get_task_target_spec
from shared.env import load_env_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run offline_pipeline_v3 on one runtime_v2 session.")
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "offline_pipeline_v3.yaml",
    )
    parser.add_argument(
        "--export-annotated-video",
        action="store_true",
        help="Export offline/annotated_video_v3.mp4 after JSONL artifacts are written.",
    )
    return parser.parse_args()


def run(session_dir: str | Path, *, config_path: str | Path, export_video: bool = False) -> dict:
    load_env_file(Path(__file__).resolve().parents[1] / ".env")
    bundle = load_session_bundle(session_dir)
    config = load_v3_config(config_path)
    task_spec = get_task_target_spec(config.task_id)
    artifact_paths = build_artifact_paths(bundle.root)
    artifact_paths.keyframes_dir.mkdir(parents=True, exist_ok=True)

    grounding_adapter = GroundingAdapter(config=config.grounding, detector_config=config.detector)
    hand_adapter = HandKeypointAdapter(config.hand)
    sam2_adapter = SAM2Adapter(config.segmentation)
    grounded_sam2 = GroundedSAM2Adapter()

    if bundle.raw_video_path is None:
        raise FileNotFoundError(f"No raw video found for session: {bundle.root}")

    capture = open_video_reader(bundle.raw_video_path)
    native_fps = capture.get(cv2.CAP_PROP_FPS) or max(config.replay.action_fps, config.replay.semantic_fps, 1.0)
    action_stride = compute_frame_stride(native_fps, config.replay.action_fps)
    semantic_stride = compute_frame_stride(native_fps, config.replay.semantic_fps)

    grounding_records: list[dict] = []
    sharpness_values: list[float] = []
    hand_tracks: list[dict] = []
    hand_keypoints: list[dict] = []
    semantic_frames: list[dict] = []
    previous_center = None
    frame_idx = 0
    action_sample_idx = 0
    semantic_sample_idx = 0
    try:
        while True:
            ok, frame_bgr = capture.read()
            if not ok or frame_bgr is None:
                break
            frame_idx += 1
            timestamp_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
            if timestamp_ms <= 0.0:
                timestamp_ms = frame_idx * (1000.0 / max(native_fps, 0.1))

            if frame_idx % action_stride == 0:
                action_sample_idx += 1
                hand_poses = hand_adapter.detect(frame_bgr)
                grounding = grounding_adapter.detect(
                    frame_bgr=frame_bgr,
                    frame_idx=action_sample_idx,
                    timestamp_ms=timestamp_ms,
                    task_spec=task_spec,
                    previous_center=previous_center,
                    hand_poses=hand_poses,
                )
                best = dict(grounding.get("best_target_candidate") or {})
                if best:
                    bbox = tuple(best.get("bbox_xyxy", [0, 0, 0, 0]))
                    previous_center = ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)
                    best.setdefault("metadata", {})["frame_shape"] = list(frame_bgr.shape[:2])
                    best["mask_rle"] = sam2_adapter.segment(
                        bbox_xyxy=list(best.get("bbox_xyxy", [0, 0, 0, 0])),
                        frame_shape=frame_bgr.shape[:2],
                        frame_bgr=frame_bgr,
                    )
                    grounding["best_target_candidate"] = best
                grounding_records.append(grounding)
                sharpness_values.append(estimate_sharpness(frame_bgr))
                frame_hand_tracks, frame_hand_keypoints = build_hand_records(
                    session_id=bundle.session_id,
                    pipeline_version=PIPELINE_VERSION,
                    frame_idx=action_sample_idx,
                    timestamp_ms=timestamp_ms,
                    hand_poses=hand_poses,
                )
                hand_tracks.extend(frame_hand_tracks)
                hand_keypoints.extend(frame_hand_keypoints)

            if frame_idx % semantic_stride == 0:
                semantic_sample_idx += 1
                semantic_frames.append(
                    _build_semantic_frame_record(
                        session_id=bundle.session_id,
                        pipeline_version=PIPELINE_VERSION,
                        frame_idx=semantic_sample_idx,
                        timestamp_ms=timestamp_ms,
                        frame_bgr=frame_bgr,
                        keyframes_dir=artifact_paths.keyframes_dir,
                        save_keyframes=config.replay.save_keyframes,
                    )
                )
    finally:
        capture.release()
        hand_adapter.close()

    target_locks = build_target_locks(grounding_records, min_lock_confidence=config.grounding.min_lock_confidence)
    raw_tracks = build_target_mask_tracks(
        session_id=bundle.session_id,
        pipeline_version=PIPELINE_VERSION,
        task_target_object=task_spec.target_object,
        grounding_records=grounding_records,
        sam2_adapter=sam2_adapter,
    )
    target_tracks = postprocess_tracks(
        raw_tracks,
        min_track_length=config.segmentation.min_track_length,
        reconnect_gap_ms=float(config.segmentation.reconnect_gap) * 1000.0 / max(config.replay.action_fps, 1.0),
    )
    contact_records = []
    for target_track in target_tracks:
        timestamp_ms = round(float(target_track.get("timestamp_ms", 0.0)), 3)
        hands_at_ts = [item for item in hand_tracks if round(float(item.get("timestamp_ms", 0.0)), 3) == timestamp_ms]
        contact = estimate_contact_state(
            hand_records=hands_at_ts,
            target_record=target_track,
            near_threshold_px=config.hands_contact.near_threshold_px,
            touch_threshold_px=config.hands_contact.touch_threshold_px,
        )
        contact["session_id"] = bundle.session_id
        contact["pipeline_version"] = PIPELINE_VERSION
        contact["timestamp_ms"] = timestamp_ms
        contact["frame_idx"] = target_track.get("frame_idx")
        contact["grasp_state"] = estimate_grasp_state(contact)
        contact_records.append(contact)

    motion_features = build_target_motion_features(target_tracks)
    action_segments = build_action_segments(
        session_id=bundle.session_id,
        pipeline_version=PIPELINE_VERSION,
        task_target_object=task_spec.target_object,
        target_tracks=target_tracks,
        contact_records=contact_records,
        motion_features=motion_features,
        min_segment_ms=config.motion_actions.min_segment_ms,
        move_threshold_px=config.motion_actions.move_threshold_px,
        lift_threshold_px=config.motion_actions.lift_threshold_px,
        acceleration_threshold_px=config.motion_actions.acceleration_threshold_px,
        height_change_threshold_px=config.motion_actions.height_change_threshold_px,
        iou_drop_threshold=config.motion_actions.iou_drop_threshold,
    )
    phase_candidates = build_phase_candidates(session_id=bundle.session_id, action_segments=action_segments)
    last_ts = max(
        [float(item.get("timestamp_ms", 0.0)) for item in target_tracks]
        + [float(item.get("timestamp_ms", 0.0)) for item in semantic_frames]
        + [0.0]
    )
    clip_windows = build_windows(
        end_timestamp_ms=last_ts,
        window_ms=config.replay.semantic_window_ms,
        stride_ms=config.replay.semantic_stride_ms,
    )
    semantic_frames = _assign_clip_ids(semantic_frames, clip_windows)
    internvideo = InternVideoAdapter(config.retrieval)
    clip_embeddings = build_clip_embeddings(
        session_id=bundle.session_id,
        pipeline_version=PIPELINE_VERSION,
        windows=clip_windows,
        action_segments=action_segments,
        target_tracks=target_tracks,
        contact_records=contact_records,
        semantic_frames=semantic_frames,
        adapter=internvideo,
    )
    retrieval_records = retrieve_candidate_clips(
        session_id=bundle.session_id,
        pipeline_version=PIPELINE_VERSION,
        narration_records=bundle.realtime_narration,
        clip_embeddings=clip_embeddings,
        action_segments=action_segments,
        task_target_object=task_spec.target_object,
        top_k=config.retrieval.top_k,
    )
    quality_states = classify_quality_states(
        sharpness_values,
        low_threshold=config.quality.sharpness_low_threshold,
        recover_threshold=config.quality.sharpness_recover_threshold,
        recover_frames=config.quality.focus_shift_recover_frames,
    )
    quality_score = score_quality(
        session_id=bundle.session_id,
        pipeline_version=PIPELINE_VERSION,
        task_id=task_spec.task_id,
        quality_states=quality_states,
        target_tracks=target_tracks,
        action_segments=action_segments,
        retrieval_records=retrieval_records,
        required_actions=task_spec.required_actions,
        review_focus_shift_ratio=config.quality.review_focus_shift_ratio,
        reject_target_lock_ratio=config.quality.reject_target_lock_ratio,
    )
    evidence_packs = build_evidence_packs(
        session_id=bundle.session_id,
        pipeline_version=PIPELINE_VERSION,
        task_id=task_spec.task_id,
        task_target_object=task_spec.target_object,
        narration_records=bundle.realtime_narration,
        retrieval_records=retrieval_records,
        target_tracks=target_tracks,
        target_locks=target_locks,
        grounding_records=grounding_records,
        contact_records=contact_records,
        action_segments=action_segments,
        quality_summary=quality_score,
        semantic_frames=semantic_frames,
    )
    qwen_adapter = QwenVLAdapter(config.semantic)
    internvl_adapter = InternVLAdapter(config.semantic)
    thought_annotations = annotate_thoughts(
        session_id=bundle.session_id,
        pipeline_version=PIPELINE_VERSION,
        evidence_packs=evidence_packs,
        qwen_adapter=qwen_adapter,
        enable_qwen_vl=config.semantic.enable_qwen_vl,
    )
    phase_annotations = annotate_phases(
        session_id=bundle.session_id,
        pipeline_version=PIPELINE_VERSION,
        phase_candidates=phase_candidates,
        evidence_packs=evidence_packs,
    )
    subgoal_annotations = annotate_subgoals(
        session_id=bundle.session_id,
        pipeline_version=PIPELINE_VERSION,
        thought_annotations=thought_annotations,
        phase_annotations=phase_annotations,
        internvl_adapter=internvl_adapter,
        enable_internvl=config.semantic.enable_internvl,
    )
    acceptance_report = build_acceptance_report(
        quality_score,
        review_focus_shift_ratio=config.quality.review_focus_shift_ratio,
        reject_target_lock_ratio=config.quality.reject_target_lock_ratio,
    )

    write_jsonl(artifact_paths.target_tracks, target_tracks)
    write_jsonl(artifact_paths.hand_tracks, hand_tracks)
    write_jsonl(artifact_paths.hand_keypoints, hand_keypoints)
    write_jsonl(artifact_paths.hand_target_contact, contact_records)
    write_jsonl(artifact_paths.action_segments, action_segments)
    write_jsonl(artifact_paths.clip_embeddings, clip_embeddings)
    write_jsonl(artifact_paths.narration_clip_retrieval, retrieval_records)
    write_jsonl(artifact_paths.evidence_packs, evidence_packs)
    write_jsonl(artifact_paths.thought_annotations, thought_annotations)
    write_jsonl(artifact_paths.task_phases, phase_annotations)
    write_jsonl(artifact_paths.subgoals, subgoal_annotations)
    write_json(artifact_paths.quality_score, quality_score)
    write_report(artifact_paths.acceptance_report, acceptance_report)

    manifest = {
        "session_id": bundle.session_id,
        "pipeline_version": PIPELINE_VERSION,
        "task_id": task_spec.task_id,
        "task_target_object": task_spec.target_object,
        "model_backends": {
            "grounding": grounding_adapter.backend_name,
            "segmentation_tracking": grounded_sam2.backend_name if grounding_adapter.backend_name == "grounded_sam2" and grounded_sam2.is_available() else sam2_adapter.backend_name,
            "hands": "mediapipe_or_heuristic",
            "retrieval": internvideo.backend_name,
            "qwen_vl": qwen_adapter.backend_name,
            "internvl": internvl_adapter.backend_name,
        },
        "model_sources": {
            "grounding_model_dir": config.grounding.local_model_dir or config.grounding.model_id,
            "sam2_model_dir": config.segmentation.local_model_dir or config.segmentation.model_id,
            "qwen_model": config.semantic.qwen_model,
            "qwen_base_url": config.semantic.qwen_base_url,
        },
        "replay": {
            "native_fps": round(float(native_fps), 4),
            "action_fps": config.replay.action_fps,
            "semantic_fps": config.replay.semantic_fps,
            "action_stride": action_stride,
            "semantic_stride": semantic_stride,
            "action_frame_count": len(grounding_records),
            "semantic_frame_count": len(semantic_frames),
            "keyframe_count": len([item for item in semantic_frames if item.get("path")]),
        },
        "counts": {
            "grounding_frames": len(grounding_records),
            "target_tracks_v3": len(target_tracks),
            "hand_tracks_v3": len(hand_tracks),
            "hand_target_contact_v3": len(contact_records),
            "action_segments_v3": len(action_segments),
            "clip_embeddings_v3": len(clip_embeddings),
            "narration_clip_retrieval_v3": len(retrieval_records),
            "evidence_packs_v3": len(evidence_packs),
            "thought_annotations_v3": len(thought_annotations),
            "task_phases_v3": len(phase_annotations),
            "subgoals_v3": len(subgoal_annotations),
        },
        "quality_summary": quality_score,
        "artifacts": {name: str(path) for name, path in artifact_paths.__dict__.items()},
    }
    if export_video:
        annotated_video_path = export_annotated_video(bundle.root, output_path=artifact_paths.annotated_video)
        manifest["artifacts"]["annotated_video"] = str(annotated_video_path)
        manifest["annotated_video_exported"] = True
    write_manifest(artifact_paths.manifest, manifest)
    return manifest


def main() -> int:
    args = parse_args()
    run(args.session, config_path=args.config, export_video=args.export_annotated_video)
    return 0


def _build_semantic_frame_record(
    *,
    session_id: str,
    pipeline_version: str,
    frame_idx: int,
    timestamp_ms: float,
    frame_bgr,
    keyframes_dir: Path,
    save_keyframes: bool,
) -> dict:
    path = ""
    if save_keyframes:
        filename = f"keyframe_{frame_idx:05d}_{int(round(timestamp_ms)):08d}.jpg"
        output_path = keyframes_dir / filename
        cv2.imwrite(str(output_path), frame_bgr)
        path = str(output_path)
    return {
        "session_id": session_id,
        "pipeline_version": pipeline_version,
        "frame_idx": frame_idx,
        "timestamp_ms": round(timestamp_ms, 3),
        "path": path,
    }


def _assign_clip_ids(semantic_frames: list[dict], clip_windows: list[dict]) -> list[dict]:
    enriched: list[dict] = []
    for frame in semantic_frames:
        timestamp_ms = float(frame.get("timestamp_ms", 0.0))
        clip_id = ""
        for clip in clip_windows:
            if float(clip["start_ms"]) <= timestamp_ms <= float(clip["end_ms"]):
                clip_id = str(clip["clip_id"])
                break
        enriched.append({**frame, "clip_id": clip_id})
    return enriched


if __name__ == "__main__":
    raise SystemExit(main())
