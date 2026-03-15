"""Artifact path helpers for offline_pipeline_v3."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ArtifactPaths:
    root: Path
    keyframes_dir: Path
    manifest: Path
    annotated_video: Path
    target_tracks: Path
    hand_tracks: Path
    hand_keypoints: Path
    hand_target_contact: Path
    action_segments: Path
    clip_embeddings: Path
    narration_clip_retrieval: Path
    evidence_packs: Path
    thought_annotations: Path
    task_phases: Path
    subgoals: Path
    quality_score: Path
    acceptance_report: Path


def build_artifact_paths(session_dir: str | Path) -> ArtifactPaths:
    root = Path(session_dir).expanduser().resolve() / "offline"
    root.mkdir(parents=True, exist_ok=True)
    return ArtifactPaths(
        root=root,
        keyframes_dir=root / "keyframes_v3",
        manifest=root / "manifest_v3.json",
        annotated_video=root / "annotated_video_v3.mp4",
        target_tracks=root / "target_tracks_v3.jsonl",
        hand_tracks=root / "hand_tracks_v3.jsonl",
        hand_keypoints=root / "hand_keypoints_v3.jsonl",
        hand_target_contact=root / "hand_target_contact_v3.jsonl",
        action_segments=root / "action_segments_v3.jsonl",
        clip_embeddings=root / "clip_embeddings_v3.jsonl",
        narration_clip_retrieval=root / "narration_clip_retrieval_v3.jsonl",
        evidence_packs=root / "evidence_packs_v3.jsonl",
        thought_annotations=root / "thought_annotations_v3.jsonl",
        task_phases=root / "task_phases_v3.jsonl",
        subgoals=root / "subgoals_v3.jsonl",
        quality_score=root / "quality_score_v3.json",
        acceptance_report=root / "acceptance_report_v3.json",
    )
