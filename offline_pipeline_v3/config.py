"""Configuration helpers for offline_pipeline_v3."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from shared.config import load_yaml_config


@dataclass(frozen=True)
class ReplayConfig:
    semantic_fps: float = 3.0
    action_fps: float = 12.0
    semantic_window_ms: float = 2400.0
    semantic_stride_ms: float = 1200.0
    save_keyframes: bool = True


@dataclass(frozen=True)
class TargetGroundingConfig:
    backend_priority: tuple[str, ...] = ("grounded_sam2", "grounding_dino", "yolo_fallback")
    conf_threshold: float = 0.25
    text_threshold: float = 0.25
    min_lock_confidence: float = 0.55
    temporal_window: int = 6
    external_backend: str = ""
    external_model_name: str = ""
    model_id: str = ""
    local_model_dir: str = ""
    device: str = "auto"
    max_background_objects: int = 8
    phrase_templates: tuple[str, ...] = ("{target}", "{target} object", "{target} in hand")


@dataclass(frozen=True)
class SegmentationTrackingConfig:
    backend_priority: tuple[str, ...] = ("grounded_sam2", "sam2")
    min_track_length: int = 3
    reconnect_gap: int = 4
    use_mask_propagation: bool = True
    model_id: str = ""
    local_model_dir: str = ""
    device: str = "auto"
    multimask_output: bool = False


@dataclass(frozen=True)
class HandContactConfig:
    near_threshold_px: float = 160.0
    touch_threshold_px: float = 80.0
    grasp_overlap_threshold: float = 0.08


@dataclass(frozen=True)
class MotionActionConfig:
    min_segment_ms: float = 300.0
    move_threshold_px: float = 18.0
    lift_threshold_px: float = 12.0
    acceleration_threshold_px: float = 8.0
    height_change_threshold_px: float = 10.0
    iou_drop_threshold: float = 0.35


@dataclass(frozen=True)
class RetrievalConfig:
    backend: str = "mock_internvideo"
    clip_window_ms: float = 2400.0
    clip_stride_ms: float = 1200.0
    top_k: int = 3
    api_base_url: str = ""
    api_key_env: str = ""
    model_name: str = ""


@dataclass(frozen=True)
class SemanticConfig:
    qwen_backend: str = "mock_qwen_vl"
    internvl_backend: str = "mock_internvl"
    enable_qwen_vl: bool = False
    enable_internvl: bool = False
    qwen_model: str = ""
    qwen_base_url: str = ""
    qwen_api_key_env: str = "QWEN_VL_API_KEY"
    qwen_timeout_sec: float = 30.0
    qwen_max_tokens: int = 300
    qwen_use_mock_on_failure: bool = True
    internvl_model: str = ""
    internvl_base_url: str = ""
    internvl_api_key_env: str = "INTERNVL_API_KEY"
    internvl_timeout_sec: float = 30.0
    internvl_max_tokens: int = 300
    internvl_use_mock_on_failure: bool = True


@dataclass(frozen=True)
class QualityConfig:
    sharpness_low_threshold: float = 80.0
    sharpness_recover_threshold: float = 120.0
    persistent_window_size: int = 12
    persistent_ratio_threshold: float = 0.65
    focus_shift_recover_frames: int = 2
    target_impact_ratio_threshold: float = 0.35
    review_focus_shift_ratio: float = 0.25
    reject_target_lock_ratio: float = 0.25


@dataclass(frozen=True)
class OfflinePipelineV3Config:
    task_id: str
    dataset_root: str = "dataset_v2"
    replay: ReplayConfig = field(default_factory=ReplayConfig)
    grounding: TargetGroundingConfig = field(default_factory=TargetGroundingConfig)
    segmentation: SegmentationTrackingConfig = field(default_factory=SegmentationTrackingConfig)
    hands_contact: HandContactConfig = field(default_factory=HandContactConfig)
    motion_actions: MotionActionConfig = field(default_factory=MotionActionConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    semantic: SemanticConfig = field(default_factory=SemanticConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    detector: dict[str, Any] = field(default_factory=dict)
    hand: dict[str, Any] = field(default_factory=dict)


def load_v3_config(config_path: str | Path) -> OfflinePipelineV3Config:
    payload = load_yaml_config(config_path)
    return OfflinePipelineV3Config(
        task_id=str(payload.get("task", {}).get("id", "pick_cup")),
        dataset_root=str(payload.get("storage", {}).get("dataset_root", "dataset_v2")),
        replay=ReplayConfig(**dict(payload.get("replay", {}) or {})),
        grounding=TargetGroundingConfig(**dict(payload.get("grounding", {}) or {})),
        segmentation=SegmentationTrackingConfig(**dict(payload.get("segmentation", {}) or {})),
        hands_contact=HandContactConfig(**dict(payload.get("hands_contact", {}) or {})),
        motion_actions=MotionActionConfig(**dict(payload.get("motion_actions", {}) or {})),
        retrieval=RetrievalConfig(**dict(payload.get("retrieval", {}) or {})),
        semantic=SemanticConfig(**dict(payload.get("semantic", {}) or {})),
        quality=QualityConfig(**dict(payload.get("quality", {}) or {})),
        detector=dict(payload.get("detector", {}) or {}),
        hand=dict(payload.get("hand", {}) or {}),
    )
