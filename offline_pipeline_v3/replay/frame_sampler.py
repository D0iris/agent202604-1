"""Frame sampling utilities for offline_pipeline_v3."""

from __future__ import annotations


def compute_frame_stride(native_fps: float, sample_fps: float) -> int:
    if native_fps <= 0:
        native_fps = max(1.0, sample_fps)
    return max(1, int(round(native_fps / max(sample_fps, 0.1))))


def should_sample(frame_index: int, stride: int) -> bool:
    return stride <= 1 or frame_index % stride == 0
