"""Video reading helpers for offline_pipeline_v3."""

from __future__ import annotations

from pathlib import Path

import cv2


def open_video_reader(video_path: str | Path) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(str(Path(video_path).expanduser().resolve()))
    if not capture.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    return capture
