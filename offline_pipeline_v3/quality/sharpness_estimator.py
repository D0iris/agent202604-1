"""Sharpness estimation for offline_pipeline_v3."""

from __future__ import annotations

import cv2


def estimate_sharpness(frame_bgr) -> float:
    return float(cv2.Laplacian(frame_bgr, cv2.CV_64F).var())
