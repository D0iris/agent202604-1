"""Realtime blur detector using Laplacian variance."""

from __future__ import annotations

import cv2
import numpy as np


def detect_blur(frame_bgr: np.ndarray) -> tuple[float, str]:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if blur_score > 120.0:
        return blur_score, "sharp"
    if blur_score > 80.0:
        return blur_score, "acceptable"
    return blur_score, "blurry"
