"""Hand keypoint adapter for offline_pipeline_v3."""

from __future__ import annotations

from typing import Any

from shared.vision import HandDetectorSettings, HandPresenceDetector


class HandKeypointAdapter:
    """Thin wrapper over the existing hand detector for offline use."""

    def __init__(self, hand_config: dict[str, Any]) -> None:
        self.detector = HandPresenceDetector(
            HandDetectorSettings(
                enabled=bool(hand_config.get("enabled", True)),
                max_num_hands=int(hand_config.get("max_num_hands", 2)),
                min_detection_confidence=float(hand_config.get("min_detection_confidence", 0.5)),
                min_tracking_confidence=float(hand_config.get("min_tracking_confidence", 0.5)),
            )
        )

    def detect(self, frame_bgr):
        return self.detector.detect(frame_bgr)

    def close(self) -> None:
        self.detector.close()
