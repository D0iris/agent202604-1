"""Thin visual perception adapter."""

from __future__ import annotations

import cv2

from shared.schemas import DetectedObject, FramePacket, PerceptionSnapshot
from shared.vision import HandPresenceDetector, YoloDetector


class DetectorAdapter:
    """Combine shared detector wrappers into one coarse perception snapshot."""

    def __init__(self, detector: YoloDetector, hand_detector: HandPresenceDetector) -> None:
        self.detector = detector
        self.hand_detector = hand_detector

    def analyze(self, frame_packet: FramePacket) -> PerceptionSnapshot:
        objects, latency_ms = self.detector.detect(frame_packet.frame_bgr)
        hand_poses = self.hand_detector.detect(frame_packet.frame_bgr)
        blur_score = float(cv2.Laplacian(frame_packet.frame_bgr, cv2.CV_64F).var())
        return PerceptionSnapshot(
            timestamp_ms=frame_packet.timestamp_ms,
            pts=frame_packet.pts,
            frame_id=frame_packet.frame_id,
            objects=objects,
            utterances=[],
            hand_poses=hand_poses,
            hand_visible=bool(hand_poses),
            blur_score=blur_score,
            manipulated_object=None,
            action_state="observing" if objects else "idle",
            metadata={
                "detector_latency_ms": round(latency_ms, 3),
                "scene_object_count": len(objects),
                "frame_shape": list(frame_packet.frame_bgr.shape[:2]),
            },
        )
