"""Shared light detector wrappers for runtime_v2."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from shared.logging import get_logger
from shared.schemas import DetectedObject, HandPose


LOGGER = get_logger("shared.vision")


@dataclass
class DetectorSettings:
    """Settings for YOLO detection."""

    enabled: bool
    model_name: str
    device: str
    conf_threshold: float
    iou_threshold: float


class YoloDetector:
    """Thin YOLO wrapper that returns normalized object detections."""

    def __init__(self, settings: DetectorSettings) -> None:
        self.settings = settings
        self._model = None
        if not settings.enabled:
            return
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("ultralytics is required when detector is enabled") from exc

        self._model = YOLO(settings.model_name)
        self._model.to(settings.device)
        LOGGER.info("loaded detector model: %s", settings.model_name)

    def detect(self, frame_bgr: np.ndarray) -> tuple[list[DetectedObject], float]:
        if not self.settings.enabled or self._model is None:
            return [], 0.0

        start = perf_counter()
        results = self._model.predict(
            source=frame_bgr,
            conf=self.settings.conf_threshold,
            iou=self.settings.iou_threshold,
            device=self.settings.device,
            verbose=False,
        )
        latency_ms = (perf_counter() - start) * 1000.0
        if not results:
            return [], latency_ms

        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return [], latency_ms

        boxes = result.boxes.xyxy.detach().cpu().numpy()
        scores = result.boxes.conf.detach().cpu().numpy()
        class_ids = result.boxes.cls.detach().cpu().numpy().astype(int)
        names = result.names
        objects: list[DetectedObject] = []
        for bbox, score, class_id in zip(boxes, scores, class_ids):
            x1, y1, x2, y2 = [int(round(value)) for value in bbox.tolist()]
            objects.append(
                DetectedObject(
                    class_name=str(names.get(int(class_id), class_id)),
                    confidence=float(score),
                    bbox_xyxy=(x1, y1, x2, y2),
                )
            )
        return objects, latency_ms


@dataclass
class HandDetectorSettings:
    """Settings for optional hand visibility detection."""

    enabled: bool
    max_num_hands: int = 2
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5


class HandPresenceDetector:
    """Use MediaPipe when available, otherwise fall back to a skin-mask heuristic."""

    def __init__(self, settings: HandDetectorSettings) -> None:
        self.settings = settings
        self._hands = None
        self._mode = "disabled"

        if not settings.enabled:
            return

        try:
            import mediapipe as mediapipe

            self._mp = mediapipe
            self._hands = mediapipe.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=settings.max_num_hands,
                min_detection_confidence=settings.min_detection_confidence,
                min_tracking_confidence=settings.min_tracking_confidence,
            )
            self._mode = "mediapipe"
        except Exception:
            self._mode = "heuristic"
            LOGGER.warning("mediapipe unavailable; using heuristic hand visibility fallback")

    def detect(self, frame_bgr: np.ndarray) -> list[HandPose]:
        if not self.settings.enabled:
            return []
        if self._mode == "mediapipe" and self._hands is not None:
            return self._detect_mediapipe(frame_bgr)
        return self._detect_heuristic(frame_bgr)

    def close(self) -> None:
        if self._hands is not None:
            self._hands.close()
            self._hands = None

    def _detect_mediapipe(self, frame_bgr: np.ndarray) -> list[HandPose]:
        results = self._hands.process(frame_bgr[:, :, ::-1])
        if not results.multi_hand_landmarks or not results.multi_handedness:
            return []

        height, width = frame_bgr.shape[:2]
        hands: list[HandPose] = []
        for index, (landmarks, handedness) in enumerate(zip(results.multi_hand_landmarks, results.multi_handedness)):
            xs = [int(round(point.x * width)) for point in landmarks.landmark]
            ys = [int(round(point.y * height)) for point in landmarks.landmark]
            x1 = max(0, min(xs))
            y1 = max(0, min(ys))
            x2 = min(width - 1, max(xs))
            y2 = min(height - 1, max(ys))
            label = str(handedness.classification[0].label).lower()
            hands.append(
                HandPose(
                    hand_id=f"{label}_{index}",
                    bbox_xyxy=(x1, y1, x2, y2),
                    confidence=float(handedness.classification[0].score),
                    keypoints_xy=[[float(x), float(y)] for x, y in zip(xs, ys)],
                    metadata={"source": "mediapipe"},
                )
            )
        return hands

    def _detect_heuristic(self, frame_bgr: np.ndarray) -> list[HandPose]:
        frame_area = float(frame_bgr.shape[0] * frame_bgr.shape[1])
        if frame_area <= 0:
            return []

        ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
        mask = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        _, mask = cv2.threshold(mask, 100, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hands: list[HandPose] = []
        for index, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            if area < frame_area * 0.01:
                continue
            x, y, width, height = cv2.boundingRect(contour)
            hands.append(
                HandPose(
                    hand_id=f"heuristic_{index}",
                    bbox_xyxy=(x, y, x + width, y + height),
                    confidence=min(0.99, area / frame_area),
                    metadata={"source": "heuristic", "mask_area": area},
                )
            )
        hands.sort(key=lambda item: item.confidence, reverse=True)
        return hands[: self.settings.max_num_hands]

