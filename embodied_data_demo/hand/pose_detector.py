"""Optional MediaPipe-based hand pose detector."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import numpy as np

from embodied_data_demo.core.logger import get_logger
from embodied_data_demo.hand.hand_types import HandPose


LOGGER = get_logger("embodied_data_demo.hand.pose_detector")


@dataclass
class HandPoseConfig:
    """Configuration for the hand pose detector."""

    enable_hand_pose: bool
    max_num_hands: int = 2
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    handedness_stability_threshold: float = 0.65


class HandPoseDetector:
    """Run MediaPipe Hands and return normalized hand pose detections."""

    _TASK_MODEL_URLS = (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    )

    def __init__(self, config: HandPoseConfig) -> None:
        self.config = config
        self._hands = None
        self._mp_drawing = None
        self._mode = "disabled"
        self._last_seen_by_hand_id: dict[str, list[float]] = {}

        if not self.config.enable_hand_pose:
            return

        try:
            import mediapipe as mediapipe
        except ImportError as exc:
            raise RuntimeError(
                "hand pose detection requires `mediapipe`. Install it in the active virtual environment first."
            ) from exc

        self._mp = mediapipe
        if hasattr(mediapipe, "solutions"):
            self._mode = "solutions"
            self._mp_drawing = mediapipe.solutions.drawing_utils
            self._hands = mediapipe.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=self.config.max_num_hands,
                min_detection_confidence=self.config.min_detection_confidence,
                min_tracking_confidence=self.config.min_tracking_confidence,
            )
        else:
            self._mode = "tasks"
            from mediapipe.tasks.python import vision
            from mediapipe.tasks.python.core.base_options import BaseOptions

            model_path = self._ensure_task_model()
            options = vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=self.config.max_num_hands,
                min_hand_detection_confidence=self.config.min_detection_confidence,
                min_hand_presence_confidence=self.config.min_detection_confidence,
                min_tracking_confidence=self.config.min_tracking_confidence,
            )
            self._hands = vision.HandLandmarker.create_from_options(options)
        LOGGER.info("hand pose detector initialized")

    def detect(
        self,
        *,
        frame_bgr: np.ndarray,
        frame_id: int,
        timestamp_ms: float,
    ) -> list[HandPose]:
        """Return normalized hand pose results for one frame."""

        if not self.config.enable_hand_pose or self._hands is None:
            return []

        if self._mode == "solutions":
            return self._detect_with_solutions(frame_bgr, frame_id, timestamp_ms)
        return self._detect_with_tasks(frame_bgr, frame_id, timestamp_ms)

    def close(self) -> None:
        if self._hands is not None:
            self._hands.close()
            self._hands = None

    def _detect_with_solutions(
        self,
        frame_bgr: np.ndarray,
        frame_id: int,
        timestamp_ms: float,
    ) -> list[HandPose]:
        image_rgb = frame_bgr[:, :, ::-1]
        results = self._hands.process(image_rgb)
        if not results.multi_hand_landmarks or not results.multi_handedness:
            return []

        image_height, image_width = frame_bgr.shape[:2]
        hand_poses: list[HandPose] = []
        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            classification = handedness.classification[0]
            hand_id = self._stabilize_handedness(
                raw_label=str(classification.label).lower(),
                score=float(classification.score),
                bbox_xyxy=self._bbox_from_landmarks(hand_landmarks, image_width, image_height),
            )
            keypoints_xy = [
                [
                    float(min(max(landmark.x * image_width, 0.0), image_width - 1)),
                    float(min(max(landmark.y * image_height, 0.0), image_height - 1)),
                ]
                for landmark in hand_landmarks.landmark
            ]
            hand_poses.append(
                self._build_hand_pose(
                    hand_id=hand_id,
                    keypoints_xy=keypoints_xy,
                    handedness_score=float(classification.score),
                    detection_score=float(classification.score),
                    frame_id=frame_id,
                    timestamp_ms=timestamp_ms,
                )
            )
        return hand_poses

    def _detect_with_tasks(
        self,
        frame_bgr: np.ndarray,
        frame_id: int,
        timestamp_ms: float,
    ) -> list[HandPose]:
        image_rgb = frame_bgr[:, :, ::-1].copy()
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=image_rgb)
        result = self._hands.detect_for_video(mp_image, int(round(timestamp_ms)))
        if not result.hand_landmarks or not result.handedness:
            return []

        image_height, image_width = frame_bgr.shape[:2]
        hand_poses: list[HandPose] = []
        for hand_landmarks, handedness in zip(result.hand_landmarks, result.handedness):
            category = handedness[0]
            keypoints_xy = [
                [
                    float(min(max(landmark.x * image_width, 0.0), image_width - 1)),
                    float(min(max(landmark.y * image_height, 0.0), image_height - 1)),
                ]
                for landmark in hand_landmarks
            ]
            bbox_xyxy = self._bbox_from_xy(keypoints_xy)
            hand_id = self._stabilize_handedness(
                raw_label=str(category.category_name).lower(),
                score=float(category.score),
                bbox_xyxy=bbox_xyxy,
            )
            hand_poses.append(
                self._build_hand_pose(
                    hand_id=hand_id,
                    keypoints_xy=keypoints_xy,
                    handedness_score=float(category.score),
                    detection_score=float(category.score),
                    frame_id=frame_id,
                    timestamp_ms=timestamp_ms,
                )
            )
        return hand_poses

    def _build_hand_pose(
        self,
        *,
        hand_id: str,
        keypoints_xy: list[list[float]],
        handedness_score: float,
        detection_score: float,
        frame_id: int,
        timestamp_ms: float,
    ) -> HandPose:
        bbox_xyxy = self._bbox_from_xy(keypoints_xy)
        self._last_seen_by_hand_id[hand_id] = bbox_xyxy
        return HandPose(
            hand_id=hand_id,
            bbox_xyxy=bbox_xyxy,
            keypoints_xy=keypoints_xy,
            handedness_score=handedness_score,
            detection_score=detection_score,
            frame_id=frame_id,
            timestamp_ms=timestamp_ms,
            metadata={"num_keypoints": len(keypoints_xy), "backend": self._mode},
        )

    def _stabilize_handedness(
        self,
        *,
        raw_label: str,
        score: float,
        bbox_xyxy: list[float],
    ) -> str:
        normalized = "left" if raw_label.startswith("left") else "right"
        if score >= self.config.handedness_stability_threshold:
            return normalized

        best_hand_id = normalized
        best_distance = float("inf")
        for hand_id, previous_bbox_xyxy in self._last_seen_by_hand_id.items():
            distance = self._center_distance(previous_bbox_xyxy, bbox_xyxy)
            if distance < best_distance:
                best_distance = distance
                best_hand_id = hand_id
        return best_hand_id

    @staticmethod
    def _bbox_from_landmarks(hand_landmarks, image_width: int, image_height: int) -> list[float]:
        keypoints_xy = [
            [
                float(min(max(landmark.x * image_width, 0.0), image_width - 1)),
                float(min(max(landmark.y * image_height, 0.0), image_height - 1)),
            ]
            for landmark in hand_landmarks.landmark
        ]
        return HandPoseDetector._bbox_from_xy(keypoints_xy)

    @staticmethod
    def _bbox_from_xy(keypoints_xy: list[list[float]]) -> list[float]:
        x_values = [point[0] for point in keypoints_xy]
        y_values = [point[1] for point in keypoints_xy]
        return [
            float(min(x_values)),
            float(min(y_values)),
            float(max(x_values)),
            float(max(y_values)),
        ]

    @staticmethod
    def _center_distance(lhs_bbox_xyxy: list[float], rhs_bbox_xyxy: list[float]) -> float:
        lhs_center_x = (lhs_bbox_xyxy[0] + lhs_bbox_xyxy[2]) / 2.0
        lhs_center_y = (lhs_bbox_xyxy[1] + lhs_bbox_xyxy[3]) / 2.0
        rhs_center_x = (rhs_bbox_xyxy[0] + rhs_bbox_xyxy[2]) / 2.0
        rhs_center_y = (rhs_bbox_xyxy[1] + rhs_bbox_xyxy[3]) / 2.0
        return float(((lhs_center_x - rhs_center_x) ** 2 + (lhs_center_y - rhs_center_y) ** 2) ** 0.5)

    def _ensure_task_model(self) -> Path:
        model_dir = Path(__file__).resolve().parents[2] / "models" / "mediapipe"
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / "hand_landmarker.task"
        if model_path.exists():
            return model_path

        last_error: Exception | None = None
        for url in self._TASK_MODEL_URLS:
            try:
                LOGGER.info("downloading mediapipe hand model: %s", url)
                with urlopen(url, timeout=30) as response:
                    model_path.write_bytes(response.read())
                return model_path
            except Exception as exc:  # pragma: no cover - depends on network/runtime.
                last_error = exc
        raise RuntimeError(
            "Failed to download MediaPipe hand landmarker model automatically."
        ) from last_error
