"""Tracker wrapper that normalizes ByteTrack outputs into project-local track types."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
from ultralytics.trackers.byte_tracker import BYTETracker

from embodied_data_demo.core.logger import get_logger
from embodied_data_demo.tracking.track_types import TrackedObject
from embodied_data_demo.vision.segmenter import InstancePrediction


LOGGER = get_logger("embodied_data_demo.tracker")


@dataclass
class TrackerConfig:
    """Runtime tracker configuration."""

    enable_tracking: bool
    tracker_type: str
    track_conf_threshold: float
    track_low_threshold: float
    new_track_threshold: float
    track_buffer: int
    match_threshold: float
    fuse_score: bool
    tracker_frame_rate: int = 30
    relink_gap_frames: int = 5
    track_persistence: int = 30
    min_track_length: int = 2
    bbox_smoothing: float = 0.35


@dataclass
class _TrackRuntimeState:
    """Per-track runtime state for relinking, class stabilization, and bbox smoothing."""

    track_id: int
    last_seen_frame: int
    age_frames: int = 0
    missing_frames: int = 0
    smoothed_bbox_xyxy: list[float] | None = None
    class_history: deque[str] = field(default_factory=lambda: deque(maxlen=6))
    class_id_history: deque[int] = field(default_factory=lambda: deque(maxlen=6))


class _ByteTrackDetections:
    """Minimal detection container that matches the BYTETracker update contract."""

    def __init__(self, boxes_xyxy: np.ndarray, confidences: np.ndarray, class_ids: np.ndarray) -> None:
        self.xyxy = self._normalize_boxes(boxes_xyxy)
        self.conf = self._normalize_vector(confidences)
        self.cls = self._normalize_vector(class_ids)
        self.xywh = self._xyxy_to_xywh(self.xyxy)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, index) -> "_ByteTrackDetections":
        return _ByteTrackDetections(
            boxes_xyxy=self.xyxy[index],
            confidences=self.conf[index],
            class_ids=self.cls[index],
        )

    @staticmethod
    def _normalize_boxes(boxes_xyxy: np.ndarray) -> np.ndarray:
        boxes = np.asarray(boxes_xyxy, dtype=np.float32)
        if boxes.size == 0:
            return np.empty((0, 4), dtype=np.float32)
        if boxes.ndim == 1:
            boxes = boxes.reshape(1, -1)
        return boxes

    @staticmethod
    def _normalize_vector(values: np.ndarray) -> np.ndarray:
        vector = np.asarray(values, dtype=np.float32)
        if vector.size == 0:
            return np.empty((0,), dtype=np.float32)
        return vector.reshape(-1)

    @staticmethod
    def _xyxy_to_xywh(boxes_xyxy: np.ndarray) -> np.ndarray:
        if len(boxes_xyxy) == 0:
            return np.empty((0, 4), dtype=np.float32)

        boxes_xywh = boxes_xyxy.copy()
        boxes_xywh[:, 2] = boxes_xyxy[:, 2] - boxes_xyxy[:, 0]
        boxes_xywh[:, 3] = boxes_xyxy[:, 3] - boxes_xyxy[:, 1]
        boxes_xywh[:, 0] = boxes_xyxy[:, 0] + boxes_xywh[:, 2] / 2.0
        boxes_xywh[:, 1] = boxes_xyxy[:, 1] + boxes_xywh[:, 3] / 2.0
        return boxes_xywh


class MultiObjectTracker:
    """Project-local tracking facade built around Ultralytics BYTETracker."""

    def __init__(self, config: TrackerConfig) -> None:
        self.config = config
        self._tracker: BYTETracker | None = None
        self._track_states: dict[int, _TrackRuntimeState] = {}

        if not self.config.enable_tracking:
            LOGGER.info("tracking disabled")
            return

        tracker_type = self.config.tracker_type.lower()
        if tracker_type != "bytetrack":
            raise ValueError(f"Unsupported tracker_type '{self.config.tracker_type}'. Only 'bytetrack' is supported.")

        self._tracker = BYTETracker(
            args=SimpleNamespace(
                track_high_thresh=self.config.track_conf_threshold,
                track_low_thresh=self.config.track_low_threshold,
                new_track_thresh=self.config.new_track_threshold,
                track_buffer=self.config.track_buffer,
                match_thresh=self.config.match_threshold,
                fuse_score=self.config.fuse_score,
            ),
            frame_rate=self.config.tracker_frame_rate,
        )
        LOGGER.info("tracker initialized: %s", tracker_type)

    def update(
        self,
        detections: list[InstancePrediction],
        frame: np.ndarray,
        frame_id: int,
        timestamp_ms: float,
    ) -> list[TrackedObject]:
        """Update tracker state and return normalized tracked objects for the current frame."""

        if not self.config.enable_tracking or self._tracker is None:
            return self._build_unconfirmed_tracks(detections, frame_id, timestamp_ms)

        track_input = self._build_tracker_input(detections)
        try:
            tracked_array = self._tracker.update(track_input, img=frame)
        except Exception as exc:  # pragma: no cover - depends on tracker internals/runtime.
            LOGGER.exception("tracker update failed, falling back to unconfirmed detections: %s", exc)
            self.reset()
            return self._build_unconfirmed_tracks(detections, frame_id, timestamp_ms)

        return self._normalize_tracks(
            tracked_array=tracked_array,
            detections=detections,
            frame_id=frame_id,
            timestamp_ms=timestamp_ms,
        )

    def reset(self) -> None:
        """Reset tracker state so the next update starts a fresh identity session."""

        if self._tracker is not None:
            self._tracker.reset()
        self._track_states.clear()

    def _build_tracker_input(self, detections: list[InstancePrediction]) -> _ByteTrackDetections:
        boxes_xyxy = np.asarray([prediction.bbox_xyxy for prediction in detections], dtype=np.float32)
        confidences = np.asarray([prediction.confidence for prediction in detections], dtype=np.float32)
        class_ids = np.asarray([prediction.class_id for prediction in detections], dtype=np.float32)
        return _ByteTrackDetections(boxes_xyxy, confidences, class_ids)

    def _normalize_tracks(
        self,
        tracked_array: np.ndarray,
        detections: list[InstancePrediction],
        frame_id: int,
        timestamp_ms: float,
    ) -> list[TrackedObject]:
        tracked_objects: list[TrackedObject] = []
        matched_detection_indices: set[int] = set()
        visible_track_ids: set[int] = set()

        if tracked_array.size != 0:
            tracked_rows = np.atleast_2d(tracked_array)
            for row in tracked_rows:
                detection_index = int(round(float(row[7])))
                if detection_index < 0 or detection_index >= len(detections):
                    continue

                matched_detection_indices.add(detection_index)
                detection = detections[detection_index]
                track_id = int(round(float(row[4])))
                visible_track_ids.add(track_id)
                class_id, class_name, bbox_xyxy, is_mature = self._update_track_state(
                    track_id=track_id,
                    detection=detection,
                    bbox_xyxy=[float(row[0]), float(row[1]), float(row[2]), float(row[3])],
                    frame_id=frame_id,
                )
                tracked_objects.append(
                    TrackedObject(
                        track_id=track_id if is_mature else -1,
                        class_id=class_id,
                        class_name=class_name,
                        confidence=float(row[5]),
                        bbox_xyxy=bbox_xyxy,
                        mask=detection.mask,
                        is_confirmed=is_mature,
                        frame_id=frame_id,
                        timestamp_ms=timestamp_ms,
                    )
                )

        # Keep masks and detections visible even when a track has not become confirmed yet.
        for detection_index, detection in enumerate(detections):
            if detection_index in matched_detection_indices:
                continue

            relink_track_id = self._relink_track_id(detection)
            if relink_track_id is not None:
                visible_track_ids.add(relink_track_id)
                class_id, class_name, bbox_xyxy, is_mature = self._update_track_state(
                    track_id=relink_track_id,
                    detection=detection,
                    bbox_xyxy=[float(value) for value in detection.bbox_xyxy],
                    frame_id=frame_id,
                )
                tracked_objects.append(
                    TrackedObject(
                        track_id=relink_track_id if is_mature else -1,
                        class_id=class_id,
                        class_name=class_name,
                        confidence=detection.confidence,
                        bbox_xyxy=bbox_xyxy,
                        mask=detection.mask,
                        is_confirmed=is_mature,
                        frame_id=frame_id,
                        timestamp_ms=timestamp_ms,
                    )
                )
                continue

            tracked_objects.append(
                TrackedObject(
                    track_id=-1,
                    class_id=detection.class_id,
                    class_name=detection.class_name,
                    confidence=detection.confidence,
                    bbox_xyxy=[float(value) for value in detection.bbox_xyxy],
                    mask=detection.mask,
                    is_confirmed=False,
                    frame_id=frame_id,
                    timestamp_ms=timestamp_ms,
                )
            )

        self._age_missing_tracks(visible_track_ids)
        return tracked_objects

    def _update_track_state(
        self,
        *,
        track_id: int,
        detection: InstancePrediction,
        bbox_xyxy: list[float],
        frame_id: int,
    ) -> tuple[int, str, list[float], bool]:
        state = self._track_states.get(track_id)
        if state is None:
            state = _TrackRuntimeState(track_id=track_id, last_seen_frame=frame_id)
            self._track_states[track_id] = state

        state.last_seen_frame = frame_id
        state.age_frames += 1
        state.missing_frames = 0
        state.class_history.append(str(detection.class_name))
        state.class_id_history.append(int(detection.class_id))
        state.smoothed_bbox_xyxy = self._smooth_bbox(state.smoothed_bbox_xyxy, bbox_xyxy)

        stable_class_name = self._majority_value(state.class_history, fallback=str(detection.class_name))
        stable_class_id = int(self._majority_value(state.class_id_history, fallback=int(detection.class_id)))
        is_mature = state.age_frames >= max(1, self.config.min_track_length)
        return stable_class_id, stable_class_name, list(state.smoothed_bbox_xyxy), is_mature

    def _relink_track_id(self, detection: InstancePrediction) -> int | None:
        detection_bbox = [float(value) for value in detection.bbox_xyxy]
        best_track_id: int | None = None
        best_score = -1.0
        for track_id, state in self._track_states.items():
            if state.missing_frames <= 0 or state.missing_frames > self.config.relink_gap_frames:
                continue
            if state.smoothed_bbox_xyxy is None:
                continue
            stable_class_name = self._majority_value(state.class_history, fallback="")
            if not self._same_target_family(stable_class_name, str(detection.class_name)):
                continue
            iou = self._bbox_iou(state.smoothed_bbox_xyxy, detection_bbox)
            distance_px = self._center_distance(state.smoothed_bbox_xyxy, detection_bbox)
            if iou < 0.2 and distance_px > 90.0:
                continue
            score = iou - distance_px / 1000.0
            if score > best_score:
                best_score = score
                best_track_id = track_id
        if best_track_id is not None:
            LOGGER.info(
                "tracker relink applied: track_id=%s missing_frames=%s",
                best_track_id,
                self._track_states[best_track_id].missing_frames,
            )
        return best_track_id

    def _age_missing_tracks(self, visible_track_ids: set[int]) -> None:
        expired_track_ids: list[int] = []
        max_missing_frames = max(self.config.track_persistence, self.config.relink_gap_frames)
        for track_id, state in self._track_states.items():
            if track_id in visible_track_ids:
                continue
            state.missing_frames += 1
            if state.missing_frames > max_missing_frames:
                expired_track_ids.append(track_id)
        for track_id in expired_track_ids:
            self._track_states.pop(track_id, None)

    def _smooth_bbox(
        self,
        previous_bbox_xyxy: list[float] | None,
        current_bbox_xyxy: list[float],
    ) -> list[float]:
        if previous_bbox_xyxy is None:
            return list(current_bbox_xyxy)
        alpha = min(max(float(self.config.bbox_smoothing), 0.0), 0.95)
        return [
            float((1.0 - alpha) * previous + alpha * current)
            for previous, current in zip(previous_bbox_xyxy, current_bbox_xyxy)
        ]

    @staticmethod
    def _majority_value(history, fallback):
        if not history:
            return fallback
        return Counter(history).most_common(1)[0][0]

    @staticmethod
    def _same_target_family(lhs: str, rhs: str) -> bool:
        if lhs == rhs:
            return True
        family = {"cup", "bottle", "spoon"}
        return lhs in family and rhs in family

    @staticmethod
    def _bbox_iou(lhs_bbox_xyxy: list[float], rhs_bbox_xyxy: list[float]) -> float:
        left = max(lhs_bbox_xyxy[0], rhs_bbox_xyxy[0])
        top = max(lhs_bbox_xyxy[1], rhs_bbox_xyxy[1])
        right = min(lhs_bbox_xyxy[2], rhs_bbox_xyxy[2])
        bottom = min(lhs_bbox_xyxy[3], rhs_bbox_xyxy[3])
        intersection = max(0.0, right - left) * max(0.0, bottom - top)
        lhs_area = max(0.0, lhs_bbox_xyxy[2] - lhs_bbox_xyxy[0]) * max(0.0, lhs_bbox_xyxy[3] - lhs_bbox_xyxy[1])
        rhs_area = max(0.0, rhs_bbox_xyxy[2] - rhs_bbox_xyxy[0]) * max(0.0, rhs_bbox_xyxy[3] - rhs_bbox_xyxy[1])
        union = lhs_area + rhs_area - intersection
        if union <= 0.0:
            return 0.0
        return intersection / union

    @staticmethod
    def _center_distance(lhs_bbox_xyxy: list[float], rhs_bbox_xyxy: list[float]) -> float:
        lhs_center_x = (lhs_bbox_xyxy[0] + lhs_bbox_xyxy[2]) / 2.0
        lhs_center_y = (lhs_bbox_xyxy[1] + lhs_bbox_xyxy[3]) / 2.0
        rhs_center_x = (rhs_bbox_xyxy[0] + rhs_bbox_xyxy[2]) / 2.0
        rhs_center_y = (rhs_bbox_xyxy[1] + rhs_bbox_xyxy[3]) / 2.0
        return float(((lhs_center_x - rhs_center_x) ** 2 + (lhs_center_y - rhs_center_y) ** 2) ** 0.5)

    @staticmethod
    def _build_unconfirmed_tracks(
        detections: list[InstancePrediction],
        frame_id: int,
        timestamp_ms: float,
    ) -> list[TrackedObject]:
        return [
            TrackedObject(
                track_id=-1,
                class_id=detection.class_id,
                class_name=detection.class_name,
                confidence=detection.confidence,
                bbox_xyxy=[float(value) for value in detection.bbox_xyxy],
                mask=detection.mask,
                is_confirmed=False,
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
            )
            for detection in detections
        ]
