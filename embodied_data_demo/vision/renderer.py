"""Frame renderer for mask, bounding box, and runtime overlays."""

from __future__ import annotations

import cv2
import numpy as np

from embodied_data_demo.hand.hand_types import HandPose
from embodied_data_demo.tracking.track_types import TrackedObject
from embodied_data_demo.utils.metrics import MetricsSnapshot


class Renderer:
    """Draw normalized predictions and runtime stats on top of a frame."""

    def __init__(self, show_fps: bool = True, metrics_overlay: bool = True) -> None:
        self.show_fps = show_fps
        self.metrics_overlay = metrics_overlay

    def render(
        self,
        frame: np.ndarray,
        tracked_objects: list[TrackedObject],
        metrics: MetricsSnapshot,
        device: str,
        hand_poses: list[HandPose] | None = None,
    ) -> np.ndarray:
        """Render segmentation masks, boxes, labels, and metrics."""

        canvas = frame.copy()
        self._draw_masks(canvas, tracked_objects)
        self._draw_boxes_and_labels(canvas, tracked_objects)
        self._draw_hand_skeletons(canvas, hand_poses or [])
        if self.metrics_overlay:
            self._draw_metrics(canvas, metrics, device)
        return canvas

    def _draw_masks(self, canvas: np.ndarray, tracked_objects: list[TrackedObject]) -> None:
        for tracked_object in tracked_objects:
            mask = tracked_object.mask.astype(bool)
            if not np.any(mask):
                continue

            color = np.array(self._color_for_object(tracked_object), dtype=np.uint8)
            canvas[mask] = (canvas[mask] * 0.45 + color * 0.55).astype(np.uint8)

    def _draw_boxes_and_labels(self, canvas: np.ndarray, tracked_objects: list[TrackedObject]) -> None:
        for tracked_object in tracked_objects:
            x1, y1, x2, y2 = [int(round(value)) for value in tracked_object.bbox_xyxy]
            color = self._color_for_object(tracked_object)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

            track_label = str(tracked_object.track_id) if tracked_object.track_id >= 0 else "?"
            label = f"{tracked_object.class_name} #{track_label} {tracked_object.confidence:.2f}"
            (text_width, text_height), _ = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                2,
            )
            text_top = max(0, y1 - text_height - 10)
            cv2.rectangle(
                canvas,
                (x1, text_top),
                (x1 + text_width + 10, text_top + text_height + 10),
                color,
                -1,
            )
            cv2.putText(
                canvas,
                label,
                (x1 + 5, text_top + text_height + 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

    def _draw_metrics(
        self,
        canvas: np.ndarray,
        metrics: MetricsSnapshot,
        device: str,
    ) -> None:
        lines = [
            f"tracked: {metrics.tracked_count}",
            f"queue size: {metrics.queue_size}",
            f"dropped: {metrics.dropped_frames}",
            f"inference: {metrics.inference_latency_ms:.1f} ms",
            f"total latency: {metrics.total_latency_ms:.1f} ms",
            f"device: {device}",
        ]
        if self.show_fps:
            lines = [
                f"capture fps: {metrics.capture_fps:.1f}",
                f"inference fps: {metrics.inference_fps:.1f}",
                f"render fps: {metrics.render_fps:.1f}",
            ] + lines

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.58
        thickness = 2
        margin = 12
        line_gap = 8

        line_sizes = [cv2.getTextSize(line, font, font_scale, thickness)[0] for line in lines]
        box_width = max(width for width, _ in line_sizes) + 22
        box_height = sum(height for _, height in line_sizes) + line_gap * (len(lines) - 1) + 22

        x1 = canvas.shape[1] - box_width - margin
        y1 = margin
        x2 = canvas.shape[1] - margin
        y2 = y1 + box_height

        cv2.rectangle(canvas, (x1, y1), (x2, y2), (20, 20, 20), -1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (200, 200, 200), 1)

        text_y = y1 + 18
        for line, (_, text_height) in zip(lines, line_sizes):
            cv2.putText(
                canvas,
                line,
                (x1 + 10, text_y + text_height),
                font,
                font_scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA,
            )
            text_y += text_height + line_gap

    def _draw_hand_skeletons(self, canvas: np.ndarray, hand_poses: list[HandPose]) -> None:
        hand_edges = (
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16),
            (13, 17), (17, 18), (18, 19), (19, 20),
            (0, 17),
        )
        for hand in hand_poses:
            color = (80, 220, 80) if hand.hand_id == "left" else (80, 160, 255)
            for start_index, end_index in hand_edges:
                if start_index >= len(hand.keypoints_xy) or end_index >= len(hand.keypoints_xy):
                    continue
                start = hand.keypoints_xy[start_index]
                end = hand.keypoints_xy[end_index]
                cv2.line(
                    canvas,
                    (int(round(start[0])), int(round(start[1]))),
                    (int(round(end[0])), int(round(end[1]))),
                    color,
                    2,
                    cv2.LINE_AA,
                )
            for point in hand.keypoints_xy:
                cv2.circle(
                    canvas,
                    (int(round(point[0])), int(round(point[1]))),
                    3,
                    color,
                    -1,
                    cv2.LINE_AA,
                )
            x1, y1, x2, y2 = [int(round(value)) for value in hand.bbox_xyxy]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)
            label = f"hand:{hand.hand_id} {hand.detection_score:.2f}"
            cv2.putText(
                canvas,
                label,
                (x1, max(0, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
                cv2.LINE_AA,
            )

    @staticmethod
    def _color_for_class(class_id: int) -> tuple[int, int, int]:
        """Generate a stable per-class BGR color."""

        base = (37 * (class_id + 1)) % 255
        return (
            int((base * 3) % 255),
            int((base * 7) % 255),
            int((base * 11) % 255),
        )

    def _color_for_object(self, tracked_object: TrackedObject) -> tuple[int, int, int]:
        color_key = tracked_object.track_id if tracked_object.track_id >= 0 else tracked_object.class_id
        return self._color_for_class(color_key)
