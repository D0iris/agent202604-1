"""Ultralytics YOLO11 instance segmentation wrapper with normalized outputs."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np
from ultralytics import YOLO

from embodied_data_demo.core.logger import get_logger


LOGGER = get_logger("embodied_data_demo.segmenter")


@dataclass
class InstancePrediction:
    """Normalized single-instance prediction."""

    class_name: str
    class_id: int
    confidence: float
    bbox_xyxy: tuple[int, int, int, int]
    mask: np.ndarray


@dataclass
class SegmentationResult:
    """Normalized frame-level prediction output."""

    predictions: list[InstancePrediction]
    inference_time_ms: float


class YoloSegmenter:
    """Load YOLO segmentation model and expose normalized per-frame inference."""

    def __init__(
        self,
        model_name: str,
        device: str,
        conf_threshold: float,
        iou_threshold: float,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

        try:
            self.model = YOLO(model_name)
            self.model.to(device)
        except Exception as exc:  # pragma: no cover - depends on local runtime.
            raise RuntimeError(f"Failed to load model '{model_name}': {exc}") from exc

        LOGGER.info("model loaded: %s", model_name)

    def predict(self, frame_bgr: np.ndarray) -> SegmentationResult:
        """Run segmentation on a single BGR frame and normalize the output schema."""

        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Input frame for segmentation is empty.")

        start_time = perf_counter()
        results = self.model.predict(
            source=frame_bgr,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False,
        )
        inference_time_ms = (perf_counter() - start_time) * 1000.0

        if not results:
            return SegmentationResult(predictions=[], inference_time_ms=inference_time_ms)

        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return SegmentationResult(predictions=[], inference_time_ms=inference_time_ms)

        boxes_xyxy = result.boxes.xyxy.detach().cpu().numpy()
        confidences = result.boxes.conf.detach().cpu().numpy()
        class_ids = result.boxes.cls.detach().cpu().numpy().astype(int)
        mask_data = None
        if result.masks is not None and result.masks.data is not None:
            mask_data = result.masks.data.detach().cpu().numpy()

        frame_height, frame_width = frame_bgr.shape[:2]
        names = result.names
        predictions: list[InstancePrediction] = []

        for index, (bbox, confidence, class_id) in enumerate(
            zip(boxes_xyxy, confidences, class_ids)
        ):
            x1, y1, x2, y2 = [int(round(value)) for value in bbox.tolist()]
            class_name = names.get(class_id, str(class_id))
            mask = self._build_mask(mask_data, index, frame_width, frame_height)

            predictions.append(
                InstancePrediction(
                    class_name=class_name,
                    class_id=int(class_id),
                    confidence=float(confidence),
                    bbox_xyxy=(x1, y1, x2, y2),
                    mask=mask,
                )
            )

        return SegmentationResult(
            predictions=predictions,
            inference_time_ms=inference_time_ms,
        )

    @staticmethod
    def _build_mask(
        mask_data: np.ndarray | None,
        index: int,
        frame_width: int,
        frame_height: int,
    ) -> np.ndarray:
        """Resize model mask back to frame resolution and binarize it."""

        if mask_data is None or index >= len(mask_data):
            return np.zeros((frame_height, frame_width), dtype=np.uint8)

        mask = mask_data[index]
        if mask.shape != (frame_height, frame_width):
            mask = cv2.resize(mask, (frame_width, frame_height), interpolation=cv2.INTER_NEAREST)

        return (mask > 0.5).astype(np.uint8)
