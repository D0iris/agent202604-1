"""SAM2 adapter placeholder for mask generation."""

from __future__ import annotations

import importlib.util
from typing import Any

import cv2
import numpy as np
from PIL import Image

from offline_pipeline_v3.config import SegmentationTrackingConfig


class SAM2Adapter:
    """Mask generation adapter with a transformers SAM2 backend and placeholder fallback."""

    def __init__(self, config: SegmentationTrackingConfig | None = None) -> None:
        self.config = config or SegmentationTrackingConfig()
        self.backend_name = "sam2_placeholder"
        self._processor = None
        self._model = None
        self._device = "cpu"
        self._source = ""
        if "transformers_sam2" in self.config.backend_priority and self.is_available():
            try:
                self._init_transformers_backend()
                self.backend_name = "transformers_sam2"
            except Exception:
                self.backend_name = "sam2_placeholder"

    def is_available(self) -> bool:
        return bool(importlib.util.find_spec("transformers")) or bool(importlib.util.find_spec("sam2"))

    def segment(self, *, bbox_xyxy: list[int], frame_shape: tuple[int, int], frame_bgr=None) -> dict[str, Any]:
        if self.backend_name == "transformers_sam2" and frame_bgr is not None:
            try:
                return self._segment_with_transformers(frame_bgr=frame_bgr, bbox_xyxy=bbox_xyxy)
            except Exception:
                pass
        height, width = frame_shape
        x1, y1, x2, y2 = bbox_xyxy
        return {
            "counts": f"rect:{x1},{y1},{x2},{y2}",
            "size": [int(height), int(width)],
            "area": max(0, x2 - x1) * max(0, y2 - y1),
            "backend": self.backend_name,
            "bbox_xyxy": [int(x1), int(y1), int(x2), int(y2)],
        }

    def _init_transformers_backend(self) -> None:
        import torch
        from transformers import AutoProcessor, Sam2Model

        source = self.config.local_model_dir or self.config.model_id or "facebook/sam2-hiera-tiny"
        self._source = source
        self._processor = AutoProcessor.from_pretrained(source)
        self._model = Sam2Model.from_pretrained(source)
        self._device = _resolve_device(self.config.device)
        self._model = self._model.to(self._device)
        self._model.eval()

    def _segment_with_transformers(self, *, frame_bgr, bbox_xyxy: list[int]) -> dict[str, Any]:
        import torch

        image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        input_boxes = [[[float(item) for item in bbox_xyxy]]]
        inputs = self._processor(images=image, input_boxes=input_boxes, return_tensors="pt").to(self._device)
        with torch.no_grad():
            outputs = self._model(**inputs, multimask_output=self.config.multimask_output)
        try:
            masks = self._processor.post_process_masks(
                outputs.pred_masks.cpu(),
                inputs["original_sizes"],
                inputs.get("reshaped_input_sizes"),
            )[0]
        except TypeError:
            masks = self._processor.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"])[0]
        mask = _select_mask_tensor(masks)
        mask_np = mask.detach().cpu().numpy().astype(np.uint8) if hasattr(mask, "detach") else np.asarray(mask, dtype=np.uint8)
        mask_np = (mask_np > 0).astype(np.uint8)
        area = int(mask_np.sum())
        if area <= 0:
            return self.segment(bbox_xyxy=bbox_xyxy, frame_shape=frame_bgr.shape[:2], frame_bgr=None)
        mask_bbox = _mask_bbox(mask_np)
        return {
            "counts": _encode_binary_mask(mask_np),
            "size": [int(mask_np.shape[0]), int(mask_np.shape[1])],
            "area": area,
            "backend": self.backend_name,
            "bbox_xyxy": mask_bbox,
            "model_source": self._source,
        }


def _select_mask_tensor(masks):
    if hasattr(masks, "shape") and len(masks.shape) >= 3:
        while hasattr(masks, "shape") and len(masks.shape) > 2:
            masks = masks[0]
        return masks
    return masks


def _mask_bbox(mask: np.ndarray) -> list[int]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return [0, 0, 0, 0]
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def _encode_binary_mask(mask: np.ndarray) -> str:
    flat = mask.flatten(order="F")
    counts: list[int] = []
    previous = 0
    run_length = 0
    for value in flat:
        value = int(value)
        if value == previous:
            run_length += 1
        else:
            counts.append(run_length)
            run_length = 1
            previous = value
    counts.append(run_length)
    return "rle:" + ",".join(str(item) for item in counts)


def _resolve_device(device_hint: str) -> str:
    import torch

    if device_hint and device_hint != "auto":
        return device_hint
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
