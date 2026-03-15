"""Target grounding adapter with open-vocabulary-first API and fallback backends."""

from __future__ import annotations

import importlib.util
from time import perf_counter
from typing import Any

import cv2
from PIL import Image

from offline_pipeline_v3.config import TargetGroundingConfig
from offline_pipeline_v3.target_grounding.target_candidate_scorer import score_target_candidate
from offline_pipeline_v3.target_grounding.task_target_config import TaskTargetSpec, canonicalize_label
from shared.schemas import DetectedObject, HandPose
from shared.vision import DetectorSettings, YoloDetector


class GroundingAdapter:
    """Open-vocabulary-style grounding facade with YOLO fallback for P0."""

    def __init__(self, *, config: TargetGroundingConfig, detector_config: dict[str, Any]) -> None:
        self.config = config
        self.detector_settings = DetectorSettings(
            enabled=bool(detector_config.get("enabled", True)),
            model_name=str(detector_config.get("model_name", "yolo11s-seg.pt")),
            device=str(detector_config.get("device", "cpu")),
            conf_threshold=float(detector_config.get("conf_threshold", config.conf_threshold)),
            iou_threshold=float(detector_config.get("iou_threshold", 0.45)),
        )
        self.detector: YoloDetector | None = None
        self._transformers_processor = None
        self._transformers_model = None
        self._transformers_device = "cpu"
        self._transformers_source = ""
        self.backend_name = "yolo_fallback"
        self._available_backends = self.available_backends()
        for backend in self.config.backend_priority:
            if backend in self._available_backends:
                self.backend_name = backend
                break
        if self.backend_name == "transformers_grounding_dino":
            try:
                self._init_transformers_backend()
            except Exception:
                self.backend_name = "yolo_fallback"
        if self.backend_name == "yolo_fallback":
            self.detector = YoloDetector(self.detector_settings)

    def available_backends(self) -> set[str]:
        backends = {"yolo_fallback"}
        if importlib.util.find_spec("transformers") is not None:
            backends.add("transformers_grounding_dino")
        if importlib.util.find_spec("groundingdino") is not None:
            backends.add("grounding_dino")
        if importlib.util.find_spec("sam2") is not None and importlib.util.find_spec("groundingdino") is not None:
            backends.add("grounded_sam2")
        return backends

    def detect(
        self,
        *,
        frame_bgr,
        frame_idx: int,
        timestamp_ms: float,
        task_spec: TaskTargetSpec,
        previous_center: tuple[float, float] | None,
        hand_poses: list[HandPose],
    ) -> dict[str, Any]:
        if self.backend_name == "transformers_grounding_dino":
            return self._detect_with_transformers(
                frame_bgr=frame_bgr,
                frame_idx=frame_idx,
                timestamp_ms=timestamp_ms,
                task_spec=task_spec,
                previous_center=previous_center,
                hand_poses=hand_poses,
            )
        return self._detect_with_yolo(
            frame_bgr=frame_bgr,
            frame_idx=frame_idx,
            timestamp_ms=timestamp_ms,
            task_spec=task_spec,
            previous_center=previous_center,
            hand_poses=hand_poses,
        )

    def _detect_with_yolo(
        self,
        *,
        frame_bgr,
        frame_idx: int,
        timestamp_ms: float,
        task_spec: TaskTargetSpec,
        previous_center: tuple[float, float] | None,
        hand_poses: list[HandPose],
    ) -> dict[str, Any]:
        if self.detector is None:
            self.detector = YoloDetector(self.detector_settings)
        objects, latency_ms = self.detector.detect(frame_bgr)
        hand_centers = [_bbox_center(hand.bbox_xyxy) for hand in hand_poses]
        raw_records = [_object_to_record(item) for item in objects]
        target_candidates: list[dict[str, Any]] = []
        background_candidates: list[dict[str, Any]] = []
        best_target = None
        best_score = 0.0
        for item in raw_records:
            scores = score_target_candidate(
                candidate=item,
                task_spec=task_spec,
                previous_center=previous_center,
                hand_centers=hand_centers,
                frame_shape=frame_bgr.shape[:2],
            )
            payload = {**item, "score_breakdown": scores}
            normalized = canonicalize_label(item["class_name"])
            if normalized in task_spec.allowed_alias_set:
                target_candidates.append(payload)
                if scores["total_score"] > best_score:
                    best_score = scores["total_score"]
                    best_target = payload
            elif normalized in task_spec.background_object_set:
                background_candidates.append(payload)
        return {
            "frame_idx": frame_idx,
            "timestamp_ms": round(timestamp_ms, 3),
            "target_candidates": target_candidates,
            "background_candidates": background_candidates,
            "best_target_candidate": best_target,
            "target_lock_confidence": round(best_score, 4),
            "backend": self.backend_name,
            "detector_latency_ms": round(latency_ms, 3),
            "backend_candidates": sorted(self._available_backends),
            "prompt_phrases": [template.format(target=task_spec.target_object) for template in self.config.phrase_templates],
        }

    def _detect_with_transformers(
        self,
        *,
        frame_bgr,
        frame_idx: int,
        timestamp_ms: float,
        task_spec: TaskTargetSpec,
        previous_center: tuple[float, float] | None,
        hand_poses: list[HandPose],
    ) -> dict[str, Any]:
        import torch

        if self._transformers_processor is None or self._transformers_model is None:
            self._init_transformers_backend()
        image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        prompt_labels = list(dict.fromkeys([item for item in task_spec.allowed_aliases if item] + [item for item in task_spec.background_objects if item][: self.config.max_background_objects]))
        prompt = ". ".join(prompt_labels).strip()
        if prompt and not prompt.endswith("."):
            prompt = f"{prompt}."
        start = perf_counter()
        inputs = self._transformers_processor(images=image, text=prompt, return_tensors="pt")
        inputs = inputs.to(self._transformers_device)
        with torch.no_grad():
            outputs = self._transformers_model(**inputs)
        try:
            results = self._transformers_processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=self.config.conf_threshold,
                text_threshold=self.config.text_threshold,
                target_sizes=[image.size[::-1]],
            )[0]
        except TypeError:
            results = self._transformers_processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                box_threshold=self.config.conf_threshold,
                text_threshold=self.config.text_threshold,
                target_sizes=[image.size[::-1]],
            )[0]
        latency_ms = (perf_counter() - start) * 1000.0
        labels = list(results.get("text_labels") or results.get("labels") or [])
        scores = results.get("scores")
        boxes = results.get("boxes")
        if hasattr(scores, "tolist"):
            scores = scores.tolist()
        if hasattr(boxes, "tolist"):
            boxes = boxes.tolist()
        raw_records: list[dict[str, Any]] = []
        for label, score, box in zip(labels, scores or [], boxes or []):
            x1, y1, x2, y2 = [int(round(float(item))) for item in box]
            raw_records.append(
                {
                    "class_name": str(label),
                    "confidence": float(score),
                    "bbox_xyxy": [x1, y1, x2, y2],
                    "metadata": {
                        "raw_text_label": str(label),
                        "model_source": self._transformers_source,
                        "backend": "transformers_grounding_dino",
                    },
                }
            )
        hand_centers = [_bbox_center(hand.bbox_xyxy) for hand in hand_poses]
        target_candidates: list[dict[str, Any]] = []
        background_candidates: list[dict[str, Any]] = []
        best_target = None
        best_score = 0.0
        for item in raw_records:
            scores = score_target_candidate(
                candidate=item,
                task_spec=task_spec,
                previous_center=previous_center,
                hand_centers=hand_centers,
                frame_shape=frame_bgr.shape[:2],
            )
            payload = {**item, "score_breakdown": scores}
            normalized = canonicalize_label(item["class_name"])
            if normalized in task_spec.allowed_alias_set:
                target_candidates.append(payload)
                if scores["total_score"] > best_score:
                    best_score = scores["total_score"]
                    best_target = payload
            elif normalized in task_spec.background_object_set:
                background_candidates.append(payload)
        return {
            "frame_idx": frame_idx,
            "timestamp_ms": round(timestamp_ms, 3),
            "target_candidates": target_candidates,
            "background_candidates": background_candidates,
            "best_target_candidate": best_target,
            "target_lock_confidence": round(best_score, 4),
            "backend": self.backend_name,
            "detector_latency_ms": round(latency_ms, 3),
            "backend_candidates": sorted(self._available_backends),
            "prompt_phrases": [template.format(target=task_spec.target_object) for template in self.config.phrase_templates],
        }

    def _init_transformers_backend(self) -> None:
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        source = self.config.local_model_dir or self.config.model_id or "IDEA-Research/grounding-dino-tiny"
        self._transformers_source = source
        self._transformers_processor = AutoProcessor.from_pretrained(source)
        self._transformers_model = AutoModelForZeroShotObjectDetection.from_pretrained(source)
        self._transformers_device = _resolve_device(self.config.device)
        self._transformers_model = self._transformers_model.to(self._transformers_device)
        self._transformers_model.eval()


def _object_to_record(item: DetectedObject) -> dict[str, Any]:
    return {
        "class_name": item.class_name,
        "confidence": float(item.confidence),
        "bbox_xyxy": list(item.bbox_xyxy),
        "metadata": dict(item.metadata),
    }


def _bbox_center(bbox_xyxy: tuple[int, int, int, int]) -> tuple[float, float]:
    return ((bbox_xyxy[0] + bbox_xyxy[2]) / 2.0, (bbox_xyxy[1] + bbox_xyxy[3]) / 2.0)


def _resolve_device(device_hint: str) -> str:
    import torch

    if device_hint and device_hint != "auto":
        return device_hint
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
