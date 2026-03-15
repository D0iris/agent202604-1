"""Bounded queues and enqueue policies for runtime_v2."""

from __future__ import annotations

import queue
from dataclasses import dataclass
from typing import Any


@dataclass
class RuntimeQueues:
    """All queues used by runtime_v2."""

    video_recorder_queue: queue.Queue
    audio_recorder_queue: queue.Queue
    detector_frame_queue: queue.Queue
    hand_frame_queue: queue.Queue
    quality_frame_queue: queue.Queue
    preview_frame_queue: queue.Queue
    asr_audio_queue: queue.Queue
    quality_audio_queue: queue.Queue
    detector_result_queue: queue.Queue
    hand_result_queue: queue.Queue
    asr_result_queue: queue.Queue
    quality_state_queue: queue.Queue
    rail_assessment_queue: queue.Queue
    event_queue: queue.Queue
    feedback_queue: queue.Queue
    llm_request_queue: queue.Queue
    preview_queue: queue.Queue
    preview_feedback_queue: queue.Queue


class QueueFactory:
    """Create runtime queues and enforce enqueue policies."""

    @staticmethod
    def create(config: dict[str, Any]) -> RuntimeQueues:
        video_cfg = config.get("video", {})
        audio_cfg = config.get("audio", {})
        quality_cfg = config.get("quality", {})
        runtime_cfg = config.get("runtime", {})
        preview_cfg = config.get("preview", {})
        perception_cfg = config.get("perception", {})
        return RuntimeQueues(
            video_recorder_queue=queue.Queue(maxsize=int(video_cfg.get("recorder_queue_size", 128))),
            audio_recorder_queue=queue.Queue(maxsize=int(audio_cfg.get("recorder_queue_size", 128))),
            detector_frame_queue=queue.Queue(maxsize=int(video_cfg.get("queue_size", 4))),
            hand_frame_queue=queue.Queue(maxsize=int(perception_cfg.get("hand_queue_size", 6))),
            quality_frame_queue=queue.Queue(maxsize=int(quality_cfg.get("queue_size", 8))),
            preview_frame_queue=queue.Queue(maxsize=int(preview_cfg.get("frame_queue_size", 1))),
            asr_audio_queue=queue.Queue(maxsize=int(audio_cfg.get("queue_size", 32))),
            quality_audio_queue=queue.Queue(maxsize=int(quality_cfg.get("audio_queue_size", 16))),
            detector_result_queue=queue.Queue(maxsize=int(perception_cfg.get("detector_result_queue_size", 8))),
            hand_result_queue=queue.Queue(maxsize=int(perception_cfg.get("hand_result_queue_size", 8))),
            asr_result_queue=queue.Queue(maxsize=int(perception_cfg.get("asr_result_queue_size", 32))),
            quality_state_queue=queue.Queue(maxsize=int(quality_cfg.get("state_queue_size", 8))),
            rail_assessment_queue=queue.Queue(maxsize=int(runtime_cfg.get("assessment_queue_size", 16))),
            event_queue=queue.Queue(maxsize=int(runtime_cfg.get("event_queue_size", 32))),
            feedback_queue=queue.Queue(maxsize=int(runtime_cfg.get("feedback_queue_size", 16))),
            llm_request_queue=queue.Queue(maxsize=int(runtime_cfg.get("llm_queue_size", 8))),
            preview_queue=queue.Queue(maxsize=int(preview_cfg.get("queue_size", 1))),
            preview_feedback_queue=queue.Queue(maxsize=int(preview_cfg.get("feedback_queue_size", 8))),
        )

    @staticmethod
    def offer_drop_oldest(target_queue: queue.Queue, item: Any) -> bool:
        """Enqueue one item, dropping the oldest pending item when full."""

        dropped = False
        while True:
            try:
                target_queue.put_nowait(item)
                return dropped
            except queue.Full:
                try:
                    target_queue.get_nowait()
                    dropped = True
                except queue.Empty:
                    return dropped

    @staticmethod
    def offer_lossless(target_queue: queue.Queue, item: Any) -> None:
        """Enqueue one item without silent data loss."""

        target_queue.put_nowait(item)
