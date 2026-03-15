"""Perception worker that never blocks capture or recording."""

from __future__ import annotations

import dataclasses
import queue
import threading
from time import perf_counter

from runtime_v2.events.event_aggregator import EventAggregator
from runtime_v2.metrics.metrics_logger import MetricsLogger
from runtime_v2.preview.preview_window import build_short_hint
from runtime_v2.queues.queue_factory import QueueFactory
from runtime_v2.rules.rule_engine import RuleEngine
from runtime_v2.state.session_state import SessionState
from shared.schemas import AudioChunk, FramePacket, PerceptionSnapshot, PreviewStatePacket
from shared.writers import JSONLWriter


class PerceptionWorker(threading.Thread):
    """Run low-frequency perception, rules, and event aggregation."""

    def __init__(
        self,
        *,
        frame_queue: queue.Queue,
        audio_queue: queue.Queue,
        event_queue: queue.Queue,
        detector_adapter,
        asr_adapter,
        rule_engine: RuleEngine,
        event_aggregator: EventAggregator,
        state: SessionState,
        metrics: MetricsLogger,
        event_writer: JSONLWriter,
        narration_writer: JSONLWriter,
        preview_queue: queue.Queue | None,
        quality_state_queue: queue.Queue | None,
        stop_event: threading.Event,
        max_fps: float,
    ) -> None:
        super().__init__(name="runtime-v2-perception", daemon=True)
        self.frame_queue = frame_queue
        self.audio_queue = audio_queue
        self.event_queue = event_queue
        self.detector_adapter = detector_adapter
        self.asr_adapter = asr_adapter
        self.rule_engine = rule_engine
        self.event_aggregator = event_aggregator
        self.state = state
        self.metrics = metrics
        self.event_writer = event_writer
        self.narration_writer = narration_writer
        self.preview_queue = preview_queue
        self.quality_state_queue = quality_state_queue
        self.stop_event = stop_event
        self.min_interval_sec = 0.0 if max_fps <= 0 else 1.0 / max_fps
        self._last_perception_time = 0.0
        self._last_visual_snapshot: PerceptionSnapshot | None = None
        self._last_current_time_ms: float | None = None
        self._latest_quality_state = None

    def run(self) -> None:
        while (
            not self.stop_event.is_set()
            or not self.frame_queue.empty()
            or not self.audio_queue.empty()
            or self.asr_adapter.has_pending()
        ):
            frame_packet = self._drain_latest_frame(timeout=0.2)
            audio_chunks = self._drain_audio_chunks()
            current_time_ms = self._resolve_current_time_ms(frame_packet, audio_chunks)
            if current_time_ms is None:
                current_time_ms = self._last_current_time_ms
            if current_time_ms is None:
                continue
            self._last_current_time_ms = current_time_ms

            utterances = self.asr_adapter.consume(audio_chunks, current_time_ms)
            snapshot = self._build_snapshot(frame_packet, current_time_ms)
            if snapshot is None:
                continue
            self._apply_quality_state(snapshot)
            snapshot.utterances = utterances
            self._write_narration(snapshot.utterances)

            evaluation = self.rule_engine.evaluate(snapshot, self.state)
            self._publish_preview(frame_packet, evaluation)
            events = self.event_aggregator.aggregate(evaluation)
            for event in events:
                self.state.mark_event(event.event_type, event.timestamp_ms)
                self.event_writer.write_record(
                    {
                        "event_id": event.event_id,
                        "event_type": event.event_type,
                        "priority": event.priority.value,
                        "timestamp_ms": round(event.timestamp_ms, 3),
                        "pts": round(event.pts, 3),
                        "action_state": event.action_state,
                        "missing_slots": list(event.missing_slots),
                        "risk_flags": list(event.risk_flags),
                        "utterance_text": event.utterance_text,
                        "spoken_object": event.spoken_object,
                        "manipulated_object": event.manipulated_object,
                        "task_target_object": event.task_target_object,
                        "target_lock_state": event.target_lock_state,
                        "target_lock_confidence": round(event.target_lock_confidence, 4),
                        "is_interacting_with_task_target": event.is_interacting_with_task_target,
                        "interaction_type": event.interaction_type,
                        "spoken_target": event.spoken_target,
                        "matches_task_target": event.matches_task_target,
                        "metadata": dict(event.metadata),
                    }
                )
                QueueFactory.offer_drop_oldest(self.event_queue, event)
            self.metrics.record_perception()
            self.metrics.record_event(len(events))
            self.metrics.set_queue_size("event_queue", self.event_queue.qsize())

    def _publish_preview(self, frame_packet: FramePacket | None, evaluation) -> None:
        if self.preview_queue is None or frame_packet is None:
            return
        latest_utterance = evaluation.utterances[-1].text if evaluation.utterances else None
        asr_state = self.asr_adapter.preview_state()
        payload = PreviewStatePacket(
            frame_id=frame_packet.frame_id,
            timestamp_ms=evaluation.timestamp_ms,
            frame_bgr=frame_packet.frame_bgr.copy(),
            recording_status=self.state.recording_status,
            current_phase=self.state.current_phase,
            short_hint=build_short_hint(
                missing_slots=[item.key for item in evaluation.missing_slots],
                risk_flags=[item.key for item in evaluation.risk_flags],
            ),
            action_state=evaluation.action_state,
            visible_objects=[item.class_name for item in evaluation.perception.objects],
            spoken_object=evaluation.spoken_object,
            manipulated_object=evaluation.manipulated_object,
            spoken_target=evaluation.spoken_target,
            matches_task_target=evaluation.matches_task_target,
            target_lock_state=evaluation.target_lock_state,
            target_lock_confidence=evaluation.target_lock_confidence,
            interaction_type=evaluation.interaction_type,
            hand_visible=evaluation.perception.hand_visible,
            latest_utterance=latest_utterance or str(asr_state.get("last_text", "")) or None,
            asr_status=str(asr_state.get("status", "语音待机")),
            audio_level=float(asr_state.get("audio_level", 0.0)),
            missing_slots=[item.key for item in evaluation.missing_slots],
            risk_flags=[item.key for item in evaluation.risk_flags],
        )
        QueueFactory.offer_drop_oldest(self.preview_queue, payload)

    def _write_narration(self, utterances) -> None:
        for utterance in utterances:
            self.narration_writer.write_record(
                {
                    "utterance_id": utterance.segment_id,
                    "start_time_ms": round(utterance.start_time_ms, 3),
                    "end_time_ms": round(utterance.end_time_ms, 3),
                    "timestamp_ms": round(utterance.timestamp_ms, 3),
                    "raw_text": utterance.text,
                    "asr_text": utterance.text,
                    "speaker": str(utterance.metadata.get("speaker", "user")),
                    "language": utterance.language,
                    "source_type": utterance.source_type,
                    "is_final": utterance.is_final,
                    "metadata": dict(utterance.metadata),
                }
            )

    def _apply_quality_state(self, snapshot: PerceptionSnapshot) -> None:
        if self.quality_state_queue is not None:
            while True:
                try:
                    self._latest_quality_state = self.quality_state_queue.get_nowait()
                except queue.Empty:
                    break
            if self.quality_state_queue is not None:
                self.metrics.set_queue_size("quality_state_queue", self.quality_state_queue.qsize())
        quality = self._latest_quality_state
        if quality is None:
            return
        snapshot.blur_score = float(quality.blur_score)
        snapshot.blur_category = str(quality.blur_label)
        snapshot.blurry_ratio = float(quality.blurry_ratio)
        snapshot.brightness = float(quality.brightness)
        snapshot.metadata["quality_warning"] = bool(quality.warning)
        snapshot.metadata["quality_high_risk"] = bool(quality.high_risk)

    def _build_snapshot(self, frame_packet: FramePacket | None, current_time_ms: float) -> PerceptionSnapshot | None:
        should_refresh_visual = False
        if frame_packet is not None:
            now = perf_counter()
            if self.min_interval_sec <= 0.0 or now - self._last_perception_time >= self.min_interval_sec:
                should_refresh_visual = True
                self._last_perception_time = now

        if should_refresh_visual and frame_packet is not None:
            snapshot = self.detector_adapter.analyze(frame_packet)
            self._last_visual_snapshot = snapshot
            return snapshot

        if self._last_visual_snapshot is None:
            if frame_packet is None:
                return None
            snapshot = self.detector_adapter.analyze(frame_packet)
            self._last_visual_snapshot = snapshot
            return snapshot

        return dataclasses.replace(
            self._last_visual_snapshot,
            timestamp_ms=current_time_ms,
            pts=current_time_ms,
            metadata=dict(self._last_visual_snapshot.metadata),
        )

    def _drain_latest_frame(self, timeout: float) -> FramePacket | None:
        try:
            item = self.frame_queue.get(timeout=timeout)
        except queue.Empty:
            return None
        latest = item
        while True:
            try:
                latest = self.frame_queue.get_nowait()
                self.metrics.record_drop()
            except queue.Empty:
                break
        self.metrics.set_queue_size("frame_queue", self.frame_queue.qsize())
        return latest

    def _drain_audio_chunks(self) -> list[AudioChunk]:
        items: list[AudioChunk] = []
        while True:
            try:
                items.append(self.audio_queue.get_nowait())
            except queue.Empty:
                break
        self.metrics.set_queue_size("audio_queue", self.audio_queue.qsize())
        return items

    @staticmethod
    def _resolve_current_time_ms(frame_packet: FramePacket | None, audio_chunks: list[AudioChunk]) -> float | None:
        if frame_packet is not None:
            return frame_packet.timestamp_ms
        if audio_chunks:
            return audio_chunks[-1].timestamp_ms
        return None
