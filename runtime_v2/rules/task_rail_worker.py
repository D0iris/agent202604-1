"""Task-rail worker that fuses online observations into low-rate assessments."""

from __future__ import annotations

import queue
import threading

from runtime_v2.metrics.metrics_logger import MetricsLogger
from runtime_v2.preview.preview_window import build_short_hint
from runtime_v2.queues.queue_factory import QueueFactory
from runtime_v2.rules.rule_engine import RuleEngine
from runtime_v2.state.session_state import SessionState
from runtime_v2.tasking.target_object_tracker import TargetObjectTracker
from shared.schemas import (
    ASRSegment,
    DetectorObservation,
    FocusState,
    FramePacket,
    HandObservation,
    ObservationSnapshot,
    PreviewStatePacket,
    QualityState,
)
from shared.writers import JSONLWriter


class TaskRailWorker(threading.Thread):
    """Fuse detector, hand, ASR, and quality outputs into task-rail assessments."""

    def __init__(
        self,
        *,
        detector_queue: queue.Queue,
        hand_queue: queue.Queue,
        asr_queue: queue.Queue,
        quality_queue: queue.Queue,
        preview_frame_queue: queue.Queue,
        assessment_queue: queue.Queue,
        tracker: TargetObjectTracker,
        rule_engine: RuleEngine,
        state: SessionState,
        metrics: MetricsLogger,
        observation_writer: JSONLWriter,
        stop_event: threading.Event,
        session_id: str,
        asr_state_getter,
        evaluation_interval_ms: int,
        preview_queue: queue.Queue | None = None,
    ) -> None:
        super().__init__(name="runtime-v2-task-rail", daemon=True)
        self.detector_queue = detector_queue
        self.hand_queue = hand_queue
        self.asr_queue = asr_queue
        self.quality_queue = quality_queue
        self.preview_frame_queue = preview_frame_queue
        self.assessment_queue = assessment_queue
        self.tracker = tracker
        self.rule_engine = rule_engine
        self.state = state
        self.metrics = metrics
        self.observation_writer = observation_writer
        self.stop_event = stop_event
        self.session_id = session_id
        self.asr_state_getter = asr_state_getter
        self.evaluation_interval_ms = max(500, int(evaluation_interval_ms))
        self.preview_queue = preview_queue
        self._latest_detector: DetectorObservation | None = None
        self._latest_hand: HandObservation | None = None
        self._latest_quality: QualityState | None = None
        self._latest_frame: FramePacket | None = None
        self._pending_segments: list[ASRSegment] = []
        self._last_eval_ms = -1e9
        self._last_preview_frame_id = -1
        self._latest_assessment = None

    def run(self) -> None:
        while (
            not self.stop_event.is_set()
            or not self.detector_queue.empty()
            or not self.hand_queue.empty()
            or not self.asr_queue.empty()
            or not self.quality_queue.empty()
        ):
            self._drain_inputs(timeout=0.05)
            current_ts_ms = self._resolve_time()
            if current_ts_ms is None:
                continue
            self.state.update_asr_snapshot(self.asr_state_getter())
            if current_ts_ms - self._last_eval_ms >= self.evaluation_interval_ms or any(seg.is_final for seg in self._pending_segments):
                self._last_eval_ms = current_ts_ms
                self._evaluate(current_ts_ms)
            self._publish_preview(current_ts_ms)

    def _drain_inputs(self, timeout: float) -> None:
        saw_input = False
        while True:
            try:
                self._latest_detector = self.detector_queue.get_nowait()
                saw_input = True
            except queue.Empty:
                break
        self.metrics.set_queue_size("detector_result_queue", self.detector_queue.qsize())

        while True:
            try:
                self._latest_hand = self.hand_queue.get_nowait()
                saw_input = True
            except queue.Empty:
                break
        self.metrics.set_queue_size("hand_result_queue", self.hand_queue.qsize())

        while True:
            try:
                self._latest_quality = self.quality_queue.get_nowait()
                saw_input = True
            except queue.Empty:
                break
        self.metrics.set_queue_size("quality_state_queue", self.quality_queue.qsize())

        while True:
            try:
                self._latest_frame = self.preview_frame_queue.get_nowait()
                saw_input = True
            except queue.Empty:
                break
        self.metrics.set_queue_size("preview_frame_queue", self.preview_frame_queue.qsize())

        while True:
            try:
                self._pending_segments.append(self.asr_queue.get_nowait())
                saw_input = True
            except queue.Empty:
                break
        self.metrics.set_queue_size("asr_result_queue", self.asr_queue.qsize())
        if not saw_input:
            self.stop_event.wait(timeout)

    def _resolve_time(self) -> float | None:
        if self._latest_quality is not None:
            return self._latest_quality.ts_ms
        if self._latest_detector is not None:
            return self._latest_detector.ts_ms
        if self._latest_hand is not None:
            return self._latest_hand.ts_ms
        if self._pending_segments:
            return self._pending_segments[-1].timestamp_ms
        if self._latest_frame is not None:
            return self._latest_frame.capture_ts_ms
        return None

    def _evaluate(self, ts_ms: float) -> None:
        task_profile = self.state.task_profile
        focus_result = self.tracker.track(
            detector_observation=self._latest_detector,
            hand_observation=self._latest_hand,
            task_profile=task_profile,
        )
        focus_state = self.tracker.to_focus_state(focus_result, ts_ms=ts_ms)
        quality_state = self._latest_quality or QualityState(
            ts_ms=ts_ms,
            window_ms=2000,
            low_sharpness_ratio=0.0,
            focus_visible_ratio=0.0,
            hand_visible_ratio=0.0,
            audio_usable_ratio=0.0,
            quality_state="good",
        )
        final_segments = [segment for segment in self._pending_segments if segment.is_final]
        observation = ObservationSnapshot(
            ts_ms=ts_ms,
            task_id=task_profile.task_id,
            frame_id=self._latest_frame.frame_id if self._latest_frame is not None else None,
            detector=self._latest_detector,
            hand=self._latest_hand,
            asr_segments=list(self._pending_segments),
            quality=quality_state,
            focus=focus_state,
            metadata=self.asr_state_getter(),
        )
        self.state.update_focus(focus_state)
        self.state.update_quality(quality_state)
        assessment = self.rule_engine.evaluate(
            observation=observation,
            focus_state=focus_state,
            quality_state=quality_state,
            final_segments=final_segments,
            state=self.state,
            task_profile=task_profile,
        )
        self.state.active_issue = assessment.signals[0].key if assessment.signals else None
        self.state.update_phase()
        self._write_observation(observation, assessment)
        QueueFactory.offer_drop_oldest(self.assessment_queue, assessment)
        self.metrics.set_queue_size("rail_assessment_queue", self.assessment_queue.qsize())
        self.metrics.record_observation()
        self._latest_assessment = assessment
        self._pending_segments = []

    def _write_observation(self, observation: ObservationSnapshot, assessment) -> None:
        self.observation_writer.write_record(
            {
                "session_id": self.session_id,
                "ts_ms": round(observation.ts_ms, 3),
                "task_id": observation.task_id,
                "frame_id": observation.frame_id,
                "focus_state": {
                    "focus_objects_present": list(assessment.focus_state.focus_objects_present),
                    "primary_focus_candidate": assessment.focus_state.primary_focus_candidate,
                    "focus_lock_state": assessment.focus_state.focus_lock_state,
                    "focus_lock_confidence": assessment.focus_state.focus_lock_confidence,
                    "interaction_strength": assessment.focus_state.interaction_strength,
                },
                "quality_state": {
                    "quality_state": assessment.quality_state.quality_state,
                    "low_sharpness_ratio": assessment.quality_state.low_sharpness_ratio,
                    "focus_visible_ratio": assessment.quality_state.focus_visible_ratio,
                    "hand_visible_ratio": assessment.quality_state.hand_visible_ratio,
                    "audio_usable_ratio": assessment.quality_state.audio_usable_ratio,
                },
                "detector": {
                    "focus_objects_seen": list(observation.detector.focus_objects_seen) if observation.detector else [],
                    "background_objects_seen": list(observation.detector.background_objects_seen) if observation.detector else [],
                    "focus_presence_score": observation.detector.focus_presence_score if observation.detector else 0.0,
                },
                "hand": {
                    "any_hand_visible": observation.hand.any_hand_visible if observation.hand else False,
                    "hand_near_focus_object": observation.hand.hand_near_focus_object if observation.hand else False,
                    "two_hand_state": observation.hand.two_hand_state if observation.hand else "none",
                },
                "final_transcripts": [segment.text for segment in assessment.final_transcripts],
                "signals": [
                    {
                        "key": signal.key,
                        "category": signal.category,
                        "priority": signal.priority.value,
                        "confidence": signal.confidence,
                    }
                    for signal in assessment.signals
                ],
            }
        )

    def _publish_preview(self, ts_ms: float) -> None:
        if self.preview_queue is None or self._latest_frame is None:
            return
        if self._latest_frame.frame_id == self._last_preview_frame_id:
            return
        self._last_preview_frame_id = self._latest_frame.frame_id
        assessment = self._latest_assessment
        primary_signal = assessment.signals[0].key if assessment and assessment.signals else self.state.active_issue
        focus_state = assessment.focus_state if assessment is not None else FocusState(
            task_id=self.state.current_task_id,
            ts_ms=ts_ms,
            focus_objects_present=list(self.state.focus_objects_present),
            primary_focus_candidate=self.state.primary_focus_candidate,
            focus_lock_state=self.state.focus_lock_state,
            focus_lock_confidence=self.state.focus_lock_confidence,
        )
        quality_state = assessment.quality_state if assessment is not None else QualityState(
            ts_ms=ts_ms,
            window_ms=2000,
            low_sharpness_ratio=0.0,
            focus_visible_ratio=0.0,
            hand_visible_ratio=0.0,
            audio_usable_ratio=0.0,
            quality_state=self.state.latest_quality_state,
        )
        status_lights = {
            "quality": quality_state.quality_state,
            "focus": focus_state.focus_lock_state,
            "narration": "good" if self.state.last_relevant_transcript_ts_ms and ts_ms - self.state.last_relevant_transcript_ts_ms < 8000 else "warning",
        }
        payload = PreviewStatePacket(
            frame_id=self._latest_frame.frame_id,
            timestamp_ms=self._latest_frame.capture_ts_ms,
            frame_bgr=self._latest_frame.frame_bgr.copy(),
            recording_status=self.state.recording_status,
            current_phase=self.state.current_phase,
            short_hint=build_short_hint(
                primary_issue=primary_signal,
                task_id=self.state.current_task_id,
                focus_objects=list(focus_state.focus_objects_present),
            ),
            status_lights=status_lights,
            focus_objects_present=list(focus_state.focus_objects_present),
            primary_focus_candidate=focus_state.primary_focus_candidate,
            focus_lock_state=focus_state.focus_lock_state,
            focus_lock_confidence=focus_state.focus_lock_confidence,
            latest_utterance=self.state.last_final_utterance,
            asr_status=self.state.latest_asr_status,
            audio_level=self.state.latest_audio_level,
            active_issue=primary_signal,
            quality_state=quality_state.quality_state,
        )
        QueueFactory.offer_drop_oldest(self.preview_queue, payload)
