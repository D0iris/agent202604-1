# LEGACY FROZEN, NO NEW FEATURES.
"""Main real-time processing pipeline for latest-frame inference and rendering."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter, sleep

import numpy as np

from embodied_data_demo.actions.action_builder import ActionBuilder
from embodied_data_demo.core.logger import get_logger
from embodied_data_demo.dataset.aggregators import TrackAggregator
from embodied_data_demo.dataset.schemas import (
    build_action_record,
    build_event_record,
    build_frame_record,
    build_hand_keypoints_record,
    build_hand_object_contact_record,
    build_hand_track_record,
    build_relation_record,
)
from embodied_data_demo.dataset.session_manager import SessionManager
from embodied_data_demo.dataset.writers import DatasetWriters
from embodied_data_demo.events.event_parser import EventParser
from embodied_data_demo.events.event_stabilizer import EventStabilizer
from embodied_data_demo.events.event_types import ParsedEvent
from embodied_data_demo.hand.contact_proxy import HandContactProxy
from embodied_data_demo.hand.hand_types import HandObjectContact, HandPose
from embodied_data_demo.hand.pose_detector import HandPoseDetector
from embodied_data_demo.relations.relation_builder import RelationBuilder
from runtime.frame_state import PipelineFrameState
from embodied_data_demo.states.state_estimator import ObjectStateEstimator
from embodied_data_demo.tracking.track_types import TrackedObject
from embodied_data_demo.utils.metrics import MetricsSnapshot, MetricsStore
from embodied_data_demo.utils.queue_buffer import LatestFrameBuffer
from embodied_data_demo.tracking.tracker import MultiObjectTracker
from embodied_data_demo.vision.renderer import Renderer
from embodied_data_demo.vision.segmenter import YoloSegmenter


LOGGER = get_logger("embodied_data_demo.pipeline")


class RealtimePipeline:
    """Consume the newest frame, run inference, and render metrics-rich output."""

    def __init__(
        self,
        buffer: LatestFrameBuffer,
        segmenter: YoloSegmenter,
        tracker: MultiObjectTracker,
        state_estimator: ObjectStateEstimator | None,
        event_parser: EventParser | None,
        event_stabilizer: EventStabilizer | None,
        relation_builder: RelationBuilder | None,
        action_builder: ActionBuilder | None,
        hand_pose_detector: HandPoseDetector | None,
        hand_contact_proxy: HandContactProxy | None,
        renderer: Renderer,
        metrics: MetricsStore,
        report_interval_sec: float,
        session_manager: SessionManager | None = None,
        dataset_writers: DatasetWriters | None = None,
        track_aggregator: TrackAggregator | None = None,
        artificial_inference_delay_ms: float = 0.0,
    ) -> None:
        self.buffer = buffer
        self.segmenter = segmenter
        self.tracker = tracker
        self.state_estimator = state_estimator
        self.event_parser = event_parser
        self.event_stabilizer = event_stabilizer
        self.relation_builder = relation_builder
        self.action_builder = action_builder
        self.hand_pose_detector = hand_pose_detector
        self.hand_contact_proxy = hand_contact_proxy
        self.renderer = renderer
        self.metrics = metrics
        self.report_interval_sec = report_interval_sec
        self.session_manager = session_manager
        self.dataset_writers = dataset_writers
        self.track_aggregator = track_aggregator
        self.artificial_inference_delay_ms = max(0.0, artificial_inference_delay_ms)
        self._last_report_time = perf_counter()
        self._processed_frame_count = 0
        self._latest_timestamp_ms = 0.0
        self._event_records: list[dict] = []
        self._frame_records: list[dict] = []
        self._latest_frame_state: PipelineFrameState | None = None

    def process_latest_frame_state(self, device: str) -> PipelineFrameState | None:
        """Process the newest frame and expose a structured snapshot for preview UIs."""

        packet = self.buffer.get_latest()
        if packet is None:
            return None

        result = self.segmenter.predict(packet.frame)
        if self.artificial_inference_delay_ms > 0.0:
            sleep(self.artificial_inference_delay_ms / 1000.0)

        timestamp_ms = self._frame_timestamp_ms(packet.timestamp)
        self._latest_timestamp_ms = timestamp_ms
        tracked_objects = self.tracker.update(
            detections=result.predictions,
            frame=packet.frame,
            frame_id=packet.frame_id,
            timestamp_ms=timestamp_ms,
        )
        tracked_objects = self._estimate_states(tracked_objects, packet.frame.shape)
        hand_poses = self._detect_hands(
            frame=packet.frame,
            frame_id=packet.frame_id,
            timestamp_ms=timestamp_ms,
        )
        hand_contacts = self._estimate_hand_contacts(
            hand_poses=hand_poses,
            tracked_objects=tracked_objects,
            frame_id=packet.frame_id,
            timestamp_ms=timestamp_ms,
        )
        new_events = self._parse_events(
            tracked_objects=tracked_objects,
            frame_id=packet.frame_id,
            timestamp_ms=timestamp_ms,
        )
        written_events, written_actions = self._write_dataset_outputs(
            raw_frame=packet.frame,
            tracked_objects=tracked_objects,
            events=new_events,
            hand_poses=hand_poses,
            hand_contacts=hand_contacts,
            frame_id=packet.frame_id,
            timestamp_ms=timestamp_ms,
        )
        self._processed_frame_count += 1

        self.metrics.record_inference(
            inference_latency_ms=result.inference_time_ms,
            queue_size=self.buffer.size(),
            dropped_frames=self.buffer.dropped_count(),
        )

        total_latency_ms = (perf_counter() - packet.timestamp) * 1000.0
        metrics_snapshot = self.metrics.record_render(
            total_latency_ms=total_latency_ms,
            queue_size=self.buffer.size(),
            dropped_frames=self.buffer.dropped_count(),
            tracked_count=self._count_confirmed_tracks(tracked_objects),
        )

        rendered = self.renderer.render(
            frame=packet.frame,
            tracked_objects=tracked_objects,
            metrics=metrics_snapshot,
            device=device,
            hand_poses=hand_poses,
        )
        self._maybe_report(metrics_snapshot)
        self._latest_frame_state = PipelineFrameState(
            raw_frame_bgr=packet.frame.copy(),
            annotated_frame_bgr=rendered,
            frame_id=packet.frame_id,
            timestamp_ms=timestamp_ms,
            timestamp_sec=timestamp_ms / 1000.0,
            session_id=self.session_manager.session_id if self.session_manager is not None else "",
            metrics=metrics_snapshot,
            stage_timings={
                "inference_ms": float(result.inference_time_ms),
                "total_latency_ms": float(total_latency_ms),
            },
            tracked_objects=tracked_objects,
            hand_poses=hand_poses,
            hand_contacts=hand_contacts,
            emitted_events=written_events,
            emitted_actions=written_actions,
        )
        return self._latest_frame_state

    def process_latest_frame(self, device: str) -> np.ndarray | None:
        """Process the most recent available frame and return the rendered output."""

        state = self.process_latest_frame_state(device)
        if state is None:
            return None
        return state.annotated_frame_bgr

    def latest_metrics(self) -> MetricsSnapshot:
        """Expose the most recent metrics snapshot."""

        return self.metrics.snapshot()

    def latest_timestamp_ms(self) -> float:
        """Expose the latest processed session-relative timestamp."""

        return self._latest_timestamp_ms

    def event_records(self) -> list[dict]:
        """Expose emitted event records for offline reasoning and QA."""

        return list(self._event_records)

    def frame_records(self) -> list[dict]:
        """Expose emitted frame records for offline alignment and QA."""

        return list(self._frame_records)

    def latest_frame_state(self) -> PipelineFrameState | None:
        """Expose the latest structured frame state for decoupled preview layers."""

        return self._latest_frame_state

    def close(self, status: str) -> Path | None:
        """Flush dataset outputs, write session summaries, and release writer resources."""

        session_dir = self.session_manager.paths.session_dir if self.session_manager is not None else None
        try:
            if self.track_aggregator is not None and self.dataset_writers is not None and self.session_manager is not None:
                for track_record in self.track_aggregator.build_track_records(self.session_manager.session_id):
                    self.dataset_writers.write_track_record(track_record)
                if self.action_builder is not None:
                    for action_record in self.action_builder.close():
                        self.dataset_writers.write_action_record(build_action_record(action_record))
                self.dataset_writers.flush()

            if self.session_manager is not None:
                metrics_snapshot = self.metrics.snapshot()
                self.session_manager.finalize(
                    status=status,
                    fps=self._resolved_session_fps(metrics_snapshot),
                    num_frames=self._processed_frame_count,
                    num_tracks=self.track_aggregator.track_count() if self.track_aggregator is not None else 0,
                    event_stabilization_summary=(
                        self.event_stabilizer.summary() if self.event_stabilizer is not None else None
                    ),
                )
        except Exception as exc:  # pragma: no cover - depends on filesystem/runtime.
            LOGGER.exception("pipeline close failed: %s", exc)
        finally:
            if self.dataset_writers is not None:
                self.dataset_writers.close()
            if self.state_estimator is not None:
                self.state_estimator.reset()
            if self.event_parser is not None:
                self.event_parser.reset()
            if self.event_stabilizer is not None:
                self.event_stabilizer.reset()
            if self.hand_contact_proxy is not None:
                self.hand_contact_proxy.reset()
            if self.hand_pose_detector is not None:
                self.hand_pose_detector.close()

        return session_dir

    def _maybe_report(self, metrics_snapshot: MetricsSnapshot) -> None:
        """Emit periodic runtime metrics logs without flooding stdout."""

        if self.report_interval_sec <= 0:
            return

        current_time = perf_counter()
        if current_time - self._last_report_time < self.report_interval_sec:
            return

        self._last_report_time = current_time
        LOGGER.info(
            (
                "metrics | capture_fps=%.2f inference_fps=%.2f render_fps=%.2f "
                "tracked=%s queue=%s dropped=%s inference_ms=%.2f total_latency_ms=%.2f"
            ),
            metrics_snapshot.capture_fps,
            metrics_snapshot.inference_fps,
            metrics_snapshot.render_fps,
            metrics_snapshot.tracked_count,
            metrics_snapshot.queue_size,
            metrics_snapshot.dropped_frames,
            metrics_snapshot.inference_latency_ms,
            metrics_snapshot.total_latency_ms,
        )

    @staticmethod
    def _count_confirmed_tracks(tracked_objects: list[TrackedObject]) -> int:
        return sum(1 for tracked_object in tracked_objects if tracked_object.track_id >= 0)

    def _estimate_states(
        self,
        tracked_objects: list[TrackedObject],
        frame_shape: tuple[int, int, int],
    ) -> list[TrackedObject]:
        if self.state_estimator is None:
            return tracked_objects
        return self.state_estimator.estimate(tracked_objects, frame_shape)

    def _write_dataset_outputs(
        self,
        raw_frame: np.ndarray,
        tracked_objects: list[TrackedObject],
        events: list[ParsedEvent],
        hand_poses: list[HandPose],
        hand_contacts: list[HandObjectContact],
        frame_id: int,
        timestamp_ms: float,
    ) -> tuple[list[dict], list[dict]]:
        if self.dataset_writers is None:
            return [], []

        self.dataset_writers.write_video_frame(raw_frame)
        if self.session_manager is None:
            return [], []

        frame_record = build_frame_record(
            session_id=self.session_manager.session_id,
            frame_id=frame_id,
            timestamp_ms=timestamp_ms,
            tracked_objects=tracked_objects,
        )
        self.dataset_writers.write_frame_record(frame_record)
        self._frame_records.append(frame_record)
        if hand_poses and self.dataset_writers.hand_tracks_writer is not None:
            self.dataset_writers.write_hand_track_record(
                build_hand_track_record(
                    session_id=self.session_manager.session_id,
                    frame_id=frame_id,
                    timestamp_ms=timestamp_ms,
                    hands=hand_poses,
                )
            )
        if hand_poses and self.dataset_writers.hand_keypoints_writer is not None:
            self.dataset_writers.write_hand_keypoints_record(
                build_hand_keypoints_record(
                    session_id=self.session_manager.session_id,
                    frame_id=frame_id,
                    timestamp_ms=timestamp_ms,
                    hands=hand_poses,
                )
            )
        if hand_contacts and self.dataset_writers.hand_object_contact_writer is not None:
            self.dataset_writers.write_hand_object_contact_record(
                build_hand_object_contact_record(
                    session_id=self.session_manager.session_id,
                    frame_id=frame_id,
                    timestamp_ms=timestamp_ms,
                    contacts=hand_contacts,
                )
            )
        relation_record = None
        if self.relation_builder is not None and self.dataset_writers.relations_writer is not None:
            relation_payload = self.relation_builder.build(
                session_id=self.session_manager.session_id,
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
                tracked_objects=tracked_objects,
            )
            relation_record = build_relation_record(
                session_id=self.session_manager.session_id,
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
                relations=relation_payload["relations"],
            )
            self.dataset_writers.write_relation_record(relation_record)

        event_records: list[dict] = []
        for event in events:
            event_record = build_event_record(self.session_manager.session_id, event)
            self.dataset_writers.write_event_record(event_record)
            self._event_records.append(event_record)
            event_records.append(event_record)

        emitted_action_records: list[dict] = []
        if self.action_builder is not None and self.dataset_writers.actions_writer is not None:
            for action_record in self.action_builder.update(
                session_id=self.session_manager.session_id,
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
                tracked_objects=tracked_objects,
                events=event_records,
                relation_record=relation_record,
                hand_contacts=[
                    {
                        "hand_id": contact.hand_id,
                        "object_track_id": contact.object_track_id,
                        "object_class_name": contact.object_class_name,
                        "distance_score": contact.distance_score,
                        "contact_state": contact.contact_state,
                        "contact_duration": contact.contact_duration,
                        "frame_id": contact.frame_id,
                        "timestamp_ms": contact.timestamp_ms,
                        "metadata": dict(contact.metadata),
                    }
                    for contact in hand_contacts
                ],
            ):
                serialized_action = build_action_record(action_record)
                self.dataset_writers.write_action_record(serialized_action)
                emitted_action_records.append(serialized_action)
        if self.track_aggregator is not None:
            self.track_aggregator.update(tracked_objects)
        return event_records, emitted_action_records

    def _frame_timestamp_ms(self, capture_timestamp_sec: float) -> float:
        if self.session_manager is None:
            return capture_timestamp_sec * 1000.0
        return self.session_manager.to_session_timestamp_ms(capture_timestamp_sec)

    def _resolved_session_fps(self, metrics_snapshot: MetricsSnapshot) -> float:
        if metrics_snapshot.render_fps > 0.0:
            return metrics_snapshot.render_fps
        if metrics_snapshot.capture_fps > 0.0:
            return metrics_snapshot.capture_fps
        if self.session_manager is not None:
            return self.session_manager.default_fps
        return 0.0

    def _parse_events(
        self,
        tracked_objects: list[TrackedObject],
        frame_id: int,
        timestamp_ms: float,
    ) -> list[ParsedEvent]:
        if self.event_parser is None:
            return []
        raw_events = self.event_parser.parse(tracked_objects, frame_id, timestamp_ms)
        if self.event_stabilizer is None:
            return raw_events
        return self.event_stabilizer.update(raw_events, tracked_objects, frame_id, timestamp_ms)

    def _detect_hands(
        self,
        *,
        frame: np.ndarray,
        frame_id: int,
        timestamp_ms: float,
    ) -> list[HandPose]:
        if self.hand_pose_detector is None:
            return []
        return self.hand_pose_detector.detect(
            frame_bgr=frame,
            frame_id=frame_id,
            timestamp_ms=timestamp_ms,
        )

    def _estimate_hand_contacts(
        self,
        *,
        hand_poses: list[HandPose],
        tracked_objects: list[TrackedObject],
        frame_id: int,
        timestamp_ms: float,
    ) -> list[HandObjectContact]:
        if self.hand_contact_proxy is None:
            return []
        return self.hand_contact_proxy.update(
            hands=hand_poses,
            tracked_objects=tracked_objects,
            frame_id=frame_id,
            timestamp_ms=timestamp_ms,
        )
