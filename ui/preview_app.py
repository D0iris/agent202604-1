"""PySide6 application runner and processing worker for Qt preview mode."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter, sleep
from typing import Any

import cv2
from PySide6.QtCore import QObject, QThread, Signal, Slot
from PySide6.QtWidgets import QApplication

from embodied_data_demo.actions.action_builder import ActionBuilder
from embodied_data_demo.app import RuntimeConfig
from embodied_data_demo.core.device import get_best_device
from embodied_data_demo.core.logger import get_logger
from embodied_data_demo.core.pipeline import RealtimePipeline
from embodied_data_demo.dataset.aggregators import TrackAggregator
from embodied_data_demo.dataset.schemas import build_action_record, build_utterance_alignment_record
from embodied_data_demo.dataset.session_manager import SessionManager
from embodied_data_demo.dataset.writers import DatasetWriters, JSONLWriter, VideoWriter
from embodied_data_demo.events.event_buffer import EventBuffer
from embodied_data_demo.events.event_parser import EventParser, EventParserConfig
from embodied_data_demo.events.event_stabilizer import EventStabilizationConfig, EventStabilizer
from embodied_data_demo.hand.contact_proxy import HandContactProxy, HandContactProxyConfig
from embodied_data_demo.hand.pose_detector import HandPoseConfig, HandPoseDetector
from embodied_data_demo.language.alignment import AlignmentEngine
from embodied_data_demo.language.context_builder import ContextBuilder
from embodied_data_demo.language.utterance_input import UtteranceInput
from embodied_data_demo.language.utterance_writer import UtteranceWriter
from embodied_data_demo.reasoning.llm_adapter import DeepSeekLLMAdapter, LLMAdapterConfig
from embodied_data_demo.reasoning.normalizer import ReasoningNormalizer
from embodied_data_demo.reasoning.prompt_builder import ReasoningPromptBuilder
from embodied_data_demo.reasoning.reasoning_builder import ReasoningBuilder
from embodied_data_demo.relations.relation_builder import RelationBuilder
from embodied_data_demo.states.state_estimator import ObjectStateEstimator
from embodied_data_demo.tracking.tracker import MultiObjectTracker, TrackerConfig
from embodied_data_demo.utils.metrics import MetricsStore
from embodied_data_demo.utils.queue_buffer import FramePacket, LatestFrameBuffer
from embodied_data_demo.vision.renderer import Renderer
from embodied_data_demo.vision.segmenter import YoloSegmenter
from runtime.preview_bridge import build_preview_payload
from ui.main_window import MainWindow, preview_model_from_payload


LOGGER = get_logger("qt_preview")


class ProcessingWorker(QObject):
    """Run capture + processing off the UI thread and emit only the latest payload."""

    frame_ready = Signal(object)
    error = Signal(str)
    status = Signal(str)
    finished = Signal()

    def __init__(
        self,
        *,
        config: RuntimeConfig,
        source: str,
        project_root: Path,
    ) -> None:
        super().__init__()
        self.config = config
        self.source = source
        self.project_root = project_root
        self._stop_requested = False
        self._overlay_enabled = True
        self._capture: cv2.VideoCapture | None = None
        self._runtime: dict[str, Any] = {}
        self._frame_counter = 0

    @Slot()
    def run(self) -> None:
        """Main processing loop living on the worker thread."""

        run_status = "completed"
        try:
            self._setup_runtime()
            self._open_source()
            self.status.emit("processing")
            while not self._stop_requested:
                ok, frame = self._capture.read()
                if not ok or frame is None:
                    if self._is_video_file():
                        break
                    sleep(0.01)
                    continue
                self._push_frame(frame)
                pipeline: RealtimePipeline = self._runtime["pipeline"]
                frame_state = pipeline.process_latest_frame_state(self._runtime["device"])
                if frame_state is None:
                    continue
                utterance_input = self._runtime.get("utterance_input")
                utterance_writer = self._runtime.get("utterance_writer")
                session_manager = self._runtime.get("session_manager")
                if utterance_input is not None and utterance_writer is not None and session_manager is not None:
                    new_utterances = utterance_input.get_new_utterances(
                        session_manager.to_session_timestamp_ms
                    )
                    if new_utterances:
                        utterance_writer.write_batch(new_utterances)
                payload = build_preview_payload(
                    frame_state,
                    latest_utterances=_utterance_records_as_dicts(self._runtime.get("utterance_writer")),
                    overlay_enabled=self._overlay_enabled,
                )
                self.frame_ready.emit(payload)
        except Exception as exc:  # pragma: no cover - runtime/device dependent
            run_status = "failed"
            LOGGER.exception("qt preview worker failed: %s", exc)
            self.error.emit(str(exc))
        finally:
            try:
                self._teardown_runtime(run_status)
            finally:
                self.finished.emit()

    @Slot()
    def request_stop(self) -> None:
        self._stop_requested = True

    @Slot(bool)
    def set_overlay_enabled(self, enabled: bool) -> None:
        self._overlay_enabled = enabled

    def _setup_runtime(self) -> None:
        config = self.config
        device = get_best_device(config.use_mps_if_available)
        buffer = LatestFrameBuffer(
            maxsize=config.buffer_maxsize,
            enable_frame_drop=config.enable_frame_drop,
        )
        metrics = MetricsStore()
        segmenter = YoloSegmenter(
            model_name=config.model_name,
            device=device,
            conf_threshold=config.conf_threshold,
            iou_threshold=config.iou_threshold,
        )
        tracker = MultiObjectTracker(
            TrackerConfig(
                enable_tracking=config.enable_tracking,
                tracker_type=config.tracker_type,
                track_conf_threshold=config.track_conf_threshold,
                track_low_threshold=config.track_low_threshold,
                new_track_threshold=config.new_track_threshold,
                track_buffer=config.track_buffer,
                match_threshold=config.match_threshold,
                fuse_score=config.fuse_score,
                tracker_frame_rate=config.tracker_frame_rate,
                relink_gap_frames=config.relink_gap_frames,
                track_persistence=config.track_persistence,
                min_track_length=config.min_track_length,
                bbox_smoothing=config.bbox_smoothing,
            )
        )
        state_estimator = ObjectStateEstimator(enable_object_state=config.enable_object_state)
        event_parser = None
        event_stabilizer = None
        relation_builder = None
        action_builder = None
        hand_pose_detector = None
        hand_contact_proxy = None
        if config.enable_event_parser:
            event_parser = EventParser(
                config=EventParserConfig(
                    enable_event_parser=config.enable_event_parser,
                    event_history_size=config.event_history_size,
                    min_event_duration_frames=config.min_event_duration_frames,
                    approach_distance_threshold=config.approach_distance_threshold,
                    contact_iou_threshold=config.contact_iou_threshold,
                    contact_center_distance_threshold=config.contact_center_distance_threshold,
                    enable_pick_place_rules=config.enable_pick_place_rules,
                    exit_absence_frames=config.exit_absence_frames,
                ),
                event_buffer=EventBuffer(config.event_history_size),
            )
            event_stabilizer = EventStabilizer(
                EventStabilizationConfig(
                    enable=config.event_stabilization_enable,
                    enter_min_persist_frames=config.event_stabilization_enter_min_persist_frames,
                    exit_min_missing_frames=config.event_stabilization_exit_min_missing_frames,
                    contact_min_frames=config.event_stabilization_contact_min_frames,
                    separate_min_frames=config.event_stabilization_separate_min_frames,
                    id_switch_merge_window_frames=config.event_stabilization_id_switch_merge_window_frames,
                    id_switch_center_distance_px=config.event_stabilization_id_switch_center_distance_px,
                    id_switch_iou_threshold=config.event_stabilization_id_switch_iou_threshold,
                    suppress_flicker_events=config.event_stabilization_suppress_flicker_events,
                    contact_iou_threshold=config.contact_iou_threshold,
                    contact_center_distance_threshold=config.contact_center_distance_threshold,
                )
            )
        if config.enable_relations:
            relation_builder = RelationBuilder(
                contact_iou_threshold=config.contact_iou_threshold,
                contact_center_distance_threshold=config.contact_center_distance_threshold,
                near_distance_threshold_px=config.approach_distance_threshold,
            )
        if config.enable_actions:
            action_builder = ActionBuilder()
        if config.enable_hand_pose:
            hand_pose_detector = HandPoseDetector(
                HandPoseConfig(
                    enable_hand_pose=True,
                    max_num_hands=config.hand_max_num_hands,
                    min_detection_confidence=config.hand_min_detection_confidence,
                    min_tracking_confidence=config.hand_min_tracking_confidence,
                    handedness_stability_threshold=config.hand_handedness_stability_threshold,
                )
            )
            hand_contact_proxy = HandContactProxy(
                HandContactProxyConfig(
                    near_threshold_px=config.hand_contact_near_threshold_px,
                    probable_contact_threshold_px=config.hand_contact_probable_threshold_px,
                    sustained_contact_frames=config.hand_contact_sustained_frames,
                )
            )
        renderer = Renderer(show_fps=config.show_fps, metrics_overlay=config.metrics_overlay)
        session_manager = None
        dataset_writers = None
        track_aggregator = None
        utterance_input = None
        utterance_writer = None
        alignment_engine = None
        context_builder = None
        reasoning_builder = None
        if config.enable_dataset_writer:
            dataset_root = Path(config.dataset_root)
            if not dataset_root.is_absolute():
                dataset_root = (self.project_root / dataset_root).resolve()
            session_manager = SessionManager(
                dataset_root=dataset_root,
                camera_id=config.camera_id,
                model_name=config.model_name,
                tracker_type=config.tracker_type,
                device=device,
                resolution=(config.frame_width, config.frame_height),
                default_fps=config.video_fps,
            )
            dataset_writers = _create_dataset_writers(config, session_manager)
            track_aggregator = TrackAggregator()
            if config.enable_utterances and config.enable_utterance_writer:
                alignment_engine = AlignmentEngine(
                    config.alignment_time_window_ms,
                    action_overlap_threshold_ms=config.action_overlap_threshold_ms,
                    event_overlap_threshold_ms=config.event_overlap_threshold_ms,
                )
                context_builder = ContextBuilder()
                utterance_writer = UtteranceWriter(
                    session_id=session_manager.session_id,
                    writer=dataset_writers.utterances_writer,
                )
                utterance_input = UtteranceInput(
                    mode=config.utterance_input_mode,
                    language=config.utterance_language,
                    speaker=config.utterance_speaker,
                    mock_file=config.utterance_mock_file,
                    inline_mock_utterances=config.mock_utterances,
                )
                if config.utterance_input_mode == "mock":
                    utterance_writer.write_batch(utterance_input.load_mock_utterances())
                elif config.utterance_input_mode == "asr_placeholder":
                    utterance_writer.write_batch(utterance_input.get_asr_placeholder_utterances())
                elif config.utterance_input_mode == "manual":
                    utterance_input.start()
            if config.enable_reasoning:
                reasoning_builder = ReasoningBuilder(
                    writer=dataset_writers.reasoning_writer,
                    prompt_builder=ReasoningPromptBuilder(),
                    llm_adapter=DeepSeekLLMAdapter(
                        LLMAdapterConfig(
                            mode=config.reasoning_mode,
                            provider=config.llm_provider,
                            model=config.llm_model,
                        )
                    ),
                    normalizer=ReasoningNormalizer(),
                )

        pipeline = RealtimePipeline(
            buffer=buffer,
            segmenter=segmenter,
            tracker=tracker,
            state_estimator=state_estimator,
            event_parser=event_parser,
            event_stabilizer=event_stabilizer,
            relation_builder=relation_builder,
            action_builder=action_builder,
            hand_pose_detector=hand_pose_detector,
            hand_contact_proxy=hand_contact_proxy,
            renderer=renderer,
            metrics=metrics,
            report_interval_sec=config.report_interval_sec,
            session_manager=session_manager,
            dataset_writers=dataset_writers,
            track_aggregator=track_aggregator,
            artificial_inference_delay_ms=config.artificial_inference_delay_ms,
        )
        self._runtime = {
            "device": device,
            "buffer": buffer,
            "metrics": metrics,
            "tracker": tracker,
            "state_estimator": state_estimator,
            "event_parser": event_parser,
            "event_stabilizer": event_stabilizer,
            "action_builder": action_builder,
            "pipeline": pipeline,
            "session_manager": session_manager,
            "dataset_writers": dataset_writers,
            "utterance_input": utterance_input,
            "utterance_writer": utterance_writer,
            "alignment_engine": alignment_engine,
            "context_builder": context_builder,
            "reasoning_builder": reasoning_builder,
        }

    def _open_source(self) -> None:
        source = self.source
        if source.isdigit():
            capture = cv2.VideoCapture(int(source))
        else:
            capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            raise RuntimeError(f"Unable to open preview source: {source}")
        if source.isdigit():
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.frame_width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.frame_height)
        self._capture = capture

    def _push_frame(self, frame) -> None:
        buffer: LatestFrameBuffer = self._runtime["buffer"]
        metrics: MetricsStore = self._runtime["metrics"]
        self._frame_counter += 1
        packet = FramePacket(
            frame_id=self._frame_counter,
            timestamp=perf_counter(),
            frame=frame,
        )
        buffer.put_latest(packet)
        metrics.record_capture(queue_size=buffer.size(), dropped_frames=buffer.dropped_count())

    def _teardown_runtime(self, run_status: str) -> None:
        utterance_input: UtteranceInput | None = self._runtime.get("utterance_input")
        utterance_writer: UtteranceWriter | None = self._runtime.get("utterance_writer")
        dataset_writers: DatasetWriters | None = self._runtime.get("dataset_writers")
        session_manager: SessionManager | None = self._runtime.get("session_manager")
        action_builder: ActionBuilder | None = self._runtime.get("action_builder")
        alignment_engine: AlignmentEngine | None = self._runtime.get("alignment_engine")
        context_builder: ContextBuilder | None = self._runtime.get("context_builder")
        reasoning_builder: ReasoningBuilder | None = self._runtime.get("reasoning_builder")
        pipeline: RealtimePipeline | None = self._runtime.get("pipeline")

        if utterance_input is not None:
            utterance_input.stop()
        if utterance_writer is not None:
            utterance_writer.flush()
        if session_manager is not None and dataset_writers is not None and utterance_writer is not None:
            if action_builder is not None:
                for pending_action in action_builder.close():
                    dataset_writers.write_action_record(build_action_record(pending_action))
            utterance_alignment_records: list[dict[str, Any]] = []
            if alignment_engine is not None and dataset_writers.utterance_alignment_writer is not None:
                action_records = action_builder.records() if action_builder is not None else []
                event_records = pipeline.event_records() if pipeline is not None else []
                frame_records = pipeline.frame_records() if pipeline is not None else []
                for item in alignment_engine.align_utterances_with_context(
                    session_id=session_manager.session_id,
                    utterances=utterance_writer.records(),
                    actions=action_records,
                    events=event_records,
                    frames=frame_records,
                    context_builder=context_builder,
                ):
                    record = build_utterance_alignment_record(
                        session_id=session_manager.session_id,
                        utterance=item["utterance"],
                        alignment=item["alignment"],
                    )
                    utterance_alignment_records.append(record)
                    dataset_writers.write_utterance_alignment_record(record)
            if reasoning_builder is not None:
                reasoning_builder.build_from_alignments(
                    session_id=session_manager.session_id,
                    utterances=utterance_writer.records(),
                    utterance_alignments=utterance_alignment_records,
                )
            dataset_writers.flush()
        if pipeline is not None:
            session_path = pipeline.close(status=run_status)
            if session_path is not None:
                self.status.emit(f"session saved: {session_path}")
        if self._capture is not None:
            self._capture.release()

    def _is_video_file(self) -> bool:
        return not self.source.isdigit()


def run_preview_app(*, config: RuntimeConfig, source: str, refresh_fps: int = 15) -> int:
    """Launch the Qt preview application against a file or camera source."""

    app = QApplication.instance() or QApplication([])
    window = MainWindow(refresh_fps=refresh_fps)
    project_root = Path(__file__).resolve().parent.parent
    worker = ProcessingWorker(config=config, source=source, project_root=project_root)
    thread = QThread()
    worker.moveToThread(thread)

    worker.frame_ready.connect(
        lambda payload: window.set_latest_model(preview_model_from_payload(payload))
    )
    worker.error.connect(lambda message: window.statusBar().showMessage(f"error: {message}", 8000))
    worker.status.connect(lambda message: window.statusBar().showMessage(message, 5000))
    window.request_quit.connect(worker.request_stop)
    window.toggle_overlay.connect(worker.set_overlay_enabled)
    thread.started.connect(worker.run)
    worker.finished.connect(thread.quit)
    worker.finished.connect(worker.deleteLater)
    thread.finished.connect(thread.deleteLater)

    thread.start()
    window.show()
    exit_code = app.exec()
    worker.request_stop()
    thread.quit()
    thread.wait(5000)
    return exit_code


def _create_dataset_writers(config: RuntimeConfig, session_manager: SessionManager) -> DatasetWriters:
    return DatasetWriters(
        video_writer=VideoWriter(
            path=session_manager.paths.video_path,
            fps=config.video_fps,
            frame_size=(config.frame_width, config.frame_height),
        ) if config.save_video else None,
        frames_writer=JSONLWriter(session_manager.paths.frames_jsonl_path) if config.save_frames_jsonl else None,
        tracks_writer=JSONLWriter(session_manager.paths.tracks_jsonl_path) if config.save_tracks_jsonl else None,
        events_writer=JSONLWriter(session_manager.paths.events_jsonl_path) if config.enable_event_parser else None,
        utterances_writer=JSONLWriter(session_manager.paths.utterances_jsonl_path) if config.enable_utterances and config.enable_utterance_writer else None,
        utterance_alignment_writer=JSONLWriter(session_manager.paths.utterance_alignment_jsonl_path) if config.enable_utterances and config.enable_utterance_writer else None,
        relations_writer=JSONLWriter(session_manager.paths.relations_jsonl_path) if config.enable_relations else None,
        actions_writer=JSONLWriter(session_manager.paths.actions_jsonl_path) if config.enable_actions else None,
        reasoning_writer=JSONLWriter(session_manager.paths.reasoning_jsonl_path) if config.enable_reasoning else None,
        hand_tracks_writer=JSONLWriter(session_manager.paths.hand_tracks_jsonl_path) if config.enable_hand_pose else None,
        hand_keypoints_writer=JSONLWriter(session_manager.paths.hand_keypoints_jsonl_path) if config.enable_hand_pose else None,
        hand_object_contact_writer=JSONLWriter(session_manager.paths.hand_object_contact_jsonl_path) if config.enable_hand_pose else None,
    )


def _utterance_records_as_dicts(utterance_writer: UtteranceWriter | None) -> list[dict[str, Any]]:
    if utterance_writer is None:
        return []
    return [
        {
            "utterance_id": item.utterance_id,
            "start_time_ms": item.start_time_ms,
            "end_time_ms": item.end_time_ms,
            "raw_text": item.raw_text,
            "asr_text": item.asr_text,
        }
        for item in utterance_writer.records()
    ]
