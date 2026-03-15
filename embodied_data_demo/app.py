# LEGACY FROZEN, NO NEW FEATURES.
"""Application entry point for collection and review modes."""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from time import sleep
from typing import Any

import cv2
import yaml

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parent.parent))


def _load_local_env_file() -> None:
    """Load simple KEY=VALUE pairs from the project `.env` file."""

    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.exists():
        return

    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip("\"'")
            if key and key not in os.environ:
                os.environ[key] = value
    except OSError as exc:
        raise RuntimeError(f"Failed to load .env file: {env_path}") from exc


_load_local_env_file()

from embodied_data_demo.actions.action_builder import ActionBuilder
from embodied_data_demo.camera.reader_worker import CameraReaderWorker
from embodied_data_demo.camera.stream import CameraOpenError, CameraStream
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
from embodied_data_demo.review.issue_manager import IssueManager
from embodied_data_demo.review.playback_viewer import PlaybackViewer
from embodied_data_demo.review.qa_analyzer import QAAnalyzer
from embodied_data_demo.review.session_loader import SessionLoader
from embodied_data_demo.states.state_estimator import ObjectStateEstimator
from embodied_data_demo.tracking.tracker import MultiObjectTracker, TrackerConfig
from embodied_data_demo.utils.metrics import MetricsStore
from embodied_data_demo.utils.queue_buffer import LatestFrameBuffer
from embodied_data_demo.vision.renderer import Renderer
from embodied_data_demo.vision.segmenter import YoloSegmenter


LOGGER = get_logger("embodied_data_demo.app")
WINDOW_NAME = "Embodied Data Demo"


@dataclass
class RuntimeConfig:
    """Runtime configuration loaded from YAML."""

    camera_index: int
    camera_id: str
    frame_width: int
    frame_height: int
    model_name: str
    conf_threshold: float
    iou_threshold: float
    use_mps_if_available: bool
    show_fps: bool
    video_fps: float
    buffer_maxsize: int
    enable_frame_drop: bool
    metrics_overlay: bool
    report_interval_sec: float
    artificial_inference_delay_ms: float
    enable_tracking: bool
    tracker_type: str
    track_conf_threshold: float
    track_low_threshold: float
    new_track_threshold: float
    track_buffer: int
    match_threshold: float
    fuse_score: bool
    tracker_frame_rate: int
    relink_gap_frames: int
    track_persistence: int
    min_track_length: int
    bbox_smoothing: float
    enable_dataset_writer: bool
    dataset_root: str
    save_video: bool
    save_frames_jsonl: bool
    save_tracks_jsonl: bool
    enable_object_state: bool
    enable_event_parser: bool
    event_history_size: int
    min_event_duration_frames: int
    approach_distance_threshold: float
    contact_iou_threshold: float
    contact_center_distance_threshold: float
    enable_pick_place_rules: bool
    exit_absence_frames: int
    event_stabilization_enable: bool
    event_stabilization_enter_min_persist_frames: int
    event_stabilization_exit_min_missing_frames: int
    event_stabilization_contact_min_frames: int
    event_stabilization_separate_min_frames: int
    event_stabilization_id_switch_merge_window_frames: int
    event_stabilization_id_switch_center_distance_px: float
    event_stabilization_id_switch_iou_threshold: float
    event_stabilization_suppress_flicker_events: bool
    enable_utterances: bool
    utterance_input_mode: str
    utterance_mock_file: str | None
    utterance_language: str
    utterance_speaker: str
    enable_utterance_writer: bool
    enable_relations: bool
    enable_actions: bool
    enable_reasoning: bool
    reasoning_mode: str
    llm_provider: str
    llm_model: str
    reasoning_window_ms: float
    alignment_time_window_ms: float
    action_overlap_threshold_ms: float
    event_overlap_threshold_ms: float
    mock_utterances: list[dict[str, Any]]
    enable_hand_pose: bool
    hand_max_num_hands: int
    hand_min_detection_confidence: float
    hand_min_tracking_confidence: float
    hand_handedness_stability_threshold: float
    hand_contact_near_threshold_px: float
    hand_contact_probable_threshold_px: float
    hand_contact_sustained_frames: int


def _config_path() -> Path:
    return Path(__file__).resolve().parent / "configs" / "runtime.yaml"


def load_config(config_path: Path) -> RuntimeConfig:
    """Load and validate runtime config from YAML."""

    if not config_path.exists():
        raise FileNotFoundError(f"Runtime config not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        raw_config = yaml.safe_load(file) or {}

    required_keys = {
        "camera_index",
        "frame_width",
        "frame_height",
        "model_name",
        "conf_threshold",
        "iou_threshold",
        "use_mps_if_available",
        "show_fps",
        "buffer_maxsize",
        "enable_frame_drop",
        "metrics_overlay",
        "report_interval_sec",
        "enable_tracking",
        "tracker_type",
        "track_conf_threshold",
        "track_buffer",
        "match_threshold",
        "enable_dataset_writer",
        "dataset_root",
        "save_video",
        "save_frames_jsonl",
        "save_tracks_jsonl",
        "enable_object_state",
        "enable_event_parser",
        "event_history_size",
        "min_event_duration_frames",
        "approach_distance_threshold",
        "contact_iou_threshold",
        "contact_center_distance_threshold",
        "enable_pick_place_rules",
        "enable_utterances",
        "utterance_input_mode",
        "utterance_language",
        "enable_relations",
        "enable_actions",
        "enable_reasoning",
        "reasoning_mode",
        "llm_provider",
        "llm_model",
        "reasoning_window_ms",
    }
    missing_keys = required_keys - set(raw_config.keys())
    if missing_keys:
        missing = ", ".join(sorted(missing_keys))
        raise KeyError(f"Missing required config keys in {config_path}: {missing}")

    stabilization_config = raw_config.get("event_stabilization", {}) or {}
    if not isinstance(stabilization_config, dict):
        raise ValueError("Config key 'event_stabilization' must be a mapping.")
    if str(raw_config["reasoning_mode"]) not in {"mock", "llm"}:
        raise ValueError("Config key 'reasoning_mode' must be 'mock' or 'llm'.")

    return RuntimeConfig(
        camera_index=int(raw_config["camera_index"]),
        camera_id=str(raw_config.get("camera_id", "cam_front")),
        frame_width=int(raw_config["frame_width"]),
        frame_height=int(raw_config["frame_height"]),
        model_name=str(raw_config["model_name"]),
        conf_threshold=float(raw_config["conf_threshold"]),
        iou_threshold=float(raw_config["iou_threshold"]),
        use_mps_if_available=bool(raw_config["use_mps_if_available"]),
        show_fps=bool(raw_config["show_fps"]),
        video_fps=float(raw_config.get("video_fps", raw_config.get("tracker_frame_rate", 30))),
        buffer_maxsize=int(raw_config["buffer_maxsize"]),
        enable_frame_drop=bool(raw_config["enable_frame_drop"]),
        metrics_overlay=bool(raw_config["metrics_overlay"]),
        report_interval_sec=float(raw_config["report_interval_sec"]),
        artificial_inference_delay_ms=float(raw_config.get("artificial_inference_delay_ms", 0.0)),
        enable_tracking=bool(raw_config["enable_tracking"]),
        tracker_type=str(raw_config["tracker_type"]),
        track_conf_threshold=float(raw_config["track_conf_threshold"]),
        track_low_threshold=float(raw_config.get("track_low_threshold", 0.1)),
        new_track_threshold=float(
            raw_config.get("new_track_threshold", raw_config["track_conf_threshold"])
        ),
        track_buffer=int(raw_config["track_buffer"]),
        match_threshold=float(raw_config["match_threshold"]),
        fuse_score=bool(raw_config.get("fuse_score", True)),
        tracker_frame_rate=int(raw_config.get("tracker_frame_rate", 30)),
        relink_gap_frames=int(raw_config.get("relink_gap_frames", 5)),
        track_persistence=int(raw_config.get("track_persistence", raw_config["track_buffer"])),
        min_track_length=int(raw_config.get("min_track_length", 2)),
        bbox_smoothing=float(raw_config.get("bbox_smoothing", 0.35)),
        enable_dataset_writer=bool(raw_config["enable_dataset_writer"]),
        dataset_root=str(raw_config["dataset_root"]),
        save_video=bool(raw_config["save_video"]),
        save_frames_jsonl=bool(raw_config["save_frames_jsonl"]),
        save_tracks_jsonl=bool(raw_config["save_tracks_jsonl"]),
        enable_object_state=bool(raw_config["enable_object_state"]),
        enable_event_parser=bool(raw_config["enable_event_parser"]),
        event_history_size=int(raw_config["event_history_size"]),
        min_event_duration_frames=int(raw_config["min_event_duration_frames"]),
        approach_distance_threshold=float(raw_config["approach_distance_threshold"]),
        contact_iou_threshold=float(raw_config["contact_iou_threshold"]),
        contact_center_distance_threshold=float(raw_config["contact_center_distance_threshold"]),
        enable_pick_place_rules=bool(raw_config["enable_pick_place_rules"]),
        exit_absence_frames=int(
            raw_config.get("exit_absence_frames", raw_config["min_event_duration_frames"])
        ),
        event_stabilization_enable=bool(stabilization_config.get("enable", True)),
        event_stabilization_enter_min_persist_frames=int(
            stabilization_config.get("enter_min_persist_frames", 3)
        ),
        event_stabilization_exit_min_missing_frames=int(
            stabilization_config.get("exit_min_missing_frames", 4)
        ),
        event_stabilization_contact_min_frames=int(
            stabilization_config.get("contact_min_frames", 2)
        ),
        event_stabilization_separate_min_frames=int(
            stabilization_config.get("separate_min_frames", 2)
        ),
        event_stabilization_id_switch_merge_window_frames=int(
            stabilization_config.get("id_switch_merge_window_frames", 5)
        ),
        event_stabilization_id_switch_center_distance_px=float(
            stabilization_config.get("id_switch_center_distance_px", 80.0)
        ),
        event_stabilization_id_switch_iou_threshold=float(
            stabilization_config.get("id_switch_iou_threshold", 0.3)
        ),
        event_stabilization_suppress_flicker_events=bool(
            stabilization_config.get("suppress_flicker_events", True)
        ),
        enable_utterances=bool(raw_config["enable_utterances"]),
        utterance_input_mode=str(raw_config["utterance_input_mode"]),
        utterance_mock_file=(
            None if raw_config.get("utterance_mock_file") in (None, "", "null") else str(raw_config.get("utterance_mock_file"))
        ),
        utterance_language=str(raw_config["utterance_language"]),
        utterance_speaker=str(raw_config.get("utterance_speaker", "user")),
        enable_utterance_writer=bool(
            raw_config.get("enable_utterance_writer", raw_config["enable_utterances"])
        ),
        enable_relations=bool(raw_config["enable_relations"]),
        enable_actions=bool(raw_config["enable_actions"]),
        enable_reasoning=bool(raw_config["enable_reasoning"]),
        reasoning_mode=str(raw_config["reasoning_mode"]),
        llm_provider=str(raw_config["llm_provider"]),
        llm_model=str(raw_config["llm_model"]),
        reasoning_window_ms=float(raw_config["reasoning_window_ms"]),
        alignment_time_window_ms=float(raw_config.get("alignment_time_window_ms", raw_config["reasoning_window_ms"])),
        action_overlap_threshold_ms=float(raw_config.get("action_overlap_threshold_ms", 0.0)),
        event_overlap_threshold_ms=float(raw_config.get("event_overlap_threshold_ms", 0.0)),
        mock_utterances=list(raw_config.get("mock_utterances", []) or []),
        enable_hand_pose=bool(raw_config.get("enable_hand_pose", False)),
        hand_max_num_hands=int(raw_config.get("hand_max_num_hands", 2)),
        hand_min_detection_confidence=float(raw_config.get("hand_min_detection_confidence", 0.45)),
        hand_min_tracking_confidence=float(raw_config.get("hand_min_tracking_confidence", 0.45)),
        hand_handedness_stability_threshold=float(
            raw_config.get("hand_handedness_stability_threshold", 0.8)
        ),
        hand_contact_near_threshold_px=float(raw_config.get("hand_contact_near_threshold_px", 100.0)),
        hand_contact_probable_threshold_px=float(
            raw_config.get("hand_contact_probable_threshold_px", 55.0)
        ),
        hand_contact_sustained_frames=int(raw_config.get("hand_contact_sustained_frames", 4)),
    )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for collect/review modes."""

    parser = argparse.ArgumentParser(description="Embodied data collection and review tool")
    parser.add_argument(
        "--mode",
        choices=("collect", "review"),
        default="collect",
        help="Run live collection or review a saved session.",
    )
    parser.add_argument(
        "--session",
        type=str,
        default="",
        help="Session path for review mode, e.g. dataset/sessions/session_0001",
    )
    parser.add_argument(
        "--skip-viewer",
        action="store_true",
        help="In review mode, generate qa_report.json without opening the interactive viewer.",
    )
    return parser.parse_args()


def run_collect() -> int:
    """Boot the live camera, model, and data collection loop."""

    config = load_config(_config_path())
    device = get_best_device(config.use_mps_if_available)
    project_root = Path(__file__).resolve().parent.parent
    run_status = "completed"
    return_code = 0
    session_path: Path | None = None
    camera: CameraStream | None = None
    metrics: MetricsStore | None = None
    tracker: MultiObjectTracker | None = None
    state_estimator: ObjectStateEstimator | None = None
    session_manager: SessionManager | None = None
    dataset_writers: DatasetWriters | None = None
    track_aggregator: TrackAggregator | None = None
    event_parser: EventParser | None = None
    event_stabilizer: EventStabilizer | None = None
    relation_builder: RelationBuilder | None = None
    action_builder: ActionBuilder | None = None
    alignment_engine: AlignmentEngine | None = None
    context_builder: ContextBuilder | None = None
    utterance_input: UtteranceInput | None = None
    utterance_writer: UtteranceWriter | None = None
    reasoning_builder: ReasoningBuilder | None = None
    hand_pose_detector: HandPoseDetector | None = None
    hand_contact_proxy: HandContactProxy | None = None
    pipeline: RealtimePipeline | None = None
    reader_worker: CameraReaderWorker | None = None

    try:
        camera = CameraStream(
            camera_index=config.camera_index,
            frame_width=config.frame_width,
            frame_height=config.frame_height,
        )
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
                    id_switch_merge_window_frames=(
                        config.event_stabilization_id_switch_merge_window_frames
                    ),
                    id_switch_center_distance_px=(
                        config.event_stabilization_id_switch_center_distance_px
                    ),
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
                    enable_hand_pose=config.enable_hand_pose,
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
        renderer = Renderer(
            show_fps=config.show_fps,
            metrics_overlay=config.metrics_overlay,
        )
        if config.enable_dataset_writer:
            dataset_root = Path(config.dataset_root)
            if not dataset_root.is_absolute():
                dataset_root = (project_root / dataset_root).resolve()

            session_manager = SessionManager(
                dataset_root=dataset_root,
                camera_id=config.camera_id,
                model_name=config.model_name,
                tracker_type=config.tracker_type,
                device=device,
                resolution=(config.frame_width, config.frame_height),
                default_fps=config.video_fps,
            )
            video_writer = None
            frames_writer = None
            tracks_writer = None
            events_writer = None
            utterances_writer = None
            utterance_alignment_writer = None
            relations_writer = None
            actions_writer = None
            reasoning_writer = None
            hand_tracks_writer = None
            hand_keypoints_writer = None
            hand_object_contact_writer = None
            try:
                if config.save_video:
                    video_writer = VideoWriter(
                        path=session_manager.paths.video_path,
                        fps=config.video_fps,
                        frame_size=(config.frame_width, config.frame_height),
                    )
                if config.save_frames_jsonl:
                    frames_writer = JSONLWriter(session_manager.paths.frames_jsonl_path)
                if config.save_tracks_jsonl:
                    tracks_writer = JSONLWriter(session_manager.paths.tracks_jsonl_path)
                if config.enable_event_parser:
                    events_writer = JSONLWriter(session_manager.paths.events_jsonl_path)
                if config.enable_utterances and config.enable_utterance_writer:
                    utterances_writer = JSONLWriter(session_manager.paths.utterances_jsonl_path)
                    utterance_alignment_writer = JSONLWriter(
                        session_manager.paths.utterance_alignment_jsonl_path
                    )
                if config.enable_relations:
                    relations_writer = JSONLWriter(session_manager.paths.relations_jsonl_path)
                if config.enable_actions:
                    actions_writer = JSONLWriter(session_manager.paths.actions_jsonl_path)
                if config.enable_reasoning:
                    reasoning_writer = JSONLWriter(session_manager.paths.reasoning_jsonl_path)
                if config.enable_hand_pose:
                    hand_tracks_writer = JSONLWriter(session_manager.paths.hand_tracks_jsonl_path)
                    hand_keypoints_writer = JSONLWriter(session_manager.paths.hand_keypoints_jsonl_path)
                    hand_object_contact_writer = JSONLWriter(
                        session_manager.paths.hand_object_contact_jsonl_path
                    )
            except Exception:
                if video_writer is not None:
                    video_writer.close()
                if frames_writer is not None:
                    frames_writer.close()
                if tracks_writer is not None:
                    tracks_writer.close()
                if events_writer is not None:
                    events_writer.close()
                if utterances_writer is not None:
                    utterances_writer.close()
                if utterance_alignment_writer is not None:
                    utterance_alignment_writer.close()
                if relations_writer is not None:
                    relations_writer.close()
                if actions_writer is not None:
                    actions_writer.close()
                if reasoning_writer is not None:
                    reasoning_writer.close()
                if hand_tracks_writer is not None:
                    hand_tracks_writer.close()
                if hand_keypoints_writer is not None:
                    hand_keypoints_writer.close()
                if hand_object_contact_writer is not None:
                    hand_object_contact_writer.close()
                raise

            dataset_writers = DatasetWriters(
                video_writer=video_writer,
                frames_writer=frames_writer,
                tracks_writer=tracks_writer,
                events_writer=events_writer,
                utterances_writer=utterances_writer,
                utterance_alignment_writer=utterance_alignment_writer,
                relations_writer=relations_writer,
                actions_writer=actions_writer,
                reasoning_writer=reasoning_writer,
                hand_tracks_writer=hand_tracks_writer,
                hand_keypoints_writer=hand_keypoints_writer,
                hand_object_contact_writer=hand_object_contact_writer,
            )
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
                else:
                    raise ValueError(
                        "utterance_input_mode must be one of: manual, mock, asr_placeholder"
                    )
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
        reader_worker = CameraReaderWorker(
            camera=camera,
            buffer=buffer,
            metrics=metrics,
        )
        camera.open()
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        reader_worker.start()

        while True:
            if reader_worker.last_error is not None:
                raise RuntimeError(f"Reader worker failed: {reader_worker.last_error}")

            annotated = pipeline.process_latest_frame(device=device)
            if (
                utterance_input is not None
                and utterance_writer is not None
                and session_manager is not None
            ):
                new_utterances = utterance_input.get_new_utterances(
                    session_manager.to_session_timestamp_ms
                )
                if new_utterances:
                    utterance_writer.write_batch(new_utterances)
            if annotated is not None:
                cv2.imshow(WINDOW_NAME, annotated)
            else:
                sleep(0.001)

            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    except (CameraOpenError, FileNotFoundError, KeyError, RuntimeError, ValueError) as exc:
        LOGGER.error("application error: %s", exc)
        run_status = "failed"
        return_code = 1
    except Exception as exc:  # pragma: no cover
        LOGGER.exception("unexpected application failure: %s", exc)
        run_status = "failed"
        return_code = 1
    finally:
        if reader_worker is not None:
            reader_worker.stop()
            if reader_worker.is_alive():
                reader_worker.join(timeout=2.0)
            if reader_worker.is_alive():
                LOGGER.warning("reader worker did not stop within timeout")
        if utterance_input is not None:
            utterance_input.stop()
        if utterance_writer is not None:
            utterance_writer.flush()
        if (
            session_manager is not None
            and dataset_writers is not None
            and utterance_writer is not None
        ):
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
        else:
            if dataset_writers is not None:
                dataset_writers.close()
            if state_estimator is not None:
                state_estimator.reset()
            if event_parser is not None:
                event_parser.reset()
            if event_stabilizer is not None:
                event_stabilizer.reset()
            if hand_contact_proxy is not None:
                hand_contact_proxy.reset()
            if hand_pose_detector is not None:
                hand_pose_detector.close()
            if session_manager is not None:
                fallback_fps = config.video_fps
                if metrics is not None:
                    metrics_snapshot = metrics.snapshot()
                    if metrics_snapshot.render_fps > 0.0:
                        fallback_fps = metrics_snapshot.render_fps
                    elif metrics_snapshot.capture_fps > 0.0:
                        fallback_fps = metrics_snapshot.capture_fps
                session_manager.finalize(
                    status=run_status,
                    fps=fallback_fps,
                    event_stabilization_summary=(
                        event_stabilizer.summary() if event_stabilizer is not None else None
                    ),
                )
                session_path = session_manager.paths.session_dir
        if tracker is not None:
            tracker.reset()
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()
        if session_path is not None:
            LOGGER.info("session saved to: %s", session_path)

    return return_code


def run_review(session_path: str | Path, skip_viewer: bool = False) -> int:
    """Run local review mode on an existing saved session."""

    try:
        session = SessionLoader(session_path).load()
        qa_report_path = QAAnalyzer().write_report(session)
        LOGGER.info("qa report written: %s", qa_report_path)
        issue_manager = IssueManager(session)
        if not skip_viewer:
            PlaybackViewer(session, issue_manager).run()
        return 0
    except (FileNotFoundError, NotADirectoryError, KeyError, ValueError, RuntimeError) as exc:
        LOGGER.error("review error: %s", exc)
        return 1
    except Exception as exc:  # pragma: no cover
        LOGGER.exception("unexpected review failure: %s", exc)
        return 1


def main() -> None:
    """CLI entry point for collection and review modes."""

    args = parse_args()
    if args.mode == "review":
        if not args.session:
            raise SystemExit("Review mode requires --session <path>.")
        raise SystemExit(run_review(args.session, skip_viewer=args.skip_viewer))
    raise SystemExit(run_collect())


if __name__ == "__main__":
    main()
