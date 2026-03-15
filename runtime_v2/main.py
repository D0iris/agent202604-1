"""Entry point for the runtime_v2 recorder-first collection controller."""

from __future__ import annotations

import argparse
import threading
from pathlib import Path
from time import sleep

from runtime_v2.capture.audio_capture import AudioCaptureWorker
from runtime_v2.capture.video_capture import VideoCaptureWorker
from runtime_v2.events.aggregation_worker import EventAggregationWorker
from runtime_v2.events.event_aggregator import EventAggregator
from runtime_v2.feedback.feedback_worker import FeedbackWorker
from runtime_v2.guidance.guidance_manager import GuidanceManager
from runtime_v2.guidance.llm_responder import LLMResponder, LLMResponderConfig
from runtime_v2.guidance.template_responder import TemplateResponder
from runtime_v2.metrics.metrics_logger import MetricsLogger
from runtime_v2.perception.asr_worker import ASRWorker
from runtime_v2.perception.detector_worker import DetectorWorker
from runtime_v2.perception.hand_worker import HandWorker
from runtime_v2.preview.preview_window import RuntimePreviewWindow
from runtime_v2.quality.quality_worker import QualityWorker
from runtime_v2.queues.queue_factory import QueueFactory
from runtime_v2.recorder.audio_recorder import AudioRecorderWorker
from runtime_v2.recorder.video_recorder import VideoRecorderWorker
from runtime_v2.rules.rule_engine import RuleEngine
from runtime_v2.rules.task_rail_worker import TaskRailWorker
from runtime_v2.state.session_state import SessionState
from runtime_v2.tasking.target_object_tracker import TargetObjectTracker
from runtime_v2.tasking.task_profiles import get_task_profile
from shared.config import load_yaml_config
from shared.env import load_env_file
from shared.local_whisper_asr import LocalWhisperASR, LocalWhisperASRConfig
from shared.logging import get_logger
from shared.session_store import SessionStore
from shared.transcript_input import TranscriptInput
from shared.vision import DetectorSettings, HandDetectorSettings, HandPresenceDetector, YoloDetector
from shared.writers import JSONLWriter, OpenCVVideoWriter, WaveAudioWriter


LOGGER = get_logger("runtime_v2.main")


def resolve_whisper_device(requested_device: str) -> str:
    """Pick a practical Whisper device for the local machine."""

    if requested_device != "auto":
        return requested_device
    try:
        import torch
    except Exception:
        return "cpu"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run runtime_v2 collection controller.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "runtime_v2.yaml",
        help="Path to runtime_v2 YAML config.",
    )
    parser.add_argument(
        "--duration-sec",
        type=float,
        default=None,
        help="Optional override for run duration in seconds.",
    )
    return parser.parse_args()


def main() -> int:
    load_env_file(Path(__file__).resolve().parents[1] / ".env")
    args = parse_args()
    config = load_yaml_config(args.config)
    stop_event = threading.Event()
    task_id = str(config.get("task", {}).get("id", "pick_cup"))
    task_profile = get_task_profile(task_id)

    source_id = str(config["video"].get("source_id", "cam_front"))
    session_store = SessionStore(
        dataset_root=str(config["storage"].get("dataset_root", "dataset_v2")),
        session_prefix=str(config["storage"].get("session_prefix", "runtime_v2")),
        source_id=source_id,
    )
    queues = QueueFactory.create(config)

    observation_writer = JSONLWriter(session_store.paths.observation_log_path)
    event_writer = JSONLWriter(session_store.paths.event_log_path)
    narration_writer = JSONLWriter(session_store.paths.narration_log_path)
    feedback_writer = JSONLWriter(session_store.paths.feedback_log_path)
    health_writer = JSONLWriter(session_store.paths.health_log_path)

    metrics = MetricsLogger(
        interval_sec=float(config.get("metrics", {}).get("interval_sec", 2.0)),
        stop_event=stop_event,
        now_ms=session_store.clock.now_ms,
        session_id=session_store.session_id,
        health_writer=health_writer,
    )

    transcript_mode = str(config["audio"].get("transcript_mode", "disabled"))
    transcript_input = TranscriptInput(
        mode=transcript_mode if transcript_mode in {"manual", "mock"} else "disabled",
        language=str(config["audio"].get("language", "zh-CN")),
        clock_ms=session_store.clock.now_ms,
        mock_file=config["audio"].get("transcript_file"),
        inline_items=list(config["audio"].get("mock_transcripts", []) or []),
    )
    local_whisper_asr = None
    if transcript_mode == "local_whisper":
        local_whisper_asr = LocalWhisperASR(
            LocalWhisperASRConfig(
                language=str(config["audio"].get("language", "zh-CN")),
                whisper_model_name=str(config["audio"].get("whisper_model", "tiny")),
                whisper_device=resolve_whisper_device(str(config["audio"].get("whisper_device", "auto"))),
                vad_threshold=float(config["audio"].get("vad_threshold", 0.015)),
                silence_duration_sec=float(config["audio"].get("silence_duration_sec", 0.8)),
                min_speech_duration_sec=float(config["audio"].get("min_speech_duration_sec", 0.35)),
            )
        )

    detector = YoloDetector(
        DetectorSettings(
            enabled=bool(config["detector"].get("enabled", True)),
            model_name=str(config["detector"].get("model_name", "yolo11s-seg.pt")),
            device=str(config["detector"].get("device", "cpu")),
            conf_threshold=float(config["detector"].get("conf_threshold", 0.35)),
            iou_threshold=float(config["detector"].get("iou_threshold", 0.45)),
        )
    )
    hand_detector = HandPresenceDetector(
        HandDetectorSettings(
            enabled=bool(config["hand"].get("enabled", True)),
            max_num_hands=int(config["hand"].get("max_num_hands", 2)),
            min_detection_confidence=float(config["hand"].get("min_detection_confidence", 0.5)),
            min_tracking_confidence=float(config["hand"].get("min_tracking_confidence", 0.5)),
        )
    )

    session_store.write_runtime_manifest(
        task_id=task_id,
        config_snapshot=config,
        model_settings={
            "detector_model": str(config["detector"].get("model_name", "")),
            "whisper_model": str(config["audio"].get("whisper_model", "")),
            "llm_model": str(config.get("llm", {}).get("model", "")),
        },
    )

    video_writer = OpenCVVideoWriter(
        session_store.paths.video_path,
        fps=float(config["video"].get("record_fps", config["video"].get("playback_fps", 15))),
        frame_size=(int(config["video"].get("frame_width", 1280)), int(config["video"].get("frame_height", 720))),
    )
    audio_writer = WaveAudioWriter(
        session_store.paths.audio_path,
        sample_rate=int(config["audio"].get("sample_rate", 16000)),
        channels=int(config["audio"].get("channels", 1)),
    )

    runtime_state = SessionState.for_task(task_id, recording_status="recording")
    guidance_state = SessionState.for_task(task_id, recording_status="recording")

    video_capture = VideoCaptureWorker(
        source=str(config["video"].get("source", "0")),
        source_id=source_id,
        frame_width=int(config["video"].get("frame_width", 1280)),
        frame_height=int(config["video"].get("frame_height", 720)),
        detector_queue=queues.detector_frame_queue,
        hand_queue=queues.hand_frame_queue,
        quality_queue=queues.quality_frame_queue,
        preview_frame_queue=queues.preview_frame_queue,
        recorder_queue=queues.video_recorder_queue,
        metrics=metrics,
        stop_event=stop_event,
        clock=session_store.clock,
        playback_fps=float(config["video"].get("playback_fps", 15.0)),
    )
    audio_capture = AudioCaptureWorker(
        source_mode=str(config["audio"].get("source_mode", "mock")),
        source_id=source_id,
        sample_rate=int(config["audio"].get("sample_rate", 16000)),
        channels=int(config["audio"].get("channels", 1)),
        chunk_ms=int(config["audio"].get("chunk_ms", 500)),
        asr_queue=queues.asr_audio_queue,
        quality_audio_queue=queues.quality_audio_queue,
        recorder_queue=queues.audio_recorder_queue,
        metrics=metrics,
        stop_event=stop_event,
        clock=session_store.clock,
    )
    video_recorder = VideoRecorderWorker(
        recorder_queue=queues.video_recorder_queue,
        writer=video_writer,
        metrics=metrics,
        stop_event=stop_event,
        now_ms=session_store.clock.now_ms,
    )
    audio_recorder = AudioRecorderWorker(
        recorder_queue=queues.audio_recorder_queue,
        writer=audio_writer,
        metrics=metrics,
        stop_event=stop_event,
        now_ms=session_store.clock.now_ms,
    )
    detector_worker = DetectorWorker(
        frame_queue=queues.detector_frame_queue,
        result_queue=queues.detector_result_queue,
        detector=detector,
        task_profile=task_profile,
        metrics=metrics,
        stop_event=stop_event,
        max_fps=float(config.get("perception", {}).get("detector_fps", config.get("perception", {}).get("max_fps", 4.0))),
    )
    hand_worker = HandWorker(
        frame_queue=queues.hand_frame_queue,
        result_queue=queues.hand_result_queue,
        hand_detector=hand_detector,
        latest_detector_observation=detector_worker.latest_observation,
        metrics=metrics,
        stop_event=stop_event,
        max_fps=float(config.get("perception", {}).get("hand_fps", 6.0)),
    )
    asr_worker = ASRWorker(
        audio_queue=queues.asr_audio_queue,
        result_queue=queues.asr_result_queue,
        transcript_input=transcript_input,
        local_whisper_asr=local_whisper_asr,
        metrics=metrics,
        narration_writer=narration_writer,
        stop_event=stop_event,
        now_ms=session_store.clock.now_ms,
        session_id=session_store.session_id,
    )
    quality_worker = QualityWorker(
        frame_queue=queues.quality_frame_queue,
        audio_queue=queues.quality_audio_queue,
        state_queue=queues.quality_state_queue,
        latest_detector_observation=detector_worker.latest_observation,
        latest_hand_observation=hand_worker.latest_observation,
        metrics=metrics,
        stop_event=stop_event,
        sample_fps=float(config.get("quality", {}).get("quality_check_fps", 5.0)),
        window_ms=int(config.get("quality", {}).get("window_ms", 2000)),
        recovery_window_ms=int(config.get("quality", {}).get("recovery_window_ms", 1000)),
    )
    task_rail_worker = TaskRailWorker(
        detector_queue=queues.detector_result_queue,
        hand_queue=queues.hand_result_queue,
        asr_queue=queues.asr_result_queue,
        quality_queue=queues.quality_state_queue,
        preview_frame_queue=queues.preview_frame_queue,
        assessment_queue=queues.rail_assessment_queue,
        tracker=TargetObjectTracker(),
        rule_engine=RuleEngine(
            focus_missing_window_ms=int(config.get("rules", {}).get("focus_missing_window_ms", 4000)),
            hand_missing_window_ms=int(config.get("rules", {}).get("hand_missing_window_ms", 3000)),
            narration_sparse_window_ms=int(config.get("rules", {}).get("narration_sparse_window_ms", 12000)),
            drift_window_ms=int(config.get("rules", {}).get("drift_window_ms", 6000)),
        ),
        state=runtime_state,
        metrics=metrics,
        observation_writer=observation_writer,
        stop_event=stop_event,
        session_id=session_store.session_id,
        asr_state_getter=asr_worker.snapshot,
        evaluation_interval_ms=int(config.get("runtime", {}).get("assessment_interval_ms", 1000)),
        preview_queue=queues.preview_queue if bool(config.get("preview", {}).get("enabled", False)) else None,
    )
    event_aggregation_worker = EventAggregationWorker(
        assessment_queue=queues.rail_assessment_queue,
        event_queue=queues.event_queue,
        aggregator=EventAggregator(
            dedupe_window_ms=int(config.get("runtime", {}).get("event_dedupe_window_ms", 4000)),
            default_ttl_ms=int(config.get("runtime", {}).get("event_ttl_ms", 6000)),
        ),
        metrics=metrics,
        event_writer=event_writer,
        stop_event=stop_event,
        session_id=session_store.session_id,
    )
    guidance_manager = GuidanceManager(
        event_queue=queues.event_queue,
        feedback_queue=queues.feedback_queue,
        llm_request_queue=queues.llm_request_queue,
        template_responder=TemplateResponder(),
        metrics=metrics,
        state=guidance_state,
        stop_event=stop_event,
        now_ms=session_store.clock.now_ms,
        quality_cooldown_ms=int(config.get("guidance", {}).get("quality_cooldown_ms", 8000)),
        task_cooldown_ms=int(config.get("guidance", {}).get("task_cooldown_ms", 10000)),
        narration_cooldown_ms=int(config.get("guidance", {}).get("narration_cooldown_ms", 15000)),
        llm_enabled=bool(config.get("llm", {}).get("enabled", False)),
    )
    llm_responder = LLMResponder(
        config=LLMResponderConfig(
            enabled=bool(config.get("llm", {}).get("enabled", False)),
            mode=str(config.get("llm", {}).get("mode", "mock")),
            provider=str(config.get("llm", {}).get("provider", "deepseek")),
            model=str(config.get("llm", {}).get("model", "deepseek-chat")),
            api_key_env=str(config.get("llm", {}).get("api_key_env", "DEEPSEEK_API_KEY")),
            base_url=str(config.get("llm", {}).get("base_url", "https://api.deepseek.com/chat/completions")),
            timeout_sec=min(float(config.get("llm", {}).get("timeout_sec", 4.0)), 4.0),
            max_tokens=int(config.get("llm", {}).get("max_tokens", 120)),
            use_mock_on_failure=bool(config.get("llm", {}).get("use_mock_on_failure", True)),
        ),
        llm_request_queue=queues.llm_request_queue,
        feedback_queue=queues.feedback_queue,
        metrics=metrics,
        stop_event=stop_event,
        now_ms=session_store.clock.now_ms,
    )
    feedback_worker = FeedbackWorker(
        feedback_queue=queues.feedback_queue,
        feedback_writer=feedback_writer,
        metrics=metrics,
        stop_event=stop_event,
        now_ms=session_store.clock.now_ms,
        session_id=session_store.session_id,
        preview_feedback_queue=queues.preview_feedback_queue if bool(config.get("preview", {}).get("enabled", False)) else None,
    )

    preview_window = None
    if bool(config.get("preview", {}).get("enabled", False)):
        preview_window = RuntimePreviewWindow(
            preview_queue=queues.preview_queue,
            preview_feedback_queue=queues.preview_feedback_queue,
            window_name=str(config.get("preview", {}).get("window_name", "runtime_v2 preview")),
            refresh_fps=int(config.get("preview", {}).get("refresh_fps", 8)),
        )

    workers = [
        metrics,
        video_recorder,
        audio_recorder,
        video_capture,
        audio_capture,
        detector_worker,
        hand_worker,
        asr_worker,
        quality_worker,
        task_rail_worker,
        event_aggregation_worker,
        guidance_manager,
        llm_responder,
        feedback_worker,
    ]

    status = "completed"
    asr_worker.start_engines()
    for worker in workers:
        worker.start()

    max_duration = args.duration_sec
    if max_duration is None:
        max_duration = float(config.get("runtime", {}).get("duration_sec", 15.0))

    try:
        while not stop_event.is_set():
            if preview_window is not None:
                if not preview_window.render_once():
                    status = "interrupted"
                    break
            else:
                sleep(0.2)
            if max_duration > 0 and session_store.clock.now_ms() >= max_duration * 1000.0:
                break
    except KeyboardInterrupt:
        status = "interrupted"
    except Exception:
        status = "failed"
        raise
    finally:
        stop_event.set()
        for worker in [
            video_capture,
            audio_capture,
            detector_worker,
            hand_worker,
            quality_worker,
            task_rail_worker,
            event_aggregation_worker,
            guidance_manager,
        ]:
            worker.join(timeout=2.0)
        asr_worker.stop_engines()
        asr_worker.join(timeout=5.0)
        for worker in [video_recorder, audio_recorder, metrics, llm_responder, feedback_worker]:
            worker.join(timeout=2.0)
        metrics.flush_once()
        if preview_window is not None:
            preview_window.close()
        hand_detector.close()
        video_writer.close()
        audio_writer.close()
        observation_writer.close()
        event_writer.close()
        narration_writer.close()
        feedback_writer.close()
        health_writer.close()

    session_store.finalize(
        status=status,
        extra={
            "config_path": str(args.config.resolve()),
            "health": metrics.snapshot().__dict__,
            "llm_enabled": bool(config.get("llm", {}).get("enabled", False)),
            "task_id": task_id,
            "task_profile": task_profile.task_id,
        },
    )
    LOGGER.info("runtime_v2 stopped | session=%s status=%s", session_store.session_id, status)
    return 0 if status != "failed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
