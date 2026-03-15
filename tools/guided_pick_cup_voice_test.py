# LEGACY FROZEN, NO NEW FEATURES.
"""Standalone guided voice test for a simple pick-and-move-cup task."""

from __future__ import annotations

import argparse
import json
import queue
import sys
import tempfile
import threading
import wave
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from embodied_data_demo.camera.stream import CameraOpenError, CameraStream
from embodied_data_demo.actions.guided_pick_cup_action_builder import GuidedPickCupActionBuilder
from embodied_data_demo.core.device import get_best_device
from embodied_data_demo.core.logger import get_logger
from embodied_data_demo.dataset.aggregators import TrackAggregator
from embodied_data_demo.dataset.schemas import (
    build_action_record,
    build_frame_record,
    build_hand_keypoints_record,
    build_hand_object_contact_record,
    build_hand_track_record,
)
from embodied_data_demo.dataset.session_manager import SessionManager
from embodied_data_demo.dataset.writers import JSONLWriter, VideoWriter
from embodied_data_demo.hand.contact_proxy import HandContactProxy, HandContactProxyConfig
from embodied_data_demo.hand.hand_types import HandObjectContact, HandPose
from embodied_data_demo.hand.pose_detector import HandPoseConfig, HandPoseDetector
from embodied_data_demo.language.utterance_input import UtteranceInput
from embodied_data_demo.language.utterance_types import Utterance
from embodied_data_demo.language.utterance_writer import UtteranceWriter
from embodied_data_demo.states.state_estimator import ObjectStateEstimator
from embodied_data_demo.tracking.track_types import TrackedObject
from embodied_data_demo.tracking.tracker import MultiObjectTracker, TrackerConfig
from embodied_data_demo.utils.metrics import MetricsSnapshot, MetricsStore
from embodied_data_demo.vision.segmenter import YoloSegmenter
from tools.guided_pick_cup_task_events import GuidedPickCupTaskEventBuilder


LOGGER = get_logger("embodied_data_demo.tools.guided_pick_cup_voice_test")
WINDOW_NAME = "中文语音引导测试"
FONT_CANDIDATES = (
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
)


@dataclass
class GuidedTestConfig:
    """Subset of runtime config needed by the standalone task script."""

    camera_index: int
    camera_id: str
    frame_width: int
    frame_height: int
    model_name: str
    conf_threshold: float
    iou_threshold: float
    use_mps_if_available: bool
    dataset_root: str
    video_fps: float
    enable_tracking: bool
    tracker_type: str
    track_conf_threshold: float
    track_low_threshold: float
    new_track_threshold: float
    track_buffer: int
    match_threshold: float
    fuse_score: bool
    enable_object_state: bool
    utterance_language: str
    utterance_speaker: str
    whisper_model_name: str
    guided_motion_threshold_px: float
    guided_event_persistence_frames: int
    guided_stabilization_window: int
    guided_relocated_threshold_px: float
    enable_hand_pose: bool
    hand_max_num_hands: int
    hand_min_detection_confidence: float
    hand_min_tracking_confidence: float
    hand_handedness_stability_threshold: float
    hand_contact_near_threshold_px: float
    hand_contact_probable_threshold_px: float
    hand_contact_sustained_frames: int


@dataclass
class TaskState:
    """Small local task state machine for the guided cup task."""

    task_name: str = "拿起杯子并移动"
    current_state: str = "step_1_goal"
    last_asr_text: str = "-"
    movement_threshold_px: float = 60.0
    baseline_center_xy: tuple[float, float] | None = None
    moved_distance_px: float = 0.0
    completed: bool = False
    state_history: list[str] = field(default_factory=lambda: ["step_1_goal"])

    @property
    def step_index(self) -> int:
        mapping = {
            "step_1_goal": 1,
            "step_2_action": 2,
            "step_3_result": 3,
            "completed": 3,
        }
        return mapping.get(self.current_state, 1)

    @property
    def guide_text(self) -> str:
        guide_map = {
            "step_1_goal": "说出目标：我要拿起杯子",
            "step_2_action": "执行动作：拿起并移动杯子",
            "step_3_result": "说出结果：我已经把杯子移过去了",
            "completed": "任务完成：可按 q 退出",
        }
        return guide_map.get(self.current_state, "等待中")

    def process_utterance(self, text: str) -> None:
        """Advance the task based on simple keyword matching."""

        normalized = text.strip()
        if not normalized:
            return

        self.last_asr_text = normalized
        if self.current_state == "step_1_goal":
            if any(keyword in normalized for keyword in ("拿", "取")) and "杯" in normalized:
                self._advance("step_2_action")
        elif self.current_state == "step_3_result":
            if any(keyword in normalized for keyword in ("移", "放好", "完成", "好了", "过去")):
                self._advance("completed")

    def process_visual(self, tracked_objects: list[TrackedObject]) -> None:
        """Advance the task when a cup clearly moves relative to the baseline."""

        if self.current_state != "step_2_action":
            return

        cup = _select_best_cup(tracked_objects)
        if cup is None:
            return

        current_center = _bbox_center_xy(cup.bbox_xyxy)
        if self.baseline_center_xy is None:
            self.baseline_center_xy = current_center
            return

        self.moved_distance_px = _distance_xy(self.baseline_center_xy, current_center)
        motion_state = str(cup.object_state.get("motion_state", "unknown"))
        if motion_state == "moving" and self.moved_distance_px >= self.movement_threshold_px:
            self._advance("step_3_result")

    def _advance(self, new_state: str) -> None:
        if self.current_state == new_state:
            return
        self.current_state = new_state
        self.state_history.append(new_state)
        if new_state == "step_2_action":
            self.baseline_center_xy = None
            self.moved_distance_px = 0.0
        if new_state == "completed":
            self.completed = True


@dataclass
class AudioCaptureState:
    """State for optional local audio recording in real voice mode."""

    mode: str
    mic_status: str = "空闲"
    current_audio_path: Path | None = None
    temp_audio_files: list[Path] = field(default_factory=list)
    listener: Any | None = None


class LocalWhisperListener:
    """Continuous microphone listener with simple VAD and local Whisper transcription."""

    def __init__(
        self,
        *,
        speaker: str = "user",
        language: str = "zh",
        whisper_model_name: str = "base",
        whisper_device: str = "cpu",
        sample_rate: int = 16_000,
        block_duration_sec: float = 0.2,
        vad_threshold: float = 0.015,
        silence_duration_sec: float = 0.8,
        min_speech_duration_sec: float = 0.35,
    ) -> None:
        self.speaker = speaker
        self.language = language
        self.whisper_model_name = whisper_model_name
        self.whisper_device = whisper_device
        self.sample_rate = sample_rate
        self.block_duration_sec = block_duration_sec
        self.vad_threshold = vad_threshold
        self.silence_duration_sec = silence_duration_sec
        self.min_speech_duration_sec = min_speech_duration_sec

        self._sd = None
        self._whisper_model = None
        self._stream = None
        self._transcribe_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._audio_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self._text_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self._status_lock = threading.Lock()
        self._status = "空闲"
        self._speech_active = False
        self._speech_start_monotonic_sec = 0.0
        self._speech_end_monotonic_sec = 0.0
        self._speech_chunks: list[np.ndarray] = []
        self._silence_blocks = 0
        self._temp_audio_files: list[Path] = []

    def start(self) -> None:
        """Start local microphone capture and Whisper transcription."""

        if self._stream is not None:
            return

        try:
            import sounddevice as sounddevice
            import whisper
        except ImportError as exc:
            raise RuntimeError(
                "real 模式需要本地依赖 sounddevice 和 openai-whisper。"
            ) from exc

        self._sd = sounddevice
        try:
            self._whisper_model = whisper.load_model(
                self.whisper_model_name,
                device=self.whisper_device,
            )
        except Exception as exc:
            if self.whisper_device != "cpu":
                LOGGER.warning("Whisper 在 %s 上加载失败，回退到 cpu: %s", self.whisper_device, exc)
                self.whisper_device = "cpu"
                try:
                    self._whisper_model = whisper.load_model(
                        self.whisper_model_name,
                        device=self.whisper_device,
                    )
                except Exception as cpu_exc:
                    raise RuntimeError(f"加载本地 Whisper 模型失败: {cpu_exc}") from cpu_exc
            else:
                raise RuntimeError(f"加载本地 Whisper 模型失败: {exc}") from exc

        self._transcribe_thread = threading.Thread(
            target=self._transcribe_loop,
            name="local-whisper-transcriber",
            daemon=True,
        )
        self._transcribe_thread.start()

        blocksize = int(self.sample_rate * self.block_duration_sec)
        try:
            self._stream = self._sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=blocksize,
                callback=self._audio_callback,
            )
            self._stream.start()
        except Exception as exc:
            raise RuntimeError(f"启动本地麦克风监听失败: {exc}") from exc
        self.set_status("持续收音")

    def stop(self) -> None:
        """Stop microphone capture and flush pending segments."""

        self._stop_event.set()
        self._flush_current_speech()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None
        if self._transcribe_thread is not None and self._transcribe_thread.is_alive():
            self._transcribe_thread.join(timeout=5.0)
        self.set_status("空闲")

    def get_new_utterances(
        self,
        monotonic_to_session_ms,
    ) -> list[dict[str, Any]]:
        """Drain locally transcribed utterances into writer-ready payloads."""

        utterances: list[dict[str, Any]] = []
        while True:
            try:
                item = self._text_queue.get_nowait()
            except queue.Empty:
                break
            utterances.append(
                {
                    "speaker": self.speaker,
                    "start_time_ms": monotonic_to_session_ms(item["start_monotonic_sec"]),
                    "end_time_ms": monotonic_to_session_ms(item["end_monotonic_sec"]),
                    "raw_text": item["text"],
                    "asr_text": item["text"],
                    "language": self.language,
                    "source_type": "asr_local_whisper",
                    "metadata": dict(item.get("metadata", {})),
                }
            )
        return utterances

    def status(self) -> str:
        with self._status_lock:
            return self._status

    def temp_audio_files(self) -> list[Path]:
        return list(self._temp_audio_files)

    def set_status(self, status: str) -> None:
        with self._status_lock:
            self._status = status

    def _audio_callback(self, indata, frames, _time, status) -> None:
        if status:
            LOGGER.warning("麦克风输入状态异常: %s", status)

        audio_chunk = np.asarray(indata[:, 0], dtype=np.float32).copy()
        chunk_end_sec = perf_counter()
        chunk_duration_sec = frames / float(self.sample_rate)
        chunk_start_sec = chunk_end_sec - chunk_duration_sec
        rms = float(np.sqrt(np.mean(np.square(audio_chunk)))) if audio_chunk.size else 0.0

        if not self._speech_active:
            if rms >= self.vad_threshold:
                self._speech_active = True
                self._speech_start_monotonic_sec = chunk_start_sec
                self._speech_end_monotonic_sec = chunk_end_sec
                self._speech_chunks = [audio_chunk]
                self._silence_blocks = 0
            return

        self._speech_chunks.append(audio_chunk)
        self._speech_end_monotonic_sec = chunk_end_sec
        if rms >= self.vad_threshold:
            self._silence_blocks = 0
            return

        self._silence_blocks += 1
        if self._silence_blocks * self.block_duration_sec >= self.silence_duration_sec:
            self._flush_current_speech()

    def _flush_current_speech(self) -> None:
        if not self._speech_active or not self._speech_chunks:
            self._speech_active = False
            self._speech_chunks = []
            self._silence_blocks = 0
            return

        audio = np.concatenate(self._speech_chunks).astype(np.float32)
        duration_sec = len(audio) / float(self.sample_rate)
        if duration_sec >= self.min_speech_duration_sec:
            audio_path = self._write_temp_audio(audio)
            self._audio_queue.put(
                {
                    "audio": audio,
                    "audio_path": str(audio_path),
                    "start_monotonic_sec": self._speech_start_monotonic_sec,
                    "end_monotonic_sec": self._speech_end_monotonic_sec,
                }
            )

        self._speech_active = False
        self._speech_chunks = []
        self._silence_blocks = 0

    def _write_temp_audio(self, audio: np.ndarray) -> Path:
        temp_file = tempfile.NamedTemporaryFile(
            prefix="guided_pick_cup_whisper_",
            suffix=".wav",
            delete=False,
        )
        temp_file.close()
        path = Path(temp_file.name)
        audio_int16 = np.clip(audio, -1.0, 1.0)
        audio_int16 = (audio_int16 * 32767.0).astype(np.int16)
        with wave.open(str(path), "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(self.sample_rate)
            wav_file.writeframes(audio_int16.tobytes())
        self._temp_audio_files.append(path)
        return path

    def _transcribe_loop(self) -> None:
        while not self._stop_event.is_set() or not self._audio_queue.empty():
            try:
                item = self._audio_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            try:
                self.set_status("转写中")
                result = self._whisper_model.transcribe(
                    item["audio"],
                    language=self.language.split("-")[0],
                    task="transcribe",
                    verbose=False,
                    fp16=False,
                    condition_on_previous_text=False,
                    temperature=0.0,
                )
                text = str(result.get("text", "")).strip()
                if text:
                    self._text_queue.put(
                        {
                            "text": text,
                            "start_monotonic_sec": item["start_monotonic_sec"],
                            "end_monotonic_sec": item["end_monotonic_sec"],
                            "metadata": {
                                "audio_file": item["audio_path"],
                                "whisper_model": self.whisper_model_name,
                                "whisper_device": self.whisper_device,
                            },
                        }
                    )
                    LOGGER.info("本地 Whisper 识别结果: %s", text)
            except Exception as exc:
                LOGGER.warning("本地 Whisper 转写失败: %s", exc)
            finally:
                if not self._stop_event.is_set():
                    self.set_status("持续收音")


def parse_args() -> argparse.Namespace:
    """CLI arguments for the standalone guided test."""

    parser = argparse.ArgumentParser(description="拿起杯子并移动的独立中文语音测试。")
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "embodied_data_demo" / "configs" / "runtime.yaml"),
        help="运行配置文件路径。",
    )
    parser.add_argument(
        "--voice-mode",
        choices=("mock", "real"),
        default="mock",
        help="mock 文本输入，或本地 Whisper 持续收音转写。",
    )
    parser.add_argument(
        "--dataset-root",
        default=None,
        help="覆盖数据集根目录，默认使用 runtime.yaml 里的 dataset_root。",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=None,
        help="覆盖摄像头索引。",
    )
    parser.add_argument(
        "--movement-threshold-px",
        type=float,
        default=60.0,
        help="判断杯子已移动的中心点位移阈值（像素）。",
    )
    parser.add_argument(
        "--whisper-model",
        default="base",
        help="本地 Whisper 模型名称，例如 tiny、base、small。",
    )
    return parser.parse_args()


def load_config(config_path: str | Path, args: argparse.Namespace) -> GuidedTestConfig:
    """Load only the config fields required by this standalone script."""

    path = Path(config_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Config file does not exist: {path}")
    with path.open("r", encoding="utf-8") as file:
        raw = yaml.safe_load(file) or {}

    dataset_root = str(args.dataset_root or raw.get("dataset_root", "dataset"))
    camera_index = int(args.camera_index if args.camera_index is not None else raw.get("camera_index", 0))
    return GuidedTestConfig(
        camera_index=camera_index,
        camera_id=str(raw.get("camera_id", "cam_front")),
        frame_width=int(raw.get("frame_width", 1280)),
        frame_height=int(raw.get("frame_height", 720)),
        model_name=str(raw.get("model_name", "yolo11s-seg.pt")),
        conf_threshold=float(raw.get("conf_threshold", 0.25)),
        iou_threshold=float(raw.get("iou_threshold", 0.45)),
        use_mps_if_available=bool(raw.get("use_mps_if_available", True)),
        dataset_root=dataset_root,
        video_fps=float(raw.get("video_fps", 30.0)),
        enable_tracking=bool(raw.get("enable_tracking", True)),
        tracker_type=str(raw.get("tracker_type", "bytetrack")),
        track_conf_threshold=float(raw.get("track_conf_threshold", 0.5)),
        track_low_threshold=float(raw.get("track_low_threshold", 0.1)),
        new_track_threshold=float(raw.get("new_track_threshold", 0.6)),
        track_buffer=int(raw.get("track_buffer", 30)),
        match_threshold=float(raw.get("match_threshold", 0.8)),
        fuse_score=bool(raw.get("fuse_score", True)),
        enable_object_state=bool(raw.get("enable_object_state", True)),
        utterance_language=str(raw.get("utterance_language", "zh-CN")),
        utterance_speaker=str(raw.get("utterance_speaker", "user")),
        whisper_model_name=str(args.whisper_model),
        guided_motion_threshold_px=float(raw.get("guided_motion_threshold_px", 24.0)),
        guided_event_persistence_frames=int(raw.get("guided_event_persistence_frames", 4)),
        guided_stabilization_window=int(raw.get("guided_stabilization_window", 5)),
        guided_relocated_threshold_px=float(raw.get("guided_relocated_threshold_px", 70.0)),
        enable_hand_pose=bool(raw.get("enable_hand_pose", False)),
        hand_max_num_hands=int(raw.get("hand_max_num_hands", 2)),
        hand_min_detection_confidence=float(raw.get("hand_min_detection_confidence", 0.45)),
        hand_min_tracking_confidence=float(raw.get("hand_min_tracking_confidence", 0.45)),
        hand_handedness_stability_threshold=float(
            raw.get("hand_handedness_stability_threshold", 0.8)
        ),
        hand_contact_near_threshold_px=float(raw.get("hand_contact_near_threshold_px", 100.0)),
        hand_contact_probable_threshold_px=float(
            raw.get("hand_contact_probable_threshold_px", 55.0)
        ),
        hand_contact_sustained_frames=int(raw.get("hand_contact_sustained_frames", 4)),
    )


def main() -> None:
    """Standalone entry point."""

    args = parse_args()
    config = load_config(args.config, args)
    run_guided_test(config=config, voice_mode=args.voice_mode, movement_threshold_px=args.movement_threshold_px)


def run_guided_test(
    *,
    config: GuidedTestConfig,
    voice_mode: str,
    movement_threshold_px: float,
) -> None:
    """Run the independent guided pick-cup test until completion or quit."""

    device = get_best_device(config.use_mps_if_available)
    camera = CameraStream(
        camera_index=config.camera_index,
        frame_width=config.frame_width,
        frame_height=config.frame_height,
    )
    session_manager = SessionManager(
        dataset_root=config.dataset_root,
        camera_id=config.camera_id,
        model_name=config.model_name,
        tracker_type=config.tracker_type,
        device=device,
        resolution=(config.frame_width, config.frame_height),
        default_fps=config.video_fps,
    )

    frames_writer = JSONLWriter(session_manager.paths.frames_jsonl_path)
    tracks_writer = JSONLWriter(session_manager.paths.tracks_jsonl_path)
    events_writer = JSONLWriter(session_manager.paths.events_jsonl_path)
    actions_writer = JSONLWriter(session_manager.paths.actions_jsonl_path)
    utterances_writer = JSONLWriter(session_manager.paths.utterances_jsonl_path)
    hand_tracks_writer = JSONLWriter(session_manager.paths.hand_tracks_jsonl_path)
    hand_keypoints_writer = JSONLWriter(session_manager.paths.hand_keypoints_jsonl_path)
    hand_object_contact_writer = JSONLWriter(session_manager.paths.hand_object_contact_jsonl_path)
    video_writer = VideoWriter(
        path=session_manager.paths.video_path,
        fps=config.video_fps,
        frame_size=(config.frame_width, config.frame_height),
    )
    utterance_writer = UtteranceWriter(
        session_id=session_manager.session_id,
        writer=utterances_writer,
    )
    utterance_input = UtteranceInput(
        mode="manual",
        language=config.utterance_language,
        speaker=config.utterance_speaker,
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
        )
    )
    segmenter = YoloSegmenter(
        model_name=config.model_name,
        device=device,
        conf_threshold=config.conf_threshold,
        iou_threshold=config.iou_threshold,
    )
    state_estimator = ObjectStateEstimator(enable_object_state=config.enable_object_state)
    hand_pose_detector = (
        HandPoseDetector(
            HandPoseConfig(
                enable_hand_pose=config.enable_hand_pose,
                max_num_hands=config.hand_max_num_hands,
                min_detection_confidence=config.hand_min_detection_confidence,
                min_tracking_confidence=config.hand_min_tracking_confidence,
                handedness_stability_threshold=config.hand_handedness_stability_threshold,
            )
        )
        if config.enable_hand_pose
        else None
    )
    hand_contact_proxy = (
        HandContactProxy(
            HandContactProxyConfig(
                near_threshold_px=config.hand_contact_near_threshold_px,
                probable_contact_threshold_px=config.hand_contact_probable_threshold_px,
                sustained_contact_frames=config.hand_contact_sustained_frames,
            )
        )
        if config.enable_hand_pose
        else None
    )
    metrics_store = MetricsStore()
    track_aggregator = TrackAggregator()
    task_state = TaskState(movement_threshold_px=movement_threshold_px)
    audio_state = AudioCaptureState(mode=voice_mode)

    frame_id = 0
    run_status = "completed"
    frame_records: list[dict[str, Any]] = []
    written_utterances: list[Utterance] = []
    guided_events_records: list[dict[str, Any]] = []
    guided_actions_records: list[dict[str, Any]] = []
    latest_hand_poses: list[HandPose] = []
    latest_hand_contacts: list[HandObjectContact] = []
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    try:
        camera.open()
        LOGGER.info(
            "语音引导测试已启动: session=%s voice_mode=%s",
            session_manager.session_id,
            voice_mode,
        )
        LOGGER.info("mock 模式: 按 n 输入一句中文")
        LOGGER.info("real 模式: 启动后自动持续收音，并用本地 Whisper 直接转写中文")
        if voice_mode == "real":
            whisper_device = "cpu"
            if device == "mps":
                whisper_device = "mps"
            listener = LocalWhisperListener(
                speaker=config.utterance_speaker,
                language=config.utterance_language,
                whisper_model_name=config.whisper_model_name,
                whisper_device=whisper_device,
            )
            listener.start()
            audio_state.listener = listener
            audio_state.mic_status = listener.status()

        while True:
            capture_started_sec = perf_counter()
            ok, frame = camera.read()
            if not ok or frame is None:
                raise RuntimeError("Failed to read a frame from the camera.")

            frame_id += 1
            timestamp_ms = session_manager.to_session_timestamp_ms(capture_started_sec)
            video_writer.write_frame(frame)
            metrics_store.record_capture(queue_size=0, dropped_frames=0)

            segmentation = segmenter.predict(frame)
            metrics_store.record_inference(
                inference_latency_ms=segmentation.inference_time_ms,
                queue_size=0,
                dropped_frames=0,
            )
            tracked_objects = tracker.update(
                segmentation.predictions,
                frame,
                frame_id,
                timestamp_ms,
            )
            tracked_objects = state_estimator.estimate(tracked_objects, frame.shape)
            if hand_pose_detector is not None:
                latest_hand_poses = hand_pose_detector.detect(
                    frame_bgr=frame,
                    frame_id=frame_id,
                    timestamp_ms=timestamp_ms,
                )
            else:
                latest_hand_poses = []
            if hand_contact_proxy is not None:
                latest_hand_contacts = hand_contact_proxy.update(
                    hands=latest_hand_poses,
                    tracked_objects=tracked_objects,
                    frame_id=frame_id,
                    timestamp_ms=timestamp_ms,
                )
            else:
                latest_hand_contacts = []
            task_state.process_visual(tracked_objects)

            new_utterances = []
            if voice_mode == "mock":
                new_utterances.extend(
                    utterance_input.get_new_utterances(session_manager.to_session_timestamp_ms)
                )
            elif audio_state.listener is not None:
                new_utterances.extend(
                    audio_state.listener.get_new_utterances(session_manager.to_session_timestamp_ms)
                )
                audio_state.mic_status = audio_state.listener.status()
            if new_utterances:
                written = utterance_writer.write_batch(new_utterances)
                written_utterances.extend(written)
                latest = written[-1]
                task_state.process_utterance(latest.asr_text or latest.raw_text)
                task_state.last_asr_text = latest.asr_text or latest.raw_text
                LOGGER.info("已记录中文话语: %s", task_state.last_asr_text)

            frame_record = build_frame_record(
                session_id=session_manager.session_id,
                frame_id=frame_id,
                timestamp_ms=timestamp_ms,
                tracked_objects=tracked_objects,
            )
            frame_records.append(frame_record)
            frames_writer.write_record(frame_record)
            if latest_hand_poses:
                hand_tracks_writer.write_record(
                    build_hand_track_record(
                        session_id=session_manager.session_id,
                        frame_id=frame_id,
                        timestamp_ms=timestamp_ms,
                        hands=latest_hand_poses,
                    )
                )
                hand_keypoints_writer.write_record(
                    build_hand_keypoints_record(
                        session_id=session_manager.session_id,
                        frame_id=frame_id,
                        timestamp_ms=timestamp_ms,
                        hands=latest_hand_poses,
                    )
                )
            if latest_hand_contacts:
                hand_object_contact_writer.write_record(
                    build_hand_object_contact_record(
                        session_id=session_manager.session_id,
                        frame_id=frame_id,
                        timestamp_ms=timestamp_ms,
                        contacts=latest_hand_contacts,
                    )
                )
            track_aggregator.update(tracked_objects)
            metrics_store.record_render(
                total_latency_ms=(perf_counter() - capture_started_sec) * 1000.0,
                queue_size=0,
                dropped_frames=0,
                tracked_count=len([item for item in tracked_objects if item.track_id >= 0]),
            )

            rendered = _render_guided_frame(
                frame=frame,
                tracked_objects=tracked_objects,
                hand_poses=latest_hand_poses,
            )
            _draw_task_panel(
                rendered,
                task_state=task_state,
                mic_status=audio_state.mic_status,
                voice_mode=voice_mode,
                frame_id=frame_id,
                metrics=metrics_store.snapshot(),
                device=device,
            )
            cv2.imshow(WINDOW_NAME, rendered)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("n") and voice_mode == "mock":
                _prompt_mock_utterance(utterance_input)
            if task_state.completed:
                LOGGER.info("任务已完成，可按 q 退出")
    except (CameraOpenError, FileNotFoundError, RuntimeError, ValueError) as exc:
        run_status = "failed"
        LOGGER.error("语音引导测试失败: %s", exc)
        raise
    finally:
        if audio_state.listener is not None:
            audio_state.listener.stop()
            audio_state.temp_audio_files.extend(audio_state.listener.temp_audio_files())
        utterance_writer.flush()
        frames_writer.flush()
        tracks_writer.flush()
        hand_tracks_writer.flush()
        hand_keypoints_writer.flush()
        hand_object_contact_writer.flush()
        track_records = track_aggregator.build_track_records(session_manager.session_id)
        for record in track_records:
            tracks_writer.write_record(record)
        tracks_writer.flush()
        guided_events, event_summary = GuidedPickCupTaskEventBuilder(
            move_start_min_frames=config.guided_event_persistence_frames,
            move_start_displacement_px=config.guided_motion_threshold_px,
            move_end_min_static_frames=config.guided_event_persistence_frames,
            relocated_displacement_px=config.guided_relocated_threshold_px,
            relocated_min_frames=max(config.guided_event_persistence_frames * 2, 6),
            stabilization_window_frames=config.guided_stabilization_window,
        ).build_from_frames(
            session_id=session_manager.session_id,
            frames=frame_records,
        )
        guided_events_records = [event.to_record() for event in guided_events]
        for record in guided_events_records:
            events_writer.write_record(record)
        events_writer.flush()
        guided_actions = GuidedPickCupActionBuilder().build(
            session_id=session_manager.session_id,
            guided_events=guided_events_records,
            hand_contact_records=[
                {
                    "frame_id": record["frame_id"],
                    "timestamp_ms": record["timestamp_ms"],
                    "contacts": list(record.get("contacts", []) or []),
                }
                for record in _load_written_jsonl_records(session_manager.paths.hand_object_contact_jsonl_path)
            ],
        )
        guided_actions_records = [build_action_record(action) for action in guided_actions]
        for record in guided_actions_records:
            actions_writer.write_record(record)
        actions_writer.flush()
        utterance_writer.close()
        frames_writer.close()
        tracks_writer.close()
        hand_tracks_writer.close()
        hand_keypoints_writer.close()
        hand_object_contact_writer.close()
        events_writer.close()
        actions_writer.close()
        video_writer.close()
        tracker.reset()
        state_estimator.reset()
        if hand_contact_proxy is not None:
            hand_contact_proxy.reset()
        if hand_pose_detector is not None:
            hand_pose_detector.close()
        camera.release()
        cv2.destroyAllWindows()
        _cleanup_temp_audio_files(audio_state.temp_audio_files)
        session_record = session_manager.finalize(
            status=run_status,
            fps=config.video_fps,
            num_frames=frame_id,
            num_tracks=track_aggregator.track_count(),
        )
        _attach_test_metadata(
            session_manager.paths.session_json_path,
            {
                "collection_tool": "guided_pick_cup_voice_test",
                "guided_task_name": task_state.task_name,
                "guided_voice_mode": voice_mode,
                "guided_task_completed": task_state.completed,
                "guided_state_history": task_state.state_history,
                "guided_task_event_types": [record["event_type"] for record in guided_events_records],
                "guided_action_types": [record["action_type"] for record in guided_actions_records],
                "guided_event_summary": event_summary,
                "guided_utterance_count": len(written_utterances),
            },
        )
        LOGGER.info("测试 session 已保存: %s", session_manager.paths.session_dir)
        LOGGER.info("session 摘要: %s", json.dumps(session_record, ensure_ascii=False))


def _prompt_mock_utterance(utterance_input: UtteranceInput) -> None:
    """Prompt one manual line that simulates ASR output."""

    start_sec = perf_counter()
    text = input("请输入一句中文语音内容> ").strip()
    end_sec = perf_counter()
    if not text:
        return
    utterance_input.submit_manual_text(
        text,
        start_monotonic_sec=start_sec,
        end_monotonic_sec=end_sec,
        source_type="mock",
    )


def _cleanup_temp_audio_files(temp_audio_files: list[Path]) -> None:
    """Delete temporary audio files created during real mode."""

    for path in temp_audio_files:
        try:
            if path.exists():
                path.unlink()
        except OSError as exc:
            LOGGER.warning("删除临时音频失败 %s: %s", path, exc)


def _attach_test_metadata(session_json_path: Path, metadata: dict[str, Any]) -> None:
    """Append standalone guided-test metadata into session.json."""

    try:
        session_record = json.loads(session_json_path.read_text(encoding="utf-8"))
        session_record.update(metadata)
        session_json_path.write_text(
            json.dumps(session_record, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except (OSError, json.JSONDecodeError) as exc:
        LOGGER.warning("写入 guided test 元数据到 session.json 失败: %s", exc)


def _load_written_jsonl_records(path: Path) -> list[dict[str, Any]]:
    """Load one JSONL file already written by this guided session."""

    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as file:
            for line in file:
                stripped = line.strip()
                if not stripped:
                    continue
                records.append(json.loads(stripped))
    except (OSError, json.JSONDecodeError) as exc:
        LOGGER.warning("读取 JSONL 失败 %s: %s", path, exc)
        return []
    return records


def _select_best_cup(tracked_objects: list[TrackedObject]) -> TrackedObject | None:
    """Choose the best visible cup candidate in the current frame."""

    cups = [item for item in tracked_objects if item.class_name.lower() == "cup"]
    if not cups:
        return None
    cups.sort(
        key=lambda item: (
            not item.is_confirmed,
            -float(item.confidence),
            int(item.track_id < 0),
        )
    )
    return cups[0]


def _bbox_center_xy(bbox_xyxy: list[float]) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox_xyxy
    return ((float(x1) + float(x2)) / 2.0, (float(y1) + float(y2)) / 2.0)


def _distance_xy(lhs: tuple[float, float], rhs: tuple[float, float]) -> float:
    return ((lhs[0] - rhs[0]) ** 2 + (lhs[1] - rhs[1]) ** 2) ** 0.5


def _render_guided_frame(
    *,
    frame,
    tracked_objects: list[TrackedObject],
    hand_poses: list[HandPose],
):
    """Render masks, boxes, labels, and hand skeletons."""

    canvas = frame.copy()
    for tracked_object in tracked_objects:
        color = _color_for_object(tracked_object)
        mask = tracked_object.mask.astype(bool)
        if mask.any():
            color_arr = _np_color(color)
            canvas[mask] = (canvas[mask] * 0.45 + color_arr * 0.55).astype("uint8")

        x1, y1, x2, y2 = [int(round(value)) for value in tracked_object.bbox_xyxy]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = _build_object_label(tracked_object)
        label_x = max(0, x1)
        label_y = max(0, y1 - 52)
        canvas = _draw_text_box(
            canvas,
            lines=label,
            top_left=(label_x, label_y),
            bg_color=color,
            text_color=(255, 255, 255),
        )

    _draw_hand_skeletons(canvas, hand_poses)
    return canvas


def _draw_hand_skeletons(canvas, hand_poses: list[HandPose]) -> None:
    hand_edges = (
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20),
        (0, 17),
    )
    for hand in hand_poses:
        color = (80, 220, 80) if hand.hand_id == "left" else (80, 160, 255)
        for start_index, end_index in hand_edges:
            if start_index >= len(hand.keypoints_xy) or end_index >= len(hand.keypoints_xy):
                continue
            start = hand.keypoints_xy[start_index]
            end = hand.keypoints_xy[end_index]
            cv2.line(
                canvas,
                (int(round(start[0])), int(round(start[1]))),
                (int(round(end[0])), int(round(end[1]))),
                color,
                2,
                cv2.LINE_AA,
            )
        for point in hand.keypoints_xy:
            cv2.circle(
                canvas,
                (int(round(point[0])), int(round(point[1]))),
                3,
                color,
                -1,
                cv2.LINE_AA,
            )
        x1, y1, x2, y2 = [int(round(value)) for value in hand.bbox_xyxy]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)


def _draw_task_panel(
    canvas,
    *,
    task_state: TaskState,
    mic_status: str,
    voice_mode: str,
    frame_id: int,
    metrics: MetricsSnapshot,
    device: str,
) -> None:
    """Draw a small top-left hint and compact bottom status bar."""

    hint_lines = [
        f"任务：{task_state.task_name}",
        f"当前：步骤 {task_state.step_index}/3  {task_state.guide_text}",
    ]
    hint_bg = (20, 70, 20) if task_state.completed else (20, 20, 20)
    updated = _draw_text_box(
        canvas,
        lines=hint_lines,
        top_left=(12, 12),
        bg_color=hint_bg,
        text_color=(255, 255, 255),
        border_color=(220, 220, 220),
        font_size=18,
        padding=8,
        line_gap=4,
    )
    canvas[:] = updated

    latest_asr = task_state.last_asr_text[:40] if task_state.last_asr_text else "-"
    bottom_lines = [
        f"最近识别：{latest_asr}",
        (
            f"麦克风：{mic_status}（{_voice_mode_label(voice_mode)}）   "
            f"位移：{task_state.moved_distance_px:.1f}px   帧：{frame_id}"
        ),
        (
            f"采集 {metrics.capture_fps:.1f} | 推理 {metrics.inference_fps:.1f} | "
            f"渲染 {metrics.render_fps:.1f} | 跟踪 {metrics.tracked_count} | "
            f"耗时 {metrics.inference_latency_ms:.1f}ms | 总延迟 {metrics.total_latency_ms:.1f}ms | {device}"
        ),
        (
            "按键：q 退出（自动持续收音）"
            if voice_mode == "real"
            else "按键：n 输入中文 / q 退出"
        ),
    ]
    bar_height = _measure_text_box(
        bottom_lines,
        font_size=18,
        padding=8,
        line_gap=4,
    )[1]
    updated = _draw_text_box(
        canvas,
        lines=bottom_lines,
        top_left=(12, max(12, canvas.shape[0] - bar_height - 12)),
        bg_color=(20, 20, 20),
        text_color=(255, 255, 255),
        border_color=(220, 220, 220),
        font_size=18,
        padding=8,
        line_gap=4,
    )
    canvas[:] = updated


def _build_object_label(tracked_object: TrackedObject) -> list[str]:
    class_name = _localize_class_name(tracked_object.class_name)
    if tracked_object.track_id >= 0:
        track_text = f"轨迹{tracked_object.track_id}"
    else:
        track_text = "未确认"
    motion_state = _localize_motion_state(tracked_object.object_state.get("motion_state", "unknown"))
    confidence = f"{tracked_object.confidence:.2f}"
    return [
        f"{class_name} {track_text} 置信度{confidence}",
        f"状态：{motion_state}",
    ]


def _localize_class_name(class_name: str) -> str:
    mapping = {
        "cup": "杯子",
        "bottle": "瓶子",
        "person": "人",
        "book": "书",
        "cell phone": "手机",
        "mouse": "鼠标",
        "keyboard": "键盘",
        "laptop": "笔记本",
        "chair": "椅子",
        "table": "桌子",
    }
    return mapping.get(class_name.lower(), class_name)


def _localize_motion_state(motion_state: Any) -> str:
    mapping = {
        "moving": "移动",
        "static": "静止",
        "unknown": "未知",
    }
    return mapping.get(str(motion_state), str(motion_state))


def _voice_mode_label(voice_mode: str) -> str:
    return "模拟" if voice_mode == "mock" else "真实"


def _measure_text_box(
    lines: list[str],
    *,
    font_size: int = 24,
    padding: int = 10,
    line_gap: int = 8,
) -> tuple[int, int]:
    font = _load_chinese_font(font_size)
    widths = []
    heights = []
    for line in lines:
        bbox = font.getbbox(line or " ")
        widths.append(max(1, bbox[2] - bbox[0]))
        heights.append(max(1, bbox[3] - bbox[1]))
    return (
        max(widths) + padding * 2,
        sum(heights) + line_gap * max(0, len(lines) - 1) + padding * 2,
    )


def _draw_text_box(
    canvas,
    *,
    lines: list[str],
    top_left: tuple[int, int],
    bg_color: tuple[int, int, int],
    text_color: tuple[int, int, int],
    border_color: tuple[int, int, int] = (0, 0, 0),
    font_size: int = 24,
    padding: int = 10,
    line_gap: int = 8,
):
    font = _load_chinese_font(font_size)
    panel_width, panel_height = _measure_text_box(
        lines,
        font_size=font_size,
        padding=padding,
        line_gap=line_gap,
    )
    x1, y1 = top_left
    x2 = min(canvas.shape[1] - 1, x1 + panel_width)
    y2 = min(canvas.shape[0] - 1, y1 + panel_height)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), bg_color, -1)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), border_color, 1)

    image = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    cursor_y = y1 + padding
    for line in lines:
        bbox = font.getbbox(line or " ")
        text_height = max(1, bbox[3] - bbox[1])
        draw.text((x1 + padding, cursor_y), line, font=font, fill=_rgb(text_color))
        cursor_y += text_height + line_gap
    return cv2.cvtColor(_to_numpy(image), cv2.COLOR_RGB2BGR)


def _load_chinese_font(font_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for font_path in FONT_CANDIDATES:
        if Path(font_path).exists():
            return ImageFont.truetype(font_path, font_size)
    return ImageFont.load_default()


def _rgb(color_bgr: tuple[int, int, int]) -> tuple[int, int, int]:
    return (int(color_bgr[2]), int(color_bgr[1]), int(color_bgr[0]))


def _np_color(color_bgr: tuple[int, int, int]):
    import numpy as np

    return np.array(color_bgr, dtype=np.uint8)


def _to_numpy(image: Image.Image):
    import numpy as np

    return np.array(image)


def _color_for_object(tracked_object: TrackedObject) -> tuple[int, int, int]:
    color_key = tracked_object.track_id if tracked_object.track_id >= 0 else tracked_object.class_id
    base = (37 * (color_key + 1)) % 255
    return (
        int((base * 3) % 255),
        int((base * 7) % 255),
        int((base * 11) % 255),
    )


if __name__ == "__main__":
    main()
