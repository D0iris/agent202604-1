"""Postprocess one completed session to generate alignment, reasoning, and QA outputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from embodied_data_demo.core.logger import get_logger
from embodied_data_demo.actions.guided_pick_cup_action_builder import GuidedPickCupActionBuilder
from embodied_data_demo.dataset.schemas import build_action_record
from embodied_data_demo.dataset.schemas import build_utterance_alignment_record
from embodied_data_demo.dataset.writers import JSONLWriter
from embodied_data_demo.language.alignment import AlignmentEngine
from embodied_data_demo.language.context_builder import ContextBuilder
from embodied_data_demo.language.utterance_types import Utterance
from embodied_data_demo.reasoning.llm_adapter import DeepSeekLLMAdapter, LLMAdapterConfig
from embodied_data_demo.reasoning.normalizer import ReasoningNormalizer
from embodied_data_demo.reasoning.prompt_builder import ReasoningPromptBuilder
from embodied_data_demo.reasoning.reasoning_builder import ReasoningBuilder
from embodied_data_demo.review.qa_analyzer import QAAnalyzer
from embodied_data_demo.review.session_loader import SessionLoader
from tools.guided_pick_cup_task_events import GuidedPickCupTaskEventBuilder
from tools.guided_pick_cup_task_template import get_guided_pick_cup_task_template


LOGGER = get_logger("embodied_data_demo.tools.postprocess_session_reasoning")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the standalone postprocess step."""

    parser = argparse.ArgumentParser(
        description="为已有 session 生成 utterance_alignment.jsonl、reasoning.jsonl 和 qa_report.json。",
    )
    parser.add_argument(
        "--session",
        required=True,
        help="待后处理的 session 目录路径，例如 dataset/sessions/session_0008。",
    )
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "embodied_data_demo" / "configs" / "runtime.yaml"),
        help="运行配置文件路径，用于读取 reasoning_window_ms 和 reasoning 配置。",
    )
    parser.add_argument(
        "--reasoning-mode",
        choices=("mock", "llm"),
        default=None,
        help="可选覆盖 reasoning_mode；默认读取 runtime.yaml。",
    )
    return parser.parse_args()


def main() -> None:
    """Run postprocess on a completed session directory."""

    args = parse_args()
    config = _load_runtime_config(args.config)
    reasoning_mode = args.reasoning_mode or str(config.get("reasoning_mode", "mock"))
    if reasoning_mode not in {"mock", "llm"}:
        raise SystemExit("reasoning_mode 必须是 mock 或 llm。")

    session_dir = Path(args.session).expanduser().resolve()
    session = SessionLoader(session_dir).load()
    session_id = str(session.session_record.get("session_id", session_dir.name))

    utterances = [_utterance_from_record(record) for record in session.utterances]
    if not utterances:
        LOGGER.warning("session %s 没有 utterances.jsonl 内容，后处理将只刷新 qa_report。", session_id)

    alignment_path = session_dir / "annotations" / "utterance_alignment.jsonl"
    actions_path = session_dir / "annotations" / "actions.jsonl"
    events_path = session_dir / "annotations" / "events.jsonl"
    reasoning_path = session_dir / "annotations" / "reasoning.jsonl"
    _reset_file(alignment_path)
    if _is_guided_pick_cup_session(session):
        _reset_file(actions_path)
        _reset_file(events_path)
    _reset_file(reasoning_path)

    alignment_writer = JSONLWriter(alignment_path)
    reasoning_writer = JSONLWriter(reasoning_path)
    generated_event_records: list[dict] = list(session.events)
    generated_action_records: list[dict] = list(session.actions)
    try:
        if _is_guided_pick_cup_session(session):
            event_writer = JSONLWriter(events_path)
            action_writer = JSONLWriter(actions_path)
            try:
                guided_events, _event_summary = GuidedPickCupTaskEventBuilder(
                    move_start_min_frames=int(config.get("guided_event_persistence_frames", 4)),
                    move_start_displacement_px=float(config.get("guided_motion_threshold_px", 24.0)),
                    move_end_min_static_frames=int(config.get("guided_event_persistence_frames", 4)),
                    relocated_displacement_px=float(config.get("guided_relocated_threshold_px", 70.0)),
                    relocated_min_frames=max(int(config.get("guided_event_persistence_frames", 4)) * 2, 6),
                    stabilization_window_frames=int(config.get("guided_stabilization_window", 5)),
                ).build_from_frames(
                    session_id=session_id,
                    frames=session.frames,
                )
                generated_event_records = [event.to_record() for event in guided_events]
                for record in generated_event_records:
                    event_writer.write_record(record)
                event_writer.flush()

                guided_actions = GuidedPickCupActionBuilder().build(
                    session_id=session_id,
                    guided_events=generated_event_records,
                    hand_contact_records=session.hand_object_contacts,
                )
                generated_action_records = [build_action_record(action) for action in guided_actions]
                for record in generated_action_records:
                    action_writer.write_record(record)
                action_writer.flush()
            finally:
                event_writer.close()
                action_writer.close()

        alignment_window_ms = float(config.get("reasoning_window_ms", 3000.0))
        if _is_guided_pick_cup_session(session):
            alignment_window_ms = max(alignment_window_ms, 10000.0)
        alignment_engine = AlignmentEngine(
            alignment_window_ms,
            action_overlap_threshold_ms=float(config.get("action_overlap_threshold_ms", 0.0)),
            event_overlap_threshold_ms=float(config.get("event_overlap_threshold_ms", 0.0)),
        )
        context_builder = ContextBuilder()
        aligned_items = alignment_engine.align_utterances_with_context(
            session_id=session_id,
            utterances=utterances,
            actions=generated_action_records,
            events=generated_event_records,
            frames=session.frames,
            context_builder=context_builder,
        )

        utterance_alignment_records: list[dict] = []
        task_template = get_guided_pick_cup_task_template() if _is_guided_pick_cup_session(session) else None
        for item in aligned_items:
            if task_template is not None:
                item["alignment"].setdefault("context_summary", {})
                item["alignment"]["context_summary"]["task_template"] = task_template
                item["alignment"]["context_summary"]["guided_task_name"] = str(
                    session.session_record.get("guided_task_name", "拿起杯子并移动")
                )
            record = build_utterance_alignment_record(
                session_id=session_id,
                utterance=item["utterance"],
                alignment=item["alignment"],
            )
            utterance_alignment_records.append(record)
            alignment_writer.write_record(record)
        alignment_writer.flush()

        reasoning_builder = ReasoningBuilder(
            writer=reasoning_writer,
            prompt_builder=ReasoningPromptBuilder(),
            llm_adapter=DeepSeekLLMAdapter(
                LLMAdapterConfig(
                    mode=reasoning_mode,
                    provider=str(config.get("llm_provider", "deepseek")),
                    model=str(config.get("llm_model", "deepseek-chat")),
                )
            ),
            normalizer=ReasoningNormalizer(),
        )
        reasoning_records = reasoning_builder.build_from_alignments(
            session_id=session_id,
            utterances=utterances,
            utterance_alignments=utterance_alignment_records,
        )
        reasoning_writer.flush()
    finally:
        alignment_writer.close()
        reasoning_writer.close()

    refreshed_session = SessionLoader(session_dir).load()
    qa_report_path = QAAnalyzer().write_report(refreshed_session)
    LOGGER.info("alignment records written: %s", alignment_path)
    LOGGER.info("reasoning records written: %s", reasoning_path)
    LOGGER.info("qa report written: %s", qa_report_path)
    LOGGER.info(
        "postprocess completed: session=%s alignments=%s reasoning=%s",
        session_id,
        len(utterances),
        len(reasoning_records) if utterances else 0,
    )


def _load_runtime_config(config_path: str | Path) -> dict:
    path = Path(config_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Config file does not exist: {path}")
    with path.open("r", encoding="utf-8") as file:
        return dict(yaml.safe_load(file) or {})


def _reset_file(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()


def _utterance_from_record(record: dict) -> Utterance:
    return Utterance(
        utterance_id=str(record.get("utterance_id", "")),
        session_id=str(record.get("session_id", "")),
        speaker=str(record.get("speaker", "user")),
        start_time_ms=float(record.get("start_time_ms", 0.0)),
        end_time_ms=float(record.get("end_time_ms", record.get("start_time_ms", 0.0))),
        raw_text=str(record.get("raw_text", "")),
        asr_text=str(record.get("asr_text", record.get("raw_text", ""))),
        language=str(record.get("language", "zh-CN")),
        source_type=str(record.get("source_type", "manual")),
        metadata=dict(record.get("metadata", {}) or {}),
    )


def _is_guided_pick_cup_session(session) -> bool:
    return str(session.session_record.get("collection_tool", "")) == "guided_pick_cup_voice_test"


if __name__ == "__main__":
    main()
