"""Build task phases and subgoals from offline actions and thoughts."""

from __future__ import annotations

import json
from pathlib import Path


def build_task_phases(
    *,
    session_id: str,
    action_segments: list[dict],
    thought_annotations: list[dict],
) -> list[dict]:
    """Build coarse task phases from actions and narration intent."""

    phases: list[dict] = []
    if thought_annotations:
        first = thought_annotations[0]
        phases.append(
            {
                "phase_id": f"{session_id}_phase_1",
                "phase_type": "intent_declare",
                "start_time_ms": 0.0,
                "end_time_ms": float(first.get("evidence_refs", {}).get("timestamp_ms", 0.0) or 0.0),
                "summary": first.get("goal", ""),
                "linked_thought_ids": [first.get("thought_id", "")],
            }
        )
    for index, segment in enumerate(action_segments, start=2):
        phase_type = _phase_type_from_action(str(segment.get("action_state", "idle")))
        phases.append(
            {
                "phase_id": f"{session_id}_phase_{index}",
                "phase_type": phase_type,
                "start_time_ms": float(segment.get("start_time_ms", 0.0)),
                "end_time_ms": float(segment.get("end_time_ms", 0.0)),
                "summary": f"{segment.get('action_state', 'idle')} {segment.get('manipulated_object') or ''}".strip(),
                "linked_action_segment_ids": [segment.get("segment_id", "")],
            }
        )
    return phases


def build_subgoals(
    *,
    session_id: str,
    thought_annotations: list[dict],
    task_phases: list[dict],
) -> list[dict]:
    """Build subgoal annotations from thought and phase evidence."""

    subgoals: list[dict] = []
    for index, thought in enumerate(thought_annotations, start=1):
        subgoals.append(
            {
                "subgoal_id": f"{session_id}_subgoal_{index}",
                "subgoal_type": "declare_target_and_reason",
                "object_of_intent": thought.get("object_of_intent"),
                "goal": thought.get("goal", ""),
                "reason": thought.get("reason", ""),
                "success_criterion": thought.get("success_criterion", ""),
                "linked_thought_ids": [thought.get("thought_id", "")],
            }
        )
    if task_phases:
        subgoals.append(
            {
                "subgoal_id": f"{session_id}_subgoal_{len(subgoals) + 1}",
                "subgoal_type": "complete_manipulation_sequence",
                "phase_types": [item.get("phase_type", "") for item in task_phases],
                "linked_phase_ids": [item.get("phase_id", "") for item in task_phases],
            }
        )
    return subgoals


def write_task_phases(session_dir: str | Path, records: list[dict]) -> Path:
    return _write_jsonl(Path(session_dir).expanduser().resolve() / "offline" / "task_phases.jsonl", records)


def write_subgoals(session_dir: str | Path, records: list[dict]) -> Path:
    return _write_jsonl(Path(session_dir).expanduser().resolve() / "offline" / "subgoals.jsonl", records)


def _write_jsonl(path: Path, records: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def _phase_type_from_action(action_state: str) -> str:
    mapping = {
        "approach": "reach_contact",
        "grasp_or_hold": "grasp_hold",
        "transport": "manipulate_transport",
        "place": "place_confirm",
        "target_visible": "observe_scene",
    }
    return mapping.get(action_state, "other")
