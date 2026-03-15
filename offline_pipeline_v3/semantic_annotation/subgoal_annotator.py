"""Build subgoals from thoughts and phases."""

from __future__ import annotations

from offline_pipeline_v3.schemas.annotation_schema import AnnotationRecord


def annotate_subgoals(*, session_id: str, pipeline_version: str, thought_annotations: list[dict], phase_annotations: list[dict], internvl_adapter, enable_internvl: bool) -> list[dict]:
    records: list[dict] = []
    if thought_annotations:
        thought = thought_annotations[0]
        payload = {
            "subgoal_type": "declare_target_and_reason",
            "task_target_object": thought.get("payload", {}).get("task_target_object"),
        }
        if enable_internvl:
            payload["review"] = internvl_adapter.review(
                {"task_target_object": thought.get("payload", {}).get("task_target_object")},
                primary_annotation=thought.get("payload", {}),
            )
        records.append(
            AnnotationRecord(
                session_id=session_id,
                pipeline_version=pipeline_version,
                annotation_id=f"{session_id}_subgoal_001",
                timestamp_ms=float(thought.get("timestamp_ms", 0.0)),
                annotation_type="subgoal",
                payload=payload,
                evidence_refs={"thought_id": thought.get("annotation_id")},
            ).to_record()
        )
    if phase_annotations:
        records.append(
            AnnotationRecord(
                session_id=session_id,
                pipeline_version=pipeline_version,
                annotation_id=f"{session_id}_subgoal_002",
                timestamp_ms=float(phase_annotations[0].get("timestamp_ms", 0.0)),
                annotation_type="subgoal",
                payload={
                    "subgoal_type": "complete_required_actions",
                    "phase_count": len(phase_annotations),
                    "phase_types": [item.get("payload", {}).get("phase_type") for item in phase_annotations],
                },
                evidence_refs={"phase_ids": [item.get("annotation_id") for item in phase_annotations]},
            ).to_record()
        )
    return records
