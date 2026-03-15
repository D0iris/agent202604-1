"""Build task phases from phase candidates and evidence packs."""

from __future__ import annotations

from offline_pipeline_v3.schemas.annotation_schema import AnnotationRecord


def annotate_phases(*, session_id: str, pipeline_version: str, phase_candidates: list[dict], evidence_packs: list[dict]) -> list[dict]:
    records: list[dict] = []
    for index, candidate in enumerate(phase_candidates, start=1):
        related_pack = next((pack for pack in evidence_packs if any(item.get("action_type") == candidate.get("source_action_type") for item in pack.get("action_segments", []))), None)
        records.append(
            AnnotationRecord(
                session_id=session_id,
                pipeline_version=pipeline_version,
                annotation_id=f"{session_id}_phase_{index:03d}",
                timestamp_ms=float(candidate.get("timestamp_ms", 0.0)),
                annotation_type="task_phase",
                payload={
                    "phase_type": candidate.get("phase_type", "other"),
                    "task_target_object": evidence_packs[0].get("task_target_object") if evidence_packs else None,
                    "confidence": candidate.get("confidence", 0.0),
                },
                evidence_refs={
                    "action_segment_id": candidate.get("action_segment_id"),
                    "utterance_id": related_pack.get("utterance_id") if related_pack else None,
                },
            ).to_record()
        )
    return records
