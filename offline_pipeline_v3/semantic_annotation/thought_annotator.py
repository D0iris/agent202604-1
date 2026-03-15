"""Build task-focused thought annotations from evidence packs."""

from __future__ import annotations

from offline_pipeline_v3.schemas.annotation_schema import AnnotationRecord


def annotate_thoughts(*, session_id: str, pipeline_version: str, evidence_packs: list[dict], qwen_adapter, enable_qwen_vl: bool) -> list[dict]:
    records: list[dict] = []
    for index, pack in enumerate(evidence_packs, start=1):
        utterance = str(pack.get("utterance", ""))
        target_name = pack.get("task_target_object", "目标物")
        goal = utterance if utterance else f"处理{target_name}"
        reason = utterance if any(token in utterance for token in ("为了", "因为", "方便", "这样")) else ""
        success = utterance if any(token in utterance for token in ("完成", "放好", "成功", "判断", "放稳")) else ""
        metadata = {"source": "rules", "action_count": len(pack.get("action_segments", []))}
        if enable_qwen_vl:
            qwen_result = qwen_adapter.annotate(pack)
            metadata["qwen_vl"] = qwen_result
            if qwen_result.get("summary") and not goal:
                goal = str(qwen_result["summary"])
        records.append(
            AnnotationRecord(
                session_id=session_id,
                pipeline_version=pipeline_version,
                annotation_id=f"{session_id}_thought_{index:03d}",
                timestamp_ms=float(pack.get("timestamp_ms", 0.0)),
                annotation_type="thought",
                payload={
                    "goal": goal,
                    "reason": reason,
                    "success_criterion": success,
                    "task_target_object": target_name,
                    "phase_hint": metadata.get("qwen_vl", {}).get("phase_hint", "unknown"),
                },
                evidence_refs={
                    "utterance_id": pack.get("utterance_id"),
                    "candidate_clip_ids": [item.get("clip_id") for item in pack.get("candidate_clips", [])],
                    "keyframe_paths": [item.get("path") for item in pack.get("keyframes", []) if item.get("path")],
                },
            ).to_record() | {"metadata": metadata}
        )
    return records
