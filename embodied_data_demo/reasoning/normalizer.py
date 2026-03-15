"""Normalize LLM outputs into a fixed reasoning schema."""

from __future__ import annotations

from typing import Any

from embodied_data_demo.language.utterance_types import Utterance
from embodied_data_demo.reasoning.reasoning_types import ReasoningRecord


def _trim_clause(text: str) -> str:
    """Remove trailing sentence punctuation before template assembly."""

    return text.strip().rstrip("。.!?！？")


class ReasoningNormalizer:
    """Normalize raw LLM outputs and fill stable defaults."""

    def normalize(
        self,
        *,
        reasoning_id: str,
        session_id: str,
        utterance: Utterance,
        alignment_record: dict[str, Any],
        llm_output: dict[str, Any],
        llm_metadata: dict[str, Any] | None = None,
    ) -> ReasoningRecord:
        completeness = llm_output.get("completeness", {}) or {}
        normalized_completeness = {
            "has_goal": bool(completeness.get("has_goal", False)),
            "has_reason": bool(completeness.get("has_reason", False)),
            "has_success_criterion": bool(completeness.get("has_success_criterion", False)),
        }
        missing_fields = list(llm_output.get("missing_fields", []) or [])
        if not normalized_completeness["has_goal"] and "goal" not in missing_fields:
            missing_fields.append("goal")
        if not normalized_completeness["has_reason"] and "reason" not in missing_fields:
            missing_fields.append("reason")
        if not normalized_completeness["has_success_criterion"] and "success_criterion" not in missing_fields:
            missing_fields.append("success_criterion")

        goal = str(llm_output.get("goal", "")).strip()
        reason = str(llm_output.get("reason", "")).strip()
        next_expected_action = str(llm_output.get("next_expected_action", "")).strip()
        success_criterion = str(llm_output.get("success_criterion", "")).strip()
        normalized_text = str(llm_output.get("normalized_text", "")).strip()
        if not normalized_text:
            normalized_text = (
                f"当前目标：{_trim_clause(goal or utterance.asr_text or utterance.raw_text or '未明确')}。"
                f"原因：{_trim_clause(reason or '未明确')}。"
                f"下一步预期：{_trim_clause(next_expected_action or '未明确')}。"
            )

        target_candidates = list(alignment_record.get("target_object_candidates", []) or [])
        return ReasoningRecord(
            reasoning_id=reasoning_id,
            session_id=session_id,
            utterance_id=utterance.utterance_id,
            linked_action_ids=list(alignment_record.get("linked_action_ids", [])),
            linked_event_ids=list(alignment_record.get("linked_event_ids", [])),
            target_object=(
                dict(target_candidates[0])
                if target_candidates
                else {"track_id": -1, "class_name": "unknown"}
            ),
            goal=goal,
            reason=reason,
            next_expected_action=next_expected_action,
            success_criterion=success_criterion,
            consistency=str(llm_output.get("consistency", "uncertain")),
            consistency_reason=str(llm_output.get("consistency_reason", "")).strip(),
            completeness=normalized_completeness,
            missing_fields=missing_fields,
            normalized_text=normalized_text,
            follow_up_question=str(llm_output.get("follow_up_question", "")).strip(),
            confidence=float(llm_output.get("confidence", 0.0)),
            llm_metadata=dict(llm_metadata or {}),
        )
