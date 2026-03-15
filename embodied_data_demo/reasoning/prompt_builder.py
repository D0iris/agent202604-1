"""Prompt compression for structured reasoning supervision."""

from __future__ import annotations

from typing import Any

from embodied_data_demo.language.utterance_types import Utterance


class ReasoningPromptBuilder:
    """Build compact JSON-oriented prompts for the LLM adapter."""

    def build(
        self,
        utterance: Utterance,
        alignment_record: dict[str, Any],
    ) -> dict[str, str]:
        """Return system and user prompts for one utterance."""

        target_candidates = list(alignment_record.get("target_object_candidates", []) or [])
        target_object = (
            target_candidates[0] if target_candidates else {"track_id": -1, "class_name": "unknown"}
        )
        linked_action_ids = list(alignment_record.get("linked_action_ids", []) or [])
        linked_event_ids = list(alignment_record.get("linked_event_ids", []) or [])
        context_summary = dict(alignment_record.get("context_summary", {}) or {})
        action_summary = list(context_summary.get("action_summary", []) or [])
        event_summary = list(context_summary.get("event_summary", []) or [])
        object_summary = list(context_summary.get("object_summary", []) or [])
        behavior_timeline_summary = dict(context_summary.get("behavior_timeline_summary", {}) or {})
        task_template = dict(context_summary.get("task_template", {}) or {})
        system_prompt = (
            "You are a data annotator for embodied robot demonstrations. "
            "Return strict json only. "
            "Prioritize concrete action evidence over object presence. "
            "Judge action-thought consistency, completeness, and generate normalized Chinese annotation text. "
            "JSON schema: {"
            "\"goal\": string, "
            "\"reason\": string, "
            "\"next_expected_action\": string, "
            "\"success_criterion\": string, "
            "\"consistency\": \"consistent|inconsistent|uncertain\", "
            "\"consistency_reason\": string, "
            "\"follow_up_question\": string, "
            "\"completeness\": {\"has_goal\": bool, \"has_reason\": bool, \"has_success_criterion\": bool}, "
            "\"missing_fields\": string[], "
            "\"normalized_text\": string, "
            "\"confidence\": number"
            "}."
        )
        user_prompt = (
            "Please analyze the following embodied-demo context and return json.\n"
            f"Utterance: {utterance.asr_text or utterance.raw_text}\n"
            f"Speaker: {utterance.speaker}\n"
            f"Language: {utterance.language}\n"
            f"Alignment strategy: {alignment_record.get('alignment_strategy', 'object')}\n"
            f"Target object: {target_object}\n"
            f"Linked action ids: {linked_action_ids}\n"
            f"Linked event ids: {linked_event_ids}\n"
            f"Linked action summary: {action_summary}\n"
            f"Linked event summary: {event_summary}\n"
            f"Object summary: {object_summary}\n"
            f"Behavior timeline summary: {behavior_timeline_summary}\n"
            f"Task template prior: {task_template}\n"
            f"Context summary: {context_summary}\n"
            "If linked actions exist, use them as the primary grounding for consistency and next_expected_action. "
            "If no actions exist but linked events exist, use events next. "
            "Only fall back to object-only clues when no behavior evidence exists. "
            "Output json only."
        )
        return {"system": system_prompt, "user": user_prompt}
