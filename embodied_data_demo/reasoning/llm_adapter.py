"""DeepSeek-backed reasoning adapter with safe mock fallback."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from embodied_data_demo.core.logger import get_logger


LOGGER = get_logger("embodied_data_demo.reasoning.llm_adapter")


def _trim_clause(text: str) -> str:
    """Remove trailing sentence punctuation before template assembly."""

    return text.strip().rstrip("。.!?！？")


@dataclass
class LLMAdapterConfig:
    """Runtime configuration for the reasoning LLM adapter."""

    mode: str
    provider: str
    model: str
    api_key_env: str = "DEEPSEEK_API_KEY"
    base_url: str = "https://api.deepseek.com/chat/completions"
    timeout_sec: float = 30.0
    max_tokens: int = 512
    use_mock_on_failure: bool = True


class DeepSeekLLMAdapter:
    """Call DeepSeek chat completions for structured JSON reasoning output."""

    def __init__(self, config: LLMAdapterConfig) -> None:
        self.config = config

    def generate(self, prompt: dict[str, str], context: dict[str, Any]) -> dict[str, Any]:
        """Return parsed JSON reasoning output from DeepSeek or a mock fallback."""

        if self.config.mode == "mock":
            return self._mock_response(context)
        if self.config.mode != "llm":
            LOGGER.warning("unsupported reasoning_mode=%s, using mock reasoning output", self.config.mode)
            return self._mock_response(context)

        if self.config.provider != "deepseek":
            LOGGER.warning("unsupported llm_provider=%s, using mock reasoning output", self.config.provider)
            return self._mock_response(context)

        api_key = os.environ.get(self.config.api_key_env, "").strip()
        if not api_key:
            LOGGER.warning("%s is not set, using mock reasoning output", self.config.api_key_env)
            return self._mock_response(context)

        payload = {
            "model": self.config.model,
            "stream": False,
            "max_tokens": self.config.max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": prompt["system"]},
                {"role": "user", "content": prompt["user"]},
            ],
        }
        request = urllib.request.Request(
            self.config.base_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_sec) as response:
                content = response.read().decode("utf-8")
            response_data = json.loads(content)
            message = response_data["choices"][0]["message"]["content"]
            if not message:
                raise ValueError("DeepSeek returned empty content.")
            return json.loads(message)
        except (KeyError, ValueError, json.JSONDecodeError, urllib.error.URLError) as exc:
            if not self.config.use_mock_on_failure:
                raise RuntimeError(f"DeepSeek reasoning call failed: {exc}") from exc
            LOGGER.warning("DeepSeek reasoning call failed, falling back to mock output: %s", exc)
            return self._mock_response(context)

    def _mock_response(self, context: dict[str, Any]) -> dict[str, Any]:
        utterance_text = str(context.get("utterance_text", "")).strip()
        target_object = context.get("target_object", {}) or {}
        target_class = str(target_object.get("class_name", "object"))
        linked_action_ids = list(context.get("linked_action_ids", []))
        linked_event_ids = list(context.get("linked_event_ids", []))
        context_summary = dict(context.get("context_summary", {}) or {})
        action_names = list(context_summary.get("action_types", []))
        event_names = list(context_summary.get("event_types", []))
        task_template = dict(context_summary.get("task_template", {}) or {})
        expected_actions = list(task_template.get("expected_actions", []) or [])
        inferred_goal = utterance_text or f"操作 {target_class}"
        inferred_reason = "根据当前语句和时序动作推断" if utterance_text else "缺少明确原因"
        next_action = self._infer_next_action(
            utterance_text=utterance_text,
            action_names=action_names,
            expected_actions=expected_actions,
        )
        if not next_action and action_names:
            next_action = action_names[-1]
        if not next_action:
            next_action = "unknown"
        has_goal = bool(utterance_text)
        has_reason = "因为" in utterance_text or "为了" in utterance_text or bool(linked_action_ids or linked_event_ids)
        has_success = "完成" in utterance_text or "放下" in utterance_text or "移" in utterance_text or bool(action_names)
        missing_fields = [
            field_name
            for field_name, present in {
                "goal": has_goal,
                "reason": has_reason,
                "success_criterion": has_success,
            }.items()
            if not present
        ]
        consistency = self._infer_consistency(
            utterance_text=utterance_text,
            target_class=target_class,
            has_actions=bool(linked_action_ids),
            has_events=bool(linked_event_ids),
        )
        success_criterion = self._infer_success_criterion(
            utterance_text=utterance_text,
            target_class=target_class,
            action_names=action_names,
            event_names=event_names,
            expected_actions=expected_actions,
        )
        return {
            "goal": inferred_goal,
            "reason": inferred_reason,
            "next_expected_action": next_action,
            "success_criterion": success_criterion,
            "consistency": consistency,
            "consistency_reason": (
                "utterance overlaps linked actions."
                if linked_action_ids
                else "utterance overlaps linked task events."
                if linked_event_ids
                else "no aligned behavior evidence found."
            ),
            "follow_up_question": "" if linked_action_ids or linked_event_ids else "请补充目标物体或下一步动作。",
            "completeness": {
                "has_goal": has_goal,
                "has_reason": has_reason,
                "has_success_criterion": has_success,
            },
            "missing_fields": missing_fields,
            "normalized_text": (
                f"当前目标：{_trim_clause(inferred_goal)}。"
                f"原因：{_trim_clause(inferred_reason)}。"
                f"下一步预期：{_trim_clause(next_action)}。"
            ),
            "confidence": 0.72 if linked_action_ids else 0.64 if linked_event_ids else 0.48,
        }

    @staticmethod
    def _infer_consistency(
        *,
        utterance_text: str,
        target_class: str,
        has_actions: bool,
        has_events: bool,
    ) -> str:
        mentions_object = target_class and target_class in utterance_text.lower()
        mentions_pick = any(keyword in utterance_text for keyword in ("拿", "取"))
        mentions_result = any(keyword in utterance_text for keyword in ("移", "放", "完成", "好了", "过去"))
        if has_actions and (mentions_pick or mentions_result or mentions_object):
            return "consistent"
        if has_events and (mentions_pick or mentions_result or mentions_object):
            return "consistent"
        return "uncertain"

    @staticmethod
    def _infer_next_action(
        *,
        utterance_text: str,
        action_names: list[str],
        expected_actions: list[str],
    ) -> str:
        if any(keyword in utterance_text for keyword in ("拿", "取")):
            if "pick_up" in action_names and "move" in expected_actions:
                return "move"
            return "pick_up"
        if any(keyword in utterance_text for keyword in ("移", "过去")):
            if "move" in action_names and "place" in expected_actions:
                return "place"
            return "move"
        if any(keyword in utterance_text for keyword in ("放", "完成", "好了")):
            return "complete"
        return action_names[-1] if action_names else ""

    @staticmethod
    def _infer_success_criterion(
        *,
        utterance_text: str,
        target_class: str,
        action_names: list[str],
        event_names: list[str],
        expected_actions: list[str],
    ) -> str:
        if "cup_relocated" in event_names or "place" in action_names:
            return "杯子离开原位置，并在新位置稳定放置。"
        if "move" in action_names or "cup_move_start" in event_names:
            return "杯子从初始位置被拿起并移动。"
        if expected_actions:
            return f"{target_class} 完成 {','.join(expected_actions)} 任务链。"
        return f"与 {target_class} 相关的动作完成。"
