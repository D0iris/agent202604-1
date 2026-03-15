"""Asynchronous low-frequency LLM guidance worker."""

from __future__ import annotations

import json
import os
import queue
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from uuid import uuid4

from runtime_v2.events.event_types import FeedbackMessage, LLMDecision, LLMRequest
from runtime_v2.metrics.metrics_logger import MetricsLogger
from shared.logging import get_logger


LOGGER = get_logger("runtime_v2.llm")

ALLOWED_DECISIONS = {"ask_user", "ignore", "template_fallback"}


@dataclass
class LLMResponderConfig:
    """Runtime configuration for async LLM calls."""

    enabled: bool
    mode: str = "mock"
    provider: str = "deepseek"
    model: str = "deepseek-chat"
    api_key_env: str = "DEEPSEEK_API_KEY"
    base_url: str = "https://api.deepseek.com/chat/completions"
    timeout_sec: float = 4.0
    max_tokens: int = 120
    use_mock_on_failure: bool = True


def should_call_llm(issue_key: str, *, template_attempts: int, priority: str, confidence: float) -> bool:
    """Gate LLM calls to infrequent, higher-value follow-ups."""

    if template_attempts < 2:
        return False
    if issue_key not in {"task_drift_risk", "persistent_low_quality", "narration_too_sparse", "task_focus_missing"}:
        return False
    return priority in {"high", "critical"} or confidence >= 0.8


class LLMResponder(threading.Thread):
    """Consume small event summaries and emit optional low-frequency feedback."""

    def __init__(
        self,
        *,
        config: LLMResponderConfig,
        llm_request_queue: queue.Queue,
        feedback_queue: queue.Queue,
        metrics: MetricsLogger,
        stop_event: threading.Event,
        now_ms,
    ) -> None:
        super().__init__(name="runtime-v2-llm", daemon=True)
        self.config = config
        self.llm_request_queue = llm_request_queue
        self.feedback_queue = feedback_queue
        self.metrics = metrics
        self.stop_event = stop_event
        self.now_ms = now_ms

    def run(self) -> None:
        while not self.stop_event.is_set() or not self.llm_request_queue.empty():
            try:
                request: LLMRequest = self.llm_request_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if self.now_ms() - request.ts_ms > request.ttl_ms:
                continue
            decision = self.respond(request)
            feedback = self._feedback_from_decision(request, decision)
            if feedback is None:
                continue
            QueueFactoryShim.offer_drop_oldest(self.feedback_queue, feedback)
            self.metrics.set_queue_size("feedback_queue", self.feedback_queue.qsize())
            self.metrics.set_queue_size("llm_request_queue", self.llm_request_queue.qsize())

    def respond(self, request: LLMRequest) -> LLMDecision:
        if not self.config.enabled or self.config.mode == "mock":
            return self._mock_response(request)
        api_key = os.environ.get(self.config.api_key_env, "").strip()
        if not api_key:
            LOGGER.warning("%s is not set; using mock LLM response", self.config.api_key_env)
            return self._mock_response(request)

        payload = {
            "model": self.config.model,
            "stream": False,
            "max_tokens": self.config.max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": self._system_prompt()},
                {"role": "user", "content": json.dumps(self._user_payload(request), ensure_ascii=False)},
            ],
        }
        http_request = urllib.request.Request(
            self.config.base_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(http_request, timeout=self.config.timeout_sec) as response:
                content = response.read().decode("utf-8")
            response_data = json.loads(content)
            raw_message = response_data["choices"][0]["message"]["content"]
            parsed = json.loads(raw_message)
            return self._normalize_response(request, parsed, provider=self.config.provider)
        except (KeyError, ValueError, json.JSONDecodeError, urllib.error.URLError) as exc:
            if not self.config.use_mock_on_failure:
                raise RuntimeError(f"LLM guidance call failed: {exc}") from exc
            LOGGER.warning("LLM guidance call failed; using mock decision: %s", exc)
            return self._mock_response(request)

    def _mock_response(self, request: LLMRequest) -> LLMDecision:
        issue_key = request.issue_key
        if issue_key == "task_drift_risk":
            message = "请回到当前任务核心操作，并简要说明正在做哪一步。"
        elif issue_key == "persistent_low_quality":
            message = "采集质量持续偏低，请先调整镜头和操作位置。"
        elif issue_key == "narration_too_sparse":
            message = "请边做边简要说明当前动作和阶段。"
        else:
            message = "请继续围绕当前任务操作，并保持关键对象可见。"
        return LLMDecision(
            event_id=request.event_id,
            decision="ask_user",
            message=message,
            ttl_ms=min(4000, request.ttl_ms),
            metadata={"mode": "mock", "issue_key": issue_key},
        )

    @staticmethod
    def _system_prompt() -> str:
        return (
            "你是一个复杂任务采集纠偏助手。"
            "你只收到小摘要，不会收到视频帧。"
            "只返回 JSON："
            "{\"decision\":\"ask_user|template_fallback|ignore\",\"message\":\"...\",\"ttl_ms\":4000}。"
            "message 必须是简短中文，用于低频补充提醒。"
        )

    @staticmethod
    def _user_payload(request: LLMRequest) -> dict[str, object]:
        return {
            "task_id": request.task_id,
            "recent_events": request.recent_events,
            "recent_transcript_summary": request.recent_transcript_summary,
            "focus_state": request.focus_state,
            "quality_state": request.quality_state,
        }

    def _normalize_response(self, request: LLMRequest, payload: dict[str, object], *, provider: str) -> LLMDecision:
        decision = str(payload.get("decision", "template_fallback")).strip()
        if decision not in ALLOWED_DECISIONS:
            decision = "template_fallback"
        message = str(payload.get("message", "")).strip()
        ttl_ms = int(payload.get("ttl_ms", request.ttl_ms))
        ttl_ms = max(500, min(ttl_ms, request.ttl_ms, 4000))
        return LLMDecision(
            event_id=request.event_id,
            decision=decision,
            message=message,
            ttl_ms=ttl_ms,
            metadata={"provider": provider, "issue_key": request.issue_key},
        )

    def _feedback_from_decision(self, request: LLMRequest, decision: LLMDecision) -> FeedbackMessage | None:
        now_ms = self.now_ms()
        if now_ms - request.ts_ms > min(request.ttl_ms, decision.ttl_ms):
            return None
        if decision.decision != "ask_user" or not decision.message:
            return None
        return FeedbackMessage(
            feedback_id=f"fb_{uuid4().hex[:12]}",
            event_id=request.event_id,
            issue_key=request.issue_key,
            message=decision.message,
            priority=request.priority,
            ts_ms=now_ms,
            expires_at_ms=now_ms + decision.ttl_ms,
            source="llm",
            metadata=dict(decision.metadata),
        )


class QueueFactoryShim:
    """Tiny local shim to avoid importing the full queue factory here."""

    @staticmethod
    def offer_drop_oldest(target_queue: queue.Queue, item) -> None:
        while True:
            try:
                target_queue.put_nowait(item)
                return
            except queue.Full:
                try:
                    target_queue.get_nowait()
                except queue.Empty:
                    return
