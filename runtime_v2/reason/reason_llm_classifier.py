"""Async LLM fallback classifier for reason types."""

from __future__ import annotations

import json
import os
import queue
import threading
import urllib.error
import urllib.request

from runtime_v2.reason.reason_schema import ReasonClassification, ReasonLLMRequest
from shared.logging import get_logger


LOGGER = get_logger("runtime_v2.reason_llm")


class ReasonLLMClassifier(threading.Thread):
    """Fallback reason classifier used only when rule matching fails."""

    def __init__(
        self,
        *,
        enabled: bool,
        model: str,
        api_key_env: str,
        base_url: str,
        timeout_sec: float,
        max_tokens: int,
        request_queue: queue.Queue,
        result_queue: queue.Queue,
        stop_event: threading.Event,
    ) -> None:
        super().__init__(name="runtime-v2-reason-llm", daemon=True)
        self.enabled = enabled
        self.model = model
        self.api_key_env = api_key_env
        self.base_url = base_url
        self.timeout_sec = timeout_sec
        self.max_tokens = max_tokens
        self.request_queue = request_queue
        self.result_queue = result_queue
        self.stop_event = stop_event
        self._seen_utterances: set[str] = set()

    def enqueue(self, request: ReasonLLMRequest) -> None:
        if not self.enabled or request.utterance_id in self._seen_utterances:
            return
        self._seen_utterances.add(request.utterance_id)
        try:
            self.request_queue.put_nowait(request)
        except queue.Full:
            try:
                self.request_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.request_queue.put_nowait(request)
            except queue.Full:
                return

    def drain_results(self) -> list[ReasonClassification]:
        results: list[ReasonClassification] = []
        while True:
            try:
                results.append(self.result_queue.get_nowait())
            except queue.Empty:
                break
        return results

    def run(self) -> None:
        while not self.stop_event.is_set() or not self.request_queue.empty():
            try:
                request: ReasonLLMRequest = self.request_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            classification = self._classify(request)
            if classification is None:
                continue
            try:
                self.result_queue.put_nowait(classification)
            except queue.Full:
                try:
                    self.result_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self.result_queue.put_nowait(classification)
                except queue.Full:
                    continue

    def _classify(self, request: ReasonLLMRequest) -> ReasonClassification | None:
        if not self.enabled:
            return None
        api_key = os.environ.get(self.api_key_env, "").strip()
        if not api_key:
            return None
        payload = {
            "model": self.model,
            "stream": False,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "你是 reason 类型分类器。"
                        "只返回 JSON：{\"reason_type\": \"goal|efficiency|correction|verification|preparation|none\", "
                        "\"confidence\": 0到1之间的小数}。"
                        "只根据 utterance 和 task_context 判断语句的目的类型。"
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {"utterance": request.utterance, "task_context": request.task_context},
                        ensure_ascii=False,
                    ),
                },
            ],
        }
        http_request = urllib.request.Request(
            self.base_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(http_request, timeout=self.timeout_sec) as response:
                content = response.read().decode("utf-8")
            response_data = json.loads(content)
            parsed = json.loads(response_data["choices"][0]["message"]["content"])
        except (KeyError, ValueError, json.JSONDecodeError, urllib.error.URLError) as exc:
            LOGGER.warning("reason LLM 分类失败: %s", exc)
            return None

        reason_type = str(parsed.get("reason_type", "none")).strip()
        confidence = float(parsed.get("confidence", 0.0))
        return ReasonClassification(
            utterance_id=request.utterance_id,
            utterance=request.utterance,
            reason_type=reason_type,
            confidence=confidence,
            source="llm",
        )
