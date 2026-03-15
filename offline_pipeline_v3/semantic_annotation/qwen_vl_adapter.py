"""Qwen2.5-VL adapter for evidence-pack semantic reading."""

from __future__ import annotations

import json
import os

import requests

from offline_pipeline_v3.config import SemanticConfig


class QwenVLAdapter:
    def __init__(self, config: SemanticConfig) -> None:
        self.config = config
        self.backend_name = config.qwen_backend or "mock_qwen_vl"

    def annotate(self, evidence_pack: dict) -> dict:
        if self._use_remote():
            try:
                return self._annotate_remote(evidence_pack)
            except Exception:
                if not self.config.qwen_use_mock_on_failure:
                    raise
        utterance = str(evidence_pack.get("utterance", ""))
        action_segments = list(evidence_pack.get("action_segments", []))
        dominant_action = action_segments[0].get("action_type", "idle") if action_segments else "idle"
        return {
            "summary": f"围绕{evidence_pack.get('task_target_object', '目标物')}的片段理解",
            "thought_hint": "goal" if "为了" in utterance or "因为" in utterance else "observation",
            "phase_hint": _phase_hint(dominant_action),
            "key_clip_ids": [item.get("clip_id") for item in evidence_pack.get("candidate_clips", [])[:2]],
            "backend": self.backend_name,
        }

    def _use_remote(self) -> bool:
        return bool(self.config.enable_qwen_vl and self._base_url() and self._model_name())

    def _annotate_remote(self, evidence_pack: dict) -> dict:
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get(self.config.qwen_api_key_env, "") if self.config.qwen_api_key_env else ""
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        prompt = (
            "你是离线众包精标助手。只根据结构化 evidence pack 做判断，不要臆测视频内容。"
            "输出 JSON，字段包含 summary, thought_hint, phase_hint, key_clip_ids。"
        )
        payload = {
            "model": self._model_name(),
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(evidence_pack, ensure_ascii=False)},
            ],
            "temperature": 0.1,
            "max_tokens": self.config.qwen_max_tokens,
        }
        response = requests.post(
            self._base_url(),
            headers=headers,
            json=payload,
            timeout=self.config.qwen_timeout_sec,
        )
        response.raise_for_status()
        body = response.json()
        content = body["choices"][0]["message"]["content"]
        parsed = _parse_json_content(content)
        parsed.setdefault("backend", self.backend_name)
        return parsed

    def _base_url(self) -> str:
        return self.config.qwen_base_url or os.environ.get("QWEN_VL_BASE_URL", "")

    def _model_name(self) -> str:
        return self.config.qwen_model or os.environ.get("QWEN_VL_MODEL", "")


def _parse_json_content(content: str) -> dict:
    stripped = str(content).strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        stripped = stripped.replace("json", "", 1).strip()
    payload = json.loads(stripped)
    return payload if isinstance(payload, dict) else {"summary": str(content)}


def _phase_hint(action_type: str) -> str:
    mapping = {
        "approach": "reach_contact",
        "touch": "reach_contact",
        "grasp_or_pick": "pick_core",
        "lift": "pick_core",
        "move": "transport",
        "place": "place_confirm",
    }
    return mapping.get(action_type, "observation")
