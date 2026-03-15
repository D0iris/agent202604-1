"""InternVL3 adapter for semantic review."""

from __future__ import annotations

import json
import os

import requests

from offline_pipeline_v3.config import SemanticConfig


class InternVLAdapter:
    def __init__(self, config: SemanticConfig) -> None:
        self.config = config
        self.backend_name = config.internvl_backend or "mock_internvl"

    def review(self, evidence_pack: dict, primary_annotation: dict | None = None) -> dict:
        if self._use_remote():
            try:
                return self._review_remote(evidence_pack, primary_annotation)
            except Exception:
                if not self.config.internvl_use_mock_on_failure:
                    raise
        return {
            "review_decision": "support_primary_annotation",
            "reason": f"结构化证据包已围绕{evidence_pack.get('task_target_object', '目标物')}构建",
            "backend": self.backend_name,
        }

    def _use_remote(self) -> bool:
        return bool(self.config.enable_internvl and self._base_url() and self._model_name())

    def _review_remote(self, evidence_pack: dict, primary_annotation: dict | None) -> dict:
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get(self.config.internvl_api_key_env, "") if self.config.internvl_api_key_env else ""
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        prompt = (
            "你是离线多模态复核器。只根据结构化 evidence pack 和 primary annotation 做复核。"
            "输出 JSON，字段包含 review_decision, reason, corrected_subgoal。"
        )
        payload = {
            "model": self._model_name(),
            "messages": [
                {"role": "system", "content": prompt},
                {
                    "role": "user",
                    "content": json.dumps({"evidence_pack": evidence_pack, "primary_annotation": primary_annotation}, ensure_ascii=False),
                },
            ],
            "temperature": 0.1,
            "max_tokens": self.config.internvl_max_tokens,
        }
        response = requests.post(
            self._base_url(),
            headers=headers,
            json=payload,
            timeout=self.config.internvl_timeout_sec,
        )
        response.raise_for_status()
        body = response.json()
        content = body["choices"][0]["message"]["content"]
        parsed = _parse_json_content(content)
        parsed.setdefault("backend", self.backend_name)
        return parsed

    def _base_url(self) -> str:
        return self.config.internvl_base_url or os.environ.get("INTERNVL_BASE_URL", "")

    def _model_name(self) -> str:
        return self.config.internvl_model or os.environ.get("INTERNVL_MODEL", "")


def _parse_json_content(content: str) -> dict:
    stripped = str(content).strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        stripped = stripped.replace("json", "", 1).strip()
    payload = json.loads(stripped)
    return payload if isinstance(payload, dict) else {"review_decision": "support_primary_annotation", "reason": str(content)}
