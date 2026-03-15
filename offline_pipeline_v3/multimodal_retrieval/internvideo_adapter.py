"""InternVideo adapter placeholder."""

from __future__ import annotations

import json
import os
from typing import Any

import requests

from offline_pipeline_v3.config import RetrievalConfig


class InternVideoAdapter:
    """Reserved backend for video embeddings and clip retrieval."""

    def __init__(self, config: RetrievalConfig) -> None:
        self.config = config
        self.backend_name = config.backend or "mock_internvideo"

    def embed_clip(
        self,
        *,
        clip_id: str,
        start_ms: float,
        end_ms: float,
        action_density: float,
        feature_summary: dict[str, Any],
    ) -> list[float]:
        if self._use_remote():
            try:
                return self._embed_remote(
                    clip_id=clip_id,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    action_density=action_density,
                    feature_summary=feature_summary,
                )
            except Exception:
                pass
        duration_sec = max(0.1, (end_ms - start_ms) / 1000.0)
        return [
            round(duration_sec, 4),
            round(action_density, 4),
            round(float(feature_summary.get("target_lock_ratio", 0.0)), 4),
            round(float(feature_summary.get("avg_contact_confidence", 0.0)), 4),
            round((start_ms + end_ms) / 2000.0, 4),
        ]

    def _use_remote(self) -> bool:
        return self.backend_name != "mock_internvideo" and bool(self.config.api_base_url)

    def _embed_remote(
        self,
        *,
        clip_id: str,
        start_ms: float,
        end_ms: float,
        action_density: float,
        feature_summary: dict[str, Any],
    ) -> list[float]:
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get(self.config.api_key_env, "") if self.config.api_key_env else ""
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = {
            "model": self.config.model_name or self.backend_name,
            "input": {
                "clip_id": clip_id,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "action_density": action_density,
                "feature_summary": feature_summary,
            },
        }
        response = requests.post(self.config.api_base_url, headers=headers, json=payload, timeout=30.0)
        response.raise_for_status()
        body = response.json()
        embedding = body.get("embedding") or body.get("data", [{}])[0].get("embedding")
        if not isinstance(embedding, list) or not embedding:
            raise ValueError(f"Invalid retrieval embedding payload: {json.dumps(body)[:240]}")
        return [float(item) for item in embedding]
