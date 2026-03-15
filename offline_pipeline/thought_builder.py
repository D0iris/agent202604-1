"""Build offline thought annotations from narration and behavior evidence."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from offline_pipeline.session_loader import load_session_bundle
from shared.env import load_env_file


def build_thought_annotations(
    session_dir: str | Path,
    *,
    alignment_records: list[dict[str, Any]],
    llm_config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Produce structured goal/reason/success annotations for each utterance."""

    load_env_file(Path(session_dir).expanduser().resolve().parents[2] / ".env")
    bundle = load_session_bundle(session_dir)
    records: list[dict[str, Any]] = []
    for alignment in alignment_records:
        utterance = str(alignment.get("utterance", "")).strip()
        spoken_object = alignment.get("spoken_object")
        offline_object = alignment.get("offline_dominant_object")
        coarse_action = alignment.get("offline_action_state", "idle")
        object_of_intent = spoken_object or offline_object
        rule_record = _rule_based_annotation(
            utterance=utterance,
            object_of_intent=object_of_intent,
            coarse_action=coarse_action,
            alignment=alignment,
        )
        final_record = rule_record
        if llm_config and bool(llm_config.get("enabled", False)):
            llm_record = _llm_annotation(
                utterance=utterance,
                object_of_intent=object_of_intent,
                coarse_action=coarse_action,
                alignment=alignment,
                llm_config=llm_config,
            )
            if llm_record is not None:
                final_record = {
                    **rule_record,
                    **llm_record,
                    "metadata": {
                        **dict(rule_record.get("metadata", {})),
                        **dict(llm_record.get("metadata", {})),
                    },
                }
        records.append(
            {
                "thought_id": f"thought_{alignment.get('alignment_id', '')}",
                "session_id": bundle.session_id,
                "alignment_id": alignment.get("alignment_id", ""),
                "utterance": utterance,
                **final_record,
            }
        )
    return records


def write_thought_annotations(session_dir: str | Path, records: list[dict[str, Any]]) -> Path:
    root = Path(session_dir).expanduser().resolve()
    output_path = root / "offline" / "thought_annotations.jsonl"
    with output_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    return output_path


def _rule_based_annotation(
    *,
    utterance: str,
    object_of_intent: str | None,
    coarse_action: str,
    alignment: dict[str, Any],
) -> dict[str, Any]:
    lowered = utterance.lower()
    goal = utterance if object_of_intent else ""
    reason = utterance if any(token in lowered for token in ("因为", "为了", "because", "so that")) else ""
    success_criterion = (
        utterance
        if any(token in lowered for token in ("完成", "成功", "判断", "看到", "放好", "done", "confirm"))
        else ""
    )
    if not success_criterion and coarse_action in {"transport", "release"} and object_of_intent:
        success_criterion = f"{object_of_intent} 完成移动并稳定到位。"
    consistency = dict(alignment.get("alignment_summary", {})).get("object_consistency", "uncertain")
    missing_fields = []
    if not object_of_intent:
        missing_fields.append("goal")
    if not reason:
        missing_fields.append("reason")
    if not success_criterion:
        missing_fields.append("success_criterion")
    return {
        "goal": goal or (f"处理 {object_of_intent}" if object_of_intent else ""),
        "reason": reason,
        "success_criterion": success_criterion,
        "object_of_intent": object_of_intent,
        "coarse_action": coarse_action,
        "consistency": consistency,
        "missing_fields": missing_fields,
        "evidence_refs": {
            "alignment_id": alignment.get("alignment_id", ""),
            "linked_action_segment_ids": list(alignment.get("linked_action_segment_ids", [])),
            "linked_realtime_event_ids": list(alignment.get("linked_realtime_event_ids", [])),
        },
        "metadata": {"source": "rules"},
    }


def _llm_annotation(
    *,
    utterance: str,
    object_of_intent: str | None,
    coarse_action: str,
    alignment: dict[str, Any],
    llm_config: dict[str, Any],
) -> dict[str, Any] | None:
    api_key = os.environ.get(str(llm_config.get("api_key_env", "DEEPSEEK_API_KEY")), "").strip()
    if not api_key:
        return None
    base_url = str(llm_config.get("base_url", "https://api.deepseek.com/chat/completions"))
    model = str(llm_config.get("model", "deepseek-chat"))
    timeout_sec = float(llm_config.get("timeout_sec", 20.0))
    payload = {
        "model": model,
        "stream": False,
        "max_tokens": int(llm_config.get("max_tokens", 180)),
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are an offline embodied-data annotator. "
                    "Return strict json only with schema: "
                    "{\"goal\": string, \"reason\": string, \"success_criterion\": string, "
                    "\"object_of_intent\": string, \"consistency\": \"consistent|inconsistent|uncertain\", "
                    "\"missing_fields\": string[]}."
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "utterance": utterance,
                        "object_of_intent": object_of_intent,
                        "coarse_action": coarse_action,
                        "alignment_summary": dict(alignment.get("alignment_summary", {})),
                        "offline_segment_context": list(alignment.get("offline_segment_context", [])),
                    },
                    ensure_ascii=False,
                ),
            },
        ],
    }
    request = urllib.request.Request(
        base_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_sec) as response:
            content = response.read().decode("utf-8")
        data = json.loads(content)
        parsed = json.loads(data["choices"][0]["message"]["content"])
    except (KeyError, ValueError, json.JSONDecodeError, urllib.error.URLError):
        return None
    return {
        "goal": str(parsed.get("goal", "")).strip(),
        "reason": str(parsed.get("reason", "")).strip(),
        "success_criterion": str(parsed.get("success_criterion", "")).strip(),
        "object_of_intent": str(parsed.get("object_of_intent", object_of_intent or "")).strip() or object_of_intent,
        "consistency": str(parsed.get("consistency", "uncertain")).strip(),
        "missing_fields": list(parsed.get("missing_fields", [])),
        "metadata": {"source": "llm", "provider": str(llm_config.get("provider", "deepseek"))},
    }
