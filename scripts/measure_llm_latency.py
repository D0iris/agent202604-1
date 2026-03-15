#!/usr/bin/env python3
"""Measure event-level LLM latency against the configured DeepSeek-compatible endpoint."""

from __future__ import annotations

import argparse
import json
import os
import queue
import statistics
import sys
import threading
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from runtime_v2.events.event_types import Priority, RuntimeEvent
from runtime_v2.guidance.llm_responder import (
    LLMResponder,
    LLMResponderConfig,
    build_llm_request,
    select_llm_issue,
)
from runtime_v2.guidance.template_responder import TemplateResponder
from runtime_v2.metrics.metrics_logger import MetricsLogger
from shared.config import load_yaml_config
from shared.env import load_env_file
from shared.writers import JSONLWriter


PROXY_ENV_VARS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure runtime_v2 online LLM latency.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "runtime_v2_llm.yaml",
        help="Path to runtime_v2 config with llm settings.",
    )
    parser.add_argument("--samples", type=int, default=3, help="Number of latency samples to collect.")
    parser.add_argument(
        "--unset-proxy",
        action="store_true",
        help="Temporarily remove proxy environment variables for this process.",
    )
    parser.add_argument(
        "--issue",
        choices=("object_mismatch", "missing_reason", "missing_success_criterion", "missing_target_object"),
        default="object_mismatch",
        help="Issue type to probe.",
    )
    parser.add_argument(
        "--utterance",
        default="我要处理这个杯子",
        help="Utterance text to send in the synthetic event.",
    )
    parser.add_argument("--spoken-object", default="cup", help="Spoken object in the synthetic event.")
    parser.add_argument("--manipulated-object", default="laptop", help="Manipulated object in the synthetic event.")
    parser.add_argument("--ttl-ms", type=int, default=12000, help="TTL attached to the synthetic event.")
    return parser.parse_args()


def build_probe_event(*, run_index: int, issue: str, utterance: str, spoken_object: str, manipulated_object: str, ttl_ms: int) -> RuntimeEvent:
    missing_slots: list[str] = []
    risk_flags: list[str] = []
    if issue == "object_mismatch":
        risk_flags.append("object_mismatch")
    else:
        missing_slots.append(issue)

    now_ms = time.perf_counter() * 1000.0
    return RuntimeEvent(
        event_id=f"evt_latency_probe_{run_index}",
        event_type="speech_final",
        priority=Priority.MEDIUM,
        timestamp_ms=now_ms,
        pts=now_ms,
        action_state="manipulating",
        missing_slots=missing_slots,
        risk_flags=risk_flags,
        utterance_text=utterance,
        spoken_object=spoken_object,
        manipulated_object=manipulated_object,
        ttl_ms=ttl_ms,
        metadata={"source": "latency_probe"},
    )


def main() -> int:
    args = parse_args()
    load_env_file(PROJECT_ROOT / ".env")
    config = load_yaml_config(args.config)

    if args.unset_proxy:
        for key in PROXY_ENV_VARS:
            os.environ.pop(key, None)

    llm_config = dict(config.get("llm", {}) or {})
    responder = LLMResponder(
        config=LLMResponderConfig(
            enabled=bool(llm_config.get("enabled", True)),
            mode=str(llm_config.get("mode", "llm")),
            provider=str(llm_config.get("provider", "deepseek")),
            model=str(llm_config.get("model", "deepseek-chat")),
            api_key_env=str(llm_config.get("api_key_env", "DEEPSEEK_API_KEY")),
            base_url=str(llm_config.get("base_url", "https://api.deepseek.com/chat/completions")),
            timeout_sec=float(llm_config.get("timeout_sec", 20.0)),
            max_tokens=int(llm_config.get("max_tokens", 120)),
            use_mock_on_failure=bool(llm_config.get("use_mock_on_failure", False)),
        ),
        llm_request_queue=queue.Queue(),
        feedback_queue=queue.Queue(),
        template_responder=TemplateResponder(),
        metrics=MetricsLogger(
            interval_sec=60.0,
            stop_event=threading.Event(),
            metrics_writer=JSONLWriter("/tmp/measure_llm_latency_metrics.jsonl"),
        ),
        stop_event=threading.Event(),
        now_ms=lambda: time.perf_counter() * 1000.0,
    )

    samples: list[dict[str, object]] = []
    for run_index in range(1, args.samples + 1):
        event = build_probe_event(
            run_index=run_index,
            issue=args.issue,
            utterance=args.utterance,
            spoken_object=args.spoken_object,
            manipulated_object=args.manipulated_object,
            ttl_ms=args.ttl_ms,
        )
        request = build_llm_request(event, select_llm_issue(event) or args.issue)
        started = time.perf_counter()
        decision = responder.respond(request)
        finished = time.perf_counter()
        feedback = responder._feedback_from_decision(request, decision)
        samples.append(
            {
                "run": run_index,
                "respond_ms": round((finished - started) * 1000.0, 2),
                "decision": decision.decision,
                "provider": decision.metadata.get("provider", decision.metadata.get("mode")),
                "feedback_generated": feedback is not None,
                "feedback_source": feedback.metadata.get("source") if feedback is not None else None,
                "message": decision.message,
            }
        )
        time.sleep(0.3)

    latencies = [float(item["respond_ms"]) for item in samples]
    summary = {
        "config_path": str(args.config.resolve()),
        "samples": args.samples,
        "issue": args.issue,
        "proxies_active": {key: os.environ.get(key) for key in PROXY_ENV_VARS if os.environ.get(key)},
        "results": samples,
        "min_ms": round(min(latencies), 2),
        "max_ms": round(max(latencies), 2),
        "avg_ms": round(statistics.mean(latencies), 2),
        "median_ms": round(statistics.median(latencies), 2),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
