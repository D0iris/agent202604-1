"""Compact structured context summary for aligned utterance windows."""

from __future__ import annotations

from typing import Any


class ContextBuilder:
    """Build a compact structured summary from aligned actions, events, and objects."""

    def build(
        self,
        *,
        linked_actions: list[dict[str, Any]],
        linked_events: list[dict[str, Any]],
        linked_objects: list[dict[str, Any]],
        target_object_candidates: list[dict[str, Any]],
        window_ms: float,
    ) -> dict[str, Any]:
        action_types = [str(action.get("action_type", "unknown")) for action in linked_actions]
        event_types = [str(event.get("event_type", "unknown")) for event in linked_events]
        object_classes = [str(item.get("class_name", "object")) for item in linked_objects]
        action_summary = [
            {
                "action_id": str(action.get("action_id", "")),
                "action_type": str(action.get("action_type", "unknown")),
                "start_time_ms": float(action.get("start_time_ms", 0.0)),
                "end_time_ms": float(action.get("end_time_ms", 0.0)),
                "object": dict(action.get("object", {}) or {}),
                "evidence": dict(action.get("evidence", {}) or {}),
            }
            for action in linked_actions[:5]
        ]
        event_summary = [
            {
                "event_id": str(event.get("event_id", "")),
                "event_type": str(event.get("event_type", "unknown")),
                "start_time_ms": float(event.get("start_time_ms", 0.0)),
                "end_time_ms": float(event.get("end_time_ms", 0.0)),
            }
            for event in linked_events[:5]
        ]
        object_summary = [
            {
                "track_id": int(item.get("track_id", -1)),
                "class_name": str(item.get("class_name", "object")),
                "score": int(item.get("score", 0)),
            }
            for item in linked_objects[:5]
        ]
        if linked_actions:
            alignment_priority = "action"
        elif linked_events:
            alignment_priority = "event"
        else:
            alignment_priority = "object"
        return {
            "window_ms": round(window_ms, 3),
            "num_linked_actions": len(linked_actions),
            "num_linked_events": len(linked_events),
            "num_linked_objects": len(linked_objects),
            "alignment_priority": alignment_priority,
            "action_types": sorted(set(action_types)),
            "event_types": sorted(set(event_types)),
            "object_classes": sorted(set(object_classes)),
            "action_summary": action_summary,
            "event_summary": event_summary,
            "object_summary": object_summary,
            "behavior_timeline_summary": {
                "actions": [item["action_type"] for item in action_summary],
                "events": [item["event_type"] for item in event_summary],
            },
            "target_object_candidates": target_object_candidates[:5],
        }
