"""Build robot-oriented action units from events, relations, and object states."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from embodied_data_demo.actions.action_rules import extract_agent_object_pair
from embodied_data_demo.actions.action_types import ActionUnit
from embodied_data_demo.tracking.track_types import TrackedObject


@dataclass
class _CarryRuntime:
    """Open carry segment before it is flushed as one action unit."""

    action_id: str
    session_id: str
    start_frame: int
    end_frame: int
    start_time_ms: float
    end_time_ms: float
    agent: dict[str, Any]
    object: dict[str, Any]
    evidence: dict[str, Any]
    confidence: float


class ActionBuilder:
    """Stateful action abstraction built from structured events."""

    def __init__(self) -> None:
        self._counter = 0
        self._records: list[ActionUnit] = []
        self._grasp_pairs: set[tuple[int, int]] = set()
        self._carrying_pairs: set[tuple[int, int]] = set()
        self._open_carry_actions: dict[tuple[int, int], _CarryRuntime] = {}

    def update(
        self,
        *,
        session_id: str,
        frame_id: int,
        timestamp_ms: float,
        tracked_objects: list[TrackedObject],
        events: list[dict[str, Any]],
        relation_record: dict[str, Any] | None = None,
        hand_contacts: list[dict[str, Any]] | None = None,
    ) -> list[ActionUnit]:
        """Convert new event records into higher-level action units."""

        del relation_record

        emitted: list[ActionUnit] = []
        tracked_by_id = {item.track_id: item for item in tracked_objects if item.track_id >= 0}
        hand_contact_summary_by_object = self._summarize_hand_contacts(hand_contacts or [])

        for event in events:
            action = self._build_from_event(
                session_id,
                event,
                hand_contact_summary_by_object=hand_contact_summary_by_object,
            )
            if action is not None:
                emitted.append(action)
                self._records.append(action)
            self._update_pair_state(event)

        emitted.extend(self._update_carry_actions(session_id, frame_id, timestamp_ms, tracked_by_id))
        return emitted

    def close(self) -> list[ActionUnit]:
        """Flush any open carry segments at session end."""

        flushed: list[ActionUnit] = []
        for pair_key in list(self._open_carry_actions.keys()):
            flushed_action = self._flush_carry(pair_key)
            if flushed_action is not None:
                flushed.append(flushed_action)
                self._records.append(flushed_action)
        return flushed

    def records(self) -> list[dict[str, Any]]:
        """Return action records as dictionaries."""

        records: list[dict[str, Any]] = []
        for action in self._records:
            records.append(
                {
                    "action_id": action.action_id,
                    "session_id": action.session_id,
                    "start_frame": action.start_frame,
                    "end_frame": action.end_frame,
                    "start_time_ms": action.start_time_ms,
                    "end_time_ms": action.end_time_ms,
                    "action_type": action.action_type,
                    "agent": dict(action.agent),
                    "object": dict(action.object),
                    "evidence": dict(action.evidence),
                    "confidence": action.confidence,
                    "metadata": dict(action.metadata),
                }
            )
        return records

    def _build_from_event(
        self,
        session_id: str,
        event: dict[str, Any],
        *,
        hand_contact_summary_by_object: dict[int, dict[str, Any]],
    ) -> ActionUnit | None:
        pair = extract_agent_object_pair(event)
        event_type = str(event.get("event_type", ""))
        action_type = {
            "approach": "reach",
            "contact": "grasp",
            "pick": "lift",
            "place": "place",
            "separate": "release",
        }.get(event_type)
        if pair is None or action_type is None:
            return None

        agent, obj = pair
        object_track_id = int(obj.get("track_id", -1))
        evidence = {
            "source_event_id": str(event.get("event_id", "")),
            "source_event_type": event_type,
            "rule_source": "action_builder",
        }
        confidence = float(event.get("evidence", {}).get("confidence", 0.7))
        contact_summary = hand_contact_summary_by_object.get(object_track_id)
        if contact_summary is not None:
            evidence["hand_contact_proxy"] = contact_summary
            if str(contact_summary.get("peak_contact_state", "far")) in {
                "probable_contact",
                "sustained_contact",
            }:
                confidence = min(confidence + 0.08, 0.98)
        return ActionUnit(
            action_id=self._next_action_id(),
            session_id=session_id,
            start_frame=int(event.get("start_frame", 0)),
            end_frame=int(event.get("end_frame", 0)),
            start_time_ms=float(event.get("start_time_ms", 0.0)),
            end_time_ms=float(event.get("end_time_ms", 0.0)),
            action_type=action_type,
            agent={
                "track_id": int(agent.get("track_id", -1)),
                "class_name": str(agent.get("class_name", "actor")),
            },
            object={
                "track_id": int(obj.get("track_id", -1)),
                "class_name": str(obj.get("class_name", "object")),
            },
            evidence=evidence,
            confidence=confidence,
        )

    def _update_pair_state(self, event: dict[str, Any]) -> None:
        pair = extract_agent_object_pair(event)
        if pair is None:
            return
        agent, obj = pair
        pair_key = (int(agent.get("track_id", -1)), int(obj.get("track_id", -1)))
        event_type = str(event.get("event_type", ""))
        if event_type == "contact":
            self._grasp_pairs.add(pair_key)
        elif event_type == "pick":
            self._grasp_pairs.add(pair_key)
            self._carrying_pairs.add(pair_key)
        elif event_type == "place":
            self._carrying_pairs.discard(pair_key)
            self._grasp_pairs.add(pair_key)
            if pair_key in self._open_carry_actions:
                self._flush_carry(pair_key)
        elif event_type == "separate":
            self._grasp_pairs.discard(pair_key)
            self._carrying_pairs.discard(pair_key)
            if pair_key in self._open_carry_actions:
                self._flush_carry(pair_key)

    def _update_carry_actions(
        self,
        session_id: str,
        frame_id: int,
        timestamp_ms: float,
        tracked_by_id: dict[int, TrackedObject],
    ) -> list[ActionUnit]:
        emitted: list[ActionUnit] = []
        for pair_key in list(self._carrying_pairs):
            agent_id, object_id = pair_key
            agent = tracked_by_id.get(agent_id)
            obj = tracked_by_id.get(object_id)
            if agent is None or obj is None:
                flushed = self._flush_carry(pair_key)
                if flushed is not None:
                    emitted.append(flushed)
                continue

            moving = str(obj.object_state.get("motion_state", "unknown")) == "moving"
            if moving:
                runtime = self._open_carry_actions.get(pair_key)
                if runtime is None:
                    self._open_carry_actions[pair_key] = _CarryRuntime(
                        action_id=self._next_action_id(),
                        session_id=session_id,
                        start_frame=frame_id,
                        end_frame=frame_id,
                        start_time_ms=timestamp_ms,
                        end_time_ms=timestamp_ms,
                        agent={"track_id": agent.track_id, "class_name": agent.class_name},
                        object={"track_id": obj.track_id, "class_name": obj.class_name},
                        evidence={
                            "rule_source": "carry_from_pick_and_motion",
                            "track_ids": [agent.track_id, obj.track_id],
                        },
                        confidence=0.74,
                    )
                else:
                    runtime.end_frame = frame_id
                    runtime.end_time_ms = timestamp_ms
            else:
                flushed = self._flush_carry(pair_key)
                if flushed is not None:
                    emitted.append(flushed)
        return emitted

    def _flush_carry(self, pair_key: tuple[int, int]) -> ActionUnit | None:
        runtime = self._open_carry_actions.pop(pair_key, None)
        if runtime is None:
            return None
        return ActionUnit(
            action_id=runtime.action_id,
            session_id=runtime.session_id,
            start_frame=runtime.start_frame,
            end_frame=runtime.end_frame,
            start_time_ms=runtime.start_time_ms,
            end_time_ms=runtime.end_time_ms,
            action_type="carry",
            agent=runtime.agent,
            object=runtime.object,
            evidence=runtime.evidence,
            confidence=runtime.confidence,
        )

    def _next_action_id(self) -> str:
        self._counter += 1
        return f"action_{self._counter:05d}"

    @staticmethod
    def _summarize_hand_contacts(
        hand_contacts: list[dict[str, Any]],
    ) -> dict[int, dict[str, Any]]:
        summaries: dict[int, dict[str, Any]] = {}
        state_rank = {
            "far": 0,
            "near": 1,
            "probable_contact": 2,
            "sustained_contact": 3,
        }
        for contact in hand_contacts:
            object_track_id = int(contact.get("object_track_id", -1))
            if object_track_id < 0:
                continue
            summary = summaries.setdefault(
                object_track_id,
                {
                    "hand_ids": set(),
                    "peak_contact_state": "far",
                    "peak_contact_duration": 0,
                    "max_distance_score": 0.0,
                },
            )
            summary["hand_ids"].add(str(contact.get("hand_id", "unknown")))
            summary["peak_contact_duration"] = max(
                int(summary["peak_contact_duration"]),
                int(contact.get("contact_duration", 0)),
            )
            summary["max_distance_score"] = max(
                float(summary["max_distance_score"]),
                float(contact.get("distance_score", 0.0)),
            )
            current_state = str(contact.get("contact_state", "far"))
            if state_rank.get(current_state, 0) > state_rank.get(
                str(summary["peak_contact_state"]),
                0,
            ):
                summary["peak_contact_state"] = current_state

        normalized: dict[int, dict[str, Any]] = {}
        for object_track_id, summary in summaries.items():
            normalized[object_track_id] = {
                "hand_ids": sorted(summary["hand_ids"]),
                "peak_contact_state": str(summary["peak_contact_state"]),
                "peak_contact_duration": int(summary["peak_contact_duration"]),
                "max_distance_score": round(float(summary["max_distance_score"]), 6),
            }
        return normalized
