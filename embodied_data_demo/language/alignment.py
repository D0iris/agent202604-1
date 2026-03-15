"""Time-window alignment between utterances and saved session context."""

from __future__ import annotations

from collections import Counter
from typing import Any

from embodied_data_demo.language.context_builder import ContextBuilder
from embodied_data_demo.language.utterance_types import Utterance


class AlignmentEngine:
    """Align utterances with nearby actions, events, and visible objects."""

    def __init__(
        self,
        window_ms: float,
        action_overlap_threshold_ms: float = 0.0,
        event_overlap_threshold_ms: float = 0.0,
    ) -> None:
        self.window_ms = max(0.0, float(window_ms))
        self.action_overlap_threshold_ms = max(0.0, float(action_overlap_threshold_ms))
        self.event_overlap_threshold_ms = max(0.0, float(event_overlap_threshold_ms))

    def align(
        self,
        utterance: Utterance,
        actions: list[dict[str, Any]],
        events: list[dict[str, Any]],
        frames: list[dict[str, Any]] | None = None,
        context_builder: ContextBuilder | None = None,
    ) -> dict[str, Any]:
        """Return one utterance-alignment result with linked ids and compact context."""

        start_ms = utterance.start_time_ms - self.window_ms
        end_ms = utterance.end_time_ms + self.window_ms
        linked_actions = [
            action
            for action in actions
            if self._overlap_duration_ms(
                start_ms=start_ms,
                end_ms=end_ms,
                start_other=float(action.get("start_time_ms", 0.0)),
                end_other=float(action.get("end_time_ms", 0.0)),
            )
            >= self.action_overlap_threshold_ms
        ]
        linked_events = [
            event
            for event in events
            if self._overlap_duration_ms(
                start_ms=start_ms,
                end_ms=end_ms,
                start_other=float(event.get("start_time_ms", 0.0)),
                end_other=float(event.get("end_time_ms", 0.0)),
            )
            >= self.event_overlap_threshold_ms
        ]
        linked_objects = self._linked_objects(
            linked_actions=linked_actions,
            linked_events=linked_events,
            frames=frames or [],
            start_ms=start_ms,
            end_ms=end_ms,
        )
        target_object_candidates = self._target_object_candidates(linked_objects)
        overlap_time_range = self._overlap_time_range(
            utterance=utterance,
            linked_actions=linked_actions,
            linked_events=linked_events,
        )
        context_summary = (
            context_builder or ContextBuilder()
        ).build(
            linked_actions=linked_actions,
            linked_events=linked_events,
            linked_objects=linked_objects,
            target_object_candidates=target_object_candidates,
            window_ms=self.window_ms,
        )
        return {
            "alignment_strategy": (
                "action"
                if linked_actions
                else "event"
                if linked_events
                else "object"
            ),
            "linked_action_ids": [str(action.get("action_id")) for action in linked_actions],
            "linked_event_ids": [str(event.get("event_id")) for event in linked_events],
            "target_object_candidates": target_object_candidates,
            "overlap_time_range": overlap_time_range,
            "context_summary": context_summary,
            "linked_actions": linked_actions,
            "linked_events": linked_events,
            "linked_objects": linked_objects,
            # Backward-compatible aliases for later reasoning code.
            "target_object": target_object_candidates[0] if target_object_candidates else {"track_id": -1, "class_name": "unknown"},
            "scene_summary": context_summary,
        }

    def align_utterances_with_context(
        self,
        *,
        session_id: str,
        utterances: list[Utterance],
        actions: list[dict[str, Any]],
        events: list[dict[str, Any]],
        frames: list[dict[str, Any]],
        context_builder: ContextBuilder | None = None,
    ) -> list[dict[str, Any]]:
        """Return alignment results for all utterances in the session."""

        records: list[dict[str, Any]] = []
        for utterance in utterances:
            alignment = self.align(
                utterance=utterance,
                actions=actions,
                events=events,
                frames=frames,
                context_builder=context_builder,
            )
            records.append(
                {
                    "session_id": session_id,
                    "utterance": utterance,
                    "alignment": alignment,
                }
            )
        return records

    @staticmethod
    def _overlaps(start_a: float, end_a: float, start_b: float, end_b: float) -> bool:
        return start_a <= end_b and start_b <= end_a

    @classmethod
    def _overlap_duration_ms(
        cls,
        *,
        start_ms: float,
        end_ms: float,
        start_other: float,
        end_other: float,
    ) -> float:
        if not cls._overlaps(start_ms, end_ms, start_other, end_other):
            return 0.0
        return max(0.0, min(end_ms, end_other) - max(start_ms, start_other))

    def _linked_objects(
        self,
        *,
        linked_actions: list[dict[str, Any]],
        linked_events: list[dict[str, Any]],
        frames: list[dict[str, Any]],
        start_ms: float,
        end_ms: float,
    ) -> list[dict[str, Any]]:
        object_counter: Counter[tuple[int, str]] = Counter()

        for action in linked_actions:
            obj = action.get("object")
            if isinstance(obj, dict):
                track_id = int(obj.get("track_id", -1))
                class_name = str(obj.get("class_name", "object"))
                if track_id >= 0:
                    object_counter[(track_id, class_name)] += 3

        for event in linked_events:
            for participant in event.get("participants", []):
                class_name = str(participant.get("class_name", "object"))
                if class_name in {"person", "hand"}:
                    continue
                track_id = int(participant.get("track_id", -1))
                if track_id >= 0:
                    object_counter[(track_id, class_name)] += 2

        for frame in frames:
            frame_timestamp = float(frame.get("timestamp_ms", 0.0))
            if not self._overlaps(start_ms, end_ms, frame_timestamp, frame_timestamp):
                continue
            for obj in frame.get("objects", []):
                track_id = int(obj.get("track_id", -1))
                class_name = str(obj.get("class_name", "object"))
                if track_id >= 0 and class_name not in {"person", "hand"}:
                    object_counter[(track_id, class_name)] += 1

        return [
            {
                "track_id": track_id,
                "class_name": class_name,
                "score": score,
            }
            for (track_id, class_name), score in object_counter.most_common()
        ]

    @staticmethod
    def _target_object_candidates(linked_objects: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "track_id": int(item["track_id"]),
                "class_name": str(item["class_name"]),
                "score": int(item["score"]),
            }
            for item in linked_objects
        ]

    @staticmethod
    def _overlap_time_range(
        *,
        utterance: Utterance,
        linked_actions: list[dict[str, Any]],
        linked_events: list[dict[str, Any]],
    ) -> dict[str, float]:
        start_candidates = [utterance.start_time_ms]
        end_candidates = [utterance.end_time_ms]
        for action in linked_actions:
            start_candidates.append(float(action.get("start_time_ms", utterance.start_time_ms)))
            end_candidates.append(float(action.get("end_time_ms", utterance.end_time_ms)))
        for event in linked_events:
            start_candidates.append(float(event.get("start_time_ms", utterance.start_time_ms)))
            end_candidates.append(float(event.get("end_time_ms", utterance.end_time_ms)))
        return {
            "start_time_ms": round(max(min(start_candidates), utterance.start_time_ms), 3),
            "end_time_ms": round(min(max(end_candidates), utterance.end_time_ms), 3),
        }
